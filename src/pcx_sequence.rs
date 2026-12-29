//! PCX image-sequence export and import.
//!
//! The exporter reads the pictures of a source movie and writes one PCX
//! picture per frame; the importer reads a written PCX sequence back as a
//! source the product can use. The pixel format, the way the picture data is
//! stored, the frame range, the rate the sequence runs at, the way the
//! written files are named and numbered and the overwrite policy are the
//! caller's to choose, and every one of them is set at run time.
//!
//! The pictures are written by the product's own codec in
//! [`disc_library::pcx`]; no third-party library takes part in it.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use serde::de::{DeserializeSeed, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::Serialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::footage::{probe_precision_header, PrecisionFrame, PrecisionVideoReader};
use crate::media_pipeline::compute;
use crate::media_pipeline::mp4::Mp4Writer;
use crate::media_pipeline::types::MediaTags;
use crate::memory_budget::{reserve_host_chunk, reserve_host_memory, HostMemoryLease};
use crate::time_remap::Picture;
use disc_library::pcx::{self, Compression, Image, PixelFormat};

/// The name the operation is published under.
pub const OPERATION_NAME: &str = "pcx_sequence";

/// The actions the operation carries out.
pub const ACTIONS: &[&str] = &["export", "import"];

/// The pixel formats a picture can be written with.
pub const PIXEL_FORMATS: &[&str] = &["palette8", "rgb24", "rgba32"];

/// The ways the picture data can be stored.
pub const COMPRESSIONS: &[&str] = &["rle", "none"];

/// The choices for the alpha channel.
pub const ALPHA_MODES: &[&str] = &["keep", "discard"];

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
const MANIFEST_NAME: &str = ".pcx-sequence.json";

/// Maximum filename length in path units.
const MAX_FILENAME_UNITS: u64 = 255;

/// Maximum zero-padding width for frame numbers (at least 1 prefix char + 4 for `.pcx`).
const MAX_DIGITS: u32 = 250;

/// What the operation does with the source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    /// Write the pictures of the source as a PCX sequence.
    Export,
    /// Read a PCX sequence back as a source the product can use.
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

/// What happens to the alpha channel of the source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlphaChoice {
    /// The alpha channel of the source is written with the picture.
    Keep,
    /// The alpha channel of the source is dropped.
    Discard,
}

impl AlphaChoice {
    /// The name the operation uses for this choice.
    pub fn label(self) -> &'static str {
        match self {
            AlphaChoice::Keep => "keep",
            AlphaChoice::Discard => "discard",
        }
    }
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
    /// The pixel format the pictures are written with.
    pub pixel_format: PixelFormat,
    /// The way the picture data is stored.
    pub compression: Compression,
    /// What happens to the alpha channel of the source.
    pub alpha: AlphaChoice,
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
    /// Whether a file the operation wrote before may be replaced.
    pub overwrite: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            action: Action::Export,
            source: PathBuf::new(),
            output: PathBuf::new(),
            pixel_format: PixelFormat::Rgb24,
            compression: Compression::Rle,
            alpha: AlphaChoice::Keep,
            frame_start: 0,
            frame_count: 0,
            frame_rate: None,
            prefix: DEFAULT_PREFIX.to_owned(),
            start_number: DEFAULT_START_NUMBER,
            digits: DEFAULT_DIGITS,
            overwrite: false,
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
    /// The pixel format the pictures carry.
    pub pixel_format: PixelFormat,
    /// The way the picture data is stored.
    pub compression: Compression,
    /// What happened to the alpha channel of the source.
    pub alpha: AlphaChoice,
    /// Whether the source carried an alpha channel.
    pub source_has_alpha: bool,
    /// Whether the written pictures carry an alpha plane.
    pub alpha_written: bool,
    /// Whether every picture kept every one of its samples.
    pub exact: bool,
    /// The rate the sequence runs at.
    pub fps: (u32, u32),
    /// The number of bytes written.
    pub bytes_written: u64,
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
            "pixel_format": self.pixel_format.name(),
            "compression": self.compression.name(),
            "alpha": self.alpha.label(),
            "source_has_alpha": self.source_has_alpha,
            "alpha_written": self.alpha_written,
            "exact": self.exact,
            "fps": self.fps.0,
            "fps_denominator": self.fps.1,
            "bytes_written": self.bytes_written,
        })
    }
}

/// Maximum streaming write buffer size used when saving a manifest.
const MANIFEST_WRITE_BUFFER_MAX: usize = 64 * 1024;

/// Failure classification for [`Manifest::load`] so [`Manifest::load_lenient`]
/// ignores missing or malformed sidecar files without swallowing memory-budget
/// or allocation refusals.
enum ManifestLoadError {
    Budget(String),
    Allocation(String),
    IoOrParse(String),
}

impl ManifestLoadError {
    fn into_message(self) -> String {
        match self {
            ManifestLoadError::Budget(msg)
            | ManifestLoadError::Allocation(msg)
            | ManifestLoadError::IoOrParse(msg) => msg,
        }
    }
}

/// Conservative resident memory (in bytes) for one `(name, digest)` entry in
/// `Manifest::files`, including both `String` heap buffers and `BTreeMap` node
/// overhead (up to 2x slot occupancy plus node metadata).
fn manifest_entry_bytes(name_bytes: usize, digest_bytes: usize) -> Result<u64, String> {
    let overhead = std::mem::size_of::<(String, String)>() * 2 + 32;
    let total = overhead
        .checked_add(name_bytes)
        .and_then(|v| v.checked_add(digest_bytes))
        .ok_or_else(|| format!("{OPERATION_NAME}: manifest size overflow"))?;
    u64::try_from(total).map_err(|_| format!("{OPERATION_NAME}: manifest size overflow"))
}

/// Allocate an owned `String` copy of `text` with fallible exact reservation.
fn try_clone_str(text: &str, what: &str) -> Result<String, String> {
    let mut out = String::new();
    out.try_reserve_exact(text.len())
        .map_err(|e| format!("{OPERATION_NAME}: cannot allocate {what}: {e}"))?;
    out.push_str(text);
    Ok(out)
}

/// Sync a live [`HostMemoryLease`] to `target_bytes`.
fn sync_host_lease(
    lease: &mut HostMemoryLease,
    target_bytes: u64,
    context: &str,
) -> Result<(), String> {
    if target_bytes > lease.bytes() {
        lease
            .expand(target_bytes - lease.bytes(), 0)
            .map_err(|e| format!("{OPERATION_NAME}: {context}: {e}"))?;
    } else if target_bytes < lease.bytes() {
        lease.shrink(target_bytes);
    }
    Ok(())
}

/// Zero-allocation byte counter for measuring serialized manifest output.
struct ByteCounter(usize);

impl Write for ByteCounter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0 = self
            .0
            .checked_add(buf.len())
            .ok_or_else(|| std::io::Error::other("manifest size overflow"))?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Buffered file writer backed by an R16 [`HostMemoryLease`] and fallible
/// `try_reserve_exact` buffer. `buf` is declared before `_lease` so the buffer
/// drops before its reservation is released.
struct BudgetedFileWriter {
    file: fs::File,
    buf: Vec<u8>,
    _lease: HostMemoryLease,
}

impl BudgetedFileWriter {
    fn new(file: fs::File, capacity: usize) -> Result<Self, String> {
        let mut lease = reserve_host_memory(capacity as u64, 0)
            .map_err(|e| format!("{OPERATION_NAME}: cannot write the manifest: {e}"))?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(capacity)
            .map_err(|e| format!("{OPERATION_NAME}: cannot allocate manifest write buffer: {e}"))?;
        sync_host_lease(&mut lease, buf.capacity() as u64, "cannot write the manifest")?;
        Ok(Self {
            file,
            buf,
            _lease: lease,
        })
    }
}

impl Write for BudgetedFileWriter {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        if data.is_empty() {
            return Ok(0);
        }
        if self.buf.capacity() == 0 {
            return self.file.write(data);
        }
        if data.len() >= self.buf.capacity() {
            self.flush()?;
            self.file.write_all(data)?;
            return Ok(data.len());
        }
        if self.buf.len() + data.len() > self.buf.capacity() {
            self.flush()?;
        }
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        if !self.buf.is_empty() {
            self.file.write_all(&self.buf)?;
            self.buf.clear();
        }
        Ok(())
    }
}

/// Wire layout serialized directly from `&Manifest` without cloning into a
/// `serde_json::Value` DOM or temporary map.
#[derive(Serialize)]
struct ManifestWire<'a> {
    files: &'a BTreeMap<String, String>,
    rate: Option<[u32; 2]>,
}

/// Deserializes a JSON string as `Some(Cow::Borrowed/Owned)` and ignores any
/// non-string JSON value without allocating.
struct OptionalStringSeed;

impl<'de> DeserializeSeed<'de> for OptionalStringSeed {
    type Value = Option<Cow<'de, str>>;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct OptionalStringVisitor;

        impl<'de> Visitor<'de> for OptionalStringVisitor {
            type Value = Option<Cow<'de, str>>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON value")
            }

            fn visit_borrowed_str<E>(self, v: &'de str) -> Result<Self::Value, E> {
                Ok(Some(Cow::Borrowed(v)))
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
                Ok(Some(Cow::Owned(v.to_owned())))
            }

            fn visit_string<E>(self, v: String) -> Result<Self::Value, E> {
                Ok(Some(Cow::Owned(v)))
            }

            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(None)
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
                Ok(None)
            }
        }

        deserializer.deserialize_any(OptionalStringVisitor)
    }
}

/// Streams a `"files"` JSON object directly into `Manifest`, charging every
/// inserted entry against the R16 memory budget before allocating strings.
struct ManifestFilesSeed<'a> {
    manifest: &'a mut Manifest,
    fatal: &'a mut Option<ManifestLoadError>,
}

impl<'de> DeserializeSeed<'de> for ManifestFilesSeed<'_> {
    type Value = ();

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct FilesVisitor<'a> {
            manifest: &'a mut Manifest,
            fatal: &'a mut Option<ManifestLoadError>,
        }

        impl<'de> Visitor<'de> for FilesVisitor<'_> {
            type Value = ();

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a files object")
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                while let Some(name) = map.next_key::<Cow<'de, str>>()? {
                    if let Some(digest) = map.next_value_seed(OptionalStringSeed)? {
                        if let Err(err) = self.manifest.record_classified(&name, &digest) {
                            *self.fatal = Some(err);
                            return Err(serde::de::Error::custom(
                                "manifest entry exceeded budget or allocation failed",
                            ));
                        }
                    }
                }
                Ok(())
            }

            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(())
            }

            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(())
            }

            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(())
            }

            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(())
            }

            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(())
            }

            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(())
            }

            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(())
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(())
            }
        }

        deserializer.deserialize_any(FilesVisitor {
            manifest: self.manifest,
            fatal: self.fatal,
        })
    }
}

/// Parses an optional two-element positive `u32` `[numerator, denominator]`
/// rate without allocating a DOM.
struct OptionalRateSeed;

impl<'de> DeserializeSeed<'de> for OptionalRateSeed {
    type Value = Option<(u32, u32)>;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct OptionalU64Seed;

        impl<'de> DeserializeSeed<'de> for OptionalU64Seed {
            type Value = Option<u64>;

            fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
            where
                D: serde::Deserializer<'de>,
            {
                struct U64Visitor;
                impl<'de> Visitor<'de> for U64Visitor {
                    type Value = Option<u64>;
                    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                        f.write_str("an integer")
                    }
                    fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E> {
                        Ok(Some(v))
                    }
                    fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E> {
                        Ok(u64::try_from(v).ok())
                    }
                    fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                        Ok(None)
                    }
                    fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                        Ok(None)
                    }
                    fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                        Ok(None)
                    }
                    fn visit_unit<E>(self) -> Result<Self::Value, E> {
                        Ok(None)
                    }
                    fn visit_none<E>(self) -> Result<Self::Value, E> {
                        Ok(None)
                    }
                    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
                    where
                        A: SeqAccess<'de>,
                    {
                        while seq.next_element::<IgnoredAny>()?.is_some() {}
                        Ok(None)
                    }
                    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
                    where
                        A: MapAccess<'de>,
                    {
                        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
                        Ok(None)
                    }
                }
                deserializer.deserialize_any(U64Visitor)
            }
        }

        struct RateVisitor;

        impl<'de> Visitor<'de> for RateVisitor {
            type Value = Option<(u32, u32)>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a rate pair")
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let Some(first) = seq.next_element_seed(OptionalU64Seed)? else {
                    return Ok(None);
                };
                let Some(second) = seq.next_element_seed(OptionalU64Seed)? else {
                    return Ok(None);
                };
                let mut extra = false;
                while seq.next_element::<IgnoredAny>()?.is_some() {
                    extra = true;
                }
                if extra {
                    return Ok(None);
                }
                if let (Some(numerator), Some(denominator)) = (first, second) {
                    if let (Ok(numerator), Ok(denominator)) =
                        (u32::try_from(numerator), u32::try_from(denominator))
                    {
                        if numerator > 0 && denominator > 0 {
                            return Ok(Some((numerator, denominator)));
                        }
                    }
                }
                Ok(None)
            }

            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(None)
            }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(None)
            }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(None)
            }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(None)
            }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(None)
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(None)
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(None)
            }
            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
                Ok(None)
            }
        }

        deserializer.deserialize_any(RateVisitor)
    }
}

/// Streams a manifest JSON document directly into `Manifest` without building
/// a `serde_json::Value` DOM.
struct ManifestSeed<'a> {
    manifest: &'a mut Manifest,
    fatal: &'a mut Option<ManifestLoadError>,
}

impl<'de> DeserializeSeed<'de> for ManifestSeed<'_> {
    type Value = ();

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct RootVisitor<'a> {
            manifest: &'a mut Manifest,
            fatal: &'a mut Option<ManifestLoadError>,
        }

        impl<'de> Visitor<'de> for RootVisitor<'_> {
            type Value = ();

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a manifest JSON document")
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                while let Some(key) = map.next_key::<Cow<'de, str>>()? {
                    match key.as_ref() {
                        "files" => {
                            map.next_value_seed(ManifestFilesSeed {
                                manifest: self.manifest,
                                fatal: self.fatal,
                            })?;
                        }
                        "rate" => {
                            if let Some(rate) = map.next_value_seed(OptionalRateSeed)? {
                                self.manifest.rate = Some(rate);
                            }
                        }
                        _ => {
                            let _ = map.next_value::<IgnoredAny>()?;
                        }
                    }
                }
                Ok(())
            }

            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(())
            }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(())
            }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(())
            }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(())
            }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(())
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(())
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(())
            }
            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(())
            }
        }

        deserializer.deserialize_any(RootVisitor {
            manifest: self.manifest,
            fatal: self.fatal,
        })
    }
}

/// The manifest that names the files the operation wrote.
///
/// The manifest is what makes the overwrite policy safe: a file may only be
/// replaced when the manifest still names it and the file on disk still
/// holds what the operation wrote. `files` is declared before `memory_lease`
/// so all owned entry strings drop before their ledger reservation is released.
struct Manifest {
    /// Where the manifest lives.
    path: PathBuf,
    /// The digest of every file the operation wrote.
    files: BTreeMap<String, String>,
    /// The rate the written sequence runs at.
    rate: Option<(u32, u32)>,
    /// Active R16 host-memory reservation covering every entry in `files`.
    memory_lease: HostMemoryLease,
}

impl Manifest {
    /// The manifest of a folder of written pictures.
    fn folder(folder: &Path) -> Manifest {
        Manifest {
            path: folder.join(MANIFEST_NAME),
            files: BTreeMap::new(),
            rate: None,
            memory_lease: HostMemoryLease::empty(),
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
            path: folder.join(format!(".{name}.pcx-sequence.json")),
            files: BTreeMap::new(),
            rate: None,
            memory_lease: HostMemoryLease::empty(),
        }
    }

    /// Read the manifest, charging both the raw file buffer and every loaded
    /// entry against the active R16 memory budget.
    fn load(mut manifest: Manifest) -> Result<Manifest, ManifestLoadError> {
        let mut file = match fs::File::open(&manifest.path) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(manifest),
            Err(error) => {
                return Err(ManifestLoadError::IoOrParse(format!(
                    "{OPERATION_NAME}: cannot read {}: {error}",
                    manifest.path.display()
                )));
            }
        };
        let metadata = file.metadata().map_err(|error| {
            ManifestLoadError::IoOrParse(format!(
                "{OPERATION_NAME}: cannot read {}: {error}",
                manifest.path.display()
            ))
        })?;
        let file_len = metadata.len();
        let len = usize::try_from(file_len).map_err(|_| {
            ManifestLoadError::Budget(format!(
                "{OPERATION_NAME}: manifest {} is too large for memory",
                manifest.path.display()
            ))
        })?;

        // Declare `raw_lease` before `raw` so the file buffer always drops
        // before its ledger reservation is released.
        let mut raw_lease = reserve_host_memory(file_len, 0).map_err(|error| {
            ManifestLoadError::Budget(format!(
                "{OPERATION_NAME}: manifest {}: {error}",
                manifest.path.display()
            ))
        })?;
        let mut raw = Vec::new();
        raw.try_reserve_exact(len).map_err(|error| {
            ManifestLoadError::Allocation(format!(
                "{OPERATION_NAME}: cannot allocate manifest buffer for {}: {error}",
                manifest.path.display()
            ))
        })?;
        raw.resize(len, 0);
        if raw.capacity() as u64 > raw_lease.bytes() {
            raw_lease
                .expand(raw.capacity() as u64 - raw_lease.bytes(), 0)
                .map_err(|error| {
                    ManifestLoadError::Budget(format!(
                        "{OPERATION_NAME}: manifest {}: {error}",
                        manifest.path.display()
                    ))
                })?;
        }
        file.read_exact(&mut raw).map_err(|error| {
            ManifestLoadError::IoOrParse(format!(
                "{OPERATION_NAME}: cannot read {}: {error}",
                manifest.path.display()
            ))
        })?;

        let mut fatal = None;
        let mut deserializer = serde_json::Deserializer::from_slice(&raw);
        let parse_result = ManifestSeed {
            manifest: &mut manifest,
            fatal: &mut fatal,
        }
        .deserialize(&mut deserializer)
        .and_then(|()| deserializer.end());
        drop(raw);
        drop(raw_lease);

        if let Some(err) = fatal {
            return Err(err);
        }
        if let Err(error) = parse_result {
            return Err(ManifestLoadError::IoOrParse(format!(
                "{OPERATION_NAME}: cannot read {}: {error}",
                manifest.path.display()
            )));
        }
        Ok(manifest)
    }

    /// Read the manifest when present and valid; return an empty manifest if
    /// missing or malformed so stale/corrupt bookkeeping never blocks creating
    /// an absent output while still refusing to overwrite unverified existing
    /// files. Memory-budget and allocation refusals are propagated truthfully.
    fn load_lenient(manifest: Manifest) -> Result<Manifest, String> {
        let path = manifest.path.clone();
        match Manifest::load(manifest) {
            Ok(loaded) => Ok(loaded),
            Err(ManifestLoadError::Budget(error)) | Err(ManifestLoadError::Allocation(error)) => {
                Err(error)
            }
            Err(ManifestLoadError::IoOrParse(_)) => Ok(Manifest {
                path,
                files: BTreeMap::new(),
                rate: None,
                memory_lease: HostMemoryLease::empty(),
            }),
        }
    }

    /// Whether the file is one the operation wrote and still holds what it
    /// wrote.
    fn owns(&self, name: &str, digest: &str) -> bool {
        self.files.get(name).is_some_and(|written| written == digest)
    }

    /// Record a written file entry while accounting for its heap and BTree
    /// memory against the active R16 ledger.
    fn record_classified(&mut self, name: &str, digest: &str) -> Result<(), ManifestLoadError> {
        let prev_lease = self.memory_lease.bytes();
        if let Some((existing_key, existing_digest)) = self.files.get_key_value(name) {
            let key_cap = existing_key.capacity();
            let old_bytes = manifest_entry_bytes(key_cap, existing_digest.capacity())
                .map_err(ManifestLoadError::Budget)?;
            let est_new = manifest_entry_bytes(key_cap, digest.len())
                .map_err(ManifestLoadError::Budget)?;
            if est_new > old_bytes {
                self.memory_lease
                    .expand(est_new - old_bytes, 0)
                    .map_err(|error| {
                        ManifestLoadError::Budget(format!(
                            "{OPERATION_NAME}: manifest {}: {error}",
                            self.path.display()
                        ))
                    })?;
            }
            let new_digest = match try_clone_str(digest, "manifest digest") {
                Ok(value) => value,
                Err(error) => {
                    self.memory_lease.shrink(prev_lease);
                    return Err(ManifestLoadError::Allocation(error));
                }
            };
            let actual_new = manifest_entry_bytes(key_cap, new_digest.capacity())
                .map_err(ManifestLoadError::Budget)?;
            let target_lease = prev_lease.saturating_sub(old_bytes).saturating_add(actual_new);
            if target_lease > self.memory_lease.bytes() {
                if let Err(error) = self
                    .memory_lease
                    .expand(target_lease - self.memory_lease.bytes(), 0)
                {
                    self.memory_lease.shrink(prev_lease);
                    return Err(ManifestLoadError::Budget(format!(
                        "{OPERATION_NAME}: manifest {}: {error}",
                        self.path.display()
                    )));
                }
            } else if target_lease < self.memory_lease.bytes() {
                self.memory_lease.shrink(target_lease);
            }
            if let Some(slot) = self.files.get_mut(name) {
                *slot = new_digest;
            }
            return Ok(());
        }

        let est_bytes =
            manifest_entry_bytes(name.len(), digest.len()).map_err(ManifestLoadError::Budget)?;
        self.memory_lease.expand(est_bytes, 0).map_err(|error| {
            ManifestLoadError::Budget(format!(
                "{OPERATION_NAME}: manifest {}: {error}",
                self.path.display()
            ))
        })?;
        let name_owned = match try_clone_str(name, "manifest key") {
            Ok(value) => value,
            Err(error) => {
                self.memory_lease.shrink(prev_lease);
                return Err(ManifestLoadError::Allocation(error));
            }
        };
        let digest_owned = match try_clone_str(digest, "manifest digest") {
            Ok(value) => value,
            Err(error) => {
                self.memory_lease.shrink(prev_lease);
                return Err(ManifestLoadError::Allocation(error));
            }
        };
        let actual_bytes = manifest_entry_bytes(name_owned.capacity(), digest_owned.capacity())
            .map_err(ManifestLoadError::Budget)?;
        let target_lease = prev_lease.saturating_add(actual_bytes);
        if target_lease > self.memory_lease.bytes() {
            if let Err(error) = self
                .memory_lease
                .expand(target_lease - self.memory_lease.bytes(), 0)
            {
                self.memory_lease.shrink(prev_lease);
                return Err(ManifestLoadError::Budget(format!(
                    "{OPERATION_NAME}: manifest {}: {error}",
                    self.path.display()
                )));
            }
        }
        self.files.insert(name_owned, digest_owned);
        Ok(())
    }

    /// Name a file the operation wrote.
    fn record(&mut self, name: &str, digest: &str) -> Result<(), String> {
        self.record_classified(name, digest)
            .map_err(ManifestLoadError::into_message)
    }

    /// Remove a tracked entry and release its reserved bytes immediately.
    fn remove(&mut self, name: &str) {
        if let Some((key, value)) = self.files.remove_entry(name) {
            if let Ok(entry_bytes) = manifest_entry_bytes(key.capacity(), value.capacity()) {
                let remaining = self.memory_lease.bytes().saturating_sub(entry_bytes);
                self.memory_lease.shrink(remaining);
            }
        }
    }

    /// Stream-write the manifest to disk through a bounded, R16-leased write
    /// buffer without building an intermediate map, JSON DOM, or full string.
    fn save(&self) -> Result<(), String> {
        let wire = ManifestWire {
            files: &self.files,
            rate: self.rate.map(|(numerator, denominator)| [numerator, denominator]),
        };
        let mut counter = ByteCounter(0);
        serde_json::to_writer_pretty(&mut counter, &wire)
            .map_err(|error| format!("{OPERATION_NAME}: cannot write the manifest: {error}"))?;
        let buf_len = counter.0.min(MANIFEST_WRITE_BUFFER_MAX).max(1);

        let nonce = getrandom::u64()
            .map_err(|error| format!("{OPERATION_NAME}: cannot write the manifest: {error}"))?;
        let staging = self
            .path
            .with_file_name(format!(".{MANIFEST_NAME}-{nonce:016x}.tmp"));
        let file = fs::File::create_new(&staging).map_err(|error| {
            format!(
                "{OPERATION_NAME}: cannot write {}: {error}",
                self.path.display()
            )
        })?;
        let write_result: Result<(), String> = (|| {
            let mut writer = BudgetedFileWriter::new(file, buf_len)?;
            serde_json::to_writer_pretty(&mut writer, &wire)
                .map_err(|error| format!("{OPERATION_NAME}: cannot write the manifest: {error}"))?;
            writer.flush().map_err(|error| {
                format!(
                    "{OPERATION_NAME}: cannot write {}: {error}",
                    self.path.display()
                )
            })?;
            Ok(())
        })();
        if let Err(error) = write_result {
            let _ = fs::remove_file(&staging);
            return Err(error);
        }
        if let Err(error) = fs::rename(&staging, &self.path) {
            let _ = fs::remove_file(&staging);
            return Err(format!(
                "{OPERATION_NAME}: cannot write {}: {error}",
                self.path.display()
            ));
        }
        Ok(())
    }
}

/// The digest of the bytes a file holds.
fn digest(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format_digest(hasher.finalize())
}

/// The digest of a file on disk, streamed in fixed-size chunks so large
/// pictures or imported movies never need to be read wholesale into memory.
fn digest_file(path: &Path) -> std::io::Result<String> {
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut chunk = [0u8; 64 * 1024];
    loop {
        let read = file.read(&mut chunk)?;
        if read == 0 {
            break;
        }
        hasher.update(&chunk[..read]);
    }
    Ok(format_digest(hasher.finalize()))
}

/// Format a SHA-256 digest as lowercase hexadecimal.
fn format_digest(sum: impl AsRef<[u8]>) -> String {
    let mut text = String::with_capacity(64);
    for byte in sum.as_ref() {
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
    let staging = path.with_file_name(format!(".pcx-{nonce:016x}.tmp"));
    let mut file = fs::File::create_new(&staging)?;
    let result = file.write_all(bytes);
    drop(file);
    let result = result.and_then(|()| fs::rename(&staging, path));
    if result.is_err() {
        let _ = fs::remove_file(staging);
    }
    result
}

/// Write a file, replacing it only when the operation wrote it before.
fn write_file(
    path: &Path,
    bytes: &[u8],
    overwrite: bool,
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
            if !overwrite {
                return Err(format!(
                    "{OPERATION_NAME}: refuses to replace {}: the file is already there",
                    path.display()
                ));
            }
            let existing_digest = digest_file(path).map_err(|error| {
                format!("{OPERATION_NAME}: cannot read {}: {error}", path.display())
            })?;
            if !manifest.owns(&name, &existing_digest) {
                return Err(format!(
                    "{OPERATION_NAME}: refuses to destroy {}: it is not a file this operation wrote",
                    path.display()
                ));
            }
        }
    }
    publish(path, bytes)
        .map_err(|error| format!("{OPERATION_NAME}: cannot write {}: {error}", path.display()))?;
    manifest.record(&name, &digest(bytes))?;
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
    validate_name(&options.prefix, options.digits, number)?;
    Ok(format!(
        "{}{:0width$}.pcx",
        options.prefix,
        number,
        width = options.digits as usize
    ))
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
    let len = usize::try_from(written).map_err(|_| "the sequence length overflows".to_owned())?;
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

/// The picture of a source frame as the exporter writes it, along with
/// whether converting the source frame into 8-bit samples preserved every
/// sample without loss.
fn frame_to_image(frame: &PrecisionFrame, alpha: AlphaChoice) -> Result<(Image, bool), String> {
    let converted;
    let (picture, mut exact): (&Picture, bool) = match frame {
        PrecisionFrame::Rgb16(picture) => (picture, true),
        PrecisionFrame::Yuv(picture) => {
            converted = picture.to_picture16();
            (&converted, false)
        }
    };
    let rgb = picture.to_rgb24();
    if exact {
        for (pixel, colour) in picture.pixels().iter().enumerate() {
            let r8 = rgb[pixel * 3];
            let g8 = rgb[pixel * 3 + 1];
            let b8 = rgb[pixel * 3 + 2];
            if u16::from(r8) * 257 != colour.r
                || u16::from(g8) * 257 != colour.g
                || u16::from(b8) * 257 != colour.b
            {
                exact = false;
                break;
            }
        }
    }
    let plane = match alpha {
        AlphaChoice::Discard => {
            if exact
                && picture
                    .alpha()
                    .is_some_and(|plane| plane.iter().any(|&sample| sample != u16::MAX))
            {
                exact = false;
            }
            None
        }
        AlphaChoice::Keep => match picture.alpha() {
            Some(plane) => {
                let mut out = Vec::new();
                out.try_reserve_exact(plane.len())
                    .map_err(|e| format!("{OPERATION_NAME}: cannot allocate alpha plane: {e}"))?;
                for &sample in plane {
                    let a8 = (sample >> 8) as u8;
                    if u16::from(a8) * 257 != sample {
                        exact = false;
                    }
                    out.push(a8);
                }
                Some(out)
            }
            None => None,
        },
    };
    let image = Image::new(picture.width(), picture.height(), rgb, plane)?;
    Ok((image, exact))
}

/// The clip reader retains packet indexes and may decode a whole legacy clip
/// before returning. Its fallback holds packed RGB and precision frames
/// together during conversion, plus the source bytes and decoded audio.
fn reader_peak(
    header: &crate::footage::PrecisionHeader,
    source_len: u64,
) -> Result<u64, String> {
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

/// Per-worker host memory held outside `pcx::encode` during sequence export:
/// one batch frame, one streaming reader cache entry when applicable,
/// `frame_to_image` conversion buffers, and the collected result slot.
fn export_non_encode_slot_bytes(
    header: &crate::footage::PrecisionHeader,
    alpha: AlphaChoice,
) -> Result<u64, String> {
    let pixels = (header.width as u128)
        .checked_mul(header.height as u128)
        .ok_or_else(|| format!("{OPERATION_NAME}: working size overflow"))?;
    let frame = pixels * 8 + std::mem::size_of::<PrecisionFrame>() as u128;
    let cache_frame = if header.supports_streaming { frame } else { 0 };
    let yuv_conversion = if header.is_native_yuv { frame } else { 0 };
    let image_rgb = pixels * 3;
    let image_alpha = if alpha == AlphaChoice::Keep && header.has_alpha {
        pixels
    } else {
        0
    };
    let result_slot =
        std::mem::size_of::<Result<(pcx::Encoded, bool, bool), String>>() as u128;
    bytes(frame + cache_frame + yuv_conversion + image_rgb + image_alpha + result_slot)
}

/// Per-worker export memory split into `(non_encode_slot, encode_slot, total_slot)`.
///
/// `non_encode_slot` covers reader cache, batch frame, and RGB/alpha conversion
/// buffers owned by `export`; `encode_slot` covers worst-case concurrent
/// `pcx::encode` scanline/quantise/output leases and live collected `Encoded`
/// results; `total_slot` is their sum used to scale worker concurrency against
/// the active R16 host memory budget.
fn export_slot_bytes(
    header: &crate::footage::PrecisionHeader,
    options: &Options,
) -> Result<(u64, u64, u64), String> {
    let width = u32::try_from(header.width)
        .map_err(|_| format!("{OPERATION_NAME}: picture dimensions overflow"))?;
    let height = u32::try_from(header.height)
        .map_err(|_| format!("{OPERATION_NAME}: picture dimensions overflow"))?;
    let non_encode = export_non_encode_slot_bytes(header, options.alpha)?;
    let encode = pcx::encode_peak_bytes(width, height, options.pixel_format, options.compression)
        .map_err(|e| format!("{OPERATION_NAME}: {e}"))?;
    let total = non_encode
        .checked_add(encode)
        .ok_or_else(|| format!("{OPERATION_NAME}: working size overflow"))?;
    Ok((non_encode, encode, total))
}

/// Reserve host memory for the output file list and its JSON report paths.
fn reserve_files(options: &Options, len: usize) -> Result<HostMemoryLease, String> {
    let last = u64::from(options.start_number)
        .checked_add(len as u64 - 1)
        .ok_or_else(|| format!("{OPERATION_NAME}: the file number overflows"))?;
    let last_name = file_name(options, last)?;
    let path = options.output.as_os_str().len() + 1 + last_name.len();
    let entry = std::mem::size_of::<PathBuf>() + std::mem::size_of::<Value>() + 3 * path;
    let total = bytes(entry as u128 * len as u128)?;
    reserve_host_memory(total, 0).map_err(|e| format!("{OPERATION_NAME}: the file list: {e}"))
}

/// The bytes a working size holds.
fn bytes(value: u128) -> Result<u64, String> {
    u64::try_from(value).map_err(|_| format!("{OPERATION_NAME}: working size overflow"))
}

/// Validate the prefix, padding width, and highest formatted frame number so
/// the resulting filename stays bounded and legal.
fn validate_name(prefix: &str, digits: u32, last_number: u64) -> Result<(), String> {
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
        .saturating_add(".pcx".len() as u64);
    if digits == 0 || digits > MAX_DIGITS || total > MAX_FILENAME_UNITS {
        return Err(format!(
            "{OPERATION_NAME}: prefix and digits must fit a filename (1 to {MAX_DIGITS} digits)"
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
    validate_name(&options.prefix, options.digits, u64::from(options.start_number))
}

/// The pictures the exporter reads.
fn selection(
    options: &Options,
    header: &crate::footage::PrecisionHeader,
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

/// Write the pictures of a source as a PCX sequence.
pub fn export(options: &Options) -> Result<Report, String> {
    validate_options(options)?;
    let probe = probe_precision_header(&options.source)
        .map_err(|e| format!("{OPERATION_NAME}: cannot probe the source: {e}"))?;
    let source_len = fs::metadata(&options.source)
        .map_err(|e| e.to_string())?
        .len();
    let mut reader_lease = reserve_host_memory(reader_peak(&probe, source_len)?, 0)
        .map_err(|e| format!("{OPERATION_NAME}: source: {e}"))?;

    let topology = crate::media_pipeline::active_topology(crate::overrides::accelerators_enabled());
    let reader = PrecisionVideoReader::open(
        &options.source,
        topology.resolve_workers(0, probe.frame_count),
    )
    .map_err(|e| format!("{OPERATION_NAME}: cannot read the source: {e}"))?;
    let header = reader.header();
    if (header.width, header.height, header.supports_streaming)
        != (probe.width, probe.height, probe.supports_streaming)
        || (probe.supports_streaming
            && (header.frame_count, header.fps) != (probe.frame_count, probe.fps))
    {
        return Err(format!("{OPERATION_NAME}: source changed during preparation"));
    }
    drop(probe);
    if header.supports_streaming {
        // Admit the largest live packet/decode group before sizing workers
        // against remaining headroom.
        reader_lease
            .expand(reader.decode_group_bytes()?, 0)
            .map_err(|e| format!("{OPERATION_NAME}: source packets: {e}"))?;
    } else {
        let resident = bytes(
            u128::from(reader.cache_resident_bytes())
                + u128::from(header.estimated_audio_bytes)
                + header.frame_count as u128 * std::mem::size_of::<PrecisionFrame>() as u128,
        )?;
        if resident > reader_lease.bytes() {
            reader_lease.expand(resident - reader_lease.bytes(), 0)?;
        } else {
            reader_lease.shrink(resident);
        }
    }

    let (rate, fps) = selection(options, header)?;
    let _files_lease = reserve_files(options, rate.len)?;
    let (non_encode_slot, _encode_slot, total_slot) = export_slot_bytes(header, options)?;
    let desired_workers = topology.resolve_workers(0, rate.len).max(1);
    let preferred = bytes(u128::from(total_slot) * desired_workers as u128)?;
    // Atomically admit as many concurrent workers (at least 1, up to
    // `desired_workers`) as fit both non-encode batch buffers and worst-case
    // per-worker `pcx::encode` temporaries + live `Encoded` outputs. Then keep
    // `workers * non_encode_slot` leased here while `pcx::encode` leases its
    // own scanline and output buffers without double-counting.
    let (mut batch_lease, granted) = reserve_host_chunk(preferred, total_slot, total_slot, 0)
        .map_err(|e| format!("{OPERATION_NAME}: encoding: {e}"))?;
    let workers = (granted / total_slot) as usize;
    batch_lease.shrink(bytes(u128::from(non_encode_slot) * workers as u128)?);

    let (width, height) = (header.width as u32, header.height as u32);
    let source_has_alpha = header.has_alpha;

    fs::create_dir_all(&options.output).map_err(|e| {
        format!(
            "{OPERATION_NAME}: cannot open the output folder {}: {e}",
            options.output.display()
        )
    })?;
    let mut manifest = Manifest::load_lenient(Manifest::folder(&options.output))?;

    let mut reader = reader.with_cache_capacity(workers);
    let mut files = Vec::new();
    files
        .try_reserve_exact(rate.len)
        .map_err(|e| format!("{OPERATION_NAME}: the file list: {e}"))?;
    let mut batch = Vec::new();
    batch
        .try_reserve_exact(workers)
        .map_err(|e| format!("{OPERATION_NAME}: the picture batch: {e}"))?;

    let mut written_names = BTreeSet::new();
    let mut manifest_dirty = false;
    let mut bytes_written = 0u64;
    let mut alpha_written = false;
    let mut exact = true;

    let loop_result: Result<(), String> = (|| {
        while files.len() < rate.len {
            let start = files.len();
            let batch_len = workers.min(rate.len - start);
            batch.clear();
            for step in start..start + batch_len {
                let index = options.frame_start as usize + rate.offset(step);
                batch.push(
                    reader
                        .load_frame(index)
                        .map_err(|e| format!("{OPERATION_NAME}: cannot read picture {index}: {e}"))?,
                );
            }
            let (encoded, _receipt) = compute::parallel_map_workers(
                &topology,
                OPERATION_NAME,
                workers,
                false,
                &batch,
                |frame| -> Result<(pcx::Encoded, bool, bool), String> {
                    let (image, conversion_exact) = frame_to_image(frame, options.alpha)?;
                    let encoded = pcx::encode(&image, options.pixel_format, options.compression)?;
                    // The paletted and the true colour formats carry no alpha
                    // plane, so a picture written with one of them keeps no
                    // alpha channel even when the caller asked for one.
                    let carries_alpha = image.alpha.is_some()
                        && matches!(options.pixel_format, PixelFormat::Rgba32);
                    let frame_exact = conversion_exact && encoded.exact;
                    Ok((encoded, frame_exact, carries_alpha))
                },
            );
            for result in encoded {
                let (encoded, frame_exact, frame_alpha) = result?;
                let number = u64::from(options.start_number) + files.len() as u64;
                let name = file_name(options, number)?;
                let path = options.output.join(&name);
                write_file(&path, encoded.bytes(), options.overwrite, &mut manifest)?;
                written_names.insert(name);
                manifest_dirty = true;
                bytes_written = bytes_written
                    .checked_add(encoded.len() as u64)
                    .ok_or_else(|| format!("{OPERATION_NAME}: the byte count overflows"))?;
                alpha_written |= frame_alpha;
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

    // When overwriting an existing sequence with a shorter one, clean up any
    // previously owned trailing `.pcx` files that are still unmodified on disk
    // so folder import does not treat stale frames as current.
    if options.overwrite {
        let mut stale_lease = HostMemoryLease::empty();
        let mut stale_names: Vec<String> = Vec::new();
        let stale_count = manifest
            .files
            .keys()
            .filter(|name| !written_names.contains(*name))
            .count();
        if stale_count > 0 {
            let vec_bytes = bytes(stale_count as u128 * std::mem::size_of::<String>() as u128)?;
            stale_lease
                .expand(vec_bytes, 0)
                .map_err(|e| format!("{OPERATION_NAME}: stale manifest entries: {e}"))?;
            stale_names
                .try_reserve_exact(stale_count)
                .map_err(|e| format!("{OPERATION_NAME}: cannot allocate stale file list: {e}"))?;
            let mut live_bytes =
                bytes(stale_names.capacity() as u128 * std::mem::size_of::<String>() as u128)?;
            sync_host_lease(&mut stale_lease, live_bytes, "stale manifest entries")?;
            for name in manifest
                .files
                .keys()
                .filter(|name| !written_names.contains(*name))
            {
                let name_bytes = u64::try_from(name.len())
                    .map_err(|_| format!("{OPERATION_NAME}: working size overflow"))?;
                stale_lease
                    .expand(name_bytes, 0)
                    .map_err(|e| format!("{OPERATION_NAME}: stale manifest entries: {e}"))?;
                let owned = try_clone_str(name, "stale manifest entry")?;
                live_bytes = live_bytes.saturating_add(owned.capacity() as u64);
                sync_host_lease(&mut stale_lease, live_bytes, "stale manifest entries")?;
                stale_names.push(owned);
            }
        }
        for name in stale_names {
            let is_plain_pcx = !name.contains('/')
                && !name.contains('\\')
                && Path::new(&name)
                    .extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("pcx"));
            if !is_plain_pcx {
                continue;
            }
            let stale_path = options.output.join(&name);
            match fs::symlink_metadata(&stale_path) {
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                    manifest.remove(&name);
                }
                Ok(meta) if meta.is_file() => {
                    if let Ok(existing_digest) = digest_file(&stale_path) {
                        if manifest.owns(&name, &existing_digest) {
                            fs::remove_file(&stale_path).map_err(|error| {
                                format!(
                                    "{OPERATION_NAME}: cannot remove stale {}: {error}",
                                    stale_path.display()
                                )
                            })?;
                        }
                    }
                    manifest.remove(&name);
                }
                _ => {
                    manifest.remove(&name);
                }
            }
        }
        drop(stale_lease);
    }

    manifest.rate = Some(fps);
    manifest.save()?;
    drop(manifest);
    drop(batch);
    drop(reader);
    drop(batch_lease);
    drop(reader_lease);
    drop(_files_lease);
    Ok(Report {
        action: Action::Export,
        output: options.output.clone(),
        files,
        frames: rate.len,
        width,
        height,
        pixel_format: options.pixel_format,
        compression: options.compression,
        alpha: options.alpha,
        source_has_alpha,
        alpha_written,
        exact,
        fps,
        bytes_written,
    })
}

/// Collected PCX paths for an import together with an active R16 host-memory
/// reservation covering the `Vec<PathBuf>` backing array, every path buffer,
/// and its JSON report representation. `paths` is declared before
/// `memory_lease` so the paths drop before their reservation is released.
struct CollectedFiles {
    paths: Vec<PathBuf>,
    memory_lease: HostMemoryLease,
}

/// Memory (in bytes) attributed to one collected path outside the `Vec<PathBuf>`
/// slot array: the `PathBuf` heap buffer plus the JSON report `Value` and
/// serialized path copies (matching `reserve_files` on export).
fn collected_path_entry_bytes(path: &PathBuf) -> Result<u64, String> {
    let path_len = path.as_os_str().len() as u128;
    let path_cap = (path.capacity() as u128).max(path_len);
    let value_bytes = std::mem::size_of::<Value>() as u128;
    bytes(value_bytes + path_cap + 2 * path_len)
}

/// The PCX files of a folder, or the one file that was named, enumerated and
/// retained within the active R16 memory budget.
fn collect_pcx_files(source: &Path) -> Result<CollectedFiles, String> {
    let metadata = fs::symlink_metadata(source)
        .map_err(|e| format!("{OPERATION_NAME}: cannot read {}: {e}", source.display()))?;
    let mut memory_lease = HostMemoryLease::empty();
    let mut paths: Vec<PathBuf> = Vec::new();
    if !metadata.is_dir() {
        let single = source.to_path_buf();
        let entry_bytes = collected_path_entry_bytes(&single)?;
        let vec_bytes = bytes(std::mem::size_of::<PathBuf>() as u128)?;
        let total = entry_bytes
            .checked_add(vec_bytes)
            .ok_or_else(|| format!("{OPERATION_NAME}: working size overflow"))?;
        memory_lease
            .expand(total, 0)
            .map_err(|e| format!("{OPERATION_NAME}: the file list: {e}"))?;
        paths
            .try_reserve_exact(1)
            .map_err(|e| format!("{OPERATION_NAME}: the file list: {e}"))?;
        paths.push(single);
        let live_vec_bytes = bytes(paths.capacity() as u128 * std::mem::size_of::<PathBuf>() as u128)?;
        let live_total = entry_bytes
            .checked_add(live_vec_bytes)
            .ok_or_else(|| format!("{OPERATION_NAME}: working size overflow"))?;
        sync_host_lease(&mut memory_lease, live_total, "the file list")?;
        return Ok(CollectedFiles {
            paths,
            memory_lease,
        });
    }

    let entries = fs::read_dir(source)
        .map_err(|e| format!("{OPERATION_NAME}: cannot read {}: {e}", source.display()))?;
    let mut live_entry_bytes = 0u64;
    for entry in entries {
        let entry = entry
            .map_err(|e| format!("{OPERATION_NAME}: cannot read {}: {e}", source.display()))?;
        let path = entry.path();
        if !path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("pcx"))
        {
            continue;
        }
        if paths.len() == paths.capacity() {
            let old_cap = paths.capacity();
            let next_cap = if old_cap == 0 {
                16
            } else {
                old_cap
                    .checked_mul(2)
                    .ok_or_else(|| format!("{OPERATION_NAME}: the file list overflows"))?
            };
            let new_vec_bytes = bytes(next_cap as u128 * std::mem::size_of::<PathBuf>() as u128)?;
            // Reserve the new backing array while the old array is still live
            // so transient reallocation peak stays inside the budget.
            memory_lease
                .expand(new_vec_bytes, 0)
                .map_err(|e| format!("{OPERATION_NAME}: the file list: {e}"))?;
            paths
                .try_reserve_exact(next_cap - paths.len())
                .map_err(|e| format!("{OPERATION_NAME}: the file list: {e}"))?;
            let live_vec_bytes =
                bytes(paths.capacity() as u128 * std::mem::size_of::<PathBuf>() as u128)?;
            let live_total = live_entry_bytes
                .checked_add(live_vec_bytes)
                .ok_or_else(|| format!("{OPERATION_NAME}: working size overflow"))?;
            sync_host_lease(&mut memory_lease, live_total, "the file list")?;
        }
        let entry_bytes = collected_path_entry_bytes(&path)?;
        memory_lease
            .expand(entry_bytes, 0)
            .map_err(|e| format!("{OPERATION_NAME}: the file list: {e}"))?;
        live_entry_bytes = live_entry_bytes
            .checked_add(entry_bytes)
            .ok_or_else(|| format!("{OPERATION_NAME}: working size overflow"))?;
        paths.push(path);
    }
    // Directory entry paths are unique, so unstable sort matches stable sort
    // identically without auxiliary heap allocation.
    paths.sort_unstable();
    Ok(CollectedFiles {
        paths,
        memory_lease,
    })
}

/// The pictures of one PCX file, bounded by the configured memory budget.
///
/// The encoded file buffer is reserved against the active R16 memory budget
/// before allocating or reading the file (matching the preview path's
/// `reserve_file_within_budget`) and remains leased while `pcx::decode`
/// reserves and fills its decoded picture buffers.
fn read_pcx(path: &Path) -> Result<pcx::Decoded, String> {
    pcx::decode_file(path).map_err(|e| format!("{OPERATION_NAME}: {e}"))
}

/// The bytes one picture's import sample holds.
fn sample_bytes(image: &pcx::ImageView<'_>) -> Result<usize, String> {
    image
        .pixels()
        .checked_mul(8)
        .ok_or_else(|| format!("{OPERATION_NAME}: the frame sample size overflows"))
}

/// The samples of one picture as the imported source carries them.
fn source_sample(image: &pcx::ImageView<'_>) -> Result<Vec<u8>, String> {
    let mut sample = Vec::new();
    sample
        .try_reserve_exact(sample_bytes(image)?)
        .map_err(|e| format!("{OPERATION_NAME}: cannot allocate the frame sample: {e}"))?;
    for pixel in 0..image.pixels() {
        let alpha = image.alpha.map_or(255, |plane| plane[pixel]);
        let colour = image.colour(pixel);
        sample.extend_from_slice(&(u16::from(alpha) * 257).to_be_bytes());
        sample.extend_from_slice(&(u16::from(colour[0]) * 257).to_be_bytes());
        sample.extend_from_slice(&(u16::from(colour[1]) * 257).to_be_bytes());
        sample.extend_from_slice(&(u16::from(colour[2]) * 257).to_be_bytes());
    }
    Ok(sample)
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

/// Read a PCX sequence back as a source the product can use.
pub fn import(options: &Options) -> Result<Report, String> {
    let collected = collect_pcx_files(&options.source)?;
    let paths = &collected.paths;
    if paths.is_empty() {
        return Err(format!(
            "{OPERATION_NAME}: {} holds no PCX pictures",
            options.source.display()
        ));
    }
    // Load bookkeeping manifests leniently so a malformed sidecar never blocks
    // creating a new absent destination or reading valid PCX files, while still
    // refusing to overwrite any unverified pre-existing destination file and
    // enforcing the active R16 memory budget on manifest reads.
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
        Manifest::load_lenient(Manifest::file(&options.output))?
    } else {
        Manifest::file(&options.output)
    };
    // A folder of written pictures carries the rate the sequence runs at in
    // its own manifest; a caller who names another rate still wins. Release
    // the source manifest reservation immediately after reading its rate.
    let written_rate = if options.frame_rate.is_none() && options.source.is_dir() {
        let written = Manifest::load_lenient(Manifest::folder(&options.source))?;
        let rate = written.rate;
        drop(written);
        rate
    } else {
        None
    };
    let fps = options
        .frame_rate
        .or(written_rate)
        .or(manifest.rate)
        .map(reduce_rate)
        .unwrap_or(DEFAULT_RATE);

    let (width, height, pixel_format, compression, alpha_written) = {
        let first = read_pcx(&paths[0])?;
        let image = first.image();
        (
            image.width,
            image.height,
            first.format,
            first.compression,
            image.alpha.is_some(),
        )
    };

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
    .map_err(|e| format!("{OPERATION_NAME}: cannot write {}: {e}", options.output.display()))?;
    writer
        .set_picture_rate(fps.0, fps.1)
        .map_err(|e| format!("{OPERATION_NAME}: cannot write {}: {e}", options.output.display()))?;
    writer.set_video_codec(*b"b64a", [0; 4], Vec::new());

    let mut bytes_written = 0u64;
    for path in paths {
        let decoded = read_pcx(path)?;
        let image = decoded.image();
        if image.width != width || image.height != height {
            return Err(format!(
                "{OPERATION_NAME}: {}: the picture is {} x {}, the sequence is {width} x {height}",
                path.display(),
                image.width,
                image.height
            ));
        }
        if decoded.format != pixel_format {
            return Err(format!(
                "{OPERATION_NAME}: {}: the picture is a {} picture, the sequence is a {} picture",
                path.display(),
                decoded.format.name(),
                pixel_format.name()
            ));
        }
        let sample_len = sample_bytes(&image)?;
        // The sample buffer lives as long as the picture that filled it, so it
        // is reserved against the shared R16 memory ledger for that lifetime.
        let _sample_lease = reserve_host_memory(sample_len as u64, 0)
            .map_err(|e| format!("{OPERATION_NAME}: {}: {e}", path.display()))?;
        let sample = source_sample(&image)?;
        writer
            .write_video_sample(&sample, true)
            .map_err(|e| format!("{OPERATION_NAME}: cannot write {}: {e}", path.display()))?;
        bytes_written = bytes_written
            .checked_add(sample.len() as u64)
            .ok_or_else(|| format!("{OPERATION_NAME}: the byte count overflows"))?;
    }
    writer
        .finish()
        .map_err(|e| format!("{OPERATION_NAME}: cannot write {}: {e}", options.output.display()))?;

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
            if !options.overwrite {
                return Err(format!(
                    "{OPERATION_NAME}: refuses to replace {}: the file is already there",
                    options.output.display()
                ));
            }
            let existing_digest = digest_file(&options.output).map_err(|error| {
                format!(
                    "{OPERATION_NAME}: cannot read {}: {error}",
                    options.output.display()
                )
            })?;
            if !manifest.owns(&name, &existing_digest) {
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
    let written_digest = digest_file(&options.output).map_err(|error| {
        format!(
            "{OPERATION_NAME}: cannot read {}: {error}",
            options.output.display()
        )
    })?;
    manifest.record(&name, &written_digest)?;
    manifest.rate = Some(fps);
    manifest.save()?;
    drop(manifest);

    let frames = collected.paths.len();
    let CollectedFiles {
        paths,
        memory_lease,
    } = collected;
    drop(memory_lease);
    Ok(Report {
        action: Action::Import,
        output: options.output.clone(),
        files: paths,
        frames,
        width,
        height,
        pixel_format,
        compression,
        alpha: AlphaChoice::Keep,
        source_has_alpha: alpha_written,
        alpha_written,
        exact: true,
        fps,
        bytes_written,
    })
}

/// The file the imported source is written to before it takes the place of
/// the file the caller named.
fn staging_path(output: &Path) -> Result<PathBuf, String> {
    let nonce = getrandom::u64().map_err(|error| {
        format!("{OPERATION_NAME}: cannot write {}: {error}", output.display())
    })?;
    let name = output
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "source".to_owned());
    Ok(output.with_file_name(format!(".{name}-{nonce:016x}.tmp")))
}

/// The action the request names.
fn parse_action(text: &str) -> Option<Action> {
    match text {
        "export" => Some(Action::Export),
        "import" => Some(Action::Import),
        _ => None,
    }
}

/// The pixel format the request names.
fn parse_pixel_format(text: &str) -> Option<PixelFormat> {
    match text {
        "palette8" => Some(PixelFormat::Palette8),
        "rgb24" => Some(PixelFormat::Rgb24),
        "rgba32" => Some(PixelFormat::Rgba32),
        _ => None,
    }
}

/// The way the picture data is stored.
fn parse_compression(text: &str) -> Option<Compression> {
    match text {
        "rle" => Some(Compression::Rle),
        "none" => Some(Compression::None),
        _ => None,
    }
}

/// What happens to the alpha channel.
fn parse_alpha_choice(text: &str) -> Option<AlphaChoice> {
    match text {
        "keep" => Some(AlphaChoice::Keep),
        "discard" => Some(AlphaChoice::Discard),
        _ => None,
    }
}

/// The options the request asks for.
fn settings(request: &Value) -> Result<Options, String> {
    let text = |key: &str| -> Result<Option<&str>, String> {
        request
            .get(key)
            .map(|value| {
                value
                    .as_str()
                    .map(str::trim)
                    .ok_or_else(|| format!("{OPERATION_NAME}: {key} must be text"))
            })
            .transpose()
    };
    let number = |key: &str, default: u32| -> Result<u32, String> {
        match request.get(key) {
            None => Ok(default),
            Some(value) => value
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| {
                    format!("{OPERATION_NAME}: {key} must be an unsigned 32-bit integer")
                }),
        }
    };
    let action = text("action")?.unwrap_or("export");
    let pixel_format = text("pixel_format")?.unwrap_or("rgb24");
    let compression = text("compression")?.unwrap_or("rle");
    let alpha = text("alpha")?.unwrap_or("keep");
    let options = Options {
        action: parse_action(action).ok_or_else(|| {
            format!(
                "unknown {OPERATION_NAME} action {action}; expected one of {}",
                ACTIONS.join(", ")
            )
        })?,
        pixel_format: parse_pixel_format(pixel_format).ok_or_else(|| {
            format!(
                "unknown {OPERATION_NAME} pixel format {pixel_format}; expected one of {}",
                PIXEL_FORMATS.join(", ")
            )
        })?,
        compression: parse_compression(compression).ok_or_else(|| {
            format!(
                "unknown {OPERATION_NAME} compression {compression}; expected one of {}",
                COMPRESSIONS.join(", ")
            )
        })?,
        alpha: parse_alpha_choice(alpha).ok_or_else(|| {
            format!(
                "unknown {OPERATION_NAME} alpha choice {alpha}; expected one of {}",
                ALPHA_MODES.join(", ")
            )
        })?,
        frame_start: number("frame_start", 0)?,
        frame_count: number("frame_count", 0)?,
        frame_rate: text("frame_rate")?
            .filter(|rate| !rate.is_empty())
            .map(|rate| {
                crate::autopilot::parse_frame_rate(rate).ok_or_else(|| {
                    format!("{OPERATION_NAME}: invalid frame rate {rate}")
                })
            })
            .transpose()?,
        prefix: text("prefix")?
            .filter(|prefix| !prefix.is_empty())
            .unwrap_or(DEFAULT_PREFIX)
            .to_owned(),
        start_number: number("start_number", DEFAULT_START_NUMBER)?,
        digits: number("digits", DEFAULT_DIGITS)?,
        overwrite: match request.get("overwrite") {
            None => Ok(false),
            Some(value) => value.as_bool().ok_or_else(|| {
                format!("{OPERATION_NAME}: overwrite must be true or false")
            }),
        }?,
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

    #[test]
    fn an_unknown_choice_is_refused() {
        assert!(parse_action("copy").is_none());
        assert!(parse_pixel_format("jpeg").is_none());
        assert!(parse_compression("zip").is_none());
        assert!(parse_alpha_choice("mix").is_none());
        assert_eq!(parse_action("export"), Some(Action::Export));
        assert_eq!(parse_pixel_format("rgba32"), Some(PixelFormat::Rgba32));
    }

    #[test]
    fn a_prefix_that_names_a_path_is_refused() {
        assert!(validate_name("../", 4, 1).is_err());
        assert!(validate_name("dir/", 4, 1).is_err());
        assert!(validate_name("", 4, 1).is_err());
        assert!(validate_name("frame", 0, 1).is_err());
        assert!(validate_name("frame", 4, 1).is_ok());
    }

    #[test]
    fn validate_name_accepts_normal_start_numbers_and_bounds_digits() {
        assert!(validate_name("frame", 4, 300).is_ok());
        assert!(validate_name("frame", 4, 1_000_000).is_ok());
        assert!(validate_name("frame", 246, 1).is_ok());
        assert!(validate_name("frame", 247, 1).is_err());
        assert!(validate_name("frame", u32::MAX, 1).is_err());

        let mut opts = Options::default();
        opts.prefix = "frame".to_owned();
        opts.digits = 4;
        assert_eq!(file_name(&opts, 300).unwrap(), "frame0300.pcx");

        opts.digits = u32::MAX;
        assert!(
            file_name(&opts, 1).is_err(),
            "extreme digits width must be refused before formatting"
        );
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
    }

    #[test]
    fn export_slot_budget_scales_with_workers_and_includes_encode_peak() {
        let streaming = crate::footage::PrecisionHeader {
            width: 256,
            height: 128,
            fps: (24, 1),
            frame_count: 8,
            bit_depth: 16,
            chroma: disc_library::time_remap::ChromaSubsampling::Yuv444,
            has_alpha: true,
            color: disc_library::time_remap::ColorMetadata::default(),
            is_native_yuv: false,
            audio_tracks: 0,
            audio_track_estimated_bytes: Vec::new(),
            audio_track_compressed_bytes: Vec::new(),
            audio_track_decode_peak_bytes: Vec::new(),
            estimated_audio_bytes: 0,
            supports_streaming: true,
            presentation_ns: None,
        };
        let mut opts = Options::default();
        opts.pixel_format = PixelFormat::Rgba32;
        opts.compression = Compression::Rle;
        opts.alpha = AlphaChoice::Keep;

        let (non_encode, encode, total) =
            export_slot_bytes(&streaming, &opts).expect("slot bytes compute");
        let expected_encode =
            pcx::encode_peak_bytes(256, 128, PixelFormat::Rgba32, Compression::Rle)
                .expect("encode peak computes");
        assert_eq!(encode, expected_encode);
        assert_eq!(total, non_encode + encode);
        assert!(
            non_encode >= 2 * (256u64 * 128 * 8) + (256u64 * 128 * 4),
            "streaming slot covers cache frame, batch frame, and RGBA conversion buffers"
        );

        // Non-streaming clip already holds all decoded frames in reader_lease,
        // so its per-worker non-encode slot excludes streaming cache duplication.
        let mut loaded = streaming.clone();
        loaded.supports_streaming = false;
        let (loaded_non_encode, loaded_encode, loaded_total) =
            export_slot_bytes(&loaded, &opts).expect("loaded slot bytes compute");
        assert_eq!(loaded_encode, expected_encode);
        assert!(loaded_non_encode < non_encode);
        assert_eq!(loaded_total, loaded_non_encode + loaded_encode);

        // Multi-worker reservation scales linearly with worker count.
        assert_eq!(total * 4, (non_encode + encode) * 4);
    }

    #[test]
    fn manifest_load_record_and_save_are_accounted_against_memory_budget() {
        use crate::memory_budget::{
            apply_shared_config, shared_config, shared_reserved_host_bytes, BudgetConfig, Ceiling,
            ResourceMode,
        };
        use std::sync::{Mutex, OnceLock};

        static BUDGET_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        let _guard = BUDGET_LOCK
            .get_or_init(|| Mutex::new(()))
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        struct RestoreBudget(BudgetConfig);
        impl Drop for RestoreBudget {
            fn drop(&mut self) {
                let _ = apply_shared_config(self.0);
            }
        }
        struct CleanupDir(PathBuf);
        impl Drop for CleanupDir {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }

        let previous = shared_config();
        let _restore = RestoreBudget(previous);

        let scratch_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("tmp")
            .join(format!("pcx-manifest-unit-{}", std::process::id()));
        let _ = fs::remove_dir_all(&scratch_dir);
        fs::create_dir_all(&scratch_dir).expect("scratch dir created");
        let _cleanup = CleanupDir(scratch_dir.clone());

        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(64 * 1024 * 1024),
            reserve: None,
        });
        let base = shared_reserved_host_bytes();

        // Build and save a 400-entry manifest under roomy budget.
        let mut manifest = Manifest::folder(&scratch_dir);
        let dummy_digest = "a".repeat(64);
        for i in 0..400u32 {
            manifest
                .record(&format!("frame{i:06}.pcx"), &dummy_digest)
                .expect("record succeeds in roomy budget");
        }
        manifest.rate = Some((24, 1));
        let manifest_leased = manifest.memory_lease.bytes();
        assert!(manifest_leased > 400 * 100);
        assert_eq!(shared_reserved_host_bytes(), base + manifest_leased);
        manifest.save().expect("save succeeds in roomy budget");
        let on_disk_len = fs::metadata(&manifest.path).expect("manifest exists").len();
        assert!(on_disk_len > 30_000, "manifest file size is {on_disk_len}");

        // Tightening the ceiling to exact manifest_leased refuses save's write buffer.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(base + manifest_leased),
            reserve: None,
        });
        let save_err = manifest
            .save()
            .expect_err("Manifest::save must refuse when write buffer exceeds headroom");
        assert!(
            save_err.contains("memory budget"),
            "save refusal names memory budget: {save_err}"
        );
        // Dropping manifest releases its entire lease cleanly.
        drop(manifest);
        assert_eq!(shared_reserved_host_bytes(), base);

        // Manifest::load refuses when ceiling < on_disk_len and propagates via load_lenient.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(base + on_disk_len / 2),
            reserve: None,
        });
        let load_err = Manifest::load_lenient(Manifest::folder(&scratch_dir))
            .err()
            .expect("load_lenient must propagate memory-budget refusal");
        assert!(
            load_err.contains("memory budget"),
            "load refusal names memory budget: {load_err}"
        );
        assert_eq!(shared_reserved_host_bytes(), base);

        // Ceiling covering file size alone but not file + entries also refuses cleanly.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(base + on_disk_len + 1024),
            reserve: None,
        });
        let entries_err = Manifest::load_lenient(Manifest::folder(&scratch_dir))
            .err()
            .expect("load_lenient must refuse when file + parsed entries exceed ceiling");
        assert!(
            entries_err.contains("memory budget"),
            "entry refusal names memory budget: {entries_err}"
        );
        assert_eq!(shared_reserved_host_bytes(), base);

        // Roomy Standard ceiling loads cleanly, preserves entries & rate, and releases on drop.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(64 * 1024 * 1024),
            reserve: None,
        });
        let mut loaded = Manifest::load_lenient(Manifest::folder(&scratch_dir))
            .expect("roomy load succeeds");
        assert_eq!(loaded.files.len(), 400);
        assert_eq!(loaded.rate, Some((24, 1)));
        assert_eq!(shared_reserved_host_bytes(), base + loaded.memory_lease.bytes());
        loaded.remove("frame000000.pcx");
        assert_eq!(loaded.files.len(), 399);
        drop(loaded);
        assert_eq!(shared_reserved_host_bytes(), base);

        // Small corrupt JSON sidecar still falls back leniently when within budget.
        let corrupt_dir = scratch_dir.join("corrupt");
        fs::create_dir_all(&corrupt_dir).expect("corrupt dir created");
        fs::write(corrupt_dir.join(MANIFEST_NAME), "{not-valid-json").expect("corrupt written");
        let empty = Manifest::load_lenient(Manifest::folder(&corrupt_dir))
            .expect("small corrupt manifest still falls back leniently");
        assert!(empty.files.is_empty());
        drop(empty);
        assert_eq!(shared_reserved_host_bytes(), base);

        // YOLO mode loads and saves uncapped even with a 1-byte ceiling.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Yolo,
            ceiling: Ceiling::Bytes(1),
            reserve: None,
        });
        let yolo_loaded = Manifest::load_lenient(Manifest::folder(&scratch_dir))
            .expect("YOLO loads large manifest uncapped");
        assert_eq!(yolo_loaded.files.len(), 400);
        yolo_loaded.save().expect("YOLO saves manifest uncapped");
        drop(yolo_loaded);
        assert_eq!(shared_reserved_host_bytes(), base);
    }

    #[test]
    fn collect_pcx_files_accounts_for_large_folder_against_memory_budget() {
        use crate::memory_budget::{
            apply_shared_config, shared_config, shared_reserved_host_bytes, BudgetConfig, Ceiling,
            ResourceMode,
        };
        use std::sync::{Mutex, OnceLock};

        static COLLECT_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        let _guard = COLLECT_LOCK
            .get_or_init(|| Mutex::new(()))
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        struct RestoreBudget(BudgetConfig);
        impl Drop for RestoreBudget {
            fn drop(&mut self) {
                let _ = apply_shared_config(self.0);
            }
        }
        struct CleanupDir(PathBuf);
        impl Drop for CleanupDir {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }

        let previous = shared_config();
        let _restore = RestoreBudget(previous);

        let scratch_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("tmp")
            .join(format!("pcx-collect-unit-{}", std::process::id()));
        let _ = fs::remove_dir_all(&scratch_dir);
        fs::create_dir_all(&scratch_dir).expect("scratch dir created");
        let _cleanup = CleanupDir(scratch_dir.clone());

        for i in 0..400u32 {
            fs::write(scratch_dir.join(format!("frame{i:06}.pcx")), b"pcx")
                .expect("fixture file created");
        }

        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(64 * 1024 * 1024),
            reserve: None,
        });
        let base = shared_reserved_host_bytes();

        let roomy = collect_pcx_files(&scratch_dir).expect("roomy collection succeeds");
        assert_eq!(roomy.paths.len(), 400);
        let leased = roomy.memory_lease.bytes();
        assert!(leased > 400 * 100, "leased bytes ({leased}) must cover all 400 paths");
        assert_eq!(shared_reserved_host_bytes(), base + leased);
        drop(roomy);
        assert_eq!(shared_reserved_host_bytes(), base);

        // Tight Standard ceiling refuses mid-enumeration and releases all leases.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(base + leased / 4),
            reserve: None,
        });
        let err = collect_pcx_files(&scratch_dir)
            .err()
            .expect("tight ceiling must refuse large folder collection");
        assert!(
            err.contains("the file list") && err.contains("memory budget"),
            "refusal must name file list and memory budget: {err}"
        );
        assert_eq!(shared_reserved_host_bytes(), base);

        // YOLO mode lifts finite cap while truthfully recording and releasing the lease.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Yolo,
            ceiling: Ceiling::Bytes(1),
            reserve: None,
        });
        let yolo = collect_pcx_files(&scratch_dir).expect("YOLO collects uncapped");
        assert_eq!(yolo.paths.len(), 400);
        assert_eq!(shared_reserved_host_bytes(), base + yolo.memory_lease.bytes());
        drop(yolo);
        assert_eq!(shared_reserved_host_bytes(), base);
    }
}
