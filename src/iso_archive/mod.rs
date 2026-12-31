//! The optical disc archive.
//!
//! The archive reads a disc, either from a drive or from an image that was
//! dumped before, and writes it out again in a form that can be checked later:
//!
//! * `dump` writes the sectors of the disc, the cue sheet that describes
//!   them, the mountable image and the sector manifest.
//! * `manifest` writes the sector manifest of a disc without copying it.
//! * `verify` checks a disc against a manifest and names the sectors that
//!   no longer match.
//! * `browse` lists the files of an image without mounting it.
//! * `extract` writes the files of an image, or the audio of a CD-DA track,
//!   to a directory.
//!
//! Every parameter is a runtime setting. The archive has no built-in limit
//! on the size of a disc, on the number of workers, on the length of a
//! manifest or on the number of paths a caller may name.

pub mod crc;
pub mod cue;
pub mod image;
pub mod iso9660;
pub mod layout;
pub mod manifest;
pub mod output;
pub mod source;
pub mod stream;
pub mod udf;

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

use crate::disc_mastering::cdda::reject_path_traversal;
use layout::SectorLayout;
use manifest::{ManifestBuilder, SectorManifest};
use output::OverwritePolicy;
use source::{FillPolicy, ReadPolicy};

/// The name of the operation.
pub const OPERATION: &str = "iso_archive";

/// The actions the archive performs.
pub const ACTIONS: &[&str] = &["dump", "manifest", "verify", "browse", "extract"];

/// The fields a request may carry.
pub const REQUEST_FIELDS: &[&str] = &[
    "action",
    "source",
    "output",
    "output_dir",
    "destination",
    "manifest",
    "layout",
    "sector_stride",
    "retry_count",
    "retry_backoff_ms",
    "fill_policy",
    "fill_pattern",
    "workers",
    "chunk_sectors",
    "overwrite",
    "write_bin",
    "write_iso",
    "write_cue",
    "write_manifest",
    "paths",
    "all",
    "track",
    "track_starts",
    "include",
    "exclude",
];

/// The number of sectors one chunk holds when the caller names none.
pub const DEFAULT_CHUNK_SECTORS: u64 = 32;

/// The number of sectors one manifest group holds when the caller names none.
pub const DEFAULT_SECTOR_STRIDE: u64 = 1;

/// How many times a failed read is retried when the caller names none.
pub const DEFAULT_RETRY_COUNT: u32 = 3;

/// The number of PCM bytes a CD-DA sample holds on each channel.
const AUDIO_SAMPLE_BYTES: usize = 4;

/// The rate a CD-DA track is recorded at.
const AUDIO_SAMPLE_RATE: u32 = 44_100;

/// The progress of a run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Progress {
    /// The stage the run is in.
    pub stage: String,
    /// The units of work done so far.
    pub done: u64,
    /// The units of work in all.
    pub total: u64,
    /// The line the panel shows.
    pub detail: String,
}

impl Progress {
    /// The share of the work that is done, from nothing to all.
    pub fn fraction(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            (self.done.min(self.total) as f64) / (self.total as f64)
        }
    }
}

/// Run the archive on a request.
pub fn operation(input: &Value) -> Result<Value, String> {
    operation_with_progress(input, &mut |_| {})
}

/// Run the archive on a request and report the progress of the run.
pub fn operation_with_progress(
    input: &Value,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Value, String> {
    let mut report = |stage: &str, done: u64, total: u64| {
        on_progress(Progress {
            stage: stage.to_owned(),
            done,
            total,
            detail: format!("{stage}: {done}/{total}"),
        });
    };
    let outcome = run(input, &mut report);
    if matches!(input["action"].as_str(), Some("dump" | "extract" | "verify"))
        || (input.is_object() && input.get("action").is_none())
    {
        disc_library::job_notifications::disc(input, &outcome);
    }
    outcome
}

/// Run the archive on a request and report the progress of the run.
fn run(input: &Value, on_progress: &mut dyn FnMut(&str, u64, u64)) -> Result<Value, String> {
    let request = ArchiveRequest::from_value(input)?;
    match request.action.as_str() {
        "dump" => dump(&request, on_progress),
        "manifest" => write_manifest(&request, on_progress),
        "verify" => verify(&request, on_progress),
        "browse" => browse(&request),
        "extract" => extract(&request, on_progress),
        other => Err(format!(
            "The archive action {other} is not one of {}",
            ACTIONS.join(", ")
        )),
    }
}

/// The request the archive runs.
#[derive(Debug, Clone)]
pub struct ArchiveRequest {
    /// The action to perform.
    pub action: String,
    /// The disc or image to read.
    pub source: Option<PathBuf>,
    /// The base path the outputs are named from.
    pub output: Option<PathBuf>,
    /// The directory the outputs are written into.
    pub output_dir: Option<PathBuf>,
    /// The directory the extracted files are written into.
    pub destination: Option<PathBuf>,
    /// The manifest to write, or to check against.
    pub manifest: Option<PathBuf>,
    /// The framing of the source.
    pub layout: Option<SectorLayout>,
    /// The number of sectors one manifest group holds.
    pub sector_stride: u64,
    /// How many times a failed read is retried.
    pub retry_count: u32,
    /// How long the archive waits between attempts.
    pub retry_backoff_ms: u64,
    /// What the archive writes when a sector stays unreadable.
    pub fill_policy: FillPolicy,
    /// The byte the pattern policy writes.
    pub fill_pattern: u8,
    /// The number of workers that read the disc, or none for every core.
    pub workers: usize,
    /// The number of sectors one chunk holds.
    pub chunk_sectors: u64,
    /// What the archive does with an output that already exists.
    pub overwrite: OverwritePolicy,
    /// Whether the byte-exact sector stream is written.
    pub write_bin: bool,
    /// Whether the mountable image is written.
    pub write_iso: bool,
    /// Whether the cue sheet is written.
    pub write_cue: bool,
    /// Whether the manifest is written.
    pub write_manifest: bool,
    /// The paths to extract.
    pub paths: Vec<String>,
    /// Whether every file is extracted.
    pub all: bool,
    /// The CD-DA track to extract.
    pub track: Option<u32>,
    /// The first sector of every track.
    pub track_starts: Vec<u64>,
    /// The path prefixes to keep.
    pub include: Vec<String>,
    /// The path prefixes to drop.
    pub exclude: Vec<String>,
}

impl ArchiveRequest {
    /// Read a request and refuse a field the archive does not know.
    pub fn from_value(input: &Value) -> Result<Self, String> {
        let object = input
            .as_object()
            .ok_or("The archive request is not a JSON object")?;
        for key in object.keys() {
            if !REQUEST_FIELDS.contains(&key.as_str()) {
                return Err(format!("The archive request carries the unknown field {key}"));
            }
        }
        let action = opt_string(object, "action")?.unwrap_or_else(|| "dump".to_owned());
        if !ACTIONS.contains(&action.as_str()) {
            return Err(format!(
                "The archive action {action} is not one of {}",
                ACTIONS.join(", ")
            ));
        }
        let layout = match opt_string(object, "layout")? {
            Some(name) if name.trim().to_ascii_lowercase() != "auto" => Some(
                SectorLayout::parse(&name)
                    .ok_or_else(|| format!("The archive framing {name} is not one of {}", SectorLayout::NAMES.join(", ")))?,
            ),
            _ => None,
        };
        let fill_policy = match opt_string(object, "fill_policy")? {
            Some(name) => FillPolicy::parse(&name).ok_or_else(|| {
                format!(
                    "The archive fill policy {name} is not one of {}",
                    FillPolicy::NAMES.join(", ")
                )
            })?,
            None => FillPolicy::Fail,
        };
        let overwrite = match opt_string(object, "overwrite")? {
            Some(name) => OverwritePolicy::parse(&name).ok_or_else(|| {
                format!(
                    "The archive overwrite policy {name} is not one of {}",
                    OverwritePolicy::NAMES.join(", ")
                )
            })?,
            None => OverwritePolicy::Refuse,
        };
        Ok(Self {
            action,
            source: opt_path(object, "source")?,
            output: opt_path(object, "output")?,
            output_dir: opt_path(object, "output_dir")?,
            destination: opt_path(object, "destination")?,
            manifest: opt_path(object, "manifest")?,
            layout,
            sector_stride: opt_u64(object, "sector_stride")?.unwrap_or(DEFAULT_SECTOR_STRIDE).max(1),
            retry_count: opt_u64(object, "retry_count")?.unwrap_or(u64::from(DEFAULT_RETRY_COUNT)) as u32,
            retry_backoff_ms: opt_u64(object, "retry_backoff_ms")?.unwrap_or(0),
            fill_policy,
            fill_pattern: {
                let pattern = opt_u64(object, "fill_pattern")?.unwrap_or(0);
                u8::try_from(pattern).map_err(|_| {
                    "The fill pattern must be a byte from 0 to 255".to_owned()
                })?
            },
            workers: opt_u64(object, "workers")?.unwrap_or(0) as usize,
            chunk_sectors: opt_u64(object, "chunk_sectors")?.unwrap_or(DEFAULT_CHUNK_SECTORS).max(1),
            overwrite,
            write_bin: opt_bool(object, "write_bin")?.unwrap_or(true),
            write_iso: opt_bool(object, "write_iso")?.unwrap_or(false),
            write_cue: opt_bool(object, "write_cue")?.unwrap_or(true),
            write_manifest: opt_bool(object, "write_manifest")?.unwrap_or(true),
            paths: opt_string_list(object, "paths")?,
            all: opt_bool(object, "all")?.unwrap_or(false),
            track: opt_u64(object, "track")?.map(|track| track as u32),
            track_starts: opt_u64_list(object, "track_starts")?,
            include: opt_string_list(object, "include")?,
            exclude: opt_string_list(object, "exclude")?,
        })
    }

    /// The read policy of the request.
    fn read_policy(&self) -> ReadPolicy {
        ReadPolicy {
            retry_count: self.retry_count,
            retry_backoff_ms: self.retry_backoff_ms,
            fill: self.fill_policy,
            fill_pattern: self.fill_pattern,
        }
    }

    /// The number of workers the run uses.
    fn worker_count(&self) -> usize {
        if self.workers == 0 {
            stream::default_workers()
        } else {
            self.workers
        }
    }
}

/// The disc a run reads.
struct ResolvedSource {
    path: PathBuf,
    name: String,
    kind: &'static str,
    layout: SectorLayout,
    sector_count: u64,
    tracks: Vec<cue::CueTrack>,
    track_starts: Vec<u64>,
    audio: bool,
    audio_big_endian: bool,
}

/// Find the disc a request reads.
fn resolve_source(request: &ArchiveRequest) -> Result<ResolvedSource, String> {
    let source = request
        .source
        .as_ref()
        .ok_or("The archive request names no source")?;
    reject_path_traversal(source, "source")?;
    let name = source
        .file_name()
        .and_then(|name| name.to_str())
        .or_else(|| source.to_str())
        .filter(|name| !name.is_empty())
        .ok_or("The source path names no file")?
        .to_owned();
    let extension = source
        .extension()
        .and_then(|extension| extension.to_str())
        .map(|extension| extension.to_ascii_lowercase())
        .unwrap_or_default();
    if extension == "cue" {
        let text = std::fs::read_to_string(source)
            .map_err(|e| format!("Cannot read the cue sheet {}: {e}", source.display()))?;
        let sheet = cue::parse(&text)?;
        let image = cue::resolve_image(source, &sheet)?;
        let audio = !sheet.tracks.is_empty()
            && sheet
                .tracks
                .iter()
                .all(|track| track.mode.eq_ignore_ascii_case("AUDIO"));
        let audio_big_endian = sheet.sector_file().is_some_and(|file| {
            file.kind.eq_ignore_ascii_case("MOTOROLA") || file.kind.eq_ignore_ascii_case("AIFF")
        });
        let requested_layout = match request.layout {
            Some(layout) => Some(layout),
            None => sheet
                .tracks
                .first()
                .map(|track| layout_from_track_mode(&track.mode)),
        };
        let opened = source::SectorSource::open(&image, requested_layout)?;
        let mut track_starts = sheet.track_starts();
        if track_starts.is_empty() {
            track_starts.push(0);
        }
        let image_name = image
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("disc")
            .to_owned();
        return Ok(ResolvedSource {
            path: image,
            name: image_name,
            kind: opened.kind().name(),
            layout: opened.layout(),
            sector_count: opened.sector_count(),
            tracks: sheet.tracks,
            track_starts,
            audio,
            audio_big_endian,
        });
    }
    let opened = source::SectorSource::open(source, request.layout)?;
    let kind = opened.kind().name();
    let layout = opened.layout();
    let sector_count = opened.sector_count();
    let audio = opened.kind() == source::SourceKind::File && detect_audio(source, layout);
    let audio_big_endian = matches!(extension.as_str(), "cdr" | "cdda");
    let mut track_starts = request.track_starts.clone();
    if track_starts.is_empty() && audio {
        track_starts.push(0);
    }
    Ok(ResolvedSource {
        path: source.clone(),
        name,
        kind,
        layout,
        sector_count,
        tracks: Vec::new(),
        track_starts,
        audio,
        audio_big_endian,
    })
}

/// Whether a disc holds CD-DA audio rather than data.
///
/// The answer comes from the first sector of the disc, so a raw stream of
/// audio is recognised without a cue sheet beside it.
fn detect_audio(path: &Path, layout: SectorLayout) -> bool {
    if layout != SectorLayout::Raw2352 {
        return false;
    }
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    let mut sector = vec![0u8; layout.sector_size()];
    let mut filled = 0usize;
    while filled < sector.len() {
        match file.read(&mut sector[filled..]) {
            Ok(0) => break,
            Ok(count) => filled += count,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return false,
        }
    }
    if filled < sector.len() {
        return false;
    }
    layout.is_audio_sector(&sector)
}

/// The framing a track mode names.
fn layout_from_track_mode(mode: &str) -> SectorLayout {
    let mode = mode.to_ascii_uppercase();
    if mode == "AUDIO" || mode.starts_with("CDDA") {
        // A CD-DA track is a stream of raw 2352-byte sectors.
        SectorLayout::Raw2352
    } else if mode.starts_with("MODE1/2352") || mode.starts_with("MODE2/2352") {
        SectorLayout::Raw2352
    } else if mode.starts_with("MODE2/2336") || mode.starts_with("CDI/2336") {
        SectorLayout::Mode2_2336
    } else {
        SectorLayout::Logical2048
    }
}

/// The base path the outputs of a run are named from.
fn resolve_base(request: &ArchiveRequest, source_name: &str) -> Result<PathBuf, String> {
    if let Some(output) = &request.output {
        reject_path_traversal(output, "output")?;
        let stem = output
            .file_stem()
            .and_then(|stem| stem.to_str())
            .filter(|stem| !stem.is_empty())
            .ok_or("The output path names no file")?;
        let parent = output.parent().unwrap_or_else(|| Path::new(""));
        return Ok(if parent.as_os_str().is_empty() {
            PathBuf::from(stem)
        } else {
            parent.join(stem)
        });
    }
    if let Some(directory) = &request.output_dir {
        reject_path_traversal(directory, "output")?;
        let stem = Path::new(source_name)
            .file_stem()
            .and_then(|stem| stem.to_str())
            .filter(|stem| !stem.is_empty())
            .unwrap_or("disc");
        return Ok(directory.join(stem));
    }
    Err("The archive request names neither an output path nor an output directory".to_owned())
}

/// The path an output of a run takes.
fn output_path(base: &Path, extension: &str) -> PathBuf {
    let mut name = base
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("disc")
        .to_owned();
    name.push('.');
    name.push_str(extension);
    match base.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(name),
        _ => PathBuf::from(name),
    }
}

/// Dump a disc into an archive.
fn dump(
    request: &ArchiveRequest,
    on_progress: &mut dyn FnMut(&str, u64, u64),
) -> Result<Value, String> {
    let source = resolve_source(request)?;
    let base = resolve_base(request, &source.name)?;
    let bin_path = output_path(&base, "bin");
    let iso_path = output_path(&base, "iso");
    let cue_path = output_path(&base, "cue");
    let manifest_path = request
        .manifest
        .clone()
        .unwrap_or_else(|| output_path(&base, "manifest.json"));
    reject_path_traversal(&manifest_path, "manifest")?;

    let bin_path = output::resolve_output_path(&bin_path, request.overwrite)?;
    let iso_path = output::resolve_output_path(&iso_path, request.overwrite)?;
    let cue_path = output::resolve_output_path(&cue_path, request.overwrite)?;
    let manifest_path = output::resolve_output_path(&manifest_path, request.overwrite)?;

    let sector_count = sector_count_of(&source)?;
    let plan = stream::ChunkPlan {
        sector_count,
        chunk_sectors: chunk_sectors_for(request.sector_stride, request.chunk_sectors),
    };
    let mut builder = ManifestBuilder::new(request.sector_stride, source.layout.sector_size());
    let policy = request.read_policy();
    let workers = request.worker_count();

    let mut bin_staging = if request.write_bin {
        Some(stage_output(&bin_path)?)
    } else {
        None
    };
    let mut audio_only = source.audio;
    // A CD-DA disc holds no logical block, so there is no mountable image to
    // write for it.
    let write_iso = request.write_iso && !source.audio;
    let mut iso_staging = if write_iso {
        Some(stage_output(&iso_path)?)
    } else {
        None
    };
    let mut previous: Vec<u8> = Vec::new();
    let mut filled_sectors = 0u64;
    let mut payload_written = 0u64;

    let outcome = stream::for_each_chunk(
        &source.path,
        source.layout,
        plan,
        &policy,
        workers,
        |chunk| {
            let mut data = chunk.data;
            let mut filled_here: Vec<(u64, String)> = Vec::new();
            if !chunk.readable {
                if request.fill_policy == FillPolicy::Fail {
                    return Err(chunk
                        .error
                        .unwrap_or_else(|| "The disc could not be read".to_owned()));
                }
                let filled = source_fill(&source, chunk.sectors, &mut data, &policy, &previous);
                filled_sectors += filled;
                for offset in 0..chunk.sectors {
                    filled_here.push((
                        chunk.first_lba + offset,
                        request.fill_policy.name().to_owned(),
                    ));
                }
            }
            if let Some(staging) = bin_staging.as_mut() {
                staging
                    .write_all(&data)
                    .map_err(|e| format!("Cannot write the archive image: {e}"))?;
            }
            if let Some(staging) = iso_staging.as_mut() {
                let payload = logical_payload(source.layout, &data);
                if payload.is_empty() {
                    audio_only = true;
                } else {
                    payload_written += payload.len() as u64;
                    staging
                        .write_all(&payload)
                        .map_err(|e| format!("Cannot write the archive image: {e}"))?;
                }
            }
            builder.push_chunk(chunk.first_lba, &data, &filled_here);
            if let Some(payload) = payload_of(source.layout, &data) {
                builder.push_payload(&payload);
            }
            previous = data;
            on_progress("read", chunk.first_lba + chunk.sectors, sector_count);
            Ok(())
        },
    );
    if let Err(reason) = outcome {
        if let Some(staging) = bin_staging.take() {
            let _ = std::fs::remove_file(staging.staging());
        }
        if let Some(staging) = iso_staging.take() {
            let _ = std::fs::remove_file(staging.staging());
        }
        return Err(reason);
    }

    if let Some(staging) = bin_staging {
        finish_output(staging, &bin_path)?;
    }
    if let Some(staging) = iso_staging {
        finish_output(staging, &iso_path)?;
    }

    let cue_written = if request.write_cue && source.layout == SectorLayout::Raw2352 {
        let file_kind = if source.audio_big_endian {
            "MOTOROLA"
        } else {
            "BINARY"
        };
        let sheet = cue::build_with_file_kind(
            &bin_path
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("disc.bin"),
            file_kind,
            source.layout.name(),
            source.audio,
            &source.track_starts,
        );
        output::write_bytes(&cue_path, sheet.as_bytes())?;
        true
    } else {
        false
    };

    let manifest = builder.finish(
        source_kind(&source),
        &source.name,
        source.layout.name(),
        source.layout.sector_size() as u64,
        sector_count,
    );
    let manifest_written = if request.write_manifest {
        let document = serde_json::to_string_pretty(&manifest.to_json())
            .map_err(|e| format!("Cannot render the manifest: {e}"))?;
        output::write_bytes(&manifest_path, document.as_bytes())?;
        true
    } else {
        false
    };

    Ok(json!({
        "action": "dump",
        "source": source.name,
        "layout": source.layout.name(),
        "sector_size": source.layout.sector_size(),
        "sector_count": sector_count,
        "chunk_sectors": plan.chunk_sectors,
        "workers": workers,
        "filled_sectors": filled_sectors,
        "outputs": {
            "bin": request.write_bin.then(|| bin_path.display().to_string()),
            "iso": write_iso.then(|| iso_path.display().to_string()),
            "cue": cue_written.then(|| cue_path.display().to_string()),
            "manifest": manifest_written.then(|| manifest_path.display().to_string()),
        },
        "audio_only": audio_only,
        "payload_bytes": payload_written,
        "image_sha256": manifest.image_sha256,
        "image_crc32": manifest.image_crc32,
        "group_count": manifest.groups.len(),
    }))
}

/// Fill the sectors a failed read left empty.
fn source_fill(
    source: &ResolvedSource,
    sectors: u64,
    data: &mut [u8],
    policy: &ReadPolicy,
    previous: &[u8],
) -> u64 {
    source::fill_sectors(source.layout.sector_size(), sectors, data, policy, previous)
}

/// The logical block of every sector in a chunk.
fn logical_payload(layout: SectorLayout, data: &[u8]) -> Vec<u8> {
    let sector_size = layout.sector_size();
    let mut payload = Vec::with_capacity(data.len());
    for sector in data.chunks(sector_size) {
        if let Some(block) = layout.logical_block(sector) {
            payload.extend_from_slice(block);
        }
    }
    payload
}

/// The logical block of every sector in a chunk, when every sector has one.
fn payload_of(layout: SectorLayout, data: &[u8]) -> Option<Vec<u8>> {
    let sector_size = layout.sector_size();
    if data.is_empty() {
        return Some(Vec::new());
    }
    let mut payload = Vec::with_capacity(data.len());
    for sector in data.chunks(sector_size) {
        payload.extend_from_slice(layout.logical_block(sector)?);
    }
    Some(payload)
}

/// The number of sectors a disc holds, taken from `SectorSource::open` (so
/// optical drive nodes use the device capacity rather than `metadata.len()`).
fn sector_count_of(source: &ResolvedSource) -> Result<u64, String> {
    if source.sector_count == 0 {
        return Err(format!(
            "The source {} reports zero readable sectors",
            source.path.display()
        ));
    }
    Ok(source.sector_count)
}

/// The kind of source a disc came from.
fn source_kind(source: &ResolvedSource) -> &'static str {
    source.kind
}

/// The number of sectors one chunk holds, rounded to a whole group.
fn chunk_sectors_for(stride: u64, chunk_sectors: u64) -> u64 {
    let stride = stride.max(1);
    let chunk = chunk_sectors.max(stride);
    chunk.div_ceil(stride) * stride
}

/// A staging file an output is written to.
struct StagedOutput {
    staging: PathBuf,
    final_path: PathBuf,
    file: File,
}

impl StagedOutput {
    /// The path the staging file sits at.
    fn staging(&self) -> &Path {
        &self.staging
    }
}

impl Write for StagedOutput {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.file.write(bytes)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.file.flush()
    }
}

/// Open the staging file an output is written to.
fn stage_output(path: &Path) -> Result<StagedOutput, String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            output::ensure_directory(parent)?;
        }
    }
    let staging = output::staging_path(path);
    let file = File::create(&staging)
        .map_err(|e| format!("Cannot create {}: {e}", staging.display()))?;
    Ok(StagedOutput {
        staging,
        final_path: path.to_path_buf(),
        file,
    })
}

/// Move a staging file into place.
fn finish_output(staged: StagedOutput, path: &Path) -> Result<(), String> {
    let StagedOutput {
        staging,
        final_path,
        mut file,
    } = staged;
    file.flush()
        .map_err(|e| format!("Cannot flush {}: {e}", staging.display()))?;
    file.sync_all()
        .map_err(|e| format!("Cannot sync {}: {e}", staging.display()))?;
    drop(file);
    std::fs::rename(&staging, path).map_err(|e| {
        format!(
            "Cannot move {} into place at {}: {e}",
            staging.display(),
            final_path.display()
        )
    })
}

/// Write the manifest of a disc without copying it.
fn write_manifest(
    request: &ArchiveRequest,
    on_progress: &mut dyn FnMut(&str, u64, u64),
) -> Result<Value, String> {
    let source = resolve_source(request)?;
    let base = resolve_base(request, &source.name)?;
    let manifest_path = request
        .manifest
        .clone()
        .unwrap_or_else(|| output_path(&base, "manifest.json"));
    reject_path_traversal(&manifest_path, "manifest")?;
    let manifest_path = output::resolve_output_path(&manifest_path, request.overwrite)?;
    let sector_count = sector_count_of(&source)?;
    let plan = stream::ChunkPlan {
        sector_count,
        chunk_sectors: chunk_sectors_for(request.sector_stride, request.chunk_sectors),
    };
    let mut builder = ManifestBuilder::new(request.sector_stride, source.layout.sector_size());
    let policy = request.read_policy();
    let mut previous: Vec<u8> = Vec::new();
    let mut filled_sectors = 0u64;
    let outcome = stream::for_each_chunk(
        &source.path,
        source.layout,
        plan,
        &policy,
        request.worker_count(),
        |chunk| {
            let mut data = chunk.data;
            let mut filled_here: Vec<(u64, String)> = Vec::new();
            if !chunk.readable {
                if request.fill_policy == FillPolicy::Fail {
                    return Err(chunk
                        .error
                        .unwrap_or_else(|| "The disc could not be read".to_owned()));
                }
                filled_sectors += source_fill(&source, chunk.sectors, &mut data, &policy, &previous);
                for offset in 0..chunk.sectors {
                    filled_here.push((
                        chunk.first_lba + offset,
                        request.fill_policy.name().to_owned(),
                    ));
                }
            }
            builder.push_chunk(chunk.first_lba, &data, &filled_here);
            if let Some(payload) = payload_of(source.layout, &data) {
                builder.push_payload(&payload);
            }
            previous = data;
            on_progress("read", chunk.first_lba + chunk.sectors, sector_count);
            Ok(())
        },
    );
    outcome?;
    let manifest = builder.finish(
        source_kind(&source),
        &source.name,
        source.layout.name(),
        source.layout.sector_size() as u64,
        sector_count,
    );
    let document = serde_json::to_string_pretty(&manifest.to_json())
        .map_err(|e| format!("Cannot render the manifest: {e}"))?;
    output::write_bytes(&manifest_path, document.as_bytes())?;
    Ok(json!({
        "action": "manifest",
        "source": source.name,
        "layout": source.layout.name(),
        "sector_count": sector_count,
        "filled_sectors": filled_sectors,
        "audio_only": source.audio,
        "manifest": manifest_path.display().to_string(),
        "image_sha256": manifest.image_sha256,
        "image_crc32": manifest.image_crc32,
        "group_count": manifest.groups.len(),
    }))
}

/// Check a disc against a manifest.
fn verify(request: &ArchiveRequest, on_progress: &mut dyn FnMut(&str, u64, u64)) -> Result<Value, String> {
    let source = resolve_source(request)?;
    let manifest_path = match &request.manifest {
        Some(path) => path.clone(),
        None => {
            let base = resolve_base(request, &source.name)?;
            output_path(&base, "manifest.json")
        }
    };
    reject_path_traversal(&manifest_path, "manifest")?;
    let expected = SectorManifest::read(&manifest_path)?;
    let sector_count = sector_count_of(&source)?;
    let plan = stream::ChunkPlan {
        sector_count,
        chunk_sectors: chunk_sectors_for(expected.stride, request.chunk_sectors),
    };
    let policy = request.read_policy();
    let mut builder = ManifestBuilder::new(expected.stride, source.layout.sector_size());
    let mut previous: Vec<u8> = Vec::new();
    let mut failed_chunk = false;
    let outcome = stream::for_each_chunk(
        &source.path,
        source.layout,
        plan,
        &policy,
        request.worker_count(),
        |mut chunk| {
            let mut data = std::mem::take(&mut chunk.data);
            if !chunk.readable {
                if request.fill_policy == FillPolicy::Fail {
                    failed_chunk = true;
                    return Err(chunk
                        .error
                        .unwrap_or_else(|| "The disc could not be read".to_owned()));
                }
                source_fill(&source, chunk.sectors, &mut data, &policy, &previous);
            }
            builder.push_chunk(chunk.first_lba, &data, &[]);
            previous = data;
            on_progress("verify", chunk.first_lba + chunk.sectors, sector_count);
            Ok(())
        },
    );
    outcome?;
    let actual = builder.finish(
        source_kind(&source),
        &source.name,
        source.layout.name(),
        source.layout.sector_size() as u64,
        sector_count,
    );
    let mut mismatched = Vec::new();
    for group in &expected.groups {
        let Some(found) = actual.group_for_lba(group.first_lba) else {
            mismatched.push(group.first_lba);
            continue;
        };
        if found.sha256 != group.sha256 || found.crc32 != group.crc32 {
            mismatched.push(group.first_lba);
        }
    }
    let image_matched =
        actual.image_sha256 == expected.image_sha256 && actual.image_crc32 == expected.image_crc32;
    let matched = mismatched.is_empty() && image_matched && !failed_chunk;
    Ok(json!({
        "action": "verify",
        "source": source.name,
        "manifest": manifest_path.display().to_string(),
        "matched": matched,
        "image_matched": image_matched,
        "groups_checked": expected.groups.len(),
        "mismatched_groups": mismatched,
        "expected_sha256": expected.image_sha256,
        "actual_sha256": actual.image_sha256,
        "expected_crc32": expected.image_crc32,
        "actual_crc32": actual.image_crc32,
        "sector_count": sector_count,
    }))
}

/// The files of an image.
struct ImageTree {
    source: String,
    filesystem: String,
    entries: Vec<ImageFile>,
}

/// One file of an image.
#[derive(Debug, Clone)]
struct ImageFile {
    path: String,
    size: u64,
    is_dir: bool,
    /// Where the file's data starts, counted from the start of the partition
    /// for a UDF volume and from the start of the volume for an ISO volume.
    lba: u64,
    /// The extents of a UDF file.
    extents: Vec<udf::Extent>,
    /// Immediate bytes stored inside a UDF ICB (allocation type 3).
    inline_data: Option<Vec<u8>>,
}

/// Read the files of an image.
fn read_tree(path: &Path, layout: Option<SectorLayout>) -> Result<ImageTree, String> {
    let mut reader = match layout {
        Some(layout) => image::ImageReader::open_with_layout(path, layout)?,
        None => image::ImageReader::open(path)?,
    };
    let udf_error = match udf::read_volume(&mut reader) {
        Ok(volume) => {
            let entries = udf::walk(&mut reader, &volume)?;
            let files = entries
                .into_iter()
                .map(|entry| ImageFile {
                    path: entry.path,
                    size: entry.size,
                    is_dir: entry.is_dir,
                    lba: entry.lba,
                    extents: entry.extents,
                    inline_data: entry.inline_data,
                })
                .collect();
            return Ok(ImageTree {
                source: file_name_of(path),
                filesystem: "udf".to_owned(),
                entries: files,
            });
        }
        Err(reason) => reason,
    };
    let (primary, supplementary) = iso9660::read_volumes(&mut reader).map_err(|reason| {
        format!("{reason}; the image holds no UDF volume either: {udf_error}")
    })?;
    let (active_volume, joliet) = match supplementary.as_ref() {
        Some(svd) if svd.joliet && svd.root_lba != 0 && svd.root_size > 0 => (svd, true),
        _ => (&primary, false),
    };
    let entries = iso9660::walk(&mut reader, active_volume, joliet)?;
    let files = entries
        .into_iter()
        .map(|entry| ImageFile {
            path: entry.path,
            size: entry.size,
            is_dir: entry.is_dir,
            lba: entry.lba,
            extents: Vec::new(),
            inline_data: None,
        })
        .collect();
    Ok(ImageTree {
        source: file_name_of(path),
        filesystem: if joliet {
            "iso9660-joliet".to_owned()
        } else {
            "iso9660".to_owned()
        },
        entries: files,
    })
}

/// The name of a path, without its directory.
fn file_name_of(path: &Path) -> String {
    path.file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("image")
        .to_owned()
}

/// List the files of an image.
fn browse(request: &ArchiveRequest) -> Result<Value, String> {
    let source = resolve_source(request)?;
    let tree = read_tree(&source.path, Some(source.layout))?;
    let files: Vec<&ImageFile> = tree
        .entries
        .iter()
        .filter(|entry| !entry.is_dir)
        .filter(|entry| keeps(entry, &request.include, &request.exclude))
        .collect();
    Ok(json!({
        "action": "browse",
        "source": tree.source,
        "filesystem": tree.filesystem,
        "file_count": files.len(),
        "total_bytes": files.iter().map(|entry| entry.size).sum::<u64>(),
        "files": files.iter().map(|entry| json!({
            "path": entry.path,
            "size": entry.size,
        })).collect::<Vec<_>>(),
    }))
}

/// Whether a file passes the path filters.
fn keeps(entry: &ImageFile, include: &[String], exclude: &[String]) -> bool {
    let path = entry.path.to_ascii_uppercase();
    if !include.is_empty() && !include.iter().any(|prefix| {
        let prefix = prefix.to_ascii_uppercase();
        path.starts_with(&prefix)
    }) {
        return false;
    }
    !exclude.iter().any(|prefix| {
        let prefix = prefix.to_ascii_uppercase();
        path.starts_with(&prefix)
    })
}

/// Write the files of an image, or the audio of a CD-DA track, to a directory.
fn extract(
    request: &ArchiveRequest,
    on_progress: &mut dyn FnMut(&str, u64, u64),
) -> Result<Value, String> {
    let source = resolve_source(request)?;
    let destination = request
        .destination
        .as_ref()
        .ok_or("The archive request names no destination")?;
    reject_path_traversal(destination, "destination")?;
    for wanted in &request.paths {
        reject_path_traversal(Path::new(wanted), "extraction path")?;
    }
    for filter in request.include.iter().chain(request.exclude.iter()) {
        reject_path_traversal(Path::new(filter), "path filter")?;
    }
    output::ensure_directory(destination)?;
    if request.track.is_some() {
        return extract_track(request, &source, destination, on_progress);
    }
    let tree = read_tree(&source.path, Some(source.layout))?;
    let selected: Vec<&ImageFile> = tree
        .entries
        .iter()
        .filter(|entry| !entry.is_dir)
        .filter(|entry| keeps(entry, &request.include, &request.exclude))
        .filter(|entry| {
            request.all
                || request.paths.iter().any(|wanted| {
                    let wanted = wanted.trim_start_matches('/').to_ascii_uppercase();
                    let path = entry.path.trim_start_matches('/').to_ascii_uppercase();
                    path == wanted || path.starts_with(&format!("{wanted}/"))
                })
        })
        .collect();
    if selected.is_empty() {
        return Err("The archive request names no file to extract".to_owned());
    }
    let mut reader = image::ImageReader::open_with_layout(&source.path, source.layout)?;
    let mut planned: Vec<(&ImageFile, PathBuf)> = Vec::with_capacity(selected.len());
    for entry in &selected {
        let relative = entry.path.trim_start_matches('/');
        let destination_path = output::resolve_destination(destination, relative)?;
        let target = output::resolve_output_path(&destination_path, request.overwrite)?;
        planned.push((*entry, target));
    }
    let mut written = Vec::new();
    let total = planned.len() as u64;
    for (index, (entry, target)) in planned.into_iter().enumerate() {
        if let Some(parent) = target.parent() {
            output::ensure_directory(parent)?;
        }
        let bytes = read_entry_bytes(&mut reader, entry)?;
        output::write_bytes(&target, &bytes)?;
        written.push(json!({
            "path": entry.path,
            "bytes": bytes.len(),
            "output": target.display().to_string(),
        }));
        on_progress("extract", index as u64 + 1, total);
    }
    Ok(json!({
        "action": "extract",
        "source": tree.source,
        "filesystem": tree.filesystem,
        "destination": destination.display().to_string(),
        "file_count": written.len(),
        "files": written,
    }))
}

/// Read the bytes of one file of an image.
fn read_entry_bytes(
    reader: &mut image::ImageReader,
    entry: &ImageFile,
) -> Result<Vec<u8>, String> {
    if let Some(inline) = &entry.inline_data {
        return Ok(inline[..entry.size.min(inline.len() as u64) as usize].to_vec());
    }
    if entry.size == 0 {
        return Ok(Vec::new());
    }
    if !entry.extents.is_empty() {
        let mut bytes = Vec::with_capacity(entry.size as usize);
        for extent in &entry.extents {
            let blocks = extent.length.div_ceil(2048);
            let chunk = reader.read_blocks(extent.block, blocks)?;
            bytes.extend_from_slice(&chunk[..extent.length as usize]);
        }
        bytes.truncate(entry.size as usize);
        return Ok(bytes);
    }
    let blocks = entry.size.div_ceil(2048);
    let bytes = reader.read_blocks(entry.lba, blocks)?;
    Ok(bytes[..entry.size as usize].to_vec())
}

/// Convert 16-bit stereo CD-DA PCM samples to RIFF WAV little-endian byte order.
///
/// Big-endian CD audio streams (CUE `MOTOROLA`/`AIFF` or `.cdr`) are
/// byte-swapped per 16-bit sample; little-endian Red Book `BINARY` PCM is
/// already in WAV sample byte order.
pub(crate) fn convert_cdda_pcm_to_wav_le(pcm: &mut [u8], big_endian_source: bool) {
    if big_endian_source {
        for sample in pcm.chunks_exact_mut(2) {
            sample.swap(0, 1);
        }
    }
}

/// Write the audio of a CD-DA track to a directory.
fn extract_track(
    request: &ArchiveRequest,
    source: &ResolvedSource,
    destination: &Path,
    on_progress: &mut dyn FnMut(&str, u64, u64),
) -> Result<Value, String> {
    let track_number = request.track.unwrap_or(1);
    if track_number == 0 {
        return Err("The disc carries no track 0".to_owned());
    }
    let starts = &source.track_starts;
    if starts.is_empty() {
        return Err("The disc carries no track boundaries to extract".to_owned());
    }
    let index = (track_number as usize) - 1;
    let Some(start) = starts.get(index).copied() else {
        return Err(format!("The disc carries no track {track_number}"));
    };
    let track_is_audio = source
        .tracks
        .get(index)
        .map(|track| track.mode.eq_ignore_ascii_case("AUDIO"))
        .unwrap_or(source.audio);
    if !source.tracks.is_empty() && !track_is_audio {
        return Err(format!(
            "Track {track_number} is not a CD-DA audio track"
        ));
    }
    let sector_size = source.layout.sector_size();
    let mut reader = source::SectorSource::open(&source.path, Some(source.layout))?;
    let image_end = reader.sector_count();
    if start >= image_end {
        return Err(format!(
            "Track {track_number} starts at sector {start}, which is at or past the end of the image ({image_end} sectors)"
        ));
    }
    let end = starts
        .get(index + 1)
        .copied()
        .unwrap_or(image_end)
        .min(image_end);
    if end <= start {
        return Err(format!(
            "Track {track_number} has an empty sector span ({start}..{end})"
        ));
    }
    let stem = request
        .output
        .as_ref()
        .and_then(|path| path.file_stem())
        .and_then(|stem| stem.to_str())
        .filter(|stem| !stem.is_empty())
        .or_else(|| {
            Path::new(&source.name)
                .file_stem()
                .and_then(|stem| stem.to_str())
                .filter(|stem| !stem.is_empty())
        })
        .unwrap_or("disc");
    let file_name = format!("{stem}.track{track_number:02}.wav");
    let target = output::resolve_destination(destination, &file_name)?;
    let target = output::resolve_output_path(&target, request.overwrite)?;
    let policy = request.read_policy();
    let total = end - start;
    let mut audio: Vec<u8> = Vec::with_capacity((total as usize).saturating_mul(sector_size));
    let chunk_sectors = chunk_sectors_for(request.sector_stride, request.chunk_sectors);
    let mut address = start;
    let mut previous: Vec<u8> = Vec::new();
    while address < end {
        let sectors = chunk_sectors.min(end - address);
        let mut data = vec![0u8; sectors as usize * sector_size];
        let readable = reader.read(address, sectors, &mut data, &policy).is_ok();
        if !readable {
            if request.fill_policy == FillPolicy::Fail {
                return Err(format!("The disc could not be read at sector {address}"));
            }
            source_fill(source, sectors, &mut data, &policy, &previous);
        }
        for sector in data.chunks(sector_size) {
            if track_is_audio && source.layout == SectorLayout::Raw2352 {
                audio.extend_from_slice(sector);
            } else {
                audio.extend_from_slice(source.layout.payload(sector));
            }
        }
        previous = data;
        address += sectors;
        on_progress("extract", address - start, total);
    }
    convert_cdda_pcm_to_wav_le(&mut audio, source.audio_big_endian);
    let data_bytes = u32::try_from(audio.len())
        .map_err(|_| "The extracted audio track exceeds the 4 GiB RIFF WAV limit".to_owned())?;
    let riff_size = data_bytes
        .checked_add(36)
        .ok_or_else(|| "The extracted audio track exceeds the 4 GiB RIFF WAV limit".to_owned())?;
    let mut wave = Vec::with_capacity(audio.len() + 44);
    wave.extend_from_slice(b"RIFF");
    wave.extend_from_slice(&riff_size.to_le_bytes());
    wave.extend_from_slice(b"WAVEfmt ");
    wave.extend_from_slice(&16u32.to_le_bytes());
    wave.extend_from_slice(&1u16.to_le_bytes());
    wave.extend_from_slice(&2u16.to_le_bytes());
    wave.extend_from_slice(&AUDIO_SAMPLE_RATE.to_le_bytes());
    wave.extend_from_slice(&(AUDIO_SAMPLE_RATE * AUDIO_SAMPLE_BYTES as u32).to_le_bytes());
    wave.extend_from_slice(&(AUDIO_SAMPLE_BYTES as u16).to_le_bytes());
    wave.extend_from_slice(&16u16.to_le_bytes());
    wave.extend_from_slice(b"data");
    wave.extend_from_slice(&data_bytes.to_le_bytes());
    wave.extend_from_slice(&audio);
    output::write_bytes(&target, &wave)?;
    Ok(json!({
        "action": "extract",
        "source": source.name,
        "destination": destination.display().to_string(),
        "track": track_number,
        "start_sector": start,
        "end_sector": end,
        "audio_bytes": audio.len(),
        "output": target.display().to_string(),
    }))
}

/// The properties the request accepts, for the closed schema of the tool.
pub fn mcp_input_properties() -> Value {
    let mut properties = Map::new();
    properties.insert(
        "action".into(),
        json!({
            "type": "string",
            "enum": ACTIONS,
            "description": "The work the archive performs.",
        }),
    );
    properties.insert(
        "source".into(),
        json!({
            "type": "string",
            "description": "The disc or image to read, either a drive or a dumped image.",
        }),
    );
    properties.insert(
        "output".into(),
        json!({
            "type": "string",
            "description": "The base path the outputs are named from.",
        }),
    );
    properties.insert(
        "output_dir".into(),
        json!({
            "type": "string",
            "description": "The directory the outputs are written into.",
        }),
    );
    properties.insert(
        "destination".into(),
        json!({
            "type": "string",
            "description": "The directory the extracted files are written into.",
        }),
    );
    properties.insert(
        "manifest".into(),
        json!({
            "type": "string",
            "description": "The manifest to write, or the manifest to check against.",
        }),
    );
    properties.insert(
        "layout".into(),
        json!({
            "type": "string",
            "enum": SectorLayout::NAMES,
            "description": "The framing of the source, or automatic detection.",
        }),
    );
    properties.insert(
        "sector_stride".into(),
        json!({
            "type": "integer",
            "minimum": 1,
            "description": "The number of sectors one manifest group holds.",
        }),
    );
    properties.insert(
        "retry_count".into(),
        json!({
            "type": "integer",
            "minimum": 0,
            "description": "How many times a failed read is retried.",
        }),
    );
    properties.insert(
        "retry_backoff_ms".into(),
        json!({
            "type": "integer",
            "minimum": 0,
            "description": "How long the archive waits between attempts.",
        }),
    );
    properties.insert(
        "fill_policy".into(),
        json!({
            "type": "string",
            "enum": FillPolicy::NAMES,
            "description": "What the archive writes when a sector stays unreadable.",
        }),
    );
    properties.insert(
        "fill_pattern".into(),
        json!({
            "type": "integer",
            "minimum": 0,
            "maximum": 255,
            "description": "The byte the pattern policy writes.",
        }),
    );
    properties.insert(
        "workers".into(),
        json!({
            "type": "integer",
            "minimum": 0,
            "description": "The number of workers that read the disc, or none for every core.",
        }),
    );
    properties.insert(
        "chunk_sectors".into(),
        json!({
            "type": "integer",
            "minimum": 1,
            "description": "The number of sectors one chunk holds.",
        }),
    );
    properties.insert(
        "overwrite".into(),
        json!({
            "type": "string",
            "enum": OverwritePolicy::NAMES,
            "description": "What the archive does with an output that already exists.",
        }),
    );
    properties.insert(
        "write_bin".into(),
        json!({
            "type": "boolean",
            "description": "Whether the byte-exact sector stream is written.",
        }),
    );
    properties.insert(
        "write_iso".into(),
        json!({
            "type": "boolean",
            "description": "Whether the mountable image is written.",
        }),
    );
    properties.insert(
        "write_cue".into(),
        json!({
            "type": "boolean",
            "description": "Whether the cue sheet is written.",
        }),
    );
    properties.insert(
        "write_manifest".into(),
        json!({
            "type": "boolean",
            "description": "Whether the manifest is written.",
        }),
    );
    properties.insert(
        "paths".into(),
        json!({
            "type": "array",
            "items": {"type": "string"},
            "description": "The paths to extract.",
        }),
    );
    properties.insert(
        "all".into(),
        json!({
            "type": "boolean",
            "description": "Whether every file of the image is extracted.",
        }),
    );
    properties.insert(
        "track".into(),
        json!({
            "type": "integer",
            "minimum": 1,
            "description": "The CD-DA track to extract.",
        }),
    );
    properties.insert(
        "track_starts".into(),
        json!({
            "type": "array",
            "items": {"type": "integer"},
            "description": "The first sector of every track.",
        }),
    );
    properties.insert(
        "include".into(),
        json!({
            "type": "array",
            "items": {"type": "string"},
            "description": "The path prefixes to keep.",
        }),
    );
    properties.insert(
        "exclude".into(),
        json!({
            "type": "array",
            "items": {"type": "string"},
            "description": "The path prefixes to drop.",
        }),
    );
    Value::Object(properties)
}

/// Read a string field from a request.
fn opt_string(object: &Map<String, Value>, key: &str) -> Result<Option<String>, String> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.clone())),
        Some(_) => Err(format!("The archive field {key} is not a string")),
    }
}

/// Read a path field from a request.
fn opt_path(object: &Map<String, Value>, key: &str) -> Result<Option<PathBuf>, String> {
    Ok(opt_string(object, key)?.map(PathBuf::from))
}

/// Read a number field from a request.
fn opt_u64(object: &Map<String, Value>, key: &str) -> Result<Option<u64>, String> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => number
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("The archive field {key} is not a whole number")),
        Some(_) => Err(format!("The archive field {key} is not a number")),
    }
}

/// Read a flag field from a request.
fn opt_bool(object: &Map<String, Value>, key: &str) -> Result<Option<bool>, String> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(flag)) => Ok(Some(*flag)),
        Some(_) => Err(format!("The archive field {key} is not a flag")),
    }
}

/// Read a list of strings from a request.
fn opt_string_list(object: &Map<String, Value>, key: &str) -> Result<Vec<String>, String> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(values)) => values
            .iter()
            .map(|value| {
                value
                    .as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| format!("The archive field {key} holds a value that is not a string"))
            })
            .collect(),
        Some(_) => Err(format!("The archive field {key} is not a list")),
    }
}

/// Read a list of numbers from a request.
fn opt_u64_list(object: &Map<String, Value>, key: &str) -> Result<Vec<u64>, String> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(values)) => values
            .iter()
            .map(|value| {
                value
                    .as_u64()
                    .ok_or_else(|| format!("The archive field {key} holds a value that is not a number"))
            })
            .collect(),
        Some(_) => Err(format!("The archive field {key} is not a list")),
    }
}

/// The files a request names, for the settings and the panel.
pub fn requested_paths(request: &Map<String, Value>) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for (key, value) in request {
        if let Some(text) = value.as_str() {
            out.insert(key.clone(), text.to_owned());
        }
    }
    out
}
