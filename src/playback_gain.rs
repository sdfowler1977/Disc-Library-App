//! Track and album playback gain analysis and tagging.
//!
//! One pass measures the loudness and the peaks of a track or of a whole
//! folder of tracks, works out the gain each track and each album needs to
//! reach a reference loudness under a true-peak ceiling, and writes those
//! numbers into the file as playback tags. The audio is never decoded to a
//! new encoding to carry a tag: the FLAC metadata blocks, the Ogg and Opus
//! comment header, the ID3 tag of an MP3, the item list of an MP4 and the tag
//! chunk of a wave file are each rewritten around the untouched audio bytes.
//!
//! The measurement follows the published K-weighting filter and the two-stage
//! gating of the integrated loudness, and the peak is reconstructed between
//! samples so a codec peak that a sample peak never sees is still found. The
//! album loudness is the duration-weighted mean square of the album's tracks,
//! which is how the standard combines tracks it measured one at a time.
//!
//! Every operational number here is a field the operator sets: the reference
//! loudness, the true-peak ceiling, the track selection, the output format and
//! bitrate, and each of the switches. Nothing is fixed in the code.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::audio_io::{read_media, write_media};
use crate::audio_mastering::Soundtrack;
use disc_library::audio_codecs::AudioFormat;
use disc_library::audio_track_splitter::audio_codecs::aiff;
use disc_library::audio_track_splitter::audio_codecs::flac::patch_flac_comments;
use disc_library::audio_track_splitter::audio_codecs::ogg::patch_ogg_comments;
use disc_library::audio_track_splitter::mp4_audio::patch_mp4_free_items;
use disc_library::audio_track_splitter::tags::{
    parse_id3v2, prepend_id3v2_with_extra, TrackTags,
};

type R<T> = Result<T, String>;

/// The name of the operation on every route.
pub const OPERATION: &str = "playback_gain";

/// The gain tag of one track.
pub const TRACK_GAIN_TAG: &str = "REPLAYGAIN_TRACK_GAIN";
/// The peak tag of one track.
pub const TRACK_PEAK_TAG: &str = "REPLAYGAIN_TRACK_PEAK";
/// The gain tag shared by every track of one album.
pub const ALBUM_GAIN_TAG: &str = "REPLAYGAIN_ALBUM_GAIN";
/// The peak tag shared by every track of one album.
pub const ALBUM_PEAK_TAG: &str = "REPLAYGAIN_ALBUM_PEAK";
/// The reference loudness the gains were worked out against.
pub const REFERENCE_TAG: &str = "REPLAYGAIN_REFERENCE_LOUDNESS";

/// Every tag this operation writes, in the order they are written.
pub const GAIN_TAGS: [&str; 5] = [
    TRACK_GAIN_TAG,
    TRACK_PEAK_TAG,
    ALBUM_GAIN_TAG,
    ALBUM_PEAK_TAG,
    REFERENCE_TAG,
];

/// The tags a file carries that record where it came from rather than what it
/// plays. They are removed when the operator asks for the tracking to go.
const TRACKED_TAGS: [&str; 8] = [
    "ENCODER",
    "ENCODER_SETTINGS",
    "ENCODER_OPTIONS",
    "TSSE",
    "TENC",
    "TSOC",
    "XEAL",
    "MP3ENCODER",
];

/// The file extensions this operation measures and tags.
const SUPPORTED_EXTENSIONS: [&str; 14] = [
    "flac", "mp3", "ogg", "oga", "opus", "m4a", "m4b", "mp4", "m4v", "wav", "wave", "aif",
    "aiff", "aifc",
];

/// What one request asks for.
#[derive(Clone, Debug)]
pub struct GainRequest {
    /// The file or the folder to measure and tag.
    pub source: PathBuf,
    /// Where a converted copy lands when the gain is applied.
    pub output: Option<PathBuf>,
    /// Where the analysis report is written.
    pub report: Option<PathBuf>,
    /// The album the measured tracks belong to.
    pub album: Option<String>,
    /// The loudness every track is brought to, in loudness units.
    pub reference_lufs: f64,
    /// The true-peak ceiling a gained track is held under, in decibels.
    pub peak_ceiling_db: f64,
    /// Which audio track of a file is measured; zero picks the stereo track.
    pub track: usize,
    /// The encoding of a converted copy.
    pub format: Option<String>,
    /// The bitrate of a converted lossy copy, in kilobits per second.
    pub bitrate_kbps: u32,
    /// Group the measured tracks into albums by the folder they sit in.
    pub group_album: bool,
    /// Measure and report without writing any tag.
    pub preview_only: bool,
    /// Remove the gain tags a file already carries before writing.
    pub remove_existing: bool,
    /// Apply the gain to the samples of a converted copy.
    pub apply_gain: bool,
    /// Remove the tags that record where a file came from.
    pub strip_tracking: bool,
}

/// One measured track and the gain worked out for it.
#[derive(Clone, Debug)]
pub struct TrackGain {
    /// The file the measurement came from.
    pub path: PathBuf,
    /// The album the file was grouped into.
    pub album: Option<String>,
    /// The audio track that was measured.
    pub track: usize,
    /// The channel count of the measured track.
    pub channels: usize,
    /// The sample rate of the measured track, in hertz.
    pub sample_rate: u32,
    /// How long the measured track runs, in seconds.
    pub seconds: f64,
    /// The gated integrated loudness, in loudness units.
    pub integrated: Option<f64>,
    /// The largest oversampled peak, in decibels relative to full scale.
    pub true_peak_db: f64,
    /// The largest sample peak, in decibels relative to full scale.
    pub sample_peak_db: f64,
    /// The largest four-tenths-of-a-second loudness seen.
    pub max_momentary: Option<f64>,
    /// The largest three-second loudness seen.
    pub max_short_term: Option<f64>,
    /// The gain this track needs to reach the reference, in decibels.
    pub track_gain_db: Option<f64>,
    /// The gain every track of this album needs, in decibels.
    pub album_gain_db: Option<f64>,
    /// The true-peak headroom left under the ceiling after the gain, in decibels.
    pub headroom_db: Option<f64>,
    /// The gain actually applied to the samples of a converted copy.
    pub applied_gain_db: Option<f64>,
    /// Where the converted copy was written.
    pub output: Option<PathBuf>,
    /// Whether the file was written at all.
    pub written: bool,
}

impl TrackGain {
    /// The measured facts of one track as a report record.
    pub fn to_json(&self) -> Value {
        let number = |value: Option<f64>| match value {
            Some(value) => json!(value),
            None => Value::Null,
        };
        let path = |value: &Option<PathBuf>| match value {
            Some(value) => json!(value.display().to_string()),
            None => Value::Null,
        };
        json!({
            "source": self.path.display().to_string(),
            "album": self.album.clone().unwrap_or_default(),
            "track": self.track,
            "channels": self.channels,
            "sample_rate": self.sample_rate,
            "seconds": self.seconds,
            "integrated_lufs": number(self.integrated),
            "true_peak_db": self.true_peak_db,
            "sample_peak_db": self.sample_peak_db,
            "max_momentary_lufs": number(self.max_momentary),
            "max_short_term_lufs": number(self.max_short_term),
            "track_gain_db": number(self.track_gain_db),
            "album_gain_db": number(self.album_gain_db),
            "headroom_db": number(self.headroom_db),
            "applied_gain_db": number(self.applied_gain_db),
            "output": path(&self.output),
            "written": self.written,
        })
    }
}

/// The tags carried by every member of one album.
#[derive(Clone, Debug, Default)]
struct AlbumGain {
    /// The name of the album.
    name: Option<String>,
    /// The album loudness, in loudness units.
    loudness: Option<f64>,
    /// The largest true peak across the album, in decibels.
    true_peak_db: f64,
    /// The gain every track of the album needs, in decibels.
    gain_db: Option<f64>,
}

/// Measure every file one request names and write the playback gain.
pub fn operation(input: &Value) -> R<Value> {
    let request = request_of(input)?;
    let files = collect(&request)?;
    if files.is_empty() {
        return Err(format!(
            "{} holds no file this operation measures; measured formats are {}",
            request.source.display(),
            SUPPORTED_EXTENSIONS.join(", ")
        ));
    }
    let albums = group(&request, &files);

    let mut measured: Vec<TrackGain> = Vec::with_capacity(files.len());
    for path in &files {
        let album = albums.get(path).cloned();
        measured.push(measure(path, request.track, album, request.reference_lufs)?);
    }
    let album_gains = measure_album_gains(&measured, &albums, request.reference_lufs);

    for (album, gain) in &album_gains {
        for entry in measured.iter_mut() {
            if entry.album.as_deref() == Some(album.as_str()) {
                entry.album_gain_db = gain.gain_db;
                entry.headroom_db = gain.gain_db.map(|gain_db| {
                    (request.peak_ceiling_db - entry.true_peak_db - gain_db).max(-99.0)
                });
            }
        }
    }

    if !request.preview_only {
        write_tags(&measured, &album_gains, &request)?;
        for entry in measured.iter_mut() {
            entry.written = true;
        }
    }

    let mut written = 0usize;
    let mut outputs = Vec::new();
    if request.output.is_some() && request.apply_gain {
        for (index, entry) in measured.iter_mut().enumerate() {
            let gain = entry.album_gain_db.or(entry.track_gain_db).unwrap_or(0.0);
            let applied = (request.peak_ceiling_db - entry.true_peak_db).min(gain);
            let gain_album = album_gains
                .get(entry.album.as_deref().unwrap_or_default())
                .cloned()
                .unwrap_or_default();
            let additions = gain_entries(entry, &gain_album, request.reference_lufs);
            let output = convert(entry, applied, &additions, index as u32, &request)?;
            entry.applied_gain_db = Some(applied);
            entry.output = Some(output.clone());
            entry.written = true;
            written += 1;
            outputs.push(output.display().to_string());
        }
    }

    let summary = json!({
        "sources": measured.len(),
        "tagged": if request.preview_only { 0 } else { measured.len() },
        "converted": written,
        "albums": album_gains.len(),
        "preview_only": request.preview_only,
    });
    let document = json!({
        "operation": OPERATION,
        "source": request.source.display().to_string(),
        "reference_lufs": request.reference_lufs,
        "peak_ceiling_db": request.peak_ceiling_db,
        "group_album": request.group_album,
        "remove_existing": request.remove_existing,
        "apply_gain": request.apply_gain,
        "strip_tracking": request.strip_tracking,
        "files": measured.iter().map(TrackGain::to_json).collect::<Vec<_>>(),
        "albums": album_gains
            .iter()
            .map(|(name, gain)| json!({
                "album": name,
                "loudness_lufs": gain.loudness.unwrap_or(0.0),
                "true_peak_db": gain.true_peak_db,
                "album_gain_db": gain.gain_db.unwrap_or(0.0),
            }))
            .collect::<Vec<_>>(),
        "outputs": outputs,
        "summary": summary,
    });
    if let Some(path) = &request.report {
        let text = serde_json::to_string_pretty(&document).map_err(|e| e.to_string())?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        std::fs::write(path, format!("{text}\n")).map_err(|e| e.to_string())?;
    }
    Ok(document)
}

/// Read one request into a typed request, filling every gap from the request
/// itself. A field the caller omits keeps the documented default.
fn request_of(input: &Value) -> R<GainRequest> {
    let text = |key: &str| input[key].as_str().map(str::trim).filter(|v| !v.is_empty());
    let source = text("source")
        .or_else(|| text("input"))
        .ok_or("Provide a source file or folder")?;
    let source = PathBuf::from(source);
    if !source.exists() {
        return Err(format!("{} does not exist", source.display()));
    }
    let number = |key: &str, fallback: f64| -> R<f64> {
        match input[key].as_f64() {
            Some(value) if value.is_finite() => Ok(value),
            Some(_) => Err(format!("{key} is not a finite number")),
            None => Ok(fallback),
        }
    };
    let count = |key: &str| -> R<usize> {
        match input[key].as_u64() {
            Some(value) => Ok(value as usize),
            None => Ok(0),
        }
    };
    let flag = |key: &str, fallback: bool| -> R<bool> {
        match input[key].as_bool() {
            Some(value) => Ok(value),
            None => Ok(fallback),
        }
    };
    let reference_lufs = number("reference_lufs", -23.0)?;
    if !(-60.0..=6.0).contains(&reference_lufs) {
        return Err(format!(
            "reference_lufs {reference_lufs} is outside the loudness range the measurement reads (-60.0..=6.0)"
        ));
    }
    let peak_ceiling_db = number("peak_ceiling_db", -1.0)?;
    if !(-24.0..=0.0).contains(&peak_ceiling_db) {
        return Err(format!(
            "peak_ceiling_db {peak_ceiling_db} is outside the true-peak range (-24.0..=0.0 dBTP)"
        ));
    }
    let bitrate_kbps = count("bitrate_kbps")?;
    if bitrate_kbps > 2304 {
        return Err(format!("bitrate_kbps {bitrate_kbps} is outside the codec range"));
    }
    let output = text("output").map(PathBuf::from);
    if let Some(path) = &output {
        if path == &source {
            return Err("The output is the source itself".to_string());
        }
    }
    Ok(GainRequest {
        source,
        output,
        report: text("report").map(PathBuf::from),
        album: text("album").map(str::to_owned),
        reference_lufs,
        peak_ceiling_db,
        track: count("track")?,
        format: text("format").map(str::to_owned),
        bitrate_kbps: bitrate_kbps as u32,
        group_album: flag("group_album", true)?,
        preview_only: flag("preview_only", false)?,
        remove_existing: flag("remove_existing", true)?,
        apply_gain: flag("apply_gain", false)?,
        strip_tracking: flag("strip_tracking", true)?,
    })
}

/// Every file one request names, in a stable order.
fn collect(request: &GainRequest) -> R<Vec<PathBuf>> {
    let mut found = Vec::new();
    if request.source.is_file() {
        if !supported(&request.source) {
            return Err(format!(
                "{} is not a format this operation measures; measured formats are {}",
                request.source.display(),
                SUPPORTED_EXTENSIONS.join(", ")
            ));
        }
        found.push(request.source.clone());
        return Ok(found);
    }
    let mut stack = vec![request.source.clone()];
    while let Some(dir) = stack.pop() {
        let entries = std::fs::read_dir(&dir)
            .map_err(|e| format!("{}: {e}", dir.display()))?
            .filter_map(Result::ok)
            .filter(|entry| !entry.file_type().map(|t| t.is_symlink()).unwrap_or(false))
            .collect::<Vec<_>>();
        let mut entries = entries;
        entries.sort_by_key(|entry| entry.path());
        for entry in entries {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if supported(&path) {
                found.push(path);
            }
        }
    }
    found.sort();
    found.dedup();
    Ok(found)
}

/// Whether one path carries a format this operation measures.
fn supported(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| {
            SUPPORTED_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str())
        })
        .unwrap_or(false)
}

/// The album each measured file belongs to.
///
/// A named album puts every file into that album. Otherwise each folder is one
/// album, which is how a ripped album sits on disk.
fn group(request: &GainRequest, files: &[PathBuf]) -> BTreeMap<PathBuf, String> {
    let mut albums = BTreeMap::new();
    if let Some(name) = &request.album {
        for path in files {
            albums.insert(path.clone(), name.clone());
        }
        return albums;
    }
    if request.group_album {
        let mut by_folder: BTreeMap<PathBuf, Vec<PathBuf>> = BTreeMap::new();
        for path in files {
            let folder = path
                .parent()
                .unwrap_or_else(|| Path::new(""))
                .to_path_buf();
            by_folder.entry(folder).or_default().push(path.clone());
        }
        for (folder, members) in by_folder {
            let name = album_name(&members, &folder);
            for path in members {
                albums.insert(path, name.clone());
            }
        }
        return albums;
    }
    for path in files {
        albums.insert(path.clone(), String::new());
    }
    albums
}

/// The album name of one folder, taken from the album tag the files carry.
fn album_name(members: &[PathBuf], folder: &Path) -> String {
    for path in members {
        if let Ok(bytes) = std::fs::read(path) {
            if let Some(tags) = existing_tags(&bytes) {
                if let Some(name) = tags.album.filter(|v| !v.trim().is_empty()) {
                    return name;
                }
            }
        }
    }
    folder
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// Measure one audio track of one file. The track gain is the gain that
/// carries the track from its measured loudness to the reference.
fn measure(path: &Path, track: usize, album: Option<String>, reference_lufs: f64) -> R<TrackGain> {
    let program = read_media(path)?;
    if program.audio.is_empty() {
        return Err(format!("{} carries no audio", path.display()));
    }
    let index = select_track(&program.audio, track);
    let sound = &program.audio[index];
    let channels = sound.channels.max(1);
    let samples: Vec<f64> = sound.samples.iter().map(|v| f64::from(*v)).collect();
    let report = crate::planner::measure_soundtrack(&samples, channels, sound.sample_rate)?;
    Ok(TrackGain {
        path: path.to_path_buf(),
        album,
        track: index,
        channels,
        sample_rate: sound.sample_rate,
        seconds: report.seconds,
        integrated: report.integrated,
        true_peak_db: report.true_peak,
        sample_peak_db: report.sample_peak,
        max_momentary: report.max_momentary,
        max_short_term: report.max_short_term,
        track_gain_db: report.integrated.map(|l| reference_lufs - l),
        album_gain_db: None,
        headroom_db: None,
        applied_gain_db: None,
        output: None,
        written: false,
    })
}

/// Pick the audio track a request measures: the named one, else the first
/// stereo track, else the first track.
fn select_track(audio: &[Soundtrack], requested: usize) -> usize {
    if requested < audio.len() {
        return requested;
    }
    if let Some(index) = audio.iter().position(|s| s.channels == 2) {
        return index;
    }
    0
}

/// Work out the album loudness and the album gain of every album.
fn measure_album_gains(
    files: &[TrackGain],
    albums: &BTreeMap<PathBuf, String>,
    reference_lufs: f64,
) -> BTreeMap<String, AlbumGain> {
    let mut order: Vec<String> = Vec::new();
    for name in albums.values() {
        if !order.contains(name) {
            order.push(name.clone());
        }
    }
    let mut out = BTreeMap::new();
    for name in order {
        let members: Vec<&TrackGain> = files
            .iter()
            .filter(|entry| entry.album.as_deref() == Some(name.as_str()))
            .collect();
        if members.is_empty() {
            continue;
        }
        let mut weighted = 0.0f64;
        let mut total = 0.0f64;
        let mut peak = members
            .iter()
            .map(|entry| entry.true_peak_db)
            .fold(f64::MIN, f64::max);
        for entry in &members {
            if let Some(loudness) = entry.integrated {
                let weight = entry.seconds.max(0.0);
                weighted += 10f64.powf(loudness / 10.0) * weight;
                total += weight;
            }
            peak = peak.max(entry.true_peak_db);
        }
        let loudness = if total > 0.0 {
            Some(10.0 * (weighted / total).log10())
        } else {
            None
        };
        let gain_db = loudness.map(|l| reference_lufs - l);
        let label = if name.is_empty() {
            None
        } else {
            Some(name.clone())
        };
        let key = name.clone();
        out.insert(
            key,
            AlbumGain {
                name: label,
                loudness,
                true_peak_db: if peak == f64::MIN { 0.0 } else { peak },
                gain_db,
            },
        );
    }
    out
}

/// The gain values of one track as tag text.
fn gain_entries(entry: &TrackGain, gain: &AlbumGain, reference_lufs: f64) -> Vec<(String, String)> {
    let mut entries = Vec::new();
    if let Some(value) = entry.track_gain_db {
        entries.push((TRACK_GAIN_TAG.to_owned(), format_gain(value)));
    }
    entries.push((TRACK_PEAK_TAG.to_owned(), format_peak(entry.true_peak_db)));
    if let (Some(_name), Some(value)) = (&gain.name, gain.gain_db) {
        entries.push((ALBUM_GAIN_TAG.to_owned(), format_gain(value)));
        entries.push((ALBUM_PEAK_TAG.to_owned(), format_peak(gain.true_peak_db)));
        entries.push((REFERENCE_TAG.to_owned(), format!("{reference_lufs:.1} LUFS")));
    }
    entries
}

/// One gain in the signed decibel form the tags carry.
fn format_gain(value: f64) -> String {
    format!("{:+.2} dB", value)
}

/// One peak as the plain ratio the tags carry.
fn format_peak(value: f64) -> String {
    format!("{:.6}", 10f64.powf(value / 20.0))
}

/// Read the tags a file already carries.
fn existing_tags(bytes: &[u8]) -> Option<TrackTags> {
    if bytes.len() < 4 {
        return None;
    }
    if &bytes[..4] == b"fLaC" || &bytes[..4] == b"OggS" {
        return read_comment_tags(bytes).map(|fields| overlay(TrackTags::default(), &fields));
    }
    if bytes.starts_with(b"ID3") {
        return parse_id3v2(bytes);
    }
    None
}

/// Build the tag record for one file: what it carries today, and the album it
/// was grouped into.
///
/// The record carries no field that names a tool, so rebuilding an output from
/// it is already the stripped form; the tags that do record where a file came
/// from live outside the record and are pruned from the comment fields.
fn tags_for(entry: &TrackGain, gain: &AlbumGain) -> TrackTags {
    let bytes = std::fs::read(&entry.path).unwrap_or_default();
    let mut tags = existing_tags(&bytes).unwrap_or_default();
    if let Some(name) = &gain.name {
        if !name.is_empty() {
            tags.album = Some(name.clone());
        }
    }
    tags
}

/// Read the comment fields of a FLAC or Ogg file without decoding audio.
fn read_comment_tags(bytes: &[u8]) -> Option<Vec<(String, String)>> {
    if bytes.len() >= 4 && &bytes[..4] == b"fLaC" {
        return flac_comment_fields(bytes);
    }
    if bytes.len() >= 4 && &bytes[..4] == b"OggS" {
        return ogg_comment_fields(bytes);
    }
    None
}

/// The comment fields of the first FLAC metadata comment block.
fn flac_comment_fields(bytes: &[u8]) -> Option<Vec<(String, String)>> {
    let mut pos = 4usize;
    while pos + 4 <= bytes.len() {
        let header = bytes[pos];
        let last = header & 0x80 != 0;
        let kind = header & 0x7f;
        let length = ((bytes[pos + 1] as usize) << 16)
            | ((bytes[pos + 2] as usize) << 8)
            | bytes[pos + 3] as usize;
        pos += 4;
        if pos + length > bytes.len() {
            return None;
        }
        if kind == 4 {
            return Some(vorbis_fields(&bytes[pos..pos + length]));
        }
        pos += length;
        if last {
            break;
        }
    }
    Some(Vec::new())
}

/// The comment fields of the comment header packet of an Ogg file.
fn ogg_comment_fields(bytes: &[u8]) -> Option<Vec<(String, String)>> {
    let packets = first_packets(bytes, 2)?;
    if packets.len() < 2 {
        return None;
    }
    let packet = &packets[1];
    if packet.len() >= 8 && &packet[..8] == b"OpusTags" {
        return Some(vorbis_fields(&packet[8..]));
    }
    if packet.len() >= 7 && packet[0] == 0x03 && &packet[1..7] == b"vorbis" {
        return Some(vorbis_fields(&packet[7..]));
    }
    Some(Vec::new())
}

/// The first `count` complete packets of the first Ogg logical stream.
fn first_packets(bytes: &[u8], count: usize) -> Option<Vec<Vec<u8>>> {
    let mut pos = 0usize;
    let mut serial: Option<u32> = None;
    let mut payload: Vec<u8> = Vec::new();
    let mut packets: Vec<Vec<u8>> = Vec::new();
    while pos + 27 <= bytes.len() && packets.len() < count {
        if &bytes[pos..pos + 4] != b"OggS" {
            break;
        }
        let page_serial =
            u32::from_le_bytes([bytes[pos + 14], bytes[pos + 15], bytes[pos + 16], bytes[pos + 17]]);
        let segments = usize::from(bytes[pos + 26]);
        if pos + 27 + segments > bytes.len() {
            break;
        }
        let table = &bytes[pos + 27..pos + 27 + segments];
        let body_len: usize = table.iter().map(|&s| usize::from(s)).sum();
        let body = pos + 27 + segments;
        if body + body_len > bytes.len() {
            break;
        }
        match serial {
            None => serial = Some(page_serial),
            Some(value) if value != page_serial => {
                pos = body + body_len;
                continue;
            }
            Some(_) => {}
        }
        let mut cursor = body;
        for &segment in table {
            let take = usize::from(segment);
            payload.extend_from_slice(&bytes[cursor..cursor + take]);
            cursor += take;
            if segment < 255 {
                packets.push(std::mem::take(&mut payload));
                if packets.len() >= count {
                    break;
                }
            }
        }
        pos = body + body_len;
    }
    Some(packets)
}

/// Decode a Vorbis comment block into upper-case key and value pairs.
fn vorbis_fields(block: &[u8]) -> Vec<(String, String)> {
    if block.len() < 8 {
        return Vec::new();
    }
    let vendor = u32::from_le_bytes([block[0], block[1], block[2], block[3]]) as usize;
    let mut pos = match 4usize.checked_add(vendor) {
        Some(value) if value <= block.len() => value,
        _ => return Vec::new(),
    };
    if pos + 4 > block.len() {
        return Vec::new();
    }
    let count =
        u32::from_le_bytes([block[pos], block[pos + 1], block[pos + 2], block[pos + 3]]) as usize;
    pos += 4;
    let mut out = Vec::new();
    for _ in 0..count {
        if pos + 4 > block.len() {
            break;
        }
        let length =
            u32::from_le_bytes([block[pos], block[pos + 1], block[pos + 2], block[pos + 3]])
                as usize;
        pos += 4;
        let end = match pos.checked_add(length) {
            Some(value) if value <= block.len() => value,
            _ => break,
        };
        let field = String::from_utf8_lossy(&block[pos..end]).into_owned();
        pos = end;
        if let Some((key, value)) = field.split_once('=') {
            let key = key.trim().to_ascii_uppercase();
            if !key.is_empty() && !value.is_empty() {
                out.push((key, value.trim().to_owned()));
            }
        }
    }
    out
}

/// Fold comment fields into a tag record.
fn overlay(mut tags: TrackTags, fields: &[(String, String)]) -> TrackTags {
    for (key, value) in fields {
        match key.as_str() {
            "TITLE" => tags.title = Some(value.clone()),
            "ARTIST" => tags.artist = Some(value.clone()),
            "ALBUMARTIST" | "ALBUM ARTIST" => tags.album_artist = Some(value.clone()),
            "ALBUM" => tags.album = Some(value.clone()),
            "GENRE" => tags.genre = Some(value.clone()),
            "COMMENT" | "DESCRIPTION" => {
                if tags.comment.is_none() {
                    tags.comment = Some(value.clone());
                }
            }
            "TRACKNUMBER" => tags.track_number = value.parse::<u16>().ok(),
            "TRACKTOTAL" => tags.track_total = value.parse::<u16>().ok(),
            "DISCNUMBER" => tags.disc_number = value.parse::<u16>().ok(),
            "DISCTOTAL" => tags.disc_total = value.parse::<u16>().ok(),
            "DATE" | "YEAR" => tags.year = value.get(..4).and_then(|v| v.parse::<u16>().ok()),
            _ => {}
        }
    }
    tags
}

/// Write the gain tags into every measured file, one format at a time.
fn write_tags(
    measured: &[TrackGain],
    albums: &BTreeMap<String, AlbumGain>,
    request: &GainRequest,
) -> R<()> {
    for entry in measured {
        let gain = albums
            .get(entry.album.as_deref().unwrap_or_default())
            .cloned()
            .unwrap_or_default();
        let additions = gain_entries(entry, &gain, request.reference_lufs);
        let tags = tags_for(entry, &gain);
        let bytes = std::fs::read(&entry.path)
            .map_err(|e| format!("{}: {e}", entry.path.display()))?;
        let updated = retag(&entry.path, &bytes, &tags, &additions, request)?;
        publish(&entry.path, &updated, 0)?;
    }
    Ok(())
}

/// Re-tag one file in the format it is written in.
fn retag(
    path: &Path,
    bytes: &[u8],
    tags: &TrackTags,
    additions: &[(String, String)],
    request: &GainRequest,
) -> R<Vec<u8>> {
    let format = AudioFormat::from_path(path)
        .ok_or_else(|| format!("{} carries no taggable format", path.display()))?;
    match format {
        AudioFormat::Flac => {
            let mut fields: Vec<(String, String)> = Vec::new();
            if !request.remove_existing {
                fields.extend(read_comment_tags(bytes).unwrap_or_default());
            }
            push_fields(&mut fields, tags);
            prune(&mut fields, additions, request);
            extend(&mut fields, additions);
            patch_flac_comments(bytes, &fields)
        }
        AudioFormat::Ogg | AudioFormat::Opus => {
            let mut fields: Vec<(String, String)> = Vec::new();
            if !request.remove_existing {
                fields.extend(read_comment_tags(bytes).unwrap_or_default());
            }
            push_fields(&mut fields, tags);
            prune(&mut fields, additions, request);
            extend(&mut fields, additions);
            patch_ogg_comments(bytes, &fields)
        }
        AudioFormat::Mp3 | AudioFormat::Mp2 => {
            let body = match bytes.strip_prefix(b"ID3") {
                Some(_) => id3_body_after(bytes),
                None => bytes.to_vec(),
            };
            Ok(prepend_id3v2_with_extra(body, tags, additions))
        }
        AudioFormat::M4a | AudioFormat::Mp4 | AudioFormat::Mov => {
            let mut dropped: Vec<String> = GAIN_TAGS.iter().map(|t| t.to_string()).collect();
            if request.strip_tracking {
                dropped.push("ENCODER".to_owned());
                dropped.push("TOOL".to_owned());
            }
            patch_mp4_free_items(bytes, additions, &dropped)
        }
        AudioFormat::Wav => wave_tag_chunk(bytes, additions),
        AudioFormat::Aiff | AudioFormat::Aifc => {
            let tag = prepend_id3v2_with_extra(Vec::new(), tags, additions);
            let tag = if tag.is_empty() { None } else { Some(tag) };
            aiff::patch_id3_chunk(bytes, tag.as_deref())
        }
        other => Err(format!(
            "{} carries a {} stream, which carries no playback gain tag",
            path.display(),
            other.extension()
        )),
    }
}

/// Fold a tag record into comment fields.
fn push_fields(fields: &mut Vec<(String, String)>, tags: &TrackTags) {
    fields.extend(tags.vorbis_comments());
}

/// Drop the gain tags and the tracked tags a file already carries.
fn prune(fields: &mut Vec<(String, String)>, additions: &[(String, String)], request: &GainRequest) {
    let written: Vec<String> = additions.iter().map(|(key, _)| key.clone()).collect();
    fields.retain(|(key, _)| {
        if written.iter().any(|w| w == key) {
            return false;
        }
        if request.remove_existing && key.starts_with("REPLAYGAIN_") {
            return false;
        }
        if request.strip_tracking && TRACKED_TAGS.contains(&key.as_str()) {
            return false;
        }
        true
    });
}

/// Append fields that are not already present.
fn extend(fields: &mut Vec<(String, String)>, additions: &[(String, String)]) {
    for (key, value) in additions {
        if !fields.iter().any(|(existing, _)| existing == key) {
            fields.push((key.clone(), value.clone()));
        }
    }
}

/// The bytes of an MP3 that follow any tag at its head.
fn id3_body_after(bytes: &[u8]) -> Vec<u8> {
    if bytes.len() < 10 || !bytes.starts_with(b"ID3") {
        return bytes.to_vec();
    }
    let size = ((u32::from(bytes[6]) & 0x7f) << 21)
        | ((u32::from(bytes[7]) & 0x7f) << 14)
        | ((u32::from(bytes[8]) & 0x7f) << 7)
        | (u32::from(bytes[9]) & 0x7f);
    let end = (10usize + size as usize).min(bytes.len());
    bytes[end..].to_vec()
}

/// Write the gain tags into a wave file as an ID3 tag chunk beside the audio.
///
/// The chunk sits ahead of the format chunk so a reader that walks the chunks
/// finds the tags and the sound both, and the RIFF size grows by the size of
/// the chunk it carries.
fn wave_tag_chunk(bytes: &[u8], additions: &[(String, String)]) -> R<Vec<u8>> {
    if bytes.len() < 12 || (&bytes[..4] != b"RIFF" && &bytes[..4] != b"RF64") || &bytes[8..12] != b"WAVE" {
        return Err("The wave file carries no RIFF header".to_string());
    }
    let mut head = 12usize;
    let mut kept: Vec<&[u8]> = Vec::new();
    while head + 8 <= bytes.len() {
        let kind = &bytes[head..head + 4];
        let size = u32::from_le_bytes([bytes[head + 4], bytes[head + 5], bytes[head + 6], bytes[head + 7]]) as usize;
        let end = match head + 8 + size {
            value if value <= bytes.len() => value,
            _ => break,
        };
        if kind != b"ID3 " {
            kept.push(&bytes[head..end]);
        }
        head = end + (size % 2);
    }
    let tag = prepend_id3v2_with_extra(Vec::new(), &TrackTags::default(), additions);
    if tag.is_empty() {
        return Ok(bytes.to_vec());
    }
    let mut out = Vec::with_capacity(bytes.len() + tag.len() + 8);
    out.extend_from_slice(b"RIFF");
    let size = (bytes.len() as u64 - 8 + tag.len() as u64 + 8).min(u32::MAX as u64) as u32;
    out.extend_from_slice(&size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"ID3 ");
    let chunk = (tag.len() as u32 + (tag.len() % 2) as u32).to_le_bytes();
    out.extend_from_slice(&chunk);
    out.extend_from_slice(&tag);
    if tag.len() % 2 == 1 {
        out.push(0);
    }
    for chunk in kept {
        out.extend_from_slice(chunk);
    }
    Ok(out)
}

/// Write one staged file over its destination without leaving it half written.
///
/// The staged name carries the process id and a counter so two writes to the
/// same destination inside one run cannot collide.
fn publish(path: &Path, bytes: &[u8], counter: u32) -> R<()> {
    let stage = format!("{}.gain-{}-{counter}.tmp", path.display(), std::process::id());
    std::fs::write(&stage, bytes).map_err(|e| format!("{stage}: {e}"))?;
    std::fs::rename(&stage, path).map_err(|e| {
        let _ = std::fs::remove_file(&stage);
        format!("{}: {e}", path.display())
    })
}

/// The name a converted copy of one file carries when it lands in a folder.
fn converted_name(path: &Path, extension: &str) -> String {
    let stem = path
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_else(|| "track".to_owned());
    format!("{stem}.gain.{extension}")
}

/// The file extension a converted copy carries: the requested format when one
/// is named, and the product's default container otherwise.
fn converted_extension(request: &GainRequest) -> R<String> {
    match request.format.as_deref() {
        Some(raw) => Ok(AudioFormat::parse_option(raw)
            .map_err(|e| e.to_string())?
            .map(|format| format.extension().to_owned())
            .unwrap_or_else(|| "mp4".to_owned())),
        None => Ok("mp4".to_owned()),
    }
}

/// Convert one measured file, applying the gain to its samples.
fn convert(
    entry: &TrackGain,
    gain_db: f64,
    additions: &[(String, String)],
    counter: u32,
    request: &GainRequest,
) -> R<PathBuf> {
    let extension = converted_extension(request)?;
    let output = match &request.output {
        Some(path) if path.is_dir() => path.join(converted_name(&entry.path, &extension)),
        Some(path) => path.clone(),
        None => entry.path.with_extension(format!("gain.{extension}")),
    };
    if output.exists() {
        return Err(format!("{} already exists", output.display()));
    }
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let mut program = read_media(&entry.path)?;
    if gain_db != 0.0 {
        let factor = 10f64.powf(gain_db / 20.0) as f32;
        for track in program.audio.iter_mut() {
            for sample in track.samples.iter_mut() {
                *sample *= factor;
            }
        }
    }
    write_media(
        &output,
        &program,
        request.format.as_deref(),
        request.bitrate_kbps,
    )
    .map_err(|e| e.to_string())?;
    let tagged = std::fs::read(&output).map_err(|e| e.to_string())?;
    let updated = retag(&output, &tagged, &TrackTags::default(), additions, request)?;
    publish(&output, &updated, counter)?;
    Ok(output)
}