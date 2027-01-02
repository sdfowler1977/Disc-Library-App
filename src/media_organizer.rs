//! Pure-Rust media library organizer: rule-based auto-tagging, canonical
//! name normalization, duplicate and quality-upgrade detection, a
//! watch-folder ingest scheduler and a batch transcode preset matrix.
//!
//! The organizer reads what a file name states and nothing else. A file
//! name is parsed by fixed rules into the identity it claims - movie,
//! series, season, episode, music artist, album, track, year - and the
//! delivery facts it states on its face: resolution, HDR, video codec and
//! audio channels. The canonical name the organizer builds for a file
//! carries that identity and no delivery facts; the delivery facts live in
//! the catalog beside the name.
//!
//! Copies of one identity form a duplicate group. The group is ranked by
//! measured facts - picture height first, then HDR, codec efficiency,
//! audio channels, bitrate and size - and the highest ranked copy is the
//! keeper; a candidate that outranks the keeper is an upgrade. The
//! watch-folder scheduler gates ingest on file stability: a file is
//! enqueued only after it presents the same size and modification time
//! across observations spanning the configured stability window, and a
//! folder is only re-observed at its configured poll interval. The batch
//! transcode matrix plans one job per group keeper per preset that the
//! keeper does not already meet.
//!
//! The persisted catalog carries a readable format marker (R21) and no
//! host, user, machine, author or clock field, and no path at all: an
//! entry is a name, the identity its tags state and the measured facts
//! (R16). The scheduler holds no clock of its own - every observation
//! carries the caller's time value - so its state machine is pure and
//! deterministic. No name or label authored here carries a version or a
//! sequence number (R22), and no folder count, queue length or entry
//! count is capped: every bound is a configured value the product owns.
//!
//! The module is self-contained: it reaches no `crate::` path, so it
//! builds standalone as well as wired into the product, and it runs on
//! the CPU baseline alone. It starts no external program.

use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// The readable format marker every persisted catalog file carries (R21). A
/// reader that does not know the marker refuses the file rather than
/// guessing at it.
pub const CATALOG_FORMAT: &str = "media-catalog";

/// The full unified union of legacy and modern media file extensions across
/// broadcast, streaming, nonlinear editing, audio capture, disc, tape and
/// archive formats. Callers may override or extend this list at runtime via
/// [`is_media_with`] and `organizer.extensions`.
pub const DEFAULT_MEDIA_EXTENSIONS: &[&str] = &[
    // Modern & streaming video containers
    "mp4", "m4v", "mkv", "mov", "webm", "ts", "m2ts", "mts", "m2t", "flv", "f4v", "mxf", "ogv",
    "3gp", "3g2", "ivf", "y4m",
    // Legacy, tape, disc, broadcast and game video formats
    "avi", "wmv", "asf", "dv", "dif", "vob", "ifo", "bup", "bik", "bk2", "smk", "cdxl", "xl",
    "mpg", "mpeg",
    "m2v", "m1v", "m2p", "mpv", "mod", "tod", "trp", "tp", "wtv", "dvr-ms", "rm", "rmvb", "divx",
    "xvid", "nut", "r3d", "braw",
    // Raw video elementary bitstreams
    "h264", "264", "h265", "265", "hevc", "av1",
    // Lossless & lossy audio formats
    "flac", "alac", "mp3", "mp2", "aac", "m4a", "m4b", "wav", "wave", "aif", "aiff", "aifc",
    "ogg", "oga", "opus", "wma", "ac3", "eac3", "dts", "mka", "caf", "wv", "ape", "mpc", "amr",
    "pcm", "sf", "au", "snd", "pvf",
];

/// The recognized container/bitstream signature read directly from file bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MediaSignature {
    /// DVD Video Manager information or backup file (`DVDVIDEO-VMG`).
    DvdVmg,
    /// DVD Video Title Set information or backup file (`DVDVIDEO-VTS`).
    DvdVts,
    /// IEC 61834 / SMPTE 314M raw DV DIF stream (`.dv` / `.dif`).
    Dv,
    /// ISO Base Media container (MP4 / M4V / M4A / 3GP / ALAC-in-MP4).
    IsoBaseMedia,
    /// Apple QuickTime container (`.mov`).
    QuickTime,
    /// EBML Matroska / WebM container (`.mkv` / `.webm` / `.mka`).
    Matroska,
    /// RIFF Audio Video Interleave (`.avi`).
    Avi,
    /// RIFF WAVE audio (`.wav`).
    Wave,
    /// Interchange File Format audio (`.aif` / `.aiff` / `.aifc`).
    Aiff,
    /// Free Lossless Audio Codec (`.flac`).
    Flac,
    /// Ogg container (`.ogg` / `.oga` / `.ogv` / `.opus`).
    Ogg,
    /// Flash Video (`.flv`).
    Flv,
    /// Advanced Systems Format (`.asf` / `.wmv` / `.wma`).
    Asf,
    /// MPEG Program Stream / DVD Video Object (`.mpg` / `.mpeg` / `.vob`).
    MpegPs,
    /// MPEG video elementary stream (`.m2v` / `.m1v`).
    MpegEs,
    /// 188-byte MPEG Transport Stream (`.ts` / `.mts`).
    MpegTs,
    /// 192-byte BDAV MPEG Transport Stream (`.m2ts`).
    M2ts,
    /// Bink video first generation (`.bik`).
    Bink1,
    /// Bink video second generation (`.bk2`).
    Bink2,
    /// Smacker video (`.smk`).
    Smacker,
    /// Material Exchange Format (`.mxf`).
    Mxf,
    /// MPEG audio with ID3v2 tag or sync header (`.mp3` / `.mp2`).
    Mp3,
    /// ADTS Advanced Audio Coding stream (`.aac`).
    AacAdts,
    /// Apple Core Audio Format (`.caf`).
    Caf,
    /// RealMedia container (`.rm` / `.rmvb`).
    RealMedia,
    /// WavPack lossless audio (`.wv`).
    WavPack,
    /// Monkey's Audio lossless container (`.ape`).
    MonkeysAudio,
    /// IRCAM sound file (`.sf`), big- or little-endian.
    Ircam,
    /// Portable Voice Format voice file (`PVF1` binary or `PVF2` ASCII).
    Pvf,
    /// Sun/NeXT AU audio (`.au` / `.snd`): mu-law, A-law, big-endian PCM and
    /// IEEE float behind the `.snd` magic.
    Au,
}

impl MediaSignature {
    /// A neutral machine-readable format label for this signature.
    pub fn label(self) -> &'static str {
        match self {
            Self::DvdVmg => "dvd-vmg",
            Self::DvdVts => "dvd-vts",
            Self::Dv => "dv",
            Self::IsoBaseMedia => "mp4",
            Self::QuickTime => "mov",
            Self::Matroska => "mkv",
            Self::Avi => "avi",
            Self::Wave => "wav",
            Self::Aiff => "aiff",
            Self::Flac => "flac",
            Self::Ogg => "ogg",
            Self::Flv => "flv",
            Self::Asf => "asf",
            Self::MpegPs => "mpeg-ps",
            Self::MpegEs => "mpeg-es",
            Self::MpegTs => "mpeg-ts",
            Self::M2ts => "m2ts",
            Self::Bink1 => "bink",
            Self::Bink2 => "bink2",
            Self::Smacker => "smacker",
            Self::Mxf => "mxf",
            Self::Mp3 => "mp3",
            Self::AacAdts => "aac",
            Self::Caf => "caf",
            Self::RealMedia => "rm",
            Self::WavPack => "wavpack",
            Self::MonkeysAudio => "ape",
            Self::Ircam => "ircam-sf",
            Self::Pvf => "pvf",
            Self::Au => "au",
        }
    }

    /// The primary file extension associated with this signature.
    pub fn canonical_extension(self) -> &'static str {
        match self {
            Self::DvdVmg | Self::DvdVts => "ifo",
            Self::Dv => "dv",
            Self::IsoBaseMedia => "mp4",
            Self::QuickTime => "mov",
            Self::Matroska => "mkv",
            Self::Avi => "avi",
            Self::Wave => "wav",
            Self::Aiff => "aiff",
            Self::Flac => "flac",
            Self::Ogg => "ogg",
            Self::Flv => "flv",
            Self::Asf => "asf",
            Self::MpegPs => "mpg",
            Self::MpegEs => "m2v",
            Self::MpegTs => "ts",
            Self::M2ts => "m2ts",
            Self::Bink1 => "bik",
            Self::Bink2 => "bk2",
            Self::Smacker => "smk",
            Self::Mxf => "mxf",
            Self::Mp3 => "mp3",
            Self::AacAdts => "aac",
            Self::Caf => "caf",
            Self::RealMedia => "rm",
            Self::WavPack => "wv",
            Self::MonkeysAudio => "ape",
            Self::Ircam => "sf",
            Self::Pvf => "pvf",
            Self::Au => "au",
        }
    }
}

/// Inspect the leading bytes of a media file for a known container or
/// elementary-stream magic signature, including DVD IFO/BUP (`DVDVIDEO-VMG` /
/// `DVDVIDEO-VTS`) and raw IEC 61834 / SMPTE 314M DV DIF headers.
pub fn probe_magic(bytes: &[u8]) -> Option<MediaSignature> {
    if bytes.len() >= 12 && &bytes[..12] == b"DVDVIDEO-VMG" {
        return Some(MediaSignature::DvdVmg);
    }
    if bytes.len() >= 12 && &bytes[..12] == b"DVDVIDEO-VTS" {
        return Some(MediaSignature::DvdVts);
    }
    // Raw DV DIF sequence 0 header block 0: SCT=000 + reserved (0x1F),
    // Dseq=0000 + FSC=0 + reserved (0x07), DBN=0x00.
    if bytes.len() >= 3 && bytes[0] == 0x1F && bytes[1] == 0x07 && bytes[2] == 0x00 {
        return Some(MediaSignature::Dv);
    }
    if bytes.len() >= 12 && &bytes[4..8] == b"ftyp" {
        if &bytes[8..12] == b"qt  " {
            return Some(MediaSignature::QuickTime);
        }
        return Some(MediaSignature::IsoBaseMedia);
    }
    if bytes.len() >= 4 && bytes[..4] == [0x1A, 0x45, 0xDF, 0xA3] {
        return Some(MediaSignature::Matroska);
    }
    // Sun/NeXT AU: the `.snd` magic opens both `.au` and `.snd` files.
    if bytes.len() >= 4 && bytes[..4] == [0x2E, 0x73, 0x6E, 0x64] {
        return Some(MediaSignature::Au);
    }
    if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"AVI " {
        return Some(MediaSignature::Avi);
    }
    if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        return Some(MediaSignature::Wave);
    }
    if bytes.len() >= 12
        && &bytes[..4] == b"FORM"
        && (&bytes[8..12] == b"AIFF" || &bytes[8..12] == b"AIFC")
    {
        return Some(MediaSignature::Aiff);
    }
    // IRCAM sound file: libsndfile's masked marker pair (`IRCAM_BE_MASK` =
    // 0xFFFF00FF / `IRCAM_BE_MARKER` = 0x64A30000; `IRCAM_LE_MASK` =
    // 0xFF00FFFF / `IRCAM_LE_MARKER` = 0x0000A364) ignores the varying byte
    // (conventionally 0x01..=0x04), so the fixed disk-order bytes identify
    // big-endian `64 A3 <xx> 00` versus little-endian `00 <xx> A3 64`.
    if bytes.len() >= 4 {
        if (bytes[0] == 0x64 && bytes[1] == 0xA3 && bytes[3] == 0x00)
            || (bytes[0] == 0x00 && bytes[2] == 0xA3 && bytes[3] == 0x64)
        {
            return Some(MediaSignature::Ircam);
        }
    }
    if bytes.len() >= 4 && &bytes[..4] == b"fLaC" {
        return Some(MediaSignature::Flac);
    }
    if bytes.len() >= 4 && &bytes[..4] == b"OggS" {
        return Some(MediaSignature::Ogg);
    }
    if bytes.len() >= 4 && &bytes[..3] == b"FLV" && bytes[3] == 1 {
        return Some(MediaSignature::Flv);
    }
    if bytes.len() >= 16
        && bytes[..16]
            == [
                0x30, 0x26, 0xB2, 0x75, 0x8E, 0x66, 0xCF, 0x11, 0xA6, 0xD9, 0x00, 0xAA, 0x00,
                0x62, 0xCE, 0x6C,
            ]
    {
        return Some(MediaSignature::Asf);
    }
    if bytes.len() >= 4 && bytes[..4] == [0x00, 0x00, 0x01, 0xBA] {
        return Some(MediaSignature::MpegPs);
    }
    if bytes.len() >= 4 && bytes[..4] == [0x00, 0x00, 0x01, 0xB3] {
        return Some(MediaSignature::MpegEs);
    }
    if bytes.len() >= 376 && bytes[0] == 0x47 && bytes[188] == 0x47 {
        return Some(MediaSignature::MpegTs);
    }
    if bytes.len() >= 388 && bytes[4] == 0x47 && bytes[196] == 0x47 {
        return Some(MediaSignature::M2ts);
    }
    if bytes.len() >= 4 && &bytes[..3] == b"BIK" {
        return Some(MediaSignature::Bink1);
    }
    if bytes.len() >= 4 && &bytes[..3] == b"KB2" {
        return Some(MediaSignature::Bink2);
    }
    if bytes.len() >= 4 && &bytes[..3] == b"SMK" {
        return Some(MediaSignature::Smacker);
    }
    if bytes.len() >= 14
        && bytes[..14]
            == [
                0x06, 0x0E, 0x2B, 0x34, 0x02, 0x05, 0x01, 0x01, 0x0D, 0x01, 0x02, 0x01, 0x01, 0x02,
            ]
    {
        return Some(MediaSignature::Mxf);
    }
    if bytes.len() >= 4 && &bytes[..4] == b"caff" {
        return Some(MediaSignature::Caf);
    }
    if bytes.len() >= 4 && &bytes[..4] == b".RMF" {
        return Some(MediaSignature::RealMedia);
    }
    if bytes.len() >= 4 && &bytes[..4] == b"wvpk" {
        return Some(MediaSignature::WavPack);
    }
    if bytes.len() >= 4 && &bytes[..4] == b"MAC " {
        return Some(MediaSignature::MonkeysAudio);
    }
    // Portable Voice Format: a text version marker (`PVF1` binary samples or
    // `PVF2` ASCII samples) followed by a newline.
    if bytes.len() >= 5 && (&bytes[..5] == b"PVF1\n" || &bytes[..5] == b"PVF2\n") {
        return Some(MediaSignature::Pvf);
    }
    if bytes.len() >= 3 && &bytes[..3] == b"ID3" {
        return Some(MediaSignature::Mp3);
    }
    if bytes.len() >= 4 && bytes[0] == 0xFF {
        if (bytes[1] & 0xF6) == 0xF0 {
            return Some(MediaSignature::AacAdts);
        }
        if (bytes[1] & 0xE0) == 0xE0 && (bytes[1] & 0x18) != 0x08 && (bytes[1] & 0x06) != 0x00 {
            return Some(MediaSignature::Mp3);
        }
    }
    None
}

/// Open a regular file, read its leading bytes and detect its media signature.
pub fn probe_magic_file(path: &Path) -> Result<Option<MediaSignature>, String> {
    let mut file = fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut head = [0u8; 512];
    let mut filled = 0usize;
    while filled < head.len() {
        match file.read(&mut head[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("read {}: {e}", path.display())),
        }
    }
    Ok(probe_magic(&head[..filled]))
}

/// Parse a caller-supplied extension list (comma-, semicolon- or
/// whitespace-separated, with optional leading dots) into canonical
/// lowercased extensions with duplicates removed.
pub fn parse_extensions(spec: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in spec.split(|c: char| c == ',' || c == ';' || c.is_whitespace()) {
        let ext = raw.trim().trim_start_matches('.').to_ascii_lowercase();
        if !ext.is_empty() && !out.contains(&ext) {
            out.push(ext);
        }
    }
    out
}

/// The default unified extension union formatted as a comma-separated list.
pub fn default_extensions_csv() -> String {
    DEFAULT_MEDIA_EXTENSIONS.join(",")
}

/// The audio marker words the title drops: they name the audio track, not
/// the title.
const AUDIO_MARKER_WORDS: [&str; 11] = [
    "ddp",
    "dd",
    "eac3",
    "ac3",
    "aac",
    "dts",
    "dtsx",
    "truehd",
    "atmos",
    "ma",
    "dolbydigital",
];

/// The fixed codec efficiency ranking the product uses to break quality
/// ties at equal picture height: AV1 outranks HEVC, HEVC outranks VP9, and
/// so on down to the oldest formats.
const CODEC_EFFICIENCY_ORDER: [VideoCodec; 7] = [
    VideoCodec::Av1,
    VideoCodec::Hevc,
    VideoCodec::Vp9,
    VideoCodec::H264,
    VideoCodec::Mpeg2,
    VideoCodec::Xvid,
    VideoCodec::Divx,
];

/// Whether a path matches any configured media extension (case-insensitive,
/// ignoring an optional leading dot on configured entries).
pub fn is_media_with<S: AsRef<str>>(path: &Path, extensions: &[S]) -> bool {
    let Some(ext) = path.extension().and_then(|extension| extension.to_str()) else {
        return false;
    };
    let lower = ext.to_ascii_lowercase();
    extensions.iter().any(|allowed| {
        allowed
            .as_ref()
            .trim()
            .trim_start_matches('.')
            .eq_ignore_ascii_case(&lower)
    })
}

/// Whether a path names a media file recognized by configured extensions or,
/// when `probe_content` is enabled, by its on-disk magic byte signature.
pub fn is_media_or_probe_with<S: AsRef<str>>(
    path: &Path,
    extensions: &[S],
    probe_content: bool,
) -> bool {
    if is_media_with(path, extensions) {
        return true;
    }
    if probe_content && path.is_file() {
        return probe_magic_file(path).ok().flatten().is_some();
    }
    false
}

/// Whether a path names a media file the organizer recognizes under the
/// default unified format union.
pub fn is_media(path: &Path) -> bool {
    is_media_with(path, DEFAULT_MEDIA_EXTENSIONS)
}

/// True when `path` belongs to a DVD-Video, DVD-Audio, Blu-ray BDMV or BDAV
/// structural layout whose filenames and relative hierarchy are mandated by
/// the disc format (`VIDEO_TS.IFO`/`.BUP`/`.VOB`, `VTS_NN_M.*`, `BDMV/*`,
/// `AUDIO_TS/*`, `.ifo`, `.bup`, `.bdmv`, `.mpls`, `.clpi`).
pub fn is_reserved_disc_structure(path: &Path) -> bool {
    if let Some(parent) = path.parent() {
        for component in parent.components() {
            if let std::path::Component::Normal(name) = component {
                let lower = name.to_string_lossy().to_ascii_lowercase();
                if matches!(
                    lower.as_str(),
                    "video_ts"
                        | "audio_ts"
                        | "bdmv"
                        | "bdav"
                        | "certificate"
                        | "aacs"
                        | "jacket_p"
                ) {
                    return true;
                }
            }
        }
    }
    let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let lower = file_name.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "video_ts.ifo"
            | "video_ts.bup"
            | "video_ts.vob"
            | "index.bdmv"
            | "movieobject.bdmv"
            | "sound.bdmv"
    ) {
        return true;
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase());
    if matches!(
        ext.as_deref(),
        Some("ifo" | "bup" | "bdmv" | "mpls" | "clpi" | "bdjo")
    ) {
        return true;
    }
    if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
        let stem_lower = stem.to_ascii_lowercase();
        for prefix in ["vts_", "ats_"] {
            if let Some(rest) = stem_lower.strip_prefix(prefix) {
                if !rest.is_empty()
                    && rest.bytes().any(|b| b.is_ascii_digit())
                    && rest.bytes().all(|b| b.is_ascii_digit() || b == b'_')
                    && matches!(ext.as_deref(), Some("ifo" | "bup" | "vob" | "aob"))
                {
                    return true;
                }
            }
        }
    }
    false
}

/// Enumerate recognized regular files in a folder using explicit extensions
/// and optional content-signature probing.
pub fn media_in_folder_with<S: AsRef<str>>(
    folder: &Path,
    extensions: &[S],
    probe_content: bool,
) -> Result<Vec<PathBuf>, String> {
    let mut files = Vec::new();
    for entry in fs::read_dir(folder).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let kind = entry.file_type().map_err(|e| e.to_string())?;
        if kind.is_file() && is_media_or_probe_with(&entry.path(), extensions, probe_content) {
            files.push(entry.path());
        }
    }
    files.sort();
    Ok(files)
}

/// Enumerate recognized regular files in a recording folder for batch ingest.
pub fn media_in_folder(folder: &Path) -> Result<Vec<PathBuf>, String> {
    media_in_folder_with(folder, DEFAULT_MEDIA_EXTENSIONS, true)
}

// ---------------------------------------------------------------------------
// Tags
// ---------------------------------------------------------------------------

/// The kind of media a file name states. A file that states no series or
/// music rule is read as a movie.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MediaKind {
    /// One whole file is one title.
    #[default]
    Movie,
    /// One episode of a show: a season and an episode number.
    Series,
    /// One track of an album: an artist, an album and a track number.
    Music,
}

/// The high dynamic range format a file name states.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HdrFormat {
    /// Standard dynamic range.
    Sdr,
    /// HDR10.
    Hdr10,
    /// Hybrid log-gamma.
    Hlg,
    /// HDR10+.
    Hdr10Plus,
    /// Dolby Vision.
    DolbyVision,
}

/// The video codec a file name states.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VideoCodec {
    /// AV1.
    Av1,
    /// H.265 / HEVC.
    Hevc,
    /// VP9.
    Vp9,
    /// H.264 / AVC.
    H264,
    /// MPEG-2.
    Mpeg2,
    /// Xvid.
    Xvid,
    /// DivX.
    Divx,
}

impl MediaKind {
    /// The name the kind is written as.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Movie => "movie",
            Self::Series => "series",
            Self::Music => "music",
        }
    }
    fn from_str(text: &str) -> Result<Self, String> {
        match text {
            "movie" => Ok(Self::Movie),
            "series" => Ok(Self::Series),
            "music" => Ok(Self::Music),
            other => Err(format!("the unknown media kind {other:?}")),
        }
    }
}

impl HdrFormat {
    /// The name the format is written as.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Sdr => "sdr",
            Self::Hdr10 => "hdr10",
            Self::Hlg => "hlg",
            Self::Hdr10Plus => "hdr10plus",
            Self::DolbyVision => "dolbyvision",
        }
    }
    fn from_str(text: &str) -> Result<Self, String> {
        match text {
            "sdr" => Ok(Self::Sdr),
            "hdr10" => Ok(Self::Hdr10),
            "hlg" => Ok(Self::Hlg),
            "hdr10plus" => Ok(Self::Hdr10Plus),
            "dolbyvision" => Ok(Self::DolbyVision),
            other => Err(format!("the unknown HDR format {other:?}")),
        }
    }
    /// The ranking a stated HDR format carries in a quality comparison:
    /// Dolby Vision over HDR10+, HDR10+ over HLG, HLG over HDR10, and
    /// standard dynamic range below every high dynamic range format.
    fn rank(&self) -> u32 {
        match self {
            Self::Sdr => 0,
            Self::Hdr10 => 1,
            Self::Hlg => 2,
            Self::Hdr10Plus => 3,
            Self::DolbyVision => 4,
        }
    }
}

impl VideoCodec {
    /// The name the codec is written as.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Av1 => "av1",
            Self::Hevc => "hevc",
            Self::Vp9 => "vp9",
            Self::H264 => "h264",
            Self::Mpeg2 => "mpeg2",
            Self::Xvid => "xvid",
            Self::Divx => "divx",
        }
    }
    fn from_str(text: &str) -> Result<Self, String> {
        match text {
            "av1" => Ok(Self::Av1),
            "hevc" => Ok(Self::Hevc),
            "vp9" => Ok(Self::Vp9),
            "h264" => Ok(Self::H264),
            "mpeg2" => Ok(Self::Mpeg2),
            "xvid" => Ok(Self::Xvid),
            "divx" => Ok(Self::Divx),
            other => Err(format!("the unknown video codec {other:?}")),
        }
    }
    /// The efficiency rank of the codec: the earlier a codec stands in the
    /// product's fixed efficiency order, the higher it ranks. An absent
    /// codec ranks zero.
    fn rank(&self) -> u32 {
        CODEC_EFFICIENCY_ORDER
            .iter()
            .position(|listed| listed == self)
            .map(|position| (CODEC_EFFICIENCY_ORDER.len() - position) as u32)
            .unwrap_or(0)
    }
}

/// Everything a file name states about one piece of media. Every field
/// except the kind is absent when the name states nothing about it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MediaTags {
    /// The kind of media the name states.
    pub kind: MediaKind,
    /// The movie title, the series show name, or the music track title.
    pub title: Option<String>,
    /// The season number of a series episode.
    pub season: Option<u32>,
    /// The episode number of a series episode.
    pub episode: Option<u32>,
    /// The music artist.
    pub artist: Option<String>,
    /// The music album.
    pub album: Option<String>,
    /// The music track number.
    pub track: Option<u32>,
    /// The year the name states.
    pub year: Option<u32>,
    /// The picture height in pixels the name states.
    pub resolution: Option<u32>,
    /// The HDR format the name states.
    pub hdr: Option<HdrFormat>,
    /// The video codec the name states.
    pub video_codec: Option<VideoCodec>,
    /// The audio channel count the name states.
    pub audio_channels: Option<u32>,
}

/// The auto-tagger: reads one file name and returns every tag it states.
///
/// The rules, in the order they are applied:
///
/// * a season-episode marker - `S02E05`, the split form `S02 E05`, or the
///   `1x05` form - makes the file a series episode, and the show name is
///   the cleaned text before the marker;
/// * otherwise a dash-delimited name carrying a pure-number track segment
///   makes the file a music track: the first segment is the artist, any
///   segments between the artist and the track number are the album, and
///   the text after the track number is the track title;
/// * otherwise the file is a movie and the cleaned text is the title;
/// * a four-digit token starting `19` or `20` is the year;
/// * a token of three or four digits ending `p` is the picture height, and
///   `4k` or `uhd` is 2160;
/// * the first codec token in the name states the codec, checked against
///   the fixed vocabulary `x264`, `h264`, `avc`, `x265`, `h265`, `hevc`,
///   `av1`, `vp9`, `vp 9`, `mpeg2`, `mpeg 2`, `xvid` and `divx`;
/// * the highest specific HDR marker wins when several are present:
///   Dolby Vision over HDR10+, HDR10+ over HLG, HLG over HDR10;
/// * a `a.b` digit pair bounded by non-digits states the audio channel
///   count as the sum of its two digits, so `5.1` is six channels.
///
/// The title the tagger returns is the cleaned name with every tag word
/// removed: the marker, the year, the resolution, the codec, the HDR
/// marker, the channel pair, any bracketed release tag, and - for a movie
/// - a trailing dash-delimited release group that follows a stated tag.
pub fn auto_tag(path: &Path) -> MediaTags {
    let stem = path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("")
        .to_owned();
    auto_tag_stem(&stem)
}

/// The auto-tagger over one file name stem. See [`auto_tag`] for the rules.
pub fn auto_tag_stem(stem: &str) -> MediaTags {
    let tokens = tokenize(stem);
    let mut tags = MediaTags::default();

    // The delivery facts are read from the whole name, whatever the kind.
    let mut removals: Vec<(usize, usize)> = Vec::new();
    if let Some((year, start, end)) = scan_year(&tokens) {
        tags.year = Some(year);
        removals.push((start, end));
    }
    if let Some((height, start, end)) = scan_resolution(&tokens) {
        tags.resolution = Some(height);
        removals.push((start, end));
    }
    if let Some((codec, spans)) = scan_codec(&tokens) {
        tags.video_codec = Some(codec);
        removals.extend(spans);
    }
    if let Some((hdr, spans)) = scan_hdr(&tokens, stem) {
        tags.hdr = Some(hdr);
        removals.extend(spans);
    }
    if let Some((start, end, channels)) = scan_channels(stem) {
        tags.audio_channels = Some(channels);
        removals.push((start, end));
    }
    removals.extend(bracket_spans(stem));
    // Audio marker words name the audio track, not the title.
    for token in &tokens {
        let lower = token.0.to_ascii_lowercase();
        if AUDIO_MARKER_WORDS.contains(&lower.as_str()) {
            let covered = removals
                .iter()
                .any(|(start, end)| token.1 >= *start && token.2 <= *end);
            if !covered {
                removals.push((token.1, token.2));
            }
        }
    }

    // The season-episode marker decides the kind.
    match scan_season_episode(&tokens) {
        Some((_index, season, episode, span)) => {
            tags.kind = MediaKind::Series;
            tags.season = Some(season);
            tags.episode = Some(episode);
            let title = title_from(stem, span.0, &removals);
            tags.title = non_empty_title(title);
        }
        None => {
            tags.kind = MediaKind::Movie;
            // A trailing dash-delimited release group behind a stated tag
            // is not part of the movie title.
            if let Some(span) = trailing_release_group(stem, &tokens, &removals) {
                removals.push(span);
            }
            let title = title_from(stem, stem.len(), &removals);
            tags.title = non_empty_title(title);
        }
    }

    // The music rule runs only when no series marker stands.
    if tags.kind == MediaKind::Movie {
        let unbracketed = remove_spans(stem, &bracket_spans(stem));
        if let Some(music) = scan_music(&unbracketed) {
            tags.kind = MediaKind::Music;
            tags.artist = music.artist;
            tags.album = music.album;
            tags.track = Some(music.track);
            tags.title = music.title;
        }
    }
    tags
}

/// One token of a file name: its text and its byte span in the stem.
type Token = (String, usize, usize);

/// Splits a stem into its alphanumeric runs. Every other character is a
/// separator.
fn tokenize(stem: &str) -> Vec<Token> {
    let mut tokens = Vec::new();
    let mut start: Option<usize> = None;
    for (offset, character) in stem.char_indices() {
        if character.is_alphanumeric() {
            if start.is_none() {
                start = Some(offset);
            }
        } else if let Some(begin) = start.take() {
            tokens.push((stem[begin..offset].to_owned(), begin, offset));
        }
    }
    if let Some(begin) = start {
        tokens.push((stem[begin..].to_owned(), begin, stem.len()));
    }
    tokens
}

/// Reads a season-episode marker from the token stream: `S02E05`, the split
/// form `S02 E05`, or the `1x05` form. The first marker in the name wins.
/// Returns the token index, the season, the episode and the marker's byte
/// span.
fn scan_season_episode(tokens: &[Token]) -> Option<(usize, u32, u32, (usize, usize))> {
    for index in 0..tokens.len() {
        let lower = tokens[index].0.to_ascii_lowercase();
        if let Some((season, episode)) = parse_se_marker(&lower) {
            let span = (tokens[index].1, tokens[index].2);
            return Some((index, season, episode, span));
        }
        if let Some((season, episode)) = parse_x_marker(&lower) {
            let span = (tokens[index].1, tokens[index].2);
            return Some((index, season, episode, span));
        }
        // The split form: `S02` followed directly by `E05`.
        if index + 1 < tokens.len() {
            if let Some(season) = marker_digits(lower.strip_prefix('s')) {
                let next = tokens[index + 1].0.to_ascii_lowercase();
                if let Some(episode) = marker_digits(next.strip_prefix('e')) {
                    let span = (tokens[index].1, tokens[index + 1].2);
                    return Some((index, season, episode, span));
                }
            }
        }
    }
    None
}

/// The digits of an `S` or `E` marker token: one to three digits.
fn marker_digits(rest: Option<&str>) -> Option<u32> {
    let rest = rest?;
    if rest.is_empty() || rest.len() > 3 || !rest.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    rest.parse::<u32>().ok()
}

/// Parses the digit pair of an `S02E05` style marker.
fn parse_se_marker(lower: &str) -> Option<(u32, u32)> {
    let rest = lower.strip_prefix('s')?;
    let split = rest.find('e')?;
    if split == 0 || split > 3 || rest[split + 1..].is_empty() || rest[split + 1..].len() > 3 {
        return None;
    }
    let season = rest[..split].parse::<u32>().ok()?;
    let episode = rest[split + 1..].parse::<u32>().ok()?;
    Some((season, episode))
}

/// Parses the digit pair of a `1x05` style marker: one or two digits, `x`,
/// two or three digits.
fn parse_x_marker(lower: &str) -> Option<(u32, u32)> {
    let split = lower.find('x')?;
    if split == 0 || split > 2 {
        return None;
    }
    let episode = &lower[split + 1..];
    if episode.len() < 2 || episode.len() > 3 || !episode.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let season = lower[..split].parse::<u32>().ok()?;
    let episode = episode.parse::<u32>().ok()?;
    Some((season, episode))
}

/// Reads the year: a four-digit token starting `19` or `20`. A bare
/// `1080` or `2160` is a resolution, not a year. The first such token
/// wins. Returns the year and the token's byte span.
fn scan_year(tokens: &[Token]) -> Option<(u32, usize, usize)> {
    for token in tokens {
        if token.0.len() == 4 && token.0.chars().all(|c| c.is_ascii_digit()) {
            let bytes = token.0.as_bytes();
            let starts =
                (bytes[0] == b'1' && bytes[1] == b'9') || (bytes[0] == b'2' && bytes[1] == b'0');
            if starts {
                return token
                    .0
                    .parse::<u32>()
                    .ok()
                    .map(|year| (year, token.1, token.2));
            }
        }
    }
    None
}

/// Reads the picture height: a token of three or four digits ending `p`, or
/// the `4k` and `uhd` markers for 2160. The first such token wins. Returns
/// the height and the token's byte span.
fn scan_resolution(tokens: &[Token]) -> Option<(u32, usize, usize)> {
    for token in tokens {
        let lower = token.0.to_ascii_lowercase();
        if let Some(digits) = lower.strip_suffix('p') {
            if (digits.len() == 3 || digits.len() == 4)
                && digits.chars().all(|c| c.is_ascii_digit())
            {
                if let Ok(height) = digits.parse::<u32>() {
                    if height > 0 {
                        return Some((height, token.1, token.2));
                    }
                }
            }
        }
        if lower == "4k" || lower == "uhd" {
            return Some((2160, token.1, token.2));
        }
    }
    None
}

/// Reads the video codec: the first token in the name that matches the
/// fixed vocabulary. The pair forms `vp 9` and `mpeg 2` are read across
/// adjacent tokens. Returns the codec and the byte spans it occupies.
fn scan_codec(tokens: &[Token]) -> Option<(VideoCodec, Vec<(usize, usize)>)> {
    for index in 0..tokens.len() {
        let lower = tokens[index].0.to_ascii_lowercase();
        let span = (tokens[index].1, tokens[index].2);
        if contains_any(&lower, &["x264", "h264", "avc"]) {
            return Some((VideoCodec::H264, vec![span]));
        }
        if contains_any(&lower, &["x265", "h265", "hevc"]) {
            return Some((VideoCodec::Hevc, vec![span]));
        }
        if lower.contains("av1") {
            return Some((VideoCodec::Av1, vec![span]));
        }
        if lower.contains("vp9") {
            return Some((VideoCodec::Vp9, vec![span]));
        }
        if lower.contains("mpeg2") {
            return Some((VideoCodec::Mpeg2, vec![span]));
        }
        if lower.contains("xvid") {
            return Some((VideoCodec::Xvid, vec![span]));
        }
        if lower.contains("divx") {
            return Some((VideoCodec::Divx, vec![span]));
        }
        if index + 1 < tokens.len() {
            let next = tokens[index + 1].0.to_ascii_lowercase();
            let pair_span = (tokens[index].1, tokens[index + 1].2);
            if lower == "vp" && next == "9" {
                return Some((VideoCodec::Vp9, vec![pair_span]));
            }
            if lower == "mpeg" && next == "2" {
                return Some((VideoCodec::Mpeg2, vec![pair_span]));
            }
        }
    }
    None
}

/// Reads the HDR format: the highest specific marker present. A `hdr10`
/// token immediately followed by `+` is HDR10+, and `hdr10plus` is the same.
/// `dv`, `dovi` and `dolbyvision` all name Dolby Vision. Returns the format
/// and the byte span of every HDR marker found, so each marker leaves the
/// title.
fn scan_hdr(tokens: &[Token], stem: &str) -> Option<(HdrFormat, Vec<(usize, usize)>)> {
    let mut winner: Option<(HdrFormat, (usize, usize))> = None;
    let mut spans: Vec<(usize, usize)> = Vec::new();
    for token in tokens {
        let lower = token.0.to_ascii_lowercase();
        let candidate = if lower == "dv" || lower == "dovi" || lower == "dolbyvision" {
            Some(HdrFormat::DolbyVision)
        } else if lower == "hdr10plus" {
            Some(HdrFormat::Hdr10Plus)
        } else if lower == "hdr10" {
            // `HDR10+` splits into the token `hdr10` plus a `+` separator.
            if stem[token.2..].starts_with('+') {
                Some(HdrFormat::Hdr10Plus)
            } else {
                Some(HdrFormat::Hdr10)
            }
        } else if lower == "hlg" {
            Some(HdrFormat::Hlg)
        } else if lower == "hdr" {
            Some(HdrFormat::Hdr10)
        } else {
            None
        };
        if let Some(candidate) = candidate {
            let span = (token.1, token.2);
            spans.push(span);
            if winner.map_or(true, |(current, _)| candidate.rank() > current.rank()) {
                winner = Some((candidate, span));
            }
        }
    }
    winner.map(|(format, _)| (format, spans))
}

/// Reads the audio channel count: a `a.b` digit pair bounded by non-digits
/// states the sum of its two digits, so `5.1` is six channels. A pair that
/// is itself followed by another `.digit` pair belongs to the pair behind
/// it - `EAC3.5.1` states five point one, not three point five - so such a
/// pair is passed over. The first surviving pair wins. Returns the byte
/// span of the pair and the channel count.
fn scan_channels(stem: &str) -> Option<(usize, usize, u32)> {
    let bytes = stem.as_bytes();
    let mut index = 0;
    while index + 2 < bytes.len() {
        if bytes[index].is_ascii_digit()
            && bytes[index + 1] == b'.'
            && bytes[index + 2].is_ascii_digit()
        {
            let before = index == 0 || !bytes[index - 1].is_ascii_digit();
            let after = index + 3 >= bytes.len() || !bytes[index + 3].is_ascii_digit();
            let followed_by_pair = index + 4 < bytes.len()
                && bytes[index + 3] == b'.'
                && bytes[index + 4].is_ascii_digit();
            if before && after && !followed_by_pair {
                let channels = (bytes[index] - b'0') as u32 + (bytes[index + 2] - b'0') as u32;
                // An audio marker word rides ahead of the pair: `DDP5.1`
                // states one channel marker, so the span covers the word
                // attached directly in front of the pair.
                let mut start = index;
                while start > 0 && bytes[start - 1].is_ascii_alphabetic() {
                    start -= 1;
                }
                return Some((start, index + 3, channels));
            }
        }
        index += 1;
    }
    None
}

/// The byte spans of every bracketed run in the stem: `[` to `]`, or an
/// unclosed `[` to the end.
fn bracket_spans(stem: &str) -> Vec<(usize, usize)> {
    let bytes = stem.as_bytes();
    let mut spans = Vec::new();
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'[' {
            let end = match stem[index + 1..].find(']') {
                Some(offset) => index + 1 + offset + 1,
                None => stem.len(),
            };
            spans.push((index, end));
            index = end;
        } else {
            index += 1;
        }
    }
    spans
}

/// The trailing dash-delimited release group: the last token of the name
/// when it is alphabetic, stands behind a `-` separator, is not itself a
/// tag word, and the name states at least one tag before it. Returns the
/// token's byte span.
fn trailing_release_group(
    stem: &str,
    tokens: &[Token],
    removals: &[(usize, usize)],
) -> Option<(usize, usize)> {
    let last = tokens.last()?;
    if removals.is_empty() {
        return None;
    }
    if !last.0.chars().all(|c| c.is_alphabetic()) {
        return None;
    }
    if removals
        .iter()
        .any(|(start, end)| last.1 >= *start && last.1 < *end)
    {
        return None;
    }
    // The character behind the token, across any spaces, must be `-`.
    let bytes = stem.as_bytes();
    let mut index = last.1;
    while index > 0 && bytes[index - 1] == b' ' {
        index -= 1;
    }
    if index > 0 && bytes[index - 1] == b'-' {
        Some((last.1, last.2))
    } else {
        None
    }
}

/// One reading of a music file name by the music rule.
struct MusicReading {
    artist: Option<String>,
    album: Option<String>,
    track: u32,
    title: Option<String>,
}

/// The music rule: a dash-delimited name carrying a pure-number track
/// segment. The track segment is the first segment that starts with a
/// pure-number word; a leading number in a single-segment name is also
/// read as the track. The name must carry at least one alphabetic segment.
/// Returns the artist, the album, the track number and the track title.
fn scan_music(stem: &str) -> Option<MusicReading> {
    let segments: Vec<&str> = stem
        .split('-')
        .map(str::trim)
        .filter(|segment| !segment.is_empty())
        .collect();
    if segments.is_empty() {
        return None;
    }
    if segments.len() < 2 && !starts_with_track_number(segments[0]) {
        return None;
    }
    let track_index = segments
        .iter()
        .position(|segment| starts_with_track_number(segment))?;
    if !segments
        .iter()
        .any(|segment| segment.chars().any(|c| c.is_alphabetic()))
    {
        return None;
    }
    let track = track_number(segments[track_index])?;
    let artist = if track_index == 0 {
        None
    } else {
        non_empty_title(clean_text(segments[0]))
    };
    let album = if track_index >= 2 {
        non_empty_title(clean_text(&segments[1..track_index].join(" ")))
    } else {
        None
    };
    let title = if track_index + 1 < segments.len() {
        non_empty_title(clean_text(&segments[track_index + 1..].join(" ")))
    } else {
        // The track number shares its segment with the title: `05 Title`.
        let words: Vec<&str> = segments[track_index].split_whitespace().collect();
        non_empty_title(clean_text(&words[1..].join(" ")))
    };
    Some(MusicReading {
        artist,
        album,
        track,
        title,
    })
}

/// True when the segment starts with a pure-number word of up to three
/// digits.
fn starts_with_track_number(segment: &str) -> bool {
    match segment.split_whitespace().next() {
        Some(word) => is_pure_number(word, 3),
        None => false,
    }
}

/// Reads the track number of a segment that carries it as its first word.
fn track_number(segment: &str) -> Option<u32> {
    let word = segment.split_whitespace().next()?;
    if is_pure_number(word, 3) {
        word.parse::<u32>().ok()
    } else {
        None
    }
}

/// True when the word is one to `max` digits, all of them.
fn is_pure_number(word: &str, max: usize) -> bool {
    !word.is_empty() && word.len() <= max && word.chars().all(|c| c.is_ascii_digit())
}

/// The canonical name the organizer builds for one set of tags: the
/// identity it states and no delivery fact. A series name carries
/// `S02E05`; a movie name carries the year in parentheses; a music name
/// carries artist, album, track number and title as dash-delimited parts.
/// Each text part is cleaned on its own: a clean pass over the joined
/// name would eat the dash joiners and the parentheses.
pub fn canonical_stem(tags: &MediaTags) -> String {
    let part = |text: &Option<String>| clean_text(text.as_deref().unwrap_or(""));
    match tags.kind {
        MediaKind::Movie => {
            let title = part(&tags.title);
            match tags.year {
                Some(year) => join_parts(&[title, format!("({year})")]),
                None => title,
            }
        }
        MediaKind::Series => {
            let title = part(&tags.title);
            let marker = match (tags.season, tags.episode) {
                (Some(season), Some(episode)) => Some(format!("S{season:02}E{episode:02}")),
                _ => None,
            };
            join_parts(&[title, marker.unwrap_or_default()])
        }
        MediaKind::Music => {
            let artist = part(&tags.artist);
            let album = part(&tags.album);
            let track = tags.track.map(|track| format!("{track:02}"));
            let title = part(&tags.title);
            join_parts(&[artist, album, track.unwrap_or_default(), title])
        }
    }
}

/// The canonical name the organizer gives one file: the canonical stem of
/// the tags its name states, plus the lower-cased original extension.
/// Reserved DVD-Video and BDMV structural filenames are returned untouched.
pub fn normalized_file_name(path: &Path) -> String {
    if is_reserved_disc_structure(path) {
        return path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
    }
    let canonical = canonical_stem(&auto_tag(path));
    match path.extension().and_then(|extension| extension.to_str()) {
        Some(extension) => format!("{canonical}.{}", extension.to_ascii_lowercase()),
        None => canonical,
    }
}

/// Joins the non-empty parts with ` - `.
fn join_parts(parts: &[String]) -> String {
    let kept: Vec<&str> = parts
        .iter()
        .map(String::as_str)
        .filter(|part| !part.trim().is_empty())
        .collect();
    kept.join(" - ")
}

/// Reduces text to its alphanumeric words joined by single spaces, with no
/// leading or trailing separator.
fn clean_text(text: &str) -> String {
    let mut out = String::new();
    let mut space = false;
    for character in text.chars() {
        if character.is_alphanumeric() {
            if space && !out.is_empty() {
                out.push(' ');
            }
            out.push(character);
            space = false;
        } else {
            space = true;
        }
    }
    out
}

/// The title text: the stem up to `limit`, with the recorded tag spans
/// removed and the remainder cleaned.
fn title_from(stem: &str, limit: usize, removals: &[(usize, usize)]) -> String {
    let mut spans: Vec<(usize, usize)> = removals
        .iter()
        .copied()
        .filter(|(start, end)| *start < limit && *end <= limit)
        .collect();
    spans.sort();
    clean_text(&remove_spans_upto(&stem, &spans, limit))
}

/// Removes the sorted, non-overlapping spans from the stem up to `limit`.
fn remove_spans_upto(stem: &str, spans: &[(usize, usize)], limit: usize) -> String {
    let mut out = String::new();
    let mut last = 0;
    for (start, end) in spans {
        if *start < last {
            continue;
        }
        out.push_str(&stem[last..*start]);
        last = *end;
    }
    out.push_str(&stem[last..limit]);
    out
}

/// Removes every span from the whole stem.
fn remove_spans(stem: &str, spans: &[(usize, usize)]) -> String {
    let limit = stem.len();
    let mut sorted: Vec<(usize, usize)> = spans.to_vec();
    sorted.sort();
    remove_spans_upto(stem, &sorted, limit)
}

/// A cleaned title, or `None` when no title text survives.
fn non_empty_title(text: String) -> Option<String> {
    if text.trim().is_empty() {
        None
    } else {
        Some(text)
    }
}

fn contains_any(text: &str, needles: &[&str]) -> bool {
    needles.iter().any(|needle| text.contains(needle))
}

/// The identity key of a set of tags: the SHA-256 of the canonical identity
/// string the tags state. Two names whose tags normalize alike carry one
/// key, whatever their delivery facts, their letter case or their
/// containers.
pub fn identity_key(tags: &MediaTags) -> String {
    let canonical = format!(
        "{}|{}|{}|{}|{}|{}|{}|{}",
        tags.kind.as_str(),
        tags.title.as_deref().unwrap_or("-").to_lowercase(),
        tags.season
            .map_or_else(|| "-".to_owned(), |value| value.to_string()),
        tags.episode
            .map_or_else(|| "-".to_owned(), |value| value.to_string()),
        tags.artist.as_deref().unwrap_or("-").to_lowercase(),
        tags.album.as_deref().unwrap_or("-").to_lowercase(),
        tags.track
            .map_or_else(|| "-".to_owned(), |value| value.to_string()),
        tags.year
            .map_or_else(|| "-".to_owned(), |value| value.to_string()),
    );
    format!("{:x}", Sha256::digest(canonical.as_bytes()))
}

// ---------------------------------------------------------------------------
// Measured quality facts and the ranking
// ---------------------------------------------------------------------------

/// The measured facts of one copy, as the organizer compares them. Every
/// measurement is caller supplied; the module measures nothing itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QualityFacts {
    /// The file size in bytes.
    pub size_bytes: u64,
    /// The measured picture height in pixels.
    pub height: Option<u32>,
    /// The measured encode bitrate in kilobits per second.
    pub bitrate_kbps: Option<u64>,
    /// The measured video codec.
    pub video_codec: Option<VideoCodec>,
    /// The measured audio channel count.
    pub audio_channels: Option<u32>,
    /// The measured HDR format.
    pub hdr: Option<HdrFormat>,
}

/// The total order the product ranks two copies by: picture height first,
/// then HDR, then codec efficiency, then audio channels, then bitrate, then
/// size. An absent measurement ranks below every present one.
pub fn compare_quality(left: &QualityFacts, right: &QualityFacts) -> Ordering {
    optional_higher_first(left.height, right.height)
        .then_with(|| optional_higher_first(hdr_rank(left.hdr), hdr_rank(right.hdr)))
        .then_with(|| {
            optional_higher_first(codec_rank(left.video_codec), codec_rank(right.video_codec))
        })
        .then_with(|| optional_higher_first(left.audio_channels, right.audio_channels))
        .then_with(|| optional_higher_first(left.bitrate_kbps, right.bitrate_kbps))
        .then_with(|| left.size_bytes.cmp(&right.size_bytes))
}

/// True when the candidate copy outranks the incumbent: the candidate is an
/// upgrade to keep.
pub fn is_upgrade(candidate: &QualityFacts, incumbent: &QualityFacts) -> bool {
    compare_quality(candidate, incumbent) == Ordering::Greater
}

/// The ranking an optional HDR measurement carries.
fn hdr_rank(hdr: Option<HdrFormat>) -> Option<u32> {
    hdr.map(|format| format.rank())
}

/// The ranking an optional codec measurement carries.
fn codec_rank(codec: Option<VideoCodec>) -> Option<u32> {
    codec.map(|codec| codec.rank())
}

/// Orders two optional measurements, highest first: an absent measurement
/// ranks below every present one, and among present ones the larger wins.
fn optional_higher_first<T: Ord>(left: Option<T>, right: Option<T>) -> Ordering {
    match (left, right) {
        (None, None) => Ordering::Equal,
        (None, Some(_)) => Ordering::Less,
        (Some(_), None) => Ordering::Greater,
        (Some(a), Some(b)) => a.cmp(&b),
    }
}

// ---------------------------------------------------------------------------
// The catalog
// ---------------------------------------------------------------------------

/// One catalogued copy: the name it carries, its full path when scanned from
/// disk, the identity its tags state, and the measured facts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CatalogEntry {
    /// The identity key the entry's tags state.
    pub key: String,
    /// The file name, with no directory part.
    pub file_name: String,
    /// The full path when catalogued from disk, or `None` for name-only entries.
    pub path: Option<String>,
    /// The tags the entry's name states.
    pub tags: MediaTags,
    /// The measured facts, when they were measured.
    pub facts: Option<QualityFacts>,
}

/// The copies of one identity, ranked highest quality first.
pub struct DuplicateGroup {
    /// The identity every entry in the group states.
    pub key: String,
    /// The copies: highest quality first, and on a complete tie the
    /// alphabetically first name first. The first entry is the keeper.
    pub entries: Vec<CatalogEntry>,
}

impl DuplicateGroup {
    /// The copy the organizer keeps: the highest ranked one.
    pub fn keeper(&self) -> &CatalogEntry {
        &self.entries[0]
    }
}

/// Normalize a full path into a deterministic catalog map key.
fn catalog_path_slot(path: &str) -> String {
    path.replace('\\', "/")
}

/// True when a catalog entry represents a reserved DVD-Video or BDMV structure
/// file that must never be grouped as a duplicate media copy.
fn entry_is_disc_structure(entry: &CatalogEntry) -> bool {
    entry
        .path
        .as_deref()
        .is_some_and(|p| is_reserved_disc_structure(Path::new(p)))
        || is_reserved_disc_structure(Path::new(&entry.file_name))
}

/// The owned library catalog: every copy the organizer knows about, keyed
/// by the identity its tags state and its full path (or file name for
/// standalone name-only entries).
#[derive(Debug, Default)]
pub struct MediaCatalog {
    entries: BTreeMap<(String, String), CatalogEntry>,
}

impl MediaCatalog {
    /// An empty catalog.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds one copy by file name. The entry is keyed by the identity its tags
    /// state and its file name; adding the same name twice replaces the
    /// earlier copy, so a re-scan never duplicates an entry.
    pub fn add(
        &mut self,
        file_name: &str,
        tags: MediaTags,
        facts: Option<QualityFacts>,
    ) -> Result<(), String> {
        validate_file_name(file_name)?;
        let key = identity_key(&tags);
        self.entries.insert(
            (key.clone(), file_name.to_owned()),
            CatalogEntry {
                key,
                file_name: file_name.to_owned(),
                path: None,
                tags,
                facts,
            },
        );
        Ok(())
    }

    /// Adds one copy keyed by its full path so two files with the same
    /// filename in different subdirectories coexist in the catalog and
    /// participate in duplicate detection.
    pub fn add_path(
        &mut self,
        path: &Path,
        tags: MediaTags,
        facts: Option<QualityFacts>,
    ) -> Result<(), String> {
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| "a catalog entry needs a file name".to_owned())?;
        validate_file_name(file_name)?;
        let full_path = path.to_string_lossy().into_owned();
        if full_path.is_empty() {
            return Err("a catalog path entry needs a non-empty path".to_owned());
        }
        let slot = catalog_path_slot(&full_path);
        let key = identity_key(&tags);
        self.entries.insert(
            (key.clone(), slot),
            CatalogEntry {
                key,
                file_name: file_name.to_owned(),
                path: Some(full_path),
                tags,
                facts,
            },
        );
        Ok(())
    }

    /// Removes one copy by identity key and file name (or full path). Returns
    /// whether a copy stood there.
    pub fn remove(&mut self, key: &str, file_name: &str) -> bool {
        if self
            .entries
            .remove(&(key.to_owned(), file_name.to_owned()))
            .is_some()
        {
            return true;
        }
        let slot = catalog_path_slot(file_name);
        self.entries.remove(&(key.to_owned(), slot)).is_some()
    }

    /// Every entry, ordered by identity key and path/name slot.
    pub fn entries(&self) -> Vec<&CatalogEntry> {
        self.entries.values().collect()
    }

    /// The entry the identity key and file name (or full path) name, when one
    /// stands there.
    pub fn entry(&self, key: &str, file_name: &str) -> Option<&CatalogEntry> {
        self.entries
            .get(&(key.to_owned(), file_name.to_owned()))
            .or_else(|| {
                let slot = catalog_path_slot(file_name);
                self.entries.get(&(key.to_owned(), slot))
            })
    }

    /// The number of catalogued copies.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True when the catalog holds no entry.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The duplicate groups: every non-structural identity held by more than
    /// one copy, each ranked highest quality first. Reserved DVD-Video and
    /// BDMV structure files (`VIDEO_TS.IFO`/`.BUP`/`.VOB`, `VTS_*`, `BDMV/*`)
    /// are never grouped as duplicates.
    pub fn duplicate_groups(&self) -> Vec<DuplicateGroup> {
        let mut groups: BTreeMap<String, Vec<CatalogEntry>> = BTreeMap::new();
        for entry in self.entries.values() {
            if entry_is_disc_structure(entry) {
                continue;
            }
            groups
                .entry(entry.key.clone())
                .or_default()
                .push(entry.clone());
        }
        let mut out = Vec::new();
        for (key, mut copies) in groups {
            if copies.len() < 2 {
                continue;
            }
            copies.sort_by(|left, right| {
                entry_quality_rank(right)
                    .cmp(&entry_quality_rank(left))
                    .then_with(|| left.file_name.cmp(&right.file_name))
                    .then_with(|| left.path.cmp(&right.path))
            });
            out.push(DuplicateGroup {
                key,
                entries: copies,
            });
        }
        out
    }

    /// Writes the catalog to a file: a readable format marker, the entries,
    /// and nothing else. The write goes through a sibling part file and an
    /// atomic rename, so a failed write never truncates the stored catalog.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        let entries: Vec<Value> = self
            .entries
            .values()
            .map(|entry| {
                let mut record = Map::new();
                record.insert("key".to_owned(), json!(entry.key.clone()));
                record.insert("file_name".to_owned(), json!(entry.file_name.clone()));
                if let Some(ref entry_path) = entry.path {
                    record.insert("path".to_owned(), json!(entry_path));
                }
                record.insert("tags".to_owned(), tags_to_json(&entry.tags));
                if let Some(facts) = entry.facts {
                    record.insert("facts".to_owned(), facts_to_json(&facts));
                }
                Value::Object(record)
            })
            .collect();
        let document = json!({
            "format": CATALOG_FORMAT,
            "entries": entries,
        });
        let text = serde_json::to_string_pretty(&document)
            .map_err(|e| format!("encode the media catalog: {e}"))?;
        let mut part = path.as_os_str().to_os_string();
        part.push(".part");
        let part = Path::new(&part);
        fs::write(part, format!("{text}\n"))
            .map_err(|e| format!("write {}: {e}", part.display()))?;
        fs::rename(part, path).map_err(|e| format!("rename {}: {e}", path.display()))?;
        Ok(())
    }

    /// Reads a persisted catalog file. A file that carries no recognizable
    /// format marker is refused rather than guessed at; an entry whose
    /// stated key does not match the identity its tags state is refused;
    /// unknown extra fields are ignored, so a newer file still loads.
    pub fn load(path: &Path) -> Result<MediaCatalog, String> {
        let text = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let document: Value = serde_json::from_str(&text)
            .map_err(|e| format!("parse the media catalog file: {e}"))?;
        let format = document
            .get("format")
            .and_then(Value::as_str)
            .ok_or("the media catalog file carries no format marker")?;
        if format != CATALOG_FORMAT && format != "disc-media-catalog" {
            return Err(format!(
                "the media catalog file carries the unrecognized format marker {format:?}"
            ));
        }
        let entries = document
            .get("entries")
            .and_then(Value::as_array)
            .ok_or("the media catalog file carries no entries array")?;
        let mut catalog = MediaCatalog::new();
        for value in entries {
            let key = value
                .get("key")
                .and_then(Value::as_str)
                .ok_or("a catalog entry carries no identity key")?;
            let file_name = value
                .get("file_name")
                .and_then(Value::as_str)
                .ok_or("a catalog entry carries no file name")?;
            validate_file_name(file_name)?;
            let entry_path = match value.get("path") {
                None | Some(Value::Null) => None,
                Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
                _ => return Err("a catalog entry carries an invalid path".to_owned()),
            };
            let tags_value = value
                .get("tags")
                .ok_or("a catalog entry carries no tags object")?;
            let tags = tags_from_value(tags_value)?;
            let stated = identity_key(&tags);
            if stated != key {
                return Err(format!(
                    "the catalog entry {file_name:?} carries the key {key:?} that its tags do not state"
                ));
            }
            let facts = match value.get("facts") {
                None | Some(Value::Null) => None,
                Some(facts_value) => Some(facts_from_value(facts_value)?),
            };
            let slot = entry_path
                .as_deref()
                .map(catalog_path_slot)
                .unwrap_or_else(|| file_name.to_owned());
            catalog.entries.insert(
                (key.to_owned(), slot),
                CatalogEntry {
                    key: key.to_owned(),
                    file_name: file_name.to_owned(),
                    path: entry_path,
                    tags,
                    facts,
                },
            );
        }
        Ok(catalog)
    }
}

/// A catalog file name carries no directory: it is a name, not a path
/// (R16).
fn validate_file_name(file_name: &str) -> Result<(), String> {
    if file_name.is_empty() {
        return Err("a catalog entry needs a file name".to_owned());
    }
    match Path::new(file_name).file_name() {
        Some(name) if name.to_string_lossy() == file_name => Ok(()),
        _ => Err(format!(
            "the catalog entry name {file_name:?} carries a directory"
        )),
    }
}

/// The quality rank of one entry: whether it carries measurements at all,
/// then every measurement, highest first. The rank orders duplicate groups
/// deterministically.
fn entry_quality_rank(entry: &CatalogEntry) -> (bool, u32, u32, u32, u32, u64, u64) {
    match entry.facts {
        Some(facts) => (
            true,
            facts.height.unwrap_or(0),
            hdr_rank(facts.hdr).unwrap_or(0),
            codec_rank(facts.video_codec).unwrap_or(0),
            facts.audio_channels.unwrap_or(0),
            facts.bitrate_kbps.unwrap_or(0),
            facts.size_bytes,
        ),
        None => (false, 0, 0, 0, 0, 0, 0),
    }
}

fn tags_to_json(tags: &MediaTags) -> Value {
    let mut map = Map::new();
    map.insert("kind".to_owned(), json!(tags.kind.as_str()));
    if let Some(title) = &tags.title {
        map.insert("title".to_owned(), json!(title.clone()));
    }
    if let Some(season) = tags.season {
        map.insert("season".to_owned(), json!(season));
    }
    if let Some(episode) = tags.episode {
        map.insert("episode".to_owned(), json!(episode));
    }
    if let Some(artist) = &tags.artist {
        map.insert("artist".to_owned(), json!(artist.clone()));
    }
    if let Some(album) = &tags.album {
        map.insert("album".to_owned(), json!(album.clone()));
    }
    if let Some(track) = tags.track {
        map.insert("track".to_owned(), json!(track));
    }
    if let Some(year) = tags.year {
        map.insert("year".to_owned(), json!(year));
    }
    if let Some(resolution) = tags.resolution {
        map.insert("resolution_height".to_owned(), json!(resolution));
    }
    if let Some(hdr) = tags.hdr {
        map.insert("hdr".to_owned(), json!(hdr.as_str()));
    }
    if let Some(codec) = tags.video_codec {
        map.insert("video_codec".to_owned(), json!(codec.as_str()));
    }
    if let Some(channels) = tags.audio_channels {
        map.insert("audio_channels".to_owned(), json!(channels));
    }
    Value::Object(map)
}

fn tags_from_value(value: &Value) -> Result<MediaTags, String> {
    let kind_text = value
        .get("kind")
        .and_then(Value::as_str)
        .ok_or("a catalog entry's tags carry no kind")?;
    let mut tags = MediaTags {
        kind: MediaKind::from_str(kind_text)?,
        ..MediaTags::default()
    };
    if let Some(title) = value.get("title").and_then(Value::as_str) {
        tags.title = Some(title.to_owned());
    }
    tags.season = optional_u32(value, "season")?;
    tags.episode = optional_u32(value, "episode")?;
    if let Some(artist) = value.get("artist").and_then(Value::as_str) {
        tags.artist = Some(artist.to_owned());
    }
    if let Some(album) = value.get("album").and_then(Value::as_str) {
        tags.album = Some(album.to_owned());
    }
    tags.track = optional_u32(value, "track")?;
    tags.year = optional_u32(value, "year")?;
    tags.resolution = optional_u32(value, "resolution_height")?;
    if let Some(hdr) = value.get("hdr").and_then(Value::as_str) {
        tags.hdr = Some(HdrFormat::from_str(hdr)?);
    }
    if let Some(codec) = value.get("video_codec").and_then(Value::as_str) {
        tags.video_codec = Some(VideoCodec::from_str(codec)?);
    }
    tags.audio_channels = optional_u32(value, "audio_channels")?;
    Ok(tags)
}

fn facts_to_json(facts: &QualityFacts) -> Value {
    let mut map = Map::new();
    map.insert("size_bytes".to_owned(), json!(facts.size_bytes));
    if let Some(height) = facts.height {
        map.insert("height".to_owned(), json!(height));
    }
    if let Some(bitrate) = facts.bitrate_kbps {
        map.insert("bitrate_kbps".to_owned(), json!(bitrate));
    }
    if let Some(codec) = facts.video_codec {
        map.insert("video_codec".to_owned(), json!(codec.as_str()));
    }
    if let Some(channels) = facts.audio_channels {
        map.insert("audio_channels".to_owned(), json!(channels));
    }
    if let Some(hdr) = facts.hdr {
        map.insert("hdr".to_owned(), json!(hdr.as_str()));
    }
    Value::Object(map)
}

fn facts_from_value(value: &Value) -> Result<QualityFacts, String> {
    let size_bytes = value
        .get("size_bytes")
        .and_then(Value::as_u64)
        .ok_or("the quality facts carry no size")?;
    let mut facts = QualityFacts {
        size_bytes,
        height: None,
        bitrate_kbps: None,
        video_codec: None,
        audio_channels: None,
        hdr: None,
    };
    facts.height = optional_u32(value, "height")?;
    facts.bitrate_kbps = optional_u64(value, "bitrate_kbps")?;
    if let Some(codec) = value.get("video_codec").and_then(Value::as_str) {
        facts.video_codec = Some(VideoCodec::from_str(codec)?);
    }
    facts.audio_channels = optional_u32(value, "audio_channels")?;
    if let Some(hdr) = value.get("hdr").and_then(Value::as_str) {
        facts.hdr = Some(HdrFormat::from_str(hdr)?);
    }
    Ok(facts)
}

/// Reads an optional whole-number field.
fn optional_u32(value: &Value, key: &str) -> Result<Option<u32>, String> {
    match value.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(field) => match field.as_u64() {
            Some(number) => u32::try_from(number)
                .map(Some)
                .map_err(|_| format!("the {key} field does not fit a whole number")),
            None => Err(format!("the {key} field is not a whole number")),
        },
    }
}

/// Reads an optional whole-number field wider than 32 bits.
fn optional_u64(value: &Value, key: &str) -> Result<Option<u64>, String> {
    match value.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(field) => match field.as_u64() {
            Some(number) => Ok(Some(number)),
            None => Err(format!("the {key} field is not a whole number")),
        },
    }
}

// ---------------------------------------------------------------------------
// The batch transcode preset matrix
// ---------------------------------------------------------------------------

/// One delivery target of the batch transcode matrix: the picture height,
/// codec, bitrate, audio channels and HDR format a copy is transcoded to.
/// Every field is a configured value the product owns; none of them is a
/// hidden cap.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Preset {
    /// The preset's neutral name.
    pub name: String,
    /// The target picture height in pixels.
    pub height: u32,
    /// The target video codec.
    pub video_codec: VideoCodec,
    /// The target encode bitrate in kilobits per second.
    pub bitrate_kbps: u32,
    /// The target audio channel count.
    pub audio_channels: u32,
    /// The target HDR format.
    pub hdr: HdrFormat,
}

impl Preset {
    /// Validates the preset: a name, and every dimension above zero. A zero
    /// is an invalid value, not a ceiling.
    pub fn validate(&self) -> Result<(), String> {
        if self.name.trim().is_empty() {
            return Err("a preset needs a name".to_owned());
        }
        if self.height == 0 {
            return Err("a preset needs a picture height above zero".to_owned());
        }
        if self.bitrate_kbps == 0 {
            return Err("a preset needs a bitrate above zero".to_owned());
        }
        if self.audio_channels == 0 {
            return Err("a preset needs an audio channel count above zero".to_owned());
        }
        Ok(())
    }
}

/// True when the measured facts already meet every dimension of the preset:
/// picture height at or above the target, codec efficiency at or above the
/// target, audio channels at or above the target, bitrate at or above the
/// target, and HDR at or above the target. A dimension the facts do not
/// measure does not meet the preset: an unmeasured copy needs the job.
pub fn preset_satisfies(preset: &Preset, facts: &QualityFacts) -> bool {
    let height_ok = facts.height.is_some_and(|height| height >= preset.height);
    let codec_ok = facts
        .video_codec
        .is_some_and(|codec| codec.rank() >= preset.video_codec.rank());
    let channels_ok = facts
        .audio_channels
        .is_some_and(|channels| channels >= preset.audio_channels);
    let bitrate_ok = facts
        .bitrate_kbps
        .is_some_and(|bitrate| bitrate >= u64::from(preset.bitrate_kbps));
    let hdr_ok = facts.hdr.is_some_and(|hdr| hdr.rank() >= preset.hdr.rank());
    height_ok && codec_ok && channels_ok && bitrate_ok && hdr_ok
}

/// One job of a batch transcode plan: transcode one keeper copy to one
/// preset.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TranscodeJob {
    /// The identity key of the copy the job transcodes.
    pub entry_key: String,
    /// The file name of the copy the job transcodes.
    pub file_name: String,
    /// The preset the copy is transcoded to.
    pub preset: String,
}

/// A batch transcode plan: the jobs to run, in keeper order and then preset
/// order, plus the number of duplicate copies the plan collapses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchPlan {
    /// The jobs to run.
    pub jobs: Vec<TranscodeJob>,
    /// The duplicate copies that collapse into their group keepers.
    pub collapsed_duplicates: usize,
}

/// Plans the batch transcode matrix: one job per group keeper per preset
/// the keeper does not already meet. Every preset is validated first; the
/// plan is deterministic in the catalog's entry order and the given preset
/// order.
pub fn plan_batch(catalog: &MediaCatalog, presets: &[Preset]) -> Result<BatchPlan, String> {
    for preset in presets {
        preset.validate()?;
    }
    let mut groups: BTreeMap<String, Vec<CatalogEntry>> = BTreeMap::new();
    for entry in catalog.entries.values() {
        groups
            .entry(entry.key.clone())
            .or_default()
            .push(entry.clone());
    }
    let mut jobs = Vec::new();
    let mut collapsed_duplicates = 0usize;
    for (key, mut copies) in groups {
        if copies.len() > 1 {
            collapsed_duplicates += copies.len() - 1;
            copies.sort_by(|left, right| {
                entry_quality_rank(right)
                    .cmp(&entry_quality_rank(left))
                    .then_with(|| left.file_name.cmp(&right.file_name))
            });
        }
        let keeper = &copies[0];
        for preset in presets {
            let meets = keeper
                .facts
                .as_ref()
                .is_some_and(|facts| preset_satisfies(preset, facts));
            if !meets {
                jobs.push(TranscodeJob {
                    entry_key: key.clone(),
                    file_name: keeper.file_name.clone(),
                    preset: preset.name.clone(),
                });
            }
        }
    }
    Ok(BatchPlan {
        jobs,
        collapsed_duplicates,
    })
}

// ---------------------------------------------------------------------------
// The watch-folder ingest scheduler
// ---------------------------------------------------------------------------

/// One watch folder's configuration: the poll interval between folder
/// observations, the stability window a file must present before it may be
/// ingested, and the target profile ingested copies are tagged with. Every
/// value is configured by the product; none of them is a hidden cap.
#[derive(Clone, Debug)]
pub struct WatchPolicy {
    /// The time between two observations of the folder.
    pub poll_interval: Duration,
    /// The time a file must present the same size and modification time
    /// before it may be ingested.
    pub stability_window: Duration,
    /// The target profile ingested copies are tagged with.
    pub target: Preset,
}

impl WatchPolicy {
    /// Validates the policy: a poll interval and a stability window above
    /// zero, and a valid target preset.
    pub fn validate(&self) -> Result<(), String> {
        if self.poll_interval.is_zero() {
            return Err("a watch policy needs a poll interval above zero".to_owned());
        }
        if self.stability_window.is_zero() {
            return Err("a watch policy needs a stability window above zero".to_owned());
        }
        self.target.validate()
    }
}

/// One watched folder: its root and its policy. The root is the caller's
/// configured location; the scheduler stores it as given.
#[derive(Clone, Debug)]
pub struct WatchFolder {
    /// The folder's root.
    pub root: PathBuf,
    /// The folder's policy.
    pub policy: WatchPolicy,
}

impl WatchFolder {
    /// Validates the folder: a non-empty root and a valid policy.
    pub fn validate(&self) -> Result<(), String> {
        if self.root.as_os_str().is_empty() {
            return Err("a watch folder needs a root".to_owned());
        }
        self.policy.validate()
    }
}

/// One file as a folder observation states it.
#[derive(Clone, Debug)]
pub struct ObservedFile {
    /// The file's path.
    pub path: PathBuf,
    /// The file's size in bytes.
    pub size_bytes: u64,
    /// The file's last modification time, in the caller's clock units.
    pub modified_ns: u64,
}

/// One file that entered the ingest queue: the copy, the tags its name
/// states, and the target profile it is ingested against.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IngestItem {
    /// The index of the folder the file was observed in.
    pub folder: usize,
    /// The file's path.
    pub path: PathBuf,
    /// The file's name.
    pub file_name: String,
    /// The tags the file's name states.
    pub tags: MediaTags,
    /// The name of the target profile.
    pub target: String,
}

/// What one observation round did.
#[derive(Clone, Debug)]
pub struct RoundReport {
    /// The folder the round observed.
    pub folder: usize,
    /// False when the folder's poll interval has not elapsed since its last
    /// admitted observation: the round changed nothing.
    pub admitted: bool,
    /// The files that became stable this round and entered the queue, in
    /// path order.
    pub enqueued: Vec<IngestItem>,
    /// The files observed but not yet stable, in path order.
    pub held: Vec<PathBuf>,
    /// The files that left the queue this round because the file changed or
    /// disappeared, in path order.
    pub removed: Vec<PathBuf>,
}

/// The state the scheduler holds for one file.
struct FileState {
    size_bytes: u64,
    modified_ns: u64,
    /// The observation at which the file's current version was first seen.
    stable_since: Option<u64>,
    /// Whether a queued copy stands for the file.
    queued: bool,
    /// Whether an ingested copy stands for the file: it stays out of the
    /// queue until it changes again.
    done: bool,
}

/// The watch-folder ingest scheduler: a pure state machine over the
/// caller's observations. It holds no clock of its own - every observation
/// carries the caller's time value - starts no threads and reads no files.
/// A file enters the queue only after it presents the same size and
/// modification time across observations spanning the folder's stability
/// window; a folder is only re-observed at its poll interval; a file that
/// changes or disappears leaves the queue. No folder count and no queue
/// length is capped.
pub struct IngestScheduler {
    folders: Vec<WatchFolder>,
    states: BTreeMap<(usize, PathBuf), FileState>,
    queue: Vec<IngestItem>,
    last_poll: BTreeMap<usize, u64>,
}

impl IngestScheduler {
    /// Builds the scheduler over the given folders. Every folder is
    /// validated; the folder count is not capped.
    pub fn new(folders: Vec<WatchFolder>) -> Result<Self, String> {
        if folders.is_empty() {
            return Err("a watch scheduler needs at least one folder".to_owned());
        }
        for (index, folder) in folders.iter().enumerate() {
            folder
                .validate()
                .map_err(|e| format!("watch folder {index}: {e}"))?;
        }
        Ok(Self {
            folders,
            states: BTreeMap::new(),
            queue: Vec::new(),
            last_poll: BTreeMap::new(),
        })
    }

    /// The configured folders.
    pub fn folders(&self) -> &[WatchFolder] {
        &self.folders
    }

    /// The ingest queue, in enqueue order.
    pub fn queue(&self) -> &[IngestItem] {
        &self.queue
    }

    /// The earliest time the folder may be observed next, in the caller's
    /// clock units: `None` before its first admitted observation.
    pub fn next_poll(&self, folder: usize) -> Option<u64> {
        let last = *self.last_poll.get(&folder)?;
        let interval = duration_nanos(self.folders.get(folder)?.policy.poll_interval).ok()?;
        Some(last.saturating_add(interval))
    }

    /// One observation round. The round is admitted only when the folder's
    /// poll interval has elapsed since its last admitted observation; a
    /// skipped round changes nothing. An admitted round processes the
    /// observations in path order: a file that changed is reset and held, a
    /// file unchanged across the stability window enters the queue, a file
    /// gone from the round leaves the queue, and an ingested file stays out
    /// of the queue until it changes again.
    pub fn observe(
        &mut self,
        folder: usize,
        now: u64,
        files: &[ObservedFile],
    ) -> Result<RoundReport, String> {
        let policy = self
            .folders
            .get(folder)
            .ok_or_else(|| format!("watch folder index {folder} is not configured"))?
            .policy
            .clone();
        let interval = duration_nanos(policy.poll_interval)?;
        let window = duration_nanos(policy.stability_window)?;
        let mut report = RoundReport {
            folder,
            admitted: false,
            enqueued: Vec::new(),
            held: Vec::new(),
            removed: Vec::new(),
        };
        if let Some(last) = self.last_poll.get(&folder) {
            if now < last.saturating_add(interval) {
                return Ok(report);
            }
        }
        self.last_poll.insert(folder, now);
        report.admitted = true;

        let mut observed: BTreeMap<&Path, &ObservedFile> = BTreeMap::new();
        for file in files {
            observed.insert(file.path.as_path(), file);
        }
        for (path, file) in &observed {
            let key = (folder, path.to_path_buf());
            match self.states.get_mut(&key) {
                Some(state) => {
                    let changed = state.size_bytes != file.size_bytes
                        || state.modified_ns != file.modified_ns;
                    if changed {
                        if state.queued {
                            state.queued = false;
                            self.queue.retain(|item| item.path != *path);
                            report.removed.push(path.to_path_buf());
                        }
                        state.size_bytes = file.size_bytes;
                        state.modified_ns = file.modified_ns;
                        // The changed version starts its window at this
                        // observation, exactly as a new version does.
                        state.stable_since = Some(now);
                        state.done = false;
                        report.held.push(path.to_path_buf());
                    } else if state.done {
                        // An ingested copy stays out of the queue.
                    } else if state.stable_since.is_none() {
                        state.stable_since = Some(now);
                        report.held.push(path.to_path_buf());
                    } else {
                        let stable = now >= state.stable_since.unwrap().saturating_add(window);
                        if stable && !state.queued {
                            state.queued = true;
                            let item = IngestItem {
                                folder,
                                path: path.to_path_buf(),
                                file_name: path
                                    .file_name()
                                    .map(|name| name.to_string_lossy().into_owned())
                                    .unwrap_or_default(),
                                tags: auto_tag(path),
                                target: policy.target.name.clone(),
                            };
                            self.queue.push(item.clone());
                            report.enqueued.push(item);
                        } else if !state.queued {
                            report.held.push(path.to_path_buf());
                        }
                    }
                }
                None => {
                    self.states.insert(
                        key,
                        FileState {
                            size_bytes: file.size_bytes,
                            modified_ns: file.modified_ns,
                            stable_since: Some(now),
                            queued: false,
                            done: false,
                        },
                    );
                    report.held.push(path.to_path_buf());
                }
            }
        }
        let gone: Vec<(usize, PathBuf)> = self
            .states
            .keys()
            .filter(|(owned, _)| *owned == folder)
            .filter(|(_, path)| !observed.contains_key(path.as_path()))
            .cloned()
            .collect();
        for (owned, path) in gone {
            let state = self
                .states
                .remove(&(owned, path.clone()))
                .expect("the key stood a moment ago");
            if state.queued {
                self.queue.retain(|item| item.path != path);
            }
            report.removed.push(path);
        }
        Ok(report)
    }

    /// Marks one queued file as ingested: it leaves the queue and stays out
    /// of it until it changes again. Returns whether a queued copy stood
    /// there.
    pub fn mark_ingested(&mut self, path: &Path) -> bool {
        let mut marked = false;
        for ((_, key), state) in self.states.iter_mut() {
            if key == path && state.queued {
                state.done = true;
                marked = true;
            }
        }
        if marked {
            self.queue.retain(|item| item.path != path);
        }
        marked
    }
}

/// Converts a duration to nanoseconds, refusing a duration that does not
/// fit.
fn duration_nanos(duration: Duration) -> Result<u64, String> {
    u64::try_from(duration.as_nanos())
        .map_err(|_| "a duration beyond u64 nanoseconds is not supported".to_owned())
}
