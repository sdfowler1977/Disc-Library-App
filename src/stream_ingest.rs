//! Pure-Rust Direct Stream Capture Engine (`HLS`, `MPEG-DASH`, `RTSP`, `MPEG-TS`).
//!
//! Zero external binaries, zero `unsafe` blocks, and zero third-party downloads:
//! - **HLS (RFC 8216)**: master playlist variant selection, media playlist live/VOD
//!   segment capture, `#EXT-X-MAP` fMP4 init segments, pure-Rust FIPS-197
//!   **AES-128-CBC** decryption (`METHOD=AES-128`), `#EXT-X-DISCONTINUITY` episode
//!   auto-splitting, and immediate DRM refusal (`SAMPLE-AES` / FairPlay / Widevine).
//! - **MPEG-DASH (ISO/IEC 23009-1)**: `<MPD>` parser supporting `<SegmentTemplate>`
//!   (`$Number$`, `$Number%0Nd$`, `$Time$`, `$RepresentationID$`), `<SegmentTimeline>`
//!   with `r` repeat counts, `<SegmentList>`, `<BaseURL>`, highest-bitrate variant
//!   selection, and `<ContentProtection>` DRM detection.
//! - **RTSP (RFC 2326 / RFC 7826)**: `OPTIONS` -> `DESCRIBE` (SDP + `sprop-parameter-sets`)
//!   -> `SETUP` (interleaved RTP-over-TCP) -> `PLAY` (RFC 6184 H.264 single-NAL,
//!   STAP-A, and FU-A reassembly to Annex-B, plus RFC 2250 MPEG-TS) -> `TEARDOWN`.
//! - **Direct MPEG-TS**: 188-byte sync alignment, PAT/PMT stream discovery, transport
//!   scrambling bit (`TSC != 0`) encrypted-stream detection, and HTTP/UDP ingest.
//! - **DRM Black-Frame Guard + Episode Auto-Splitter + Shared Movies/TV Organizer**:
//!   catches DRM blackouts immediately and files finished captures into canonical
//!   `Movies/` or `TV/<Show>/Season XX/` library folders via `media_organizer`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs, UdpSocket};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::media_organizer::{self, MediaKind};

pub type R<T> = Result<T, String>;

static ATOMIC_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn validate_no_traversal_or_control(path: &Path, role: &str) -> R<()> {
    let raw = path
        .to_str()
        .ok_or_else(|| format!("{role} path must be valid UTF-8"))?;
    if raw.trim().is_empty() {
        return Err(format!("{role} path must not be empty"));
    }
    if raw.chars().any(char::is_control) {
        return Err(format!("{role} path must not contain control characters"));
    }
    if path.components().any(|c| matches!(c, Component::ParentDir))
        || raw.split(['/', '\\']).any(|seg| seg == "..")
    {
        return Err(format!(
            "{role} path must not contain '..' parent directory traversal: {}",
            path.display()
        ));
    }
    Ok(())
}

fn reject_symlink_ancestors(path: &Path, role: &str) -> R<()> {
    let Some(parent) = path.parent() else {
        return Ok(());
    };
    for ancestor in parent.ancestors() {
        if ancestor.as_os_str().is_empty() {
            break;
        }
        if ancestor.components().count() == 1
            && matches!(ancestor.components().next(), Some(Component::Prefix(_)))
        {
            break;
        }
        #[cfg(target_os = "macos")]
        if ancestor == Path::new("/var") || ancestor == Path::new("/tmp") {
            continue;
        }
        match fs::symlink_metadata(ancestor) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(format!(
                        "Refusing to write {role} through symbolic link directory {}",
                        ancestor.display()
                    ));
                }
                if !meta.file_type().is_dir() {
                    return Err(format!(
                        "{role} parent {} is not a directory",
                        ancestor.display()
                    ));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => {
                return Err(format!(
                    "Cannot inspect {role} ancestor {}: {e}",
                    ancestor.display()
                ));
            }
        }
    }
    Ok(())
}

fn validate_safe_directory_root(dir: &Path, role: &str) -> R<()> {
    validate_no_traversal_or_control(dir, role)?;
    reject_symlink_ancestors(dir, role)?;
    match fs::symlink_metadata(dir) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(format!(
                    "Refusing symbolic link {role} directory: {}",
                    dir.display()
                ));
            }
            if !meta.file_type().is_dir() {
                return Err(format!("{role} {} is not a directory", dir.display()));
            }
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("Cannot inspect {role} {}: {e}", dir.display())),
    }
}

fn ensure_safe_output_dir(dir: &Path, role: &str) -> R<()> {
    validate_safe_directory_root(dir, role)?;
    if !dir.as_os_str().is_empty() {
        fs::create_dir_all(dir).map_err(|e| format!("Create {}: {e}", dir.display()))?;
    }
    validate_safe_directory_root(dir, role)
}

fn validate_safe_new_output_path(path: &Path, role: &str) -> R<()> {
    validate_no_traversal_or_control(path, role)?;
    let raw = path.to_string_lossy();
    if raw.ends_with(['/', '\\']) || path.file_name().is_none() {
        return Err(format!("{role} path must name a file: {}", path.display()));
    }
    reject_symlink_ancestors(path, role)?;
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(format!(
                    "Refusing to write {role} through symbolic link: {}",
                    path.display()
                ));
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                if meta.nlink() > 1 {
                    return Err(format!(
                        "Refusing to overwrite existing hardlink for {role}: {}",
                        path.display()
                    ));
                }
            }
            Err(format!(
                "Refusing to overwrite existing {role} file or hardlink: {}",
                path.display()
            ))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("Cannot inspect {role} {}: {e}", path.display())),
    }
}

fn open_exclusive_new_file(path: &Path, role: &str) -> R<File> {
    validate_safe_new_output_path(path, role)?;
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        ensure_safe_output_dir(parent, role)?;
    }
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(any(
        all(
            target_os = "linux",
            any(
                target_arch = "x86_64",
                target_arch = "x86",
                target_arch = "aarch64",
                target_arch = "arm"
            )
        ),
        target_os = "macos"
    ))]
    {
        use std::os::unix::fs::OpenOptionsExt;
        #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "x86")))]
        opts.custom_flags(0o400000);
        #[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
        opts.custom_flags(0o100000);
        #[cfg(target_os = "macos")]
        opts.custom_flags(0x0100);
    }
    opts.open(path).map_err(|e| match e.kind() {
        std::io::ErrorKind::AlreadyExists => format!(
            "Refusing to overwrite existing {role} file: {}",
            path.display()
        ),
        _ => format!("Create {}: {e}", path.display()),
    })
}

fn write_bytes_exclusive(path: &Path, bytes: &[u8], role: &str) -> R<()> {
    let mut file = open_exclusive_new_file(path, role)?;
    if let Err(e) = file.write_all(bytes).and_then(|()| file.flush()) {
        drop(file);
        let _ = fs::remove_file(path);
        return Err(format!("Write {}: {e}", path.display()));
    }
    Ok(())
}

fn write_json_state_atomic(path: &Path, text: &str, role: &str) -> R<()> {
    validate_no_traversal_or_control(path, role)?;
    reject_symlink_ancestors(path, role)?;
    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            return Err(format!(
                "Refusing to write {role} through symbolic link: {}",
                path.display()
            ));
        }
    }
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        ensure_safe_output_dir(parent, role)?;
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let stem = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("state.json");
    let pid = std::process::id();
    let seq = ATOMIC_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(".{stem}.{pid}.{seq}.tmp"));
    write_bytes_exclusive(&tmp, format!("{text}\n").as_bytes(), role)?;
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("Commit {}: {e}", path.display()));
    }
    Ok(())
}

/// Supported direct network stream ingest protocols.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamProtocol {
    Hls,
    Dash,
    Rtsp,
    MpegTsHttp,
    MpegTsUdp,
    Rist,
    IcecastRadio,
    PodcastFeed,
}

impl StreamProtocol {
    /// Detect the stream protocol from a URL's scheme and path.
    pub fn detect(url: &str) -> R<Self> {
        let trimmed = url.trim();
        let lower = trimmed.to_ascii_lowercase();
        if lower.starts_with("rtsp://") || lower.starts_with("rtsps://") {
            return Ok(Self::Rtsp);
        }
        if lower.starts_with("rist://") {
            return Ok(Self::Rist);
        }
        if lower.starts_with("udp://") || lower.starts_with("rtp://") {
            return Ok(Self::MpegTsUdp);
        }
        if lower.starts_with("icy://") || lower.starts_with("shoutcast://") {
            return Ok(Self::IcecastRadio);
        }
        if lower.starts_with("http://") || lower.starts_with("https://") {
            let path_no_q = lower.split('?').next().unwrap_or(&lower);
            if path_no_q.ends_with(".m3u8") || path_no_q.ends_with(".m3u") {
                return Ok(Self::Hls);
            }
            if path_no_q.ends_with(".mpd") {
                return Ok(Self::Dash);
            }
            if path_no_q.ends_with(".rss")
                || path_no_q.ends_with(".xml")
                || path_no_q.ends_with(".atom")
                || path_no_q.contains("/podcast")
                || path_no_q.ends_with("/feed")
            {
                return Ok(Self::PodcastFeed);
            }
            if path_no_q.ends_with(".mp3")
                || path_no_q.ends_with(".aac")
                || path_no_q.ends_with(".ogg")
                || path_no_q.ends_with(".pls")
                || path_no_q.contains("/radio")
            {
                return Ok(Self::IcecastRadio);
            }
            return Ok(Self::MpegTsHttp);
        }
        Err(format!(
            "Unsupported stream ingest URL (expected http/https HLS/DASH/TS/radio/podcast, icy, rtsp, or udp): {url}"
        ))
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Hls => "HLS (RFC 8216)",
            Self::Dash => "MPEG-DASH (ISO 23009-1)",
            Self::Rtsp => "RTSP/RTP (RFC 2326)",
            Self::MpegTsHttp => "MPEG-TS over HTTP(S)",
            Self::MpegTsUdp => "MPEG-TS over UDP",
            Self::Rist => "RIST (VSF TR-06-1/TR-06-2)",
            Self::IcecastRadio => "Icecast/SHOUTcast Live Radio (ICY)",
            Self::PodcastFeed => "Podcast RSS/Atom Feed",
        }
    }
}

/// Configuration controlling a direct stream capture session.
#[derive(Clone, Debug)]
pub struct StreamIngestConfig {
    /// Destination library root (`Movies/` or `TV/` created underneath when organizing).
    pub library_root: PathBuf,
    /// User-supplied or parsed title (e.g. `"Planet Earth S01E01"` or `"Cosmos (2014)"`).
    pub title: String,
    /// Optional preferred maximum video height (`None` = pick highest available quality).
    pub max_height: Option<u32>,
    /// Auto-split multi-episode streams on HLS discontinuities or black-frame boundaries.
    pub episode_auto_split: bool,
    /// Minimum accumulated episode duration before a discontinuity opens a new episode file.
    pub min_episode_secs: f64,
    /// Stop after at most this many segments (`None` = until ENDLIST or stop signal).
    pub max_segments: Option<usize>,
    /// Stop after at most this many bytes on continuous TS/RTSP streams (`None` = unlimited).
    pub max_bytes: Option<usize>,
    /// Network read/connect timeout.
    pub timeout: Duration,
    /// Optional extra HTTP headers (e.g. `Authorization`, `Referer`, `User-Agent`).
    pub headers: Vec<(String, String)>,
}

impl StreamIngestConfig {
    pub fn new(library_root: PathBuf, title: impl Into<String>) -> Self {
        Self {
            library_root,
            title: title.into(),
            max_height: None,
            episode_auto_split: true,
            min_episode_secs: 0.0,
            max_segments: None,
            max_bytes: None,
            timeout: Duration::from_secs(15),
            headers: Vec::new(),
        }
    }
}

/// Outcome of a completed direct stream capture session.
#[derive(Clone, Debug)]
pub struct StreamIngestSummary {
    pub protocol: StreamProtocol,
    pub selected_variant: Option<String>,
    pub output_files: Vec<PathBuf>,
    pub segments_captured: usize,
    pub bytes_written: u64,
    pub aes128_decrypted_segments: usize,
    pub episodes_split: usize,
}

// ---------------------------------------------------------------------------
// DRM Black-Frame Guard & Shared Movies/TV Organizer Routing
// ---------------------------------------------------------------------------

/// Immediately detects DRM-protected black-frame output (pitch-black video while
/// audio or stream packets keep flowing) so capture never records hours of black screen.
#[derive(Clone, Debug)]
pub struct DrmBlackFrameGuard {
    black_luma_ceiling: u8,
    trigger_frames: u32,
    consecutive_black: u32,
    tripped: bool,
}

impl DrmBlackFrameGuard {
    pub fn new(black_luma_ceiling: u8, trigger_frames: u32) -> Self {
        Self {
            black_luma_ceiling,
            trigger_frames: trigger_frames.max(1),
            consecutive_black: 0,
            tripped: false,
        }
    }

    /// Observe one sampled frame's `(mean_luma, peak_luma, audio_active)`.
    /// Returns `Err(...)` the instant sustained DRM blackout is confirmed.
    pub fn observe(&mut self, mean_luma: u8, peak_luma: u8, audio_active: bool) -> R<()> {
        let is_drm_black = mean_luma <= self.black_luma_ceiling
            && peak_luma <= self.black_luma_ceiling.saturating_add(4);
        if is_drm_black && audio_active {
            self.consecutive_black = self.consecutive_black.saturating_add(1);
            if self.consecutive_black >= self.trigger_frames {
                self.tripped = true;
                return Err(format!(
                    "DRM black-frame guard tripped: {} consecutive black video frames (mean_luma={mean_luma}) with active audio",
                    self.consecutive_black
                ));
            }
        } else if !is_drm_black {
            self.consecutive_black = 0;
        }
        Ok(())
    }

    pub fn is_tripped(&self) -> bool {
        self.tripped
    }
}

/// Plan a canonical library output path via `media_organizer::auto_tag_stem`,
/// placing movies in `<root>/Movies/<Title>/` and TV episodes in
/// `<root>/TV/<Show>/Season <NN>/<Show> - S<NN>E<EE>.<ext>`.
pub fn plan_organized_output(
    library_root: &Path,
    title: &str,
    episode_offset: usize,
    extension: &str,
) -> PathBuf {
    let ext = extension.trim_start_matches('.');
    let tags = media_organizer::auto_tag_stem(title.trim());
    let sanitize = |s: &str| -> String {
        let clean: String = s
            .chars()
            .map(|c| match c {
                '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*' => ' ',
                _ => c,
            })
            .collect();
        clean.split_whitespace().collect::<Vec<_>>().join(" ")
    };

    let base_title = tags
        .title
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(title);
    if tags.kind == MediaKind::Series || episode_offset > 0 {
        let show = sanitize(base_title);
        let show = if show.is_empty() {
            "Stream Capture".to_owned()
        } else {
            show
        };
        let season = tags.season.unwrap_or(1);
        let ep = tags
            .episode
            .unwrap_or(1)
            .saturating_add(episode_offset as u32);
        library_root
            .join("TV")
            .join(&show)
            .join(format!("Season {season:02}"))
            .join(format!("{show} - S{season:02}E{ep:02}.{ext}"))
    } else {
        let name = sanitize(base_title);
        let name = if name.is_empty() {
            "Stream Capture".to_owned()
        } else {
            name
        };
        let folder = match tags.year {
            Some(y) => format!("{name} ({y})"),
            None => name.clone(),
        };
        library_root
            .join("Movies")
            .join(&folder)
            .join(format!("{folder}.{ext}"))
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust FIPS-197 AES-128-CBC Decryptor (for HLS `METHOD=AES-128`)
// ---------------------------------------------------------------------------

const AES_SBOX: [u8; 256] = [
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
];

const AES_INV_SBOX: [u8; 256] = [
    0x52, 0x09, 0x6a, 0xd5, 0x30, 0x36, 0xa5, 0x38, 0xbf, 0x40, 0xa3, 0x9e, 0x81, 0xf3, 0xd7, 0xfb,
    0x7c, 0xe3, 0x39, 0x82, 0x9b, 0x2f, 0xff, 0x87, 0x34, 0x8e, 0x43, 0x44, 0xc4, 0xde, 0xe9, 0xcb,
    0x54, 0x7b, 0x94, 0x32, 0xa6, 0xc2, 0x23, 0x3d, 0xee, 0x4c, 0x95, 0x0b, 0x42, 0xfa, 0xc3, 0x4e,
    0x08, 0x2e, 0xa1, 0x66, 0x28, 0xd9, 0x24, 0xb2, 0x76, 0x5b, 0xa2, 0x49, 0x6d, 0x8b, 0xd1, 0x25,
    0x72, 0xf8, 0xf6, 0x64, 0x86, 0x68, 0x98, 0x16, 0xd4, 0xa4, 0x5c, 0xcc, 0x5d, 0x65, 0xb6, 0x92,
    0x6c, 0x70, 0x48, 0x50, 0xfd, 0xed, 0xb9, 0xda, 0x5e, 0x15, 0x46, 0x57, 0xa7, 0x8d, 0x9d, 0x84,
    0x90, 0xd8, 0xab, 0x00, 0x8c, 0xbc, 0xd3, 0x0a, 0xf7, 0xe4, 0x58, 0x05, 0xb8, 0xb3, 0x45, 0x06,
    0xd0, 0x2c, 0x1e, 0x8f, 0xca, 0x3f, 0x0f, 0x02, 0xc1, 0xaf, 0xbd, 0x03, 0x01, 0x13, 0x8a, 0x6b,
    0x3a, 0x91, 0x11, 0x41, 0x4f, 0x67, 0xdc, 0xea, 0x97, 0xf2, 0xcf, 0xce, 0xf0, 0xb4, 0xe6, 0x73,
    0x96, 0xac, 0x74, 0x22, 0xe7, 0xad, 0x35, 0x85, 0xe2, 0xf9, 0x37, 0xe8, 0x1c, 0x75, 0xdf, 0x6e,
    0x47, 0xf1, 0x1a, 0x71, 0x1d, 0x29, 0xc5, 0x89, 0x6f, 0xb7, 0x62, 0x0e, 0xaa, 0x18, 0xbe, 0x1b,
    0xfc, 0x56, 0x3e, 0x4b, 0xc6, 0xd2, 0x79, 0x20, 0x9a, 0xdb, 0xc0, 0xfe, 0x78, 0xcd, 0x5a, 0xf4,
    0x1f, 0xdd, 0xa8, 0x33, 0x88, 0x07, 0xc7, 0x31, 0xb1, 0x12, 0x10, 0x59, 0x27, 0x80, 0xec, 0x5f,
    0x60, 0x51, 0x7f, 0xa9, 0x19, 0xb5, 0x4a, 0x0d, 0x2d, 0xe5, 0x7a, 0x9f, 0x93, 0xc9, 0x9c, 0xef,
    0xa0, 0xe0, 0x3b, 0x4d, 0xae, 0x2a, 0xf5, 0xb0, 0xc8, 0xeb, 0xbb, 0x3c, 0x83, 0x53, 0x99, 0x61,
    0x17, 0x2b, 0x04, 0x7e, 0xba, 0x77, 0xd6, 0x26, 0xe1, 0x69, 0x14, 0x63, 0x55, 0x21, 0x0c, 0x7d,
];

fn gf_mul(mut a: u8, mut b: u8) -> u8 {
    let mut p = 0u8;
    for _ in 0..8 {
        if (b & 1) != 0 {
            p ^= a;
        }
        let hi = a & 0x80;
        a <<= 1;
        if hi != 0 {
            a ^= 0x1b;
        }
        b >>= 1;
    }
    p
}

fn aes128_expand_key(key: &[u8; 16]) -> [[u8; 16]; 11] {
    const RCON: [u8; 10] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36];
    let mut w = [[0u8; 4]; 44];
    for i in 0..4 {
        w[i].copy_from_slice(&key[i * 4..(i + 1) * 4]);
    }
    for i in 4..44 {
        let mut temp = w[i - 1];
        if i % 4 == 0 {
            temp = [
                AES_SBOX[temp[1] as usize] ^ RCON[i / 4 - 1],
                AES_SBOX[temp[2] as usize],
                AES_SBOX[temp[3] as usize],
                AES_SBOX[temp[0] as usize],
            ];
        }
        for b in 0..4 {
            w[i][b] = w[i - 4][b] ^ temp[b];
        }
    }
    let mut rk = [[0u8; 16]; 11];
    for r in 0..11 {
        for c in 0..4 {
            rk[r][c * 4..(c + 1) * 4].copy_from_slice(&w[r * 4 + c]);
        }
    }
    rk
}

fn aes128_decrypt_block(block: &[u8; 16], rk: &[[u8; 16]; 11]) -> [u8; 16] {
    let mut s = *block;
    for i in 0..16 {
        s[i] ^= rk[10][i];
    }
    for round in (1..10).rev() {
        // InvShiftRows
        let t1 = s[13];
        s[13] = s[9];
        s[9] = s[5];
        s[5] = s[1];
        s[1] = t1;
        s.swap(2, 10);
        s.swap(6, 14);
        let t3 = s[3];
        s[3] = s[7];
        s[7] = s[11];
        s[11] = s[15];
        s[15] = t3;
        // InvSubBytes + AddRoundKey
        for i in 0..16 {
            s[i] = AES_INV_SBOX[s[i] as usize] ^ rk[round][i];
        }
        // InvMixColumns
        for c in 0..4 {
            let idx = c * 4;
            let (a0, a1, a2, a3) = (s[idx], s[idx + 1], s[idx + 2], s[idx + 3]);
            s[idx] = gf_mul(a0, 0x0e) ^ gf_mul(a1, 0x0b) ^ gf_mul(a2, 0x0d) ^ gf_mul(a3, 0x09);
            s[idx + 1] = gf_mul(a0, 0x09) ^ gf_mul(a1, 0x0e) ^ gf_mul(a2, 0x0b) ^ gf_mul(a3, 0x0d);
            s[idx + 2] = gf_mul(a0, 0x0d) ^ gf_mul(a1, 0x09) ^ gf_mul(a2, 0x0e) ^ gf_mul(a3, 0x0b);
            s[idx + 3] = gf_mul(a0, 0x0b) ^ gf_mul(a1, 0x0d) ^ gf_mul(a2, 0x09) ^ gf_mul(a3, 0x0e);
        }
    }
    let t1 = s[13];
    s[13] = s[9];
    s[9] = s[5];
    s[5] = s[1];
    s[1] = t1;
    s.swap(2, 10);
    s.swap(6, 14);
    let t3 = s[3];
    s[3] = s[7];
    s[7] = s[11];
    s[11] = s[15];
    s[15] = t3;
    for i in 0..16 {
        s[i] = AES_INV_SBOX[s[i] as usize] ^ rk[0][i];
    }
    s
}

#[cfg(test)]
fn aes128_encrypt_block(block: &[u8; 16], rk: &[[u8; 16]; 11]) -> [u8; 16] {
    let mut s = *block;
    for i in 0..16 {
        s[i] ^= rk[0][i];
    }
    for round in 1..10 {
        for b in &mut s {
            *b = AES_SBOX[*b as usize];
        }
        let t1 = s[1];
        s[1] = s[5];
        s[5] = s[9];
        s[9] = s[13];
        s[13] = t1;
        s.swap(2, 10);
        s.swap(6, 14);
        let t3 = s[15];
        s[15] = s[11];
        s[11] = s[7];
        s[7] = s[3];
        s[3] = t3;
        for c in 0..4 {
            let idx = c * 4;
            let (a0, a1, a2, a3) = (s[idx], s[idx + 1], s[idx + 2], s[idx + 3]);
            s[idx] = gf_mul(a0, 2) ^ gf_mul(a1, 3) ^ a2 ^ a3;
            s[idx + 1] = a0 ^ gf_mul(a1, 2) ^ gf_mul(a2, 3) ^ a3;
            s[idx + 2] = a0 ^ a1 ^ gf_mul(a2, 2) ^ gf_mul(a3, 3);
            s[idx + 3] = gf_mul(a0, 3) ^ a1 ^ a2 ^ gf_mul(a3, 2);
        }
        for i in 0..16 {
            s[i] ^= rk[round][i];
        }
    }
    for b in &mut s {
        *b = AES_SBOX[*b as usize];
    }
    let t1 = s[1];
    s[1] = s[5];
    s[5] = s[9];
    s[9] = s[13];
    s[13] = t1;
    s.swap(2, 10);
    s.swap(6, 14);
    let t3 = s[15];
    s[15] = s[11];
    s[11] = s[7];
    s[7] = s[3];
    s[3] = t3;
    for i in 0..16 {
        s[i] ^= rk[10][i];
    }
    s
}

/// Decrypt an AES-128-CBC + PKCS#7 padded HLS media segment.
pub fn aes128_cbc_decrypt(ciphertext: &[u8], key: &[u8; 16], iv: &[u8; 16]) -> R<Vec<u8>> {
    if ciphertext.is_empty() || ciphertext.len() % 16 != 0 {
        return Err(format!(
            "AES-128-CBC ciphertext length {} is not a non-zero multiple of 16",
            ciphertext.len()
        ));
    }
    let rk = aes128_expand_key(key);
    let mut out = Vec::with_capacity(ciphertext.len());
    let mut prev = *iv;
    for chunk in ciphertext.chunks_exact(16) {
        let blk: [u8; 16] = chunk.try_into().unwrap();
        let dec = aes128_decrypt_block(&blk, &rk);
        for i in 0..16 {
            out.push(dec[i] ^ prev[i]);
        }
        prev = blk;
    }
    // Strip PKCS#7 padding if valid (1..=16 trailing identical pad bytes).
    if let Some(&pad) = out.last() {
        let pad_len = pad as usize;
        if (1..=16).contains(&pad_len)
            && out.len() >= pad_len
            && out[out.len() - pad_len..].iter().all(|&b| b == pad)
        {
            out.truncate(out.len() - pad_len);
        }
    }
    Ok(out)
}

#[cfg(test)]
pub fn aes128_cbc_encrypt(plaintext: &[u8], key: &[u8; 16], iv: &[u8; 16]) -> Vec<u8> {
    let rk = aes128_expand_key(key);
    let pad = 16 - (plaintext.len() % 16);
    let mut padded = Vec::with_capacity(plaintext.len() + pad);
    padded.extend_from_slice(plaintext);
    padded.resize(plaintext.len() + pad, pad as u8);
    let mut out = Vec::with_capacity(padded.len());
    let mut prev = *iv;
    for chunk in padded.chunks_exact(16) {
        let mut xored = [0u8; 16];
        for i in 0..16 {
            xored[i] = chunk[i] ^ prev[i];
        }
        let enc = aes128_encrypt_block(&xored, &rk);
        out.extend_from_slice(&enc);
        prev = enc;
    }
    out
}

// ---------------------------------------------------------------------------
// Pure-Rust HTTP/HTTPS Client & Relative URL Resolver
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedUrl {
    pub scheme: String,
    pub host: String,
    pub port: u16,
    pub path: String,
}

impl ParsedUrl {
    pub fn parse(url: &str) -> R<Self> {
        let trimmed = url.trim();
        let (scheme, rest) = trimmed
            .split_once("://")
            .ok_or_else(|| format!("URL missing scheme: {url}"))?;
        let scheme = scheme.to_ascii_lowercase();
        let default_port = match scheme.as_str() {
            "http" | "icy" | "shoutcast" => 80,
            "https" => 443,
            "rtsp" => 554,
            "rtsps" => 322,
            "udp" | "rtp" => 1234,
            _ => return Err(format!("Unsupported URL scheme: {scheme}")),
        };
        let without_frag = rest.split('#').next().unwrap_or(rest);
        let (authority, path) = match without_frag.find(['/', '?']) {
            Some(i) if without_frag.as_bytes()[i] == b'/' => {
                (&without_frag[..i], without_frag[i..].to_owned())
            }
            Some(i) => (&without_frag[..i], format!("/{}", &without_frag[i..])),
            None => (without_frag, "/".to_owned()),
        };
        if authority.is_empty() {
            return Err(format!("URL missing host: {url}"));
        }
        let (host, port) = if let Some(inner) = authority.strip_prefix('[') {
            let end = inner.find(']').ok_or("Unterminated IPv6 literal in URL")?;
            let h = format!("[{}]", &inner[..end]);
            let p = match inner[end + 1..].strip_prefix(':') {
                Some(ps) => ps.parse::<u16>().map_err(|_| format!("Bad port: {ps}"))?,
                None => default_port,
            };
            (h, p)
        } else if let Some((h, ps)) = authority.rsplit_once(':') {
            let p = ps.parse::<u16>().map_err(|_| format!("Bad port: {ps}"))?;
            (h.to_owned(), p)
        } else {
            (authority.to_owned(), default_port)
        };
        if host.is_empty() || host == "[]" {
            return Err(format!("URL missing host: {url}"));
        }
        Ok(Self {
            scheme,
            host,
            port,
            path,
        })
    }

    pub fn origin(&self) -> String {
        let is_default = (self.scheme == "http" && self.port == 80)
            || (self.scheme == "https" && self.port == 443)
            || (self.scheme == "rtsp" && self.port == 554);
        if is_default {
            format!("{}://{}", self.scheme, self.host)
        } else {
            format!("{}://{}:{}", self.scheme, self.host, self.port)
        }
    }
}

fn normalize_url_path(path: &str) -> String {
    let (path_only, query) = match path.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (path, None),
    };
    let trailing_slash = path_only.ends_with('/') && path_only.len() > 1;
    let mut segments: Vec<&str> = Vec::new();
    for seg in path_only.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                segments.pop();
            }
            other => segments.push(other),
        }
    }
    let mut normalized = if segments.is_empty() {
        "/".to_owned()
    } else {
        let mut s = format!("/{}", segments.join("/"));
        if trailing_slash {
            s.push('/');
        }
        s
    };
    if let Some(q) = query {
        normalized.push('?');
        normalized.push_str(q);
    }
    normalized
}

/// Resolve a relative playlist/manifest segment URI against `base_url`.
pub fn resolve_url(base_url: &str, relative: &str) -> R<String> {
    let rel = relative.trim();
    let lower = rel.to_ascii_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") || lower.starts_with("rtsp://")
    {
        return Ok(rel.to_owned());
    }
    let base = ParsedUrl::parse(base_url)?;
    if rel.starts_with("//") {
        return Ok(format!("{}:{rel}", base.scheme));
    }
    if rel.starts_with('/') {
        return Ok(format!("{}{}", base.origin(), normalize_url_path(rel)));
    }
    let path_no_q = base.path.split('?').next().unwrap_or("/");
    if rel.starts_with('?') {
        return Ok(format!("{}{path_no_q}{rel}", base.origin()));
    }
    if rel.starts_with('#') {
        return Ok(format!("{}{}{rel}", base.origin(), base.path));
    }
    let dir = match path_no_q.rfind('/') {
        Some(idx) => &path_no_q[..=idx],
        None => "/",
    };
    let joined = format!("{dir}{rel}");
    Ok(format!("{}{}", base.origin(), normalize_url_path(&joined)))
}

fn fetch_http_plain(
    parsed: &ParsedUrl,
    headers: &[(String, String)],
    timeout: Duration,
    max_bytes: usize,
) -> R<(u16, Vec<(String, String)>, Vec<u8>)> {
    let clean_host = parsed.host.trim_start_matches('[').trim_end_matches(']');
    let addr = (clean_host, parsed.port)
        .to_socket_addrs()
        .map_err(|e| format!("Resolve {}:{}: {e}", parsed.host, parsed.port))?
        .next()
        .ok_or_else(|| format!("Host {} resolved to no addresses", parsed.host))?;
    let stream = TcpStream::connect_timeout(&addr, timeout)
        .map_err(|e| format!("Connect {}:{}: {e}", parsed.host, parsed.port))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    http_exchange(stream, parsed, headers, max_bytes, false)
}

pub(crate) fn http_exchange(
    mut stream: impl Read + Write,
    parsed: &ParsedUrl,
    headers: &[(String, String)],
    max_bytes: usize,
    strict: bool,
) -> R<(u16, Vec<(String, String)>, Vec<u8>)> {
    let mut req = format!(
        "GET {} HTTP/1.1\r\nHost: {}:{}\r\nConnection: close\r\n",
        parsed.path, parsed.host, parsed.port
    );
    for (k, v) in headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("\r\n");
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("HTTP write failed: {e}"))?;

    let mut raw = Vec::new();
    let mut buf = [0u8; 8192];
    loop {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                if raw.len() + n > max_bytes.saturating_add(65_536) {
                    return Err("HTTP response exceeded size limit".into());
                }
                raw.extend_from_slice(&buf[..n]);
            }
            Err(e)
                if !strict
                    && (e.kind() == std::io::ErrorKind::WouldBlock
                        || e.kind() == std::io::ErrorKind::TimedOut) =>
            {
                break;
            }
            Err(e) => return Err(format!("HTTP read failed: {e}")),
        }
    }
    let sep = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or("Malformed HTTP response (missing header terminator)")?;
    let hdr_text = String::from_utf8_lossy(&raw[..sep]);
    let mut lines = hdr_text.lines();
    let status_line = lines.next().ok_or("Empty HTTP status line")?;
    let code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| format!("Invalid HTTP status line: {status_line}"))?;
    let mut resp_headers = Vec::new();
    let mut chunked = false;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_owned();
            let val = v.trim().to_owned();
            if key.eq_ignore_ascii_case("transfer-encoding")
                && val.to_ascii_lowercase().contains("chunked")
            {
                chunked = true;
            }
            resp_headers.push((key, val));
        }
    }
    let body_raw = &raw[sep + 4..];
    let body = if chunked {
        decode_http_chunked(body_raw, strict)?
    } else {
        body_raw.to_vec()
    };
    if strict
        && (body.len() > max_bytes
            || resp_headers.iter().any(|(k, v)| {
                k.eq_ignore_ascii_case("content-length")
                    && v.parse::<usize>().ok() != Some(body.len())
            }))
    {
        return Err("Incomplete or oversized HTTP response".into());
    }
    Ok((code, resp_headers, body))
}

fn decode_http_chunked(raw: &[u8], strict: bool) -> R<Vec<u8>> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < raw.len() {
        let Some(rel_end) = raw[i..].windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size_line = std::str::from_utf8(&raw[i..i + rel_end])
            .unwrap_or("")
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let size = usize::from_str_radix(size_line, 16)
            .map_err(|_| format!("Invalid HTTP chunk size: {size_line:?}"))?;
        i += rel_end + 2;
        if size == 0 {
            return Ok(out);
        }
        let end = i.saturating_add(size).min(raw.len());
        if strict && (end - i != size || raw.get(end..end + 2) != Some(b"\r\n")) {
            return Err("Truncated HTTP chunk".into());
        }
        out.extend_from_slice(&raw[i..end]);
        i = end;
        if raw.get(i..i + 2) == Some(b"\r\n") {
            i += 2;
        }
    }
    if strict {
        Err("Missing final HTTP chunk".into())
    } else {
        Ok(out)
    }
}

/// Fetch `url` over HTTP or OS-native verified HTTPS (following up to 5 redirects).
pub fn fetch_url(url: &str, headers: &[(String, String)], timeout: Duration) -> R<Vec<u8>> {
    let mut current = url.to_owned();
    for _hop in 0..6 {
        let parsed = ParsedUrl::parse(&current)?;
        let (code, resp_headers, body) = if parsed.scheme == "https" {
            let hdr_refs: Vec<(&str, &str)> = headers
                .iter()
                .map(|(k, v)| (k.as_str(), v.as_str()))
                .collect();
            let reply = disc_os_ffi::tls_http::send(&disc_os_ffi::tls_http::Request {
                verb: "GET",
                host: &parsed.host,
                port: parsed.port,
                path: &parsed.path,
                headers: &hdr_refs,
                body: &[],
                connect_timeout: timeout,
                timeout,
                max_reply: 64 * 1024 * 1024,
            })?;
            (reply.code, reply.headers, reply.body)
        } else {
            fetch_http_plain(&parsed, headers, timeout, 64 * 1024 * 1024)?
        };
        if matches!(code, 301 | 302 | 303 | 307 | 308) {
            if let Some((_, loc)) = resp_headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("location"))
            {
                current = resolve_url(&current, loc)?;
                continue;
            }
        }
        if !(200..300).contains(&code) {
            return Err(format!("HTTP {code} fetching {current}"));
        }
        return Ok(body);
    }
    Err(format!("Too many HTTP redirects for {url}"))
}

// ---------------------------------------------------------------------------
// HLS (RFC 8216) Parser & Ingest Engine
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HlsVariant {
    pub bandwidth: u64,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub codecs: Option<String>,
    pub uri: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HlsKeyMethod {
    None,
    Aes128 { uri: String, iv: Option<[u8; 16]> },
    DrmUnsupported(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct HlsSegment {
    pub sequence: u64,
    pub duration_secs: f64,
    pub uri: String,
    pub map_uri: Option<String>,
    pub key: HlsKeyMethod,
    pub discontinuity_before: bool,
}

#[derive(Clone, Debug)]
pub enum HlsPlaylist {
    Master {
        variants: Vec<HlsVariant>,
    },
    Media {
        target_duration: f64,
        media_sequence: u64,
        endlist: bool,
        segments: Vec<HlsSegment>,
    },
}

fn parse_attr_list(raw: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && (bytes[i] == b',' || bytes[i].is_ascii_whitespace()) {
            i += 1;
        }
        let k_start = i;
        while i < bytes.len() && bytes[i] != b'=' {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let key = raw[k_start..i].trim().to_ascii_uppercase();
        i += 1; // skip '='
        let val = if i < bytes.len() && bytes[i] == b'"' {
            i += 1;
            let v_start = i;
            while i < bytes.len() && bytes[i] != b'"' {
                i += 1;
            }
            let s = raw[v_start..i].to_owned();
            if i < bytes.len() {
                i += 1;
            }
            s
        } else {
            let v_start = i;
            while i < bytes.len() && bytes[i] != b',' {
                i += 1;
            }
            raw[v_start..i].trim().to_owned()
        };
        out.push((key, val));
    }
    out
}

fn parse_hex_iv(raw: &str) -> Option<[u8; 16]> {
    let hex = raw
        .trim()
        .strip_prefix("0x")
        .or_else(|| raw.trim().strip_prefix("0X"))
        .unwrap_or(raw.trim());
    if hex.len() != 32 {
        return None;
    }
    let mut out = [0u8; 16];
    for i in 0..16 {
        out[i] = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(out)
}

/// Parse an HLS `.m3u8` master or media playlist into structured variants or segments.
pub fn parse_hls_playlist(text: &str, base_url: &str) -> R<HlsPlaylist> {
    if text.contains("#EXT-X-STREAM-INF:") {
        let mut variants = Vec::new();
        let mut pending: Option<(u64, Option<u32>, Option<u32>, Option<String>)> = None;
        for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
            if let Some(rest) = line.strip_prefix("#EXT-X-STREAM-INF:") {
                let attrs = parse_attr_list(rest);
                let mut bw = 0u64;
                let mut w = None;
                let mut h = None;
                let mut codecs = None;
                for (k, v) in attrs {
                    match k.as_str() {
                        "BANDWIDTH" => bw = v.parse().unwrap_or(0),
                        "RESOLUTION" => {
                            if let Some((ws, hs)) = v.split_once('x').or_else(|| v.split_once('X'))
                            {
                                w = ws.parse().ok();
                                h = hs.parse().ok();
                            }
                        }
                        "CODECS" => codecs = Some(v),
                        _ => {}
                    }
                }
                pending = Some((bw, w, h, codecs));
            } else if !line.starts_with('#') {
                if let Some((bandwidth, width, height, codecs)) = pending.take() {
                    variants.push(HlsVariant {
                        bandwidth,
                        width,
                        height,
                        codecs,
                        uri: resolve_url(base_url, line)?,
                    });
                }
            }
        }
        return Ok(HlsPlaylist::Master { variants });
    }

    let mut target_duration = 6.0f64;
    let mut media_sequence = 0u64;
    let mut endlist = false;
    let mut segments = Vec::new();
    let mut current_key = HlsKeyMethod::None;
    let mut current_map: Option<String> = None;
    let mut pending_dur: Option<f64> = None;
    let mut pending_disc = false;
    let mut seq = 0u64;

    for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
        if let Some(v) = line.strip_prefix("#EXT-X-TARGETDURATION:") {
            target_duration = v.parse().unwrap_or(6.0);
        } else if let Some(v) = line.strip_prefix("#EXT-X-MEDIA-SEQUENCE:") {
            media_sequence = v.parse().unwrap_or(0);
            seq = media_sequence;
        } else if line == "#EXT-X-ENDLIST" {
            endlist = true;
        } else if line == "#EXT-X-DISCONTINUITY" {
            pending_disc = true;
        } else if let Some(rest) = line.strip_prefix("#EXT-X-MAP:") {
            let attrs = parse_attr_list(rest);
            if let Some((_, u)) = attrs.iter().find(|(k, _)| k == "URI") {
                current_map = Some(resolve_url(base_url, u)?);
            }
        } else if let Some(rest) = line.strip_prefix("#EXT-X-KEY:") {
            let attrs = parse_attr_list(rest);
            let method = attrs
                .iter()
                .find(|(k, _)| k == "METHOD")
                .map(|(_, v)| v.to_ascii_uppercase())
                .unwrap_or_else(|| "NONE".into());
            let keyformat = attrs
                .iter()
                .find(|(k, _)| k == "KEYFORMAT")
                .map(|(_, v)| v.to_ascii_lowercase())
                .unwrap_or_default();
            if method == "NONE" {
                current_key = HlsKeyMethod::None;
            } else if method == "AES-128" && (keyformat.is_empty() || keyformat == "identity") {
                let uri = attrs
                    .iter()
                    .find(|(k, _)| k == "URI")
                    .ok_or("HLS AES-128 key missing URI")?
                    .1
                    .clone();
                let iv = attrs
                    .iter()
                    .find(|(k, _)| k == "IV")
                    .and_then(|(_, v)| parse_hex_iv(v));
                current_key = HlsKeyMethod::Aes128 {
                    uri: resolve_url(base_url, &uri)?,
                    iv,
                };
            } else {
                current_key = HlsKeyMethod::DrmUnsupported(format!(
                    "DRM-encrypted HLS stream (METHOD={method}, KEYFORMAT={keyformat})"
                ));
            }
        } else if let Some(rest) = line.strip_prefix("#EXTINF:") {
            let dur_str = rest.split(',').next().unwrap_or("0").trim();
            pending_dur = dur_str.parse::<f64>().ok();
        } else if !line.starts_with('#') {
            if let Some(duration_secs) = pending_dur.take() {
                segments.push(HlsSegment {
                    sequence: seq,
                    duration_secs,
                    uri: resolve_url(base_url, line)?,
                    map_uri: current_map.clone(),
                    key: current_key.clone(),
                    discontinuity_before: pending_disc,
                });
                pending_disc = false;
                seq = seq.saturating_add(1);
            }
        }
    }

    Ok(HlsPlaylist::Media {
        target_duration,
        media_sequence,
        endlist,
        segments,
    })
}

fn select_hls_variant(variants: &[HlsVariant], max_height: Option<u32>) -> Option<&HlsVariant> {
    let eligible: Vec<&HlsVariant> = variants
        .iter()
        .filter(|v| match (max_height, v.height) {
            (Some(cap), Some(h)) => h <= cap,
            _ => true,
        })
        .collect();
    let pool = if eligible.is_empty() {
        variants.iter().collect::<Vec<_>>()
    } else {
        eligible
    };
    pool.into_iter()
        .max_by_key(|v| (v.height.unwrap_or(0), v.bandwidth))
}

fn ingest_hls(url: &str, config: &StreamIngestConfig, stop: &AtomicBool) -> R<StreamIngestSummary> {
    let first_bytes = fetch_url(url, &config.headers, config.timeout)?;
    let first_text = String::from_utf8_lossy(&first_bytes).into_owned();
    let (media_url, selected_variant) = match parse_hls_playlist(&first_text, url)? {
        HlsPlaylist::Master { variants } => {
            let chosen = select_hls_variant(&variants, config.max_height)
                .ok_or("HLS master playlist contains no playable variants")?;
            let label = match (chosen.width, chosen.height) {
                (Some(w), Some(h)) => format!("{w}x{h} @ {} kbps", chosen.bandwidth / 1000),
                _ => format!("{} kbps", chosen.bandwidth / 1000),
            };
            (chosen.uri.clone(), Some(label))
        }
        HlsPlaylist::Media { .. } => (url.to_owned(), None),
    };

    let mut seen_seq = HashSet::<u64>::new();
    let mut cached_key: Option<(String, [u8; 16])> = None;
    let mut output_files: Vec<PathBuf> = Vec::new();
    let mut current_file: Option<File> = None;
    let mut written_init_for_file: Option<String> = None;
    let mut episode_index = 0usize;
    let mut episode_secs = 0.0f64;
    let mut segments_captured = 0usize;
    let mut bytes_written = 0u64;
    let mut aes128_decrypted_segments = 0usize;
    let mut is_fmp4 = false;

    loop {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        let m_bytes = if media_url == url && segments_captured == 0 {
            first_bytes.clone()
        } else {
            fetch_url(&media_url, &config.headers, config.timeout)?
        };
        let m_text = String::from_utf8_lossy(&m_bytes);
        let HlsPlaylist::Media {
            target_duration,
            endlist,
            segments,
            ..
        } = parse_hls_playlist(&m_text, &media_url)?
        else {
            return Err("Expected HLS media playlist after resolving variant".into());
        };

        let mut added_this_poll = 0usize;
        for seg in segments {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            if config.max_segments.is_some_and(|m| segments_captured >= m) {
                break;
            }
            if !seen_seq.insert(seg.sequence) {
                continue;
            }
            if let HlsKeyMethod::DrmUnsupported(reason) = &seg.key {
                return Err(reason.clone());
            }
            if seg.map_uri.is_some() {
                is_fmp4 = true;
            }
            let ext = if is_fmp4 { "mp4" } else { "ts" };
            // Episode auto-split on `#EXT-X-DISCONTINUITY` once current episode meets minimum duration.
            if config.episode_auto_split
                && seg.discontinuity_before
                && current_file.is_some()
                && episode_secs >= config.min_episode_secs
            {
                current_file = None;
                written_init_for_file = None;
                episode_index += 1;
                episode_secs = 0.0;
            }
            if current_file.is_none() {
                validate_safe_directory_root(&config.library_root, "library_root")?;
                let path =
                    plan_organized_output(&config.library_root, &config.title, episode_index, ext);
                let f = open_exclusive_new_file(&path, "HLS capture")?;
                output_files.push(path);
                current_file = Some(f);
            }
            let out_f = current_file.as_mut().unwrap();

            if let Some(ref map_u) = seg.map_uri {
                if written_init_for_file.as_deref() != Some(map_u.as_str()) {
                    let init_bytes = fetch_url(map_u, &config.headers, config.timeout)?;
                    out_f
                        .write_all(&init_bytes)
                        .map_err(|e| format!("Write HLS init segment: {e}"))?;
                    bytes_written += init_bytes.len() as u64;
                    written_init_for_file = Some(map_u.clone());
                }
            }

            let raw_seg = fetch_url(&seg.uri, &config.headers, config.timeout)?;
            let plain_seg = match &seg.key {
                HlsKeyMethod::None => raw_seg,
                HlsKeyMethod::Aes128 { uri, iv } => {
                    let key_bytes = match &cached_key {
                        Some((u, k)) if u == uri => *k,
                        _ => {
                            let fetched = fetch_url(uri, &config.headers, config.timeout)?;
                            if fetched.len() != 16 {
                                return Err(format!(
                                    "HLS AES-128 key must be 16 bytes, got {}",
                                    fetched.len()
                                ));
                            }
                            let k: [u8; 16] = fetched.try_into().unwrap();
                            cached_key = Some((uri.clone(), k));
                            k
                        }
                    };
                    let eff_iv = iv.unwrap_or_else(|| {
                        let mut b = [0u8; 16];
                        b[8..16].copy_from_slice(&seg.sequence.to_be_bytes());
                        b
                    });
                    aes128_decrypted_segments += 1;
                    aes128_cbc_decrypt(&raw_seg, &key_bytes, &eff_iv)?
                }
                HlsKeyMethod::DrmUnsupported(reason) => return Err(reason.clone()),
            };

            if !is_fmp4 {
                check_mpegts_scrambling(&plain_seg)?;
            }
            out_f
                .write_all(&plain_seg)
                .map_err(|e| format!("Write HLS segment: {e}"))?;
            bytes_written += plain_seg.len() as u64;
            segments_captured += 1;
            episode_secs += seg.duration_secs.max(0.0);
            added_this_poll += 1;
        }

        if endlist || config.max_segments.is_some_and(|m| segments_captured >= m) {
            break;
        }
        if added_this_poll == 0 {
            let sleep_ms = ((target_duration * 500.0) as u64).clamp(250, 3_000);
            std::thread::sleep(Duration::from_millis(sleep_ms));
        }
    }

    Ok(StreamIngestSummary {
        protocol: StreamProtocol::Hls,
        selected_variant,
        episodes_split: output_files.len(),
        output_files,
        segments_captured,
        bytes_written,
        aes128_decrypted_segments,
    })
}

// ---------------------------------------------------------------------------
// MPEG-DASH (ISO/IEC 23009-1) MPD Parser & Ingest Engine
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DashRepresentation {
    pub id: String,
    pub mime_type: String,
    pub bandwidth: u64,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub init_url: Option<String>,
    pub segment_urls: Vec<String>,
}

fn xml_attr<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    for quote in ['"', '\''] {
        let needle = format!("{name}={quote}");
        let mut off = 0usize;
        while let Some(rel) = tag[off..].find(&needle) {
            let pos = off + rel;
            let boundary_ok = pos == 0
                || tag.as_bytes()[pos - 1].is_ascii_whitespace()
                || tag.as_bytes()[pos - 1] == b'<';
            if boundary_ok {
                let rest = &tag[pos + needle.len()..];
                return rest.split(quote).next();
            }
            off = pos + 1;
        }
    }
    None
}

fn expand_dash_template(template: &str, rep_id: &str, number: u64, time: u64) -> String {
    let mut out = template.replace("$RepresentationID$", rep_id);
    out = out.replace("$Number$", &number.to_string());
    out = out.replace("$Time$", &time.to_string());
    // Support `$Number%0Nd$` printf-style zero-padding (RFC/ISO 23009-1 §5.3.9.4.4).
    while let Some(start) = out.find("$Number%0") {
        if let Some(end_rel) = out[start + 9..].find("d$") {
            let width_str = &out[start + 9..start + 9 + end_rel];
            if let Ok(w) = width_str.parse::<usize>() {
                let formatted = format!("{number:0w$}");
                out.replace_range(start..start + 9 + end_rel + 2, &formatted);
                continue;
            }
        }
        break;
    }
    out
}

/// Detect DRM schemes inside a DASH `<MPD>` manifest (`Widevine`, `PlayReady`, `FairPlay`, `cenc`).
pub fn check_dash_drm(mpd_xml: &str) -> R<()> {
    let lower = mpd_xml.to_ascii_lowercase();
    if lower.contains("edef8ba9-79d6-4ace-a3c8-27dcd51d21ed") {
        return Err("DRM-protected MPEG-DASH stream (Widevine ContentProtection)".into());
    }
    if lower.contains("9a04f079-9840-4286-ab92-e65be0885f95") {
        return Err("DRM-protected MPEG-DASH stream (PlayReady ContentProtection)".into());
    }
    if lower.contains("94ce86fb-07ff-4f43-adb8-93d2fa968ca2") {
        return Err("DRM-protected MPEG-DASH stream (FairPlay ContentProtection)".into());
    }
    if lower.contains("mp4protection") && lower.contains("cenc") {
        return Err("DRM-protected MPEG-DASH stream (CENC ContentProtection)".into());
    }
    Ok(())
}

/// Parse an MPEG-DASH `<MPD>` XML document into playable video representations.
pub fn parse_dash_mpd(mpd_xml: &str, base_url: &str) -> R<Vec<DashRepresentation>> {
    check_dash_drm(mpd_xml)?;
    let mut base = base_url.to_owned();
    if let Some(s) = mpd_xml.find("<BaseURL>") {
        if let Some(e) = mpd_xml[s + 9..].find("</BaseURL>") {
            let raw_b = mpd_xml[s + 9..s + 9 + e].trim();
            if !raw_b.is_empty() {
                base = resolve_url(base_url, raw_b)?;
            }
        }
    }

    let mut reps = Vec::new();
    let mut cursor = 0usize;
    while let Some(as_rel) = mpd_xml[cursor..].find("<AdaptationSet") {
        let as_start = cursor + as_rel;
        let as_end = mpd_xml[as_start..]
            .find("</AdaptationSet>")
            .map(|e| as_start + e + "</AdaptationSet>".len())
            .unwrap_or(mpd_xml.len());
        let as_block = &mpd_xml[as_start..as_end];
        cursor = as_end;

        let as_tag_end = as_block.find('>').unwrap_or(as_block.len());
        let as_tag = &as_block[..as_tag_end];
        let as_mime = xml_attr(as_tag, "mimeType").unwrap_or("").to_owned();
        let as_content = xml_attr(as_tag, "contentType").unwrap_or("");
        if !(as_mime.starts_with("video") || as_content == "video" || as_mime.is_empty()) {
            continue;
        }

        // Parse AdaptationSet-level `<SegmentTemplate>` if present.
        let as_tpl = parse_segment_template_block(as_block);

        let mut r_cur = 0usize;
        while let Some(r_rel) = as_block[r_cur..].find("<Representation") {
            let r_start = r_cur + r_rel;
            let r_tag_end = as_block[r_start..]
                .find('>')
                .map(|i| r_start + i)
                .unwrap_or(as_block.len());
            let self_closing = as_block[..=r_tag_end].ends_with("/>");
            let r_end = if self_closing {
                r_tag_end + 1
            } else {
                as_block[r_start..]
                    .find("</Representation>")
                    .map(|e| r_start + e + "</Representation>".len())
                    .unwrap_or(as_block.len())
            };
            let r_block = &as_block[r_start..r_end];
            r_cur = r_end;

            let r_tag = &as_block[r_start..=r_tag_end];
            let id = xml_attr(r_tag, "id").unwrap_or("0").to_owned();
            let mime = xml_attr(r_tag, "mimeType")
                .map(str::to_owned)
                .unwrap_or_else(|| as_mime.clone());
            let bandwidth = xml_attr(r_tag, "bandwidth")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            let width = xml_attr(r_tag, "width").and_then(|s| s.parse().ok());
            let height = xml_attr(r_tag, "height").and_then(|s| s.parse().ok());

            let tpl = parse_segment_template_block(r_block).or_else(|| as_tpl.clone());
            let mut init_url = None;
            let mut seg_urls = Vec::new();

            if let Some(t) = tpl {
                if let Some(ref init_t) = t.initialization {
                    let expanded = expand_dash_template(init_t, &id, t.start_number, 0);
                    init_url = Some(resolve_url(&base, &expanded)?);
                }
                if let Some(ref media_t) = t.media {
                    if !t.timeline.is_empty() {
                        let mut num = t.start_number;
                        for &time in &t.timeline {
                            let expanded = expand_dash_template(media_t, &id, num, time);
                            seg_urls.push(resolve_url(&base, &expanded)?);
                            num += 1;
                        }
                    } else {
                        for k in 0..t.fallback_count {
                            let num = t.start_number + k;
                            let time = k * t.duration;
                            let expanded = expand_dash_template(media_t, &id, num, time);
                            seg_urls.push(resolve_url(&base, &expanded)?);
                        }
                    }
                }
            } else {
                // `<SegmentList>` fallback (`<Initialization sourceURL="..."/>` + `<SegmentURL media="..."/>`).
                if let Some(ip) = r_block.find("<Initialization") {
                    if let Some(ie) = r_block[ip..].find('>') {
                        if let Some(u) = xml_attr(&r_block[ip..ip + ie], "sourceURL") {
                            init_url = Some(resolve_url(&base, u)?);
                        }
                    }
                }
                let mut sc = 0usize;
                while let Some(sp) = r_block[sc..].find("<SegmentURL") {
                    let s_start = sc + sp;
                    let s_end = r_block[s_start..]
                        .find('>')
                        .map(|i| s_start + i + 1)
                        .unwrap_or(r_block.len());
                    if let Some(u) = xml_attr(&r_block[s_start..s_end], "media") {
                        seg_urls.push(resolve_url(&base, u)?);
                    }
                    sc = s_end;
                }
            }

            if !seg_urls.is_empty() {
                reps.push(DashRepresentation {
                    id,
                    mime_type: mime,
                    bandwidth,
                    width,
                    height,
                    init_url,
                    segment_urls: seg_urls,
                });
            }
        }
    }
    Ok(reps)
}

#[derive(Clone, Debug)]
struct SegmentTemplateSpec {
    initialization: Option<String>,
    media: Option<String>,
    start_number: u64,
    duration: u64,
    timeline: Vec<u64>,
    fallback_count: u64,
}

fn parse_segment_template_block(xml: &str) -> Option<SegmentTemplateSpec> {
    let start = xml.find("<SegmentTemplate")?;
    let tag_end = start + xml[start..].find('>')?;
    let tag = &xml[start..=tag_end];
    let initialization = xml_attr(tag, "initialization").map(str::to_owned);
    let media = xml_attr(tag, "media").map(str::to_owned);
    let start_number = xml_attr(tag, "startNumber")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let duration = xml_attr(tag, "duration")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);

    let mut timeline = Vec::new();
    if !tag.ends_with("/>") {
        let block_end = xml[start..]
            .find("</SegmentTemplate>")
            .map(|e| start + e)
            .unwrap_or(xml.len());
        let inner = &xml[tag_end + 1..block_end];
        let mut cur_t = 0u64;
        let mut sc = 0usize;
        while let Some(sp) = inner[sc..].find("<S ") {
            let s_start = sc + sp;
            let s_end = inner[s_start..]
                .find('>')
                .map(|i| s_start + i + 1)
                .unwrap_or(inner.len());
            let stag = &inner[s_start..s_end];
            if let Some(t) = xml_attr(stag, "t").and_then(|v| v.parse::<u64>().ok()) {
                cur_t = t;
            }
            let d = xml_attr(stag, "d")
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(duration);
            let r = xml_attr(stag, "r")
                .and_then(|v| v.parse::<i64>().ok())
                .unwrap_or(0);
            let reps = if r < 0 {
                1
            } else {
                (r as usize).saturating_add(1).min(4096)
            };
            for _ in 0..reps {
                timeline.push(cur_t);
                cur_t = cur_t.saturating_add(d);
            }
            sc = s_end;
        }
    }
    Some(SegmentTemplateSpec {
        initialization,
        media,
        start_number,
        duration,
        timeline,
        fallback_count: 1,
    })
}

fn ingest_dash(
    url: &str,
    config: &StreamIngestConfig,
    stop: &AtomicBool,
) -> R<StreamIngestSummary> {
    let mpd_bytes = fetch_url(url, &config.headers, config.timeout)?;
    let mpd_xml = String::from_utf8_lossy(&mpd_bytes);
    let reps = parse_dash_mpd(&mpd_xml, url)?;
    let chosen = reps
        .iter()
        .filter(|r| match (config.max_height, r.height) {
            (Some(cap), Some(h)) => h <= cap,
            _ => true,
        })
        .max_by_key(|r| (r.height.unwrap_or(0), r.bandwidth))
        .or_else(|| reps.iter().max_by_key(|r| r.bandwidth))
        .ok_or("MPEG-DASH manifest contains no video representations")?;

    validate_safe_directory_root(&config.library_root, "library_root")?;
    let path = plan_organized_output(&config.library_root, &config.title, 0, "mp4");
    let mut out = open_exclusive_new_file(&path, "DASH capture")?;
    let mut bytes_written = 0u64;
    if let Some(ref init_u) = chosen.init_url {
        let init_bytes = fetch_url(init_u, &config.headers, config.timeout)?;
        out.write_all(&init_bytes)
            .map_err(|e| format!("Write DASH init segment: {e}"))?;
        bytes_written += init_bytes.len() as u64;
    }
    let mut segments_captured = 0usize;
    for seg_u in &chosen.segment_urls {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        if config.max_segments.is_some_and(|m| segments_captured >= m) {
            break;
        }
        let seg_bytes = fetch_url(seg_u, &config.headers, config.timeout)?;
        out.write_all(&seg_bytes)
            .map_err(|e| format!("Write DASH segment: {e}"))?;
        bytes_written += seg_bytes.len() as u64;
        segments_captured += 1;
    }
    let selected_variant = Some(match (chosen.width, chosen.height) {
        (Some(w), Some(h)) => format!("{} ({w}x{h} @ {} kbps)", chosen.id, chosen.bandwidth / 1000),
        _ => format!("{} ({} kbps)", chosen.id, chosen.bandwidth / 1000),
    });
    Ok(StreamIngestSummary {
        protocol: StreamProtocol::Dash,
        selected_variant,
        output_files: vec![path],
        segments_captured,
        bytes_written,
        aes128_decrypted_segments: 0,
        episodes_split: 1,
    })
}

// ---------------------------------------------------------------------------
// Direct MPEG-TS Stream Inspection & Ingest (HTTP & UDP)
// ---------------------------------------------------------------------------

/// Inspect raw MPEG-TS packets (188-byte sync `0x47`) and reject scrambled
/// (encrypted) broadcast/cable streams immediately via the 2-bit Transport
/// Scrambling Control (`TSC`) field in byte 3 (`bits 7..6 != 0`).
pub fn check_mpegts_scrambling(bytes: &[u8]) -> R<()> {
    let Some(sync) = find_ts_sync(bytes) else {
        return Ok(());
    };
    let mut scrambled = 0usize;
    let mut total = 0usize;
    let mut off = sync;
    while off + 188 <= bytes.len() && total < 256 {
        if bytes[off] == 0x47 {
            let tsc = (bytes[off + 3] >> 6) & 0x03;
            if tsc != 0 {
                scrambled += 1;
            }
            total += 1;
        }
        off += 188;
    }
    if scrambled >= 3 && scrambled * 4 >= total.max(1) {
        return Err(format!(
            "Encrypted/scrambled MPEG-TS stream detected ({scrambled}/{total} packets carry non-zero TSC scrambling bits)"
        ));
    }
    Ok(())
}

fn find_ts_sync(bytes: &[u8]) -> Option<usize> {
    if bytes.len() < 188 {
        return None;
    }
    for i in 0..bytes.len().min(376) {
        if bytes[i] == 0x47 && (i + 188 >= bytes.len() || bytes[i + 188] == 0x47) {
            return Some(i);
        }
    }
    None
}

fn ingest_mpegts_http(
    url: &str,
    config: &StreamIngestConfig,
    stop: &AtomicBool,
) -> R<StreamIngestSummary> {
    let bytes = fetch_url(url, &config.headers, config.timeout)?;
    if stop.load(Ordering::Relaxed) {
        return Ok(StreamIngestSummary {
            protocol: StreamProtocol::MpegTsHttp,
            selected_variant: None,
            output_files: Vec::new(),
            segments_captured: 0,
            bytes_written: 0,
            aes128_decrypted_segments: 0,
            episodes_split: 0,
        });
    }
    check_mpegts_scrambling(&bytes)?;
    let sync = find_ts_sync(&bytes).unwrap_or(0);
    let aligned_end = sync + ((bytes.len() - sync) / 188) * 188;
    let payload = if aligned_end > sync {
        &bytes[sync..aligned_end]
    } else {
        &bytes[..]
    };
    validate_safe_directory_root(&config.library_root, "library_root")?;
    let path = plan_organized_output(&config.library_root, &config.title, 0, "ts");
    write_bytes_exclusive(&path, payload, "MPEG-TS capture")?;
    Ok(StreamIngestSummary {
        protocol: StreamProtocol::MpegTsHttp,
        selected_variant: Some("MPEG-TS".into()),
        output_files: vec![path],
        segments_captured: 1,
        bytes_written: payload.len() as u64,
        aes128_decrypted_segments: 0,
        episodes_split: 1,
    })
}

fn ingest_mpegts_udp(
    url: &str,
    config: &StreamIngestConfig,
    stop: &AtomicBool,
) -> R<StreamIngestSummary> {
    let parsed = ParsedUrl::parse(url)?;
    let bind_addr = format!("{}:{}", parsed.host, parsed.port);
    let sock = UdpSocket::bind(&bind_addr)
        .map_err(|e| format!("Bind UDP MPEG-TS receiver {bind_addr}: {e}"))?;
    let _ = sock.set_read_timeout(Some(Duration::from_millis(250)));

    validate_safe_directory_root(&config.library_root, "library_root")?;
    let path = plan_organized_output(&config.library_root, &config.title, 0, "ts");
    let mut file = open_exclusive_new_file(&path, "UDP MPEG-TS capture")?;
    let mut buf = [0u8; 2048];
    let mut bytes_written = 0u64;
    let mut packets = 0usize;
    let deadline = Instant::now() + config.timeout;

    while !stop.load(Ordering::Relaxed) {
        if config
            .max_bytes
            .is_some_and(|m| bytes_written as usize >= m)
        {
            break;
        }
        match sock.recv(&mut buf) {
            Ok(n) if n > 0 => {
                check_mpegts_scrambling(&buf[..n])?;
                file.write_all(&buf[..n])
                    .map_err(|e| format!("Write UDP TS: {e}"))?;
                bytes_written += n as u64;
                packets += 1;
            }
            Ok(_) => {}
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                if bytes_written > 0 || Instant::now() >= deadline {
                    break;
                }
            }
            Err(e) => return Err(format!("UDP TS read error: {e}")),
        }
    }
    Ok(StreamIngestSummary {
        protocol: StreamProtocol::MpegTsUdp,
        selected_variant: Some("UDP MPEG-TS".into()),
        output_files: vec![path],
        segments_captured: packets,
        bytes_written,
        aes128_decrypted_segments: 0,
        episodes_split: 1,
    })
}

fn ingest_rist(
    url: &str,
    config: &StreamIngestConfig,
    stop: &AtomicBool,
) -> R<StreamIngestSummary> {
    let parsed = crate::transport_rist::RistUrl::parse(url)?;
    let mut rist_cfg = crate::transport_rist::RistConfig::default();
    parsed.apply_to(&mut rist_cfg);
    rist_cfg.timeout_ms = config.timeout.as_millis().max(1_000) as u64;
    rist_cfg.validate()?;

    let role = parsed
        .role
        .unwrap_or(crate::transport_rist::RistRole::Listener);
    let addr = (parsed.host.as_str(), parsed.port)
        .to_socket_addrs()
        .map_err(|e| {
            format!(
                "Resolve RIST ingest address {}:{}: {e}",
                parsed.host, parsed.port
            )
        })?
        .next()
        .ok_or("RIST ingest URL resolved to no addresses")?;
    let (bind, peer) = match role {
        crate::transport_rist::RistRole::Listener => (addr, None),
        crate::transport_rist::RistRole::Caller => {
            let b = if addr.is_ipv4() {
                "0.0.0.0:0".parse().expect("v4 bind")
            } else {
                "[::]:0".parse().expect("v6 bind")
            };
            (b, Some(addr))
        }
        crate::transport_rist::RistRole::Rendezvous => (addr, Some(addr)),
    };
    validate_safe_directory_root(&config.library_root, "library_root")?;
    let path = plan_organized_output(&config.library_root, &config.title, 0, "ts");
    validate_safe_new_output_path(&path, "RIST stream capture")?;

    let mut receiver =
        crate::transport_rist::RistReceiver::open(role, bind, peer, rist_cfg.clone())?;

    let mut file: Option<File> = None;
    let mut bytes_written = 0u64;
    let mut packets = 0usize;
    let deadline = Instant::now() + config.timeout;
    let mut idle_since: Option<Instant> = None;
    let mut stopped = false;

    let write_payload = |payload: &[u8],
                         file: &mut Option<File>,
                         bytes_written: &mut u64,
                         packets: &mut usize|
     -> R<bool> {
        if payload.is_empty() {
            return Ok(false);
        }
        if config
            .max_bytes
            .is_some_and(|m| *bytes_written as usize >= m)
            || config.max_segments.is_some_and(|m| *packets >= m)
        {
            return Ok(true);
        }
        check_mpegts_scrambling(payload)?;
        let out = match file.as_mut() {
            Some(f) => f,
            None => {
                let f = open_exclusive_new_file(&path, "RIST stream capture")?;
                file.insert(f)
            }
        };
        if let Err(e) = out.write_all(payload) {
            if *bytes_written == 0 {
                file.take();
                let _ = fs::remove_file(&path);
            }
            return Err(format!("Write RIST TS: {e}"));
        }
        *bytes_written += payload.len() as u64;
        *packets += 1;
        Ok(config
            .max_bytes
            .is_some_and(|m| *bytes_written as usize >= m)
            || config.max_segments.is_some_and(|m| *packets >= m))
    };

    loop {
        if stop.load(Ordering::Relaxed) {
            stopped = true;
            break;
        }
        if Instant::now() >= deadline {
            break;
        }
        if config
            .max_bytes
            .is_some_and(|m| bytes_written as usize >= m)
            || config.max_segments.is_some_and(|m| packets >= m)
        {
            break;
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        let wait = remaining.min(Duration::from_millis(25));
        let rtp_packets = receiver.receive_rtp(wait)?;
        if rtp_packets.is_empty() {
            if receiver.peer_sent_bye() || receiver.peer_disconnected() {
                break;
            }
            if bytes_written > 0 {
                let started_idle = idle_since.get_or_insert_with(Instant::now);
                let settle = Duration::from_millis((u64::from(rist_cfg.buffer_ms) * 2).max(250));
                if started_idle.elapsed() >= settle {
                    break;
                }
            }
            continue;
        }
        idle_since = None;
        let mut limit_reached = false;
        for pkt in rtp_packets {
            if write_payload(&pkt.payload, &mut file, &mut bytes_written, &mut packets)? {
                limit_reached = true;
                break;
            }
        }
        if limit_reached {
            break;
        }
    }

    for tail in receiver.flush_rtp() {
        if write_payload(&tail.payload, &mut file, &mut bytes_written, &mut packets)? {
            break;
        }
    }

    if bytes_written == 0 || packets == 0 {
        if file.take().is_some() {
            let _ = fs::remove_file(&path);
        }
        let stats = receiver.stats();
        let reason = if stats.auth_failures > 0 {
            format!(
                "RIST ingest ended without receiving media ({} authentication/decryption failure(s))",
                stats.auth_failures
            )
        } else if receiver.peer_sent_bye() {
            "RIST ingest ended without receiving media (peer sent RTCP BYE)".to_string()
        } else if receiver.peer_disconnected() {
            "RIST ingest ended without receiving media (peer disconnected)".to_string()
        } else if stopped {
            "RIST ingest stopped before receiving media".to_string()
        } else if config.max_bytes == Some(0) || config.max_segments == Some(0) {
            "RIST ingest ended without receiving media (capture limit is zero)".to_string()
        } else {
            "RIST ingest timed out without receiving media".to_string()
        };
        return Err(reason);
    }

    if let Some(mut out) = file {
        out.flush().map_err(|e| format!("Flush RIST TS: {e}"))?;
    }

    let variant = format!(
        "RIST {} ({})",
        rist_cfg.profile.id(),
        rist_cfg.encryption.id()
    );
    Ok(StreamIngestSummary {
        protocol: StreamProtocol::Rist,
        selected_variant: Some(variant),
        output_files: vec![path],
        segments_captured: packets,
        bytes_written,
        aes128_decrypted_segments: 0,
        episodes_split: 1,
    })
}

// ---------------------------------------------------------------------------
// Pure-Rust RTSP (RFC 2326) + Interleaved RTP (RFC 6184 H.264 / RFC 2250 TS)
// ---------------------------------------------------------------------------

fn b64_decode(input: &str) -> Vec<u8> {
    let mut out = Vec::new();
    let mut val = 0u32;
    let mut bits = 0u8;
    for b in input.bytes() {
        let digit = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            _ => continue,
        };
        val = (val << 6) | u32::from(digit);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((val >> bits) & 0xFF) as u8);
        }
    }
    out
}

/// Reassemble RFC 6184 H.264 RTP payloads (Single NAL, STAP-A type 24, and FU-A type 28)
/// into standard Annex-B `00 00 00 01` NAL units.
#[derive(Default)]
pub struct RtpH264Depacketizer {
    fu_buf: Vec<u8>,
    in_fu: bool,
}

impl RtpH264Depacketizer {
    pub fn push_rtp_payload(&mut self, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        if payload.is_empty() {
            return out;
        }
        let nalu_type = payload[0] & 0x1F;
        match nalu_type {
            1..=23 => {
                self.in_fu = false;
                self.fu_buf.clear();
                out.extend_from_slice(&[0, 0, 0, 1]);
                out.extend_from_slice(payload);
            }
            24 => {
                // STAP-A: 1-byte header + repeated (2-byte BE length + NAL unit)
                let mut i = 1usize;
                while i + 2 <= payload.len() {
                    let len = u16::from_be_bytes([payload[i], payload[i + 1]]) as usize;
                    i += 2;
                    if i + len > payload.len() {
                        break;
                    }
                    out.extend_from_slice(&[0, 0, 0, 1]);
                    out.extend_from_slice(&payload[i..i + len]);
                    i += len;
                }
            }
            28 if payload.len() >= 2 => {
                // FU-A fragmentation unit
                let fu_ind = payload[0];
                let fu_hdr = payload[1];
                let start = (fu_hdr & 0x80) != 0;
                let end = (fu_hdr & 0x40) != 0;
                let orig_nal_hdr = (fu_ind & 0xE0) | (fu_hdr & 0x1F);
                if start {
                    self.fu_buf.clear();
                    self.fu_buf.extend_from_slice(&[0, 0, 0, 1, orig_nal_hdr]);
                    self.fu_buf.extend_from_slice(&payload[2..]);
                    self.in_fu = true;
                } else if self.in_fu {
                    self.fu_buf.extend_from_slice(&payload[2..]);
                }
                if end && self.in_fu {
                    out.extend_from_slice(&self.fu_buf);
                    self.fu_buf.clear();
                    self.in_fu = false;
                }
            }
            _ => {}
        }
        out
    }
}

fn read_rtsp_response(stream: &mut TcpStream) -> R<(u16, Vec<(String, String)>, Vec<u8>)> {
    let mut raw = Vec::new();
    let mut byte = [0u8; 1];
    loop {
        let n = stream
            .read(&mut byte)
            .map_err(|e| format!("RTSP header read failed: {e}"))?;
        if n == 0 {
            return Err("RTSP server closed connection".into());
        }
        raw.push(byte[0]);
        if raw.len() >= 4 && &raw[raw.len() - 4..] == b"\r\n\r\n" {
            break;
        }
        if raw.len() > 65_536 {
            return Err("RTSP response header too large".into());
        }
    }
    let text = String::from_utf8_lossy(&raw[..raw.len() - 4]);
    let mut lines = text.lines();
    let status = lines.next().ok_or("Empty RTSP response")?;
    let code = status
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| format!("Invalid RTSP status line: {status}"))?;
    let mut headers = Vec::new();
    let mut content_len = 0usize;
    for l in lines {
        if let Some((k, v)) = l.split_once(':') {
            let key = k.trim().to_owned();
            let val = v.trim().to_owned();
            if key.eq_ignore_ascii_case("content-length") {
                content_len = val.parse().unwrap_or(0);
            }
            headers.push((key, val));
        }
    }
    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        stream
            .read_exact(&mut body)
            .map_err(|e| format!("RTSP body read failed: {e}"))?;
    }
    Ok((code, headers, body))
}

fn ingest_rtsp(
    url: &str,
    config: &StreamIngestConfig,
    stop: &AtomicBool,
) -> R<StreamIngestSummary> {
    let parsed = ParsedUrl::parse(url)?;
    let clean_host = parsed.host.trim_start_matches('[').trim_end_matches(']');
    let addr = (clean_host, parsed.port)
        .to_socket_addrs()
        .map_err(|e| format!("Resolve RTSP {}:{}: {e}", parsed.host, parsed.port))?
        .next()
        .ok_or("RTSP host resolved to no addresses")?;
    let mut stream = TcpStream::connect_timeout(&addr, config.timeout)
        .map_err(|e| format!("Connect RTSP {}:{}: {e}", parsed.host, parsed.port))?;
    let _ = stream.set_read_timeout(Some(config.timeout));
    let _ = stream.set_write_timeout(Some(config.timeout));

    let mut cseq = 1u32;
    let send_req = |s: &mut TcpStream,
                    method: &str,
                    target: &str,
                    extra: &str,
                    seq: &mut u32|
     -> R<(u16, Vec<(String, String)>, Vec<u8>)> {
        let req = format!("{method} {target} RTSP/1.0\r\nCSeq: {seq}\r\n{extra}\r\n");
        *seq += 1;
        s.write_all(req.as_bytes())
            .map_err(|e| format!("RTSP {method} write failed: {e}"))?;
        let resp = read_rtsp_response(s)?;
        if !(200..300).contains(&resp.0) {
            return Err(format!("RTSP {method} rejected with status {}", resp.0));
        }
        Ok(resp)
    };

    let _ = send_req(&mut stream, "OPTIONS", url, "", &mut cseq)?;
    let (_, _, sdp_bytes) = send_req(
        &mut stream,
        "DESCRIBE",
        url,
        "Accept: application/sdp\r\n",
        &mut cseq,
    )?;
    let sdp = String::from_utf8_lossy(&sdp_bytes);

    let mut video_control = url.to_owned();
    let mut is_mp2t = false;
    let mut in_video = false;
    let mut sprop_nalus: Vec<Vec<u8>> = Vec::new();
    for line in sdp.lines().map(str::trim) {
        if line.starts_with("m=video") {
            in_video = true;
            if line.contains(" 33") {
                is_mp2t = true;
            }
        } else if line.starts_with("m=") {
            in_video = false;
        } else if in_video {
            if let Some(ctrl) = line.strip_prefix("a=control:") {
                video_control = if ctrl.starts_with("rtsp://") {
                    ctrl.to_owned()
                } else {
                    format!(
                        "{}/{}",
                        url.trim_end_matches('/'),
                        ctrl.trim_start_matches('/')
                    )
                };
            } else if line.to_ascii_lowercase().contains("mp2t") {
                is_mp2t = true;
            } else if let Some(idx) = line.find("sprop-parameter-sets=") {
                let rest = &line[idx + "sprop-parameter-sets=".len()..];
                let list = rest.split(';').next().unwrap_or("");
                for b64 in list.split(',') {
                    let dec = b64_decode(b64.trim());
                    if !dec.is_empty() {
                        sprop_nalus.push(dec);
                    }
                }
            }
        }
    }

    let (_, setup_hdrs, _) = send_req(
        &mut stream,
        "SETUP",
        &video_control,
        "Transport: RTP/AVP/TCP;unicast;interleaved=0-1\r\n",
        &mut cseq,
    )?;
    let session_id = setup_hdrs
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("session"))
        .map(|(_, v)| v.split(';').next().unwrap_or("").trim().to_owned())
        .unwrap_or_default();
    let sess_hdr = if session_id.is_empty() {
        String::new()
    } else {
        format!("Session: {session_id}\r\n")
    };
    let _ = send_req(
        &mut stream,
        "PLAY",
        url,
        &format!("{sess_hdr}Range: npt=0.000-\r\n"),
        &mut cseq,
    )?;

    validate_safe_directory_root(&config.library_root, "library_root")?;
    let ext = if is_mp2t { "ts" } else { "h264" };
    let path = plan_organized_output(&config.library_root, &config.title, 0, ext);
    let mut file = open_exclusive_new_file(&path, "RTSP capture")?;
    let mut bytes_written = 0u64;
    for nalu in &sprop_nalus {
        file.write_all(&[0, 0, 0, 1])
            .and_then(|_| file.write_all(nalu))
            .map_err(|e| format!("Write SDP parameter set: {e}"))?;
        bytes_written += (4 + nalu.len()) as u64;
    }

    let mut depkt = RtpH264Depacketizer::default();
    let mut packets = 0usize;
    let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));

    while !stop.load(Ordering::Relaxed) {
        if config.max_segments.is_some_and(|m| packets >= m)
            || config
                .max_bytes
                .is_some_and(|m| bytes_written as usize >= m)
        {
            break;
        }
        let mut marker = [0u8; 1];
        match stream.read_exact(&mut marker) {
            Ok(()) => {}
            Err(_) => break,
        }
        if marker[0] != b'$' {
            continue;
        }
        let mut frame_hdr = [0u8; 3];
        if stream.read_exact(&mut frame_hdr).is_err() {
            break;
        }
        let channel = frame_hdr[0];
        let pkt_len = u16::from_be_bytes([frame_hdr[1], frame_hdr[2]]) as usize;
        let mut rtp = vec![0u8; pkt_len];
        if stream.read_exact(&mut rtp).is_err() {
            break;
        }
        if channel != 0 || rtp.len() < 12 {
            continue;
        }
        let csrc_count = (rtp[0] & 0x0F) as usize;
        let has_ext = (rtp[0] & 0x10) != 0;
        let mut off = 12 + csrc_count * 4;
        if has_ext && off + 4 <= rtp.len() {
            let ext_words = u16::from_be_bytes([rtp[off + 2], rtp[off + 3]]) as usize;
            off += 4 + ext_words * 4;
        }
        if off >= rtp.len() {
            continue;
        }
        let payload = &rtp[off..];
        let to_write = if is_mp2t {
            check_mpegts_scrambling(payload)?;
            payload.to_vec()
        } else {
            depkt.push_rtp_payload(payload)
        };
        if !to_write.is_empty() {
            file.write_all(&to_write)
                .map_err(|e| format!("Write RTSP stream payload: {e}"))?;
            bytes_written += to_write.len() as u64;
        }
        packets += 1;
    }

    let _ = send_req(&mut stream, "TEARDOWN", url, &sess_hdr, &mut cseq);
    Ok(StreamIngestSummary {
        protocol: StreamProtocol::Rtsp,
        selected_variant: Some(if is_mp2t { "RTP/MP2T" } else { "RTP/H264" }.into()),
        output_files: vec![path],
        segments_captured: packets,
        bytes_written,
        aes128_decrypted_segments: 0,
        episodes_split: 1,
    })
}

/// Progress snapshot emitted during direct network stream capture.
#[derive(Clone, Debug)]
pub struct StreamProgress {
    pub protocol: StreamProtocol,
    pub segments_captured: usize,
    pub bytes_written: u64,
    pub episodes_split: usize,
    pub note: String,
}

/// Execute a direct network stream capture (`HLS`, `DASH`, `RTSP`, or `MPEG-TS`)
/// and write organized output files into `config.library_root`.
pub fn capture_stream(
    url: &str,
    config: &StreamIngestConfig,
    stop: &AtomicBool,
) -> R<StreamIngestSummary> {
    validate_safe_directory_root(&config.library_root, "library_root")?;
    match StreamProtocol::detect(url)? {
        StreamProtocol::Hls => ingest_hls(url, config, stop),
        StreamProtocol::Dash => ingest_dash(url, config, stop),
        StreamProtocol::Rtsp => ingest_rtsp(url, config, stop),
        StreamProtocol::MpegTsHttp => ingest_mpegts_http(url, config, stop),
        StreamProtocol::MpegTsUdp => ingest_mpegts_udp(url, config, stop),
        StreamProtocol::Rist => ingest_rist(url, config, stop),
        StreamProtocol::IcecastRadio => {
            let radio = capture_radio_stream(
                url,
                &config.library_root,
                &config.title,
                config.max_bytes,
                config.max_segments,
                config.timeout,
                &config.headers,
                stop,
            )?;
            Ok(StreamIngestSummary {
                protocol: StreamProtocol::IcecastRadio,
                selected_variant: Some(radio.station.name),
                output_files: radio.tracks.iter().map(|t| t.path.clone()).collect(),
                segments_captured: radio.tracks.len(),
                bytes_written: radio.total_bytes,
                aes128_decrypted_segments: 0,
                episodes_split: radio.tracks.len(),
            })
        }
        StreamProtocol::PodcastFeed => {
            let pod = capture_podcast_feed(
                url,
                &config.library_root,
                config.max_segments,
                config.timeout,
                &config.headers,
                stop,
            )?;
            Ok(StreamIngestSummary {
                protocol: StreamProtocol::PodcastFeed,
                selected_variant: Some(pod.feed_title),
                output_files: pod.output_files,
                segments_captured: pod.episodes_captured,
                bytes_written: pod.bytes_written,
                aes128_decrypted_segments: 0,
                episodes_split: pod.episodes_captured,
            })
        }
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust Icecast / SHOUTcast Live Radio Capture + Automatic Song Splitting
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RadioStationInfo {
    pub name: String,
    pub genre: Option<String>,
    pub bitrate_kbps: Option<u32>,
    pub content_type: String,
    pub metaint: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RadioTrackReceipt {
    pub index: usize,
    pub artist: Option<String>,
    pub title: String,
    pub raw_stream_title: String,
    pub path: PathBuf,
    pub bytes_written: u64,
}

#[derive(Clone, Debug)]
pub struct RadioCaptureSummary {
    pub station: RadioStationInfo,
    pub tracks: Vec<RadioTrackReceipt>,
    pub total_bytes: u64,
}

fn sanitize_path_component(raw: &str, fallback: &str) -> String {
    let clean: String = raw
        .chars()
        .map(|c| match c {
            '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*' | '\r' | '\n' | '\0' => ' ',
            _ => c,
        })
        .collect();
    let collapsed = clean.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = collapsed.trim_matches('.').trim();
    if trimmed.is_empty() {
        fallback.to_owned()
    } else {
        trimmed.chars().take(120).collect()
    }
}

/// Parse an ICY metadata block (`StreamTitle='Artist - Title';StreamUrl='...';`)
/// returning `(artist, title, raw_stream_title)`.
pub fn parse_icy_stream_title(meta: &[u8]) -> Option<(Option<String>, String, String)> {
    let trimmed = meta
        .iter()
        .copied()
        .take_while(|&b| b != 0)
        .collect::<Vec<u8>>();
    let text = String::from_utf8_lossy(&trimmed);
    let key = "StreamTitle='";
    let start = text.find(key)? + key.len();
    let rest = &text[start..];
    let end = rest.find("';").or_else(|| rest.rfind('\''))?;
    let raw = rest[..end].trim();
    if raw.is_empty() {
        return None;
    }
    if let Some((artist, title)) = raw.split_once(" - ") {
        let a = artist.trim();
        let t = title.trim();
        if !a.is_empty() && !t.is_empty() {
            return Some((Some(a.to_owned()), t.to_owned(), raw.to_owned()));
        }
    }
    Some((None, raw.to_owned(), raw.to_owned()))
}

fn radio_extension_from_content_type(ct: &str) -> &'static str {
    let lower = ct.to_ascii_lowercase();
    if lower.contains("aac") {
        "aac"
    } else if lower.contains("ogg") || lower.contains("opus") {
        "ogg"
    } else if lower.contains("flac") {
        "flac"
    } else {
        "mp3"
    }
}

/// Capture a live Icecast / SHOUTcast internet radio stream, demuxing inline
/// ICY metadata (`icy-metaint`) and automatically splitting each song into its
/// own organized file under `<library_root>/Radio/<Station>/`.
#[allow(clippy::too_many_arguments)]
pub fn capture_radio_stream(
    url: &str,
    library_root: &Path,
    fallback_station: &str,
    max_bytes: Option<usize>,
    max_tracks: Option<usize>,
    timeout: Duration,
    headers: &[(String, String)],
    stop: &AtomicBool,
) -> R<RadioCaptureSummary> {
    validate_safe_directory_root(library_root, "library_root")?;
    let parsed = ParsedUrl::parse(url)?;
    if parsed.scheme == "https" {
        return Err(
            "Streaming ICY radio capture requires an http:// or icy:// endpoint (HTTPS streaming radio uses TLS tunnel)".into(),
        );
    }
    let clean_host = parsed.host.trim_start_matches('[').trim_end_matches(']');
    let addr = (clean_host, parsed.port)
        .to_socket_addrs()
        .map_err(|e| format!("Resolve radio {}:{}: {e}", parsed.host, parsed.port))?
        .next()
        .ok_or_else(|| format!("Radio host {} resolved to no addresses", parsed.host))?;
    let mut stream = TcpStream::connect_timeout(&addr, timeout)
        .map_err(|e| format!("Connect radio {}:{}: {e}", parsed.host, parsed.port))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let mut req = format!(
        "GET {} HTTP/1.0\r\nHost: {}:{}\r\nIcy-MetaData: 1\r\nConnection: close\r\n",
        parsed.path, parsed.host, parsed.port
    );
    for (k, v) in headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("\r\n");
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("Radio request write failed: {e}"))?;

    // Read HTTP or legacy `ICY 200 OK` response header byte-by-byte up to `\r\n\r\n`.
    let mut hdr_buf = Vec::with_capacity(512);
    let mut b = [0u8; 1];
    loop {
        match stream.read_exact(&mut b) {
            Ok(()) => {
                hdr_buf.push(b[0]);
                if hdr_buf.len() >= 4 && &hdr_buf[hdr_buf.len() - 4..] == b"\r\n\r\n" {
                    break;
                }
                if hdr_buf.len() > 32_768 {
                    return Err("Radio response headers exceeded 32 KiB".into());
                }
            }
            Err(e) => return Err(format!("Radio header read failed: {e}")),
        }
    }
    let hdr_text = String::from_utf8_lossy(&hdr_buf[..hdr_buf.len() - 4]);
    let mut lines = hdr_text.lines();
    let status = lines.next().ok_or("Empty radio response header")?;
    let status_ok = status.contains(" 200") || status.starts_with("ICY 200");
    if !status_ok {
        return Err(format!("Radio server rejected request: {status}"));
    }

    let mut station_name = if fallback_station.trim().is_empty() {
        "Internet Radio".to_owned()
    } else {
        fallback_station.trim().to_owned()
    };
    let mut genre = None;
    let mut bitrate_kbps = None;
    let mut content_type = "audio/mpeg".to_owned();
    let mut metaint = 0usize;

    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim();
            match key.as_str() {
                "icy-name" if !val.is_empty() => station_name = val.to_owned(),
                "icy-genre" if !val.is_empty() => genre = Some(val.to_owned()),
                "icy-br" => bitrate_kbps = val.parse::<u32>().ok(),
                "icy-metaint" => metaint = val.parse::<usize>().unwrap_or(0),
                "content-type" if !val.is_empty() => content_type = val.to_owned(),
                _ => {}
            }
        }
    }

    let station = RadioStationInfo {
        name: station_name.clone(),
        genre,
        bitrate_kbps,
        content_type: content_type.clone(),
        metaint,
    };
    let ext = radio_extension_from_content_type(&content_type);
    let station_dir = library_root
        .join("Radio")
        .join(sanitize_path_component(&station_name, "Internet Radio"));
    ensure_safe_output_dir(&station_dir, "radio output directory")?;

    let open_track = |idx: usize,
                      artist: Option<&str>,
                      title: &str,
                      raw_title: &str|
     -> R<(File, RadioTrackReceipt)> {
        let base = match artist {
            Some(a) => format!(
                "{idx:02} - {} - {}",
                sanitize_path_component(a, "Unknown Artist"),
                sanitize_path_component(title, "Track")
            ),
            None => format!(
                "{idx:02} - {}",
                sanitize_path_component(title, "Live Broadcast")
            ),
        };
        let path = station_dir.join(format!("{base}.{ext}"));
        let file = open_exclusive_new_file(&path, "radio track")?;
        Ok((
            file,
            RadioTrackReceipt {
                index: idx,
                artist: artist.map(str::to_owned),
                title: title.to_owned(),
                raw_stream_title: raw_title.to_owned(),
                path,
                bytes_written: 0,
            },
        ))
    };

    let mut tracks: Vec<RadioTrackReceipt> = Vec::new();
    let mut current: Option<(File, RadioTrackReceipt)> = None;
    let mut current_raw_title = String::new();
    let mut total_bytes = 0u64;
    let mut audio_until_meta = metaint;
    let mut buf = [0u8; 4096];

    while !stop.load(Ordering::Relaxed) {
        if max_bytes.is_some_and(|m| total_bytes as usize >= m) {
            break;
        }
        if metaint > 0 && audio_until_meta == 0 {
            let mut len_byte = [0u8; 1];
            match stream.read_exact(&mut len_byte) {
                Ok(()) => {}
                Err(_) => break,
            }
            let meta_len = usize::from(len_byte[0]) * 16;
            if meta_len > 0 {
                let mut meta = vec![0u8; meta_len];
                if stream.read_exact(&mut meta).is_err() {
                    break;
                }
                if let Some((artist, title, raw_title)) = parse_icy_stream_title(&meta) {
                    if raw_title != current_raw_title {
                        if let Some((mut prev_file, prev_rec)) = current.take() {
                            let _ = prev_file.flush();
                            if prev_rec.bytes_written > 0 {
                                tracks.push(prev_rec);
                            } else {
                                let _ = fs::remove_file(&prev_rec.path);
                            }
                        }
                        if max_tracks.is_some_and(|mt| tracks.len() >= mt) {
                            break;
                        }
                        let next_idx = tracks.len() + 1;
                        current =
                            Some(open_track(next_idx, artist.as_deref(), &title, &raw_title)?);
                        current_raw_title = raw_title;
                    }
                }
            }
            audio_until_meta = metaint;
            continue;
        }

        let mut want = buf.len();
        if metaint > 0 {
            want = want.min(audio_until_meta);
        }
        if let Some(limit) = max_bytes {
            want = want.min(limit.saturating_sub(total_bytes as usize));
        }
        if want == 0 {
            break;
        }
        match stream.read(&mut buf[..want]) {
            Ok(0) => break,
            Ok(n) => {
                if current.is_none() {
                    let next_idx = tracks.len() + 1;
                    current = Some(open_track(next_idx, None, &station_name, &station_name)?);
                    current_raw_title = station_name.clone();
                }
                if let Some((ref mut file, ref mut rec)) = current {
                    file.write_all(&buf[..n])
                        .map_err(|e| format!("Write radio track: {e}"))?;
                    rec.bytes_written = rec.bytes_written.saturating_add(n as u64);
                }
                total_bytes = total_bytes.saturating_add(n as u64);
                if metaint > 0 {
                    audio_until_meta = audio_until_meta.saturating_sub(n);
                }
            }
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                break;
            }
            Err(e) => return Err(format!("Radio stream read failed: {e}")),
        }
    }

    if let Some((mut last_file, last_rec)) = current.take() {
        let _ = last_file.flush();
        if last_rec.bytes_written > 0 {
            tracks.push(last_rec);
        } else {
            let _ = fs::remove_file(&last_rec.path);
        }
    }

    if tracks.is_empty() {
        return Err(format!("Radio stream {url} delivered zero audio bytes"));
    }

    Ok(RadioCaptureSummary {
        station,
        tracks,
        total_bytes,
    })
}

// ---------------------------------------------------------------------------
// Pure-Rust Podcast RSS 2.0 / Atom Feed Discovery & Episode Capture
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PodcastEpisode {
    pub title: String,
    pub enclosure_url: String,
    pub mime_type: Option<String>,
    pub length_bytes: Option<u64>,
    pub pub_date: Option<String>,
    pub duration: Option<String>,
    pub description: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PodcastFeed {
    pub title: String,
    pub description: Option<String>,
    pub link: Option<String>,
    pub episodes: Vec<PodcastEpisode>,
}

#[derive(Clone, Debug)]
pub struct PodcastCaptureSummary {
    pub feed_title: String,
    pub episodes_discovered: usize,
    pub episodes_captured: usize,
    pub output_files: Vec<PathBuf>,
    pub bytes_written: u64,
}

fn xml_unescape(raw: &str) -> String {
    let stripped = raw
        .trim()
        .strip_prefix("<![CDATA[")
        .and_then(|s| s.strip_suffix("]]>"))
        .unwrap_or(raw.trim());
    stripped
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&#39;", "'")
}

fn xml_extract_tag_text(xml: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let start_open = xml.find(&open)?;
    let after_name = xml.as_bytes().get(start_open + open.len()).copied()?;
    if !matches!(after_name, b'>' | b' ' | b'\t' | b'\r' | b'\n') {
        return None;
    }
    let gt = xml[start_open..].find('>')? + start_open + 1;
    let end = xml[gt..].find(&close)? + gt;
    Some(xml_unescape(&xml[gt..end]))
}

fn xml_extract_attr(tag_slice: &str, attr: &str) -> Option<String> {
    for quote in ['"', '\''] {
        let needle = format!("{attr}={quote}");
        if let Some(pos) = tag_slice.find(&needle) {
            let start = pos + needle.len();
            if let Some(end) = tag_slice[start..].find(quote) {
                return Some(xml_unescape(&tag_slice[start..start + end]));
            }
        }
    }
    None
}

/// Parse an RSS 2.0 or Atom podcast XML document into structured feed & episode metadata.
pub fn parse_podcast_feed(xml: &str) -> R<PodcastFeed> {
    let is_atom = xml.contains("<feed") && !xml.contains("<channel");
    let block_open = if is_atom { "<entry" } else { "<item" };
    let block_close = if is_atom { "</entry>" } else { "</item>" };

    let header_slice = xml.split(block_open).next().unwrap_or(xml);
    let title = xml_extract_tag_text(header_slice, "title")
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Podcast".to_owned());
    let description = xml_extract_tag_text(header_slice, "description")
        .or_else(|| xml_extract_tag_text(header_slice, "subtitle"));
    let link = xml_extract_tag_text(header_slice, "link");

    let mut episodes = Vec::new();
    let mut cursor = 0usize;
    while let Some(rel) = xml[cursor..].find(block_open) {
        let start = cursor + rel;
        let Some(after) = xml.as_bytes().get(start + block_open.len()).copied() else {
            break;
        };
        if !matches!(after, b'>' | b' ' | b'\t' | b'\r' | b'\n') {
            cursor = start + block_open.len();
            continue;
        }
        let Some(end_rel) = xml[start..].find(block_close) else {
            break;
        };
        let block = &xml[start..start + end_rel + block_close.len()];
        cursor = start + end_rel + block_close.len();

        let ep_title = xml_extract_tag_text(block, "title")
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("Episode {}", episodes.len() + 1));

        // RSS `<enclosure url="..." type="..." length="..."/>` or Atom `<link rel="enclosure" href="..."/>`
        let enclosure = if let Some(enc_pos) = block.find("<enclosure") {
            let end_gt = block[enc_pos..]
                .find('>')
                .map(|n| enc_pos + n + 1)
                .unwrap_or(block.len());
            let tag = &block[enc_pos..end_gt];
            xml_extract_attr(tag, "url").map(|u| {
                (
                    u,
                    xml_extract_attr(tag, "type"),
                    xml_extract_attr(tag, "length").and_then(|l| l.parse::<u64>().ok()),
                )
            })
        } else {
            let mut found = None;
            let mut lpos = 0usize;
            while let Some(rel_l) = block[lpos..].find("<link") {
                let s = lpos + rel_l;
                let e = block[s..]
                    .find('>')
                    .map(|n| s + n + 1)
                    .unwrap_or(block.len());
                let tag = &block[s..e];
                lpos = e;
                if xml_extract_attr(tag, "rel").as_deref() == Some("enclosure") {
                    if let Some(href) = xml_extract_attr(tag, "href") {
                        found = Some((
                            href,
                            xml_extract_attr(tag, "type"),
                            xml_extract_attr(tag, "length").and_then(|l| l.parse::<u64>().ok()),
                        ));
                        break;
                    }
                }
            }
            found
        };

        let Some((enclosure_url, mime_type, length_bytes)) = enclosure else {
            continue;
        };
        let pub_date = xml_extract_tag_text(block, "pubDate")
            .or_else(|| xml_extract_tag_text(block, "published"))
            .or_else(|| xml_extract_tag_text(block, "updated"));
        let duration = xml_extract_tag_text(block, "itunes:duration")
            .or_else(|| xml_extract_tag_text(block, "duration"));
        let ep_desc = xml_extract_tag_text(block, "description")
            .or_else(|| xml_extract_tag_text(block, "summary"));

        episodes.push(PodcastEpisode {
            title: ep_title,
            enclosure_url,
            mime_type,
            length_bytes,
            pub_date,
            duration,
            description: ep_desc,
        });
    }

    if episodes.is_empty() {
        return Err("Podcast feed contains no downloadable audio/video enclosures".into());
    }

    Ok(PodcastFeed {
        title,
        description,
        link,
        episodes,
    })
}

fn podcast_extension(mime: Option<&str>, url: &str) -> &'static str {
    if let Some(m) = mime {
        let lower = m.to_ascii_lowercase();
        if lower.contains("mp4") || lower.contains("m4a") || lower.contains("aac") {
            return "m4a";
        }
        if lower.contains("ogg") || lower.contains("opus") {
            return "ogg";
        }
        if lower.contains("wav") {
            return "wav";
        }
        if lower.contains("flac") {
            return "flac";
        }
    }
    let clean = url.split('?').next().unwrap_or(url).to_ascii_lowercase();
    if clean.ends_with(".m4a") {
        "m4a"
    } else if clean.ends_with(".ogg") || clean.ends_with(".opus") {
        "ogg"
    } else if clean.ends_with(".wav") {
        "wav"
    } else if clean.ends_with(".flac") {
        "flac"
    } else {
        "mp3"
    }
}

/// Discover and download podcast episodes from an RSS/Atom feed into
/// `<library_root>/Podcasts/<Show>/<NN> - <Episode>.<ext>`.
pub fn capture_podcast_feed(
    feed_url: &str,
    library_root: &Path,
    max_episodes: Option<usize>,
    timeout: Duration,
    headers: &[(String, String)],
    stop: &AtomicBool,
) -> R<PodcastCaptureSummary> {
    validate_safe_directory_root(library_root, "library_root")?;
    let xml_bytes = fetch_url(feed_url, headers, timeout)?;
    let xml_text = String::from_utf8_lossy(&xml_bytes);
    let feed = parse_podcast_feed(&xml_text)?;

    let show_dir = library_root
        .join("Podcasts")
        .join(sanitize_path_component(&feed.title, "Podcast"));
    ensure_safe_output_dir(&show_dir, "podcast output directory")?;

    let limit = max_episodes.unwrap_or(feed.episodes.len());
    let mut output_files = Vec::new();
    let mut bytes_written = 0u64;

    for (idx, ep) in feed.episodes.iter().take(limit).enumerate() {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        let ep_url = resolve_url(feed_url, &ep.enclosure_url)?;
        let ext = podcast_extension(ep.mime_type.as_deref(), &ep_url);
        let file_name = format!(
            "{:02} - {}.{}",
            idx + 1,
            sanitize_path_component(&ep.title, "Episode"),
            ext
        );
        let out_path = show_dir.join(file_name);
        validate_safe_new_output_path(&out_path, "podcast episode")?;
        let data = fetch_url(&ep_url, headers, timeout)?;
        write_bytes_exclusive(&out_path, &data, "podcast episode")?;
        bytes_written = bytes_written.saturating_add(data.len() as u64);
        output_files.push(out_path);
    }

    Ok(PodcastCaptureSummary {
        feed_title: feed.title,
        episodes_discovered: feed.episodes.len(),
        episodes_captured: output_files.len(),
        output_files,
        bytes_written,
    })
}

// ---------------------------------------------------------------------------
// Pure-Rust Scheduled Recording Engine (One-Shot, Daily, Weekly + Persistence)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScheduleRecurrence {
    Once,
    Daily,
    Weekly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScheduleStatus {
    Pending,
    Running,
    Completed,
    Cancelled,
    Failed,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ScheduleEntry {
    pub id: String,
    pub name: String,
    pub url: String,
    pub library_root: PathBuf,
    pub start_epoch_secs: u64,
    pub duration_secs: u64,
    pub recurrence: ScheduleRecurrence,
    pub status: ScheduleStatus,
    pub last_run_epoch_secs: Option<u64>,
    pub output_files: Vec<PathBuf>,
    pub last_error: Option<String>,
}

#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct RecordingSchedule {
    pub entries: Vec<ScheduleEntry>,
}

impl RecordingSchedule {
    pub fn load(path: &Path) -> R<Self> {
        match fs::read_to_string(path) {
            Ok(text) => serde_json::from_str(&text)
                .map_err(|e| format!("Parse schedule {}: {e}", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(format!("Read schedule {}: {e}", path.display())),
        }
    }

    pub fn save(&self, path: &Path) -> R<()> {
        let text = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        write_json_state_atomic(path, &text, "stream state")
    }

    /// Add a scheduled recording entry after validating duration, URL, and
    /// checking overlapping time-window conflicts against pending schedules.
    pub fn add(&mut self, entry: ScheduleEntry, reject_conflicts: bool) -> R<()> {
        if entry.id.trim().is_empty() {
            return Err("Scheduled recording id cannot be empty".into());
        }
        if entry.url.trim().is_empty() {
            return Err("Scheduled recording url cannot be empty".into());
        }
        if entry.duration_secs == 0 {
            return Err("Scheduled recording duration_secs must be positive".into());
        }
        if self.entries.iter().any(|e| e.id == entry.id) {
            return Err(format!(
                "Scheduled recording id {:?} already exists",
                entry.id
            ));
        }
        let new_end = entry.start_epoch_secs.saturating_add(entry.duration_secs);
        if reject_conflicts {
            for existing in &self.entries {
                if existing.status != ScheduleStatus::Pending {
                    continue;
                }
                let ex_end = existing
                    .start_epoch_secs
                    .saturating_add(existing.duration_secs);
                let overlaps =
                    entry.start_epoch_secs < ex_end && existing.start_epoch_secs < new_end;
                if overlaps && existing.url == entry.url {
                    return Err(format!(
                        "Schedule {:?} overlaps existing schedule {:?} on {}",
                        entry.id, existing.id, entry.url
                    ));
                }
            }
        }
        self.entries.push(entry);
        Ok(())
    }

    pub fn cancel(&mut self, id: &str) -> bool {
        if let Some(entry) = self.entries.iter_mut().find(|e| e.id == id) {
            entry.status = ScheduleStatus::Cancelled;
            true
        } else {
            false
        }
    }

    pub fn due_entries(&self, now_epoch_secs: u64) -> Vec<&ScheduleEntry> {
        self.entries
            .iter()
            .filter(|e| e.status == ScheduleStatus::Pending && e.start_epoch_secs <= now_epoch_secs)
            .collect()
    }

    /// Execute every due pending schedule entry with a bounded wall-clock stop
    /// timer (`duration_secs`), updating status, output files, and recurring
    /// next-run timestamps (`Daily`: +86400s, `Weekly`: +604800s).
    pub fn execute_due(
        &mut self,
        now_epoch_secs: u64,
        timeout: Duration,
    ) -> Vec<(String, R<Vec<PathBuf>>)> {
        let mut results = Vec::new();
        for entry in &mut self.entries {
            if entry.status != ScheduleStatus::Pending || entry.start_epoch_secs > now_epoch_secs {
                continue;
            }
            entry.status = ScheduleStatus::Running;
            let stop = std::sync::Arc::new(AtomicBool::new(false));
            let stop_timer = stop.clone();
            let dur = Duration::from_secs(entry.duration_secs.max(1));
            let _timer = std::thread::spawn(move || {
                std::thread::sleep(dur);
                stop_timer.store(true, Ordering::Relaxed);
            });

            let mut cfg = StreamIngestConfig::new(entry.library_root.clone(), entry.name.clone());
            cfg.timeout = timeout;
            let outcome = capture_stream(&entry.url, &cfg, &stop);
            stop.store(true, Ordering::Relaxed);
            entry.last_run_epoch_secs = Some(now_epoch_secs);

            match outcome {
                Ok(summary) => {
                    entry.output_files = summary.output_files.clone();
                    entry.last_error = None;
                    match entry.recurrence {
                        ScheduleRecurrence::Once => {
                            entry.status = ScheduleStatus::Completed;
                        }
                        ScheduleRecurrence::Daily => {
                            entry.start_epoch_secs = entry.start_epoch_secs.saturating_add(86_400);
                            entry.status = ScheduleStatus::Pending;
                        }
                        ScheduleRecurrence::Weekly => {
                            entry.start_epoch_secs = entry.start_epoch_secs.saturating_add(604_800);
                            entry.status = ScheduleStatus::Pending;
                        }
                    }
                    results.push((entry.id.clone(), Ok(summary.output_files)));
                }
                Err(err) => {
                    entry.last_error = Some(err.clone());
                    entry.status = ScheduleStatus::Failed;
                    results.push((entry.id.clone(), Err(err)));
                }
            }
        }
        results
    }

    /// Recover any entries left in `Running` by an interrupted process so the
    /// scheduler resumes them cleanly on restart.
    pub fn recover_stale_running(&mut self) -> usize {
        let mut recovered = 0usize;
        for entry in &mut self.entries {
            if entry.status == ScheduleStatus::Running {
                entry.status = ScheduleStatus::Pending;
                recovered += 1;
            }
        }
        recovered
    }

    /// Load, execute every due pending schedule entry with persisted `Running`
    /// transitions and atomic disk commit, and return per-entry outcomes.
    pub fn execute_due_persisted(
        path: &Path,
        now_epoch_secs: u64,
        timeout: Duration,
        stop_signal: &AtomicBool,
    ) -> R<Vec<(String, R<Vec<PathBuf>>)>> {
        let mut sched = Self::load(path)?;
        let due_ids: Vec<String> = sched
            .entries
            .iter()
            .filter(|e| e.status == ScheduleStatus::Pending && e.start_epoch_secs <= now_epoch_secs)
            .map(|e| e.id.clone())
            .collect();
        if due_ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut results = Vec::new();
        for id in due_ids {
            if stop_signal.load(Ordering::Relaxed) {
                break;
            }
            let (url, lib_root, name, dur_secs, recurrence) = {
                let Some(entry) = sched.entries.iter_mut().find(|e| e.id == id) else {
                    continue;
                };
                entry.status = ScheduleStatus::Running;
                (
                    entry.url.clone(),
                    entry.library_root.clone(),
                    entry.name.clone(),
                    entry.duration_secs.max(1),
                    entry.recurrence,
                )
            };
            let _ = sched.save(path);

            let job_stop = std::sync::Arc::new(AtomicBool::new(false));
            let timer_stop = job_stop.clone();
            let dur = Duration::from_secs(dur_secs);
            let _timer = std::thread::spawn(move || {
                let deadline = Instant::now() + dur;
                while Instant::now() < deadline && !timer_stop.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(50));
                }
                timer_stop.store(true, Ordering::Relaxed);
            });

            let mut cfg = StreamIngestConfig::new(lib_root, name);
            cfg.timeout = timeout;
            let outcome = capture_stream(&url, &cfg, &job_stop);
            job_stop.store(true, Ordering::Relaxed);

            // Reload latest schedule from disk before committing so concurrent
            // adds/cancels performed while capturing are preserved.
            let mut latest = Self::load(path).unwrap_or(sched);
            if let Some(entry) = latest.entries.iter_mut().find(|e| e.id == id) {
                entry.last_run_epoch_secs = Some(now_epoch_secs);
                match outcome {
                    Ok(summary) => {
                        entry.output_files = summary.output_files.clone();
                        entry.last_error = None;
                        if entry.status != ScheduleStatus::Cancelled {
                            match recurrence {
                                ScheduleRecurrence::Once => {
                                    entry.status = ScheduleStatus::Completed;
                                }
                                ScheduleRecurrence::Daily => {
                                    entry.start_epoch_secs =
                                        entry.start_epoch_secs.saturating_add(86_400);
                                    entry.status = ScheduleStatus::Pending;
                                }
                                ScheduleRecurrence::Weekly => {
                                    entry.start_epoch_secs =
                                        entry.start_epoch_secs.saturating_add(604_800);
                                    entry.status = ScheduleStatus::Pending;
                                }
                            }
                        }
                        results.push((id, Ok(summary.output_files)));
                    }
                    Err(err) => {
                        entry.last_error = Some(err.clone());
                        if entry.status != ScheduleStatus::Cancelled {
                            entry.status = ScheduleStatus::Failed;
                        }
                        results.push((id, Err(err)));
                    }
                }
            }
            let _ = latest.save(path);
            sched = latest;
        }
        Ok(results)
    }
}

/// Current wall-clock UNIX epoch time in seconds.
pub fn now_epoch_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Canonical persisted paths inside the product data directory.
pub fn default_schedule_path(data_dir: &Path) -> PathBuf {
    data_dir.join("stream_schedules.json")
}
// The scheduler and station manager historically used the same filenames
// for different schemas. Keep an existing scheduler store in place and
// isolate new stores so neither writer can overwrite the other's data.
fn store_path(dir: &Path, shared: &str, field: &str, separate: &str, scheduler: bool) -> PathBuf {
    let path = dir.join(shared);
    let dedicated = dir.join(separate);
    if dedicated.exists() {
        return dedicated;
    }
    let scheduled = fs::File::open(&path)
        .ok()
        .and_then(|file| {
            serde_json::from_reader::<_, serde_json::Value>(std::io::BufReader::new(file)).ok()
        })
        .is_some_and(|doc| doc[field].is_array());
    if scheduled == scheduler {
        path
    } else {
        dedicated
    }
}

pub fn default_catalog_path(data_dir: &Path) -> PathBuf {
    store_path(
        data_dir,
        "radio_catalog.json",
        "stations",
        "scheduled_stations.json",
        true,
    )
}
pub fn default_wishlist_path(data_dir: &Path) -> PathBuf {
    data_dir.join("capture_wishlist.json")
}
pub fn default_subscriptions_path(data_dir: &Path) -> PathBuf {
    store_path(
        data_dir,
        "podcast_subscriptions.json",
        "subscriptions",
        "scheduled_podcasts.json",
        true,
    )
}

/// Bounded expiring cross-process lease guard for `stream_schedules.json` (R21).
struct ScheduleLeaseGuard {
    lock_path: PathBuf,
}

impl ScheduleLeaseGuard {
    fn try_acquire(data_dir: &Path, ttl_secs: u64) -> Option<Self> {
        let _ = fs::create_dir_all(data_dir);
        let lock_path = data_dir.join("stream_schedules.lock");
        let now = now_epoch_secs();
        let lease_body = serde_json::json!({
            "pid": std::process::id(),
            "acquired_epoch_secs": now,
            "expires_epoch_secs": now.saturating_add(ttl_secs.max(10)),
        })
        .to_string();

        for _ in 0..2 {
            match fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&lock_path)
            {
                Ok(mut f) => {
                    let _ = f.write_all(lease_body.as_bytes());
                    return Some(Self { lock_path });
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    let expired = fs::read_to_string(&lock_path)
                        .ok()
                        .and_then(|txt| serde_json::from_str::<serde_json::Value>(&txt).ok())
                        .and_then(|v| v["expires_epoch_secs"].as_u64())
                        .is_none_or(|exp| now >= exp);
                    if expired {
                        let _ = fs::remove_file(&lock_path);
                        continue;
                    }
                    return None;
                }
                Err(_) => return None,
            }
        }
        None
    }
}

impl Drop for ScheduleLeaseGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.lock_path);
    }
}

/// Live status snapshot of the background [`StreamSchedulerWorker`].
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct SchedulerStatus {
    pub running: bool,
    pub pending_count: usize,
    pub completed_count: usize,
    pub failed_count: usize,
    pub last_tick_epoch_secs: u64,
    pub last_note: String,
}

/// Production background worker executing persisted [`RecordingSchedule`] entries
/// and recurring [`PodcastSubscriptions`] across GUI, `--serve`, and CLI daemon modes.
pub struct StreamSchedulerWorker {
    stop: std::sync::Arc<AtomicBool>,
    wake: std::sync::Arc<(std::sync::Mutex<u64>, std::sync::Condvar)>,
    status: std::sync::Arc<std::sync::Mutex<SchedulerStatus>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl StreamSchedulerWorker {
    pub fn start(data_dir: PathBuf, poll_interval: Duration) -> Self {
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let wake = std::sync::Arc::new((std::sync::Mutex::new(0u64), std::sync::Condvar::new()));
        let status = std::sync::Arc::new(std::sync::Mutex::new(SchedulerStatus {
            running: true,
            last_note: "Scheduler active".into(),
            ..SchedulerStatus::default()
        }));

        let stop_bg = stop.clone();
        let wake_bg = wake.clone();
        let status_bg = status.clone();
        let interval = poll_interval.max(Duration::from_millis(50));

        let handle = std::thread::Builder::new()
            .name("stream-scheduler".into())
            .spawn(move || {
                let sched_path = default_schedule_path(&data_dir);
                let subs_path = default_subscriptions_path(&data_dir);
                let wishlist_path = default_wishlist_path(&data_dir);
                if let Some(_lease) = ScheduleLeaseGuard::try_acquire(&data_dir, 60) {
                    if let Ok(mut s) = RecordingSchedule::load(&sched_path) {
                        if s.recover_stale_running() > 0 {
                            let _ = s.save(&sched_path);
                        }
                    }
                }
                let mut seen_seq = 0u64;
                while !stop_bg.load(Ordering::Relaxed) {
                    let now = now_epoch_secs();
                    let mut note = String::from("Idle");
                    if let Some(_lease) = ScheduleLeaseGuard::try_acquire(&data_dir, 300) {
                        if let Ok(outcomes) = RecordingSchedule::execute_due_persisted(
                            &sched_path,
                            now,
                            Duration::from_secs(15),
                            &stop_bg,
                        ) {
                            if !outcomes.is_empty() {
                                let ok_n = outcomes.iter().filter(|(_, r)| r.is_ok()).count();
                                let err_n = outcomes.len().saturating_sub(ok_n);
                                note = format!(
                                    "Executed {} scheduled capture(s) ({ok_n} ok, {err_n} failed)",
                                    outcomes.len()
                                );
                            }
                        }
                        if !stop_bg.load(Ordering::Relaxed) && subs_path.is_file() {
                            if let Ok(mut subs) = PodcastSubscriptions::load(&subs_path) {
                                let synced = subs.sync_due(
                                    now,
                                    Duration::from_secs(15),
                                    &stop_bg,
                                    Some(&wishlist_path),
                                );
                                if !synced.is_empty() {
                                    let _ = subs.save(&subs_path);
                                }
                            }
                        }
                    }

                    let (pending_count, completed_count, failed_count) =
                        RecordingSchedule::load(&sched_path)
                            .map(|s| {
                                let p = s
                                    .entries
                                    .iter()
                                    .filter(|e| e.status == ScheduleStatus::Pending)
                                    .count();
                                let c = s
                                    .entries
                                    .iter()
                                    .filter(|e| e.status == ScheduleStatus::Completed)
                                    .count();
                                let f = s
                                    .entries
                                    .iter()
                                    .filter(|e| e.status == ScheduleStatus::Failed)
                                    .count();
                                (p, c, f)
                            })
                            .unwrap_or((0, 0, 0));

                    if let Ok(mut st) = status_bg.lock() {
                        st.running = true;
                        st.pending_count = pending_count;
                        st.completed_count = completed_count;
                        st.failed_count = failed_count;
                        st.last_tick_epoch_secs = now;
                        if note != "Idle" || st.last_note.is_empty() {
                            st.last_note = note;
                        }
                    }

                    if stop_bg.load(Ordering::Relaxed) {
                        break;
                    }
                    let (lock, cvar) = &*wake_bg;
                    if let Ok(mut guard) = lock.lock() {
                        if *guard == seen_seq {
                            let (g, _) = cvar
                                .wait_timeout(guard, interval)
                                .unwrap_or_else(|e| e.into_inner());
                            guard = g;
                        }
                        seen_seq = *guard;
                    }
                }
                if let Ok(mut st) = status_bg.lock() {
                    st.running = false;
                }
            })
            .ok();

        Self {
            stop,
            wake,
            status,
            handle,
        }
    }

    /// Wake the background scheduler immediately to process newly added or due entries.
    pub fn trigger_now(&self) {
        let (lock, cvar) = &*self.wake;
        if let Ok(mut seq) = lock.lock() {
            *seq = seq.wrapping_add(1);
            cvar.notify_all();
        }
    }

    pub fn status(&self) -> SchedulerStatus {
        self.status.lock().map(|s| s.clone()).unwrap_or_default()
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self.trigger_now();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for StreamSchedulerWorker {
    fn drop(&mut self) {
        self.stop();
    }
}

// ---------------------------------------------------------------------------
// Radio Station Catalog, Capture Wishlist & Podcast Subscriptions
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RadioStation {
    pub id: String,
    pub name: String,
    pub stream_url: String,
    pub genre: String,
    pub bitrate_kbps: u32,
    pub format: String,
    pub country: String,
    pub favorite: bool,
}

#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct RadioCatalog {
    pub stations: Vec<RadioStation>,
}

impl RadioCatalog {
    /// Curated open-access live internet radio stations across genres and bitrates.
    pub fn builtin_stations() -> Vec<RadioStation> {
        vec![
            RadioStation {
                id: "somafm-groove-salad".into(),
                name: "SomaFM Groove Salad".into(),
                stream_url: "https://ice1.somafm.com/groovesalad-256-mp3".into(),
                genre: "Ambient / Chillout".into(),
                bitrate_kbps: 256,
                format: "mp3".into(),
                country: "US".into(),
                favorite: true,
            },
            RadioStation {
                id: "somafm-drone-zone".into(),
                name: "SomaFM Drone Zone".into(),
                stream_url: "https://ice1.somafm.com/dronezone-256-mp3".into(),
                genre: "Ambient".into(),
                bitrate_kbps: 256,
                format: "mp3".into(),
                country: "US".into(),
                favorite: false,
            },
            RadioStation {
                id: "somafm-defcon".into(),
                name: "SomaFM DEF CON Radio".into(),
                stream_url: "https://ice1.somafm.com/defcon-256-mp3".into(),
                genre: "Electronic".into(),
                bitrate_kbps: 256,
                format: "mp3".into(),
                country: "US".into(),
                favorite: false,
            },
            RadioStation {
                id: "radio-paradise-main".into(),
                name: "Radio Paradise Main Mix".into(),
                stream_url: "https://stream.radioparadise.com/aac-320".into(),
                genre: "Eclectic Rock".into(),
                bitrate_kbps: 320,
                format: "aac".into(),
                country: "US".into(),
                favorite: true,
            },
            RadioStation {
                id: "kexp-seattle".into(),
                name: "KEXP 90.3 FM Seattle".into(),
                stream_url: "https://kexp-mp3-128.streamguys1.com/kexp128.mp3".into(),
                genre: "Indie / Alternative".into(),
                bitrate_kbps: 128,
                format: "mp3".into(),
                country: "US".into(),
                favorite: false,
            },
            RadioStation {
                id: "wqxr-classical".into(),
                name: "WQXR Classical New York".into(),
                stream_url: "https://stream.wqxr.org/wqxr".into(),
                genre: "Classical".into(),
                bitrate_kbps: 128,
                format: "mp3".into(),
                country: "US".into(),
                favorite: false,
            },
            RadioStation {
                id: "wbgo-jazz".into(),
                name: "WBGO Jazz 88.3 FM".into(),
                stream_url: "https://wbgo.streamguys1.com/wbgo128".into(),
                genre: "Jazz".into(),
                bitrate_kbps: 128,
                format: "mp3".into(),
                country: "US".into(),
                favorite: false,
            },
            RadioStation {
                id: "npr-program".into(),
                name: "NPR Live Program Stream".into(),
                stream_url: "https://npr-ice.streamguys1.com/live.mp3".into(),
                genre: "News / Talk".into(),
                bitrate_kbps: 128,
                format: "mp3".into(),
                country: "US".into(),
                favorite: false,
            },
        ]
    }

    pub fn load_or_default(path: &Path) -> R<Self> {
        match fs::read_to_string(path) {
            Ok(text) => serde_json::from_str(&text)
                .map_err(|e| format!("Parse radio catalog {}: {e}", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self {
                stations: Self::builtin_stations(),
            }),
            Err(e) => Err(format!("Read radio catalog {}: {e}", path.display())),
        }
    }

    pub fn save(&self, path: &Path) -> R<()> {
        let text = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        write_json_state_atomic(path, &text, "stream state")
    }

    pub fn add_station(&mut self, station: RadioStation) -> R<()> {
        if station.id.trim().is_empty() || station.stream_url.trim().is_empty() {
            return Err("Radio station id and stream_url are required".into());
        }
        if let Some(existing) = self.stations.iter_mut().find(|s| s.id == station.id) {
            *existing = station;
        } else {
            self.stations.push(station);
        }
        Ok(())
    }

    pub fn toggle_favorite(&mut self, id: &str) -> bool {
        if let Some(s) = self.stations.iter_mut().find(|s| s.id == id) {
            s.favorite = !s.favorite;
            true
        } else {
            false
        }
    }

    pub fn search(
        &self,
        query: &str,
        genre: Option<&str>,
        min_bitrate_kbps: u32,
    ) -> Vec<&RadioStation> {
        let q = query.trim().to_ascii_lowercase();
        let g = genre.map(|s| s.trim().to_ascii_lowercase());
        self.stations
            .iter()
            .filter(|s| s.bitrate_kbps >= min_bitrate_kbps)
            .filter(|s| {
                if let Some(ref gq) = g {
                    if !gq.is_empty() && !s.genre.to_ascii_lowercase().contains(gq) {
                        return false;
                    }
                }
                if q.is_empty() {
                    true
                } else {
                    s.name.to_ascii_lowercase().contains(&q)
                        || s.genre.to_ascii_lowercase().contains(&q)
                        || s.country.to_ascii_lowercase().contains(&q)
                        || s.stream_url.to_ascii_lowercase().contains(&q)
                }
            })
            .collect()
    }

    /// Extract live stream URLs from `.pls` (`File1=...`) or `.m3u` playlist text.
    pub fn parse_playlist_urls(text: &str) -> Vec<String> {
        let mut urls = Vec::new();
        for raw in text.lines() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') || line.starts_with('[') {
                continue;
            }
            let candidate = if let Some((k, v)) = line.split_once('=') {
                if k.trim().to_ascii_lowercase().starts_with("file") {
                    v.trim()
                } else {
                    continue;
                }
            } else {
                line
            };
            let lower = candidate.to_ascii_lowercase();
            if lower.starts_with("http://")
                || lower.starts_with("https://")
                || lower.starts_with("icy://")
                || lower.starts_with("rtsp://")
            {
                urls.push(candidate.to_owned());
            }
        }
        urls
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WishlistStatus {
    Pending,
    Fulfilled,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct WishlistItem {
    pub id: String,
    pub artist: String,
    pub title: String,
    pub genre: String,
    pub min_bitrate_kbps: u32,
    pub status: WishlistStatus,
    pub matched_path: Option<PathBuf>,
    pub matched_epoch_secs: Option<u64>,
}

#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct CaptureWishlist {
    pub items: Vec<WishlistItem>,
}

impl CaptureWishlist {
    pub fn load(path: &Path) -> R<Self> {
        match fs::read_to_string(path) {
            Ok(text) => serde_json::from_str(&text)
                .map_err(|e| format!("Parse wishlist {}: {e}", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(format!("Read wishlist {}: {e}", path.display())),
        }
    }

    pub fn save(&self, path: &Path) -> R<()> {
        let text = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        write_json_state_atomic(path, &text, "stream state")
    }

    pub fn add(&mut self, item: WishlistItem) -> R<()> {
        if item.id.trim().is_empty() {
            return Err("Wishlist item id cannot be empty".into());
        }
        if item.artist.trim().is_empty() && item.title.trim().is_empty() {
            return Err("Wishlist item requires an artist or title".into());
        }
        if self.items.iter().any(|x| x.id == item.id) {
            return Err(format!("Wishlist item {:?} already exists", item.id));
        }
        self.items.push(item);
        Ok(())
    }

    pub fn remove(&mut self, id: &str) -> bool {
        let before = self.items.len();
        self.items.retain(|x| x.id != id);
        self.items.len() < before
    }

    /// Match a captured radio track or podcast episode against pending wishlist
    /// entries, marking matching items `Fulfilled` with the saved output path.
    pub fn match_and_fulfill(
        &mut self,
        artist: Option<&str>,
        title: &str,
        bitrate_kbps: u32,
        saved_path: &Path,
        now_secs: u64,
    ) -> Vec<String> {
        let a_low = artist.unwrap_or("").trim().to_ascii_lowercase();
        let t_low = title.trim().to_ascii_lowercase();
        let combined = format!("{a_low} {t_low}");
        let mut matched_ids = Vec::new();
        for item in &mut self.items {
            if item.status != WishlistStatus::Pending {
                continue;
            }
            if bitrate_kbps > 0 && item.min_bitrate_kbps > bitrate_kbps {
                continue;
            }
            let want_artist = item.artist.trim().to_ascii_lowercase();
            let want_title = item.title.trim().to_ascii_lowercase();
            let artist_ok = want_artist.is_empty()
                || a_low.contains(&want_artist)
                || combined.contains(&want_artist);
            let title_ok = want_title.is_empty()
                || t_low.contains(&want_title)
                || combined.contains(&want_title);
            if artist_ok && title_ok {
                item.status = WishlistStatus::Fulfilled;
                item.matched_path = Some(saved_path.to_path_buf());
                item.matched_epoch_secs = Some(now_secs);
                matched_ids.push(item.id.clone());
            }
        }
        matched_ids
    }
}

/// Apply all tracks captured by [`capture_radio_stream`] against the persisted
/// capture wishlist and save any fulfilled matches.
pub fn match_radio_summary_against_wishlist(
    wishlist_path: &Path,
    summary: &RadioCaptureSummary,
) -> R<Vec<String>> {
    let mut wl = CaptureWishlist::load(wishlist_path)?;
    let now = now_epoch_secs();
    let bitrate = summary.station.bitrate_kbps.unwrap_or(0);
    let mut fulfilled = Vec::new();
    for track in &summary.tracks {
        fulfilled.extend(wl.match_and_fulfill(
            track.artist.as_deref(),
            &track.title,
            bitrate,
            &track.path,
            now,
        ));
    }
    if !fulfilled.is_empty() {
        wl.save(wishlist_path)?;
    }
    Ok(fulfilled)
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PodcastSubscription {
    pub id: String,
    pub title: String,
    pub feed_url: String,
    pub library_root: PathBuf,
    pub auto_download: bool,
    pub max_episodes_per_sync: usize,
    pub sync_interval_secs: u64,
    pub seen_enclosures: Vec<String>,
    pub last_sync_epoch_secs: Option<u64>,
}

#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct PodcastSubscriptions {
    pub subscriptions: Vec<PodcastSubscription>,
}

impl PodcastSubscriptions {
    pub fn load(path: &Path) -> R<Self> {
        match fs::read_to_string(path) {
            Ok(text) => serde_json::from_str(&text)
                .map_err(|e| format!("Parse podcast subscriptions {}: {e}", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(format!(
                "Read podcast subscriptions {}: {e}",
                path.display()
            )),
        }
    }

    pub fn save(&self, path: &Path) -> R<()> {
        let text = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        write_json_state_atomic(path, &text, "stream state")
    }

    pub fn subscribe(&mut self, sub: PodcastSubscription) -> R<()> {
        if sub.id.trim().is_empty() || sub.feed_url.trim().is_empty() {
            return Err("Podcast subscription id and feed_url are required".into());
        }
        if self.subscriptions.iter().any(|s| s.id == sub.id) {
            return Err(format!("Podcast subscription {:?} already exists", sub.id));
        }
        self.subscriptions.push(sub);
        Ok(())
    }

    pub fn unsubscribe(&mut self, id: &str) -> bool {
        let before = self.subscriptions.len();
        self.subscriptions.retain(|s| s.id != id);
        self.subscriptions.len() < before
    }

    /// Incrementally sync one subscription, downloading only unseen enclosure URLs.
    pub fn sync_one(
        &mut self,
        id: &str,
        now_secs: u64,
        timeout: Duration,
        stop: &AtomicBool,
        wishlist_path: Option<&Path>,
    ) -> R<PodcastCaptureSummary> {
        let sub = self
            .subscriptions
            .iter_mut()
            .find(|s| s.id == id)
            .ok_or_else(|| format!("Unknown podcast subscription {id:?}"))?;
        validate_safe_directory_root(&sub.library_root, "library_root")?;
        let xml_bytes = fetch_url(&sub.feed_url, &[], timeout)?;
        let feed = parse_podcast_feed(&String::from_utf8_lossy(&xml_bytes))?;
        let show_dir = sub
            .library_root
            .join("Podcasts")
            .join(sanitize_path_component(&feed.title, "Podcast"));
        ensure_safe_output_dir(&show_dir, "podcast output directory")?;

        let limit = sub.max_episodes_per_sync.max(1);
        let mut output_files = Vec::new();
        let mut bytes_written = 0u64;
        let mut captured_titles = Vec::new();
        for (idx, ep) in feed.episodes.iter().enumerate() {
            if stop.load(Ordering::Relaxed) || output_files.len() >= limit {
                break;
            }
            let ep_url = resolve_url(&sub.feed_url, &ep.enclosure_url)?;
            if sub.seen_enclosures.iter().any(|u| u == &ep_url) {
                continue;
            }
            let ext = podcast_extension(ep.mime_type.as_deref(), &ep_url);
            let file_name = format!(
                "{:02} - {}.{}",
                idx + 1,
                sanitize_path_component(&ep.title, "Episode"),
                ext
            );
            let out_path = show_dir.join(file_name);
            validate_safe_new_output_path(&out_path, "podcast episode")?;
            let data = fetch_url(&ep_url, &[], timeout)?;
            write_bytes_exclusive(&out_path, &data, "podcast episode")?;
            bytes_written = bytes_written.saturating_add(data.len() as u64);
            sub.seen_enclosures.push(ep_url);
            captured_titles.push((ep.title.clone(), out_path.clone()));
            output_files.push(out_path);
        }
        sub.last_sync_epoch_secs = Some(now_secs);
        if let Some(wl_path) = wishlist_path {
            if !captured_titles.is_empty() {
                if let Ok(mut wl) = CaptureWishlist::load(wl_path) {
                    let mut any = false;
                    for (title, path) in &captured_titles {
                        if !wl
                            .match_and_fulfill(Some(&feed.title), title, 0, path, now_secs)
                            .is_empty()
                        {
                            any = true;
                        }
                    }
                    if any {
                        let _ = wl.save(wl_path);
                    }
                }
            }
        }
        Ok(PodcastCaptureSummary {
            feed_title: feed.title,
            episodes_discovered: feed.episodes.len(),
            episodes_captured: output_files.len(),
            output_files,
            bytes_written,
        })
    }

    /// Sync every auto-download subscription whose `sync_interval_secs` has elapsed.
    pub fn sync_due(
        &mut self,
        now_secs: u64,
        timeout: Duration,
        stop: &AtomicBool,
        wishlist_path: Option<&Path>,
    ) -> Vec<(String, R<PodcastCaptureSummary>)> {
        let due_ids: Vec<String> = self
            .subscriptions
            .iter()
            .filter(|s| {
                s.auto_download
                    && s.last_sync_epoch_secs.is_none_or(|last| {
                        now_secs.saturating_sub(last) >= s.sync_interval_secs.max(60)
                    })
            })
            .map(|s| s.id.clone())
            .collect();
        let mut results = Vec::new();
        for id in due_ids {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            let r = self.sync_one(&id, now_secs, timeout, stop, wishlist_path);
            results.push((id, r));
        }
        results
    }
}

/// Execute a direct network stream capture while reporting protocol & completion
/// progress to the desktop GUI or headless caller.
pub fn capture_stream_with_progress(
    url: &str,
    config: &StreamIngestConfig,
    stop: &AtomicBool,
    mut on_progress: impl FnMut(&StreamProgress),
) -> R<StreamIngestSummary> {
    let protocol = StreamProtocol::detect(url)?;
    on_progress(&StreamProgress {
        protocol,
        segments_captured: 0,
        bytes_written: 0,
        episodes_split: 0,
        note: format!("Connecting ({})…", protocol.label()),
    });
    let summary = capture_stream(url, config, stop)?;
    on_progress(&StreamProgress {
        protocol: summary.protocol,
        segments_captured: summary.segments_captured,
        bytes_written: summary.bytes_written,
        episodes_split: summary.episodes_split,
        note: format!(
            "Captured {} segment(s), {:.2} MiB ({} file(s))",
            summary.segments_captured,
            summary.bytes_written as f64 / (1024.0 * 1024.0),
            summary.output_files.len()
        ),
    });
    Ok(summary)
}

/// Extract elementary H.264 Annex-B bytes from a 188-byte MPEG-TS payload
/// (used by Studio `SourceKind::NetworkStream` to decode live TS/HLS feeds).
pub fn extract_h264_annex_b_from_mpegts(ts_bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let Some(first_sync) = ts_bytes.iter().position(|&b| b == 0x47) else {
        return out;
    };
    let mut pmt_pid: Option<u16> = None;
    let mut h264_pid: Option<u16> = None;
    let mut off = first_sync;
    while off + 188 <= ts_bytes.len() {
        if ts_bytes[off] != 0x47 {
            off += 1;
            continue;
        }
        let pkt = &ts_bytes[off..off + 188];
        off += 188;
        let pusi = (pkt[1] & 0x40) != 0;
        let pid = (((pkt[1] & 0x1F) as u16) << 8) | (pkt[2] as u16);
        let afc = (pkt[3] >> 4) & 0x03;
        if afc == 0 || afc == 2 {
            continue;
        }
        let mut pos = 4usize;
        if afc == 3 {
            let af_len = pkt[4] as usize;
            pos = 5 + af_len;
        }
        if pos >= 188 {
            continue;
        }
        let payload = &pkt[pos..];
        if pid == 0 && pusi && payload.len() >= 13 {
            // PAT -> find first program PMT PID
            let ptr = payload[0] as usize;
            let s = 1 + ptr;
            if s + 12 <= payload.len() && payload[s] == 0x00 {
                let mut entry = s + 8;
                while entry + 4 <= payload.len() {
                    let prog = u16::from_be_bytes([payload[entry], payload[entry + 1]]);
                    let candidate =
                        (((payload[entry + 2] & 0x1F) as u16) << 8) | (payload[entry + 3] as u16);
                    if prog != 0 {
                        pmt_pid = Some(candidate);
                        break;
                    }
                    entry += 4;
                }
            }
        } else if Some(pid) == pmt_pid && pusi && payload.len() >= 14 {
            // PMT -> locate H.264 stream_type 0x1B
            let ptr = payload[0] as usize;
            let s = 1 + ptr;
            if s + 12 <= payload.len() && payload[s] == 0x02 {
                let sec_len = ((((payload[s + 1] & 0x0F) as usize) << 8)
                    | (payload[s + 2] as usize))
                    .min(payload.len().saturating_sub(s + 3));
                let sec_end = (s + 3 + sec_len).saturating_sub(4);
                let prog_info_len =
                    (((payload[s + 10] & 0x0F) as usize) << 8) | (payload[s + 11] as usize);
                let mut cur = s + 12 + prog_info_len;
                while cur + 5 <= sec_end {
                    let st = payload[cur];
                    let es_pid =
                        (((payload[cur + 1] & 0x1F) as u16) << 8) | (payload[cur + 2] as u16);
                    let es_info_len =
                        (((payload[cur + 3] & 0x0F) as usize) << 8) | (payload[cur + 4] as usize);
                    if st == 0x1B {
                        h264_pid = Some(es_pid);
                        break;
                    }
                    cur += 5 + es_info_len;
                }
            }
        } else if Some(pid) == h264_pid || (h264_pid.is_none() && pid >= 0x0100 && pid < 0x1FFF) {
            if pusi && payload.len() >= 9 && payload[0] == 0 && payload[1] == 0 && payload[2] == 1 {
                let sid = payload[3];
                if (0xE0..=0xEF).contains(&sid) {
                    if h264_pid.is_none() {
                        h264_pid = Some(pid);
                    }
                    let hdr_len = payload[8] as usize;
                    let es_start = 9 + hdr_len;
                    if es_start < payload.len() {
                        out.extend_from_slice(&payload[es_start..]);
                    }
                }
            } else if Some(pid) == h264_pid {
                out.extend_from_slice(payload);
            }
        }
    }
    out
}

/// CLI entrypoint (`disc-library --stream-ingest <url|schedule|radio|wishlist|podcast> ...`).
pub fn cli(args: &[String]) -> R<String> {
    let first = args
        .get(2)
        .filter(|s| !s.starts_with("--"))
        .ok_or("Usage: disc-library --stream-ingest <url|schedule|radio|wishlist|podcast> [...]")?;
    let flag_value = |flag: &str| -> Option<String> {
        args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
    };
    let resolve_data_dir = || -> PathBuf {
        flag_value("--data-dir")
            .map(PathBuf::from)
            .unwrap_or_else(crate::overrides::unified_data_dir)
    };

    match first.as_str() {
        "schedule" => {
            let sub = args.get(3).map(String::as_str).unwrap_or("list");
            let data_dir = resolve_data_dir();
            let sched_path = default_schedule_path(&data_dir);
            match sub {
                "add" => {
                    let id = flag_value("--id").ok_or("schedule add requires --id")?;
                    let name = flag_value("--name").unwrap_or_else(|| id.clone());
                    let url = flag_value("--url").ok_or("schedule add requires --url")?;
                    let out = flag_value("--out")
                        .map(PathBuf::from)
                        .unwrap_or_else(|| data_dir.join("recordings"));
                    let start = flag_value("--start")
                        .and_then(|s| s.parse::<u64>().ok())
                        .unwrap_or_else(now_epoch_secs);
                    let duration = flag_value("--duration")
                        .and_then(|s| s.parse::<u64>().ok())
                        .unwrap_or(60);
                    let recurrence = match flag_value("--recurrence")
                        .unwrap_or_else(|| "once".into())
                        .to_ascii_lowercase()
                        .as_str()
                    {
                        "daily" => ScheduleRecurrence::Daily,
                        "weekly" => ScheduleRecurrence::Weekly,
                        _ => ScheduleRecurrence::Once,
                    };
                    let mut sched = RecordingSchedule::load(&sched_path)?;
                    sched.add(
                        ScheduleEntry {
                            id: id.clone(),
                            name,
                            url,
                            library_root: out,
                            start_epoch_secs: start,
                            duration_secs: duration,
                            recurrence,
                            status: ScheduleStatus::Pending,
                            last_run_epoch_secs: None,
                            output_files: Vec::new(),
                            last_error: None,
                        },
                        true,
                    )?;
                    sched.save(&sched_path)?;
                    Ok(serde_json::json!({
                        "action": "schedule_add",
                        "id": id,
                        "schedule_path": sched_path.display().to_string(),
                        "entries": sched.entries.len(),
                    })
                    .to_string())
                }
                "list" => {
                    let sched = RecordingSchedule::load(&sched_path)?;
                    serde_json::to_string(&sched).map_err(|e| e.to_string())
                }
                "cancel" => {
                    let id = flag_value("--id").ok_or("schedule cancel requires --id")?;
                    let mut sched = RecordingSchedule::load(&sched_path)?;
                    let cancelled = sched.cancel(&id);
                    sched.save(&sched_path)?;
                    Ok(serde_json::json!({"action": "schedule_cancel", "id": id, "cancelled": cancelled}).to_string())
                }
                "run-due" => {
                    let now = flag_value("--now")
                        .and_then(|s| s.parse::<u64>().ok())
                        .unwrap_or_else(now_epoch_secs);
                    let stop = AtomicBool::new(false);
                    let outcomes = RecordingSchedule::execute_due_persisted(
                        &sched_path,
                        now,
                        Duration::from_secs(15),
                        &stop,
                    )?;
                    let summary: Vec<serde_json::Value> = outcomes
                        .into_iter()
                        .map(|(id, res)| match res {
                            Ok(files) => serde_json::json!({
                                "id": id,
                                "ok": true,
                                "output_files": files.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
                            }),
                            Err(err) => serde_json::json!({"id": id, "ok": false, "error": err}),
                        })
                        .collect();
                    Ok(serde_json::json!({"action": "schedule_run_due", "executed": summary}).to_string())
                }
                "daemon" => {
                    let poll_secs = flag_value("--poll-secs")
                        .and_then(|s| s.parse::<u64>().ok())
                        .unwrap_or(5)
                        .max(1);
                    let max_ticks = flag_value("--max-ticks")
                        .and_then(|s| s.parse::<u64>().ok());
                    let mut worker =
                        StreamSchedulerWorker::start(data_dir, Duration::from_secs(poll_secs));
                    if let Some(limit) = max_ticks {
                        let start_wait = Instant::now();
                        let max_wait = Duration::from_secs(poll_secs.saturating_mul(limit.max(1)) + 2);
                        while start_wait.elapsed() < max_wait {
                            if worker.status().last_tick_epoch_secs > 0 && limit <= 1 {
                                break;
                            }
                            std::thread::sleep(Duration::from_millis(50));
                        }
                        let st = worker.status();
                        worker.stop();
                        return serde_json::to_string(&st).map_err(|e| e.to_string());
                    }
                    loop {
                        std::thread::sleep(Duration::from_millis(250));
                    }
                }
                other => Err(format!(
                    "Unknown schedule subcommand {other:?} (expected add, list, cancel, run-due, daemon)"
                )),
            }
        }
        "radio" => {
            let sub = args.get(3).map(String::as_str).unwrap_or("search");
            let data_dir = resolve_data_dir();
            let cat_path = default_catalog_path(&data_dir);
            let mut cat = RadioCatalog::load_or_default(&cat_path)?;
            match sub {
                "search" => {
                    let query = flag_value("--query").unwrap_or_default();
                    let genre = flag_value("--genre");
                    let min_br = flag_value("--min-bitrate")
                        .and_then(|s| s.parse::<u32>().ok())
                        .unwrap_or(0);
                    let matches = cat.search(&query, genre.as_deref(), min_br);
                    serde_json::to_string(&matches).map_err(|e| e.to_string())
                }
                "add" => {
                    let id = flag_value("--id").ok_or("radio add requires --id")?;
                    let name = flag_value("--name").unwrap_or_else(|| id.clone());
                    let url = flag_value("--url").ok_or("radio add requires --url")?;
                    let genre = flag_value("--genre").unwrap_or_else(|| "Custom".into());
                    let bitrate = flag_value("--bitrate")
                        .and_then(|s| s.parse::<u32>().ok())
                        .unwrap_or(128);
                    cat.add_station(RadioStation {
                        id: id.clone(),
                        name,
                        stream_url: url,
                        genre,
                        bitrate_kbps: bitrate,
                        format: "mp3".into(),
                        country: "Custom".into(),
                        favorite: true,
                    })?;
                    cat.save(&cat_path)?;
                    Ok(serde_json::json!({"action": "radio_add", "id": id, "total": cat.stations.len()}).to_string())
                }
                other => Err(format!(
                    "Unknown radio subcommand {other:?} (expected search, add)"
                )),
            }
        }
        "wishlist" => {
            let sub = args.get(3).map(String::as_str).unwrap_or("list");
            let data_dir = resolve_data_dir();
            let wl_path = default_wishlist_path(&data_dir);
            let mut wl = CaptureWishlist::load(&wl_path)?;
            match sub {
                "add" => {
                    let id = flag_value("--id").ok_or("wishlist add requires --id")?;
                    let artist = flag_value("--artist").unwrap_or_default();
                    let title = flag_value("--title").unwrap_or_default();
                    let genre = flag_value("--genre").unwrap_or_default();
                    let min_bitrate = flag_value("--min-bitrate")
                        .and_then(|s| s.parse::<u32>().ok())
                        .unwrap_or(0);
                    wl.add(WishlistItem {
                        id: id.clone(),
                        artist,
                        title,
                        genre,
                        min_bitrate_kbps: min_bitrate,
                        status: WishlistStatus::Pending,
                        matched_path: None,
                        matched_epoch_secs: None,
                    })?;
                    wl.save(&wl_path)?;
                    Ok(serde_json::json!({"action": "wishlist_add", "id": id, "items": wl.items.len()}).to_string())
                }
                "list" => serde_json::to_string(&wl).map_err(|e| e.to_string()),
                "remove" => {
                    let id = flag_value("--id").ok_or("wishlist remove requires --id")?;
                    let removed = wl.remove(&id);
                    wl.save(&wl_path)?;
                    Ok(serde_json::json!({"action": "wishlist_remove", "id": id, "removed": removed}).to_string())
                }
                other => Err(format!(
                    "Unknown wishlist subcommand {other:?} (expected add, list, remove)"
                )),
            }
        }
        "podcast" => {
            let sub = args.get(3).map(String::as_str).unwrap_or("list");
            let data_dir = resolve_data_dir();
            let subs_path = default_subscriptions_path(&data_dir);
            let wl_path = default_wishlist_path(&data_dir);
            let mut subs = PodcastSubscriptions::load(&subs_path)?;
            match sub {
                "subscribe" => {
                    let id = flag_value("--id").ok_or("podcast subscribe requires --id")?;
                    let title = flag_value("--title").unwrap_or_else(|| id.clone());
                    let feed_url = flag_value("--url").ok_or("podcast subscribe requires --url")?;
                    let out = flag_value("--out")
                        .map(PathBuf::from)
                        .unwrap_or_else(|| data_dir.join("podcasts"));
                    let max_ep = flag_value("--max-episodes")
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(5);
                    subs.subscribe(PodcastSubscription {
                        id: id.clone(),
                        title,
                        feed_url,
                        library_root: out,
                        auto_download: true,
                        max_episodes_per_sync: max_ep,
                        sync_interval_secs: 3600,
                        seen_enclosures: Vec::new(),
                        last_sync_epoch_secs: None,
                    })?;
                    subs.save(&subs_path)?;
                    Ok(serde_json::json!({"action": "podcast_subscribe", "id": id, "subscriptions": subs.subscriptions.len()}).to_string())
                }
                "list" => serde_json::to_string(&subs).map_err(|e| e.to_string()),
                "unsubscribe" => {
                    let id = flag_value("--id").ok_or("podcast unsubscribe requires --id")?;
                    let removed = subs.unsubscribe(&id);
                    subs.save(&subs_path)?;
                    Ok(serde_json::json!({"action": "podcast_unsubscribe", "id": id, "removed": removed}).to_string())
                }
                "sync" => {
                    let stop = AtomicBool::new(false);
                    let now = now_epoch_secs();
                    let outcomes: Vec<(String, R<PodcastCaptureSummary>)> =
                        if let Some(id) = flag_value("--id") {
                            vec![(
                                id.clone(),
                                subs.sync_one(&id, now, Duration::from_secs(15), &stop, Some(&wl_path)),
                            )]
                        } else {
                            let ids: Vec<String> =
                                subs.subscriptions.iter().map(|s| s.id.clone()).collect();
                            ids.into_iter()
                                .map(|id| {
                                    let r = subs.sync_one(
                                        &id,
                                        now,
                                        Duration::from_secs(15),
                                        &stop,
                                        Some(&wl_path),
                                    );
                                    (id, r)
                                })
                                .collect()
                        };
                    subs.save(&subs_path)?;
                    let json_rows: Vec<serde_json::Value> = outcomes
                        .into_iter()
                        .map(|(id, r)| match r {
                            Ok(s) => serde_json::json!({
                                "id": id,
                                "ok": true,
                                "feed_title": s.feed_title,
                                "episodes_captured": s.episodes_captured,
                                "output_files": s.output_files.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
                            }),
                            Err(err) => serde_json::json!({"id": id, "ok": false, "error": err}),
                        })
                        .collect();
                    Ok(serde_json::json!({"action": "podcast_sync", "results": json_rows}).to_string())
                }
                other => Err(format!(
                    "Unknown podcast subcommand {other:?} (expected subscribe, list, unsubscribe, sync)"
                )),
            }
        }
        url => {
            let mut out_dir = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            let mut title = "Stream Capture".to_owned();
            let mut max_segments = None;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--out" if i + 1 < args.len() => {
                        out_dir = PathBuf::from(&args[i + 1]);
                        i += 2;
                    }
                    "--title" if i + 1 < args.len() => {
                        title = args[i + 1].clone();
                        i += 2;
                    }
                    "--max-segments" if i + 1 < args.len() => {
                        max_segments = args[i + 1].parse().ok();
                        i += 2;
                    }
                    _ => i += 1,
                }
            }
            let mut cfg = StreamIngestConfig::new(out_dir, title);
            cfg.max_segments = max_segments;
            let stop = AtomicBool::new(false);
            let summary = capture_stream(url, &cfg, &stop)?;
            Ok(serde_json::json!({
                "protocol": summary.protocol.label(),
                "variant": summary.selected_variant,
                "segments_captured": summary.segments_captured,
                "bytes_written": summary.bytes_written,
                "aes128_decrypted_segments": summary.aes128_decrypted_segments,
                "episodes_split": summary.episodes_split,
                "output_files": summary.output_files.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
            })
            .to_string())
        }
    }
}

// ---------------------------------------------------------------------------
// Parallel Internet Radio / ICY Stream Capture, Song Segmentation & Tagging
// ---------------------------------------------------------------------------

/// One internet radio station target for single or parallel capture.
#[derive(Clone, Debug)]
pub struct RadioStationSpec {
    pub url: String,
    pub station_name: Option<String>,
    pub genre: Option<String>,
}

/// Configuration for live radio / audio stream capture with automatic song
/// segmentation, metadata tagging, wanted-song wishlist matching, and library organization.
#[derive(Clone, Debug)]
pub struct RadioCaptureConfig {
    pub output_root: PathBuf,
    pub max_bytes_per_station: Option<usize>,
    pub max_tracks_per_station: Option<usize>,
    /// Maximum number of radio stations kept open concurrently (`radio.max_parallel_stations`).
    pub max_parallel_stations: usize,
    pub write_tags: bool,
    pub write_track_sheet: bool,
    pub silence_split_fallback: bool,
    /// When true, only songs matching an active wishlist entry are saved to disk;
    /// non-matching audio is discarded in memory (`radio.wishlist_only`).
    pub wishlist_only: bool,
    pub timeout: Duration,
    pub headers: Vec<(String, String)>,
}

impl RadioCaptureConfig {
    pub fn new(output_root: PathBuf) -> Self {
        Self {
            output_root,
            max_bytes_per_station: None,
            max_tracks_per_station: None,
            max_parallel_stations: 100,
            write_tags: true,
            write_track_sheet: true,
            silence_split_fallback: true,
            wishlist_only: false,
            timeout: Duration::from_secs(15),
            headers: Vec::new(),
        }
    }

    /// Build a radio capture configuration initialized from persisted `studio.json` settings
    /// (`radio.wishlist_only` and `radio.max_parallel_stations`).
    pub fn from_settings(
        output_root: PathBuf,
        reg: &crate::settings_registry::SettingsRegistry,
    ) -> Self {
        let mut cfg = Self::new(output_root);
        if let Ok(wishlist_only) = reg.get_bool("radio.wishlist_only") {
            cfg.wishlist_only = wishlist_only;
        }
        if let Ok(max_parallel) = reg.get_int("radio.max_parallel_stations") {
            if max_parallel > 0 {
                cfg.max_parallel_stations = max_parallel as usize;
            }
        }
        cfg
    }
}

/// Matching strategy for a wanted-song wishlist entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WishlistMatchMode {
    Contains,
    Exact,
    Prefix,
}

impl Default for WishlistMatchMode {
    fn default() -> Self {
        Self::Contains
    }
}

/// One wanted song / artist / genre rule monitored across parallel radio streams.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct WishlistEntry {
    pub id: String,
    #[serde(default)]
    pub artist: Option<String>,
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub genre: Option<String>,
    #[serde(default)]
    pub query: Option<String>,
    #[serde(default)]
    pub match_mode: WishlistMatchMode,
    #[serde(default = "default_wishlist_max_captures")]
    pub max_captures: usize,
    #[serde(default)]
    pub captured_count: usize,
    #[serde(default)]
    pub captured_paths: Vec<PathBuf>,
}

fn default_wishlist_max_captures() -> usize {
    1
}

impl WishlistEntry {
    pub fn matches_track(&self, artist: &str, title: &str, genre: &str) -> bool {
        if self.max_captures > 0 && self.captured_count >= self.max_captures {
            return false;
        }
        let cmp = |needle: &str, hay: &str| -> bool {
            let n = needle.trim().to_ascii_lowercase();
            let h = hay.trim().to_ascii_lowercase();
            if n.is_empty() {
                return true;
            }
            match self.match_mode {
                WishlistMatchMode::Exact => h == n,
                WishlistMatchMode::Prefix => h.starts_with(&n),
                WishlistMatchMode::Contains => h.contains(&n),
            }
        };
        let mut any_constraint = false;
        if let Some(ref a) = self.artist {
            if !a.trim().is_empty() {
                any_constraint = true;
                if !cmp(a, artist) {
                    return false;
                }
            }
        }
        if let Some(ref t) = self.title {
            if !t.trim().is_empty() {
                any_constraint = true;
                if !cmp(t, title) {
                    return false;
                }
            }
        }
        if let Some(ref g) = self.genre {
            if !g.trim().is_empty() {
                any_constraint = true;
                if !cmp(g, genre) {
                    return false;
                }
            }
        }
        if let Some(ref q) = self.query {
            let trimmed = q.trim();
            if !trimmed.is_empty() {
                any_constraint = true;
                let combined = format!("{artist} {title} {genre}").to_ascii_lowercase();
                if !trimmed
                    .split_whitespace()
                    .all(|tok| combined.contains(&tok.to_ascii_lowercase()))
                {
                    return false;
                }
            }
        }
        any_constraint
    }
}

/// Persistent collection of wanted-song rules with cross-station deduplication.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct SongWishlist {
    pub entries: Vec<WishlistEntry>,
    #[serde(default)]
    pub captured_dedup_keys: HashSet<String>,
}

impl SongWishlist {
    pub fn load_from_path(path: &Path) -> R<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("read wishlist {}: {e}", path.display()))?;
        serde_json::from_str(&raw).map_err(|e| format!("parse wishlist {}: {e}", path.display()))
    }

    pub fn save_to_path(&self, path: &Path) -> R<()> {
        let json = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        write_json_state_atomic(path, &json, "wishlist")
    }

    pub fn add_entry(&mut self, mut entry: WishlistEntry) -> String {
        if entry.id.trim().is_empty() {
            entry.id = format!("wish-{}", self.entries.len() + 1);
        }
        let id = entry.id.clone();
        self.entries.push(entry);
        id
    }

    pub fn remove_entry(&mut self, id: &str) -> bool {
        let before = self.entries.len();
        self.entries.retain(|e| e.id != id);
        self.entries.len() < before
    }

    pub fn dedup_key(artist: &str, title: &str) -> String {
        format!(
            "{}::{}",
            artist.trim().to_ascii_lowercase(),
            title.trim().to_ascii_lowercase()
        )
    }

    pub fn matching_indices(&self, artist: &str, title: &str, genre: &str) -> Vec<usize> {
        let key = Self::dedup_key(artist, title);
        if self.captured_dedup_keys.contains(&key) {
            return Vec::new();
        }
        self.entries
            .iter()
            .enumerate()
            .filter_map(|(idx, e)| e.matches_track(artist, title, genre).then_some(idx))
            .collect()
    }
}

/// Fulfillment receipt for one song matched and captured by the wishlist monitor.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct WishlistFulfillment {
    pub entry_id: String,
    pub station_name: String,
    pub artist: String,
    pub title: String,
    pub genre: String,
    pub path: PathBuf,
    pub bytes_written: u64,
}

/// One automatically segmented and tagged song captured from a live radio stream.
#[derive(Clone, Debug)]
pub struct RadioTrackArtifact {
    pub track_number: usize,
    pub artist: String,
    pub title: String,
    pub album: String,
    pub genre: String,
    pub path: PathBuf,
    pub bytes_written: u64,
    pub tagged: bool,
    pub split_reason: String,
}

/// Result summary for one captured radio station.
#[derive(Clone, Debug)]
pub struct RadioStationSummary {
    pub url: String,
    pub station_name: String,
    pub genre: String,
    pub content_type: String,
    pub icy_metaint: Option<usize>,
    pub tracks: Vec<RadioTrackArtifact>,
    pub track_sheet: Option<PathBuf>,
    pub bytes_written: u64,
}

/// Aggregate result summary for parallel multi-station radio capture.
#[derive(Clone, Debug)]
pub struct ParallelRadioSummary {
    pub stations: Vec<RadioStationSummary>,
    pub total_tracks: usize,
    pub total_bytes: u64,
    pub workers_used: usize,
    /// Peak number of live radio stations simultaneously connected and streaming.
    pub peak_simultaneous_stations: usize,
    /// Wanted-song wishlist matches fulfilled during this parallel capture session.
    pub wishlist_matches: Vec<WishlistFulfillment>,
}

fn sanitize_radio_segment(raw: &str, fallback: &str) -> String {
    let clean: String = raw
        .chars()
        .map(|c| match c {
            '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*' | '\0'..='\x1F' => ' ',
            _ => c,
        })
        .collect();
    let collapsed = clean.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = collapsed.trim_matches('.').trim();
    if trimmed.is_empty() {
        fallback.to_owned()
    } else {
        trimmed.chars().take(96).collect()
    }
}

/// Extract `StreamTitle='...'` from an Icecast/Shoutcast ICY inline metadata block.
pub fn parse_icy_stream_title_value(meta_bytes: &[u8]) -> Option<String> {
    let trimmed = meta_bytes
        .iter()
        .copied()
        .take_while(|&b| b != 0)
        .collect::<Vec<_>>();
    let text = String::from_utf8_lossy(&trimmed);
    let key = "StreamTitle='";
    let start = text.find(key)? + key.len();
    let rest = &text[start..];
    let end = rest
        .find("';")
        .or_else(|| rest.rfind('\''))
        .unwrap_or(rest.len());
    let title = rest[..end].trim();
    (!title.is_empty()).then(|| title.to_owned())
}

/// Split a live ICY `StreamTitle` (`"Artist - Title"`) into `(artist, title)`.
pub fn split_icy_artist_title(
    stream_title: &str,
    station: &str,
    track_number: usize,
) -> (String, String) {
    let trimmed = stream_title.trim();
    if let Some((artist, title)) = trimmed.split_once(" - ") {
        let a = artist.trim();
        let t = title.trim();
        if !a.is_empty() && !t.is_empty() {
            return (a.to_owned(), t.to_owned());
        }
    }
    if !trimmed.is_empty() {
        return (station.to_owned(), trimmed.to_owned());
    }
    (station.to_owned(), format!("Track {track_number:02}"))
}

fn radio_extension_for_content_type(content_type: &str, url_path: &str) -> &'static str {
    let ct = content_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    match ct.as_str() {
        "audio/mpeg" | "audio/mp3" => "mp3",
        "audio/aac" | "audio/aacp" | "audio/x-aac" => "aac",
        "audio/ogg" | "application/ogg" => "ogg",
        "audio/flac" | "audio/x-flac" => "flac",
        "audio/wav" | "audio/x-wav" | "audio/wave" => "wav",
        "audio/mp4" | "audio/m4a" => "m4a",
        _ => {
            let p = url_path
                .split('?')
                .next()
                .unwrap_or("")
                .to_ascii_lowercase();
            if p.ends_with(".flac") {
                "flac"
            } else if p.ends_with(".ogg") || p.ends_with(".opus") {
                "ogg"
            } else if p.ends_with(".wav") {
                "wav"
            } else if p.ends_with(".aac") {
                "aac"
            } else if p.ends_with(".m4a") {
                "m4a"
            } else {
                "mp3"
            }
        }
    }
}

/// Build a standard ID3v2.3 UTF-8 metadata header carrying Title (`TIT2`),
/// Artist (`TPE1`), Album (`TALB`), Genre (`TCON`), and Track (`TRCK`).
fn build_id3v2_tag(
    title: &str,
    artist: &str,
    album: &str,
    genre: &str,
    track_number: usize,
) -> Vec<u8> {
    let mut frames = Vec::new();
    let track_str = track_number.to_string();
    for (id, value) in [
        (*b"TIT2", title),
        (*b"TPE1", artist),
        (*b"TALB", album),
        (*b"TCON", genre),
        (*b"TRCK", track_str.as_str()),
    ] {
        if value.trim().is_empty() {
            continue;
        }
        let body_len = 1 + value.len();
        frames.extend_from_slice(&id);
        frames.extend_from_slice(&(body_len as u32).to_be_bytes());
        frames.extend_from_slice(&[0u8, 0u8]); // flags
        frames.push(3u8); // UTF-8 encoding
        frames.extend_from_slice(value.as_bytes());
    }
    let size = frames.len() as u32;
    let syncsafe = [
        ((size >> 21) & 0x7F) as u8,
        ((size >> 14) & 0x7F) as u8,
        ((size >> 7) & 0x7F) as u8,
        (size & 0x7F) as u8,
    ];
    let mut out = Vec::with_capacity(10 + frames.len());
    out.extend_from_slice(b"ID3");
    out.extend_from_slice(&[4, 0, 0]); // ID3v2.4 header
    out.extend_from_slice(&syncsafe);
    out.extend_from_slice(&frames);
    out
}

enum RadioSocket {
    Plain(TcpStream),
    Tls(disc_os_ffi::tls_http::TlsStream),
}

impl Read for RadioSocket {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::Plain(s) => s.read(buf),
            Self::Tls(s) => s.read(buf),
        }
    }
}

impl Write for RadioSocket {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Self::Plain(s) => s.write(buf),
            Self::Tls(s) => s.write(buf),
        }
    }
    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Self::Plain(s) => s.flush(),
            Self::Tls(s) => s.flush(),
        }
    }
}

fn write_and_tag_radio_track(
    station_dir: &Path,
    station_name: &str,
    genre: &str,
    ext: &str,
    track_number: usize,
    artist: &str,
    title: &str,
    audio_bytes: &[u8],
    write_tags: bool,
    split_reason: &str,
) -> R<RadioTrackArtifact> {
    let safe_artist = sanitize_radio_segment(artist, "Unknown Artist");
    let safe_title = sanitize_radio_segment(title, &format!("Track {track_number:02}"));
    let artist_dir = station_dir.join(&safe_artist);
    ensure_safe_output_dir(&artist_dir, "radio track folder")?;
    let path = artist_dir.join(format!("{track_number:02} - {safe_title}.{ext}"));

    let mut tagged = false;
    if write_tags && matches!(ext, "mp3" | "aac") {
        let id3 = build_id3v2_tag(title, artist, station_name, genre, track_number);
        let mut combined = Vec::with_capacity(id3.len() + audio_bytes.len());
        combined.extend_from_slice(&id3);
        combined.extend_from_slice(audio_bytes);
        write_bytes_exclusive(&path, &combined, "radio track")?;
        tagged = true;
    } else {
        write_bytes_exclusive(&path, audio_bytes, "radio track")?;
        if write_tags {
            let tag_req = serde_json::json!({
                "action": "tag",
                "input": path.display().to_string(),
                "output": path.display().to_string(),
                "tags": {
                    "title": title,
                    "artist": artist,
                    "album": station_name,
                    "genre": genre,
                    "track": track_number as u32,
                }
            });
            if crate::audio_track_splitter::operation(&tag_req).is_ok() {
                tagged = true;
            }
        }
    }
    let bytes_written = fs::metadata(&path)
        .map(|m| m.len())
        .unwrap_or(audio_bytes.len() as u64);
    Ok(RadioTrackArtifact {
        track_number,
        artist: artist.to_owned(),
        title: title.to_owned(),
        album: station_name.to_owned(),
        genre: genre.to_owned(),
        path,
        bytes_written,
        tagged,
        split_reason: split_reason.to_owned(),
    })
}

/// Capture one live internet radio / HTTP audio stream with Icecast/Shoutcast
/// `Icy-MetaData: 1` inline song-boundary detection, automatic track tagging,
/// optional acoustic silence/fade segmentation fallback via `audio_track_splitter`,
/// and canonical `<output_root>/Radio/<Station>/<Artist>/<NN - Title>.<ext>` layout.
pub fn capture_radio_station(
    spec: &RadioStationSpec,
    cfg: &RadioCaptureConfig,
    stop: &AtomicBool,
) -> R<RadioStationSummary> {
    let parsed = ParsedUrl::parse(&spec.url)?;
    if !matches!(parsed.scheme.as_str(), "http" | "https") {
        return Err(format!(
            "Radio capture requires an http:// or https:// stream URL, got {}",
            spec.url
        ));
    }
    let clean_host = parsed.host.trim_start_matches('[').trim_end_matches(']');
    let mut sock = if parsed.scheme == "https" {
        let tls =
            disc_os_ffi::tls_http::TlsStream::connect(clean_host, parsed.port, cfg.timeout, true)
                .map_err(|e| format!("Connect HTTPS radio stream {}: {e}", spec.url))?;
        RadioSocket::Tls(tls)
    } else {
        let addr = (clean_host, parsed.port)
            .to_socket_addrs()
            .map_err(|e| format!("Resolve {}:{}: {e}", parsed.host, parsed.port))?
            .next()
            .ok_or_else(|| format!("Host {} resolved to no addresses", parsed.host))?;
        let tcp = TcpStream::connect_timeout(&addr, cfg.timeout)
            .map_err(|e| format!("Connect radio stream {}: {e}", spec.url))?;
        let _ = tcp.set_read_timeout(Some(cfg.timeout));
        let _ = tcp.set_write_timeout(Some(cfg.timeout));
        RadioSocket::Plain(tcp)
    };

    let mut req = format!(
        "GET {} HTTP/1.1\r\nHost: {}:{}\r\nIcy-MetaData: 1\r\nAccept: */*\r\nConnection: close\r\n",
        parsed.path, parsed.host, parsed.port
    );
    for (k, v) in &cfg.headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("\r\n");
    sock.write_all(req.as_bytes())
        .and_then(|_| sock.flush())
        .map_err(|e| format!("Send radio HTTP request: {e}"))?;

    // Read HTTP/ICY response header block.
    let mut head_buf = Vec::new();
    let mut one = [0u8; 1024];
    let header_end = loop {
        if let Some(pos) = head_buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
        if head_buf.len() >= 32 * 1024 {
            return Err("Radio stream HTTP response headers exceeded 32 KiB".into());
        }
        let n = sock
            .read(&mut one)
            .map_err(|e| format!("Read radio HTTP headers: {e}"))?;
        if n == 0 {
            return Err("Radio stream closed before completing HTTP headers".into());
        }
        head_buf.extend_from_slice(&one[..n]);
    };
    let head_text = String::from_utf8_lossy(&head_buf[..header_end]).into_owned();
    let mut lines = head_text.split("\r\n");
    let status_line = lines.next().unwrap_or("");
    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|tok| tok.parse::<u16>().ok())
        .unwrap_or(0);
    if !(200..300).contains(&status_code) {
        return Err(format!(
            "Radio stream {} returned HTTP status {status_code} ({status_line})",
            spec.url
        ));
    }
    let mut icy_name = None;
    let mut icy_genre = None;
    let mut icy_metaint: Option<usize> = None;
    let mut content_type = String::from("audio/mpeg");
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim();
            match key.as_str() {
                "icy-name" if !val.is_empty() => icy_name = Some(val.to_owned()),
                "icy-genre" if !val.is_empty() => icy_genre = Some(val.to_owned()),
                "icy-metaint" => {
                    icy_metaint = val.parse::<usize>().ok().filter(|&n| n > 0);
                }
                "content-type" if !val.is_empty() => content_type = val.to_owned(),
                _ => {}
            }
        }
    }

    let station_name = spec
        .station_name
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .map(str::to_owned)
        .or(icy_name)
        .unwrap_or_else(|| sanitize_radio_segment(&parsed.host, "Radio Station"));
    let genre = spec
        .genre
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .map(str::to_owned)
        .or(icy_genre)
        .unwrap_or_else(|| "Radio".to_owned());
    let ext = radio_extension_for_content_type(&content_type, &parsed.path);
    let safe_station = sanitize_radio_segment(&station_name, "Radio Station");
    let station_dir = cfg.output_root.join("Radio").join(&safe_station);
    ensure_safe_output_dir(&station_dir, "radio station")?;

    // Stream body reader starting from any leftover bytes already read past `\r\n\r\n`.
    let mut leftover = head_buf[header_end + 4..].to_vec();
    let mut leftover_pos = 0usize;
    let mut total_audio_bytes = 0usize;
    let max_bytes = cfg.max_bytes_per_station.unwrap_or(usize::MAX);
    let max_tracks = cfg.max_tracks_per_station.unwrap_or(usize::MAX);

    let read_more = |sock: &mut RadioSocket,
                     dst: &mut [u8],
                     leftover: &[u8],
                     pos: &mut usize|
     -> std::io::Result<usize> {
        if *pos < leftover.len() {
            let take = dst.len().min(leftover.len() - *pos);
            dst[..take].copy_from_slice(&leftover[*pos..*pos + take]);
            *pos += take;
            return Ok(take);
        }
        sock.read(dst)
    };

    let read_exact_stream = |sock: &mut RadioSocket,
                             mut dst: &mut [u8],
                             leftover: &[u8],
                             pos: &mut usize|
     -> std::io::Result<usize> {
        let mut got = 0usize;
        while !dst.is_empty() {
            match read_more(sock, dst, leftover, pos) {
                Ok(0) => break,
                Ok(n) => {
                    got += n;
                    dst = &mut dst[n..];
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        Ok(got)
    };

    let mut tracks = Vec::<RadioTrackArtifact>::new();
    let mut current_buf = Vec::<u8>::new();
    let mut current_title = String::new();
    let mut next_track_num = 1usize;

    if let Some(metaint) = icy_metaint {
        let mut audio_chunk = vec![0u8; metaint];
        while !stop.load(Ordering::Relaxed)
            && total_audio_bytes < max_bytes
            && tracks.len() < max_tracks
        {
            let want = metaint.min(max_bytes - total_audio_bytes);
            let got = match read_exact_stream(
                &mut sock,
                &mut audio_chunk[..want],
                &leftover,
                &mut leftover_pos,
            ) {
                Ok(0) => break,
                Ok(n) => n,
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::WouldBlock
                            | std::io::ErrorKind::TimedOut
                            | std::io::ErrorKind::UnexpectedEof
                    ) =>
                {
                    break
                }
                Err(e) => return Err(format!("Read radio audio stream: {e}")),
            };
            current_buf.extend_from_slice(&audio_chunk[..got]);
            total_audio_bytes += got;
            if got < metaint {
                break;
            }
            // Read 1-byte ICY metadata length prefix (`len_byte * 16` bytes).
            let mut len_byte = [0u8; 1];
            match read_exact_stream(&mut sock, &mut len_byte, &leftover, &mut leftover_pos) {
                Ok(1) => {
                    let meta_len = usize::from(len_byte[0]) * 16;
                    if meta_len > 0 {
                        let mut meta = vec![0u8; meta_len];
                        let mgot =
                            read_exact_stream(&mut sock, &mut meta, &leftover, &mut leftover_pos)
                                .unwrap_or(0);
                        if mgot == meta_len {
                            if let Some(new_title) = parse_icy_stream_title_value(&meta) {
                                if !current_title.is_empty()
                                    && new_title != current_title
                                    && !current_buf.is_empty()
                                {
                                    let (artist, title) = split_icy_artist_title(
                                        &current_title,
                                        &station_name,
                                        next_track_num,
                                    );
                                    let artifact = write_and_tag_radio_track(
                                        &station_dir,
                                        &station_name,
                                        &genre,
                                        ext,
                                        next_track_num,
                                        &artist,
                                        &title,
                                        &current_buf,
                                        cfg.write_tags,
                                        "icy_stream_title",
                                    )?;
                                    tracks.push(artifact);
                                    next_track_num += 1;
                                    current_buf.clear();
                                }
                                current_title = new_title;
                            }
                        }
                    }
                }
                _ => break,
            }
        }
        if !current_buf.is_empty() && tracks.len() < max_tracks {
            let (artist, title) =
                split_icy_artist_title(&current_title, &station_name, next_track_num);
            let artifact = write_and_tag_radio_track(
                &station_dir,
                &station_name,
                &genre,
                ext,
                next_track_num,
                &artist,
                &title,
                &current_buf,
                cfg.write_tags,
                if current_title.is_empty() {
                    "stream_end"
                } else {
                    "icy_stream_title"
                },
            )?;
            tracks.push(artifact);
        }
    } else {
        // Continuous audio stream without inline ICY metadata: capture raw bytes
        // and optionally segment songs acoustically via `audio_track_splitter`.
        let mut buf = [0u8; 8192];
        while !stop.load(Ordering::Relaxed) && total_audio_bytes < max_bytes {
            let want = buf.len().min(max_bytes - total_audio_bytes);
            match read_more(&mut sock, &mut buf[..want], &leftover, &mut leftover_pos) {
                Ok(0) => break,
                Ok(n) => {
                    current_buf.extend_from_slice(&buf[..n]);
                    total_audio_bytes += n;
                }
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::WouldBlock
                            | std::io::ErrorKind::TimedOut
                            | std::io::ErrorKind::UnexpectedEof
                    ) =>
                {
                    break
                }
                Err(e) => return Err(format!("Read radio stream: {e}")),
            }
        }
        leftover.clear();
        if !current_buf.is_empty() {
            let raw_path = station_dir.join(format!("_session_capture.{ext}"));
            write_bytes_exclusive(&raw_path, &current_buf, "raw radio capture")?;
            let mut split_succeeded = false;
            if cfg.silence_split_fallback {
                let split_req = serde_json::json!({
                    "action": "split",
                    "input": raw_path.display().to_string(),
                    "output_dir": station_dir.display().to_string(),
                    "output_format": "source",
                    "write_tags": cfg.write_tags,
                    "track_sheet": false,
                    "tags": {
                        "artist": station_name,
                        "album": station_name,
                        "genre": genre,
                    }
                });
                if let Ok(resp) = crate::audio_track_splitter::operation(&split_req) {
                    if let Some(arr) = resp.get("tracks").and_then(|v| v.as_array()) {
                        if !arr.is_empty() {
                            for (idx, item) in arr.iter().take(max_tracks).enumerate() {
                                if let Some(p_str) = item.get("output").and_then(|v| v.as_str()) {
                                    let p = PathBuf::from(p_str);
                                    let bytes_written =
                                        fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                                    tracks.push(RadioTrackArtifact {
                                        track_number: idx + 1,
                                        artist: station_name.clone(),
                                        title: item
                                            .get("title")
                                            .and_then(|v| v.as_str())
                                            .unwrap_or("Track")
                                            .to_owned(),
                                        album: station_name.clone(),
                                        genre: genre.clone(),
                                        path: p,
                                        bytes_written,
                                        tagged: cfg.write_tags,
                                        split_reason: "acoustic_silence_fade".into(),
                                    });
                                }
                            }
                            split_succeeded = !tracks.is_empty();
                            if split_succeeded {
                                let _ = fs::remove_file(&raw_path);
                            }
                        }
                    }
                }
            }
            if !split_succeeded {
                let _ = fs::remove_file(&raw_path);
                let artifact = write_and_tag_radio_track(
                    &station_dir,
                    &station_name,
                    &genre,
                    ext,
                    1,
                    &station_name,
                    &format!("{station_name} Capture"),
                    &current_buf,
                    cfg.write_tags,
                    "continuous_stream",
                )?;
                tracks.push(artifact);
            }
        }
    }

    let bytes_written: u64 = tracks.iter().map(|t| t.bytes_written).sum();
    let track_sheet = if cfg.write_track_sheet && !tracks.is_empty() {
        let sheet_path = station_dir.join("tracks.json");
        let payload = serde_json::json!({
            "station": station_name,
            "url": spec.url,
            "genre": genre,
            "content_type": content_type,
            "icy_metaint": icy_metaint,
            "tracks": tracks.iter().map(|t| serde_json::json!({
                "track_number": t.track_number,
                "artist": t.artist,
                "title": t.title,
                "album": t.album,
                "genre": t.genre,
                "path": t.path.display().to_string(),
                "bytes_written": t.bytes_written,
                "tagged": t.tagged,
                "split_reason": t.split_reason,
            })).collect::<Vec<_>>(),
        });
        let text = serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?;
        write_bytes_exclusive(&sheet_path, text.as_bytes(), "radio track sheet")?;
        Some(sheet_path)
    } else {
        None
    };

    Ok(RadioStationSummary {
        url: spec.url.clone(),
        station_name,
        genre,
        content_type,
        icy_metaint,
        tracks,
        track_sheet,
        bytes_written,
    })
}

enum MuxIcyPhase {
    Audio { remaining: usize },
    MetaLen,
    MetaBody { remaining: usize, buf: Vec<u8> },
}

enum MuxRadioPhase {
    ReadingHeaders { buf: Vec<u8> },
    StreamingIcy { icy_phase: MuxIcyPhase },
    StreamingRaw,
    Done,
}

struct MuxRadioSession {
    idx: usize,
    spec: RadioStationSpec,
    parsed: ParsedUrl,
    sock: Option<RadioSocket>,
    phase: MuxRadioPhase,
    station_name: String,
    genre: String,
    content_type: String,
    icy_metaint: Option<usize>,
    ext: &'static str,
    station_dir: Option<PathBuf>,
    current_buf: Vec<u8>,
    current_title: String,
    next_track_num: usize,
    total_audio_bytes: usize,
    tracks: Vec<RadioTrackArtifact>,
    last_activity: Instant,
    connected_counted: bool,
    error: Option<String>,
}

impl MuxRadioSession {
    fn open(
        idx: usize,
        spec: RadioStationSpec,
        cfg: &RadioCaptureConfig,
        active_now: &AtomicUsize,
        peak_active: &AtomicUsize,
    ) -> R<Self> {
        let parsed = ParsedUrl::parse(&spec.url)?;
        if !matches!(parsed.scheme.as_str(), "http" | "https") {
            return Err(format!(
                "Radio capture requires an http:// or https:// stream URL, got {}",
                spec.url
            ));
        }
        let clean_host = parsed.host.trim_start_matches('[').trim_end_matches(']');
        let mut sock = if parsed.scheme == "https" {
            let tls = disc_os_ffi::tls_http::TlsStream::connect(
                clean_host,
                parsed.port,
                cfg.timeout,
                true,
            )
            .map_err(|e| format!("Connect HTTPS radio stream {}: {e}", spec.url))?;
            RadioSocket::Tls(tls)
        } else {
            let addr = (clean_host, parsed.port)
                .to_socket_addrs()
                .map_err(|e| format!("Resolve {}:{}: {e}", parsed.host, parsed.port))?
                .next()
                .ok_or_else(|| format!("Host {} resolved to no addresses", parsed.host))?;
            let tcp = TcpStream::connect_timeout(&addr, cfg.timeout)
                .map_err(|e| format!("Connect radio stream {}: {e}", spec.url))?;
            let _ = tcp.set_write_timeout(Some(cfg.timeout));
            let _ = tcp.set_read_timeout(Some(cfg.timeout));
            RadioSocket::Plain(tcp)
        };

        let mut req = format!(
            "GET {} HTTP/1.1\r\nHost: {}:{}\r\nIcy-MetaData: 1\r\nAccept: */*\r\nConnection: close\r\n",
            parsed.path, parsed.host, parsed.port
        );
        for (k, v) in &cfg.headers {
            req.push_str(&format!("{k}: {v}\r\n"));
        }
        req.push_str("\r\n");
        sock.write_all(req.as_bytes())
            .and_then(|_| sock.flush())
            .map_err(|e| format!("Send radio HTTP request: {e}"))?;

        // Switch plain TCP streams to non-blocking so one CPU worker thread can
        // simultaneously multiplex dozens of live stations without stalling.
        if let RadioSocket::Plain(ref tcp) = sock {
            tcp.set_nonblocking(true)
                .map_err(|e| format!("Enable nonblocking radio socket: {e}"))?;
        }
        let now_active = active_now.fetch_add(1, Ordering::AcqRel) + 1;
        let mut prev_peak = peak_active.load(Ordering::Acquire);
        while now_active > prev_peak {
            match peak_active.compare_exchange_weak(
                prev_peak,
                now_active,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(cur) => prev_peak = cur,
            }
        }

        let fallback_name = sanitize_radio_segment(&parsed.host, "Radio Station");
        Ok(Self {
            idx,
            spec,
            parsed,
            sock: Some(sock),
            phase: MuxRadioPhase::ReadingHeaders {
                buf: Vec::with_capacity(1024),
            },
            station_name: fallback_name,
            genre: "Radio".to_owned(),
            content_type: "audio/mpeg".to_owned(),
            icy_metaint: None,
            ext: "mp3",
            station_dir: None,
            current_buf: Vec::new(),
            current_title: String::new(),
            next_track_num: 1,
            total_audio_bytes: 0,
            tracks: Vec::new(),
            last_activity: Instant::now(),
            connected_counted: true,
            error: None,
        })
    }

    fn close_socket(&mut self, active_now: &AtomicUsize) {
        self.sock = None;
        if self.connected_counted {
            self.connected_counted = false;
            active_now.fetch_sub(1, Ordering::AcqRel);
        }
        self.phase = MuxRadioPhase::Done;
    }

    fn emit_track(
        &mut self,
        cfg: &RadioCaptureConfig,
        split_reason: &str,
        wishlist_shared: Option<&Arc<Mutex<(SongWishlist, Vec<WishlistFulfillment>)>>>,
    ) -> R<()> {
        if self.current_buf.is_empty() {
            return Ok(());
        }
        let (artist, title) =
            split_icy_artist_title(&self.current_title, &self.station_name, self.next_track_num);

        // Check wanted-song wishlist matching & cross-station deduplication first.
        // Reserve `dedup_key` under the lock BEFORE writing to disk so two stations
        // broadcasting the same track simultaneously cannot overwrite or delete each
        // other's saved file.
        let mut matched_wishlist = false;
        if let Some(wl_arc) = wishlist_shared {
            let dedup_key = SongWishlist::dedup_key(&artist, &title);
            let claimed_ids: Option<Vec<(usize, String)>> = {
                let mut guard = wl_arc
                    .lock()
                    .map_err(|_| "Wishlist lock failed".to_string())?;
                let matched_ids: Vec<(usize, String)> = guard
                    .0
                    .matching_indices(&artist, &title, &self.genre)
                    .into_iter()
                    .map(|i| (i, guard.0.entries[i].id.clone()))
                    .collect();
                if matched_ids.is_empty() {
                    None
                } else {
                    matched_wishlist = true;
                    if guard.0.captured_dedup_keys.insert(dedup_key.clone()) {
                        Some(matched_ids)
                    } else {
                        None
                    }
                }
            };
            if let Some(matched_ids) = claimed_ids {
                let wishlist_root = cfg.output_root.join("Wishlist");
                let write_res =
                    ensure_safe_output_dir(&wishlist_root, "wishlist output").and_then(|_| {
                        write_and_tag_radio_track(
                            &wishlist_root,
                            &self.station_name,
                            &self.genre,
                            self.ext,
                            self.next_track_num,
                            &artist,
                            &title,
                            &self.current_buf,
                            cfg.write_tags,
                            "wishlist_match",
                        )
                    });
                let artifact = match write_res {
                    Ok(art) => art,
                    Err(e) => {
                        if let Ok(mut guard) = wl_arc.lock() {
                            guard.0.captured_dedup_keys.remove(&dedup_key);
                        }
                        return Err(e);
                    }
                };
                let mut guard = wl_arc
                    .lock()
                    .map_err(|_| "Wishlist lock failed".to_string())?;
                for (entry_idx, entry_id) in matched_ids {
                    if let Some(entry) = guard.0.entries.get_mut(entry_idx) {
                        entry.captured_count += 1;
                        entry.captured_paths.push(artifact.path.clone());
                    }
                    guard.1.push(WishlistFulfillment {
                        entry_id,
                        station_name: self.station_name.clone(),
                        artist: artist.clone(),
                        title: title.clone(),
                        genre: self.genre.clone(),
                        path: artifact.path.clone(),
                        bytes_written: artifact.bytes_written,
                    });
                }
                if cfg.wishlist_only {
                    self.tracks.push(artifact);
                    self.next_track_num += 1;
                }
            }
        }

        if !cfg.wishlist_only {
            let station_dir = match self.station_dir.as_ref() {
                Some(d) => d.clone(),
                None => {
                    let safe_station = sanitize_radio_segment(&self.station_name, "Radio Station");
                    let dir = cfg.output_root.join("Radio").join(&safe_station);
                    ensure_safe_output_dir(&dir, "radio station")?;
                    self.station_dir = Some(dir.clone());
                    dir
                }
            };
            let artifact = write_and_tag_radio_track(
                &station_dir,
                &self.station_name,
                &self.genre,
                self.ext,
                self.next_track_num,
                &artist,
                &title,
                &self.current_buf,
                cfg.write_tags,
                split_reason,
            )?;
            self.tracks.push(artifact);
            self.next_track_num += 1;
        } else if !matched_wishlist {
            // Discards non-matching audio bytes in wishlist_only mode.
        }
        self.current_buf.clear();
        Ok(())
    }

    fn feed_icy_bytes(
        &mut self,
        mut bytes: &[u8],
        cfg: &RadioCaptureConfig,
        wishlist_shared: Option<&Arc<Mutex<(SongWishlist, Vec<WishlistFulfillment>)>>>,
    ) -> R<bool> {
        let max_bytes = cfg.max_bytes_per_station.unwrap_or(usize::MAX);
        let max_tracks = cfg.max_tracks_per_station.unwrap_or(usize::MAX);
        let metaint = self.icy_metaint.unwrap_or(8192);
        while !bytes.is_empty() {
            if self.total_audio_bytes >= max_bytes || self.tracks.len() >= max_tracks {
                return Ok(true);
            }
            let phase = match &mut self.phase {
                MuxRadioPhase::StreamingIcy { icy_phase, .. } => icy_phase,
                _ => return Ok(true),
            };
            match phase {
                MuxIcyPhase::Audio { remaining } => {
                    let room = max_bytes - self.total_audio_bytes;
                    let take = bytes.len().min(*remaining).min(room);
                    self.current_buf.extend_from_slice(&bytes[..take]);
                    self.total_audio_bytes += take;
                    *remaining -= take;
                    bytes = &bytes[take..];
                    if *remaining == 0 {
                        *phase = MuxIcyPhase::MetaLen;
                    }
                }
                MuxIcyPhase::MetaLen => {
                    let meta_len = usize::from(bytes[0]) * 16;
                    bytes = &bytes[1..];
                    if meta_len == 0 {
                        *phase = MuxIcyPhase::Audio { remaining: metaint };
                    } else {
                        *phase = MuxIcyPhase::MetaBody {
                            remaining: meta_len,
                            buf: Vec::with_capacity(meta_len),
                        };
                    }
                }
                MuxIcyPhase::MetaBody { remaining, buf } => {
                    let take = bytes.len().min(*remaining);
                    buf.extend_from_slice(&bytes[..take]);
                    *remaining -= take;
                    bytes = &bytes[take..];
                    if *remaining == 0 {
                        let meta_done = std::mem::take(buf);
                        *phase = MuxIcyPhase::Audio { remaining: metaint };
                        if let Some(new_title) = parse_icy_stream_title_value(&meta_done) {
                            if !self.current_title.is_empty()
                                && new_title != self.current_title
                                && !self.current_buf.is_empty()
                            {
                                self.emit_track(cfg, "icy_stream_title", wishlist_shared)?;
                            }
                            self.current_title = new_title;
                        }
                    }
                }
            }
        }
        Ok(self.total_audio_bytes >= max_bytes || self.tracks.len() >= max_tracks)
    }

    fn poll_once(
        &mut self,
        cfg: &RadioCaptureConfig,
        stop: &AtomicBool,
        active_now: &AtomicUsize,
        wishlist_shared: Option<&Arc<Mutex<(SongWishlist, Vec<WishlistFulfillment>)>>>,
    ) -> bool {
        if matches!(self.phase, MuxRadioPhase::Done) {
            return false;
        }
        if stop.load(Ordering::Relaxed) || self.last_activity.elapsed() > cfg.timeout {
            self.close_socket(active_now);
            return false;
        }
        let mut scratch = [0u8; 4096];
        let read_res = match self.sock.as_mut() {
            Some(s) => s.read(&mut scratch),
            None => {
                self.close_socket(active_now);
                return false;
            }
        };
        match read_res {
            Ok(0) => {
                self.close_socket(active_now);
                true
            }
            Ok(n) => {
                self.last_activity = Instant::now();
                let incoming = &scratch[..n];
                let step_res: R<bool> = match &mut self.phase {
                    MuxRadioPhase::ReadingHeaders { buf } => {
                        buf.extend_from_slice(incoming);
                        if buf.len() > 32 * 1024 {
                            Err("Radio stream HTTP response headers exceeded 32 KiB".into())
                        } else if let Some(header_end) =
                            buf.windows(4).position(|w| w == b"\r\n\r\n")
                        {
                            let head_text =
                                String::from_utf8_lossy(&buf[..header_end]).into_owned();
                            let leftover = buf[header_end + 4..].to_vec();
                            let mut lines = head_text.split("\r\n");
                            let status_line = lines.next().unwrap_or("");
                            let status_code = status_line
                                .split_whitespace()
                                .nth(1)
                                .and_then(|tok| tok.parse::<u16>().ok())
                                .unwrap_or(0);
                            if !(200..300).contains(&status_code) {
                                Err(format!(
                                    "Radio stream {} returned HTTP status {status_code} ({status_line})",
                                    self.spec.url
                                ))
                            } else {
                                let mut icy_name = None;
                                let mut icy_genre = None;
                                let mut icy_metaint = None;
                                let mut content_type = String::from("audio/mpeg");
                                for line in lines {
                                    if let Some((k, v)) = line.split_once(':') {
                                        let key = k.trim().to_ascii_lowercase();
                                        let val = v.trim();
                                        match key.as_str() {
                                            "icy-name" if !val.is_empty() => {
                                                icy_name = Some(val.to_owned())
                                            }
                                            "icy-genre" if !val.is_empty() => {
                                                icy_genre = Some(val.to_owned())
                                            }
                                            "icy-metaint" => {
                                                icy_metaint =
                                                    val.parse::<usize>().ok().filter(|&m| m > 0);
                                            }
                                            "content-type" if !val.is_empty() => {
                                                content_type = val.to_owned()
                                            }
                                            _ => {}
                                        }
                                    }
                                }
                                self.station_name = self
                                    .spec
                                    .station_name
                                    .as_deref()
                                    .filter(|s| !s.trim().is_empty())
                                    .map(str::to_owned)
                                    .or(icy_name)
                                    .unwrap_or_else(|| {
                                        sanitize_radio_segment(&self.parsed.host, "Radio Station")
                                    });
                                self.genre = self
                                    .spec
                                    .genre
                                    .as_deref()
                                    .filter(|s| !s.trim().is_empty())
                                    .map(str::to_owned)
                                    .or(icy_genre)
                                    .unwrap_or_else(|| "Radio".to_owned());
                                self.content_type = content_type;
                                self.icy_metaint = icy_metaint;
                                self.ext = radio_extension_for_content_type(
                                    &self.content_type,
                                    &self.parsed.path,
                                );
                                if let Some(mi) = icy_metaint {
                                    self.phase = MuxRadioPhase::StreamingIcy {
                                        icy_phase: MuxIcyPhase::Audio { remaining: mi },
                                    };
                                    self.feed_icy_bytes(&leftover, cfg, wishlist_shared)
                                } else {
                                    self.phase = MuxRadioPhase::StreamingRaw;
                                    let max_bytes = cfg.max_bytes_per_station.unwrap_or(usize::MAX);
                                    let take = leftover
                                        .len()
                                        .min(max_bytes.saturating_sub(self.total_audio_bytes));
                                    self.current_buf.extend_from_slice(&leftover[..take]);
                                    self.total_audio_bytes += take;
                                    Ok(self.total_audio_bytes >= max_bytes)
                                }
                            }
                        } else {
                            Ok(false)
                        }
                    }
                    MuxRadioPhase::StreamingIcy { .. } => {
                        self.feed_icy_bytes(incoming, cfg, wishlist_shared)
                    }
                    MuxRadioPhase::StreamingRaw => {
                        let max_bytes = cfg.max_bytes_per_station.unwrap_or(usize::MAX);
                        let take = incoming
                            .len()
                            .min(max_bytes.saturating_sub(self.total_audio_bytes));
                        self.current_buf.extend_from_slice(&incoming[..take]);
                        self.total_audio_bytes += take;
                        Ok(self.total_audio_bytes >= max_bytes)
                    }
                    MuxRadioPhase::Done => Ok(true),
                };
                match step_res {
                    Ok(true) => self.close_socket(active_now),
                    Ok(false) => {}
                    Err(e) => {
                        self.error = Some(e);
                        self.close_socket(active_now);
                    }
                }
                true
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => false,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => true,
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::TimedOut
                        | std::io::ErrorKind::UnexpectedEof
                        | std::io::ErrorKind::ConnectionReset
                        | std::io::ErrorKind::ConnectionAborted
                ) =>
            {
                self.close_socket(active_now);
                true
            }
            Err(e) => {
                self.error = Some(format!("Read radio stream {}: {e}", self.spec.url));
                self.close_socket(active_now);
                true
            }
        }
    }

    fn finalize(
        mut self,
        cfg: &RadioCaptureConfig,
        active_now: &AtomicUsize,
        wishlist_shared: Option<&Arc<Mutex<(SongWishlist, Vec<WishlistFulfillment>)>>>,
    ) -> R<RadioStationSummary> {
        self.close_socket(active_now);
        if let Some(err) = self.error {
            return Err(err);
        }
        let max_tracks = cfg.max_tracks_per_station.unwrap_or(usize::MAX);
        if !self.current_buf.is_empty() && self.tracks.len() < max_tracks {
            if self.icy_metaint.is_some() {
                let reason = if self.current_title.is_empty() {
                    "stream_end"
                } else {
                    "icy_stream_title"
                };
                self.emit_track(cfg, reason, wishlist_shared)?;
            } else if !cfg.wishlist_only {
                let safe_station = sanitize_radio_segment(&self.station_name, "Radio Station");
                let station_dir = cfg.output_root.join("Radio").join(&safe_station);
                ensure_safe_output_dir(&station_dir, "radio station")?;
                self.station_dir = Some(station_dir.clone());
                let raw_path = station_dir.join(format!("_session_capture.{}", self.ext));
                write_bytes_exclusive(&raw_path, &self.current_buf, "raw radio capture")?;
                let mut split_ok = false;
                if cfg.silence_split_fallback {
                    let split_req = serde_json::json!({
                        "action": "split",
                        "input": raw_path.display().to_string(),
                        "output_dir": station_dir.display().to_string(),
                        "output_format": "source",
                        "write_tags": cfg.write_tags,
                        "track_sheet": false,
                        "tags": {
                            "artist": self.station_name,
                            "album": self.station_name,
                            "genre": self.genre,
                        }
                    });
                    if let Ok(resp) = crate::audio_track_splitter::operation(&split_req) {
                        if let Some(arr) = resp.get("tracks").and_then(|v| v.as_array()) {
                            for (idx, item) in arr.iter().take(max_tracks).enumerate() {
                                if let Some(p_str) = item.get("output").and_then(|v| v.as_str()) {
                                    let p = PathBuf::from(p_str);
                                    let bytes_written =
                                        fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                                    self.tracks.push(RadioTrackArtifact {
                                        track_number: idx + 1,
                                        artist: self.station_name.clone(),
                                        title: item
                                            .get("title")
                                            .and_then(|v| v.as_str())
                                            .unwrap_or("Track")
                                            .to_owned(),
                                        album: self.station_name.clone(),
                                        genre: self.genre.clone(),
                                        path: p,
                                        bytes_written,
                                        tagged: cfg.write_tags,
                                        split_reason: "acoustic_silence_fade".into(),
                                    });
                                }
                            }
                            split_ok = !self.tracks.is_empty();
                            if split_ok {
                                let _ = fs::remove_file(&raw_path);
                            }
                        }
                    }
                }
                if !split_ok {
                    let _ = fs::remove_file(&raw_path);
                    let title = format!("{} Capture", self.station_name);
                    let artifact = write_and_tag_radio_track(
                        &station_dir,
                        &self.station_name,
                        &self.genre,
                        self.ext,
                        1,
                        &self.station_name,
                        &title,
                        &self.current_buf,
                        cfg.write_tags,
                        "continuous_stream",
                    )?;
                    self.tracks.push(artifact);
                }
            }
        }

        let bytes_written: u64 = self.tracks.iter().map(|t| t.bytes_written).sum();
        let track_sheet = if cfg.write_track_sheet && !self.tracks.is_empty() {
            if let Some(ref station_dir) = self.station_dir {
                let sheet_path = station_dir.join("tracks.json");
                let payload = serde_json::json!({
                    "station": self.station_name,
                    "url": self.spec.url,
                    "genre": self.genre,
                    "content_type": self.content_type,
                    "icy_metaint": self.icy_metaint,
                    "tracks": self.tracks.iter().map(|t| serde_json::json!({
                        "track_number": t.track_number,
                        "artist": t.artist,
                        "title": t.title,
                        "album": t.album,
                        "genre": t.genre,
                        "path": t.path.display().to_string(),
                        "bytes_written": t.bytes_written,
                        "tagged": t.tagged,
                        "split_reason": t.split_reason,
                    })).collect::<Vec<_>>(),
                });
                let text = serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?;
                write_bytes_exclusive(&sheet_path, text.as_bytes(), "radio track sheet")?;
                Some(sheet_path)
            } else {
                None
            }
        } else {
            None
        };

        Ok(RadioStationSummary {
            url: self.spec.url,
            station_name: self.station_name,
            genre: self.genre,
            content_type: self.content_type,
            icy_metaint: self.icy_metaint,
            tracks: self.tracks,
            track_sheet,
            bytes_written,
        })
    }
}

/// Capture dozens or 100+ internet radio / audio streams truly simultaneously
/// across bounded CPU worker threads using sharded non-blocking socket multiplexing,
/// with deterministic station ordering.
pub fn capture_parallel_radio_streams(
    stations: &[RadioStationSpec],
    cfg: &RadioCaptureConfig,
    stop: &AtomicBool,
) -> R<ParallelRadioSummary> {
    capture_parallel_radio_streams_with_wishlist(stations, cfg, None, stop)
}

/// Capture 100+ simultaneous live radio streams with optional wanted-song wishlist
/// matching, cross-station deduplication, and `wishlist_only` filtering.
pub fn capture_parallel_radio_streams_with_wishlist(
    stations: &[RadioStationSpec],
    cfg: &RadioCaptureConfig,
    wishlist: Option<&mut SongWishlist>,
    stop: &AtomicBool,
) -> R<ParallelRadioSummary> {
    if stations.is_empty() {
        return Err("At least one radio station URL is required".into());
    }
    let hw_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2)
        .max(1);
    // Respect `radio.max_parallel_stations` as the hard upper bound on
    // simultaneously open radio sockets while scheduling across bounded CPU
    // workers (`workers_used <= min(max_concurrent, hw_threads.max(2))`).
    let max_concurrent = cfg.max_parallel_stations.max(1).min(stations.len());
    let workers_used = max_concurrent.min(hw_threads.max(2)).max(1);
    let base_slots = max_concurrent / workers_used;
    let extra_slots = max_concurrent % workers_used;

    let next_station = AtomicUsize::new(0);
    let active_now = Arc::new(AtomicUsize::new(0));
    let peak_active = Arc::new(AtomicUsize::new(0));
    let wishlist_shared = wishlist.as_ref().map(|w| {
        Arc::new(Mutex::new((
            (*w).clone(),
            Vec::<WishlistFulfillment>::new(),
        )))
    });

    let mut results: Vec<Option<R<RadioStationSummary>>> =
        (0..stations.len()).map(|_| None).collect();
    let results_mu = Mutex::new(&mut results);

    std::thread::scope(|scope| {
        for worker_idx in 0..workers_used {
            let slot_cap = base_slots + usize::from(worker_idx < extra_slots);
            let next_ref = &next_station;
            let active_c = active_now.clone();
            let peak_c = peak_active.clone();
            let wl_c = wishlist_shared.clone();
            let res_ref = &results_mu;
            scope.spawn(move || {
                // Bounded dynamic multiplexer: each worker holds at most `slot_cap`
                // live sockets (`sum(slot_cap) == max_concurrent`), refilling freed
                // slots from the shared station queue until every station completes.
                let mut live: Vec<MuxRadioSession> = Vec::with_capacity(slot_cap);
                let mut exhausted = false;
                loop {
                    // Phase 1: fill available concurrency slots up to `slot_cap`.
                    while !exhausted && live.len() < slot_cap {
                        if stop.load(Ordering::Relaxed) {
                            exhausted = true;
                            break;
                        }
                        let idx = next_ref.fetch_add(1, Ordering::AcqRel);
                        if idx >= stations.len() {
                            exhausted = true;
                            break;
                        }
                        let spec = stations[idx].clone();
                        match MuxRadioSession::open(idx, spec, cfg, &active_c, &peak_c) {
                            Ok(sess) => live.push(sess),
                            Err(e) => {
                                if let Ok(mut guard) = res_ref.lock() {
                                    guard[idx] = Some(Err(e));
                                }
                            }
                        }
                    }
                    if live.is_empty() {
                        break;
                    }
                    // Phase 2: non-blocking multiplexed poll across all live sockets in this worker.
                    let mut any_progress = false;
                    let mut any_done = false;
                    for sess in &mut live {
                        if !matches!(sess.phase, MuxRadioPhase::Done) {
                            if sess.poll_once(cfg, stop, &active_c, wl_c.as_ref()) {
                                any_progress = true;
                            }
                        }
                        if matches!(sess.phase, MuxRadioPhase::Done) {
                            any_done = true;
                        }
                    }
                    // Phase 3: immediately finalize finished sessions to free slots for
                    // queued stations without ever exceeding `max_concurrent`.
                    if any_done {
                        let mut remaining = Vec::with_capacity(live.len());
                        for sess in live {
                            if matches!(sess.phase, MuxRadioPhase::Done) {
                                let idx = sess.idx;
                                let summary = sess.finalize(cfg, &active_c, wl_c.as_ref());
                                if let Ok(mut guard) = res_ref.lock() {
                                    guard[idx] = Some(summary);
                                }
                            } else {
                                remaining.push(sess);
                            }
                        }
                        live = remaining;
                        continue;
                    }
                    if !any_progress {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                }
            });
        }
    });

    let wishlist_matches = if let Some(wl_arc) = wishlist_shared {
        let guard = wl_arc
            .lock()
            .map_err(|_| "Wishlist lock failed".to_string())?;
        if let Some(orig) = wishlist {
            *orig = guard.0.clone();
        }
        guard.1.clone()
    } else {
        Vec::new()
    };

    let mut ordered = Vec::with_capacity(stations.len());
    for (idx, slot) in results.into_iter().enumerate() {
        let summary = match slot {
            Some(res) => res?,
            None if stop.load(Ordering::Relaxed) => RadioStationSummary {
                url: stations[idx].url.clone(),
                station_name: stations[idx]
                    .station_name
                    .clone()
                    .unwrap_or_else(|| format!("Station {}", idx + 1)),
                genre: stations[idx]
                    .genre
                    .clone()
                    .unwrap_or_else(|| "Radio".to_owned()),
                content_type: String::new(),
                icy_metaint: None,
                tracks: Vec::new(),
                track_sheet: None,
                bytes_written: 0,
            },
            None => {
                return Err(format!(
                    "Radio capture worker missing result for station {}",
                    idx + 1
                ));
            }
        };
        ordered.push(summary);
    }
    let total_tracks = ordered.iter().map(|s| s.tracks.len()).sum();
    let total_bytes = ordered.iter().map(|s| s.bytes_written).sum();
    Ok(ParallelRadioSummary {
        stations: ordered,
        total_tracks,
        total_bytes,
        workers_used,
        peak_simultaneous_stations: peak_active.load(Ordering::Acquire),
        wishlist_matches,
    })
}

// ---------------------------------------------------------------------------
// 100,000+ Station Radio Directory & Indexed Search Catalog
// ---------------------------------------------------------------------------

/// One station entry in the local or imported internet radio directory.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RadioCatalogEntry {
    pub id: String,
    pub name: String,
    pub url: String,
    #[serde(default)]
    pub genre: String,
    #[serde(default)]
    pub country: String,
    #[serde(default)]
    pub language: String,
    #[serde(default)]
    pub codec: String,
    #[serde(default)]
    pub bitrate_kbps: u32,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub favorite: bool,
    #[serde(default)]
    pub homepage: Option<String>,
}

/// Filter & full-text search query over `RadioStationCatalog`.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct RadioCatalogQuery {
    pub query: Option<String>,
    pub genre: Option<String>,
    pub country: Option<String>,
    pub language: Option<String>,
    pub codec: Option<String>,
    pub min_bitrate_kbps: Option<u32>,
    #[serde(default)]
    pub favorites_only: bool,
    pub limit: Option<usize>,
    pub offset: Option<usize>,
}

/// High-scale pure-Rust radio station directory supporting 100,000+ stations,
/// M3U/PLS/XSPF/Icecast-XML/JSON import, favorites, and inverted-index search.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct RadioStationCatalog {
    pub entries: Vec<RadioCatalogEntry>,
    #[serde(skip)]
    token_index: HashMap<String, Vec<usize>>,
    #[serde(skip)]
    indexed_len: usize,
}

fn catalog_tokens(s: &str) -> Vec<String> {
    s.split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.len() >= 2)
        .map(|t| t.to_ascii_lowercase())
        .collect()
}

fn parse_m3u_attr(line: &str, key: &str) -> Option<String> {
    let needle = format!("{key}=\"");
    let start = line.find(&needle)? + needle.len();
    let rest = &line[start..];
    let end = rest.find('"')?;
    let val = rest[..end].trim();
    (!val.is_empty()).then(|| val.to_owned())
}

fn xml_unescape_radio(s: &str) -> String {
    let mut out = s
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'");
    while let Some(pos) = out.find("&#") {
        let rest = &out[pos + 2..];
        let Some(semi) = rest.find(';') else {
            break;
        };
        let code_str = &rest[..semi];
        let ch_opt = if let Some(hex) = code_str
            .strip_prefix('x')
            .or_else(|| code_str.strip_prefix('X'))
        {
            u32::from_str_radix(hex, 16).ok().and_then(char::from_u32)
        } else {
            code_str.parse::<u32>().ok().and_then(char::from_u32)
        };
        if let Some(ch) = ch_opt {
            let mut buf = [0u8; 4];
            let repl = ch.encode_utf8(&mut buf);
            out.replace_range(pos..pos + 2 + semi + 1, repl);
        } else {
            break;
        }
    }
    out
}

fn strip_cdata(raw: &str) -> &str {
    let t = raw.trim();
    if let Some(inner) = t
        .strip_prefix("<![CDATA[")
        .and_then(|r| r.strip_suffix("]]>"))
    {
        inner.trim()
    } else {
        t
    }
}

fn extract_xml_tag(xml: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let lower = xml.to_ascii_lowercase();
    let open_l = open.to_ascii_lowercase();
    let close_l = close.to_ascii_lowercase();
    let mut search_from = 0usize;
    while let Some(rel) = lower[search_from..].find(&open_l) {
        let start = search_from + rel;
        let after_name = start + open_l.len();
        let next_b = xml.as_bytes().get(after_name).copied().unwrap_or(0);
        if next_b != b'>' && !next_b.is_ascii_whitespace() && next_b != b'/' {
            search_from = after_name;
            continue;
        }
        let gt_rel = xml[after_name..].find('>')?;
        let gt_pos = after_name + gt_rel;
        if xml.as_bytes().get(gt_pos.saturating_sub(1)) == Some(&b'/') {
            return None;
        }
        let content_start = gt_pos + 1;
        let end_rel = lower[content_start..].find(&close_l)?;
        let raw = &xml[content_start..content_start + end_rel];
        return Some(xml_unescape_radio(strip_cdata(raw)));
    }
    None
}

fn extract_xml_blocks<'a>(xml: &'a str, tag: &str) -> Vec<&'a str> {
    let lower = xml.to_ascii_lowercase();
    let open_l = format!("<{}", tag.to_ascii_lowercase());
    let close_l = format!("</{}>", tag.to_ascii_lowercase());
    let mut out = Vec::new();
    let mut pos = 0usize;
    while let Some(rel) = lower[pos..].find(&open_l) {
        let start = pos + rel;
        let after_name = start + open_l.len();
        let next_b = xml.as_bytes().get(after_name).copied().unwrap_or(0);
        if next_b != b'>' && !next_b.is_ascii_whitespace() {
            pos = after_name;
            continue;
        }
        let Some(gt_rel) = xml[after_name..].find('>') else {
            break;
        };
        let body_start = after_name + gt_rel + 1;
        let Some(end_rel) = lower[body_start..].find(&close_l) else {
            break;
        };
        let body_end = body_start + end_rel;
        out.push(&xml[body_start..body_end]);
        pos = body_end + close_l.len();
    }
    out
}

fn extract_xml_attr(tag_text: &str, attr: &str) -> Option<String> {
    let lower = tag_text.to_ascii_lowercase();
    let needle = format!("{}=", attr.to_ascii_lowercase());
    let mut search = 0usize;
    while let Some(rel) = lower[search..].find(&needle) {
        let idx = search + rel;
        if idx > 0 {
            let prev = tag_text.as_bytes()[idx - 1];
            if !prev.is_ascii_whitespace() && prev != b'<' {
                search = idx + needle.len();
                continue;
            }
        }
        let val_start = idx + needle.len();
        let rest = &tag_text[val_start..];
        let quote = rest.as_bytes().first().copied()?;
        if quote == b'"' || quote == b'\'' {
            let inner = &rest[1..];
            let end = inner.find(quote as char)?;
            return Some(xml_unescape_radio(inner[..end].trim()));
        }
        search = val_start;
    }
    None
}

/// Returns true when a radio catalog URL uses an `http://` or `https://`
/// scheme with a real host (rejecting RFC 2606 `.invalid` placeholder hosts
/// that can never be resolved or captured).
pub fn is_capturable_radio_url(url: &str) -> bool {
    let Ok(parsed) = ParsedUrl::parse(url) else {
        return false;
    };
    if !matches!(parsed.scheme.as_str(), "http" | "https") {
        return false;
    }
    let host = parsed
        .host
        .trim_start_matches('[')
        .trim_end_matches(']')
        .trim_end_matches('.')
        .to_ascii_lowercase();
    !host.is_empty() && host != "invalid" && !host.ends_with(".invalid")
}

impl RadioStationCatalog {
    /// Load a persisted radio station catalog from disk. When no catalog file
    /// has been imported yet, returns an honest empty catalog rather than
    /// fabricating unreachable placeholder stations.
    pub fn load_from_path(path: &Path) -> R<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("read radio catalog {}: {e}", path.display()))?;
        let mut cat: Self = serde_json::from_str(&raw)
            .map_err(|e| format!("parse radio catalog {}: {e}", path.display()))?;
        cat.entries.retain(|e| is_capturable_radio_url(&e.url));
        cat.rebuild_index();
        Ok(cat)
    }

    pub fn save_to_path(&self, path: &Path) -> R<()> {
        let json = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        write_json_state_atomic(path, &json, "radio catalog")
    }

    fn index_entry(&mut self, idx: usize) {
        let entry = &self.entries[idx];
        let mut seen = HashSet::new();
        for field in [
            entry.name.as_str(),
            entry.genre.as_str(),
            entry.country.as_str(),
            entry.language.as_str(),
            entry.codec.as_str(),
        ]
        .into_iter()
        .chain(entry.tags.iter().map(String::as_str))
        {
            for tok in catalog_tokens(field) {
                if seen.insert(tok.clone()) {
                    self.token_index.entry(tok).or_default().push(idx);
                }
            }
        }
    }

    pub fn rebuild_index(&mut self) {
        self.token_index.clear();
        for idx in 0..self.entries.len() {
            self.index_entry(idx);
        }
        self.indexed_len = self.entries.len();
    }

    fn ensure_index(&mut self) {
        if self.indexed_len < self.entries.len() {
            for idx in self.indexed_len..self.entries.len() {
                self.index_entry(idx);
            }
            self.indexed_len = self.entries.len();
        } else if self.indexed_len > self.entries.len() {
            self.rebuild_index();
        }
    }

    pub fn add_or_update(&mut self, mut entry: RadioCatalogEntry) -> usize {
        if entry.id.trim().is_empty() {
            entry.id = format!("station-{}", self.entries.len() + 1);
        }
        if let Some(pos) = self
            .entries
            .iter()
            .position(|e| e.id == entry.id || e.url == entry.url)
        {
            self.entries[pos] = entry;
            self.rebuild_index();
            pos
        } else {
            let idx = self.entries.len();
            self.entries.push(entry);
            self.index_entry(idx);
            self.indexed_len = self.entries.len();
            idx
        }
    }

    pub fn set_favorite(&mut self, id_or_url: &str, favorite: bool) -> bool {
        if let Some(entry) = self
            .entries
            .iter_mut()
            .find(|e| e.id == id_or_url || e.url == id_or_url)
        {
            entry.favorite = favorite;
            true
        } else {
            false
        }
    }

    /// Import stations from M3U/M3U8, PLS, XSPF, Icecast YP XML, or JSON/NDJSON directory text.
    pub fn import_text(&mut self, text: &str) -> R<usize> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(0);
        }
        let mut parsed = Vec::<RadioCatalogEntry>::new();
        if trimmed.to_ascii_lowercase().starts_with("[playlist]")
            || trimmed.to_ascii_lowercase().contains("\n[playlist]")
        {
            // Shoutcast PLS format (`File1=...`, `Title1=...`)
            let mut files: BTreeMap<usize, String> = BTreeMap::new();
            let mut titles: BTreeMap<usize, String> = BTreeMap::new();
            for line in trimmed.lines() {
                if let Some((k, v)) = line.split_once('=') {
                    let kl = k.trim().to_ascii_lowercase();
                    let val = v.trim().to_owned();
                    if let Some(num) = kl
                        .strip_prefix("file")
                        .and_then(|n| n.parse::<usize>().ok())
                    {
                        files.insert(num, val);
                    } else if let Some(num) = kl
                        .strip_prefix("title")
                        .and_then(|n| n.parse::<usize>().ok())
                    {
                        titles.insert(num, val);
                    }
                }
            }
            for (num, url) in files {
                let name = titles
                    .get(&num)
                    .cloned()
                    .unwrap_or_else(|| format!("PLS Station {num}"));
                let codec = radio_extension_for_content_type("", &url).to_owned();
                parsed.push(RadioCatalogEntry {
                    id: format!("pls-{}", self.entries.len() + parsed.len() + 1),
                    name,
                    url,
                    genre: String::new(),
                    country: String::new(),
                    language: String::new(),
                    codec,
                    bitrate_kbps: 128,
                    tags: Vec::new(),
                    favorite: false,
                    homepage: None,
                });
            }
        } else if trimmed.starts_with('[') || trimmed.starts_with('{') {
            if let Ok(arr) = serde_json::from_str::<Vec<serde_json::Value>>(trimmed) {
                for (i, item) in arr.into_iter().enumerate() {
                    if let Some(entry) = Self::entry_from_json(&item, i) {
                        parsed.push(entry);
                    }
                }
            } else if let Ok(obj) = serde_json::from_str::<serde_json::Value>(trimmed) {
                if let Some(arr) = obj
                    .get("stations")
                    .or_else(|| obj.get("entries"))
                    .and_then(|v| v.as_array())
                {
                    for (i, item) in arr.iter().enumerate() {
                        if let Some(entry) = Self::entry_from_json(item, i) {
                            parsed.push(entry);
                        }
                    }
                } else if let Some(entry) = Self::entry_from_json(&obj, 0) {
                    parsed.push(entry);
                }
            } else {
                // NDJSON: one JSON object per line
                for (i, line) in trimmed.lines().enumerate() {
                    let l = line.trim();
                    if l.is_empty() {
                        continue;
                    }
                    if let Ok(item) = serde_json::from_str::<serde_json::Value>(l) {
                        if let Some(entry) = Self::entry_from_json(&item, i) {
                            parsed.push(entry);
                        }
                    }
                }
            }
        } else if trimmed.starts_with('<') {
            // Icecast YP XML `<entry>` or XSPF `<track>`
            let icecast_entries = extract_xml_blocks(trimmed, "entry");
            if !icecast_entries.is_empty() {
                for (i, block) in icecast_entries.into_iter().enumerate() {
                    let Some(url) = extract_xml_tag(block, "listen_url") else {
                        continue;
                    };
                    let name = extract_xml_tag(block, "server_name")
                        .unwrap_or_else(|| format!("Station {}", i + 1));
                    let genre = extract_xml_tag(block, "genre").unwrap_or_default();
                    let bitrate = extract_xml_tag(block, "bitrate")
                        .and_then(|b| b.parse::<u32>().ok())
                        .unwrap_or(128);
                    let stype = extract_xml_tag(block, "server_type").unwrap_or_default();
                    let codec = radio_extension_for_content_type(&stype, &url).to_owned();
                    parsed.push(RadioCatalogEntry {
                        id: format!("icecast-{}", self.entries.len() + parsed.len() + 1),
                        name,
                        url,
                        genre: genre.clone(),
                        country: String::new(),
                        language: String::new(),
                        codec,
                        bitrate_kbps: bitrate,
                        tags: catalog_tokens(&genre),
                        favorite: false,
                        homepage: None,
                    });
                }
            }
            let xspf_tracks = extract_xml_blocks(trimmed, "track");
            for (i, block) in xspf_tracks.into_iter().enumerate() {
                let Some(url) = extract_xml_tag(block, "location") else {
                    continue;
                };
                let name =
                    extract_xml_tag(block, "title").unwrap_or_else(|| format!("Station {}", i + 1));
                let genre = extract_xml_tag(block, "annotation").unwrap_or_default();
                let codec = radio_extension_for_content_type("", &url).to_owned();
                parsed.push(RadioCatalogEntry {
                    id: format!("xspf-{}", self.entries.len() + parsed.len() + 1),
                    name,
                    url,
                    genre: genre.clone(),
                    country: String::new(),
                    language: String::new(),
                    codec,
                    bitrate_kbps: 128,
                    tags: catalog_tokens(&genre),
                    favorite: false,
                    homepage: extract_xml_tag(block, "info"),
                });
            }
        } else {
            // M3U / M3U8 playlist (`#EXTINF:-1 group-title="..." tvg-country="...",Station Name`)
            let mut pending_name: Option<String> = None;
            let mut pending_genre = String::new();
            let mut pending_country = String::new();
            let mut pending_lang = String::new();
            for line in trimmed.lines() {
                let l = line.trim();
                if l.is_empty() {
                    continue;
                }
                if l.starts_with("#EXTINF:") {
                    pending_genre = parse_m3u_attr(l, "group-title").unwrap_or_default();
                    pending_country = parse_m3u_attr(l, "tvg-country").unwrap_or_default();
                    pending_lang = parse_m3u_attr(l, "tvg-language").unwrap_or_default();
                    if let Some((_, title)) = l.rsplit_once(',') {
                        let t = title.trim();
                        if !t.is_empty() {
                            pending_name = Some(t.to_owned());
                        }
                    }
                } else if !l.starts_with('#') {
                    let url = l.to_owned();
                    let name = pending_name.take().unwrap_or_else(|| {
                        format!("Station {}", self.entries.len() + parsed.len() + 1)
                    });
                    let codec = radio_extension_for_content_type("", &url).to_owned();
                    parsed.push(RadioCatalogEntry {
                        id: format!("m3u-{}", self.entries.len() + parsed.len() + 1),
                        name,
                        url,
                        genre: std::mem::take(&mut pending_genre),
                        country: std::mem::take(&mut pending_country),
                        language: std::mem::take(&mut pending_lang),
                        codec,
                        bitrate_kbps: 128,
                        tags: Vec::new(),
                        favorite: false,
                        homepage: None,
                    });
                }
            }
        }

        let mut existing_urls: HashSet<String> =
            self.entries.iter().map(|e| e.url.clone()).collect();
        let mut added = 0usize;
        for entry in parsed {
            if !is_capturable_radio_url(&entry.url) || !existing_urls.insert(entry.url.clone()) {
                continue;
            }
            let idx = self.entries.len();
            self.entries.push(entry);
            self.index_entry(idx);
            added += 1;
        }
        self.indexed_len = self.entries.len();
        Ok(added)
    }

    fn entry_from_json(item: &serde_json::Value, idx: usize) -> Option<RadioCatalogEntry> {
        let url = item
            .get("url_resolved")
            .or_else(|| item.get("url"))
            .or_else(|| item.get("stream_url"))
            .and_then(|v| v.as_str())?
            .trim()
            .to_owned();
        if url.is_empty() {
            return None;
        }
        let name = item
            .get("name")
            .or_else(|| item.get("title"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("Radio Station")
            .trim()
            .to_owned();
        let id = item
            .get("stationuuid")
            .or_else(|| item.get("id"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| format!("json-{}", idx + 1));
        let tags: Vec<String> = match item.get("tags") {
            Some(serde_json::Value::Array(arr)) => arr
                .iter()
                .filter_map(|v| v.as_str())
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .collect(),
            Some(serde_json::Value::String(s)) => s
                .split(',')
                .map(|t| t.trim().to_owned())
                .filter(|t| !t.is_empty())
                .collect(),
            _ => Vec::new(),
        };
        let genre = item
            .get("genre")
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .or_else(|| tags.first().cloned())
            .unwrap_or_default();
        let country = item
            .get("country")
            .or_else(|| item.get("countrycode"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_owned();
        let language = item
            .get("language")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_owned();
        let codec = item
            .get("codec")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.trim().to_ascii_lowercase())
            .unwrap_or_else(|| radio_extension_for_content_type("", &url).to_owned());
        let bitrate_kbps = item
            .get("bitrate_kbps")
            .or_else(|| item.get("bitrate"))
            .and_then(|v| v.as_u64())
            .unwrap_or(128) as u32;
        let favorite = item
            .get("favorite")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let homepage = item
            .get("homepage")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .map(str::to_owned);
        Some(RadioCatalogEntry {
            id,
            name,
            url,
            genre,
            country,
            language,
            codec,
            bitrate_kbps,
            tags,
            favorite,
            homepage,
        })
    }

    pub fn import_url(
        &mut self,
        url: &str,
        headers: &[(String, String)],
        timeout: Duration,
    ) -> R<usize> {
        let bytes = fetch_url(url, headers, timeout)?;
        let text = String::from_utf8_lossy(&bytes);
        self.import_text(&text)
    }

    /// Search across up to 100,000+ stations using the inverted token index plus
    /// structured genre/country/language/codec/min_bitrate/favorite filters.
    pub fn search(&mut self, query: &RadioCatalogQuery) -> (usize, Vec<RadioCatalogEntry>) {
        self.ensure_index();
        let mut query_tokens = Vec::new();
        for text_opt in [
            &query.query,
            &query.genre,
            &query.country,
            &query.language,
            &query.codec,
        ] {
            if let Some(t) = text_opt {
                query_tokens.extend(catalog_tokens(t));
            }
        }
        let candidates: Vec<usize> = if !query_tokens.is_empty() {
            // Intersect posting lists starting from the smallest posting list for O(min-posting) speed.
            let mut lists: Vec<&[usize]> = Vec::with_capacity(query_tokens.len());
            for tok in &query_tokens {
                if let Some(list) = self.token_index.get(tok) {
                    lists.push(list.as_slice());
                } else {
                    // Fallback substring match if user typed a prefix shorter than a full token.
                    lists.clear();
                    break;
                }
            }
            if !lists.is_empty() {
                lists.sort_by_key(|l| l.len());
                let mut acc = lists[0].to_vec();
                for list in &lists[1..] {
                    let mut next = Vec::with_capacity(acc.len().min(list.len()));
                    let (mut i, mut j) = (0usize, 0usize);
                    while i < acc.len() && j < list.len() {
                        match acc[i].cmp(&list[j]) {
                            std::cmp::Ordering::Equal => {
                                next.push(acc[i]);
                                i += 1;
                                j += 1;
                            }
                            std::cmp::Ordering::Less => i += 1,
                            std::cmp::Ordering::Greater => j += 1,
                        }
                    }
                    acc = next;
                    if acc.is_empty() {
                        break;
                    }
                }
                acc
            } else {
                (0..self.entries.len()).collect()
            }
        } else {
            (0..self.entries.len()).collect()
        };

        let contains_ci = |hay: &str, needle: &Option<String>| -> bool {
            let Some(n) = needle else {
                return true;
            };
            let nt = n.trim();
            nt.is_empty() || hay.to_ascii_lowercase().contains(&nt.to_ascii_lowercase())
        };
        let q_terms: Vec<String> = query
            .query
            .as_deref()
            .unwrap_or("")
            .split_whitespace()
            .map(|t| t.to_ascii_lowercase())
            .collect();

        let mut matched = Vec::new();
        for idx in candidates {
            let e = &self.entries[idx];
            if query.favorites_only && !e.favorite {
                continue;
            }
            if let Some(min_br) = query.min_bitrate_kbps {
                if e.bitrate_kbps < min_br {
                    continue;
                }
            }
            if !contains_ci(&e.genre, &query.genre) {
                continue;
            }
            if !contains_ci(&e.country, &query.country) {
                continue;
            }
            if !contains_ci(&e.language, &query.language) {
                continue;
            }
            if !contains_ci(&e.codec, &query.codec) {
                continue;
            }
            if !q_terms.is_empty() {
                let hay = format!(
                    "{} {} {} {} {} {}",
                    e.name,
                    e.genre,
                    e.country,
                    e.language,
                    e.codec,
                    e.tags.join(" ")
                )
                .to_ascii_lowercase();
                if !q_terms.iter().all(|term| hay.contains(term)) {
                    continue;
                }
            }
            matched.push(idx);
        }
        let total = matched.len();
        let offset = query.offset.unwrap_or(0);
        let limit = query.limit.unwrap_or(100);
        let page = matched
            .into_iter()
            .skip(offset)
            .take(limit)
            .map(|idx| self.entries[idx].clone())
            .collect();
        (total, page)
    }

    pub fn specs_for_entries(entries: &[RadioCatalogEntry]) -> Vec<RadioStationSpec> {
        entries
            .iter()
            .map(|e| RadioStationSpec {
                url: e.url.clone(),
                station_name: Some(e.name.clone()),
                genre: (!e.genre.is_empty()).then(|| e.genre.clone()),
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Podcast Subscriptions, Pure-Rust RSS 2.0 / Atom Parser & Episode Manager
// ---------------------------------------------------------------------------

/// One podcast episode parsed from an RSS 2.0 `<item>` or Atom `<entry>`.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RadioPodcastEpisode {
    pub guid: String,
    pub title: String,
    pub audio_url: String,
    #[serde(default)]
    pub content_type: String,
    #[serde(default)]
    pub published: String,
    #[serde(default)]
    pub duration: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub byte_length: u64,
    #[serde(default)]
    pub downloaded_path: Option<PathBuf>,
}

/// One subscribed podcast show with its parsed metadata and episodes.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RadioPodcastFeed {
    pub id: String,
    pub feed_url: String,
    pub title: String,
    #[serde(default)]
    pub author: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub language: String,
    #[serde(default)]
    pub category: String,
    #[serde(default)]
    pub image_url: Option<String>,
    #[serde(default)]
    pub episodes: Vec<RadioPodcastEpisode>,
}

/// Pure-Rust RSS 2.0 and Atom 1.0 podcast feed parser.
pub fn parse_podcast_feed_xml(feed_url: &str, xml: &str) -> R<RadioPodcastFeed> {
    let trimmed = xml.trim();
    if trimmed.is_empty() {
        return Err("Podcast feed XML is empty".into());
    }
    let lower = trimmed.to_ascii_lowercase();
    let is_atom = lower.contains("<feed") && !lower.contains("<channel");
    let mut episodes = Vec::new();

    let (title, author, description, language, category, image_url) = if is_atom {
        let header_end = lower.find("<entry").unwrap_or(trimmed.len());
        let header = &trimmed[..header_end];
        let title = extract_xml_tag(header, "title").unwrap_or_else(|| "Podcast".to_owned());
        let author = extract_xml_tag(header, "name")
            .or_else(|| extract_xml_tag(header, "author"))
            .unwrap_or_else(|| title.clone());
        let description = extract_xml_tag(header, "subtitle").unwrap_or_default();
        let image_url = extract_xml_tag(header, "logo").or_else(|| extract_xml_tag(header, "icon"));

        for (idx, block) in extract_xml_blocks(trimmed, "entry").into_iter().enumerate() {
            let ep_title =
                extract_xml_tag(block, "title").unwrap_or_else(|| format!("Episode {}", idx + 1));
            let published = extract_xml_tag(block, "published")
                .or_else(|| extract_xml_tag(block, "updated"))
                .unwrap_or_default();
            let desc = extract_xml_tag(block, "summary")
                .or_else(|| extract_xml_tag(block, "content"))
                .unwrap_or_default();
            let mut audio_url = String::new();
            let mut content_type = String::from("audio/mpeg");
            let mut byte_length = 0u64;
            let mut pos = 0usize;
            let b_lower = block.to_ascii_lowercase();
            while let Some(rel) = b_lower[pos..].find("<link") {
                let start = pos + rel;
                let Some(gt) = block[start..].find('>') else {
                    break;
                };
                let tag = &block[start..=start + gt];
                let rel_attr = extract_xml_attr(tag, "rel").unwrap_or_default();
                if rel_attr.eq_ignore_ascii_case("enclosure") {
                    if let Some(href) = extract_xml_attr(tag, "href") {
                        audio_url = href;
                        content_type = extract_xml_attr(tag, "type")
                            .unwrap_or_else(|| "audio/mpeg".to_owned());
                        byte_length = extract_xml_attr(tag, "length")
                            .and_then(|s| s.parse::<u64>().ok())
                            .unwrap_or(0);
                        break;
                    }
                }
                pos = start + gt + 1;
            }
            if audio_url.is_empty() {
                continue;
            }
            let guid = extract_xml_tag(block, "id").unwrap_or_else(|| audio_url.clone());
            episodes.push(RadioPodcastEpisode {
                guid,
                title: ep_title,
                audio_url,
                content_type,
                published,
                duration: extract_xml_tag(block, "itunes:duration").unwrap_or_default(),
                description: desc,
                byte_length,
                downloaded_path: None,
            });
        }
        (
            title,
            author,
            description,
            String::new(),
            "Podcast".to_owned(),
            image_url,
        )
    } else {
        let header_end = lower.find("<item").unwrap_or(trimmed.len());
        let header = &trimmed[..header_end];
        let title = extract_xml_tag(header, "title").unwrap_or_else(|| "Podcast".to_owned());
        let author = extract_xml_tag(header, "itunes:author")
            .or_else(|| extract_xml_tag(header, "managingEditor"))
            .unwrap_or_else(|| title.clone());
        let description = extract_xml_tag(header, "description").unwrap_or_default();
        let language = extract_xml_tag(header, "language").unwrap_or_default();
        let category = header
            .to_ascii_lowercase()
            .find("<itunes:category")
            .and_then(|pos| {
                let gt = header[pos..].find('>')?;
                extract_xml_attr(&header[pos..=pos + gt], "text")
            })
            .or_else(|| extract_xml_tag(header, "category"))
            .unwrap_or_else(|| "Podcast".to_owned());
        let image_url = header
            .to_ascii_lowercase()
            .find("<itunes:image")
            .and_then(|pos| {
                let gt = header[pos..].find('>')?;
                extract_xml_attr(&header[pos..=pos + gt], "href")
            })
            .or_else(|| extract_xml_tag(header, "url"));

        for (idx, block) in extract_xml_blocks(trimmed, "item").into_iter().enumerate() {
            let ep_title =
                extract_xml_tag(block, "title").unwrap_or_else(|| format!("Episode {}", idx + 1));
            let published = extract_xml_tag(block, "pubDate").unwrap_or_default();
            let duration = extract_xml_tag(block, "itunes:duration").unwrap_or_default();
            let desc = extract_xml_tag(block, "description")
                .or_else(|| extract_xml_tag(block, "itunes:summary"))
                .unwrap_or_default();
            let enc_pos = block.to_ascii_lowercase().find("<enclosure");
            let Some(pos) = enc_pos else {
                continue;
            };
            let Some(gt) = block[pos..].find('>') else {
                continue;
            };
            let enc_tag = &block[pos..=pos + gt];
            let Some(audio_url) = extract_xml_attr(enc_tag, "url") else {
                continue;
            };
            let content_type =
                extract_xml_attr(enc_tag, "type").unwrap_or_else(|| "audio/mpeg".to_owned());
            let byte_length = extract_xml_attr(enc_tag, "length")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
            let guid = extract_xml_tag(block, "guid").unwrap_or_else(|| audio_url.clone());
            episodes.push(RadioPodcastEpisode {
                guid,
                title: ep_title,
                audio_url,
                content_type,
                published,
                duration,
                description: desc,
                byte_length,
                downloaded_path: None,
            });
        }
        (title, author, description, language, category, image_url)
    };

    let id = sanitize_radio_segment(&title, "podcast")
        .to_ascii_lowercase()
        .replace(' ', "-");
    Ok(RadioPodcastFeed {
        id,
        feed_url: feed_url.to_owned(),
        title,
        author,
        description,
        language,
        category,
        image_url,
        episodes,
    })
}

/// Receipt for one downloaded and tagged podcast episode.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct PodcastDownloadArtifact {
    pub feed_id: String,
    pub show_title: String,
    pub guid: String,
    pub episode_title: String,
    pub path: PathBuf,
    pub bytes_written: u64,
    pub tagged: bool,
}

/// Persistent podcast subscription store supporting subscribe, unsubscribe,
/// GUID-deduplicated refresh, parallel bounded-worker episode download/tagging, and search.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct PodcastSubscriptionStore {
    pub feeds: Vec<RadioPodcastFeed>,
}

impl PodcastSubscriptionStore {
    pub fn load_from_path(path: &Path) -> R<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("read podcast store {}: {e}", path.display()))?;
        serde_json::from_str(&raw)
            .map_err(|e| format!("parse podcast store {}: {e}", path.display()))
    }

    pub fn save_to_path(&self, path: &Path) -> R<()> {
        let json = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        write_json_state_atomic(path, &json, "podcast store")
    }

    pub fn subscribe(
        &mut self,
        feed_url: &str,
        headers: &[(String, String)],
        timeout: Duration,
    ) -> R<RadioPodcastFeed> {
        let bytes = fetch_url(feed_url, headers, timeout)?;
        let xml = String::from_utf8_lossy(&bytes);
        let parsed = parse_podcast_feed_xml(feed_url, &xml)?;
        if let Some(existing) = self.feeds.iter_mut().find(|f| f.feed_url == feed_url) {
            let known: HashMap<String, Option<PathBuf>> = existing
                .episodes
                .iter()
                .map(|ep| (ep.guid.clone(), ep.downloaded_path.clone()))
                .collect();
            let mut merged = parsed.clone();
            for ep in &mut merged.episodes {
                if let Some(prev_path) = known.get(&ep.guid) {
                    ep.downloaded_path = prev_path.clone();
                }
            }
            *existing = merged.clone();
            Ok(merged)
        } else {
            self.feeds.push(parsed.clone());
            Ok(parsed)
        }
    }

    pub fn unsubscribe(&mut self, id_or_url: &str) -> bool {
        let before = self.feeds.len();
        self.feeds
            .retain(|f| f.id != id_or_url && f.feed_url != id_or_url);
        self.feeds.len() < before
    }

    /// Refresh all subscribed feeds and return `(feed_id, episode_guid)` for
    /// every newly discovered episode.
    pub fn refresh_all_collecting_new(
        &mut self,
        headers: &[(String, String)],
        timeout: Duration,
    ) -> R<Vec<(String, String)>> {
        let mut newly_found = Vec::new();
        for feed in &mut self.feeds {
            let bytes = fetch_url(&feed.feed_url, headers, timeout)?;
            let xml = String::from_utf8_lossy(&bytes);
            let updated = parse_podcast_feed_xml(&feed.feed_url, &xml)?;
            let known: HashSet<String> = feed.episodes.iter().map(|e| e.guid.clone()).collect();
            for ep in updated.episodes {
                if !known.contains(&ep.guid) {
                    newly_found.push((feed.id.clone(), ep.guid.clone()));
                    feed.episodes.push(ep);
                }
            }
        }
        Ok(newly_found)
    }

    /// Refresh all subscribed feeds and return total count of newly discovered episodes.
    pub fn refresh_all(&mut self, headers: &[(String, String)], timeout: Duration) -> R<usize> {
        Ok(self.refresh_all_collecting_new(headers, timeout)?.len())
    }

    /// Download un-downloaded podcast episodes across bounded CPU workers, tag them,
    /// and organize under `<output_root>/Podcasts/<Show>/<NN - Episode>.<ext>`.
    pub fn download_new_episodes(
        &mut self,
        feed_filter: Option<&str>,
        output_root: &Path,
        max_episodes: Option<usize>,
        write_tags: bool,
        headers: &[(String, String)],
        timeout: Duration,
    ) -> R<Vec<PodcastDownloadArtifact>> {
        self.download_new_episodes_matching(
            feed_filter,
            None,
            output_root,
            max_episodes,
            write_tags,
            headers,
            timeout,
        )
    }

    /// Download un-downloaded podcast episodes, optionally restricting to a set
    /// of `(feed_id, episode_guid)` pairs (used by `podcast.auto_download` on refresh).
    #[allow(clippy::too_many_arguments)]
    pub fn download_new_episodes_matching(
        &mut self,
        feed_filter: Option<&str>,
        only_guids: Option<&HashSet<(String, String)>>,
        output_root: &Path,
        max_episodes: Option<usize>,
        write_tags: bool,
        headers: &[(String, String)],
        timeout: Duration,
    ) -> R<Vec<PodcastDownloadArtifact>> {
        let mut jobs: Vec<(
            usize,
            usize,
            String,
            String,
            String,
            String,
            String,
            String,
            String,
        )> = Vec::new();
        for (fi, feed) in self.feeds.iter().enumerate() {
            if let Some(flt) = feed_filter {
                if feed.id != flt && feed.feed_url != flt && feed.title != flt {
                    continue;
                }
            }
            for (ei, ep) in feed.episodes.iter().enumerate() {
                if ep.downloaded_path.as_ref().is_some_and(|p| p.is_file()) {
                    continue;
                }
                if let Some(allowed) = only_guids {
                    if !allowed.contains(&(feed.id.clone(), ep.guid.clone())) {
                        continue;
                    }
                }
                jobs.push((
                    fi,
                    ei,
                    feed.id.clone(),
                    feed.title.clone(),
                    feed.author.clone(),
                    feed.category.clone(),
                    ep.guid.clone(),
                    ep.title.clone(),
                    ep.audio_url.clone(),
                ));
                if let Some(max_ep) = max_episodes {
                    if jobs.len() >= max_ep {
                        break;
                    }
                }
            }
            if let Some(max_ep) = max_episodes {
                if jobs.len() >= max_ep {
                    break;
                }
            }
        }
        if jobs.is_empty() {
            return Ok(Vec::new());
        }
        let hw_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2)
            .max(1);
        let workers = jobs.len().min(hw_threads.max(2));
        let next = AtomicUsize::new(0);
        let mut slots: Vec<Option<R<(usize, usize, PodcastDownloadArtifact)>>> =
            (0..jobs.len()).map(|_| None).collect();
        let slots_mu = Mutex::new(&mut slots);
        let jobs_ref = &jobs;
        let feeds_ref = &self.feeds;

        std::thread::scope(|scope| {
            for _ in 0..workers {
                let next_ref = &next;
                let slots_ref = &slots_mu;
                scope.spawn(move || loop {
                    let j = next_ref.fetch_add(1, Ordering::Relaxed);
                    if j >= jobs_ref.len() {
                        break;
                    }
                    let (
                        fi,
                        ei,
                        ref feed_id,
                        ref show_title,
                        ref author,
                        ref category,
                        ref guid,
                        ref ep_title,
                        ref audio_url,
                    ) = jobs_ref[j];
                    let ct = feeds_ref[fi].episodes[ei].content_type.as_str();
                    let res = (|| -> R<(usize, usize, PodcastDownloadArtifact)> {
                        let data = fetch_url(audio_url, headers, timeout)?;
                        let ext = radio_extension_for_content_type(ct, audio_url);
                        let safe_show = sanitize_radio_segment(show_title, "Podcast");
                        let show_dir = output_root.join("Podcasts").join(&safe_show);
                        ensure_safe_output_dir(&show_dir, "podcast show")?;
                        let safe_ep =
                            sanitize_radio_segment(ep_title, &format!("Episode {:02}", ei + 1));
                        let path = show_dir.join(format!("{:02} - {safe_ep}.{ext}", ei + 1));
                        let mut tagged = false;
                        if write_tags && matches!(ext, "mp3" | "aac") {
                            let id3 = build_id3v2_tag(
                                ep_title,
                                author,
                                show_title,
                                if category.is_empty() {
                                    "Podcast"
                                } else {
                                    category
                                },
                                ei + 1,
                            );
                            let mut combined = Vec::with_capacity(id3.len() + data.len());
                            combined.extend_from_slice(&id3);
                            combined.extend_from_slice(&data);
                            write_bytes_exclusive(&path, &combined, "podcast episode")?;
                            tagged = true;
                        } else {
                            write_bytes_exclusive(&path, &data, "podcast episode")?;
                        }
                        let bytes_written = fs::metadata(&path)
                            .map(|m| m.len())
                            .unwrap_or(data.len() as u64);
                        Ok((
                            fi,
                            ei,
                            PodcastDownloadArtifact {
                                feed_id: feed_id.clone(),
                                show_title: show_title.clone(),
                                guid: guid.clone(),
                                episode_title: ep_title.clone(),
                                path,
                                bytes_written,
                                tagged,
                            },
                        ))
                    })();
                    if let Ok(mut guard) = slots_ref.lock() {
                        guard[j] = Some(res);
                    }
                });
            }
        });

        let mut artifacts = Vec::with_capacity(jobs.len());
        for slot in slots {
            let (fi, ei, art) = slot.ok_or("Missing podcast download worker result")??;
            self.feeds[fi].episodes[ei].downloaded_path = Some(art.path.clone());
            artifacts.push(art);
        }
        Ok(artifacts)
    }

    pub fn search_episodes(
        &self,
        query: &str,
        show_filter: Option<&str>,
        limit: usize,
    ) -> Vec<(String, String, RadioPodcastEpisode)> {
        let terms: Vec<String> = query
            .split_whitespace()
            .map(|t| t.to_ascii_lowercase())
            .collect();
        let show_lc = show_filter.map(|s| s.trim().to_ascii_lowercase());
        let mut out = Vec::new();
        for feed in &self.feeds {
            if let Some(ref sf) = show_lc {
                if !sf.is_empty()
                    && !feed.title.to_ascii_lowercase().contains(sf)
                    && !feed.id.to_ascii_lowercase().contains(sf)
                {
                    continue;
                }
            }
            for ep in &feed.episodes {
                if !terms.is_empty() {
                    let hay = format!(
                        "{} {} {} {} {}",
                        feed.title, feed.author, feed.category, ep.title, ep.description
                    )
                    .to_ascii_lowercase();
                    if !terms.iter().all(|t| hay.contains(t)) {
                        continue;
                    }
                }
                out.push((feed.id.clone(), feed.title.clone(), ep.clone()));
                if out.len() >= limit {
                    return out;
                }
            }
        }
        out
    }
}

fn resolved_studio_data_dir() -> PathBuf {
    let mut ex = crate::overrides::ExtraSettings::default();
    if std::env::var_os("DISC_LIBRARY_DATA").is_none() {
        if let Ok(s) = fs::read_to_string(crate::overrides::default_data_dir().join("settings")) {
            ex.load_from_lines(s.lines().skip(16));
        }
    }
    crate::overrides::resolve_data_dir(&ex).value
}

/// Load persisted `studio.json` settings for radio and podcast operations,
/// falling back cleanly to registered defaults when absent and isolating
/// unrelated malformed entries so radio/podcast settings stay effective.
pub fn load_radio_podcast_settings() -> crate::settings_registry::SettingsRegistry {
    use crate::settings_registry::{SettingValue, SettingsRegistry};
    let path = resolved_studio_data_dir().join("studio.json");
    let Ok(raw) = fs::read_to_string(&path) else {
        return SettingsRegistry::new();
    };
    let Ok(doc) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return SettingsRegistry::new();
    };
    if let Ok(reg) = SettingsRegistry::from_json_value(&doc) {
        return reg;
    }
    let mut reg = SettingsRegistry::new();
    for (layer_name, is_override) in [("profile", false), ("overrides", true)] {
        let Some(obj) = doc.get(layer_name).and_then(|v| v.as_object()) else {
            continue;
        };
        for key in [
            "radio.wishlist_only",
            "radio.max_parallel_stations",
            "podcast.auto_download",
            "output.directory",
        ] {
            if let Some(val) = obj.get(key) {
                if let Some(desc) = reg.descriptor(key) {
                    if let Ok(parsed) = SettingValue::from_json(val, desc.kind) {
                        let _ = if is_override {
                            reg.set_user(key, parsed)
                        } else {
                            reg.set_profile(key, parsed)
                        };
                    }
                }
            }
        }
    }
    reg
}

/// Headless JSON operation entrypoint for parallel radio capture + song segmentation/tagging + wishlist.
/// Reads persisted `studio.json` settings (`radio.wishlist_only`, `radio.max_parallel_stations`).
pub fn radio_capture_operation(input: &serde_json::Value) -> R<serde_json::Value> {
    let reg = load_radio_podcast_settings();
    radio_capture_operation_with_settings(input, &reg)
}

/// Headless JSON operation entrypoint for parallel radio capture using an explicit
/// `SettingsRegistry` for `radio.wishlist_only` and `radio.max_parallel_stations`.
pub fn radio_capture_operation_with_settings(
    input: &serde_json::Value,
    reg: &crate::settings_registry::SettingsRegistry,
) -> R<serde_json::Value> {
    let out_dir = input
        .get("output_dir")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            reg.get_text("output.directory")
                .ok()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
        })
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
    let mut stations = Vec::new();
    if let Some(arr) = input.get("stations").and_then(|v| v.as_array()) {
        for entry in arr {
            if let Some(url) = entry.as_str() {
                stations.push(RadioStationSpec {
                    url: url.to_owned(),
                    station_name: None,
                    genre: None,
                });
            } else if let Some(url) = entry.get("url").and_then(|v| v.as_str()) {
                stations.push(RadioStationSpec {
                    url: url.to_owned(),
                    station_name: entry
                        .get("name")
                        .and_then(|v| v.as_str())
                        .map(str::to_owned),
                    genre: entry
                        .get("genre")
                        .and_then(|v| v.as_str())
                        .map(str::to_owned),
                });
            }
        }
    } else if let Some(url) = input.get("url").and_then(|v| v.as_str()) {
        stations.push(RadioStationSpec {
            url: url.to_owned(),
            station_name: input
                .get("name")
                .and_then(|v| v.as_str())
                .map(str::to_owned),
            genre: input
                .get("genre")
                .and_then(|v| v.as_str())
                .map(str::to_owned),
        });
    }
    if stations.is_empty() {
        return Err("radio_capture requires `url` or non-empty `stations` array".into());
    }
    let mut cfg = RadioCaptureConfig::from_settings(out_dir, reg);
    if let Some(mb) = input.get("max_bytes_per_station").and_then(|v| v.as_u64()) {
        cfg.max_bytes_per_station = Some(mb as usize);
    }
    if let Some(mt) = input.get("max_tracks_per_station").and_then(|v| v.as_u64()) {
        cfg.max_tracks_per_station = Some(mt as usize);
    }
    if let Some(mp) = input.get("max_parallel_stations") {
        if !mp.is_null() {
            let n = mp
                .as_u64()
                .ok_or("radio_capture `max_parallel_stations` must be a positive integer")?;
            if n == 0 {
                return Err(
                    "radio_capture `max_parallel_stations` must be greater than zero".into(),
                );
            }
            cfg.max_parallel_stations = n as usize;
        }
    }
    if let Some(wt) = input.get("write_tags").and_then(|v| v.as_bool()) {
        cfg.write_tags = wt;
    }
    if let Some(ws) = input.get("write_track_sheet").and_then(|v| v.as_bool()) {
        cfg.write_track_sheet = ws;
    }
    if let Some(wo) = input.get("wishlist_only").and_then(|v| v.as_bool()) {
        cfg.wishlist_only = wo;
    }
    let explicit_wishlist_path = input
        .get("wishlist_path")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from);
    let default_wishlist_path = default_radio_data_dir().join("radio_wishlist.json");
    let (wishlist_path, mut wishlist_opt): (Option<PathBuf>, Option<SongWishlist>) =
        if let Some(p) = explicit_wishlist_path {
            let wl = SongWishlist::load_from_path(&p)?;
            (Some(p), Some(wl))
        } else if let Some(arr) = input.get("wishlist").and_then(|v| v.as_array()) {
            let mut wl = SongWishlist::default();
            for (i, item) in arr.iter().enumerate() {
                if let Some(q) = item.as_str() {
                    wl.add_entry(WishlistEntry {
                        id: format!("wish-{}", i + 1),
                        artist: None,
                        title: None,
                        genre: None,
                        query: Some(q.to_owned()),
                        match_mode: WishlistMatchMode::Contains,
                        max_captures: 1,
                        captured_count: 0,
                        captured_paths: Vec::new(),
                    });
                } else if let Ok(entry) = serde_json::from_value::<WishlistEntry>(item.clone()) {
                    wl.add_entry(entry);
                }
            }
            (None, Some(wl))
        } else if default_wishlist_path.is_file() {
            let wl = SongWishlist::load_from_path(&default_wishlist_path)?;
            (Some(default_wishlist_path), Some(wl))
        } else {
            (None, None)
        };

    let stop = AtomicBool::new(false);
    let summary = capture_parallel_radio_streams_with_wishlist(
        &stations,
        &cfg,
        wishlist_opt.as_mut(),
        &stop,
    )?;
    if let (Some(ref p), Some(ref wl)) = (&wishlist_path, &wishlist_opt) {
        wl.save_to_path(p)?;
    }
    Ok(serde_json::json!({
        "workers_used": summary.workers_used,
        "max_parallel_stations": cfg.max_parallel_stations,
        "wishlist_only": cfg.wishlist_only,
        "peak_simultaneous_stations": summary.peak_simultaneous_stations,
        "total_tracks": summary.total_tracks,
        "total_bytes": summary.total_bytes,
        "wishlist_matches": summary.wishlist_matches,
        "stations": summary.stations.iter().map(|s| serde_json::json!({
            "url": s.url,
            "station_name": s.station_name,
            "genre": s.genre,
            "content_type": s.content_type,
            "icy_metaint": s.icy_metaint,
            "bytes_written": s.bytes_written,
            "track_sheet": s.track_sheet.as_ref().map(|p| p.display().to_string()),
            "tracks": s.tracks.iter().map(|t| serde_json::json!({
                "track_number": t.track_number,
                "artist": t.artist,
                "title": t.title,
                "album": t.album,
                "genre": t.genre,
                "path": t.path.display().to_string(),
                "bytes_written": t.bytes_written,
                "tagged": t.tagged,
                "split_reason": t.split_reason,
            })).collect::<Vec<_>>(),
        })).collect::<Vec<_>>(),
    }))
}

fn default_radio_data_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("DISC_LIBRARY_DATA") {
        if !dir.trim().is_empty() {
            return PathBuf::from(dir);
        }
    }
    if let Ok(base) = std::env::var("LOCALAPPDATA")
        .or_else(|_| std::env::var("XDG_DATA_HOME"))
        .or_else(|_| std::env::var("HOME"))
    {
        if !base.trim().is_empty() {
            return PathBuf::from(base).join("disc-library");
        }
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

/// Headless JSON operation for the 100k+ radio station directory & service-wide search catalog.
pub fn radio_catalog_operation(input: &serde_json::Value) -> R<serde_json::Value> {
    let action = input
        .get("action")
        .and_then(|v| v.as_str())
        .unwrap_or("search");
    let catalog_path = input
        .get("catalog_path")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            store_path(
                &default_radio_data_dir(),
                "radio_catalog.json",
                "stations",
                "station_catalog.json",
                false,
            )
        });
    let mut catalog = RadioStationCatalog::load_from_path(&catalog_path)?;
    match action {
        "search" => {
            let query = RadioCatalogQuery {
                query: input
                    .get("query")
                    .and_then(|v| v.as_str())
                    .map(str::to_owned),
                genre: input
                    .get("genre")
                    .and_then(|v| v.as_str())
                    .map(str::to_owned),
                country: input
                    .get("country")
                    .and_then(|v| v.as_str())
                    .map(str::to_owned),
                language: input
                    .get("language")
                    .and_then(|v| v.as_str())
                    .map(str::to_owned),
                codec: input
                    .get("codec")
                    .and_then(|v| v.as_str())
                    .map(str::to_owned),
                min_bitrate_kbps: input
                    .get("min_bitrate_kbps")
                    .and_then(|v| v.as_u64())
                    .map(|n| n as u32),
                favorites_only: input
                    .get("favorites_only")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                limit: input
                    .get("limit")
                    .and_then(|v| v.as_u64())
                    .map(|n| n as usize),
                offset: input
                    .get("offset")
                    .and_then(|v| v.as_u64())
                    .map(|n| n as usize),
            };
            let (total_matches, results) = catalog.search(&query);
            Ok(serde_json::json!({
                "catalog_total": catalog.entries.len(),
                "total_matches": total_matches,
                "results": results,
                "catalog_path": catalog_path.display().to_string(),
                "catalog_loaded": catalog_path.is_file(),
            }))
        }
        "add" => {
            let url = input
                .get("url")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("radio_catalog add requires `url`")?;
            if !is_capturable_radio_url(url) {
                return Err(format!(
                    "radio_catalog add requires a capturable http:// or https:// stream URL, got '{url}'"
                ));
            }
            let name = input
                .get("name")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("Radio Station")
                .to_owned();
            let genre = input
                .get("genre")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_owned();
            let country = input
                .get("country")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_owned();
            let language = input
                .get("language")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_owned();
            let codec = input
                .get("codec")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| s.to_ascii_lowercase())
                .unwrap_or_else(|| radio_extension_for_content_type("", url).to_owned());
            let bitrate_kbps = input
                .get("bitrate_kbps")
                .and_then(|v| v.as_u64())
                .unwrap_or(128) as u32;
            let id = input
                .get("id")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_owned();
            let idx = catalog.add_or_update(RadioCatalogEntry {
                id,
                name,
                url: url.to_owned(),
                genre: genre.clone(),
                country,
                language,
                codec,
                bitrate_kbps,
                tags: catalog_tokens(&genre),
                favorite: input
                    .get("favorite")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                homepage: input
                    .get("homepage")
                    .and_then(|v| v.as_str())
                    .map(str::to_owned),
            });
            catalog.save_to_path(&catalog_path)?;
            Ok(serde_json::json!({
                "entry": catalog.entries[idx],
                "catalog_total": catalog.entries.len(),
                "catalog_path": catalog_path.display().to_string(),
            }))
        }
        "import" => {
            let added = if let Some(text) = input.get("text").and_then(|v| v.as_str()) {
                catalog.import_text(text)?
            } else if let Some(path) = input.get("file").and_then(|v| v.as_str()) {
                let text = fs::read_to_string(path)
                    .map_err(|e| format!("read directory file {path}: {e}"))?;
                catalog.import_text(&text)?
            } else if let Some(url) = input.get("url").and_then(|v| v.as_str()) {
                catalog.import_url(url, &[], Duration::from_secs(20))?
            } else {
                return Err("radio_catalog import requires `text`, `file`, or `url`".into());
            };
            catalog.save_to_path(&catalog_path)?;
            Ok(serde_json::json!({
                "added": added,
                "catalog_total": catalog.entries.len(),
                "catalog_path": catalog_path.display().to_string(),
            }))
        }
        "favorite" => {
            let target = input
                .get("id")
                .or_else(|| input.get("url"))
                .and_then(|v| v.as_str())
                .ok_or("radio_catalog favorite requires `id` or `url`")?;
            let fav = input
                .get("favorite")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let updated = catalog.set_favorite(target, fav);
            if updated {
                catalog.save_to_path(&catalog_path)?;
            }
            Ok(serde_json::json!({ "updated": updated, "favorite": fav }))
        }
        other => Err(format!("Unsupported radio_catalog action '{other}'")),
    }
}

/// Headless JSON operation for managing wanted-song radio wishlists.
pub fn radio_wishlist_operation(input: &serde_json::Value) -> R<serde_json::Value> {
    let action = input
        .get("action")
        .and_then(|v| v.as_str())
        .unwrap_or("list");
    let path = input
        .get("wishlist_path")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| default_radio_data_dir().join("radio_wishlist.json"));
    let mut wl = SongWishlist::load_from_path(&path)?;
    match action {
        "list" => Ok(serde_json::json!({
            "wishlist_path": path.display().to_string(),
            "entries": wl.entries,
            "captured_dedup_count": wl.captured_dedup_keys.len(),
        })),
        "add" => {
            let mode = match input
                .get("match_mode")
                .and_then(|v| v.as_str())
                .unwrap_or("contains")
            {
                "exact" => WishlistMatchMode::Exact,
                "prefix" => WishlistMatchMode::Prefix,
                _ => WishlistMatchMode::Contains,
            };
            let entry = WishlistEntry {
                id: input
                    .get("id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_owned(),
                artist: input
                    .get("artist")
                    .and_then(|v| v.as_str())
                    .map(str::to_owned),
                title: input
                    .get("title")
                    .and_then(|v| v.as_str())
                    .map(str::to_owned),
                genre: input
                    .get("genre")
                    .and_then(|v| v.as_str())
                    .map(str::to_owned),
                query: input
                    .get("query")
                    .and_then(|v| v.as_str())
                    .map(str::to_owned),
                match_mode: mode,
                max_captures: input
                    .get("max_captures")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(1) as usize,
                captured_count: 0,
                captured_paths: Vec::new(),
            };
            let id = wl.add_entry(entry);
            wl.save_to_path(&path)?;
            Ok(serde_json::json!({ "id": id, "total_entries": wl.entries.len() }))
        }
        "remove" => {
            let id = input
                .get("id")
                .and_then(|v| v.as_str())
                .ok_or("radio_wishlist remove requires `id`")?;
            let removed = wl.remove_entry(id);
            if removed {
                wl.save_to_path(&path)?;
            }
            Ok(serde_json::json!({ "removed": removed, "total_entries": wl.entries.len() }))
        }
        other => Err(format!("Unsupported radio_wishlist action '{other}'")),
    }
}

/// Headless JSON operation for podcast RSS/Atom subscriptions, refresh, download, and search.
/// Reads persisted `studio.json` settings (`podcast.auto_download`).
pub fn podcast_subscriptions_operation(input: &serde_json::Value) -> R<serde_json::Value> {
    let reg = load_radio_podcast_settings();
    podcast_subscriptions_operation_with_settings(input, &reg)
}

/// Headless JSON operation for podcast RSS/Atom subscriptions using an explicit
/// `SettingsRegistry` for `podcast.auto_download` and `output.directory`.
pub fn podcast_subscriptions_operation_with_settings(
    input: &serde_json::Value,
    reg: &crate::settings_registry::SettingsRegistry,
) -> R<serde_json::Value> {
    let action = input
        .get("action")
        .and_then(|v| v.as_str())
        .unwrap_or("list");
    let explicit_store = input
        .get("store_path")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from);
    let store_path = explicit_store.clone().unwrap_or_else(|| {
        store_path(
            &default_radio_data_dir(),
            "podcast_subscriptions.json",
            "subscriptions",
            "podcast_feeds.json",
            false,
        )
    });
    let auto_download = input
        .get("auto_download")
        .and_then(|v| v.as_bool())
        .unwrap_or_else(|| reg.get_bool("podcast.auto_download").unwrap_or(false));
    let resolve_out_dir = || {
        input
            .get("output_dir")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .or_else(|| {
                reg.get_text("output.directory")
                    .ok()
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
                    .map(PathBuf::from)
            })
            .or_else(|| {
                explicit_store
                    .as_ref()
                    .and_then(|p| p.parent())
                    .filter(|p| !p.as_os_str().is_empty())
                    .map(Path::to_path_buf)
            })
            .unwrap_or_else(default_radio_data_dir)
    };
    let mut store = PodcastSubscriptionStore::load_from_path(&store_path)?;
    match action {
        "list" => Ok(serde_json::json!({
            "store_path": store_path.display().to_string(),
            "auto_download": auto_download,
            "feed_count": store.feeds.len(),
            "feeds": store.feeds,
        })),
        "subscribe" => {
            let url = input
                .get("url")
                .and_then(|v| v.as_str())
                .ok_or("podcast_subscriptions subscribe requires `url`")?;
            let feed = store.subscribe(url, &[], Duration::from_secs(20))?;
            let feed_id = feed.id.clone();
            let auto_downloaded = if auto_download {
                let out_dir = resolve_out_dir();
                let max_ep = input
                    .get("max_episodes")
                    .and_then(|v| v.as_u64())
                    .map(|n| n as usize);
                let write_tags = input
                    .get("write_tags")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                store.download_new_episodes(
                    Some(&feed_id),
                    &out_dir,
                    max_ep,
                    write_tags,
                    &[],
                    Duration::from_secs(30),
                )?
            } else {
                Vec::new()
            };
            let updated_feed = store
                .feeds
                .iter()
                .find(|f| f.id == feed_id)
                .cloned()
                .unwrap_or(feed);
            store.save_to_path(&store_path)?;
            Ok(serde_json::json!({
                "feed": updated_feed,
                "feed_count": store.feeds.len(),
                "auto_download": auto_download,
                "auto_downloaded_count": auto_downloaded.len(),
                "auto_downloaded_episodes": auto_downloaded,
            }))
        }
        "unsubscribe" => {
            let target = input
                .get("id")
                .or_else(|| input.get("url"))
                .and_then(|v| v.as_str())
                .ok_or("podcast_subscriptions unsubscribe requires `id` or `url`")?;
            let removed = store.unsubscribe(target);
            if removed {
                store.save_to_path(&store_path)?;
            }
            Ok(serde_json::json!({ "removed": removed, "feed_count": store.feeds.len() }))
        }
        "refresh" => {
            let newly_discovered =
                store.refresh_all_collecting_new(&[], Duration::from_secs(20))?;
            let newly_found = newly_discovered.len();
            let auto_downloaded = if auto_download && !newly_discovered.is_empty() {
                let out_dir = resolve_out_dir();
                let max_ep = input
                    .get("max_episodes")
                    .and_then(|v| v.as_u64())
                    .map(|n| n as usize);
                let write_tags = input
                    .get("write_tags")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                let wanted: HashSet<(String, String)> = newly_discovered.into_iter().collect();
                store.download_new_episodes_matching(
                    None,
                    Some(&wanted),
                    &out_dir,
                    max_ep,
                    write_tags,
                    &[],
                    Duration::from_secs(30),
                )?
            } else {
                Vec::new()
            };
            store.save_to_path(&store_path)?;
            Ok(serde_json::json!({
                "newly_discovered_episodes": newly_found,
                "feed_count": store.feeds.len(),
                "auto_download": auto_download,
                "auto_downloaded_count": auto_downloaded.len(),
                "auto_downloaded_episodes": auto_downloaded,
            }))
        }
        "download" => {
            let out_dir = input
                .get("output_dir")
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty())
                .map(PathBuf::from)
                .or_else(|| {
                    reg.get_text("output.directory")
                        .ok()
                        .map(|s| s.trim().to_owned())
                        .filter(|s| !s.is_empty())
                        .map(PathBuf::from)
                })
                .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
            let feed_filter = input
                .get("feed")
                .or_else(|| input.get("id"))
                .and_then(|v| v.as_str());
            let max_ep = input
                .get("max_episodes")
                .and_then(|v| v.as_u64())
                .map(|n| n as usize);
            let write_tags = input
                .get("write_tags")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let downloaded = store.download_new_episodes(
                feed_filter,
                &out_dir,
                max_ep,
                write_tags,
                &[],
                Duration::from_secs(30),
            )?;
            store.save_to_path(&store_path)?;
            Ok(serde_json::json!({
                "downloaded_count": downloaded.len(),
                "episodes": downloaded,
            }))
        }
        "search" => {
            let query = input.get("query").and_then(|v| v.as_str()).unwrap_or("");
            let show = input.get("show").and_then(|v| v.as_str());
            let limit = input.get("limit").and_then(|v| v.as_u64()).unwrap_or(50) as usize;
            let hits = store.search_episodes(query, show, limit);
            Ok(serde_json::json!({
                "matches": hits.into_iter().map(|(feed_id, show_title, ep)| serde_json::json!({
                    "feed_id": feed_id,
                    "show_title": show_title,
                    "episode": ep,
                })).collect::<Vec<_>>(),
            }))
        }
        other => Err(format!(
            "Unsupported podcast_subscriptions action '{other}'"
        )),
    }
}

/// CLI entrypoint (`--radio-catalog search|import|favorite ...`).
pub fn cli_radio_catalog(args: &[String]) -> R<String> {
    let req = if args.get(2).is_some_and(|s| s.trim_start().starts_with('{')) {
        serde_json::from_str::<serde_json::Value>(&args[2]).map_err(|e| e.to_string())?
    } else {
        let action = args.get(2).map(String::as_str).unwrap_or("search");
        let mut obj = serde_json::Map::new();
        obj.insert("action".into(), serde_json::json!(action));
        let mut i = 3;
        while i < args.len() {
            match args[i].as_str() {
                "--query" if i + 1 < args.len() => {
                    obj.insert("query".into(), serde_json::json!(args[i + 1]));
                    i += 2;
                }
                "--genre" if i + 1 < args.len() => {
                    obj.insert("genre".into(), serde_json::json!(args[i + 1]));
                    i += 2;
                }
                "--country" if i + 1 < args.len() => {
                    obj.insert("country".into(), serde_json::json!(args[i + 1]));
                    i += 2;
                }
                "--file" if i + 1 < args.len() => {
                    obj.insert("file".into(), serde_json::json!(args[i + 1]));
                    i += 2;
                }
                "--url" if i + 1 < args.len() => {
                    obj.insert("url".into(), serde_json::json!(args[i + 1]));
                    i += 2;
                }
                "--catalog" if i + 1 < args.len() => {
                    obj.insert("catalog_path".into(), serde_json::json!(args[i + 1]));
                    i += 2;
                }
                _ => i += 1,
            }
        }
        serde_json::Value::Object(obj)
    };
    let resp = radio_catalog_operation(&req)?;
    serde_json::to_string_pretty(&resp).map_err(|e| e.to_string())
}

/// CLI entrypoint (`--radio-wishlist list|add|remove ...`).
pub fn cli_radio_wishlist(args: &[String]) -> R<String> {
    let req = if args.get(2).is_some_and(|s| s.trim_start().starts_with('{')) {
        serde_json::from_str::<serde_json::Value>(&args[2]).map_err(|e| e.to_string())?
    } else {
        let action = args.get(2).map(String::as_str).unwrap_or("list");
        let mut obj = serde_json::Map::new();
        obj.insert("action".into(), serde_json::json!(action));
        let mut i = 3;
        while i < args.len() {
            match args[i].as_str() {
                "--artist" if i + 1 < args.len() => {
                    obj.insert("artist".into(), serde_json::json!(args[i + 1]));
                    i += 2;
                }
                "--title" if i + 1 < args.len() => {
                    obj.insert("title".into(), serde_json::json!(args[i + 1]));
                    i += 2;
                }
                "--query" if i + 1 < args.len() => {
                    obj.insert("query".into(), serde_json::json!(args[i + 1]));
                    i += 2;
                }
                "--id" if i + 1 < args.len() => {
                    obj.insert("id".into(), serde_json::json!(args[i + 1]));
                    i += 2;
                }
                "--wishlist" if i + 1 < args.len() => {
                    obj.insert("wishlist_path".into(), serde_json::json!(args[i + 1]));
                    i += 2;
                }
                _ => i += 1,
            }
        }
        serde_json::Value::Object(obj)
    };
    let resp = radio_wishlist_operation(&req)?;
    serde_json::to_string_pretty(&resp).map_err(|e| e.to_string())
}

/// CLI entrypoint (`--podcast list|subscribe|refresh|download|search ...`).
pub fn cli_podcast(args: &[String]) -> R<String> {
    let req = if args.get(2).is_some_and(|s| s.trim_start().starts_with('{')) {
        serde_json::from_str::<serde_json::Value>(&args[2]).map_err(|e| e.to_string())?
    } else {
        let action = args.get(2).map(String::as_str).unwrap_or("list");
        let mut obj = serde_json::Map::new();
        obj.insert("action".into(), serde_json::json!(action));
        let mut i = 3;
        while i < args.len() {
            match args[i].as_str() {
                "--url" if i + 1 < args.len() => {
                    obj.insert("url".into(), serde_json::json!(args[i + 1]));
                    i += 2;
                }
                "--out" if i + 1 < args.len() => {
                    obj.insert("output_dir".into(), serde_json::json!(args[i + 1]));
                    i += 2;
                }
                "--query" if i + 1 < args.len() => {
                    obj.insert("query".into(), serde_json::json!(args[i + 1]));
                    i += 2;
                }
                "--store" if i + 1 < args.len() => {
                    obj.insert("store_path".into(), serde_json::json!(args[i + 1]));
                    i += 2;
                }
                _ => i += 1,
            }
        }
        serde_json::Value::Object(obj)
    };
    let resp = podcast_subscriptions_operation(&req)?;
    serde_json::to_string_pretty(&resp).map_err(|e| e.to_string())
}

/// CLI entrypoint (`disc-library --radio-capture <url> [<url2> ...] [--out <dir>] [--max-bytes <n>] [--max-tracks <n>] [--max-parallel <n>] [--wishlist-only] [--wishlist <path>]`).
pub fn cli_radio_capture(args: &[String]) -> R<String> {
    let mut urls = Vec::new();
    let mut out_dir = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let mut max_bytes: Option<u64> = None;
    let mut max_tracks: Option<usize> = None;
    let mut max_parallel: Option<u64> = None;
    let mut wishlist_only: Option<bool> = None;
    let mut wishlist_path: Option<String> = None;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--out" if i + 1 < args.len() => {
                out_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--max-bytes" if i + 1 < args.len() => {
                max_bytes = args[i + 1].parse().ok();
                i += 2;
            }
            "--max-tracks" if i + 1 < args.len() => {
                max_tracks = args[i + 1].parse().ok();
                i += 2;
            }
            "--max-parallel" if i + 1 < args.len() => {
                max_parallel = args[i + 1].parse().ok();
                i += 2;
            }
            "--wishlist-only" => {
                wishlist_only = Some(true);
                i += 1;
            }
            "--wishlist" if i + 1 < args.len() => {
                wishlist_path = Some(args[i + 1].clone());
                i += 2;
            }
            tok if !tok.starts_with("--") => {
                urls.push(tok.to_owned());
                i += 1;
            }
            _ => i += 1,
        }
    }
    let mut obj = serde_json::Map::new();
    obj.insert("stations".into(), serde_json::json!(urls));
    obj.insert(
        "output_dir".into(),
        serde_json::json!(out_dir.display().to_string()),
    );
    if let Some(mb) = max_bytes {
        obj.insert("max_bytes_per_station".into(), serde_json::json!(mb));
    }
    if let Some(mt) = max_tracks {
        obj.insert("max_tracks_per_station".into(), serde_json::json!(mt));
    }
    if let Some(mp) = max_parallel {
        obj.insert("max_parallel_stations".into(), serde_json::json!(mp));
    }
    if let Some(wo) = wishlist_only {
        obj.insert("wishlist_only".into(), serde_json::json!(wo));
    }
    if let Some(wp) = wishlist_path {
        obj.insert("wishlist_path".into(), serde_json::json!(wp));
    }
    let req = serde_json::Value::Object(obj);
    let resp = radio_capture_operation(&req)?;
    serde_json::to_string_pretty(&resp).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::net::TcpListener;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "disc-lib-stream-ingest-{}-{tag}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn scheduler_and_catalog_keep_both_inherited_store_formats() {
        let dir = temp_dir("distinct-stores");
        fs::create_dir_all(&dir).unwrap();
        for (name, key, other, dedicated) in [
            (
                "radio_catalog.json",
                "stations",
                "entries",
                "scheduled_stations.json",
            ),
            (
                "podcast_subscriptions.json",
                "subscriptions",
                "feeds",
                "scheduled_podcasts.json",
            ),
        ] {
            let shared = dir.join(name);
            for (field, scheduler) in [(key, true), (other, false)] {
                let data = serde_json::json!({(field): []}).to_string();
                fs::write(&shared, &data).unwrap();
                assert_eq!(store_path(&dir, name, key, dedicated, scheduler), shared);
                assert_ne!(store_path(&dir, name, key, dedicated, !scheduler), shared);
                assert_eq!(fs::read_to_string(&shared).unwrap(), data);
            }
        }
    }

    fn spawn_http_server(
        routes: HashMap<String, Vec<u8>>,
        max_requests: usize,
    ) -> (u16, std::thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = std::thread::spawn(move || {
            for _ in 0..max_requests {
                let Ok((mut s, _)) = listener.accept() else {
                    break;
                };
                let mut req = [0u8; 2048];
                let n = s.read(&mut req).unwrap_or(0);
                let first_line = String::from_utf8_lossy(&req[..n])
                    .lines()
                    .next()
                    .unwrap_or("")
                    .to_owned();
                let path = first_line
                    .split_whitespace()
                    .nth(1)
                    .unwrap_or("/")
                    .to_owned();
                if let Some(body) = routes.get(&path) {
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = s.write_all(hdr.as_bytes());
                    let _ = s.write_all(body);
                } else {
                    let _ = s.write_all(
                        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    );
                }
            }
        });
        (port, handle)
    }

    fn make_ts_packet(pid: u16, tsc: u8, payload_byte: u8) -> [u8; 188] {
        let mut pkt = [payload_byte; 188];
        pkt[0] = 0x47;
        pkt[1] = ((pid >> 8) & 0x1F) as u8;
        pkt[2] = (pid & 0xFF) as u8;
        pkt[3] = ((tsc & 0x03) << 6) | 0x10;
        pkt
    }

    #[test]
    fn hls_master_aes128_decrypt_episode_autosplit_and_drm_rejection_work_e2e() {
        let key: [u8; 16] = *b"0123456789ABCDEF";
        let iv_seq0: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 10];
        let iv_seq1: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 11];
        let seg0_plain = make_ts_packet(0x0100, 0, 0xAA);
        let seg1_plain = make_ts_packet(0x0100, 0, 0xBB);
        let seg0_enc = aes128_cbc_encrypt(&seg0_plain, &key, &iv_seq0);
        let seg1_enc = aes128_cbc_encrypt(&seg1_plain, &key, &iv_seq1);

        let master = "\
#EXTM3U
#EXT-X-STREAM-INF:BANDWIDTH=1500000,RESOLUTION=1280x720
low.m3u8
#EXT-X-STREAM-INF:BANDWIDTH=8000000,RESOLUTION=1920x1080
high.m3u8
";
        let high_media = "\
#EXTM3U
#EXT-X-TARGETDURATION:6
#EXT-X-MEDIA-SEQUENCE:10
#EXT-X-KEY:METHOD=AES-128,URI=\"key.bin\"
#EXTINF:6.0,
seg0.ts
#EXT-X-DISCONTINUITY
#EXTINF:6.0,
seg1.ts
#EXT-X-ENDLIST
";
        let drm_media = "\
#EXTM3U
#EXT-X-KEY:METHOD=SAMPLE-AES,KEYFORMAT=\"com.apple.streamingkeydelivery\",URI=\"skd://drm\"
#EXTINF:6.0,
seg0.ts
#EXT-X-ENDLIST
";

        let mut routes = HashMap::new();
        routes.insert("/master.m3u8".into(), master.as_bytes().to_vec());
        routes.insert("/high.m3u8".into(), high_media.as_bytes().to_vec());
        routes.insert("/key.bin".into(), key.to_vec());
        routes.insert("/seg0.ts".into(), seg0_enc);
        routes.insert("/seg1.ts".into(), seg1_enc);
        routes.insert("/drm.m3u8".into(), drm_media.as_bytes().to_vec());

        let (port, srv) = spawn_http_server(routes, 6);
        let dir = temp_dir("hls");
        let cfg = StreamIngestConfig::new(dir.clone(), "Nature Doc S01E01");
        let stop = AtomicBool::new(false);

        let summary =
            capture_stream(&format!("http://127.0.0.1:{port}/master.m3u8"), &cfg, &stop).unwrap();
        assert_eq!(summary.protocol, StreamProtocol::Hls);
        assert!(summary
            .selected_variant
            .as_deref()
            .is_some_and(|v| v.contains("1920x1080")));
        assert_eq!(summary.segments_captured, 2);
        assert_eq!(summary.aes128_decrypted_segments, 2);
        assert_eq!(summary.episodes_split, 2);
        assert_eq!(summary.output_files.len(), 2);
        assert!(summary.output_files[0].to_string_lossy().contains("S01E01"));
        assert!(summary.output_files[1].to_string_lossy().contains("S01E02"));
        assert_eq!(fs::read(&summary.output_files[0]).unwrap(), seg0_plain);
        assert_eq!(fs::read(&summary.output_files[1]).unwrap(), seg1_plain);

        // DRM-encrypted SAMPLE-AES playlist MUST fail loudly.
        let drm_err =
            capture_stream(&format!("http://127.0.0.1:{port}/drm.m3u8"), &cfg, &stop).unwrap_err();
        assert!(drm_err.contains("DRM-encrypted"), "got: {drm_err}");

        srv.join().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn mpeg_dash_mpd_captures_highest_representation_and_rejects_widevine_drm() {
        let mpd = r#"<?xml version="1.0"?>
<MPD type="static">
  <Period>
    <AdaptationSet mimeType="video/mp4">
      <SegmentTemplate initialization="init_$RepresentationID$.mp4" media="seg_$RepresentationID$_$Number%03d$.m4s" startNumber="1" timescale="1000">
        <SegmentTimeline>
          <S t="0" d="2000" r="1"/>
        </SegmentTimeline>
      </SegmentTemplate>
      <Representation id="sd" bandwidth="1500000" width="854" height="480"/>
      <Representation id="uhd" bandwidth="15000000" width="3840" height="2160"/>
    </AdaptationSet>
  </Period>
</MPD>"#;
        let drm_mpd = r#"<MPD><ContentProtection schemeIdUri="urn:uuid:edef8ba9-79d6-4ace-a3c8-27dcd51d21ed"/></MPD>"#;
        assert!(check_dash_drm(drm_mpd).unwrap_err().contains("Widevine"));

        let mut routes = HashMap::new();
        routes.insert("/stream.mpd".into(), mpd.as_bytes().to_vec());
        routes.insert("/init_uhd.mp4".into(), b"FTYP_INIT".to_vec());
        routes.insert("/seg_uhd_001.m4s".into(), b"MOOF_1".to_vec());
        routes.insert("/seg_uhd_002.m4s".into(), b"MOOF_2".to_vec());

        let (port, srv) = spawn_http_server(routes, 4);
        let dir = temp_dir("dash");
        let cfg = StreamIngestConfig::new(dir.clone(), "Space Odyssey (2025)");
        let stop = AtomicBool::new(false);

        let summary =
            capture_stream(&format!("http://127.0.0.1:{port}/stream.mpd"), &cfg, &stop).unwrap();
        assert_eq!(summary.protocol, StreamProtocol::Dash);
        assert!(summary
            .selected_variant
            .as_deref()
            .is_some_and(|v| v.contains("3840x2160")));
        assert_eq!(summary.segments_captured, 2);
        assert!(summary.output_files[0].to_string_lossy().contains("Movies"));
        assert_eq!(
            fs::read(&summary.output_files[0]).unwrap(),
            b"FTYP_INITMOOF_1MOOF_2"
        );

        srv.join().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rtsp_interleaved_h264_fua_reassembly_and_teardown_work_e2e() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let read_cmd = |s: &mut TcpStream| -> String {
                let mut raw = Vec::new();
                let mut b = [0u8; 1];
                while s.read_exact(&mut b).is_ok() {
                    raw.push(b[0]);
                    if raw.len() >= 4 && &raw[raw.len() - 4..] == b"\r\n\r\n" {
                        break;
                    }
                }
                String::from_utf8_lossy(&raw).into_owned()
            };
            // OPTIONS
            let _ = read_cmd(&mut s);
            s.write_all(b"RTSP/1.0 200 OK\r\nCSeq: 1\r\nPublic: OPTIONS, DESCRIBE, SETUP, PLAY, TEARDOWN\r\n\r\n").unwrap();
            // DESCRIBE with sprop-parameter-sets (SPS=[0x67,0x42,0x00,0x1F], PPS=[0x68,0xCE])
            let _ = read_cmd(&mut s);
            let sdp = "v=0\r\nm=video 0 RTP/AVP 96\r\na=rtpmap:96 H264/90000\r\na=fmtp:96 sprop-parameter-sets=Z0IAHw==,aM4=\r\na=control:track1\r\n";
            s.write_all(format!("RTSP/1.0 200 OK\r\nCSeq: 2\r\nContent-Type: application/sdp\r\nContent-Length: {}\r\n\r\n{sdp}", sdp.len()).as_bytes()).unwrap();
            // SETUP
            let _ = read_cmd(&mut s);
            s.write_all(b"RTSP/1.0 200 OK\r\nCSeq: 3\r\nSession: 424242\r\nTransport: RTP/AVP/TCP;unicast;interleaved=0-1\r\n\r\n").unwrap();
            // PLAY -> send 2 FU-A interleaved RTP fragments reconstructing IDR NAL `[0x65, 0x11, 0x22, 0x33, 0x44]`
            let _ = read_cmd(&mut s);
            s.write_all(b"RTSP/1.0 200 OK\r\nCSeq: 4\r\nSession: 424242\r\n\r\n")
                .unwrap();
            let send_rtp = |s: &mut TcpStream, payload: &[u8]| {
                let mut pkt = vec![0x80, 96, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1];
                pkt.extend_from_slice(payload);
                let mut frame = vec![b'$', 0u8];
                frame.extend_from_slice(&(pkt.len() as u16).to_be_bytes());
                frame.extend_from_slice(&pkt);
                s.write_all(&frame).unwrap();
            };
            // FU-A start (0x7C = NRI=3|28, 0x85 = S=1|IDR=5) + [0x11, 0x22]
            send_rtp(&mut s, &[0x7C, 0x85, 0x11, 0x22]);
            // FU-A end   (0x7C, 0x45 = E=1|IDR=5) + [0x33, 0x44]
            send_rtp(&mut s, &[0x7C, 0x45, 0x33, 0x44]);
            // TEARDOWN
            let td = read_cmd(&mut s);
            assert!(td.starts_with("TEARDOWN"));
            s.write_all(b"RTSP/1.0 200 OK\r\nCSeq: 5\r\nSession: 424242\r\n\r\n")
                .unwrap();
        });

        let dir = temp_dir("rtsp");
        let mut cfg = StreamIngestConfig::new(dir.clone(), "Studio Cam");
        cfg.max_segments = Some(2);
        let stop = AtomicBool::new(false);
        let summary =
            capture_stream(&format!("rtsp://127.0.0.1:{port}/live"), &cfg, &stop).unwrap();
        assert_eq!(summary.protocol, StreamProtocol::Rtsp);
        assert_eq!(summary.segments_captured, 2);
        let bytes = fs::read(&summary.output_files[0]).unwrap();
        assert_eq!(
            bytes,
            vec![
                0, 0, 0, 1, 0x67, 0x42, 0x00, 0x1F, // SPS from SDP
                0, 0, 0, 1, 0x68, 0xCE, // PPS from SDP
                0, 0, 0, 1, 0x65, 0x11, 0x22, 0x33, 0x44, // Reassembled FU-A IDR
            ]
        );
        srv.join().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn mpegts_scrambling_and_drm_black_frame_guard_catch_protected_streams() {
        let mut clean = Vec::new();
        for _ in 0..8 {
            clean.extend_from_slice(&make_ts_packet(0x0100, 0, 0x55));
        }
        assert!(check_mpegts_scrambling(&clean).is_ok());

        let mut scrambled = Vec::new();
        for _ in 0..8 {
            scrambled.extend_from_slice(&make_ts_packet(0x0100, 0b10, 0x55));
        }
        assert!(check_mpegts_scrambling(&scrambled)
            .unwrap_err()
            .contains("Encrypted/scrambled"));

        let mut guard = DrmBlackFrameGuard::new(10, 3);
        guard.observe(4, 6, true).unwrap();
        guard.observe(3, 5, true).unwrap();
        assert!(!guard.is_tripped());
        let err = guard.observe(2, 4, true).unwrap_err();
        assert!(err.contains("DRM black-frame guard tripped"));
        assert!(guard.is_tripped());
    }

    #[test]
    fn icecast_radio_demuxes_icy_metadata_and_splits_songs_cleanly() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let song1_audio = [0xAAu8; 32];
        let song2_audio = [0xBBu8; 32];

        let srv = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut req = [0u8; 1024];
            let n = s.read(&mut req).unwrap();
            let req_text = String::from_utf8_lossy(&req[..n]);
            assert!(
                req_text.contains("Icy-MetaData: 1"),
                "must request ICY metadata"
            );

            let build_icy_block = |title: &str| -> Vec<u8> {
                let raw = format!("StreamTitle='{title}';");
                let blocks = raw.len().div_ceil(16);
                let mut out = vec![blocks as u8];
                out.extend_from_slice(raw.as_bytes());
                out.resize(1 + blocks * 16, 0);
                out
            };

            let mut resp = Vec::new();
            resp.extend_from_slice(
                b"ICY 200 OK\r\nicy-name: Midnight Jazz FM\r\nicy-genre: Jazz\r\nicy-br: 192\r\nicy-metaint: 32\r\ncontent-type: audio/mpeg\r\n\r\n",
            );
            // Chunk 1 (32 bytes song 1) + ICY title for song 2 + Chunk 2 (32 bytes song 2) + zero meta
            resp.extend_from_slice(&build_icy_block("Miles Davis - So What"));
            // Wait: ICY protocol sends `metaint` audio bytes BEFORE the first metadata block!
            // Re-order cleanly: audio0 (32) -> meta("Miles Davis - So What") -> audio1 (32) -> meta("John Coltrane - Blue Train") -> audio2 (32)
            resp.truncate(
                b"ICY 200 OK\r\nicy-name: Midnight Jazz FM\r\nicy-genre: Jazz\r\nicy-br: 192\r\nicy-metaint: 32\r\ncontent-type: audio/mpeg\r\n\r\n".len(),
            );
            resp.extend_from_slice(&[0x11u8; 32]); // initial station bumper before first metadata
            resp.extend_from_slice(&build_icy_block("Miles Davis - So What"));
            resp.extend_from_slice(&song1_audio);
            resp.extend_from_slice(&build_icy_block("John Coltrane - Blue Train"));
            resp.extend_from_slice(&song2_audio);
            resp.push(0); // empty metadata block
            s.write_all(&resp).unwrap();
        });

        let dir = temp_dir("radio");
        let stop = AtomicBool::new(false);
        let summary = capture_radio_stream(
            &format!("http://127.0.0.1:{port}/radio.mp3"),
            &dir,
            "Fallback FM",
            None,
            None,
            Duration::from_secs(5),
            &[],
            &stop,
        )
        .unwrap();

        assert_eq!(summary.station.name, "Midnight Jazz FM");
        assert_eq!(summary.station.genre.as_deref(), Some("Jazz"));
        assert_eq!(summary.station.bitrate_kbps, Some(192));
        assert_eq!(summary.station.metaint, 32);
        assert_eq!(summary.tracks.len(), 3);
        assert_eq!(summary.tracks[1].artist.as_deref(), Some("Miles Davis"));
        assert_eq!(summary.tracks[1].title, "So What");
        assert_eq!(fs::read(&summary.tracks[1].path).unwrap(), song1_audio);
        assert_eq!(summary.tracks[2].artist.as_deref(), Some("John Coltrane"));
        assert_eq!(summary.tracks[2].title, "Blue Train");
        assert_eq!(fs::read(&summary.tracks[2].path).unwrap(), song2_audio);

        srv.join().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn podcast_rss_feed_discovers_and_captures_episodes() {
        let rss = r#"<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">
  <channel>
    <title><![CDATA[Systems &amp; Rust Weekly]]></title>
    <description>Deep dives into media engineering</description>
    <item>
      <title>Episode 1: ProRes Internals</title>
      <enclosure url="/ep1.mp3" type="audio/mpeg" length="12"/>
      <pubDate>Mon, 01 Dec 2026 10:00:00 GMT</pubDate>
      <itunes:duration>42:10</itunes:duration>
    </item>
    <item>
      <title>Episode 2: DVD VM</title>
      <enclosure url="/ep2.m4a" type="audio/mp4" length="10"/>
      <itunes:duration>38:05</itunes:duration>
    </item>
  </channel>
</rss>"#;

        let mut routes = HashMap::new();
        routes.insert("/podcast.rss".into(), rss.as_bytes().to_vec());
        routes.insert("/ep1.mp3".into(), b"ID3_EP1_DATA".to_vec());
        routes.insert("/ep2.m4a".into(), b"FTYP_EP2_M".to_vec());

        let (port, srv) = spawn_http_server(routes, 3);
        let dir = temp_dir("podcast");
        let stop = AtomicBool::new(false);
        let summary = capture_podcast_feed(
            &format!("http://127.0.0.1:{port}/podcast.rss"),
            &dir,
            None,
            Duration::from_secs(5),
            &[],
            &stop,
        )
        .unwrap();

        assert_eq!(summary.feed_title, "Systems & Rust Weekly");
        assert_eq!(summary.episodes_discovered, 2);
        assert_eq!(summary.episodes_captured, 2);
        assert_eq!(summary.output_files.len(), 2);
        assert!(summary.output_files[0].to_string_lossy().ends_with(".mp3"));
        assert!(summary.output_files[1].to_string_lossy().ends_with(".m4a"));
        assert_eq!(fs::read(&summary.output_files[0]).unwrap(), b"ID3_EP1_DATA");
        assert_eq!(fs::read(&summary.output_files[1]).unwrap(), b"FTYP_EP2_M");

        srv.join().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn scheduled_recording_engine_persists_executes_due_jobs_and_advances_recurrence() {
        let rss = r#"<rss><channel><title>Daily Brief</title><item><title>Today</title><enclosure url="/today.mp3" type="audio/mpeg" length="8"/></item></channel></rss>"#;
        let mut routes = HashMap::new();
        routes.insert("/feed.rss".into(), rss.as_bytes().to_vec());
        routes.insert("/today.mp3".into(), b"BRIEF_01".to_vec());
        let (port, srv) = spawn_http_server(routes, 2);

        let dir = temp_dir("schedule");
        let sched_path = dir.join("schedules.json");
        let feed_url = format!("http://127.0.0.1:{port}/feed.rss");

        let mut sched = RecordingSchedule::default();
        sched
            .add(
                ScheduleEntry {
                    id: "daily-brief".into(),
                    name: "Daily Brief".into(),
                    url: feed_url.clone(),
                    library_root: dir.clone(),
                    start_epoch_secs: 1_700_000_000,
                    duration_secs: 60,
                    recurrence: ScheduleRecurrence::Daily,
                    status: ScheduleStatus::Pending,
                    last_run_epoch_secs: None,
                    output_files: Vec::new(),
                    last_error: None,
                },
                true,
            )
            .unwrap();

        // Overlapping duplicate schedule on same URL is rejected when reject_conflicts=true.
        assert!(sched
            .add(
                ScheduleEntry {
                    id: "overlap".into(),
                    name: "Conflict".into(),
                    url: feed_url,
                    library_root: dir.clone(),
                    start_epoch_secs: 1_700_000_030,
                    duration_secs: 60,
                    recurrence: ScheduleRecurrence::Once,
                    status: ScheduleStatus::Pending,
                    last_run_epoch_secs: None,
                    output_files: Vec::new(),
                    last_error: None,
                },
                true,
            )
            .is_err());

        sched.save(&sched_path).unwrap();
        let mut reloaded = RecordingSchedule::load(&sched_path).unwrap();
        assert_eq!(reloaded.due_entries(1_699_999_999).len(), 0);
        assert_eq!(reloaded.due_entries(1_700_000_000).len(), 1);

        let outcomes = reloaded.execute_due(1_700_000_010, Duration::from_secs(5));
        assert_eq!(outcomes.len(), 1);
        let files = outcomes[0].1.as_ref().unwrap();
        assert_eq!(files.len(), 1);
        assert_eq!(fs::read(&files[0]).unwrap(), b"BRIEF_01");
        assert_eq!(reloaded.entries[0].status, ScheduleStatus::Pending);
        assert_eq!(reloaded.entries[0].start_epoch_secs, 1_700_086_400);

        srv.join().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn production_scheduler_worker_executes_persisted_due_schedule_and_stops_cleanly() {
        let rss = r#"<?xml version="1.0"?>
<rss version="2.0"><channel><title>Worker Show</title>
<item><title>Auto Episode</title><enclosure url="/ep.mp3" type="audio/mpeg"/></item>
</channel></rss>"#;
        let mut routes = HashMap::new();
        routes.insert("/feed.rss".into(), rss.as_bytes().to_vec());
        routes.insert("/ep.mp3".into(), b"AUTO_EP_BYTES".to_vec());
        let (port, srv) = spawn_http_server(routes, 2);

        let dir = temp_dir("scheduler-worker");
        let data_dir = dir.join("data");
        let lib_dir = dir.join("lib");
        let sched_path = default_schedule_path(&data_dir);
        let mut sched = RecordingSchedule::default();
        sched
            .add(
                ScheduleEntry {
                    id: "auto-bg-1".into(),
                    name: "Auto Worker Capture".into(),
                    url: format!("http://127.0.0.1:{port}/feed.rss"),
                    library_root: lib_dir.clone(),
                    start_epoch_secs: now_epoch_secs().saturating_sub(5),
                    duration_secs: 15,
                    recurrence: ScheduleRecurrence::Once,
                    status: ScheduleStatus::Pending,
                    last_run_epoch_secs: None,
                    output_files: Vec::new(),
                    last_error: None,
                },
                true,
            )
            .unwrap();
        sched.save(&sched_path).unwrap();

        let mut worker = StreamSchedulerWorker::start(data_dir.clone(), Duration::from_millis(80));
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if worker.status().completed_count >= 1 {
                break;
            }
            std::thread::sleep(Duration::from_millis(40));
        }
        let st = worker.status();
        worker.stop();
        assert_eq!(
            st.completed_count, 1,
            "worker must execute due persisted entry: {st:?}"
        );
        let reloaded = RecordingSchedule::load(&sched_path).unwrap();
        assert_eq!(reloaded.entries[0].status, ScheduleStatus::Completed);
        assert_eq!(reloaded.entries[0].output_files.len(), 1);
        assert_eq!(
            fs::read(&reloaded.entries[0].output_files[0]).unwrap(),
            b"AUTO_EP_BYTES"
        );

        srv.join().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn radio_catalog_wishlist_fulfillment_and_deduplicated_podcast_subscriptions_e2e() {
        let dir = temp_dir("stream-discovery");
        let data_dir = dir.join("data");

        // 1. RadioCatalog search + custom station + PLS/M3U parsing.
        let cat_path = default_catalog_path(&data_dir);
        let cat = RadioCatalog::load_or_default(&cat_path).unwrap();
        assert!(cat.stations.len() >= 8);
        assert!(!cat.search("ambient", None, 256).is_empty());
        assert!(cat.search("", Some("Jazz"), 128).len() >= 1);
        let parsed = RadioCatalog::parse_playlist_urls(
            "[playlist]\nNumberOfEntries=1\nFile1=https://stream.example.org/jazz.mp3\nTitle1=Jazz\n",
        );
        assert_eq!(parsed, vec!["https://stream.example.org/jazz.mp3"]);

        // 2. CaptureWishlist auto-fulfillment from real radio track summary + CLI roundtrip.
        let wl_path = default_wishlist_path(&data_dir);
        let mut wl = CaptureWishlist::default();
        wl.add(WishlistItem {
            id: "wish-1".into(),
            artist: "Miles Davis".into(),
            title: "So What".into(),
            genre: "Jazz".into(),
            min_bitrate_kbps: 128,
            status: WishlistStatus::Pending,
            matched_path: None,
            matched_epoch_secs: None,
        })
        .unwrap();
        wl.save(&wl_path).unwrap();
        let fake_track_path = dir.join("01 - Miles Davis - So What.mp3");
        let radio_summary = RadioCaptureSummary {
            station: RadioStationInfo {
                name: "WBGO Jazz".into(),
                genre: Some("Jazz".into()),
                bitrate_kbps: Some(256),
                content_type: "audio/mpeg".into(),
                metaint: 0,
            },
            tracks: vec![RadioTrackReceipt {
                index: 1,
                artist: Some("Miles Davis".into()),
                title: "So What".into(),
                raw_stream_title: "Miles Davis - So What".into(),
                path: fake_track_path.clone(),
                bytes_written: 1024,
            }],
            total_bytes: 1024,
        };
        let matched = match_radio_summary_against_wishlist(&wl_path, &radio_summary).unwrap();
        assert_eq!(matched, vec!["wish-1"]);
        let wl_after = CaptureWishlist::load(&wl_path).unwrap();
        assert_eq!(wl_after.items[0].status, WishlistStatus::Fulfilled);
        assert_eq!(
            wl_after.items[0].matched_path.as_deref(),
            Some(fake_track_path.as_path())
        );

        // 3. PodcastSubscriptions incremental deduplication (second sync downloads 0 duplicates).
        let rss = r#"<?xml version="1.0"?>
<rss version="2.0"><channel><title>Tech Weekly</title>
<item><title>Ep One</title><enclosure url="/e1.mp3" type="audio/mpeg"/></item>
</channel></rss>"#;
        let mut routes = HashMap::new();
        routes.insert("/pod.rss".into(), rss.as_bytes().to_vec());
        routes.insert("/e1.mp3".into(), b"POD_EP_1".to_vec());
        let (port, srv) = spawn_http_server(routes, 3);
        let subs_path = default_subscriptions_path(&data_dir);
        let mut subs = PodcastSubscriptions::default();
        subs.subscribe(PodcastSubscription {
            id: "tech-weekly".into(),
            title: "Tech Weekly".into(),
            feed_url: format!("http://127.0.0.1:{port}/pod.rss"),
            library_root: dir.join("lib"),
            auto_download: true,
            max_episodes_per_sync: 5,
            sync_interval_secs: 60,
            seen_enclosures: Vec::new(),
            last_sync_epoch_secs: None,
        })
        .unwrap();
        let stop = AtomicBool::new(false);
        let first_sync = subs
            .sync_one("tech-weekly", 1000, Duration::from_secs(5), &stop, None)
            .unwrap();
        assert_eq!(first_sync.episodes_captured, 1);
        let second_sync = subs
            .sync_one("tech-weekly", 2000, Duration::from_secs(5), &stop, None)
            .unwrap();
        assert_eq!(
            second_sync.episodes_captured, 0,
            "second sync must deduplicate already-downloaded podcast enclosures"
        );
        subs.save(&subs_path).unwrap();

        // 4. CLI schedule add/list/cancel works end-to-end against persisted data_dir.
        let cli_args =
            |parts: &[&str]| -> Vec<String> { parts.iter().map(|s| (*s).to_owned()).collect() };
        let dd = data_dir.to_string_lossy().into_owned();
        let add_out = cli(&cli_args(&[
            "disc-library",
            "--stream-ingest",
            "schedule",
            "add",
            "--id",
            "cli-job-1",
            "--name",
            "Nightly News",
            "--url",
            "https://example.org/live.m3u8",
            "--duration",
            "30",
            "--recurrence",
            "daily",
            "--data-dir",
            &dd,
        ]))
        .unwrap();
        assert!(add_out.contains("cli-job-1"));
        let list_out = cli(&cli_args(&[
            "disc-library",
            "--stream-ingest",
            "schedule",
            "list",
            "--data-dir",
            &dd,
        ]))
        .unwrap();
        assert!(list_out.contains("Nightly News"));
        let cancel_out = cli(&cli_args(&[
            "disc-library",
            "--stream-ingest",
            "schedule",
            "cancel",
            "--id",
            "cli-job-1",
            "--data-dir",
            &dd,
        ]))
        .unwrap();
        assert!(cancel_out.contains("\"cancelled\":true"));

        srv.join().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }
    #[test]
    fn parallel_radio_icy_capture_segments_tags_and_organizes_songs_e2e() {
        fn build_icy_block(title: &str) -> Vec<u8> {
            let meta = format!("StreamTitle='{title}';");
            let blocks = meta.len().div_ceil(16).max(1);
            let mut out = vec![blocks as u8];
            out.extend_from_slice(meta.as_bytes());
            out.resize(1 + blocks * 16, 0);
            out
        }
        fn spawn_icy_station(
            name: &'static str,
            genre: &'static str,
            songs: Vec<(&'static str, u8)>,
        ) -> (u16, std::thread::JoinHandle<()>) {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            let handle = std::thread::spawn(move || {
                let Ok((mut s, _)) = listener.accept() else {
                    return;
                };
                let mut req = [0u8; 2048];
                let n = s.read(&mut req).unwrap_or(0);
                let req_text = String::from_utf8_lossy(&req[..n]);
                assert!(
                    req_text.to_ascii_lowercase().contains("icy-metadata: 1"),
                    "radio client must request Icy-MetaData: 1"
                );
                let metaint = 128usize;
                let hdr = format!(
                    "HTTP/1.1 200 OK\r\n\
                     Content-Type: audio/mpeg\r\n\
                     icy-name: {name}\r\n\
                     icy-genre: {genre}\r\n\
                     icy-metaint: {metaint}\r\n\
                     Connection: close\r\n\r\n"
                );
                let _ = s.write_all(hdr.as_bytes());
                for (idx, (title, fill)) in songs.iter().enumerate() {
                    // Emit audio block + metadata header announcing current/next song.
                    let payload = vec![*fill; metaint];
                    let _ = s.write_all(&payload);
                    let meta_title = if idx == 0 { songs[0].0 } else { *title };
                    let _ = s.write_all(&build_icy_block(meta_title));
                    if idx + 1 < songs.len() {
                        let _ = s.write_all(&payload);
                        let _ = s.write_all(&build_icy_block(songs[idx + 1].0));
                    }
                }
                let _ = s.write_all(&vec![0x77u8; metaint]);
                let _ = s.write_all(&[0u8]);
            });
            (port, handle)
        }

        let (p1, s1) = spawn_icy_station(
            "Jazz FM",
            "Jazz",
            vec![
                ("Miles Davis - So What", 0xAA),
                ("John Coltrane - Giant Steps", 0xBB),
            ],
        );
        let (p2, s2) = spawn_icy_station(
            "Synthwave Radio",
            "Electronic",
            vec![
                ("Kavinsky - Nightcall", 0xCC),
                ("Timecop1983 - On the Run", 0xDD),
            ],
        );

        let dir = temp_dir("parallel-radio");
        let stations = vec![
            RadioStationSpec {
                url: format!("http://127.0.0.1:{p1}/stream.mp3"),
                station_name: None,
                genre: None,
            },
            RadioStationSpec {
                url: format!("http://127.0.0.1:{p2}/stream.mp3"),
                station_name: None,
                genre: None,
            },
        ];
        let cfg = RadioCaptureConfig::new(dir.clone());
        let stop = AtomicBool::new(false);
        let summary = capture_parallel_radio_streams(&stations, &cfg, &stop).unwrap();

        s1.join().unwrap();
        s2.join().unwrap();

        assert_eq!(summary.stations.len(), 2);
        assert_eq!(summary.workers_used, 2);
        assert_eq!(summary.total_tracks, 4);
        assert_eq!(summary.stations[0].station_name, "Jazz FM");
        assert_eq!(summary.stations[0].tracks[0].artist, "Miles Davis");
        assert_eq!(summary.stations[0].tracks[0].title, "So What");
        assert_eq!(summary.stations[0].tracks[1].artist, "John Coltrane");
        assert_eq!(summary.stations[0].tracks[1].title, "Giant Steps");
        assert_eq!(summary.stations[1].station_name, "Synthwave Radio");
        assert_eq!(summary.stations[1].tracks[0].artist, "Kavinsky");
        assert_eq!(summary.stations[1].tracks[1].artist, "Timecop1983");
        for st in &summary.stations {
            assert!(st.track_sheet.as_ref().is_some_and(|p| p.is_file()));
            for tr in &st.tracks {
                assert!(tr.tagged);
                let data = fs::read(&tr.path).unwrap();
                assert!(
                    data.starts_with(b"ID3"),
                    "captured radio song must carry ID3v2 tags"
                );
                let text = String::from_utf8_lossy(&data);
                assert!(text.contains(&tr.title));
                assert!(text.contains(&tr.artist));
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn simultaneous_100_station_radio_multiplexer_streams_all_100_concurrently_without_digital_trail(
    ) {
        const STATION_COUNT: usize = 100;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        listener.set_nonblocking(true).unwrap();

        let server = std::thread::spawn(move || {
            let mut conns: Vec<(TcpStream, usize, Vec<u8>)> = Vec::with_capacity(STATION_COUNT);
            let deadline = Instant::now() + Duration::from_secs(20);
            // Wait until ALL 100 radio streams are simultaneously connected (proves no 16-station cap!).
            while conns.len() < STATION_COUNT && Instant::now() < deadline {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let _ = stream.set_nonblocking(true);
                        conns.push((stream, 0, Vec::new()));
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        // Drain incoming HTTP requests from already-accepted sockets while waiting.
                        for (s, _, req_buf) in &mut conns {
                            let mut tmp = [0u8; 512];
                            if let Ok(n) = s.read(&mut tmp) {
                                if n > 0 {
                                    req_buf.extend_from_slice(&tmp[..n]);
                                }
                            }
                        }
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    Err(_) => break,
                }
            }
            assert_eq!(
                conns.len(),
                STATION_COUNT,
                "server must observe all {STATION_COUNT} live stations connected simultaneously"
            );

            // Finish reading every request header and verify zero product digital trails.
            for (s, idx, req_buf) in &mut conns {
                let req_deadline = Instant::now() + Duration::from_secs(5);
                while !req_buf.windows(4).any(|w| w == b"\r\n\r\n") && Instant::now() < req_deadline
                {
                    let mut tmp = [0u8; 512];
                    match s.read(&mut tmp) {
                        Ok(n) if n > 0 => req_buf.extend_from_slice(&tmp[..n]),
                        _ => std::thread::sleep(Duration::from_millis(1)),
                    }
                }
                let text = String::from_utf8_lossy(req_buf);
                assert!(
                    !text.to_ascii_lowercase().contains("disclibrary")
                        && !text.to_ascii_lowercase().contains("disc library"),
                    "radio HTTP request leaked product digital trail: {text}"
                );
                let first_line = text.lines().next().unwrap_or("");
                let station_id = first_line
                    .split_whitespace()
                    .nth(1)
                    .and_then(|p| p.strip_prefix("/st/"))
                    .and_then(|n| n.parse::<usize>().ok())
                    .unwrap_or(0);
                *idx = station_id;
            }

            // Stream ICY audio + 2 distinct tracks to every single one of the 100 sockets!
            let build_meta = |title: &str| -> Vec<u8> {
                let meta = format!("StreamTitle='{title}';");
                let blocks = meta.len().div_ceil(16).max(1);
                let mut out = vec![blocks as u8];
                out.extend_from_slice(meta.as_bytes());
                out.resize(1 + blocks * 16, 0);
                out
            };
            let metaint = 64usize;
            for (s, station_id, _) in &mut conns {
                let _ = s.set_nonblocking(false);
                let mut payload = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: audio/mpeg\r\nicy-name: Live Station {station_id:03}\r\nicy-genre: Electronic\r\nicy-metaint: {metaint}\r\nConnection: close\r\n\r\n"
                )
                .into_bytes();
                payload.extend_from_slice(&vec![0xAAu8; metaint]);
                payload.extend_from_slice(&build_meta(&format!(
                    "Artist {station_id:03} - Opening Track"
                )));
                payload.extend_from_slice(&vec![0xBBu8; metaint]);
                payload.extend_from_slice(&build_meta(&format!(
                    "Artist {station_id:03} - Finale Track"
                )));
                payload.extend_from_slice(&vec![0xCCu8; metaint]);
                payload.push(0);
                let _ = s.write_all(&payload);
            }
        });

        let dir = temp_dir("radio-100-simultaneous");
        let stations: Vec<RadioStationSpec> = (0..STATION_COUNT)
            .map(|i| RadioStationSpec {
                url: format!("http://127.0.0.1:{port}/st/{i}"),
                station_name: None,
                genre: None,
            })
            .collect();
        let mut cfg = RadioCaptureConfig::new(dir.clone());
        cfg.write_track_sheet = false;
        let stop = AtomicBool::new(false);
        let summary = capture_parallel_radio_streams(&stations, &cfg, &stop).unwrap();
        server.join().unwrap();

        assert_eq!(summary.stations.len(), STATION_COUNT);
        assert_eq!(
            summary.peak_simultaneous_stations, STATION_COUNT,
            "multiplexer must hold all 100 stations open concurrently"
        );
        assert_eq!(summary.total_tracks, STATION_COUNT * 2);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn radio_catalog_supports_100k_stations_multi_format_import_and_fast_search() {
        let mut catalog = RadioStationCatalog::default();
        // Verify M3U, PLS, XSPF, Icecast XML, and JSON import parsers.
        let m3u = "#EXTM3U\n#EXTINF:-1 group-title=\"Jazz\" tvg-country=\"USA\" tvg-language=\"English\",Blue Note Jazz\nhttp://127.0.0.1/jazz.mp3\n";
        let pls = "[playlist]\nNumberOfEntries=1\nFile1=http://127.0.0.1/rock.aac\nTitle1=Classic Rock PLS\n";
        let xspf = "<playlist><trackList><track><location>http://127.0.0.1/classical.ogg</location><title>Vienna Symphony</title><annotation>Classical</annotation></track></trackList></playlist>";
        let icecast = "<directory><entry><server_name>Tokyo Synth FM</server_name><listen_url>http://127.0.0.1/synth.mp3</listen_url><genre>Synthwave</genre><bitrate>320</bitrate><server_type>audio/mpeg</server_type></entry></directory>";
        let json = r#"[{"name":"Berlin Techno Live","url":"http://127.0.0.1/techno.flac","genre":"Techno","country":"Germany","language":"German","codec":"flac","bitrate":900}]"#;

        assert_eq!(catalog.import_text(m3u).unwrap(), 1);
        assert_eq!(catalog.import_text(pls).unwrap(), 1);
        assert_eq!(catalog.import_text(xspf).unwrap(), 1);
        assert_eq!(catalog.import_text(icecast).unwrap(), 1);
        assert_eq!(catalog.import_text(json).unwrap(), 1);

        // Scale to 100,005 stations and verify fast indexed search.
        let genres = [
            "Jazz",
            "Rock",
            "Classical",
            "Electronic",
            "Ambient",
            "Blues",
            "Folk",
            "Indie",
        ];
        let countries = [
            "United States",
            "Germany",
            "Japan",
            "United Kingdom",
            "France",
            "Canada",
        ];
        catalog.entries.reserve(100_000);
        for i in 0..100_000usize {
            let g = genres[i % genres.len()];
            let c = countries[i % countries.len()];
            catalog.entries.push(RadioCatalogEntry {
                id: format!("dir-{i}"),
                name: format!("{g} Station #{i}"),
                url: format!("http://127.0.0.1/dir/{i}.mp3"),
                genre: g.to_owned(),
                country: c.to_owned(),
                language: "English".to_owned(),
                codec: if i % 4 == 0 {
                    "aac".into()
                } else {
                    "mp3".into()
                },
                bitrate_kbps: if i % 10 == 0 { 320 } else { 128 },
                tags: vec![g.to_ascii_lowercase()],
                favorite: i == 42_000,
                homepage: None,
            });
        }
        catalog.rebuild_index();
        assert_eq!(catalog.entries.len(), 100_005);

        let started = Instant::now();
        let (total, hits) = catalog.search(&RadioCatalogQuery {
            query: Some("Berlin Techno".into()),
            min_bitrate_kbps: Some(320),
            ..Default::default()
        });
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "100k indexed search must be fast"
        );
        assert_eq!(total, 1);
        assert_eq!(hits[0].name, "Berlin Techno Live");

        let (fav_total, favs) = catalog.search(&RadioCatalogQuery {
            favorites_only: true,
            ..Default::default()
        });
        assert_eq!(fav_total, 1);
        assert_eq!(favs[0].id, "dir-42000");
    }

    #[test]
    fn wanted_song_wishlist_captures_and_deduplicates_only_matching_tracks_across_stations() {
        fn build_meta(title: &str) -> Vec<u8> {
            let meta = format!("StreamTitle='{title}';");
            let blocks = meta.len().div_ceil(16).max(1);
            let mut out = vec![blocks as u8];
            out.extend_from_slice(meta.as_bytes());
            out.resize(1 + blocks * 16, 0);
            out
        }
        fn spawn_station(
            name: &'static str,
            songs: Vec<&'static str>,
        ) -> (u16, std::thread::JoinHandle<()>) {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            let h = std::thread::spawn(move || {
                if let Ok((mut s, _)) = listener.accept() {
                    let mut req = [0u8; 1024];
                    let _ = s.read(&mut req);
                    let metaint = 64usize;
                    let mut out = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: audio/mpeg\r\nicy-name: {name}\r\nicy-genre: Jazz\r\nicy-metaint: {metaint}\r\nConnection: close\r\n\r\n"
                    ).into_bytes();
                    for song in songs {
                        out.extend_from_slice(&vec![0x55u8; metaint]);
                        out.extend_from_slice(&build_meta(song));
                    }
                    out.extend_from_slice(&vec![0x66u8; metaint]);
                    out.push(0);
                    let _ = s.write_all(&out);
                }
            });
            (port, h)
        }
        // Both stations broadcast "Miles Davis - Blue in Green" plus unwanted filler songs.
        let (p1, s1) = spawn_station(
            "Jazz One",
            vec![
                "Unwanted Filler - Track A",
                "Miles Davis - Blue in Green",
                "Other Band - Skip Me",
            ],
        );
        let (p2, s2) = spawn_station(
            "Jazz Two",
            vec!["Miles Davis - Blue in Green", "Another Band - Ignored"],
        );

        let dir = temp_dir("radio-wishlist");
        let mut wl = SongWishlist::default();
        wl.add_entry(WishlistEntry {
            id: "wish-miles".into(),
            artist: Some("Miles Davis".into()),
            title: Some("Blue in Green".into()),
            genre: None,
            query: None,
            match_mode: WishlistMatchMode::Contains,
            max_captures: 1,
            captured_count: 0,
            captured_paths: Vec::new(),
        });

        let mut cfg = RadioCaptureConfig::new(dir.clone());
        cfg.wishlist_only = true;
        let stations = vec![
            RadioStationSpec {
                url: format!("http://127.0.0.1:{p1}/s.mp3"),
                station_name: None,
                genre: None,
            },
            RadioStationSpec {
                url: format!("http://127.0.0.1:{p2}/s.mp3"),
                station_name: None,
                genre: None,
            },
        ];
        let stop = AtomicBool::new(false);
        let summary =
            capture_parallel_radio_streams_with_wishlist(&stations, &cfg, Some(&mut wl), &stop)
                .unwrap();
        s1.join().unwrap();
        s2.join().unwrap();

        // Must capture the wanted song ONCE (cross-station deduplicated) and discard all unwanted songs!
        assert_eq!(summary.wishlist_matches.len(), 1);
        assert_eq!(summary.total_tracks, 1);
        assert_eq!(summary.wishlist_matches[0].artist, "Miles Davis");
        assert_eq!(summary.wishlist_matches[0].title, "Blue in Green");
        assert!(summary.wishlist_matches[0].path.is_file());
        assert!(
            !dir.join("Radio").exists(),
            "wishlist_only must not save unwanted songs under Radio/"
        );
        assert_eq!(wl.entries[0].captured_count, 1);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn podcast_subscriptions_parse_rss_and_atom_download_tag_and_dedup_e2e() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let rss_xml = format!(
            r#"<rss xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">
  <channel>
    <title>Audio Engineering Weekly</title>
    <itunes:author>Studio Lab</itunes:author>
    <itunes:category text="Technology"/>
    <description>Pure Rust sound craft</description>
    <item>
      <guid>ep-guid-001</guid>
      <title><![CDATA[Parametric EQ & Dynamics]]></title>
      <pubDate>Mon, 01 Jan 2026 00:00:00 GMT</pubDate>
      <itunes:duration>42:15</itunes:duration>
      <enclosure url="http://127.0.0.1:{port}/ep1.mp3" type="audio/mpeg" length="512"/>
    </item>
  </channel>
</rss>"#
        );
        let atom_xml = format!(
            r#"<feed xmlns="http://www.w3.org/2005/Atom">
  <title>Broadcast Craft Atom</title>
  <author><name>Sound Desk</name></author>
  <entry>
    <id>atom-ep-1</id>
    <title>Mastering Loudness</title>
    <link rel="enclosure" href="http://127.0.0.1:{port}/ep2.mp3" type="audio/mpeg" length="256"/>
  </entry>
</feed>"#
        );
        let mut routes = HashMap::new();
        routes.insert("/rss.xml".to_owned(), rss_xml.into_bytes());
        routes.insert("/atom.xml".to_owned(), atom_xml.into_bytes());
        routes.insert("/ep1.mp3".to_owned(), vec![0xA1u8; 512]);
        routes.insert("/ep2.mp3".to_owned(), vec![0xB2u8; 256]);
        let srv = std::thread::spawn(move || {
            for _ in 0..6 {
                let Ok((mut s, _)) = listener.accept() else {
                    break;
                };
                let mut req = [0u8; 1024];
                let n = s.read(&mut req).unwrap_or(0);
                let line = String::from_utf8_lossy(&req[..n]);
                assert!(
                    !line.to_ascii_lowercase().contains("disclibrary"),
                    "podcast HTTP fetch leaked digital trail"
                );
                let path = line
                    .lines()
                    .next()
                    .unwrap_or("")
                    .split_whitespace()
                    .nth(1)
                    .unwrap_or("/");
                if let Some(body) = routes.get(path) {
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = s.write_all(hdr.as_bytes());
                    let _ = s.write_all(body);
                }
            }
        });

        let dir = temp_dir("podcasts");
        let mut store = PodcastSubscriptionStore::default();
        let f1 = store
            .subscribe(
                &format!("http://127.0.0.1:{port}/rss.xml"),
                &[],
                Duration::from_secs(5),
            )
            .unwrap();
        assert_eq!(f1.title, "Audio Engineering Weekly");
        assert_eq!(f1.episodes.len(), 1);
        assert_eq!(f1.episodes[0].title, "Parametric EQ & Dynamics");

        let f2 = store
            .subscribe(
                &format!("http://127.0.0.1:{port}/atom.xml"),
                &[],
                Duration::from_secs(5),
            )
            .unwrap();
        assert_eq!(f2.title, "Broadcast Craft Atom");
        assert_eq!(f2.episodes.len(), 1);

        // Search across subscribed podcasts
        let hits = store.search_episodes("Parametric", None, 10);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].2.guid, "ep-guid-001");

        // Download & ID3-tag all episodes
        let downloaded = store
            .download_new_episodes(None, &dir, None, true, &[], Duration::from_secs(5))
            .unwrap();
        assert_eq!(downloaded.len(), 2);
        for art in &downloaded {
            assert!(art.tagged);
            let data = fs::read(&art.path).unwrap();
            assert!(data.starts_with(b"ID3"));
        }

        // Refresh must deduplicate existing GUIDs (0 newly discovered) and 2nd download skips already-downloaded.
        let newly = store.refresh_all(&[], Duration::from_secs(5)).unwrap();
        assert_eq!(newly, 0);
        let second = store
            .download_new_episodes(None, &dir, None, true, &[], Duration::from_secs(5))
            .unwrap();
        assert!(
            second.is_empty(),
            "already-downloaded episodes must not re-download"
        );

        srv.join().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn default_radio_catalog_is_empty_and_rejects_unusable_invalid_hosts() {
        let dir = temp_dir("radio-catalog-honest-empty");
        let cat_path = dir.join("radio_catalog.json");
        assert!(!cat_path.exists());

        // Missing catalog file must return an honest empty catalog, never fake `.invalid` stations.
        let loaded = RadioStationCatalog::load_from_path(&cat_path).unwrap();
        assert!(loaded.entries.is_empty());

        let search_resp = radio_catalog_operation(&serde_json::json!({
            "action": "search",
            "catalog_path": cat_path.display().to_string(),
        }))
        .unwrap();
        assert_eq!(search_resp["catalog_total"], 0);
        assert_eq!(search_resp["total_matches"], 0);
        assert_eq!(search_resp["catalog_loaded"], false);
        assert!(search_resp["results"].as_array().unwrap().is_empty());

        // Importing placeholder `.invalid` stations must skip them while keeping real stream URLs.
        let m3u = "#EXTM3U\n\
#EXTINF:-1 group-title=\"Fake\",Fake Placeholder\n\
https://streams.example.invalid/fake.mp3\n\
#EXTINF:-1 group-title=\"Jazz\",Real Local Jazz\n\
http://127.0.0.1:18080/jazz.mp3\n";
        let import_resp = radio_catalog_operation(&serde_json::json!({
            "action": "import",
            "text": m3u,
            "catalog_path": cat_path.display().to_string(),
        }))
        .unwrap();
        assert_eq!(import_resp["added"], 1);
        assert_eq!(import_resp["catalog_total"], 1);

        // Direct `add` must reject `.invalid` placeholder URLs and accept real URLs.
        let bad_add = radio_catalog_operation(&serde_json::json!({
            "action": "add",
            "name": "Fake",
            "url": "https://streams.example.invalid/broken.mp3",
            "catalog_path": cat_path.display().to_string(),
        }));
        assert!(bad_add.is_err());

        let good_add = radio_catalog_operation(&serde_json::json!({
            "action": "add",
            "name": "Local Rock",
            "genre": "Rock",
            "url": "http://127.0.0.1:18081/rock.aac",
            "catalog_path": cat_path.display().to_string(),
        }))
        .unwrap();
        assert_eq!(good_add["catalog_total"], 2);

        // Loading a stale JSON file containing `.invalid` entries prunes them automatically.
        let poisoned = serde_json::json!({
            "entries": [
                {
                    "id": "old-fake",
                    "name": "Old Fake",
                    "url": "https://streams.example.invalid/old.mp3",
                    "genre": "Jazz",
                    "country": "",
                    "language": "",
                    "codec": "mp3",
                    "bitrate_kbps": 128,
                    "tags": [],
                    "favorite": false,
                    "homepage": null
                },
                {
                    "id": "real-1",
                    "name": "Real Stream",
                    "url": "http://127.0.0.1:18082/real.mp3",
                    "genre": "Jazz",
                    "country": "",
                    "language": "",
                    "codec": "mp3",
                    "bitrate_kbps": 192,
                    "tags": [],
                    "favorite": false,
                    "homepage": null
                }
            ]
        });
        fs::write(&cat_path, serde_json::to_string(&poisoned).unwrap()).unwrap();
        let cleaned = RadioStationCatalog::load_from_path(&cat_path).unwrap();
        assert_eq!(cleaned.entries.len(), 1);
        assert_eq!(cleaned.entries[0].id, "real-1");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn registered_radio_settings_drive_wishlist_only_and_max_parallel_stations() {
        fn build_meta(title: &str) -> Vec<u8> {
            let meta = format!("StreamTitle='{title}';");
            let blocks = meta.len().div_ceil(16).max(1);
            let mut out = vec![blocks as u8];
            out.extend_from_slice(meta.as_bytes());
            out.resize(1 + blocks * 16, 0);
            out
        }

        let _env_lock = crate::overrides::test_env_lock();
        crate::overrides::clear_cli_overrides();
        let data_dir = crate::overrides::TestDataDir::new("radio-settings-wired");
        let out_dir = temp_dir("radio-settings-out");

        // Persist `radio.wishlist_only = true` and `radio.max_parallel_stations = 2` in studio.json.
        let mut reg = crate::settings_registry::SettingsRegistry::new();
        reg.set_user(
            "radio.wishlist_only",
            crate::settings_registry::SettingValue::Bool(true),
        )
        .unwrap();
        reg.set_user(
            "radio.max_parallel_stations",
            crate::settings_registry::SettingValue::Int(2),
        )
        .unwrap();
        fs::write(data_dir.path.join("studio.json"), reg.to_json_string()).unwrap();

        // Save wanted song into the default radio_wishlist.json under DISC_LIBRARY_DATA.
        radio_wishlist_operation(&serde_json::json!({
            "action": "add",
            "id": "wish-1",
            "artist": "Miles Davis",
            "title": "So What",
        }))
        .unwrap();

        // Spawn 6 loopback stations with short pacing so concurrency overlaps cleanly.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        const TOTAL_STATIONS: usize = 6;
        let server_active = Arc::new(AtomicUsize::new(0));
        let server_peak = Arc::new(AtomicUsize::new(0));
        let sa_c = server_active.clone();
        let sp_c = server_peak.clone();
        let server = std::thread::spawn(move || {
            let mut handles = Vec::new();
            for _ in 0..TOTAL_STATIONS {
                let Ok((mut s, _)) = listener.accept() else {
                    break;
                };
                let sa = sa_c.clone();
                let sp = sp_c.clone();
                handles.push(std::thread::spawn(move || {
                    let cur = sa.fetch_add(1, Ordering::AcqRel) + 1;
                    let mut p = sp.load(Ordering::Acquire);
                    while cur > p {
                        match sp.compare_exchange_weak(p, cur, Ordering::AcqRel, Ordering::Acquire)
                        {
                            Ok(_) => break,
                            Err(v) => p = v,
                        }
                    }
                    let mut req = [0u8; 1024];
                    let _ = s.read(&mut req);
                    let metaint = 64usize;
                    let mut resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: audio/mpeg\r\nicy-name: Jazz Station\r\nicy-genre: Jazz\r\nicy-metaint: {metaint}\r\nConnection: close\r\n\r\n"
                    )
                    .into_bytes();
                    resp.extend_from_slice(&vec![0x55u8; metaint]);
                    resp.extend_from_slice(&build_meta("Filler Band - Unwanted"));
                    let _ = s.write_all(&resp);
                    std::thread::sleep(Duration::from_millis(25));
                    let mut part2 = vec![0x66u8; metaint];
                    part2.extend_from_slice(&build_meta("Miles Davis - So What"));
                    part2.extend_from_slice(&vec![0x77u8; metaint]);
                    part2.push(0);
                    let _ = s.write_all(&part2);
                    let _ = s.flush();
                    sa.fetch_sub(1, Ordering::AcqRel);
                }));
            }
            for h in handles {
                let _ = h.join();
            }
        });

        let urls: Vec<String> = (0..TOTAL_STATIONS)
            .map(|i| format!("http://127.0.0.1:{port}/st/{i}.mp3"))
            .collect();
        // Do NOT pass `wishlist_only`, `max_parallel_stations`, or `wishlist_path` —
        // all three must come from saved `studio.json` + default wishlist store!
        let resp = radio_capture_operation(&serde_json::json!({
            "stations": urls,
            "output_dir": out_dir.display().to_string(),
        }))
        .unwrap();
        server.join().unwrap();

        assert_eq!(resp["wishlist_only"], true);
        assert_eq!(resp["max_parallel_stations"], 2);
        let peak = resp["peak_simultaneous_stations"].as_u64().unwrap();
        assert!(
            peak <= 2,
            "radio.max_parallel_stations=2 must bound concurrent stations, saw peak={peak}"
        );
        assert!(
            server_peak.load(Ordering::Acquire) <= 2,
            "server observed > 2 concurrent radio connections: {}",
            server_peak.load(Ordering::Acquire)
        );
        assert_eq!(resp["stations"].as_array().unwrap().len(), TOTAL_STATIONS);
        assert_eq!(resp["wishlist_matches"].as_array().unwrap().len(), 1);
        assert_eq!(resp["total_tracks"], 1);
        assert!(
            !out_dir.join("Radio").exists(),
            "saved radio.wishlist_only=true must discard unwanted tracks without creating Radio/"
        );
        let _ = fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn registered_podcast_auto_download_setting_downloads_on_subscribe_and_refresh() {
        let _env_lock = crate::overrides::test_env_lock();
        crate::overrides::clear_cli_overrides();
        let data_dir = crate::overrides::TestDataDir::new("podcast-autodl-wired");
        let out_off = temp_dir("podcast-autodl-off");
        let out_on = temp_dir("podcast-autodl-on");

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let phase = Arc::new(AtomicUsize::new(1));
        let phase_srv = phase.clone();
        let srv = std::thread::spawn(move || {
            for _ in 0..8 {
                let Ok((mut s, _)) = listener.accept() else {
                    break;
                };
                let mut req = [0u8; 1024];
                let n = s.read(&mut req).unwrap_or(0);
                let first = String::from_utf8_lossy(&req[..n]);
                let path = first
                    .lines()
                    .next()
                    .unwrap_or("")
                    .split_whitespace()
                    .nth(1)
                    .unwrap_or("/");
                let body = match path {
                    "/feed.xml" => {
                        let ep2 = if phase_srv.load(Ordering::Acquire) >= 2 {
                            format!(
                                r#"<item>
      <guid>ep-002</guid>
      <title>Episode Two</title>
      <enclosure url="http://127.0.0.1:{port}/ep2.mp3" type="audio/mpeg" length="384"/>
    </item>"#
                            )
                        } else {
                            String::new()
                        };
                        format!(
                            r#"<rss><channel>
  <title>Auto Download Show</title>
  <item>
    <guid>ep-001</guid>
    <title>Episode One</title>
    <enclosure url="http://127.0.0.1:{port}/ep1.mp3" type="audio/mpeg" length="256"/>
  </item>
  {ep2}
</channel></rss>"#
                        )
                        .into_bytes()
                    }
                    "/ep1.mp3" => vec![0xA1u8; 256],
                    "/ep2.mp3" => vec![0xB2u8; 384],
                    _ => Vec::new(),
                };
                let hdr = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = s.write_all(hdr.as_bytes());
                let _ = s.write_all(&body);
            }
        });

        // 1. Default `podcast.auto_download = false`: subscribe must NOT auto-download.
        let mut reg = crate::settings_registry::SettingsRegistry::new();
        reg.set_user(
            "podcast.auto_download",
            crate::settings_registry::SettingValue::Bool(false),
        )
        .unwrap();
        fs::write(data_dir.path.join("studio.json"), reg.to_json_string()).unwrap();

        let store_off = out_off.join("store.json");
        let sub_off = podcast_subscriptions_operation(&serde_json::json!({
            "action": "subscribe",
            "url": format!("http://127.0.0.1:{port}/feed.xml"),
            "store_path": store_off.display().to_string(),
            "output_dir": out_off.display().to_string(),
        }))
        .unwrap();
        assert_eq!(sub_off["auto_download"], false);
        assert_eq!(sub_off["auto_downloaded_count"], 0);
        assert!(!out_off.join("Podcasts").exists());

        // 2. Enable `podcast.auto_download = true` in studio.json: subscribe downloads Episode 1.
        reg.set_user(
            "podcast.auto_download",
            crate::settings_registry::SettingValue::Bool(true),
        )
        .unwrap();
        fs::write(data_dir.path.join("studio.json"), reg.to_json_string()).unwrap();

        let store_on = out_on.join("store.json");
        let sub_on = podcast_subscriptions_operation(&serde_json::json!({
            "action": "subscribe",
            "url": format!("http://127.0.0.1:{port}/feed.xml"),
            "store_path": store_on.display().to_string(),
            "output_dir": out_on.display().to_string(),
        }))
        .unwrap();
        assert_eq!(sub_on["auto_download"], true);
        assert_eq!(sub_on["auto_downloaded_count"], 1);
        let ep1_path = PathBuf::from(
            sub_on["auto_downloaded_episodes"][0]["path"]
                .as_str()
                .unwrap(),
        );
        assert!(ep1_path.is_file());
        assert!(fs::read(&ep1_path).unwrap().starts_with(b"ID3"));

        // 3. Publish Episode 2 and run `refresh`: automatically discovers & downloads Episode 2 only.
        phase.store(2, Ordering::Release);
        let ref_on = podcast_subscriptions_operation(&serde_json::json!({
            "action": "refresh",
            "store_path": store_on.display().to_string(),
            "output_dir": out_on.display().to_string(),
        }))
        .unwrap();
        assert_eq!(ref_on["newly_discovered_episodes"], 1);
        assert_eq!(ref_on["auto_download"], true);
        assert_eq!(ref_on["auto_downloaded_count"], 1);
        assert_eq!(ref_on["auto_downloaded_episodes"][0]["guid"], "ep-002");
        let ep2_path = PathBuf::from(
            ref_on["auto_downloaded_episodes"][0]["path"]
                .as_str()
                .unwrap(),
        );
        assert!(ep2_path.is_file());
        assert!(fs::read(&ep2_path).unwrap().starts_with(b"ID3"));

        drop(srv);
        let _ = fs::remove_dir_all(&out_off);
        let _ = fs::remove_dir_all(&out_on);
    }

    #[test]
    fn parsed_url_splits_query_and_fragment_without_slash() {
        let q = ParsedUrl::parse("https://host?x=1").unwrap();
        assert_eq!(q.scheme, "https");
        assert_eq!(q.host, "host");
        assert_eq!(q.port, 443);
        assert_eq!(q.path, "/?x=1");

        let q_slash = ParsedUrl::parse("https://host?x=1&cb=a/b#frag").unwrap();
        assert_eq!(q_slash.host, "host");
        assert_eq!(q_slash.port, 443);
        assert_eq!(q_slash.path, "/?x=1&cb=a/b");

        let v6 = ParsedUrl::parse("http://[::1]:8080?mode=live#top").unwrap();
        assert_eq!(v6.host, "[::1]");
        assert_eq!(v6.port, 8080);
        assert_eq!(v6.path, "/?mode=live");

        let frag_only = ParsedUrl::parse("http://example.invalid#top").unwrap();
        assert_eq!(frag_only.host, "example.invalid");
        assert_eq!(frag_only.path, "/");

        assert!(ParsedUrl::parse("https://?x=1").is_err());

        assert_eq!(
            resolve_url("https://host?x=1", "styles/app.css").unwrap(),
            "https://host/styles/app.css"
        );
        assert_eq!(
            resolve_url("https://host/styles/app.css", "../assets/logo.png").unwrap(),
            "https://host/assets/logo.png"
        );
        assert_eq!(
            resolve_url("https://host/overlay?a=1", "?b=2").unwrap(),
            "https://host/overlay?b=2"
        );
    }
}
