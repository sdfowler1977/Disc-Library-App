//! The headless constant-feed rolling replay: the tray control surface, the
//! save adapter over the replay ring and the encode-overload controller.
//!
//! A capture runs headless: it feeds its encoded packets into the rolling
//! replay ring (the replay buffer module) without a window in sight, and the
//! product controls it from the system tray. This module is the wiring
//! between the three:
//!
//! - the feed lifecycle. The feed is stopped or running; a stopped feed
//!   refuses packets, a running feed admits them into the ring. The tray
//!   menu carries the start and stop entry, and the same entry is reachable
//!   from the product's own event loop, so the lifecycle works identically
//!   with and without the shell's icon.
//! - the tray. The tray boundary (`disc_os_ffi::tray_win`) shows the icon,
//!   carries the menu and reports the events. This module builds the menu,
//!   keeps the tooltip current, dispatches the events and queues the owner
//!   actions - open the window, quit - for the product's loop to drain. On
//!   platforms without a tray the boundary is a no-op parity: the same API
//!   compiles, shows nothing and delivers nothing, and the controller runs
//!   headless exactly the same.
//! - the save adapter. It drives the replay ring: ingest accounts every
//!   packet against the video and audio tracks, a window change keeps the
//!   retained packets, and a save hands the ring's keyframe-aligned clip to
//!   a clip file. The clip file is this product's own container: a fixed
//!   magic, then one record per packet - the kind, the presentation
//!   timestamp and the bytes - so a saved replay reads back exactly what
//!   the ring delivered.
//! - the overload controller. The encoder reports per-frame observations:
//!   the encode time against the frame budget and whether the frame was
//!   dropped. A frame that is dropped or runs past its budget is late;
//!   three consecutive late frames step the encode tier down one rung, and
//!   ten consecutive frames with headroom step it back up. The controller
//!   never touches the ring, so a step down cannot lose buffered material,
//!   and it never panics at the ladder ends.
//!
//! The retention window is runtime-adjustable with no artificial floor or
//! ceiling: any valid positive window (`>= 1 ms`) is admitted, the tray
//! presets are thirty seconds, ten minutes and one hour, and the product may
//! set any smaller or larger positive window it likes.
//!
//! The module starts no external program, holds no unsafe code and depends
//! only on the standard library and the tray boundary.

// ---------------------------------------------------------------------------
// The dependencies
// ---------------------------------------------------------------------------

/// The rolling replay ring shared with the product capture and bridge layers.
use crate::replay_buffer as replay_ring;

use disc_os_ffi::tray_win::{MenuItemSpec, Tray, TrayEvent, TraySpec};
use std::collections::VecDeque;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

/// The replay vocabulary the controller's surface exposes: the capture
/// modes, the packet types, the ring, its configuration and errors, the
/// clip receipts and the window snapshot. Consumers - the product's loop
/// and the checks - name these through this module.
pub use replay_ring::{
    CaptureMode, FlushedClip, PacketKind, ReplayBuffer, ReplayConfig, ReplayError, ReplayPacket,
    ReplayWindow,
};

// ---------------------------------------------------------------------------
// The tray menu vocabulary
// ---------------------------------------------------------------------------

/// The menu entry that starts or stops the feed. One entry, two labels:
/// the label follows the feed state.
pub const MENU_START_STOP: u32 = 1;
/// The menu entry that saves the replay window.
pub const MENU_SAVE_REPLAY: u32 = 2;
/// The menu entry that keeps the last thirty seconds.
pub const MENU_KEEP_SHORT: u32 = 3;
/// The menu entry that keeps the last ten minutes.
pub const MENU_KEEP_MEDIUM: u32 = 4;
/// The menu entry that keeps the last hour.
pub const MENU_KEEP_LONG: u32 = 5;
/// The menu entry that opens the product window.
pub const MENU_OPEN_WINDOW: u32 = 6;
/// The menu entry that quits the product.
pub const MENU_QUIT: u32 = 7;

/// The smallest valid retention window: one millisecond. Any valid positive
/// window (`>= 1 ms`) is honored without an artificial floor or ceiling.
pub const MIN_RETENTION_MS: u64 = 1;

/// The tray preset: the last thirty seconds.
pub const KEEP_SHORT_MS: u64 = 30_000;
/// The tray preset: the last ten minutes.
pub const KEEP_MEDIUM_MS: u64 = 600_000;
/// The tray preset: the last hour.
pub const KEEP_LONG_MS: u64 = 3_600_000;

// ---------------------------------------------------------------------------
// The clip file vocabulary
// ---------------------------------------------------------------------------

/// The clip file container magic. A clip file opens with these four bytes
/// and carries nothing else before its first packet record.
pub const CLIP_MAGIC: [u8; 4] = *b"DLC1";
/// The clip file extension. Saves use compliant UTC timestamp names
/// (`Disc-Library__Replay-Clip__YYYY-MM-DD__HH-MM-SSZ.dclip`) without
/// sequence numbers and never overwrite existing clips.
pub const CLIP_EXTENSION: &str = ".dclip";

/// Convert Unix seconds since 1970-01-01T00:00:00Z to UTC `(Y, M, D, h, m, s)`.
fn civil_utc_from_unix_secs(secs: i64) -> (i64, u32, u32, u32, u32, u32) {
    let days = secs.div_euclid(86_400);
    let sec_of_day = secs.rem_euclid(86_400) as u32;
    let hour = sec_of_day / 3600;
    let minute = (sec_of_day % 3600) / 60;
    let second = sec_of_day % 60;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
    let year = y + i64::from(month <= 2);
    (year, month, day, hour, minute, second)
}

/// Generate a six-letter lowercase collision disambiguator containing only
/// safe letters (no digits, no `a`/`A`, no `v`/`V`) so same-second saves are
/// globally unique without sequence numbers or prohibited patterns.
fn non_sequential_disambiguator(salt: u64) -> String {
    const ALPHABET: &[u8] = b"bcdfghjkmnpqrstwxyz";
    static ENTROPY_MIX: AtomicU64 = AtomicU64::new(0x9E37_79B9_7F4A_7C15);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let prev = ENTROPY_MIX.fetch_add(0xBF58_476D_1CE4_E5B9, Ordering::Relaxed);
    let mut state = nanos
        ^ prev.rotate_left(17)
        ^ u64::from(std::process::id()).wrapping_mul(0x94D0_49BB_1331_11EB)
        ^ salt.wrapping_mul(0xD6E8_FEB8_6659_FD93);
    let mut out = String::with_capacity(6);
    for _ in 0..6 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let idx = (z as usize) % ALPHABET.len();
        out.push(ALPHABET[idx] as char);
    }
    out
}

/// Build a compliant, unique `.dclip` path inside `directory` without sequence
/// numbers, never returning a path that already exists on disk.
fn next_unique_clip_path(directory: &Path, attempt: u64) -> PathBuf {
    let unix_secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX))
        .unwrap_or(0);
    let (year, month, day, hour, minute, second) = civil_utc_from_unix_secs(unix_secs);
    let base = format!(
        "Disc-Library__Replay-Clip__{year:04}-{month:02}-{day:02}__{hour:02}-{minute:02}-{second:02}Z"
    );
    if attempt == 0 {
        let candidate = directory.join(format!("{base}{CLIP_EXTENSION}"));
        if !candidate.exists() {
            return candidate;
        }
    }
    for retry in 0..128u64 {
        let tag = non_sequential_disambiguator(attempt.wrapping_mul(257).wrapping_add(retry + 1));
        let candidate = directory.join(format!("{base}__{tag}{CLIP_EXTENSION}"));
        if !candidate.exists() {
            return candidate;
        }
    }
    let tag_a = non_sequential_disambiguator(attempt ^ 0x5555_5555);
    let tag_b = non_sequential_disambiguator(attempt ^ 0xAAAA_AAAA);
    directory.join(format!("{base}__{tag_a}{tag_b}{CLIP_EXTENSION}"))
}

/// Validate that a tray replay clip filename follows the portable UTC naming
/// contract (`Disc-Library__Replay-Clip__YYYY-MM-DD__HH-MM-SSZ[__tag].dclip`)
/// with no sequence numbers and no `A`+digit tokens.
pub fn is_compliant_clip_filename(name: &str) -> bool {
    let Some(stem) = name.strip_suffix(CLIP_EXTENSION) else {
        return false;
    };
    let Some(rest) = stem.strip_prefix("Disc-Library__Replay-Clip__") else {
        return false;
    };
    // Enforce the A-plus-digit naming ban across the entire filename.
    let bytes = name.as_bytes();
    for pair in bytes.windows(2) {
        if pair[0].eq_ignore_ascii_case(&b'a') && pair[1].is_ascii_digit() {
            return false;
        }
    }
    let (timestamp_part, tag_part) = match rest.split_once("__") {
        Some((date, after_date)) => match after_date.split_once("__") {
            Some((time, tag)) => (format!("{date}__{time}"), Some(tag)),
            None => (format!("{date}__{after_date}"), None),
        },
        None => return false,
    };
    // Expected timestamp format: YYYY-MM-DD__HH-MM-SSZ (21 bytes).
    let ts = timestamp_part.as_bytes();
    if ts.len() != 21 {
        return false;
    }
    let digits = [0, 1, 2, 3, 5, 6, 8, 9, 12, 13, 15, 16, 18, 19];
    if !digits.iter().all(|&i| ts[i].is_ascii_digit()) {
        return false;
    }
    if ts[4] != b'-'
        || ts[7] != b'-'
        || ts[10] != b'_'
        || ts[11] != b'_'
        || ts[14] != b'-'
        || ts[17] != b'-'
        || ts[20] != b'Z'
    {
        return false;
    }
    if let Some(tag) = tag_part {
        if tag.is_empty() || !tag.bytes().all(|b| b.is_ascii_lowercase()) {
            return false;
        }
    }
    true
}

// ---------------------------------------------------------------------------
// The feed state
// ---------------------------------------------------------------------------

/// Whether the capture feed admits packets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeedState {
    /// The feed is stopped: it refuses packets and the ring keeps what it
    /// holds.
    Stopped,
    /// The feed is running: it admits packets into the ring.
    Running,
}

// ---------------------------------------------------------------------------
// The encode tiers and the overload controller
// ---------------------------------------------------------------------------

/// The encode quality tiers. A step down lowers the tier one rung; a step
/// up raises it one rung. The tiers name the encode settings the product
/// runs; this module only moves the rung and reports the move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncodeTier {
    /// The full quality rung.
    Full,
    /// The reduced quality rung.
    Reduced,
    /// The minimal quality rung.
    Minimal,
}

impl EncodeTier {
    /// The tier one rung down, or None at the bottom of the ladder.
    pub fn step_down(self) -> Option<EncodeTier> {
        match self {
            EncodeTier::Full => Some(EncodeTier::Reduced),
            EncodeTier::Reduced => Some(EncodeTier::Minimal),
            EncodeTier::Minimal => None,
        }
    }

    /// The tier one rung up, or None at the top of the ladder.
    pub fn step_up(self) -> Option<EncodeTier> {
        match self {
            EncodeTier::Minimal => Some(EncodeTier::Reduced),
            EncodeTier::Reduced => Some(EncodeTier::Full),
            EncodeTier::Full => None,
        }
    }

    /// The note the tooltip carries when the tier is not full.
    pub fn note(self) -> Option<&'static str> {
        match self {
            EncodeTier::Full => None,
            EncodeTier::Reduced => Some("reduced quality"),
            EncodeTier::Minimal => Some("minimal quality"),
        }
    }
}

/// One frame the encoder reports back: when it belongs, how long the encode
/// took against the frame budget, and whether the frame was dropped.
#[derive(Clone, Copy, Debug)]
pub struct FrameObservation {
    /// The frame's presentation timestamp in milliseconds.
    pub pts_ms: u64,
    /// How long the encode took, in milliseconds.
    pub encode_ms: u64,
    /// The frame budget the encode had, in milliseconds.
    pub budget_ms: u64,
    /// Whether the frame was dropped instead of encoded.
    pub dropped: bool,
}

impl FrameObservation {
    /// Build one observation.
    pub fn new(pts_ms: u64, encode_ms: u64, budget_ms: u64, dropped: bool) -> Self {
        FrameObservation {
            pts_ms,
            encode_ms,
            budget_ms,
            dropped,
        }
    }

    /// Whether the frame was late: dropped, or encoded past its budget.
    pub fn is_late(&self) -> bool {
        self.dropped || self.encode_ms > self.budget_ms
    }

    /// Whether the frame carried headroom: not late, and the encode took at
    /// most three fifths of the budget.
    pub fn has_headroom(&self) -> bool {
        !self.is_late() && self.encode_ms * 5 <= self.budget_ms * 3
    }
}

/// One tier move the controller made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TierChange {
    /// The tier before the move.
    pub from: EncodeTier,
    /// The tier after the move.
    pub to: EncodeTier,
    /// The observation timestamp that triggered the move.
    pub at_pts_ms: u64,
    /// Whether the move was a step up; false is a step down.
    pub step_up: bool,
}

/// The consecutive-late-frame count that steps the tier down.
const STEP_DOWN_STREAK: u32 = 3;
/// The consecutive-headroom-frame count that steps the tier up.
const STEP_UP_STREAK: u32 = 10;

/// The encode-overload controller: it watches the encoder's frame
/// observations, steps the encode tier down under sustained overload and
/// steps it back up when headroom returns.
///
/// The controller is a pure state machine: it holds the tier and the two
/// streaks, and nothing else. It never touches the replay ring, so a step
/// down cannot lose buffered material, and at the ladder ends it simply
/// holds: the streaks reset and the tier stays.
#[derive(Clone, Debug)]
pub struct OverloadController {
    tier: EncodeTier,
    bad_streak: u32,
    good_streak: u32,
    changes: Vec<TierChange>,
}

impl OverloadController {
    /// Build a controller at the full quality rung.
    pub fn new() -> OverloadController {
        OverloadController {
            tier: EncodeTier::Full,
            bad_streak: 0,
            good_streak: 0,
            changes: Vec::new(),
        }
    }

    /// The current tier.
    pub fn tier(&self) -> EncodeTier {
        self.tier
    }

    /// Every tier move the controller has made, in order.
    pub fn changes(&self) -> &[TierChange] {
        &self.changes
    }

    /// Feed one frame observation. A late frame extends the bad streak and
    /// resets the good one; a headroom frame extends the good streak and
    /// resets the bad one; a frame in between changes nothing. Three
    /// consecutive late frames step the tier down; ten consecutive headroom
    /// frames step it back up. The returned value is the move, when one
    /// happened.
    pub fn observe(&mut self, observation: &FrameObservation) -> Option<TierChange> {
        if observation.is_late() {
            self.bad_streak += 1;
            self.good_streak = 0;
            if self.bad_streak < STEP_DOWN_STREAK {
                return None;
            }
            self.bad_streak = 0;
            let next = self.tier.step_down()?;
            let change = TierChange {
                from: self.tier,
                to: next,
                at_pts_ms: observation.pts_ms,
                step_up: false,
            };
            self.tier = next;
            self.changes.push(change);
            return Some(change);
        }
        if observation.has_headroom() {
            self.good_streak += 1;
            self.bad_streak = 0;
            if self.good_streak < STEP_UP_STREAK {
                return None;
            }
            self.good_streak = 0;
            let next = self.tier.step_up()?;
            let change = TierChange {
                from: self.tier,
                to: next,
                at_pts_ms: observation.pts_ms,
                step_up: true,
            };
            self.tier = next;
            self.changes.push(change);
            return Some(change);
        }
        None
    }
}

impl Default for OverloadController {
    fn default() -> Self {
        OverloadController::new()
    }
}

// ---------------------------------------------------------------------------
// The track accounting
// ---------------------------------------------------------------------------

/// What the adapter has seen on each track, for the whole session: one
/// counter pair per packet kind. The accounting survives window changes and
/// feeds never stop it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TrackAccounting {
    /// The configuration packets ingested.
    pub config_packets: u64,
    /// The configuration bytes ingested.
    pub config_bytes: u64,
    /// The key frames ingested.
    pub key_frames: u64,
    /// The key frame bytes ingested.
    pub key_frame_bytes: u64,
    /// The difference frames ingested.
    pub delta_frames: u64,
    /// The difference frame bytes ingested.
    pub delta_frame_bytes: u64,
    /// The audio blocks ingested.
    pub audio_blocks: u64,
    /// The audio bytes ingested.
    pub audio_bytes: u64,
}

impl TrackAccounting {
    /// The video packets: the key frames plus the differences.
    pub fn video_packets(&self) -> u64 {
        self.key_frames + self.delta_frames
    }

    /// The video bytes: the key frame bytes plus the difference bytes.
    pub fn video_bytes(&self) -> u64 {
        self.key_frame_bytes + self.delta_frame_bytes
    }

    /// Every packet ingested on every track.
    pub fn total_packets(&self) -> u64 {
        self.config_packets + self.video_packets() + self.audio_blocks
    }

    /// Every byte ingested on every track.
    pub fn total_bytes(&self) -> u64 {
        self.config_bytes + self.video_bytes() + self.audio_bytes
    }
}

// ---------------------------------------------------------------------------
// The clip file errors
// ---------------------------------------------------------------------------

/// Why a clip file write or read failed.
#[derive(Debug)]
pub enum ClipError {
    /// The file system refused the operation.
    Io(std::io::Error),
    /// The file does not open with the clip magic.
    BadMagic,
    /// The file ends in the middle of a record.
    Truncated,
    /// The file carries a packet kind the vocabulary does not name.
    UnknownKind(u8),
}

impl std::fmt::Display for ClipError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ClipError::Io(e) => write!(f, "the clip file failed: {e}"),
            ClipError::BadMagic => write!(f, "the clip file does not open with the clip magic"),
            ClipError::Truncated => write!(f, "the clip file ends in the middle of a record"),
            ClipError::UnknownKind(code) => {
                write!(f, "the clip file carries the unknown packet kind {code}")
            }
        }
    }
}

impl std::error::Error for ClipError {}

impl From<std::io::Error> for ClipError {
    fn from(e: std::io::Error) -> ClipError {
        ClipError::Io(e)
    }
}

// ---------------------------------------------------------------------------
// The clip file: write and read
// ---------------------------------------------------------------------------

/// RAII cleanup guard for a sibling staging file. Removes the staging file on
/// drop unless explicitly disarmed after an atomic move transfers it to its
/// final destination. Never touches the final destination path.
struct StagingFileGuard {
    path: PathBuf,
    armed: bool,
}

impl StagingFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for StagingFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Create a unique sibling staging file in `parent` using `create_new(true)`.
fn create_staging_clip_file(
    parent: &Path,
    file_name: &str,
) -> std::io::Result<(std::fs::File, StagingFileGuard)> {
    static STAGING_SALT: AtomicU64 = AtomicU64::new(1);
    for attempt in 0..16u64 {
        let salt = STAGING_SALT
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_mul(31)
            .wrapping_add(attempt);
        let nonce = non_sequential_disambiguator(salt);
        let candidate = parent.join(format!(".{file_name}.{nonce}.tmp"));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => return Ok((file, StagingFileGuard::new(candidate))),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        format!(
            "could not allocate a unique clip staging file in {}",
            parent.display()
        ),
    ))
}

/// Stream a validated clip into a sibling staging file and flush/sync its data
/// before publication.
fn write_clip_to_staging_file(file: std::fs::File, clip: &FlushedClip) -> Result<(), ClipError> {
    let mut writer = std::io::BufWriter::with_capacity(64 * 1024, file);
    writer.write_all(&CLIP_MAGIC)?;
    for packet in &clip.packets {
        packet
            .kind
            .encode_wire(&mut writer)
            .map_err(ClipError::from_replay)?;
        writer.write_all(&packet.pts_ms.to_le_bytes())?;
        writer.write_all(&(packet.bytes.len() as u64).to_le_bytes())?;
        writer.write_all(&packet.bytes)?;
    }
    writer.flush()?;
    let file = writer
        .into_inner()
        .map_err(|err| ClipError::Io(err.into_error()))?;
    file.sync_data()?;
    Ok(())
}

/// Publish a fully written sibling staging file to `destination` atomically
/// without replacing an existing file and without ever streaming directly into
/// `destination`.
///
/// 1. Try an atomic, no-replace move supported by the target filesystem
///    (`renameat2(RENAME_NOREPLACE)` on Linux, `MoveFileW` on Windows,
///    `renamex_np(RENAME_EXCL)` on macOS), which works atomically even on
///    filesystems without hard-link support (e.g. FAT32/exFAT).
/// 2. If the target filesystem does not support atomic no-replace moves
///    (`ErrorKind::Unsupported`), fall back to atomic `hard_link` publication
///    and unlink the staging name.
/// 3. Never stream into `destination` on failure; `staging` stays armed for
///    cleanup so failed publications leave no staging or partial destination
///    artifacts behind.
fn publish_staged_clip_with<M, L>(
    staging: &mut StagingFileGuard,
    destination: &Path,
    try_atomic_move: M,
    try_hard_link: L,
) -> Result<(), ClipError>
where
    M: FnOnce(&Path, &Path) -> std::io::Result<()>,
    L: FnOnce(&Path, &Path) -> std::io::Result<()>,
{
    match try_atomic_move(staging.path(), destination) {
        Ok(()) => {
            staging.disarm();
            Ok(())
        }
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => Err(ClipError::Io(err)),
        Err(err) if err.kind() == std::io::ErrorKind::Unsupported => {
            try_hard_link(staging.path(), destination).map_err(ClipError::Io)?;
            // The destination now points to the finished inode; let the guard
            // unlink only the private sibling staging name.
            Ok(())
        }
        Err(err) => Err(ClipError::Io(err)),
    }
}

fn write_clip_file_with<W, M, L>(
    path: &Path,
    clip: &FlushedClip,
    write_staging: W,
    try_atomic_move: M,
    try_hard_link: L,
) -> Result<(), ClipError>
where
    W: FnOnce(std::fs::File, &FlushedClip) -> Result<(), ClipError>,
    M: FnOnce(&Path, &Path) -> std::io::Result<()>,
    L: FnOnce(&Path, &Path) -> std::io::Result<()>,
{
    if path.is_dir() {
        return Err(ClipError::Io(std::io::Error::new(
            std::io::ErrorKind::IsADirectory,
            format!("clip target {} is a directory", path.display()),
        )));
    }
    if path.try_exists()? {
        return Err(ClipError::Io(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            format!("clip target {} already exists", path.display()),
        )));
    }
    // Validate every packet kind before creating any staging file on disk.
    for packet in &clip.packets {
        packet.kind.validate().map_err(ClipError::from_replay)?;
    }
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "clip.dclip".to_string());
    let (file, mut staging) = create_staging_clip_file(parent, &file_name)?;
    write_staging(file, clip)?;
    publish_staged_clip_with(&mut staging, path, try_atomic_move, try_hard_link)
}

/// Write one clip to a file atomically via a staging sibling file, streaming
/// packet bytes directly to disk without duplicating the clip in a second heap
/// buffer, and never overwriting an existing file at `path`.
///
/// The file opens with the clip magic and then carries one record per packet:
/// the wire kind (1 byte for primary packets and compact auxiliary audio tracks
/// `1..=126`, or `0xFF` + 4-byte little-endian track index for tracks `>= 127`),
/// the presentation timestamp (8 bytes LE), the byte length (8 bytes LE), and
/// the packet bytes.
pub fn write_clip_file(path: &Path, clip: &FlushedClip) -> Result<(), ClipError> {
    write_clip_file_with(
        path,
        clip,
        write_clip_to_staging_file,
        disc_os_ffi::fs::atomic_move_no_replace,
        |src, dst| std::fs::hard_link(src, dst),
    )
}

/// Read one clip file back. Every record is validated: the magic, the kind
/// code (both legacy single-byte codes and extended auxiliary audio track
/// records) and the record length. The returned packets carry exactly the
/// bytes the file holds.
pub fn read_clip_file(path: &Path) -> Result<Vec<ReplayPacket>, ClipError> {
    let bytes = std::fs::read(path)?;
    if bytes.len() < CLIP_MAGIC.len() || bytes[..CLIP_MAGIC.len()] != CLIP_MAGIC {
        return Err(ClipError::BadMagic);
    }
    let mut offset = CLIP_MAGIC.len();
    let mut packets = Vec::new();
    while offset < bytes.len() {
        let kind = match PacketKind::decode_wire(&bytes, &mut offset) {
            Ok(kind) => kind,
            Err(None) => return Err(ClipError::Truncated),
            Err(Some(code)) => return Err(ClipError::UnknownKind(code)),
        };
        // Remaining fixed record header after kind: timestamp (8) + length (8).
        if bytes.len() - offset < 16 {
            return Err(ClipError::Truncated);
        }
        let pts_ms = u64::from_le_bytes(bytes[offset..offset + 8].try_into().expect("eight bytes"));
        offset += 8;
        let length = u64::from_le_bytes(bytes[offset..offset + 8].try_into().expect("eight bytes"));
        offset += 8;
        let length = usize::try_from(length).map_err(|_| ClipError::Truncated)?;
        let end = offset.checked_add(length).ok_or(ClipError::Truncated)?;
        if end > bytes.len() {
            return Err(ClipError::Truncated);
        }
        packets.push(ReplayPacket {
            kind,
            pts_ms,
            bytes: bytes[offset..end].to_vec(),
        });
        offset = end;
    }
    Ok(packets)
}

// ---------------------------------------------------------------------------
// The save adapter
// ---------------------------------------------------------------------------

/// What a save produced: the clip file's path and the ring's receipt.
#[derive(Clone, Debug)]
pub struct SavedClip {
    /// The clip file the save wrote.
    pub path: PathBuf,
    /// The ring's receipt for the saved clip.
    pub clip: FlushedClip,
}

/// The adapter that drives the replay ring for the tray's saves.
///
/// The adapter owns the ring and the session's track accounting. Ingest
/// admits one packet and accounts it; a window change reconfigures the ring
/// in place, preserving retained packets and any waiting configuration
/// packet; a save snapshots the ring's keyframe-aligned clip, publishes the
/// clip file, and removes delivered packets only after publication succeeds.
pub struct ReplaySaveAdapter {
    ring: ReplayBuffer,
    accounting: TrackAccounting,
}

impl ReplaySaveAdapter {
    /// Build an adapter for a mode under a window and a byte budget.
    pub fn new(
        mode: CaptureMode,
        retention_ms: u64,
        budget_bytes: u64,
    ) -> Result<ReplaySaveAdapter, ReplayError> {
        Ok(ReplaySaveAdapter {
            ring: ReplayBuffer::new(ReplayConfig::new(mode, retention_ms, budget_bytes)?),
            accounting: TrackAccounting::default(),
        })
    }

    /// The ring, for inspection.
    pub fn ring(&self) -> &ReplayBuffer {
        &self.ring
    }

    /// The session's track accounting.
    pub fn accounting(&self) -> &TrackAccounting {
        &self.accounting
    }

    /// Admit one packet into the ring and account it. A refused packet -
    /// one larger than the whole byte budget - is not counted.
    pub fn ingest(&mut self, packet: ReplayPacket) -> Result<(), ReplayError> {
        let kind = packet.kind;
        let size = packet.bytes.len() as u64;
        self.ring.push(packet)?;
        match kind {
            PacketKind::Config => {
                self.accounting.config_packets += 1;
                self.accounting.config_bytes += size;
            }
            PacketKind::KeyFrame => {
                self.accounting.key_frames += 1;
                self.accounting.key_frame_bytes += size;
            }
            PacketKind::DeltaFrame => {
                self.accounting.delta_frames += 1;
                self.accounting.delta_frame_bytes += size;
            }
            PacketKind::Audio | PacketKind::AudioAux(_) => {
                self.accounting.audio_blocks += 1;
                self.accounting.audio_bytes += size;
            }
        }
        Ok(())
    }

    /// Change the retention window in place, keeping retained packets, any
    /// waiting configuration packet, and the timeline anchor while immediately
    /// enforcing the updated retention window and byte budget.
    pub fn set_retention(&mut self, retention_ms: u64) -> Result<(), ReplayError> {
        let mode = self.ring.config().mode();
        let budget = self.ring.config().budget_bytes();
        let config = ReplayConfig::new(mode, retention_ms, budget)?;
        self.ring.reconfigure(config);
        Ok(())
    }

    /// Change the resident byte budget in place while preserving retained
    /// packets and any waiting configuration packet.
    pub fn set_budget_bytes(&mut self, budget_bytes: u64) -> Result<(), ReplayError> {
        let mode = self.ring.config().mode();
        let retention = self.ring.config().retention_ms();
        let config = ReplayConfig::new(mode, retention, budget_bytes)?;
        self.ring.reconfigure(config);
        Ok(())
    }

    /// Change the capture mode in place while preserving retained packets and
    /// any waiting configuration packet.
    pub fn set_mode(&mut self, mode: CaptureMode) -> Result<(), ReplayError> {
        let retention = self.ring.config().retention_ms();
        let budget = self.ring.config().budget_bytes();
        let config = ReplayConfig::new(mode, retention, budget)?;
        self.ring.reconfigure(config);
        Ok(())
    }

    /// Save the window ending at `end_ms`: the ring's flush, keyframe
    /// aligned, multi track. The packets newer than the window stay in the
    /// ring; an empty ring yields an empty clip.
    pub fn save(&mut self, end_ms: u64, window_ms: u64) -> Result<FlushedClip, ReplayError> {
        self.ring.flush(end_ms, window_ms)
    }

    /// Snapshot the window ending at the newest timestamp seen under the
    /// ring's current window, write and publish the clip to `path`, and remove
    /// delivered packets from the ring only after publication succeeds.
    pub fn save_to_file(&mut self, path: &Path) -> Result<SavedClip, ClipError> {
        let end_ms = self.ring.newest_pts_ms();
        let window_ms = self.ring.config().retention_ms();
        let clip = self.ring.flush_after(end_ms, window_ms, |snapshot| {
            write_clip_file(path, snapshot)
        })?;
        Ok(SavedClip {
            path: path.to_path_buf(),
            clip,
        })
    }
}

impl From<ReplayError> for ClipError {
    fn from(error: ReplayError) -> ClipError {
        ClipError::from_replay(error)
    }
}

impl ClipError {
    /// Map a ring error onto the clip error vocabulary. The ring's errors
    /// are configuration and budget failures; a save surfaces them as clip
    /// failures because the save is the caller's boundary.
    fn from_replay(error: ReplayError) -> ClipError {
        ClipError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            error.to_string(),
        ))
    }
}

// ---------------------------------------------------------------------------
// The capture errors
// ---------------------------------------------------------------------------

/// Why a tray-driven capture operation failed.
#[derive(Debug)]
pub enum CaptureError {
    /// The feed is stopped and refuses packets.
    FeedStopped,
    /// No save directory is set, so a save has nowhere to write.
    NoSaveDirectory,
    /// The replay ring refused the operation.
    Replay(ReplayError),
    /// The clip file failed.
    Clip(ClipError),
}

impl std::fmt::Display for CaptureError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CaptureError::FeedStopped => write!(f, "the feed is stopped"),
            CaptureError::NoSaveDirectory => write!(f, "no save directory is set"),
            CaptureError::Replay(e) => write!(f, "the replay ring failed: {e}"),
            CaptureError::Clip(e) => write!(f, "the clip file failed: {e}"),
        }
    }
}

impl std::error::Error for CaptureError {}

impl From<ReplayError> for CaptureError {
    fn from(e: ReplayError) -> CaptureError {
        CaptureError::Replay(e)
    }
}

impl From<ClipError> for CaptureError {
    fn from(e: ClipError) -> CaptureError {
        CaptureError::Clip(e)
    }
}

// ---------------------------------------------------------------------------
// The owner actions and the status snapshot
// ---------------------------------------------------------------------------

/// An action the tray asked for that only the product's owner can carry
/// out: opening the window, or quitting. The controller queues them; the
/// owner drains the queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OwnerAction {
    /// Open the product window.
    OpenWindow,
    /// Quit the product.
    Quit,
}

/// The controller's state at one moment, for the status surface.
#[derive(Clone, Debug)]
pub struct TrayStatus {
    /// The capture mode the controller runs.
    pub mode: CaptureMode,
    /// The feed state.
    pub feed: FeedState,
    /// The current encode tier.
    pub tier: EncodeTier,
    /// The retention window in force.
    pub retention_ms: u64,
    /// The ring's window snapshot.
    pub window: ReplayWindow,
    /// The number of tier moves the controller has made.
    pub tier_changes: usize,
    /// The number of clips the controller has saved.
    pub saves: u64,
}

// ---------------------------------------------------------------------------
// The tray replay controller
// ---------------------------------------------------------------------------

/// True when this platform offers the system tray icon. On every other
/// platform the tray is a no-op parity and the controller runs headless.
pub fn tray_available() -> bool {
    disc_os_ffi::tray_win::is_supported()
}

/// The headless tray replay controller: the feed lifecycle, the tray menu
/// and events, the save adapter and the overload controller in one owner.
///
/// The controller is single-owner state. The product's loop shows the tray
/// once, then polls it: `poll_tray` drains the shell's events into the
/// dispatch, and `drain_owner_actions` hands the owner the open-window and
/// quit requests. Everything else - feeding, observing, saving - is a
/// direct call, so the same controller drives a headless session and a
/// windowed one.
pub struct TrayReplayController {
    mode: CaptureMode,
    feed: FeedState,
    adapter: ReplaySaveAdapter,
    overload: OverloadController,
    tray: Option<Tray>,
    save_directory: Option<PathBuf>,
    saved_count: u64,
    last_save: Option<SavedClip>,
    last_error: Option<CaptureError>,
    actions: Vec<OwnerAction>,
}

impl TrayReplayController {
    /// Build a controller for a mode: the feed stopped, the ring at the
    /// default window, the encode tier at full, no tray shown yet.
    pub fn new(mode: CaptureMode) -> TrayReplayController {
        TrayReplayController {
            mode,
            feed: FeedState::Stopped,
            adapter: ReplaySaveAdapter::new(
                mode,
                replay_ring::DEFAULT_RETENTION_MS,
                replay_ring::DEFAULT_BUDGET_BYTES,
            )
            .expect("the default window and budget are valid"),
            overload: OverloadController::new(),
            tray: None,
            save_directory: None,
            saved_count: 0,
            last_save: None,
            last_error: None,
            actions: Vec::new(),
        }
    }

    // -- the tray ----------------------------------------------------------

    /// Show the tray icon with the current tooltip and menu. Showing again
    /// replaces the icon.
    pub fn show_tray(&mut self) -> Result<(), String> {
        let spec = TraySpec {
            tooltip: self.tooltip(),
            menu: self.menu_items(),
        };
        let tray = Tray::show(&spec)?;
        self.tray = Some(tray);
        Ok(())
    }

    /// Whether a tray is shown.
    pub fn tray_shown(&self) -> bool {
        self.tray.is_some()
    }

    /// Remove the tray icon if currently shown. Safe to call when hidden.
    pub fn hide_tray(&mut self) {
        if let Some(mut tray) = self.tray.take() {
            tray.remove();
        }
    }

    /// Drain the shell's pending tray events into the dispatch. This never
    /// blocks.
    pub fn poll_tray(&mut self) {
        let mut events = Vec::new();
        if let Some(tray) = &self.tray {
            while let Some(event) = tray.poll_event() {
                events.push(event);
            }
        }
        for event in events {
            self.dispatch_tray_event(event);
        }
    }

    /// Dispatch one tray event. This is the seam the owner's loop and the
    /// tests both use: the shell's events and the product's own events take
    /// the same path.
    pub fn dispatch_tray_event(&mut self, event: TrayEvent) {
        match event {
            TrayEvent::Menu(id) => self.dispatch_menu(id),
            // An activation - a double click, or the shell's select
            // notification - asks for the product window.
            TrayEvent::Activate => self.actions.push(OwnerAction::OpenWindow),
        }
    }

    /// The owner's queued actions, in order. Draining empties the queue.
    pub fn drain_owner_actions(&mut self) -> Vec<OwnerAction> {
        std::mem::take(&mut self.actions)
    }

    /// The number of queued owner actions.
    pub fn pending_actions(&self) -> usize {
        self.actions.len()
    }

    fn dispatch_menu(&mut self, id: u32) {
        match id {
            MENU_START_STOP => self.toggle_feed(),
            MENU_SAVE_REPLAY => self.tray_save(),
            MENU_KEEP_SHORT => {
                let _ = self.set_retention(KEEP_SHORT_MS);
            }
            MENU_KEEP_MEDIUM => {
                let _ = self.set_retention(KEEP_MEDIUM_MS);
            }
            MENU_KEEP_LONG => {
                let _ = self.set_retention(KEEP_LONG_MS);
            }
            MENU_OPEN_WINDOW => self.actions.push(OwnerAction::OpenWindow),
            MENU_QUIT => self.actions.push(OwnerAction::Quit),
            _ => {}
        }
    }

    fn tray_save(&mut self) {
        self.last_error = None;
        match self.save_replay() {
            Ok(saved) => self.last_save = Some(saved),
            Err(error) => self.last_error = Some(error),
        }
    }

    /// The tooltip the icon carries: the feed state, plus the tier note
    /// when the encode tier is not full.
    pub fn tooltip(&self) -> String {
        let base = match self.feed {
            FeedState::Running => "Disc Library - capturing",
            FeedState::Stopped => "Disc Library - stopped",
        };
        match self.overload.tier().note() {
            Some(note) => format!("{base} ({note})"),
            None => base.to_string(),
        }
    }

    /// The menu the tray carries. The start and stop entry follows the feed
    /// state.
    pub fn menu_items(&self) -> Vec<MenuItemSpec> {
        let start_stop = match self.feed {
            FeedState::Running => "Stop capture",
            FeedState::Stopped => "Start capture",
        };
        vec![
            MenuItemSpec {
                id: MENU_START_STOP,
                label: start_stop.to_string(),
            },
            MenuItemSpec {
                id: MENU_SAVE_REPLAY,
                label: "Save replay".to_string(),
            },
            MenuItemSpec {
                id: MENU_KEEP_SHORT,
                label: "Keep last 30 seconds".to_string(),
            },
            MenuItemSpec {
                id: MENU_KEEP_MEDIUM,
                label: "Keep last 10 minutes".to_string(),
            },
            MenuItemSpec {
                id: MENU_KEEP_LONG,
                label: "Keep last 1 hour".to_string(),
            },
            MenuItemSpec {
                id: MENU_OPEN_WINDOW,
                label: "Open window".to_string(),
            },
            MenuItemSpec {
                id: MENU_QUIT,
                label: "Quit".to_string(),
            },
        ]
    }

    fn refresh_tray(&self) {
        if let Some(tray) = &self.tray {
            tray.set_tooltip(&self.tooltip());
            tray.set_menu(&self.menu_items());
        }
    }

    // -- the feed lifecycle -------------------------------------------------

    /// Start the feed. The ring keeps what it holds; the feed simply begins
    /// admitting packets again.
    pub fn start_feed(&mut self) {
        self.feed = FeedState::Running;
        self.refresh_tray();
    }

    /// Stop the feed. The feed refuses packets; the ring keeps what it
    /// holds.
    pub fn stop_feed(&mut self) {
        self.feed = FeedState::Stopped;
        self.refresh_tray();
    }

    /// Start or stop the feed, whichever it is not.
    pub fn toggle_feed(&mut self) {
        match self.feed {
            FeedState::Running => self.stop_feed(),
            FeedState::Stopped => self.start_feed(),
        }
    }

    /// The feed state.
    pub fn feed_state(&self) -> FeedState {
        self.feed
    }

    /// Admit one packet into the ring. A stopped feed refuses the packet
    /// and the ring is left untouched.
    pub fn ingest(&mut self, packet: ReplayPacket) -> Result<(), CaptureError> {
        if self.feed != FeedState::Running {
            return Err(CaptureError::FeedStopped);
        }
        self.adapter.ingest(packet)?;
        Ok(())
    }

    /// Feed one frame observation into the overload controller. The
    /// returned value is the tier move, when one happened; the tooltip is
    /// refreshed on every move.
    pub fn observe_frame(&mut self, observation: FrameObservation) -> Option<TierChange> {
        let change = self.overload.observe(&observation);
        if change.is_some() {
            self.refresh_tray();
        }
        change
    }

    /// The current encode tier.
    pub fn tier(&self) -> EncodeTier {
        self.overload.tier()
    }

    // -- the retention window ------------------------------------------------

    /// Set the retention window. Any valid positive window (`>= 1 ms`) is
    /// honored with no artificial floor or ceiling; zero is refused with
    /// [`ReplayError::ZeroRetention`]. Retained packets survive the change.
    pub fn set_retention(&mut self, requested_ms: u64) -> Result<u64, CaptureError> {
        self.adapter.set_retention(requested_ms)?;
        Ok(requested_ms)
    }

    /// The retention window in force.
    pub fn retention_ms(&self) -> u64 {
        self.adapter.ring().config().retention_ms()
    }

    /// Update the resident byte budget in place, preserving retained packets.
    pub fn set_budget_bytes(&mut self, budget_bytes: u64) -> Result<(), CaptureError> {
        self.adapter.set_budget_bytes(budget_bytes)?;
        Ok(())
    }

    /// Update the capture mode in place, preserving retained packets.
    pub fn set_mode(&mut self, mode: CaptureMode) -> Result<(), CaptureError> {
        self.adapter.set_mode(mode)?;
        self.mode = mode;
        Ok(())
    }

    /// The session's cumulative track accounting across all ingested packets.
    pub fn accounting(&self) -> &TrackAccounting {
        self.adapter.accounting()
    }

    /// The underlying save adapter, for read-only inspection.
    pub fn adapter(&self) -> &ReplaySaveAdapter {
        &self.adapter
    }

    // -- the save ------------------------------------------------------------

    /// Set the directory saves write into.
    pub fn set_save_directory(&mut self, directory: PathBuf) {
        self.save_directory = Some(directory);
    }

    /// The save directory, when one is set.
    pub fn save_directory(&self) -> Option<&Path> {
        self.save_directory.as_deref()
    }

    /// Save the replay window: snapshot the ring's keyframe-aligned clip ending
    /// at the newest timestamp seen, publish it to a unique compliant UTC
    /// timestamp clip file in the save directory (never using sequence numbers
    /// and never overwriting an existing clip), and remove delivered packets
    /// only after publication succeeds. Saving without a save directory fails
    /// without touching the ring; saving an empty ring produces an empty clip
    /// file, and says so in the receipt.
    pub fn save_replay(&mut self) -> Result<SavedClip, CaptureError> {
        let directory = self
            .save_directory
            .clone()
            .ok_or(CaptureError::NoSaveDirectory)?;
        for attempt in 0..64u64 {
            let path = next_unique_clip_path(&directory, attempt);
            match self.adapter.save_to_file(&path) {
                Ok(saved) => {
                    self.saved_count += 1;
                    return Ok(saved);
                }
                Err(ClipError::Io(ref err)) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                    continue;
                }
                Err(err) => return Err(CaptureError::Clip(err)),
            }
        }
        Err(CaptureError::Clip(ClipError::Io(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            format!(
                "could not allocate a unique replay clip path in {}",
                directory.display()
            ),
        ))))
    }

    /// The last tray save's result, when the most recent tray save
    /// succeeded.
    pub fn last_save(&self) -> Option<&SavedClip> {
        self.last_save.as_ref()
    }

    /// The last tray save's failure, when the most recent tray save
    /// failed.
    pub fn last_error(&self) -> Option<&CaptureError> {
        self.last_error.as_ref()
    }

    /// The number of clips the controller has saved.
    pub fn saved_count(&self) -> u64 {
        self.saved_count
    }

    // -- the status -----------------------------------------------------------

    /// The controller's state at one moment.
    pub fn status(&self) -> TrayStatus {
        TrayStatus {
            mode: self.mode,
            feed: self.feed,
            tier: self.overload.tier(),
            retention_ms: self.retention_ms(),
            window: self.adapter.ring().inspect(),
            tier_changes: self.overload.changes().len(),
            saves: self.saved_count,
        }
    }
}

// ---------------------------------------------------------------------------
// Bounded, byte-accounted replay capture tap and continuous drainer
// ---------------------------------------------------------------------------

const FRAME_OBS_METADATA_BYTES: u64 = std::mem::size_of::<FrameObservation>() as u64;

/// Live accounting snapshot for a replay capture tap queue.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReplayTapStats {
    /// Encoded replay packets currently queued waiting to be ingested.
    pub queued_packets: usize,
    /// Frame observations currently queued waiting to be processed.
    pub queued_observations: usize,
    /// Total memory bytes accounted across queued packets, queued observations,
    /// backing `VecDeque` capacity, and any batch currently in flight to the
    /// controller.
    pub queued_bytes: u64,
    /// Active byte budget for this tap (`u64::MAX` in uncapped YOLO mode).
    pub budget_bytes: u64,
    /// Packets dropped because the active non-YOLO byte budget was reached.
    pub dropped_packets: u64,
    /// Observations dropped because the active non-YOLO byte budget was reached.
    pub dropped_observations: u64,
}

struct ReplayTapQueue {
    packets: VecDeque<ReplayPacket>,
    packet_bytes: u64,
    observations: VecDeque<FrameObservation>,
    budget_bytes: u64,
    dropped_packets: u64,
    dropped_observations: u64,
    closed: bool,
}

impl ReplayTapQueue {
    fn new(budget_bytes: u64) -> Self {
        Self {
            packets: VecDeque::new(),
            packet_bytes: 0,
            observations: VecDeque::new(),
            budget_bytes: budget_bytes.max(1),
            dropped_packets: 0,
            dropped_observations: 0,
            closed: false,
        }
    }

    fn packet_vec_overhead(&self) -> u64 {
        let cap = self.packets.capacity();
        if cap == 0 {
            return 0;
        }
        let spare = cap.saturating_sub(self.packets.len()) as u64;
        spare
            .saturating_mul(replay_ring::PACKET_METADATA_BYTES)
            .saturating_add(replay_ring::PACKET_ALLOCATION_OVERHEAD_BYTES)
    }

    fn obs_vec_bytes(&self) -> u64 {
        let cap = self.observations.capacity();
        if cap == 0 {
            return 0;
        }
        (cap as u64)
            .saturating_mul(FRAME_OBS_METADATA_BYTES)
            .saturating_add(replay_ring::PACKET_ALLOCATION_OVERHEAD_BYTES)
    }

    fn queued_bytes(&self) -> u64 {
        self.packet_bytes
            .saturating_add(self.packet_vec_overhead())
            .saturating_add(self.obs_vec_bytes())
    }

    fn shrink_if_empty_or_over(&mut self, in_flight: u64) {
        if self.packets.is_empty() && self.packets.capacity() > 0 {
            self.packets = VecDeque::new();
        }
        if self.observations.is_empty() && self.observations.capacity() > 0 {
            self.observations = VecDeque::new();
        }
        if self.budget_bytes != u64::MAX
            && self.queued_bytes().saturating_add(in_flight) > self.budget_bytes
        {
            if self.packets.capacity() > self.packets.len() {
                self.packets.shrink_to_fit();
            }
            if self.observations.capacity() > self.observations.len() {
                self.observations.shrink_to_fit();
            }
        }
    }

    fn enforce_budget(&mut self, in_flight: u64) {
        if self.budget_bytes == u64::MAX {
            return;
        }
        self.shrink_if_empty_or_over(in_flight);
        while self.queued_bytes().saturating_add(in_flight) > self.budget_bytes {
            if let Some(old) = self.packets.pop_front() {
                self.packet_bytes = self.packet_bytes.saturating_sub(old.resident_bytes());
                self.dropped_packets = self.dropped_packets.saturating_add(1);
                self.shrink_if_empty_or_over(in_flight);
            } else if self.observations.pop_front().is_some() {
                self.dropped_observations = self.dropped_observations.saturating_add(1);
                self.shrink_if_empty_or_over(in_flight);
            } else {
                break;
            }
        }
    }
}

struct ReplayTapInner {
    queue: Mutex<ReplayTapQueue>,
    wake: Condvar,
    in_flight_bytes: AtomicU64,
}

/// Thread-safe, byte-accounted capture tap shared between a live recorder
/// thread and its continuous replay drainer.
///
/// In Standard and Performance modes (`budget_bytes < u64::MAX`), queued
/// packets and observations are strictly bounded by `budget_bytes` (including
/// `VecDeque` capacity and in-flight batch bytes) so capture memory can never
/// grow unboundedly even if the consumer briefly stalls. In YOLO mode
/// (`budget_bytes == u64::MAX`), no artificial software cap is imposed while
/// all queued bytes remain accurately accounted.
#[derive(Clone)]
pub struct ReplayTapChannel {
    inner: Arc<ReplayTapInner>,
}

impl ReplayTapChannel {
    /// Create a new byte-accounted replay tap under `budget_bytes` (`u64::MAX`
    /// for uncapped YOLO mode).
    pub fn new(budget_bytes: u64) -> Self {
        Self {
            inner: Arc::new(ReplayTapInner {
                queue: Mutex::new(ReplayTapQueue::new(budget_bytes)),
                wake: Condvar::new(),
                in_flight_bytes: AtomicU64::new(0),
            }),
        }
    }

    /// Update the active byte budget live (for example when switching between
    /// Standard, Performance, and YOLO modes).
    pub fn set_budget_bytes(&self, budget_bytes: u64) {
        let mut q = self.inner.queue.lock().unwrap_or_else(|p| p.into_inner());
        q.budget_bytes = budget_bytes.max(1);
        let in_flight = self.inner.in_flight_bytes.load(Ordering::Acquire);
        q.enforce_budget(in_flight);
    }

    /// Push one replay packet into the tap queue. Returns `false` once the tap
    /// has been closed so the recorder can prune dead taps.
    pub fn push_packet(&self, packet: ReplayPacket) -> bool {
        let mut q = self.inner.queue.lock().unwrap_or_else(|p| p.into_inner());
        if q.closed {
            return false;
        }
        let charge = packet.resident_bytes();
        let budget = q.budget_bytes;
        if budget != u64::MAX {
            let min_needed = charge.saturating_add(replay_ring::PACKET_ALLOCATION_OVERHEAD_BYTES);
            if min_needed > budget {
                q.dropped_packets = q.dropped_packets.saturating_add(1);
                return true;
            }
            let in_flight = self.inner.in_flight_bytes.load(Ordering::Acquire);
            q.shrink_if_empty_or_over(in_flight);
            let extra_vec_overhead = if q.packets.capacity() == 0 {
                replay_ring::PACKET_ALLOCATION_OVERHEAD_BYTES
            } else {
                0
            };
            while q
                .queued_bytes()
                .saturating_add(in_flight)
                .saturating_add(charge)
                .saturating_add(extra_vec_overhead)
                > budget
            {
                if let Some(old) = q.packets.pop_front() {
                    q.packet_bytes = q.packet_bytes.saturating_sub(old.resident_bytes());
                    q.dropped_packets = q.dropped_packets.saturating_add(1);
                    q.shrink_if_empty_or_over(in_flight);
                } else if q.observations.pop_front().is_some() {
                    q.dropped_observations = q.dropped_observations.saturating_add(1);
                    q.shrink_if_empty_or_over(in_flight);
                } else {
                    q.dropped_packets = q.dropped_packets.saturating_add(1);
                    return true;
                }
            }
            // Avoid amortized over-allocation past budget_bytes on tight budgets.
            if q.packets.len() == q.packets.capacity() {
                let natural_cap = q.packets.capacity().saturating_mul(2).max(4);
                let natural_spare = natural_cap.saturating_sub(q.packets.len() + 1) as u64;
                let projected = q
                    .packet_bytes
                    .saturating_add(charge)
                    .saturating_add(
                        natural_spare.saturating_mul(replay_ring::PACKET_METADATA_BYTES),
                    )
                    .saturating_add(replay_ring::PACKET_ALLOCATION_OVERHEAD_BYTES)
                    .saturating_add(q.obs_vec_bytes())
                    .saturating_add(in_flight);
                if projected > budget {
                    q.packets.reserve_exact(1);
                }
            }
        }
        q.packet_bytes = q.packet_bytes.saturating_add(charge);
        q.packets.push_back(packet);
        if budget != u64::MAX {
            let in_flight = self.inner.in_flight_bytes.load(Ordering::Acquire);
            q.enforce_budget(in_flight);
        }
        self.inner.wake.notify_one();
        true
    }

    /// Push one frame observation into the tap queue. Returns `false` once the
    /// tap has been closed.
    pub fn push_observation(&self, obs: FrameObservation) -> bool {
        let mut q = self.inner.queue.lock().unwrap_or_else(|p| p.into_inner());
        if q.closed {
            return false;
        }
        let budget = q.budget_bytes;
        if budget != u64::MAX {
            let min_needed = FRAME_OBS_METADATA_BYTES
                .saturating_add(replay_ring::PACKET_ALLOCATION_OVERHEAD_BYTES);
            if min_needed > budget {
                q.dropped_observations = q.dropped_observations.saturating_add(1);
                return true;
            }
            let in_flight = self.inner.in_flight_bytes.load(Ordering::Acquire);
            q.shrink_if_empty_or_over(in_flight);
            let extra_bytes = if q.observations.len() == q.observations.capacity() {
                FRAME_OBS_METADATA_BYTES.saturating_add(if q.observations.capacity() == 0 {
                    replay_ring::PACKET_ALLOCATION_OVERHEAD_BYTES
                } else {
                    0
                })
            } else {
                0
            };
            while q
                .queued_bytes()
                .saturating_add(in_flight)
                .saturating_add(extra_bytes)
                > budget
            {
                if q.observations.pop_front().is_some() {
                    q.dropped_observations = q.dropped_observations.saturating_add(1);
                    q.shrink_if_empty_or_over(in_flight);
                } else {
                    q.dropped_observations = q.dropped_observations.saturating_add(1);
                    return true;
                }
            }
            if q.observations.len() == q.observations.capacity() {
                let natural_cap = q.observations.capacity().saturating_mul(2).max(4);
                let projected = q
                    .packet_bytes
                    .saturating_add(q.packet_vec_overhead())
                    .saturating_add((natural_cap as u64).saturating_mul(FRAME_OBS_METADATA_BYTES))
                    .saturating_add(replay_ring::PACKET_ALLOCATION_OVERHEAD_BYTES)
                    .saturating_add(in_flight);
                if projected > budget {
                    q.observations.reserve_exact(1);
                }
            }
        }
        q.observations.push_back(obs);
        self.inner.wake.notify_one();
        true
    }

    /// Close the tap and wake any waiting continuous drainer thread.
    pub fn close(&self) {
        let mut q = self.inner.queue.lock().unwrap_or_else(|p| p.into_inner());
        q.closed = true;
        self.inner.wake.notify_all();
    }

    /// Current accounting snapshot for queued and in-flight data.
    pub fn stats(&self) -> ReplayTapStats {
        let q = self.inner.queue.lock().unwrap_or_else(|p| p.into_inner());
        let in_flight = self.inner.in_flight_bytes.load(Ordering::Acquire);
        ReplayTapStats {
            queued_packets: q.packets.len(),
            queued_observations: q.observations.len(),
            queued_bytes: q.queued_bytes().saturating_add(in_flight),
            budget_bytes: q.budget_bytes,
            dropped_packets: q.dropped_packets,
            dropped_observations: q.dropped_observations,
        }
    }

    /// Wait until at least one item is queued or the tap is closed.
    fn wait_for_work(&self) -> bool {
        let mut q = self.inner.queue.lock().unwrap_or_else(|p| p.into_inner());
        while q.packets.is_empty() && q.observations.is_empty() && !q.closed {
            q = self.inner.wake.wait(q).unwrap_or_else(|p| p.into_inner());
        }
        !q.packets.is_empty() || !q.observations.is_empty() || !q.closed
    }

    /// Non-blocking batch extraction used under the FIFO drain gate. Moves
    /// queued data out, releases empty `VecDeque` capacity immediately, and
    /// accounts the extracted batch in `in_flight_bytes` until ingestion ends.
    fn try_take_batch(
        &self,
    ) -> (
        VecDeque<ReplayPacket>,
        VecDeque<FrameObservation>,
        u64,
        bool,
    ) {
        let mut q = self.inner.queue.lock().unwrap_or_else(|p| p.into_inner());
        let batch_bytes = q.queued_bytes();
        let packets = std::mem::take(&mut q.packets);
        q.packet_bytes = 0;
        let observations = std::mem::take(&mut q.observations);
        let closed = q.closed;
        if batch_bytes > 0 {
            self.inner
                .in_flight_bytes
                .fetch_add(batch_bytes, Ordering::AcqRel);
        }
        (packets, observations, batch_bytes, closed)
    }

    fn finish_in_flight(&self, batch_bytes: u64) {
        if batch_bytes > 0 {
            self.inner
                .in_flight_bytes
                .fetch_sub(batch_bytes, Ordering::AcqRel);
        }
    }
}

/// Continuous background drainer that moves capture packets and frame
/// observations from a [`ReplayTapChannel`] into a shared
/// [`TrayReplayController`] as soon as they arrive, without waiting for MCP
/// client calls or desktop UI ticks.
pub struct ReplayTapDrainer {
    tap: ReplayTapChannel,
    controller: Arc<Mutex<TrayReplayController>>,
    drain_gate: Arc<Mutex<()>>,
    worker: Option<JoinHandle<()>>,
}

impl ReplayTapDrainer {
    /// Start a continuous drainer thread feeding `controller` under
    /// `budget_bytes` (`u64::MAX` for uncapped YOLO mode).
    pub fn start(
        controller: Arc<Mutex<TrayReplayController>>,
        budget_bytes: u64,
    ) -> Result<(Self, ReplayTapChannel), String> {
        let tap = ReplayTapChannel::new(budget_bytes);
        let drain_gate = Arc::new(Mutex::new(()));
        let tap_worker = tap.clone();
        let ctrl_worker = controller.clone();
        let gate_worker = drain_gate.clone();
        let worker = thread::Builder::new()
            .name("disc-tray-replay-drain".to_string())
            .spawn(move || loop {
                let keep_going = tap_worker.wait_for_work();
                let closed = Self::drain_once(&tap_worker, &ctrl_worker, &gate_worker);
                if closed || !keep_going {
                    break;
                }
            })
            .map_err(|e| format!("failed to start tray replay drain thread: {e}"))?;
        Ok((
            Self {
                tap: tap.clone(),
                controller,
                drain_gate,
                worker: Some(worker),
            },
            tap,
        ))
    }

    fn drain_once(
        tap: &ReplayTapChannel,
        controller: &Arc<Mutex<TrayReplayController>>,
        drain_gate: &Arc<Mutex<()>>,
    ) -> bool {
        let _gate = drain_gate.lock().unwrap_or_else(|p| p.into_inner());
        let (packets, observations, batch_bytes, closed) = tap.try_take_batch();
        if !packets.is_empty() || !observations.is_empty() {
            let mut ctrl = controller.lock().unwrap_or_else(|p| p.into_inner());
            for pkt in packets {
                let _ = ctrl.ingest(pkt);
            }
            for obs in observations {
                let _ = ctrl.observe_frame(obs);
            }
        }
        tap.finish_in_flight(batch_bytes);
        closed
    }

    /// Synchronously drain any remaining queued items in strict FIFO order.
    pub fn drain_now(&self) {
        let _ = Self::drain_once(&self.tap, &self.controller, &self.drain_gate);
    }

    /// Update the live tap byte budget (for example when switching resource
    /// modes or editing `replay.budget_bytes`).
    pub fn set_budget_bytes(&self, budget_bytes: u64) {
        self.tap.set_budget_bytes(budget_bytes);
    }

    /// Live accounting snapshot of queued/in-flight tap data.
    pub fn stats(&self) -> ReplayTapStats {
        self.tap.stats()
    }

    /// Close the tap, join the continuous drain thread, and guarantee all
    /// previously queued packets and observations have been ingested.
    pub fn stop(mut self) {
        self.stop_inner();
    }

    fn stop_inner(&mut self) {
        self.tap.close();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        self.drain_now();
    }
}

impl Drop for ReplayTapDrainer {
    fn drop(&mut self) {
        self.stop_inner();
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn packet(kind: PacketKind, pts_ms: u64, size: usize) -> ReplayPacket {
        ReplayPacket {
            kind,
            pts_ms,
            bytes: vec![kind.code().unwrap(); size],
        }
    }

    fn running_controller() -> TrayReplayController {
        let mut controller = TrayReplayController::new(CaptureMode::Standard);
        controller.start_feed();
        controller
    }

    #[test]
    fn the_module_starts_no_external_program_and_holds_no_unsafe() {
        // The module is one file, so the scan list is the file itself.
        // The test module is cut off first: it names the very needles it
        // looks for, and those names are test text, not product code.
        let source = include_str!("capture_tray_replay.rs");
        let product = source.split("#[cfg(test)]").next().unwrap();
        for needle in [
            "Command",
            "CommandExt",
            "process::Command",
            "unsafe {",
            "unsafe fn",
            "unsafe impl",
            "unsafe extern",
        ] {
            assert!(!product.contains(needle), "{needle} must not appear");
        }
    }

    #[test]
    fn a_stopped_feed_refuses_packets_and_a_running_feed_admits_them() {
        let mut controller = TrayReplayController::new(CaptureMode::Standard);
        assert_eq!(controller.feed_state(), FeedState::Stopped);
        assert!(matches!(
            controller.ingest(packet(PacketKind::KeyFrame, 100, 64)),
            Err(CaptureError::FeedStopped)
        ));
        assert!(controller.adapter.ring().is_empty());

        controller.start_feed();
        assert_eq!(controller.feed_state(), FeedState::Running);
        controller
            .ingest(packet(PacketKind::KeyFrame, 100, 64))
            .expect("a running feed admits the packet");
        assert_eq!(controller.adapter.ring().packet_count(), 1);

        // Stopping keeps the ring: the buffered material survives.
        controller.stop_feed();
        assert_eq!(controller.adapter.ring().packet_count(), 1);
        assert!(matches!(
            controller.ingest(packet(PacketKind::KeyFrame, 200, 64)),
            Err(CaptureError::FeedStopped)
        ));
        assert_eq!(controller.adapter.ring().packet_count(), 1);
    }

    #[test]
    fn the_feed_toggle_follows_the_state() {
        let mut controller = TrayReplayController::new(CaptureMode::Standard);
        controller.toggle_feed();
        assert_eq!(controller.feed_state(), FeedState::Running);
        controller.toggle_feed();
        assert_eq!(controller.feed_state(), FeedState::Stopped);
    }

    #[test]
    fn any_positive_retention_window_is_honored_without_floor_or_ceiling() {
        let mut controller = TrayReplayController::new(CaptureMode::Standard);
        // Zero is refused cleanly without touching the current window.
        let before = controller.retention_ms();
        assert!(matches!(
            controller.set_retention(0),
            Err(CaptureError::Replay(ReplayError::ZeroRetention))
        ));
        assert_eq!(controller.retention_ms(), before);

        // Short positive windows below 30 seconds are honored verbatim.
        for window in [1u64, 250, 1_000, 5_000, 15_000, 29_999] {
            let applied = controller
                .set_retention(window)
                .expect("any positive retention window succeeds");
            assert_eq!(applied, window);
            assert_eq!(controller.retention_ms(), window);
        }

        // Tray presets and arbitrarily large windows have no artificial ceiling.
        for window in [
            KEEP_SHORT_MS,
            KEEP_MEDIUM_MS,
            KEEP_LONG_MS,
            24 * 60 * 60 * 1_000,
            u64::MAX / 2,
        ] {
            let applied = controller
                .set_retention(window)
                .expect("any positive retention window succeeds");
            assert_eq!(applied, window);
            assert_eq!(controller.retention_ms(), window);
        }
    }

    #[test]
    fn a_window_change_keeps_the_retained_packets() {
        let mut controller = TrayReplayController::new(CaptureMode::Standard);
        // Widen first: the whole minute will fit the window.
        let applied = controller
            .set_retention(KEEP_MEDIUM_MS)
            .expect("the widening succeeds");
        assert_eq!(applied, KEEP_MEDIUM_MS);
        controller.start_feed();
        // One key frame per second for sixty seconds.
        for second in 0..60 {
            controller
                .ingest(packet(PacketKind::KeyFrame, second * 1_000, 32))
                .expect("the packet admits");
        }
        assert_eq!(controller.adapter.ring().packet_count(), 60);

        // Narrow the window to thirty seconds: the ring trims exactly as a
        // live feed would. The newest packet anchors at 59 s and the window
        // keeps every packet no older than 30 s, so the seconds 29 through
        // 59 survive: thirty-one packets.
        let applied = controller
            .set_retention(KEEP_SHORT_MS)
            .expect("the narrowing succeeds");
        assert_eq!(applied, KEEP_SHORT_MS);
        assert_eq!(controller.adapter.ring().packet_count(), 31);
        assert_eq!(controller.adapter.ring().newest_pts_ms(), 59_000);
        let window = controller.adapter.ring().inspect();
        assert_eq!(window.oldest_pts_ms, Some(29_000));
        assert_eq!(window.newest_pts_ms, Some(59_000));
    }

    #[test]
    fn the_track_accounting_counts_every_kind() {
        let mut controller = running_controller();
        controller
            .ingest(packet(PacketKind::Config, 0, 16))
            .expect("the configuration admits");
        controller
            .ingest(packet(PacketKind::KeyFrame, 0, 64))
            .expect("the key frame admits");
        controller
            .ingest(packet(PacketKind::DeltaFrame, 33, 8))
            .expect("the difference admits");
        controller
            .ingest(packet(PacketKind::Audio, 10, 128))
            .expect("the audio admits");
        let accounting = controller.adapter.accounting();
        assert_eq!(accounting.config_packets, 1);
        assert_eq!(accounting.config_bytes, 16);
        assert_eq!(accounting.key_frames, 1);
        assert_eq!(accounting.key_frame_bytes, 64);
        assert_eq!(accounting.delta_frames, 1);
        assert_eq!(accounting.delta_frame_bytes, 8);
        assert_eq!(accounting.audio_blocks, 1);
        assert_eq!(accounting.audio_bytes, 128);
        assert_eq!(accounting.video_packets(), 2);
        assert_eq!(accounting.video_bytes(), 72);
        assert_eq!(accounting.total_packets(), 4);
        assert_eq!(accounting.total_bytes(), 216);
    }

    #[test]
    fn a_save_is_keyframe_aligned_multitrack_and_round_trips() {
        let directory = scratch_directory("save-round-trip");
        let mut controller = running_controller();
        controller.set_save_directory(directory.path().to_path_buf());

        // A short group: the configuration, a key frame, two differences,
        // then audio interleaved, then the next group.
        controller
            .ingest(packet(PacketKind::Config, 0, 16))
            .expect("the configuration admits");
        controller
            .ingest(packet(PacketKind::KeyFrame, 0, 64))
            .expect("the key frame admits");
        controller
            .ingest(packet(PacketKind::DeltaFrame, 33, 12))
            .expect("the first difference admits");
        controller
            .ingest(packet(PacketKind::DeltaFrame, 66, 12))
            .expect("the second difference admits");
        controller
            .ingest(packet(PacketKind::Audio, 10, 96))
            .expect("the audio admits");
        controller
            .ingest(packet(PacketKind::KeyFrame, 100, 64))
            .expect("the second key frame admits");

        let saved = controller.save_replay().expect("the save succeeds");
        assert!(saved.clip.starts_at_keyframe);
        assert_eq!(saved.clip.video_packet_count, 4);
        assert_eq!(saved.clip.audio_packet_count, 1);
        // The configuration travels with its key frame.
        assert!(saved
            .clip
            .packets
            .iter()
            .any(|p| p.kind == PacketKind::Config));

        // The file round-trips: every delivered packet comes back exactly.
        let read_back = read_clip_file(&saved.path).expect("the clip reads back");
        assert_eq!(read_back, saved.clip.packets);
        let file_name = saved.path.file_name().unwrap().to_string_lossy();
        assert!(
            is_compliant_clip_filename(&file_name),
            "save name must be compliant and non-sequential: {file_name}"
        );
        assert_eq!(controller.saved_count(), 1);
    }

    #[test]
    fn saves_use_unique_compliant_names_and_never_overwrite_across_sessions() {
        let directory = scratch_directory("unique-compliant-named");
        let mut controller = running_controller();
        controller.set_save_directory(directory.path().to_path_buf());
        controller
            .ingest(packet(PacketKind::KeyFrame, 0, 32))
            .expect("the key frame admits");
        let first = controller.save_replay().expect("the first save");
        controller
            .ingest(packet(PacketKind::KeyFrame, 1_000, 48))
            .expect("the second key frame admits");
        let second = controller.save_replay().expect("the second save");
        assert_ne!(first.path, second.path);
        for saved in [&first, &second] {
            let name = saved.path.file_name().unwrap().to_string_lossy();
            assert!(
                is_compliant_clip_filename(&name),
                "save name must be compliant without sequence numbers: {name}"
            );
        }

        // Restarting a fresh TrayReplayController (saved_count reset to 0) in
        // the same directory MUST NOT overwrite earlier clips from prior sessions.
        let mut restarted = running_controller();
        restarted.set_save_directory(directory.path().to_path_buf());
        assert_eq!(restarted.saved_count(), 0);
        restarted
            .ingest(packet(PacketKind::KeyFrame, 2_000, 64))
            .expect("restarted session key frame admits");
        let third = restarted
            .save_replay()
            .expect("restarted session save succeeds");
        assert_ne!(third.path, first.path);
        assert_ne!(third.path, second.path);
        let third_name = third.path.file_name().unwrap().to_string_lossy();
        assert!(
            is_compliant_clip_filename(&third_name),
            "restarted save name must be compliant: {third_name}"
        );
        // Earlier clips remain intact with their exact original packet payloads.
        assert_eq!(read_clip_file(&first.path).unwrap(), first.clip.packets);
        assert_eq!(read_clip_file(&second.path).unwrap(), second.clip.packets);
        assert_eq!(read_clip_file(&third.path).unwrap(), third.clip.packets);

        // Direct write_clip_file refuses to overwrite an existing clip.
        let overwrite_err = write_clip_file(&first.path, &third.clip).unwrap_err();
        assert!(
            matches!(
                overwrite_err,
                ClipError::Io(ref err) if err.kind() == std::io::ErrorKind::AlreadyExists
            ),
            "expected AlreadyExists, got {overwrite_err:?}"
        );
        assert_eq!(read_clip_file(&first.path).unwrap(), first.clip.packets);
    }

    #[test]
    fn a_save_without_a_directory_fails_cleanly() {
        let mut controller = running_controller();
        assert!(controller.save_directory().is_none());
        controller
            .ingest(packet(PacketKind::KeyFrame, 0, 32))
            .expect("the key frame admits");
        assert!(matches!(
            controller.save_replay(),
            Err(CaptureError::NoSaveDirectory)
        ));
        // The tray path records the failure instead of losing it.
        controller.dispatch_tray_event(TrayEvent::Menu(MENU_SAVE_REPLAY));
        assert!(controller.last_error().is_some());
        assert!(controller.last_save().is_none());
    }

    #[test]
    fn an_empty_ring_saves_an_empty_clip() {
        let directory = scratch_directory("empty-clip");
        let mut controller = running_controller();
        controller.set_save_directory(directory.path().to_path_buf());
        let saved = controller.save_replay().expect("an empty save succeeds");
        assert_eq!(saved.clip.packet_count, 0);
        let read_back = read_clip_file(&saved.path).expect("the empty clip reads back");
        assert!(read_back.is_empty());
    }

    #[test]
    fn clip_files_preserve_large_audio_track_indices_with_legacy_packets() {
        let directory = scratch_directory("many-audio-tracks");
        let mut controller = running_controller();
        controller.set_save_directory(directory.path().to_path_buf());
        controller
            .ingest(packet(PacketKind::KeyFrame, 0, 32))
            .unwrap();
        for index in [0u32, 1, 5, 6, 256, 1024] {
            controller
                .ingest(packet(PacketKind::audio_for_track(index).unwrap(), 20, 8))
                .unwrap();
        }
        let saved = controller.save_replay().unwrap();
        let packets = read_clip_file(&saved.path).unwrap();
        assert_eq!(packets, saved.clip.packets);
        assert_eq!(saved.clip.audio_track_indices(), [0, 1, 5, 6, 256, 1024]);
    }

    #[test]
    fn the_clip_file_rejects_a_foreign_file() {
        let directory = scratch_directory("bad-magic");
        let path = directory.path().join("foreign.bin");
        std::fs::write(&path, b"NOPE").expect("the foreign file writes");
        assert!(matches!(read_clip_file(&path), Err(ClipError::BadMagic)));
        // A file that ends mid record is truncated.
        let mut buffer: Vec<u8> = Vec::new();
        buffer.extend_from_slice(&CLIP_MAGIC);
        buffer.extend_from_slice(&[1, 0, 0, 0]);
        let truncated = directory.path().join("truncated.dclip");
        std::fs::write(&truncated, &buffer).expect("the truncated file writes");
        assert!(matches!(
            read_clip_file(&truncated),
            Err(ClipError::Truncated)
        ));
    }

    #[test]
    fn three_late_frames_step_the_tier_down_and_ten_good_ones_recover() {
        let mut controller = running_controller();
        // Two late frames: the streak is not yet full.
        assert!(controller
            .observe_frame(FrameObservation::new(0, 50, 33, false))
            .is_none());
        assert!(controller
            .observe_frame(FrameObservation::new(33, 40, 33, true))
            .is_none());
        assert_eq!(controller.tier(), EncodeTier::Full);
        // The third late frame steps the tier down.
        let change = controller
            .observe_frame(FrameObservation::new(66, 90, 33, false))
            .expect("the third late frame steps down");
        assert_eq!(change.from, EncodeTier::Full);
        assert_eq!(change.to, EncodeTier::Reduced);
        assert!(!change.step_up);
        assert_eq!(controller.tier(), EncodeTier::Reduced);
        assert_eq!(
            controller.tooltip(),
            "Disc Library - capturing (reduced quality)"
        );

        // Nine headroom frames: not yet the full streak.
        for index in 0..9 {
            assert!(controller
                .observe_frame(FrameObservation::new(100 + index * 33, 10, 33, false))
                .is_none());
        }
        assert_eq!(controller.tier(), EncodeTier::Reduced);
        // The tenth headroom frame steps the tier back up.
        let change = controller
            .observe_frame(FrameObservation::new(400, 5, 33, false))
            .expect("the tenth headroom frame steps up");
        assert_eq!(change.from, EncodeTier::Reduced);
        assert_eq!(change.to, EncodeTier::Full);
        assert!(change.step_up);
        assert_eq!(controller.tier(), EncodeTier::Full);
        assert_eq!(controller.tooltip(), "Disc Library - capturing");
    }

    #[test]
    fn a_step_down_does_not_lose_the_buffer() {
        let mut controller = running_controller();
        for index in 0..20 {
            controller
                .ingest(packet(PacketKind::KeyFrame, index * 33, 48))
                .expect("the key frame admits");
        }
        let before = controller.adapter.ring().packet_count();
        assert_eq!(before, 20);
        // Three late frames: the tier steps down mid stream.
        for index in 0..3 {
            controller.observe_frame(FrameObservation::new(700 + index * 33, 120, 33, false));
        }
        assert_eq!(controller.tier(), EncodeTier::Reduced);
        // The ring is untouched by the controller.
        assert_eq!(controller.adapter.ring().packet_count(), before);
        assert_eq!(
            controller.adapter.ring().resident_bytes(),
            (before as u64) * packet(PacketKind::KeyFrame, 0, 48).resident_bytes()
                + controller.adapter.ring().retained_capacity_overhead_bytes()
        );
        // And the feed keeps running: the stream continues.
        controller
            .ingest(packet(PacketKind::KeyFrame, 900, 48))
            .expect("the feed keeps admitting after a step down");
        assert_eq!(controller.adapter.ring().packet_count(), before + 1);
    }

    #[test]
    fn the_controller_holds_at_the_ladder_ends() {
        let mut controller = running_controller();
        // Two more step downs reach the bottom.
        for round in 0..2 {
            for index in 0..3 {
                controller.observe_frame(FrameObservation::new(
                    round * 1_000 + index * 33,
                    120,
                    33,
                    false,
                ));
            }
        }
        assert_eq!(controller.tier(), EncodeTier::Minimal);
        // Late frames at the bottom: the streaks reset, nothing changes and
        // nothing panics.
        for index in 0..9 {
            assert!(controller
                .observe_frame(FrameObservation::new(5_000 + index * 33, 120, 33, false))
                .is_none());
        }
        assert_eq!(controller.tier(), EncodeTier::Minimal);
        assert_eq!(controller.overload.changes().len(), 2);
    }

    #[test]
    fn a_neutral_frame_changes_nothing() {
        let mut controller = OverloadController::new();
        // A frame that is neither late nor has headroom: the streaks hold.
        for index in 0..5 {
            assert!(controller
                .observe(&FrameObservation::new(index * 33, 25, 33, false))
                .is_none());
        }
        assert_eq!(controller.tier(), EncodeTier::Full);
        // One late frame starts the streak; the neutral frame in between
        // holds it, because only a headroom frame resets the bad streak.
        controller.observe(&FrameObservation::new(200, 120, 33, false));
        controller.observe(&FrameObservation::new(233, 25, 33, false));
        assert!(controller
            .observe(&FrameObservation::new(266, 120, 33, false))
            .is_none());
        assert_eq!(controller.tier(), EncodeTier::Full);
        // The third consecutive late frame steps down.
        assert!(controller
            .observe(&FrameObservation::new(299, 120, 33, false))
            .is_some());
        assert_eq!(controller.tier(), EncodeTier::Reduced);
    }

    #[test]
    fn the_tray_menu_dispatches_every_entry() {
        let directory = scratch_directory("menu-dispatch");
        let mut controller = TrayReplayController::new(CaptureMode::Professional);
        controller.set_save_directory(directory.path().to_path_buf());
        assert_eq!(controller.save_directory(), Some(directory.path()));

        // The start and stop entry toggles the feed.
        controller.dispatch_tray_event(TrayEvent::Menu(MENU_START_STOP));
        assert_eq!(controller.feed_state(), FeedState::Running);
        controller.dispatch_tray_event(TrayEvent::Menu(MENU_START_STOP));
        assert_eq!(controller.feed_state(), FeedState::Stopped);

        // The keep entries set the window.
        controller.dispatch_tray_event(TrayEvent::Menu(MENU_KEEP_MEDIUM));
        assert_eq!(controller.retention_ms(), KEEP_MEDIUM_MS);
        controller.dispatch_tray_event(TrayEvent::Menu(MENU_KEEP_LONG));
        assert_eq!(controller.retention_ms(), KEEP_LONG_MS);
        controller.dispatch_tray_event(TrayEvent::Menu(MENU_KEEP_SHORT));
        assert_eq!(controller.retention_ms(), KEEP_SHORT_MS);

        // The open window entry and the activation queue the owner action.
        controller.dispatch_tray_event(TrayEvent::Menu(MENU_OPEN_WINDOW));
        controller.dispatch_tray_event(TrayEvent::Activate);
        let actions = controller.drain_owner_actions();
        assert_eq!(
            actions,
            vec![OwnerAction::OpenWindow, OwnerAction::OpenWindow]
        );
        assert_eq!(controller.pending_actions(), 0);

        // The save entry saves through the tray seam.
        controller.dispatch_tray_event(TrayEvent::Menu(MENU_START_STOP));
        controller
            .ingest(packet(PacketKind::KeyFrame, 0, 32))
            .expect("the key frame admits");
        controller.dispatch_tray_event(TrayEvent::Menu(MENU_SAVE_REPLAY));
        assert!(controller.last_save().is_some());
        assert!(controller.last_error().is_none());

        // The quit entry queues the quit.
        controller.dispatch_tray_event(TrayEvent::Menu(MENU_QUIT));
        assert_eq!(controller.drain_owner_actions(), vec![OwnerAction::Quit]);

        // An unknown id is ignored.
        controller.dispatch_tray_event(TrayEvent::Menu(999));
        assert_eq!(controller.pending_actions(), 0);
    }

    #[test]
    fn the_menu_labels_follow_the_feed_state() {
        let mut controller = TrayReplayController::new(CaptureMode::Standard);
        let stopped_items = controller.menu_items();
        let stopped: Vec<&str> = stopped_items
            .iter()
            .map(|item| item.label.as_str())
            .collect();
        assert_eq!(stopped[0], "Start capture");
        controller.start_feed();
        let running_items = controller.menu_items();
        let running: Vec<&str> = running_items
            .iter()
            .map(|item| item.label.as_str())
            .collect();
        assert_eq!(running[0], "Stop capture");
        // The full menu, in order.
        assert_eq!(
            running,
            vec![
                "Stop capture",
                "Save replay",
                "Keep last 30 seconds",
                "Keep last 10 minutes",
                "Keep last 1 hour",
                "Open window",
                "Quit",
            ]
        );
    }

    #[test]
    fn the_tray_shows_and_polls_on_every_platform() {
        let mut controller = TrayReplayController::new(CaptureMode::Standard);
        // The tray availability matches the platform; on every platform the
        // tray shows - on the ones without a shell notification area it is
        // the no-op parity.
        assert_eq!(tray_available(), cfg!(windows));
        controller.show_tray().expect("the tray shows");
        assert!(controller.tray_shown());
        // Polling a tray with no pending events never blocks and never
        // panics.
        controller.poll_tray();
        assert_eq!(controller.feed_state(), FeedState::Stopped);
        // The tooltip and the menu are the product's own text.
        assert_eq!(controller.tooltip(), "Disc Library - stopped");
    }

    #[test]
    fn the_status_snapshot_reports_the_live_state() {
        let mut controller = TrayReplayController::new(CaptureMode::Professional);
        controller.start_feed();
        controller
            .ingest(packet(PacketKind::KeyFrame, 0, 32))
            .expect("the key frame admits");
        controller.observe_frame(FrameObservation::new(33, 120, 33, false));
        controller.observe_frame(FrameObservation::new(66, 120, 33, false));
        controller.observe_frame(FrameObservation::new(99, 120, 33, false));
        let status = controller.status();
        assert_eq!(status.mode, CaptureMode::Professional);
        assert_eq!(status.feed, FeedState::Running);
        assert_eq!(status.tier, EncodeTier::Reduced);
        assert_eq!(status.retention_ms, replay_ring::DEFAULT_RETENTION_MS);
        assert_eq!(status.window.packet_count, 1);
        assert_eq!(status.tier_changes, 1);
        assert_eq!(status.saves, 0);
    }

    #[test]
    fn the_adapter_save_hands_the_ring_clip_to_a_file() {
        let directory = scratch_directory("adapter-save");
        let path = directory.path().join("direct.dclip");
        let mut adapter = ReplaySaveAdapter::new(CaptureMode::Standard, 60_000, 1 << 20)
            .expect("the adapter builds");
        adapter
            .ingest(packet(PacketKind::KeyFrame, 0, 32))
            .expect("the key frame admits");
        adapter
            .ingest(packet(PacketKind::DeltaFrame, 33, 8))
            .expect("the difference admits");
        let saved = adapter.save_to_file(&path).expect("the direct save");
        assert_eq!(saved.clip.packet_count, 2);
        let read_back = read_clip_file(&path).expect("the clip reads back");
        assert_eq!(read_back, saved.clip.packets);
    }

    #[test]
    fn set_retention_preserves_pending_configuration_across_resize() {
        let mut adapter = ReplaySaveAdapter::new(CaptureMode::Standard, 60_000, 1 << 20).unwrap();
        adapter.ingest(packet(PacketKind::Config, 10, 24)).unwrap();
        assert!(adapter.ring().inspect().pending_configuration);
        let pending_bytes = adapter.ring().resident_bytes();
        assert!(pending_bytes > 24);

        // Changing retention both down and up preserves pending_config and its accounting.
        adapter.set_retention(30_000).unwrap();
        assert!(adapter.ring().inspect().pending_configuration);
        assert_eq!(adapter.ring().resident_bytes(), pending_bytes);

        adapter.set_retention(120_000).unwrap();
        assert!(adapter.ring().inspect().pending_configuration);
        assert_eq!(adapter.ring().resident_bytes(), pending_bytes);

        // The next KeyFrame pairs with the preserved pending Config.
        adapter
            .ingest(packet(PacketKind::KeyFrame, 20, 64))
            .unwrap();
        assert!(!adapter.ring().inspect().pending_configuration);
        let clip = adapter.save(20, 30_000).unwrap();
        assert_eq!(clip.packet_count, 2);
        assert_eq!(clip.packets[0].kind, PacketKind::Config);
        assert_eq!(clip.packets[0].pts_ms, 10);
        assert_eq!(clip.packets[1].kind, PacketKind::KeyFrame);
    }

    #[test]
    fn failed_adapter_and_tray_saves_keep_ring_packets_for_retry() {
        let directory = scratch_directory("failed-tray-save-retry");
        let missing_dir = directory.path().join("nonexistent-subdir");

        // Adapter save_to_file preserves packets on failure, flushes on retry.
        let mut adapter = ReplaySaveAdapter::new(CaptureMode::Standard, 60_000, 1 << 20).unwrap();
        adapter.ingest(packet(PacketKind::Config, 0, 16)).unwrap();
        adapter.ingest(packet(PacketKind::KeyFrame, 0, 64)).unwrap();
        adapter
            .ingest(packet(PacketKind::DeltaFrame, 33, 32))
            .unwrap();
        let before = adapter.ring().inspect();
        assert!(adapter
            .save_to_file(&missing_dir.join("clip.dclip"))
            .is_err());
        assert_eq!(adapter.ring().inspect(), before);
        let ok_path = directory.path().join("adapter-ok.dclip");
        let saved = adapter
            .save_to_file(&ok_path)
            .expect("adapter retry succeeds");
        assert_eq!(saved.clip.packet_count, 3);
        assert!(adapter.ring().is_empty());
        assert_eq!(read_clip_file(&ok_path).unwrap(), saved.clip.packets);

        // TrayReplayController::save_replay and MENU_SAVE_REPLAY preserve packets
        // and saved_count when publication fails, then succeed after recovery.
        let mut controller = running_controller();
        controller.set_save_directory(missing_dir);
        controller
            .ingest(packet(PacketKind::Config, 0, 16))
            .unwrap();
        controller
            .ingest(packet(PacketKind::KeyFrame, 0, 64))
            .unwrap();
        controller
            .ingest(packet(PacketKind::Audio, 20, 48))
            .unwrap();
        let tray_before = controller.status().window;

        controller.dispatch_tray_event(TrayEvent::Menu(MENU_SAVE_REPLAY));
        assert!(controller.last_error().is_some());
        assert!(controller.last_save().is_none());
        assert_eq!(controller.saved_count(), 0);
        assert_eq!(controller.status().window, tray_before);

        controller.set_save_directory(directory.path().to_path_buf());
        controller.dispatch_tray_event(TrayEvent::Menu(MENU_SAVE_REPLAY));
        assert!(controller.last_error().is_none());
        assert_eq!(controller.saved_count(), 1);
        let tray_saved = controller.last_save().expect("tray retry succeeded");
        assert_eq!(tray_saved.clip.packet_count, 3);
        let file_name = tray_saved.path.file_name().unwrap().to_string_lossy();
        assert!(
            is_compliant_clip_filename(&file_name),
            "tray save name must be compliant: {file_name}"
        );
        assert_eq!(
            read_clip_file(&tray_saved.path).unwrap(),
            tray_saved.clip.packets
        );
        assert_eq!(controller.status().window.packet_count, 0);
    }

    #[test]
    fn extended_multitrack_dclip_preserves_legacy_and_high_track_ids() {
        let directory = scratch_directory("extended-multitrack-dclip");
        let path = directory.path().join("multitrack.dclip");
        let mut adapter =
            ReplaySaveAdapter::new(CaptureMode::Professional, 60_000, 1 << 20).unwrap();
        adapter.ingest(packet(PacketKind::Config, 0, 12)).unwrap();
        adapter.ingest(packet(PacketKind::KeyFrame, 0, 48)).unwrap();
        adapter.ingest(packet(PacketKind::Audio, 10, 32)).unwrap();
        adapter
            .ingest(packet(PacketKind::AudioAux(1), 10, 32))
            .unwrap();
        adapter
            .ingest(packet(PacketKind::AudioAux(5), 10, 32))
            .unwrap();
        adapter
            .ingest(packet(PacketKind::AudioAux(6), 10, 32))
            .unwrap();
        adapter
            .ingest(packet(PacketKind::AudioAux(126), 10, 32))
            .unwrap();
        adapter
            .ingest(packet(PacketKind::AudioAux(127), 10, 32))
            .unwrap();
        adapter
            .ingest(packet(PacketKind::AudioAux(512), 10, 32))
            .unwrap();
        let saved = adapter
            .save_to_file(&path)
            .expect("save extended multitrack clip");
        let read_back = read_clip_file(&path).expect("read extended multitrack clip");
        assert_eq!(read_back, saved.clip.packets);
        assert_eq!(
            saved.clip.audio_track_indices(),
            vec![0, 1, 5, 6, 126, 127, 512]
        );
    }

    #[test]
    fn replay_tap_drains_continuously_accounts_bytes_and_preserves_yolo_uncapped() {
        // 1. Bounded mode enforces byte budget on queued packets and accounts all bytes.
        let pkt_charge = packet(PacketKind::KeyFrame, 0, 128).resident_bytes();
        let tight_budget = pkt_charge * 2 + replay_ring::PACKET_ALLOCATION_OVERHEAD_BYTES;
        let bounded_tap = ReplayTapChannel::new(tight_budget);
        for i in 0..10u64 {
            assert!(bounded_tap.push_packet(packet(PacketKind::KeyFrame, i * 33, 128)));
            let st = bounded_tap.stats();
            assert!(
                st.queued_bytes <= tight_budget,
                "queued_bytes {} exceeded tight_budget {}",
                st.queued_bytes,
                tight_budget
            );
        }
        let st = bounded_tap.stats();
        assert!(
            st.dropped_packets >= 8,
            "excess packets must be evicted under tight budget: {st:?}"
        );
        assert!(st.queued_packets <= 2);

        // 2. YOLO mode (u64::MAX) imposes no artificial cap while accounting every queued byte.
        let yolo_tap = ReplayTapChannel::new(u64::MAX);
        for i in 0..200u64 {
            assert!(yolo_tap.push_packet(packet(PacketKind::KeyFrame, i * 10, 64)));
        }
        let yolo_st = yolo_tap.stats();
        assert_eq!(yolo_st.queued_packets, 200);
        assert_eq!(yolo_st.dropped_packets, 0);
        assert!(yolo_st.queued_bytes >= 200 * packet(PacketKind::KeyFrame, 0, 64).resident_bytes());

        // 3. Continuous ReplayTapDrainer drains packets and frame observations
        //    in the background without any caller poll/RPC invocation.
        let controller = Arc::new(Mutex::new(running_controller()));
        let (drainer, tap) =
            ReplayTapDrainer::start(controller.clone(), 1 << 20).expect("start continuous drainer");
        assert!(tap.push_packet(packet(PacketKind::Config, 0, 16)));
        assert!(tap.push_packet(packet(PacketKind::KeyFrame, 0, 64)));
        assert!(tap.push_packet(packet(PacketKind::AudioAux(9), 10, 32)));
        for i in 0..3u64 {
            assert!(tap.push_observation(FrameObservation::new(i * 33, 120, 33, false)));
        }
        // Wait for the background thread alone (no drain_now() called!) to ingest everything.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        loop {
            let done = {
                let guard = controller.lock().unwrap();
                guard.accounting().total_packets() == 3 && guard.tier() == EncodeTier::Reduced
            };
            if done || std::time::Instant::now() >= deadline {
                break;
            }
            thread::sleep(std::time::Duration::from_millis(10));
        }
        {
            let guard = controller.lock().unwrap();
            assert_eq!(guard.accounting().total_packets(), 3);
            assert_eq!(guard.tier(), EncodeTier::Reduced);
            assert_eq!(guard.status().window.packet_count, 3);
        }
        drainer.stop();
        // Pushing after stop returns false so LiveCaptureControl prunes the tap.
        assert!(!tap.push_packet(packet(PacketKind::KeyFrame, 100, 32)));
    }

    fn directory_entries(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .expect("read scratch directory")
            .map(|e| {
                e.expect("dir entry")
                    .file_name()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        names.sort();
        names
    }

    fn sample_multitrack_clip() -> FlushedClip {
        let mut adapter = ReplaySaveAdapter::new(CaptureMode::Professional, 60_000, 4 << 20)
            .expect("build sample adapter");
        adapter.ingest(packet(PacketKind::Config, 0, 24)).unwrap();
        adapter
            .ingest(packet(PacketKind::KeyFrame, 0, 512))
            .unwrap();
        adapter
            .ingest(packet(PacketKind::DeltaFrame, 33, 192))
            .unwrap();
        adapter.ingest(packet(PacketKind::Audio, 10, 256)).unwrap();
        adapter
            .ingest(packet(PacketKind::AudioAux(1), 10, 256))
            .unwrap();
        adapter
            .ingest(packet(PacketKind::AudioAux(130), 20, 128))
            .unwrap();
        adapter.save(33, 60_000).expect("flush sample clip")
    }

    #[test]
    fn fallback_publication_publishes_atomically_without_hard_link_or_streaming() {
        let clip = sample_multitrack_clip();

        // 1. Filesystem without hard-link support (e.g. FAT32/exFAT where hard_link
        //    fails with PermissionDenied): atomic no-replace move publishes the
        //    fully written sibling staging file directly without touching hard_link
        //    or streaming into the destination, leaving zero staging artifacts.
        let no_hardlink_dir = scratch_directory("publish-no-hardlink");
        let no_hardlink_path = no_hardlink_dir.path().join("no-hardlink.dclip");
        let hard_link_called = std::cell::Cell::new(false);
        write_clip_file_with(
            &no_hardlink_path,
            &clip,
            write_clip_to_staging_file,
            disc_os_ffi::fs::atomic_move_no_replace,
            |_src, _dst| {
                hard_link_called.set(true);
                Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "hard links unsupported on target filesystem",
                ))
            },
        )
        .expect("atomic no-replace move publishes even when hard links are unavailable");
        assert!(
            !hard_link_called.get(),
            "atomic no-replace move should publish directly without needing hard_link"
        );
        assert_eq!(read_clip_file(&no_hardlink_path).unwrap(), clip.packets);
        assert_eq!(
            directory_entries(no_hardlink_dir.path()),
            vec!["no-hardlink.dclip".to_string()],
            "zero staging files may remain after atomic no-replace publication"
        );

        // 2. Filesystem without atomic no-replace rename (e.g. older kernel or
        //    network/FUSE mount returning Unsupported): falls back cleanly to
        //    atomic hard_link publication and unlinks the sibling staging file.
        let hardlink_fallback_dir = scratch_directory("publish-hardlink-fallback");
        let hardlink_fallback_path = hardlink_fallback_dir.path().join("hardlink-fallback.dclip");
        let fallback_invoked = std::cell::Cell::new(false);
        write_clip_file_with(
            &hardlink_fallback_path,
            &clip,
            write_clip_to_staging_file,
            |_src, _dst| {
                Err(std::io::Error::new(
                    std::io::ErrorKind::Unsupported,
                    "RENAME_NOREPLACE unsupported",
                ))
            },
            |src, dst| {
                fallback_invoked.set(true);
                std::fs::hard_link(src, dst)
            },
        )
        .expect("hard_link fallback succeeds when atomic move is unsupported");
        assert!(
            fallback_invoked.get(),
            "hard_link fallback must run on Unsupported"
        );
        assert_eq!(
            read_clip_file(&hardlink_fallback_path).unwrap(),
            clip.packets
        );
        assert_eq!(
            directory_entries(hardlink_fallback_dir.path()),
            vec!["hardlink-fallback.dclip".to_string()],
            "staging link must be removed after hard_link fallback publication"
        );

        // 3. Concurrent destination creation race (TOCTOU after try_exists()) on
        //    BOTH the atomic-move path and the hard-link fallback path must return
        //    AlreadyExists, preserve the existing file verbatim, and remove staging.
        for use_hardlink_fallback in [false, true] {
            let race_dir = scratch_directory(if use_hardlink_fallback {
                "publish-race-hardlink"
            } else {
                "publish-race-atomic-move"
            });
            let race_path = race_dir.path().join("contended.dclip");
            let winner_bytes = b"EXISTING-WINNER-CLIP";
            let res = write_clip_file_with(
                &race_path,
                &clip,
                |file, c| {
                    write_clip_to_staging_file(file, c)?;
                    // Simulate another writer publishing the destination before our move.
                    std::fs::write(&race_path, winner_bytes)?;
                    Ok(())
                },
                |src, dst| {
                    if use_hardlink_fallback {
                        Err(std::io::Error::new(
                            std::io::ErrorKind::Unsupported,
                            "RENAME_NOREPLACE unsupported",
                        ))
                    } else {
                        disc_os_ffi::fs::atomic_move_no_replace(src, dst)
                    }
                },
                |src, dst| std::fs::hard_link(src, dst),
            );
            assert!(
                matches!(
                    res,
                    Err(ClipError::Io(ref err)) if err.kind() == std::io::ErrorKind::AlreadyExists
                ),
                "expected AlreadyExists on race (fallback={use_hardlink_fallback}), got {res:?}"
            );
            assert_eq!(std::fs::read(&race_path).unwrap(), winner_bytes);
            assert_eq!(
                directory_entries(race_dir.path()),
                vec!["contended.dclip".to_string()],
                "failed raced publication must remove its own staging file"
            );
        }
    }

    #[test]
    fn failed_staging_flush_or_publication_leaves_no_partial_destination_and_allows_retry() {
        let clip = sample_multitrack_clip();

        // 1. Simulated flush/I/O error after partial write to staging:
        //    destination is never created, staging is cleaned up, ring stays intact,
        //    and a direct retry to the EXACT SAME path succeeds without AlreadyExists.
        let flush_dir = scratch_directory("publish-flush-failure-retry");
        let target_path = flush_dir.path().join("retry-same-path.dclip");
        let mut adapter = ReplaySaveAdapter::new(CaptureMode::Professional, 60_000, 4 << 20)
            .expect("build adapter");
        for pkt in &clip.packets {
            adapter.ingest(pkt.clone()).unwrap();
        }
        let ring_before = adapter.ring().inspect();
        let failed = adapter.ring.flush_after(33, 60_000, |snapshot| {
            write_clip_file_with(
                &target_path,
                snapshot,
                |mut file, _c| {
                    // Write partial magic/payload to staging, then fail as on flush().
                    file.write_all(&CLIP_MAGIC)?;
                    file.write_all(&[1, 2, 3, 4])?;
                    Err(ClipError::Io(std::io::Error::new(
                        std::io::ErrorKind::WriteZero,
                        "simulated flush failure",
                    )))
                },
                disc_os_ffi::fs::atomic_move_no_replace,
                |src, dst| std::fs::hard_link(src, dst),
            )
        });
        assert!(
            failed.is_err(),
            "simulated staging flush failure must return Err"
        );
        assert!(
            !target_path.exists(),
            "failed staging flush must never create or leave a partial destination"
        );
        assert!(
            directory_entries(flush_dir.path()).is_empty(),
            "failed staging flush must remove its own staging artifact"
        );
        assert_eq!(
            adapter.ring().inspect(),
            ring_before,
            "ring packets must remain intact after failed publication"
        );
        let retried = adapter
            .save_to_file(&target_path)
            .expect("direct retry to the same destination path must succeed");
        assert_eq!(read_clip_file(&target_path).unwrap(), retried.clip.packets);
        assert_eq!(
            directory_entries(flush_dir.path()),
            vec!["retry-same-path.dclip".to_string()]
        );

        // 2. Simulated filesystem lacking both atomic no-replace move and hard links:
        //    never falls back to streaming into destination, cleans up staging,
        //    leaves destination absent, and allows a clean tray retry with zero
        //    corrupt files left behind.
        let unsupported_dir = scratch_directory("publish-both-unsupported");
        let unsupported_path = unsupported_dir.path().join("no-stream-fallback.dclip");
        let res = write_clip_file_with(
            &unsupported_path,
            &clip,
            write_clip_to_staging_file,
            |_src, _dst| {
                Err(std::io::Error::new(
                    std::io::ErrorKind::Unsupported,
                    "atomic no-replace move unsupported",
                ))
            },
            |_src, _dst| {
                Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "hard links unsupported",
                ))
            },
        );
        assert!(
            res.is_err(),
            "publication must fail cleanly instead of streaming into final destination"
        );
        assert!(
            !unsupported_path.exists(),
            "destination must not be created when no atomic no-replace move is available"
        );
        assert!(
            directory_entries(unsupported_dir.path()).is_empty(),
            "failed publication must remove its own staging artifact"
        );

        // Subsequent tray save in the same directory leaves only one clean clip file.
        let mut controller = running_controller();
        controller.set_save_directory(unsupported_dir.path().to_path_buf());
        for pkt in &clip.packets {
            controller.ingest(pkt.clone()).unwrap();
        }
        let saved = controller
            .save_replay()
            .expect("tray save succeeds cleanly");
        assert_eq!(read_clip_file(&saved.path).unwrap(), clip.packets);
        assert_eq!(directory_entries(unsupported_dir.path()).len(), 1);
    }

    #[test]
    fn concurrent_reader_never_observes_partial_or_truncated_clip_during_publication() {
        let dir = scratch_directory("publish-concurrent-reader");
        let target = dir.path().join("atomic-visible.dclip");

        // Build a substantial real multi-track clip (~512 KiB) so any non-atomic
        // copy into the final destination would be observable mid-write.
        let mut adapter = ReplaySaveAdapter::new(CaptureMode::Professional, 60_000, 8 << 20)
            .expect("build adapter");
        adapter.ingest(packet(PacketKind::Config, 0, 64)).unwrap();
        for i in 0..64u64 {
            let kind = if i % 16 == 0 {
                PacketKind::KeyFrame
            } else {
                PacketKind::DeltaFrame
            };
            adapter.ingest(packet(kind, i * 33, 4096)).unwrap();
            adapter
                .ingest(packet(PacketKind::Audio, i * 33 + 10, 2048))
                .unwrap();
            adapter
                .ingest(packet(PacketKind::AudioAux(1), i * 33 + 10, 2048))
                .unwrap();
        }
        let clip = adapter.save(64 * 33, 60_000).expect("flush large clip");
        let expected_packets = clip.packets.clone();

        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let reader_stop = stop.clone();
        let reader_path = target.clone();
        let reader_expected = expected_packets.clone();
        let reader = thread::spawn(move || {
            let mut observed_complete = 0usize;
            while !reader_stop.load(Ordering::Acquire) {
                match read_clip_file(&reader_path) {
                    Ok(packets) => {
                        assert_eq!(
                            packets, reader_expected,
                            "published clip must immediately contain every packet"
                        );
                        observed_complete += 1;
                        break;
                    }
                    Err(ClipError::Io(err)) if err.kind() == std::io::ErrorKind::NotFound => {
                        thread::yield_now();
                    }
                    Err(other) => {
                        panic!("concurrent reader observed non-atomic clip state: {other:?}");
                    }
                }
            }
            observed_complete
        });

        write_clip_file(&target, &clip).expect("atomic clip write succeeds");
        // Give the reader thread a brief chance to observe the completed file.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while !reader.is_finished() && std::time::Instant::now() < deadline {
            thread::sleep(std::time::Duration::from_millis(5));
        }
        stop.store(true, Ordering::Release);
        let observed = reader.join().expect("reader thread clean");
        assert!(
            observed >= 1,
            "reader must observe the published clip cleanly"
        );
        assert_eq!(read_clip_file(&target).unwrap(), expected_packets);
        assert_eq!(
            directory_entries(dir.path()),
            vec!["atomic-visible.dclip".to_string()],
            "no staging files may remain after publication"
        );
    }

    /// A unique scratch directory inside the project work tree, under the
    /// build directory. The directory removes itself when the guard drops.
    struct Scratch {
        path: PathBuf,
    }

    impl Scratch {
        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn scratch_directory(label: &str) -> Scratch {
        // The manifest directory when built by cargo; the working tree
        // root when the module is compiled standalone and run from the
        // repository root.
        let root = Path::new(option_env!("CARGO_MANIFEST_DIR").unwrap_or("."));
        let path = root
            .join("bloat/tmp")
            .join("capture-tray-replay-scratch")
            .join(format!(
                "{label}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .subsec_nanos()
            ));
        std::fs::create_dir_all(&path).expect("the scratch directory creates");
        Scratch { path }
    }
}
