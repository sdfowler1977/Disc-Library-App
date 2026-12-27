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
//! The retention window is runtime-adjustable with a thirty second floor and
//! no artificial upper bound: any window above the floor is admitted, the
//! tray presets are thirty seconds, ten minutes and one hour, and the
//! product may set any larger window it likes.
//!
//! The module starts no external program, holds no unsafe code and depends
//! only on the standard library and the tray boundary.

// ---------------------------------------------------------------------------
// The dependencies
// ---------------------------------------------------------------------------

/// The rolling replay ring. The module carries its own path so it compiles
/// standalone and stays one file away from the ring it drives.
#[path = "replay_buffer.rs"]
mod replay_ring;

use disc_os_ffi::tray_win::{MenuItemSpec, Tray, TrayEvent, TraySpec};
use std::path::{Path, PathBuf};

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

/// The retention floor: thirty seconds. The window below this is lifted to
/// the floor; the floor keeps a save from producing an unplayably short
/// clip. There is no ceiling: any window above the floor is admitted.
pub const MIN_RETENTION_MS: u64 = 30_000;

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
/// The clip file extension. Saves are named `replay-NNNNNN.dclip`, the
/// counter naming every save distinctly.
pub const CLIP_EXTENSION: &str = ".dclip";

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

/// Write one clip to a file. The file opens with the clip magic and then
/// carries one record per packet: the kind code, the presentation timestamp
/// and the byte length, each little endian, then the packet bytes.
pub fn write_clip_file(path: &Path, clip: &FlushedClip) -> Result<(), ClipError> {
    let mut buffer: Vec<u8> = Vec::new();
    buffer.extend_from_slice(&CLIP_MAGIC);
    for packet in &clip.packets {
        buffer.push(packet.kind.code());
        if let PacketKind::AudioAux(index) = packet.kind {
            if index >= PacketKind::INLINE_AUDIO_TRACKS {
                buffer.extend_from_slice(&(index as u64).to_le_bytes());
            } else if index == 0 {
                return Err(ClipError::UnknownKind(PacketKind::EXTENDED_AUDIO_CODE));
            }
        }
        buffer.extend_from_slice(&packet.pts_ms.to_le_bytes());
        buffer.extend_from_slice(&(packet.bytes.len() as u64).to_le_bytes());
        buffer.extend_from_slice(&packet.bytes);
    }
    std::fs::write(path, buffer)?;
    Ok(())
}

/// Read one clip file back. Every record is validated: the magic, the kind
/// code and the record length. The returned packets carry exactly the bytes
/// the file holds.
pub fn read_clip_file(path: &Path) -> Result<Vec<ReplayPacket>, ClipError> {
    let bytes = std::fs::read(path)?;
    if bytes.len() < CLIP_MAGIC.len() || bytes[..CLIP_MAGIC.len()] != CLIP_MAGIC {
        return Err(ClipError::BadMagic);
    }
    let mut offset = CLIP_MAGIC.len();
    let mut packets = Vec::new();
    while offset < bytes.len() {
        // A record header is the kind, the timestamp and the length: one,
        // eight and eight bytes.
        if bytes.len() - offset < 17 {
            return Err(ClipError::Truncated);
        }
        let code = bytes[offset];
        offset += 1;
        let kind = if code == PacketKind::EXTENDED_AUDIO_CODE {
            if bytes.len() - offset < 24 {
                return Err(ClipError::Truncated);
            }
            let index = u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap());
            offset += 8;
            let index = usize::try_from(index).map_err(|_| ClipError::UnknownKind(code))?;
            if index < PacketKind::INLINE_AUDIO_TRACKS {
                return Err(ClipError::UnknownKind(code));
            }
            PacketKind::AudioAux(index)
        } else {
            PacketKind::from_code(code).ok_or(ClipError::UnknownKind(code))?
        };
        let pts_ms =
            u64::from_le_bytes(bytes[offset..offset + 8].try_into().expect("eight bytes"));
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
/// admits one packet and accounts it; a window change keeps the retained
/// packets by draining the ring and re-filling it under the new window; a
/// save hands the ring's keyframe-aligned clip to a clip file.
///
/// One documented limitation: a configuration packet that is still waiting
/// for its key frame does not survive a window change. The ring reports the
/// pending configuration but does not hand it over, so the encoder's next
/// configuration packet is what the decoder gets after a change.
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

    /// Change the retention window, keeping the retained packets. The ring
    /// is drained and re-filled under the new window, so the newest window
    /// of material survives; a packet that no longer fits the new window is
    /// trimmed by the ring exactly as a live feed would trim it.
    pub fn set_retention(&mut self, retention_ms: u64) -> Result<(), ReplayError> {
        let mode = self.ring.config().mode();
        let budget = self.ring.config().budget_bytes();
        let config = ReplayConfig::new(mode, retention_ms, budget)?;
        let drained = self.ring.flush_all();
        let mut fresh = ReplayBuffer::new(config);
        for packet in drained.packets {
            // Every drained packet fit the previous budget, and the budget
            // is unchanged, so the re-push cannot refuse it; a refusal
            // here would mean the ring's own accounting moved, and the
            // error is surfaced rather than swallowed.
            fresh.push(packet)?;
        }
        self.ring = fresh;
        Ok(())
    }

    /// Save the window ending at `end_ms`: the ring's flush, keyframe
    /// aligned, multi track. The packets newer than the window stay in the
    /// ring; an empty ring yields an empty clip.
    pub fn save(&mut self, end_ms: u64, window_ms: u64) -> Result<FlushedClip, ReplayError> {
        self.ring.flush(end_ms, window_ms)
    }

    /// Save the window ending at the newest timestamp seen, under the
    /// ring's current window, and write the clip to a file.
    pub fn save_to_file(&mut self, path: &Path) -> Result<SavedClip, ClipError> {
        let end_ms = self.ring.newest_pts_ms();
        let window_ms = self.ring.config().retention_ms();
        let clip = self
            .ring
            .flush(end_ms, window_ms)
            .map_err(ClipError::from_replay)?;
        write_clip_file(path, &clip)?;
        Ok(SavedClip {
            path: path.to_path_buf(),
            clip,
        })
    }
}

impl ClipError {
    /// Map a ring error onto the clip error vocabulary. The ring's errors
    /// are configuration and budget failures; a save surfaces them as clip
    /// failures because the save is the caller's boundary.
    fn from_replay(error: ReplayError) -> ClipError {
        ClipError::Io(std::io::Error::new(std::io::ErrorKind::InvalidInput, error.to_string()))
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

    /// Set the retention window. A window below the thirty second floor is
    /// lifted to the floor; there is no ceiling, so any window above the
    /// floor is admitted. The retained packets survive the change. The
    /// returned value is the window in force.
    pub fn set_retention(&mut self, requested_ms: u64) -> Result<u64, CaptureError> {
        let applied = requested_ms.max(MIN_RETENTION_MS);
        self.adapter.set_retention(applied)?;
        Ok(applied)
    }

    /// The retention window in force.
    pub fn retention_ms(&self) -> u64 {
        self.adapter.ring().config().retention_ms()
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

    /// Save the replay window: the ring's keyframe-aligned clip ending at
    /// the newest timestamp seen, written to a counter-named clip file in
    /// the save directory. Saving without a save directory fails; saving an
    /// empty ring produces an empty clip file, and says so in the receipt.
    pub fn save_replay(&mut self) -> Result<SavedClip, CaptureError> {
        let directory = self
            .save_directory
            .clone()
            .ok_or(CaptureError::NoSaveDirectory)?;
        let end_ms = self.adapter.ring().newest_pts_ms();
        let window_ms = self.adapter.ring().config().retention_ms();
        let clip = self.adapter.save(end_ms, window_ms)?;
        let path = directory.join(format!("replay-{:06}{}", self.saved_count, CLIP_EXTENSION));
        write_clip_file(&path, &clip)?;
        self.saved_count += 1;
        Ok(SavedClip { path, clip })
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
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn packet(kind: PacketKind, pts_ms: u64, size: usize) -> ReplayPacket {
        ReplayPacket {
            kind,
            pts_ms,
            bytes: vec![kind.code(); size],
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
    fn the_retention_floor_lifts_and_the_window_has_no_ceiling() {
        let mut controller = TrayReplayController::new(CaptureMode::Standard);
        // Below the floor: lifted to it.
        let applied = controller
            .set_retention(1)
            .expect("the floor lift succeeds");
        assert_eq!(applied, MIN_RETENTION_MS);
        assert_eq!(controller.retention_ms(), MIN_RETENTION_MS);
        // At the floor: kept.
        let applied = controller
            .set_retention(MIN_RETENTION_MS)
            .expect("the floor window succeeds");
        assert_eq!(applied, MIN_RETENTION_MS);
        // Above any artificial cap: admitted. The tray presets and far
        // beyond them.
        for window in [
            KEEP_SHORT_MS,
            KEEP_MEDIUM_MS,
            KEEP_LONG_MS,
            24 * 60 * 60 * 1_000,
            u64::MAX / 2,
        ] {
            let applied = controller
                .set_retention(window)
                .expect("any window above the floor succeeds");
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
        assert_eq!(
            saved.path.file_name().unwrap().to_string_lossy(),
            "replay-000000.dclip"
        );
        assert_eq!(controller.saved_count(), 1);
    }

    #[test]
    fn saves_are_counter_named() {
        let directory = scratch_directory("counter-named");
        let mut controller = running_controller();
        controller.set_save_directory(directory.path().to_path_buf());
        controller
            .ingest(packet(PacketKind::KeyFrame, 0, 32))
            .expect("the key frame admits");
        let first = controller.save_replay().expect("the first save");
        let second = controller.save_replay().expect("the second save");
        assert_ne!(first.path, second.path);
        assert_eq!(
            second.path.file_name().unwrap().to_string_lossy(),
            "replay-000001.dclip"
        );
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
        controller.ingest(packet(PacketKind::KeyFrame, 0, 32)).unwrap();
        for index in [0, 1, 5, 6, 256, 1024] {
            controller.ingest(packet(PacketKind::audio_for_track(index), 20, 8)).unwrap();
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
        assert!(matches!(read_clip_file(&truncated), Err(ClipError::Truncated)));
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
        assert_eq!(controller.tooltip(), "Disc Library - capturing (reduced quality)");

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
            controller.observe_frame(FrameObservation::new(
                700 + index * 33,
                120,
                33,
                false,
            ));
        }
        assert_eq!(controller.tier(), EncodeTier::Reduced);
        // The ring is untouched by the controller.
        assert_eq!(controller.adapter.ring().packet_count(), before);
        assert_eq!(controller.adapter.ring().resident_bytes(), (before as u64) * 48);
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
                .observe_frame(FrameObservation::new(
                    5_000 + index * 33,
                    120,
                    33,
                    false
                ))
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
        assert_eq!(status.retention_ms, MIN_RETENTION_MS);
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
