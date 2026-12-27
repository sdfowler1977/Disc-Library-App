//! The rolling replay buffer behind instant clip saving in both capture modes.
//!
//! A capture - the Basic mode recording what plays, the Professional mode
//! compositing a scene - feeds its encoded packets into one bounded ring:
//! the configuration packet, the key frames, the differences between them
//! and the audio blocks. The ring keeps the newest window of the stream
//! under two hard bounds:
//!
//! - a retention window in milliseconds. A packet leaves the ring once it
//!   is older than the window, measured from the newest presentation
//!   timestamp seen, and a packet that arrives already outside the window
//!   is not retained. The key frame that governs the newest packets is kept
//!   even when it is older than the window, so a clip can always start at
//!   a resynchronisation point.
//! - a resident byte budget. When the ring exceeds its budget it keeps the
//!   newest group that fits and drops everything before it.
//!
//! Flushing hands the retained packets to the writer as one clip. The clip
//! starts at a key frame: the flush window is extended back to the newest
//! key frame at or before its start, so the clip covers at least the
//! requested window, and the configuration packet travels with its key
//! frame. A flush that finds no key frame at its start trims its front to
//! the first key frame and says so in the receipt. The receipt reports the
//! requested and the actual windows, the packet and byte counts and the
//! mode that produced the clip, so nothing is overstated.
//!
//! Both capture modes run the same ring; the mode rides on the receipt.
//! The module starts no external program, holds no unsafe code and depends
//! only on the standard library.

// ---------------------------------------------------------------------------
// The packet vocabulary
// ---------------------------------------------------------------------------

/// The kinds of packet the replay ring carries. The codes match the wire
/// codes of the capture packetizer, so a packet crosses into the ring
/// without a translation step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PacketKind {
    /// The codec configuration (SPS/PPS equivalent). It configures the key
    /// frame that follows it and travels with that key frame into a clip.
    Config,
    /// A full picture: a decoder can resynchronise here. A key frame starts
    /// a group; the differences that follow belong to it.
    KeyFrame,
    /// A difference from the previous picture. It decodes only from its
    /// group's key frame.
    DeltaFrame,
    /// Primary Program Mix audio block (Track 0). Audio keeps its own timeline
    /// and interleaves with the picture packets.
    Audio,
    /// Isolated auxiliary audio track block (`1..=5`, e.g. Track 1 = Microphone,
    /// Track 2 = VOD Clean, Track 3 = Desktop Audio) carried alongside Track 0
    /// for OBS-grade multi-track instant replay clips.
    AudioAux(u8),
}

impl PacketKind {
    /// Maximum simultaneous audio tracks retained in one replay ring.
    pub const MAX_AUDIO_TRACKS: u8 = 6;

    /// Whether this packet carries audio samples (primary or auxiliary track).
    pub fn is_audio(self) -> bool {
        matches!(self, PacketKind::Audio | PacketKind::AudioAux(_))
    }

    /// Validate that this packet kind carries a legal track identifier.
    /// Auxiliary audio tracks must be in `1..MAX_AUDIO_TRACKS` (`1..=5`).
    pub fn validate(self) -> Result<(), ReplayError> {
        match self {
            PacketKind::AudioAux(track) if track == 0 || track >= Self::MAX_AUDIO_TRACKS => {
                Err(ReplayError::InvalidAudioTrack {
                    track,
                    max_track: Self::MAX_AUDIO_TRACKS - 1,
                })
            }
            _ => Ok(()),
        }
    }

    /// Zero-based audio track index (`0` = Program Mix, `1` = Microphone,
    /// `2` = VOD Clean, `3` = Desktop Audio, `4..=5` = Aux), or `None` for
    /// video/config or an out-of-range auxiliary track ID.
    pub fn audio_track_index(self) -> Option<u8> {
        match self {
            PacketKind::Audio => Some(0),
            PacketKind::AudioAux(track) if (1..Self::MAX_AUDIO_TRACKS).contains(&track) => {
                Some(track)
            }
            _ => None,
        }
    }

    /// Fallible zero-based audio track index: returns `Ok(None)` for non-audio
    /// packets and a scoped [`ReplayError::InvalidAudioTrack`] for out-of-range
    /// auxiliary track IDs instead of aliasing them onto valid tracks.
    pub fn try_audio_track_index(self) -> Result<Option<u8>, ReplayError> {
        match self {
            PacketKind::Audio => Ok(Some(0)),
            PacketKind::AudioAux(track) if (1..Self::MAX_AUDIO_TRACKS).contains(&track) => {
                Ok(Some(track))
            }
            PacketKind::AudioAux(track) => Err(ReplayError::InvalidAudioTrack {
                track,
                max_track: Self::MAX_AUDIO_TRACKS - 1,
            }),
            _ => Ok(None),
        }
    }

    /// Construct the packet kind for a zero-based audio track index (`0..MAX_AUDIO_TRACKS`).
    /// Returns a scoped error instead of clamping invalid indices.
    pub fn audio_for_track(track_index: u8) -> Result<PacketKind, ReplayError> {
        match track_index {
            0 => Ok(PacketKind::Audio),
            1..Self::MAX_AUDIO_TRACKS => Ok(PacketKind::AudioAux(track_index)),
            _ => Err(ReplayError::InvalidAudioTrack {
                track: track_index,
                max_track: Self::MAX_AUDIO_TRACKS - 1,
            }),
        }
    }

    /// Human-readable MP4 track label for a valid zero-based audio track index.
    pub fn try_audio_track_label(track_index: u8) -> Result<&'static str, ReplayError> {
        match track_index {
            0 => Ok("Program Mix"),
            1 => Ok("Microphone"),
            2 => Ok("VOD Clean"),
            3 => Ok("Desktop Audio"),
            4 => Ok("Aux Track 5"),
            5 => Ok("Aux Track 6"),
            _ => Err(ReplayError::InvalidAudioTrack {
                track: track_index,
                max_track: Self::MAX_AUDIO_TRACKS - 1,
            }),
        }
    }

    /// Human-readable MP4 track label for a zero-based audio track index.
    pub fn audio_track_label(track_index: u8) -> &'static str {
        Self::try_audio_track_label(track_index).unwrap_or("Unknown Audio Track")
    }

    /// The wire byte for this kind.
    /// Primary stream packets use `0..=3`; auxiliary multi-track audio packets
    /// use the high-bit namespace `0x81..=0x85` (`0x80 | track_index`).
    /// Returns a scoped error for invalid auxiliary track numbers rather than
    /// aliasing them to a valid track.
    pub fn code(self) -> Result<u8, ReplayError> {
        match self {
            PacketKind::Config => Ok(0),
            PacketKind::KeyFrame => Ok(1),
            PacketKind::DeltaFrame => Ok(2),
            PacketKind::Audio => Ok(3),
            PacketKind::AudioAux(track) if (1..Self::MAX_AUDIO_TRACKS).contains(&track) => {
                Ok(0x80 | track)
            }
            PacketKind::AudioAux(track) => Err(ReplayError::InvalidAudioTrack {
                track,
                max_track: Self::MAX_AUDIO_TRACKS - 1,
            }),
        }
    }

    /// The kind a wire byte names, or None for a byte outside the set.
    pub fn from_code(code: u8) -> Option<PacketKind> {
        Some(match code {
            0 => PacketKind::Config,
            1 => PacketKind::KeyFrame,
            2 => PacketKind::DeltaFrame,
            3 => PacketKind::Audio,
            0x81..=0x85 => PacketKind::AudioAux(code & 0x7F),
            _ => return None,
        })
    }
}

/// One encoded packet: what it is, when it belongs, and its bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayPacket {
    /// The packet kind.
    pub kind: PacketKind,
    /// The presentation timestamp in milliseconds.
    pub pts_ms: u64,
    /// The encoded bytes.
    pub bytes: Vec<u8>,
}

/// Fixed per-packet metadata footprint stored inside the replay ring
/// (`size_of::<ReplayPacket>()`). Charged for every packet, including
/// zero-byte packets and pending configuration packets.
pub const PACKET_METADATA_BYTES: u64 = std::mem::size_of::<ReplayPacket>() as u64;

/// Per-allocation heap bookkeeping overhead charged when a packet owns a
/// heap-allocated payload buffer (`bytes.capacity() > 0`).
pub const PACKET_ALLOCATION_OVERHEAD_BYTES: u64 = (std::mem::size_of::<usize>() * 2) as u64;

impl ReplayPacket {
    /// Total resident memory bytes charged to the replay ring for this packet:
    /// fixed packet metadata plus allocated payload buffer capacity and
    /// heap-allocator overhead when a payload allocation is present.
    pub fn resident_bytes(&self) -> u64 {
        let cap = self.bytes.capacity() as u64;
        let alloc_overhead = if cap > 0 {
            PACKET_ALLOCATION_OVERHEAD_BYTES
        } else {
            0
        };
        PACKET_METADATA_BYTES
            .saturating_add(cap)
            .saturating_add(alloc_overhead)
    }
}

// ---------------------------------------------------------------------------
// The capture modes
// ---------------------------------------------------------------------------

/// The capture modes the product runs. Both feed the same replay ring; the
/// mode is recorded on the clip receipt so a saved clip names what produced
/// it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptureMode {
    /// The Basic mode: hands-free recording of what plays.
    Basic,
    /// The Professional mode: the scene compositor and its outputs.
    Professional,
}

impl CaptureMode {
    /// The label the product shows for the mode. The Capture tab offers a
    /// Basic and a Professional button, and the label names the button.
    pub fn label(self) -> &'static str {
        match self {
            CaptureMode::Basic => "Basic Mode",
            CaptureMode::Professional => "Professional Mode",
        }
    }

    /// The value a saved configuration carries for the mode.
    pub fn saved_value(self) -> &'static str {
        match self {
            CaptureMode::Basic => "basic",
            CaptureMode::Professional => "professional",
        }
    }

    /// The mode a saved configuration value selects, or None for a value
    /// outside the set. A configuration saved before the mode was renamed
    /// carries `advanced`; that value migrates to Professional seamlessly
    /// and the product writes `professional` from that point on. The
    /// migration map is the only place the retired token remains.
    pub fn from_saved_value(value: &str) -> Option<CaptureMode> {
        match value.trim().to_ascii_lowercase().as_str() {
            "basic" => Some(CaptureMode::Basic),
            "professional" | "advanced" => Some(CaptureMode::Professional),
            _ => None,
        }
    }

    /// Every mode, in the order the product offers them.
    pub fn all() -> [CaptureMode; 2] {
        [CaptureMode::Basic, CaptureMode::Professional]
    }
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// The default retention window: the last thirty seconds.
pub const DEFAULT_RETENTION_MS: u64 = 30_000;

/// The default resident byte budget: 256 MiB. The window normally binds
/// first; the budget is the hard bound for a stream whose packets are large
/// or whose window is long.
pub const DEFAULT_BUDGET_BYTES: u64 = 256 << 20;

/// The bounded settings of one replay ring: the mode it serves, the window
/// it keeps and the bytes it may hold resident.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplayConfig {
    mode: CaptureMode,
    retention_ms: u64,
    budget_bytes: u64,
}

impl ReplayConfig {
    /// Build a configuration. The window and the budget must both be at
    /// least one: a ring with no window keeps nothing, and a ring with no
    /// budget cannot hold a packet.
    pub fn new(
        mode: CaptureMode,
        retention_ms: u64,
        budget_bytes: u64,
    ) -> Result<ReplayConfig, ReplayError> {
        if retention_ms == 0 {
            return Err(ReplayError::ZeroRetention);
        }
        if budget_bytes == 0 {
            return Err(ReplayError::ZeroBudget);
        }
        Ok(ReplayConfig {
            mode,
            retention_ms,
            budget_bytes,
        })
    }

    /// The default settings for a mode: a thirty second window and a
    /// 256 MiB budget.
    pub fn default_for(mode: CaptureMode) -> ReplayConfig {
        ReplayConfig {
            mode,
            retention_ms: DEFAULT_RETENTION_MS,
            budget_bytes: DEFAULT_BUDGET_BYTES,
        }
    }

    /// The mode the ring serves.
    pub fn mode(self) -> CaptureMode {
        self.mode
    }

    /// The retention window in milliseconds.
    pub fn retention_ms(self) -> u64 {
        self.retention_ms
    }

    /// The resident byte budget.
    pub fn budget_bytes(self) -> u64 {
        self.budget_bytes
    }
}

impl Default for ReplayConfig {
    /// The default settings for the Basic mode.
    fn default() -> Self {
        ReplayConfig::default_for(CaptureMode::Basic)
    }
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Why a replay operation failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReplayError {
    /// The retention window was zero.
    ZeroRetention,
    /// The byte budget was zero.
    ZeroBudget,
    /// A packet is larger than the whole budget.
    PacketOverBudget {
        /// The packet's bytes.
        bytes: u64,
        /// The budget.
        budget: u64,
    },
    /// A flush window of zero milliseconds.
    ZeroWindow,
    /// An auxiliary audio track index was outside the valid range.
    InvalidAudioTrack {
        /// The rejected track index.
        track: u8,
        /// The highest valid audio track index.
        max_track: u8,
    },
}

impl std::fmt::Display for ReplayError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReplayError::ZeroRetention => write!(f, "the retention window must be at least one millisecond"),
            ReplayError::ZeroBudget => write!(f, "the byte budget must be at least one byte"),
            ReplayError::PacketOverBudget { bytes, budget } => write!(
                f,
                "the packet requires {bytes} resident bytes but the whole budget is {budget}"
            ),
            ReplayError::ZeroWindow => write!(f, "the flush window must be at least one millisecond"),
            ReplayError::InvalidAudioTrack { track, max_track } => write!(
                f,
                "audio track {track} is outside the valid range (0..={max_track}, auxiliary tracks 1..={max_track})"
            ),
        }
    }
}

impl std::error::Error for ReplayError {}

impl From<ReplayError> for String {
    fn from(error: ReplayError) -> String {
        error.to_string()
    }
}

// ---------------------------------------------------------------------------
// The ring
// ---------------------------------------------------------------------------

/// A bounded, memory-budgeted rolling ring of encoded packets.
///
/// The ring is a single-owner state machine: the capture feeds it, a
/// flush drains it, and every retained packet (as well as any pending
/// configuration packet) is accounted for against the byte budget including
/// packet metadata and heap allocation overhead. It holds no thread, no file
/// and no unsafe code.
#[derive(Debug)]
pub struct ReplayBuffer {
    config: ReplayConfig,
    retained: Vec<ReplayPacket>,
    resident: u64,
    /// The newest presentation timestamp seen, however old the newest
    /// retained packet may be after a partial flush. The window is measured
    /// from this, never from wall clock time, so the ring is deterministic
    /// and testable against a synthetic feed.
    anchor: u64,
    /// The configuration packet waiting for the key frame it configures.
    /// A second configuration that arrives before any key frame replaces
    /// the first: the newest configuration is the one the decoder needs.
    pending_config: Option<ReplayPacket>,
}

impl Clone for ReplayBuffer {
    fn clone(&self) -> Self {
        let retained = self.retained.clone();
        let pending_config = self.pending_config.clone();
        let mut copy = ReplayBuffer {
            config: self.config,
            retained,
            resident: 0,
            anchor: self.anchor,
            pending_config,
        };
        copy.recompute_resident();
        copy
    }
}

impl ReplayBuffer {
    /// Build an empty ring for a configuration.
    pub fn new(config: ReplayConfig) -> ReplayBuffer {
        ReplayBuffer {
            config,
            retained: Vec::new(),
            resident: 0,
            anchor: 0,
            pending_config: None,
        }
    }

    fn pending_config_bytes(&self) -> u64 {
        self.pending_config
            .as_ref()
            .map_or(0, ReplayPacket::resident_bytes)
    }

    fn recompute_resident(&mut self) {
        let retained_bytes = self
            .retained
            .iter()
            .fold(0u64, |acc, p| acc.saturating_add(p.resident_bytes()));
        self.resident = retained_bytes.saturating_add(self.pending_config_bytes());
    }

    fn maybe_shrink_retained(&mut self) {
        let target = self.retained.len().saturating_mul(2).max(32);
        if self.retained.capacity() > target.saturating_mul(2) {
            self.retained.shrink_to(target);
        }
    }

    /// The configuration the ring runs under.
    pub fn config(&self) -> &ReplayConfig {
        &self.config
    }

    /// Update the ring's configuration in place, keeping retained packets and
    /// any waiting configuration while immediately enforcing the updated
    /// retention window and byte budget.
    pub fn reconfigure(&mut self, config: ReplayConfig) {
        self.config = config;
        if !self.retained.is_empty() {
            self.window_trim();
        }
        self.budget_trim();
        self.maybe_shrink_retained();
    }

    /// Whether the ring holds no packet.
    pub fn is_empty(&self) -> bool {
        self.retained.is_empty()
    }

    /// The number of retained packets.
    pub fn packet_count(&self) -> usize {
        self.retained.len()
    }

    /// The bytes the ring keeps resident.
    pub fn resident_bytes(&self) -> u64 {
        self.resident
    }

    /// The newest presentation timestamp seen. Zero before the first packet.
    /// After a partial flush this can be newer than the newest retained
    /// packet; the window is measured from it.
    pub fn newest_pts_ms(&self) -> u64 {
        self.anchor
    }

    /// Admit one packet into the ring.
    ///
    /// A configuration packet waits in a side slot until the key frame it
    /// configures arrives; a second configuration that arrives first
    /// replaces it. Every other packet is appended, the window is trimmed
    /// from the front, and then the byte budget is enforced. A packet
    /// larger than the whole budget is refused and the ring is left
    /// untouched: the writer must drop or re-encode it. A packet that
    /// arrives already outside the window - older than the retention span
    /// measured from the newest timestamp seen - is accepted and not
    /// retained: it can never join the last-window clip.
    pub fn push(&mut self, packet: ReplayPacket) -> Result<(), ReplayError> {
        packet.kind.validate()?;
        let charge = packet.resident_bytes();
        if charge > self.config.budget_bytes() {
            return Err(ReplayError::PacketOverBudget {
                bytes: charge,
                budget: self.config.budget_bytes(),
            });
        }
        if packet.kind == PacketKind::Config {
            // The configuration waits for the key frame it configures. A
            // second configuration replaces the first: the newest is the
            // one the decoder needs. Its resident bytes are charged against
            // the ring's budget immediately, and the pending configuration is
            // not window-trimmed: it configures the next key frame whenever
            // that arrives.
            let previous = self.pending_config_bytes();
            self.resident = self
                .resident
                .saturating_sub(previous)
                .saturating_add(charge);
            self.pending_config = Some(packet);
            self.budget_trim();
            return Ok(());
        }
        self.anchor = self.anchor.max(packet.pts_ms);
        if self.anchor.saturating_sub(packet.pts_ms) > self.config.retention_ms() {
            // The packet arrives outside the window; it is not retained.
            return Ok(());
        }
        if packet.kind == PacketKind::KeyFrame {
            if let Some(config) = self.pending_config.take() {
                // `config` is already charged in `self.resident`; moving it
                // from `pending_config` into `retained` preserves residency.
                self.retained.push(config);
            }
        }
        self.resident = self.resident.saturating_add(charge);
        self.retained.push(packet);
        self.window_trim();
        self.budget_trim();
        Ok(())
    }

    /// Non-destructive read of up to `max_packets` most recent retained audio
    /// packets as `(track_index, pts_ms, pcm_bytes)`.
    #[allow(dead_code)]
    pub fn retained_audio_packets(&self, max_packets: usize) -> Vec<(u8, u64, Vec<u8>)> {
        if max_packets == 0 {
            return Vec::new();
        }
        let mut out: Vec<(u8, u64, Vec<u8>)> = self
            .retained
            .iter()
            .rev()
            .filter_map(|packet| {
                let track = packet.kind.audio_track_index()?;
                if packet.bytes.is_empty() {
                    return None;
                }
                Some((track, packet.pts_ms, packet.bytes.clone()))
            })
            .take(max_packets)
            .collect();
        out.reverse();
        out
    }

    /// Build a non-destructive snapshot of the clip covering the window ending
    /// at `end_ms`, without removing any packets from the ring.
    #[allow(dead_code)]
    pub fn snapshot(&self, end_ms: u64, window_ms: u64) -> Result<FlushedClip, ReplayError> {
        let (clip, _) = self.plan_flush(end_ms, window_ms)?;
        Ok(clip)
    }

    /// Snapshot the clip covering the window ending at `end_ms`, invoke
    /// `publish(&clip)` to write/publish it, and remove the delivered packets
    /// from the ring only if `publish` succeeds.
    ///
    /// When `publish` fails, the ring is left completely untouched so a
    /// transient I/O or destination failure never destroys buffered replay data.
    pub fn flush_after<E, F>(
        &mut self,
        end_ms: u64,
        window_ms: u64,
        publish: F,
    ) -> Result<FlushedClip, E>
    where
        E: From<ReplayError>,
        F: FnOnce(&FlushedClip) -> Result<(), E>,
    {
        let (clip, delivered) = self.plan_flush(end_ms, window_ms)?;
        publish(&clip)?;
        if !clip.packets.is_empty() {
            self.commit_flush(&delivered);
        }
        Ok(clip)
    }

    fn plan_flush(
        &self,
        end_ms: u64,
        window_ms: u64,
    ) -> Result<(FlushedClip, Vec<bool>), ReplayError> {
        if window_ms == 0 {
            return Err(ReplayError::ZeroWindow);
        }
        let target = end_ms.saturating_sub(window_ms);
        if self.retained.is_empty() {
            return Ok((FlushedClip::empty(self.config.mode, target, end_ms), Vec::new()));
        }

        // The clip starts at the newest key frame at or before the
        // requested start, so the clip covers at least the window.
        let mut start: Option<usize> = None;
        for (i, packet) in self.retained.iter().enumerate() {
            if packet.kind == PacketKind::KeyFrame
                && packet.pts_ms <= target
                && (start.is_none() || packet.pts_ms >= self.retained[start.unwrap()].pts_ms)
            {
                start = Some(i);
            }
        }
        let mut aligned = true;
        if start.is_none() {
            // No key frame at or before the requested start: the clip starts
            // at the first key frame the ring holds and the front is trimmed.
            if let Some(first_key) =
                self.retained.iter().position(|p| p.kind == PacketKind::KeyFrame)
            {
                start = Some(first_key);
            } else {
                // No key frame at all: the clip carries whatever is retained.
                aligned = false;
                match self.retained.iter().position(|p| p.pts_ms <= end_ms) {
                    Some(i) => start = Some(i),
                    None => {
                        return Ok((
                            FlushedClip::empty(self.config.mode, target, end_ms),
                            Vec::new(),
                        ));
                    }
                }
            }
        }
        let start_idx = start.unwrap();

        // The configuration packet directly before the key frame belongs to
        // the clip and travels with it.
        let clip_start = if aligned
            && start_idx > 0
            && self.retained[start_idx - 1].kind == PacketKind::Config
        {
            start_idx - 1
        } else {
            start_idx
        };
        // Audio older than the clip's video start belongs to earlier picture.
        // With no key frame selected, nothing is older than the clip start.
        let keyframe_pts = if aligned {
            self.retained[start_idx].pts_ms
        } else {
            0
        };

        let mut delivered = vec![false; self.retained.len()];
        let mut packets: Vec<ReplayPacket> = Vec::new();
        for (i, packet) in self.retained.iter().enumerate() {
            if i < clip_start {
                continue;
            }
            if packet.pts_ms > end_ms {
                continue;
            }
            if packet.kind.is_audio() && packet.pts_ms < keyframe_pts {
                continue;
            }
            delivered[i] = true;
            packets.push(packet.clone());
        }

        Ok((self.receipt(packets, target, end_ms), delivered))
    }

    fn commit_flush(&mut self, delivered: &[bool]) {
        let mut kept = Vec::with_capacity(self.retained.len());
        for (i, packet) in self.retained.drain(..).enumerate() {
            if !delivered.get(i).copied().unwrap_or(false) {
                kept.push(packet);
            }
        }
        self.retained = kept;
        self.recompute_resident();
        self.maybe_shrink_retained();
    }

    /// Hand the retained packets over as one clip covering the window that
    /// ends at `end_ms`, and remove the delivered packets from the ring.
    ///
    /// The clip starts at a key frame. The requested start is `end_ms` less
    /// `window_ms`; the newest key frame at or before that start is the
    /// clip's start, so the clip covers at least the requested window and
    /// reaches back before it when the window began mid-group. The
    /// configuration packet directly before the key frame travels with it.
    /// Audio blocks older than the clip's video start belong to earlier
    /// picture and are left out; they stay in the ring.
    ///
    /// When no key frame exists at or before the requested start, the clip
    /// starts at the first key frame the ring holds and the receipt says
    /// the front was trimmed. When the ring holds no key frame at all, the
    /// clip carries whatever it holds and reports that it does not start at
    /// a key frame. Packets newer than `end_ms` stay in the ring.
    ///
    /// An empty ring hands over an empty clip; nothing fails.
    pub fn flush(&mut self, end_ms: u64, window_ms: u64) -> Result<FlushedClip, ReplayError> {
        let (clip, delivered) = self.plan_flush(end_ms, window_ms)?;
        if !clip.packets.is_empty() {
            self.commit_flush(&delivered);
        }
        Ok(clip)
    }

    /// Hand over every retained packet, aligned or not, and empty the ring.
    ///
    /// This is the full drain: the whole retained stream goes out in arrival
    /// order. A ring that began mid-group hands over its leading differences
    /// and the receipt reports that the clip does not start at a key frame.
    /// The configuration packet waiting for a key frame stays in the ring:
    /// it belongs to the next key frame, not to this clip.
    pub fn flush_all(&mut self) -> FlushedClip {
        if self.retained.is_empty() {
            return FlushedClip::empty(self.config.mode, 0, 0);
        }
        let packets = std::mem::take(&mut self.retained);
        self.resident = self.pending_config_bytes();
        let target = packets
            .first()
            .map(|p| p.pts_ms)
            .unwrap_or(0);
        let end = packets
            .last()
            .map(|p| p.pts_ms)
            .unwrap_or(0);
        self.receipt(packets, target, end)
    }

    /// The ring's state at this moment, for the diagnostics panel.
    pub fn inspect(&self) -> ReplayWindow {
        let oldest = self.retained.iter().map(|p| p.pts_ms).min();
        let newest = self.retained.iter().map(|p| p.pts_ms).max();
        let starts_at_keyframe = match self
            .retained
            .iter()
            .find(|p| matches!(p.kind, PacketKind::KeyFrame | PacketKind::DeltaFrame))
        {
            Some(packet) => packet.kind == PacketKind::KeyFrame,
            None => true,
        };
        ReplayWindow {
            mode: self.config.mode,
            packet_count: self.retained.len(),
            resident_bytes: self.resident,
            budget_bytes: self.config.budget_bytes(),
            headroom: self.config.budget_bytes().saturating_sub(self.resident),
            oldest_pts_ms: oldest,
            newest_pts_ms: newest,
            span_ms: match (oldest, newest) {
                (Some(o), Some(n)) => Some(n - o),
                _ => None,
            },
            starts_at_keyframe,
            pending_configuration: self.pending_config.is_some(),
        }
    }

    /// Empty the ring and forget the pending configuration and the anchor.
    pub fn clear(&mut self) {
        self.retained.clear();
        self.resident = 0;
        self.anchor = 0;
        self.pending_config = None;
    }

    /// Build the clip receipt from delivered packets. `target` and `end`
    /// are the requested window boundaries.
    fn receipt(
        &self,
        packets: Vec<ReplayPacket>,
        target: u64,
        end: u64,
    ) -> FlushedClip {
        let start_ms = packets.first().map(|p| p.pts_ms).unwrap_or(target);
        let end_ms = if packets.is_empty() {
            end
        } else {
            packets.last().map(|p| p.pts_ms).unwrap_or(end)
        };
        let duration_ms = if packets.is_empty() {
            0
        } else {
            end_ms.saturating_sub(start_ms)
        };
        let byte_count: u64 = packets.iter().map(|p| p.bytes.len() as u64).sum();
        let mut video_packets: u64 = 0;
        let mut audio_packets: u64 = 0;
        for packet in &packets {
            match packet.kind {
                PacketKind::Config => {}
                PacketKind::KeyFrame | PacketKind::DeltaFrame => video_packets += 1,
                PacketKind::Audio | PacketKind::AudioAux(_) => audio_packets += 1,
            }
        }
        // A clip starts at a key frame when its first video packet is a key
        // frame; a clip without video starts at a key frame vacuously.
        let starts_at_keyframe = match packets
            .iter()
            .find(|p| matches!(p.kind, PacketKind::KeyFrame | PacketKind::DeltaFrame))
        {
            Some(packet) => packet.kind == PacketKind::KeyFrame,
            None => true,
        };
        let front_trimmed = !packets.is_empty() && start_ms > target;
        let extended_by_ms = if packets.is_empty() {
            0
        } else {
            target.saturating_sub(start_ms)
        };
        let packet_count = packets.len();
        FlushedClip {
            mode: self.config.mode,
            packets,
            start_ms,
            end_ms,
            requested_start_ms: target,
            requested_end_ms: end,
            duration_ms,
            byte_count,
            packet_count,
            video_packet_count: video_packets,
            audio_packet_count: audio_packets,
            starts_at_keyframe,
            front_trimmed,
            extended_by_ms,
        }
    }

    /// Drop everything the retention window has outlived.
    ///
    /// The first packet inside the window decides where the ring keeps:
    /// when it is a key frame, a configuration or an audio block, the ring
    /// keeps from there; when it is a difference, the ring keeps the key
    /// frame that governs it - and that key frame's configuration - so the
    /// clip can start at a resynchronisation point. When no key frame
    /// governs the live region, the headless lead-in is dropped: a
    /// difference without its key frame cannot start a clip.
    fn window_trim(&mut self) {
        let retention = self.config.retention_ms();
        let Some(first_live) = self
            .retained
            .iter()
            .position(|p| self.anchor.saturating_sub(p.pts_ms) <= retention)
        else {
            // Every packet, including the newest, is outside the window.
            // Any waiting configuration packet remains accounted for.
            self.retained.clear();
            self.resident = self.pending_config_bytes();
            self.maybe_shrink_retained();
            return;
        };
        let first_live_needs_governing_key = match self.retained[first_live].kind {
            PacketKind::DeltaFrame => true,
            PacketKind::Audio | PacketKind::AudioAux(_) => self.retained[first_live..]
                .iter()
                .find(|p| matches!(p.kind, PacketKind::KeyFrame | PacketKind::DeltaFrame))
                .is_some_and(|p| p.kind == PacketKind::DeltaFrame),
            PacketKind::KeyFrame | PacketKind::Config => false,
        };
        let start = if first_live == 0 {
            0
        } else if self.retained[first_live].kind == PacketKind::KeyFrame
            && self.retained[first_live - 1].kind == PacketKind::Config
        {
            first_live - 1
        } else if !first_live_needs_governing_key {
            first_live
        } else {
            // The live region begins with a difference: keep the key frame
            // that governs it, and that key frame's configuration.
            let mut start = first_live;
            let mut governed = false;
            for j in (0..first_live).rev() {
                if self.retained[j].kind == PacketKind::KeyFrame {
                    start = j;
                    if j > 0 && self.retained[j - 1].kind == PacketKind::Config {
                        start = j - 1;
                    }
                    governed = true;
                    break;
                }
            }
            if governed {
                start
            } else {
                first_live
            }
        };
        if start > 0 {
            let dropped: u64 = self.retained[..start]
                .iter()
                .fold(0u64, |acc, p| acc.saturating_add(p.resident_bytes()));
            self.retained.drain(..start);
            self.resident = self.resident.saturating_sub(dropped);
            self.maybe_shrink_retained();
        }
    }

    /// Enforce the byte budget.
    ///
    /// Any waiting configuration packet is preserved whenever it fits within
    /// the budget on its own; only if a reconfiguration shrinks the budget
    /// below the pending configuration itself is it dropped. For retained
    /// packets, the ring keeps the newest group that fits within the remaining
    /// budget, or drops from the front and repairs the head so a clip can
    /// start at a resynchronisation point.
    fn budget_trim(&mut self) {
        if self.resident <= self.config.budget_bytes() {
            return;
        }
        let pending_bytes = self.pending_config_bytes();
        if pending_bytes > self.config.budget_bytes() {
            self.pending_config = None;
            self.resident = self.resident.saturating_sub(pending_bytes);
            if self.resident <= self.config.budget_bytes() {
                return;
            }
        }
        let retained_budget = self
            .config
            .budget_bytes()
            .saturating_sub(self.pending_config_bytes());
        if let Some(start) = self.aligned_suffix_start(retained_budget) {
            let dropped: u64 = self.retained[..start]
                .iter()
                .fold(0u64, |acc, p| acc.saturating_add(p.resident_bytes()));
            self.retained.drain(..start);
            self.resident = self.resident.saturating_sub(dropped);
            self.maybe_shrink_retained();
            return;
        }
        while self.resident > self.config.budget_bytes() && !self.retained.is_empty() {
            let size = self.retained.remove(0).resident_bytes();
            self.resident = self.resident.saturating_sub(size);
        }
        self.repair_head();
        self.maybe_shrink_retained();
    }

    /// The start of the newest group-aligned suffix that fits `retained_budget`.
    ///
    /// The newest key frame carries the smallest group-aligned suffix, so
    /// it is the only candidate: when its suffix fits, the suffix starts
    /// there - one step back when the configuration packet before it also
    /// fits - and when it does not, no group-aligned suffix fits.
    fn aligned_suffix_start(&self, retained_budget: u64) -> Option<usize> {
        let last_key = self
            .retained
            .iter()
            .rposition(|p| p.kind == PacketKind::KeyFrame)?;
        let tail: u64 = self.retained[last_key..]
            .iter()
            .fold(0u64, |acc, p| acc.saturating_add(p.resident_bytes()));
        if tail > retained_budget {
            return None;
        }
        if last_key > 0 && self.retained[last_key - 1].kind == PacketKind::Config {
            let config_size = self.retained[last_key - 1].resident_bytes();
            if tail.saturating_add(config_size) <= retained_budget {
                return Some(last_key - 1);
            }
        }
        Some(last_key)
    }

    /// Drop leading packets that cannot start a clip: differences whose key
    /// frame is gone, and audio older than the first key frame the ring
    /// holds.
    fn repair_head(&mut self) {
        loop {
            let Some(first) = self.retained.first() else {
                return;
            };
            let keyframe = self
                .retained
                .iter()
                .position(|p| p.kind == PacketKind::KeyFrame);
            let drop_front = match first.kind {
                PacketKind::DeltaFrame => true,
                PacketKind::Config => false,
                PacketKind::KeyFrame => false,
                PacketKind::Audio | PacketKind::AudioAux(_) => match keyframe {
                    Some(k) if k > 0 => first.pts_ms < self.retained[k].pts_ms,
                    _ => false,
                },
            };
            if !drop_front {
                return;
            }
            let size = self.retained.remove(0).resident_bytes();
            self.resident = self.resident.saturating_sub(size);
        }
    }
}

// ---------------------------------------------------------------------------
// Receipts
// ---------------------------------------------------------------------------

/// What a flush handed over. The receipt reports the requested and the
/// actual windows, the packet and byte counts and the mode, so a saved clip
/// is described exactly as it was produced.
#[derive(Clone, Debug, PartialEq)]
pub struct FlushedClip {
    /// The capture mode that produced the clip.
    pub mode: CaptureMode,
    /// The delivered packets, in arrival order.
    pub packets: Vec<ReplayPacket>,
    /// The actual clip start: the first delivered packet's timestamp.
    pub start_ms: u64,
    /// The actual clip end: the last delivered packet's timestamp.
    pub end_ms: u64,
    /// The requested window start: the flush end less the flush window.
    pub requested_start_ms: u64,
    /// The requested window end.
    pub requested_end_ms: u64,
    /// The actual coverage: the clip end less the clip start.
    pub duration_ms: u64,
    /// The delivered bytes.
    pub byte_count: u64,
    /// The delivered packet count.
    pub packet_count: usize,
    /// The delivered key frames and differences.
    pub video_packet_count: u64,
    /// The delivered audio blocks.
    pub audio_packet_count: u64,
    /// Whether the clip starts at a key frame. A clip whose first video
    /// packet is a key frame starts at a key frame; a clip without video
    /// starts at a key frame vacuously.
    pub starts_at_keyframe: bool,
    /// Whether the clip starts later than the requested window: no key
    /// frame existed at or before the requested start.
    pub front_trimmed: bool,
    /// How far the clip reaches before the requested window start: the
    /// window began mid-group and the clip starts at the key frame that
    /// governs it.
    pub extended_by_ms: u64,
}

impl FlushedClip {
    /// Sorted unique zero-based audio track indices present in this clip.
    pub fn audio_track_indices(&self) -> Vec<u8> {
        let mut tracks: Vec<u8> = self
            .packets
            .iter()
            .filter_map(|p| p.kind.audio_track_index())
            .collect();
        tracks.sort_unstable();
        tracks.dedup();
        tracks
    }

    fn empty(mode: CaptureMode, target: u64, end: u64) -> FlushedClip {
        FlushedClip {
            mode,
            packets: Vec::new(),
            start_ms: target,
            end_ms: end,
            requested_start_ms: target,
            requested_end_ms: end,
            duration_ms: 0,
            byte_count: 0,
            packet_count: 0,
            video_packet_count: 0,
            audio_packet_count: 0,
            starts_at_keyframe: true,
            front_trimmed: false,
            extended_by_ms: 0,
        }
    }
}

/// The ring's state at one moment, for the diagnostics panel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplayWindow {
    /// The capture mode the ring serves.
    pub mode: CaptureMode,
    /// The retained packet count.
    pub packet_count: usize,
    /// The retained bytes.
    pub resident_bytes: u64,
    /// The byte budget.
    pub budget_bytes: u64,
    /// The budget minus the residency.
    pub headroom: u64,
    /// The oldest retained timestamp, when the ring holds a packet.
    pub oldest_pts_ms: Option<u64>,
    /// The newest retained timestamp, when the ring holds a packet.
    pub newest_pts_ms: Option<u64>,
    /// The retained span, when the ring holds a packet.
    pub span_ms: Option<u64>,
    /// Whether the ring's first video packet is a key frame. A ring without
    /// video starts at a key frame vacuously.
    pub starts_at_keyframe: bool,
    /// Whether a configuration packet is waiting for a key frame.
    pub pending_configuration: bool,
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

    fn charge(size: usize) -> u64 {
        ReplayPacket {
            kind: PacketKind::KeyFrame,
            pts_ms: 0,
            bytes: vec![0u8; size],
        }
        .resident_bytes()
    }

    fn buffer(mode: CaptureMode, retention_ms: u64, budget: u64) -> ReplayBuffer {
        ReplayBuffer::new(ReplayConfig::new(mode, retention_ms, budget).unwrap())
    }

    #[test]
    fn a_zero_retention_window_is_refused() {
        assert_eq!(
            ReplayConfig::new(CaptureMode::Basic, 0, 1024).unwrap_err(),
            ReplayError::ZeroRetention
        );
        assert!(ReplayConfig::new(CaptureMode::Professional, 0, 1024).is_err());
    }

    #[test]
    fn a_zero_byte_budget_is_refused() {
        assert!(ReplayConfig::new(CaptureMode::Basic, 1000, 0).is_err());
        assert!(ReplayConfig::new(CaptureMode::Professional, 1000, 0).is_err());
    }

    #[test]
    fn the_default_settings_carry_a_window_and_a_budget() {
        let config = ReplayConfig::default();
        assert_eq!(config.mode(), CaptureMode::Basic);
        assert!(config.retention_ms() > 0);
        assert!(config.budget_bytes() > 0);
        let professional = ReplayConfig::default_for(CaptureMode::Professional);
        assert_eq!(professional.mode(), CaptureMode::Professional);
        assert_eq!(professional.retention_ms(), config.retention_ms());
        assert_eq!(professional.budget_bytes(), config.budget_bytes());
    }

    #[test]
    fn the_modes_carry_their_labels() {
        assert_eq!(CaptureMode::Basic.label(), "Basic Mode");
        assert_eq!(CaptureMode::Professional.label(), "Professional Mode");
        assert_eq!(CaptureMode::all(), [CaptureMode::Basic, CaptureMode::Professional]);
    }

    #[test]
    fn a_saved_value_migrates_seamlessly() {
        // The value a saved configuration carries for each mode.
        assert_eq!(CaptureMode::Basic.saved_value(), "basic");
        assert_eq!(CaptureMode::Professional.saved_value(), "professional");
        // Every mode resolves from the value it writes.
        for mode in CaptureMode::all() {
            assert_eq!(
                CaptureMode::from_saved_value(mode.saved_value()),
                Some(mode)
            );
        }
        // The retired value migrates to Professional, whatever its case or
        // the whitespace around it.
        assert_eq!(
            CaptureMode::from_saved_value("advanced"),
            Some(CaptureMode::Professional)
        );
        assert_eq!(
            CaptureMode::from_saved_value("  Advanced  "),
            Some(CaptureMode::Professional)
        );
        // A value outside the set selects no mode.
        assert_eq!(CaptureMode::from_saved_value(""), None);
        assert_eq!(CaptureMode::from_saved_value("studio"), None);
    }

    #[test]
    fn the_packet_codes_round_trip() {
        for kind in [
            PacketKind::Config,
            PacketKind::KeyFrame,
            PacketKind::DeltaFrame,
            PacketKind::Audio,
        ] {
            assert_eq!(PacketKind::from_code(kind.code().unwrap()), Some(kind));
        }
        assert_eq!(PacketKind::from_code(4), None);
        assert_eq!(PacketKind::from_code(255), None);
    }

    #[test]
    fn a_packet_larger_than_the_budget_is_refused_and_nothing_changes() {
        let exact = charge(100);
        let mut ring = buffer(CaptureMode::Basic, 60_000, exact);
        assert!(ring
            .push(packet(PacketKind::KeyFrame, 0, 101))
            .is_err());
        assert!(ring.is_empty());
        assert_eq!(ring.resident_bytes(), 0);
        assert!(ring
            .push(packet(PacketKind::KeyFrame, 0, 100))
            .is_ok());
        assert_eq!(ring.packet_count(), 1);
        assert_eq!(ring.resident_bytes(), exact);
    }

    #[test]
    fn a_configuration_packet_waits_for_the_key_frame_it_configures() {
        let mut ring = buffer(CaptureMode::Basic, 60_000, 1024);
        ring.push(packet(PacketKind::Config, 0, 8)).unwrap();
        assert!(ring.is_empty());
        assert!(ring.inspect().pending_configuration);
        // A second configuration replaces the first before any key frame.
        ring.push(packet(PacketKind::Config, 5, 8)).unwrap();
        assert!(ring.inspect().pending_configuration);
        ring.push(packet(PacketKind::KeyFrame, 10, 16)).unwrap();
        let window = ring.inspect();
        assert!(!window.pending_configuration);
        assert_eq!(window.packet_count, 2);
        // The configuration that waits is the newest one.
        assert_eq!(ring.retained[0].kind, PacketKind::Config);
        assert_eq!(ring.retained[0].pts_ms, 5);
    }

    #[test]
    fn the_window_drops_what_is_older_than_its_span() {
        let mut ring = buffer(CaptureMode::Basic, 1_000, 1 << 20);
        for (pts, size) in [(0, 10), (100, 10), (5_000, 10), (5_100, 10)] {
            ring.push(packet(PacketKind::DeltaFrame, pts, size))
                .unwrap();
        }
        // The anchor is 5100; the window keeps 4100 and newer. The headless
        // lead-in at 0 and 100 is dropped, and the live region begins with a
        // difference whose key frame is gone, so the ring keeps from the
        // first live packet.
        let window = ring.inspect();
        assert_eq!(window.packet_count, 2);
        assert_eq!(window.oldest_pts_ms, Some(5_000));
    }

    #[test]
    fn the_window_keeps_the_key_frame_that_governs_a_live_difference() {
        let mut ring = buffer(CaptureMode::Basic, 1_000, 1 << 20);
        ring.push(packet(PacketKind::KeyFrame, 0, 10)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 100, 10)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 1_200, 10)).unwrap();
        // The anchor is 1200; the key frame at 0 is older than the window,
        // but it governs the live difference at 1200, so the ring keeps it
        // and the difference between it and the live region.
        let window = ring.inspect();
        assert_eq!(window.packet_count, 3);
        assert_eq!(window.oldest_pts_ms, Some(0));
        assert!(window.starts_at_keyframe);
        assert_eq!(ring.retained[0].kind, PacketKind::KeyFrame);
    }

    #[test]
    fn a_packet_exactly_one_window_old_is_kept() {
        let mut ring = buffer(CaptureMode::Basic, 1_000, 1 << 20);
        // Two headless differences: the first is exactly one window old when
        // the second arrives, and the inclusive window keeps it.
        ring.push(packet(PacketKind::DeltaFrame, 0, 10)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 1_000, 10)).unwrap();
        assert_eq!(ring.packet_count(), 2);
        assert_eq!(ring.inspect().oldest_pts_ms, Some(0));
    }

    #[test]
    fn the_window_is_anchored_on_the_newest_timestamp_seen() {
        let mut ring = buffer(CaptureMode::Basic, 2_000, 1 << 20);
        ring.push(packet(PacketKind::KeyFrame, 5_000, 10)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 5_033, 10)).unwrap();
        // A late audio block from before the window: the anchor stays at
        // 5033 and the block is outside the window the moment it arrives.
        ring.push(packet(PacketKind::Audio, 1_000, 10)).unwrap();
        let window = ring.inspect();
        assert_eq!(window.packet_count, 2);
        assert_eq!(window.newest_pts_ms, Some(5_033));
        assert_eq!(ring.newest_pts_ms(), 5_033);
    }

    #[test]
    fn the_byte_budget_keeps_the_newest_group_that_fits() {
        let p100 = charge(100);
        let mut ring = buffer(CaptureMode::Basic, 1_000_000, p100 * 2 + 50);
        ring.push(packet(PacketKind::KeyFrame, 0, 100)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 33, 100)).unwrap();
        assert_eq!(ring.resident_bytes(), p100 * 2);
        // The key frame at 1000 pushes the ring over the budget: the ring
        // truncates to the newest group, which is the key frame itself.
        ring.push(packet(PacketKind::KeyFrame, 1_000, 100)).unwrap();
        assert_eq!(ring.resident_bytes(), p100);
        assert_eq!(ring.retained[0].kind, PacketKind::KeyFrame);
        assert_eq!(ring.retained[0].pts_ms, 1_000);
        ring.push(packet(PacketKind::DeltaFrame, 1_033, 100)).unwrap();
        let window = ring.inspect();
        assert_eq!(window.packet_count, 2);
        assert_eq!(window.resident_bytes, p100 * 2);
        assert!(window.resident_bytes <= window.budget_bytes);
        assert!(window.starts_at_keyframe);
    }

    #[test]
    fn the_byte_budget_drops_a_group_it_cannot_hold() {
        let p100 = charge(100);
        let mut ring = buffer(CaptureMode::Basic, 1_000_000, p100 + 50);
        ring.push(packet(PacketKind::KeyFrame, 0, 100)).unwrap();
        // The difference pushes the ring past the budget.
        // No group-aligned suffix fits, so the ring drops from the front and
        // repairs the head: the difference is headless and goes too.
        ring.push(packet(PacketKind::DeltaFrame, 33, 100)).unwrap();
        assert!(ring.is_empty());
        assert_eq!(ring.resident_bytes(), 0);
        // The next key frame starts a fresh group the budget can hold.
        ring.push(packet(PacketKind::KeyFrame, 1_000, 100)).unwrap();
        assert_eq!(ring.packet_count(), 1);
    }

    #[test]
    fn the_byte_budget_keeps_the_configuration_with_its_key_frame() {
        // An old group, then a configuration and a key frame that push the
        // ring over the budget. The configuration fits together with the
        // newest key frame, so the trim keeps that suffix and drops only the
        // old group: the configuration is not orphaned.
        let p30 = charge(30);
        let p10 = charge(10);
        let p20 = charge(20);
        // Budget holds two 30-byte packets plus the pending 10-byte config,
        // or [Config(10), KeyFrame(20)], but not all four packets together.
        let budget = p30 * 2 + p10;
        let mut ring = buffer(CaptureMode::Basic, 1_000_000, budget);
        ring.push(packet(PacketKind::KeyFrame, 0, 30)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 33, 30)).unwrap();
        assert_eq!(ring.resident_bytes(), p30 * 2);
        ring.push(packet(PacketKind::Config, 100, 10)).unwrap();
        assert_eq!(ring.resident_bytes(), p30 * 2 + p10);
        ring.push(packet(PacketKind::KeyFrame, 100, 20)).unwrap();
        // The suffix [Config(10), KeyFrame(20)] fits, so it is kept.
        let window = ring.inspect();
        assert_eq!(window.resident_bytes, p10 + p20);
        assert_eq!(window.packet_count, 2);
        assert_eq!(ring.retained[0].kind, PacketKind::Config);
        assert_eq!(ring.retained[0].pts_ms, 100);
    }

    #[test]
    fn a_flush_ending_before_every_packet_hands_over_nothing() {
        let mut ring = buffer(CaptureMode::Basic, 60_000, 1 << 20);
        ring.push(packet(PacketKind::KeyFrame, 5_000, 10)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 5_033, 10)).unwrap();
        // The flush ends at 1_000, before every packet, and no key frame
        // exists at or before the requested start, so the clip is empty and
        // the ring is untouched.
        let clip = ring.flush(1_000, 500).unwrap();
        assert_eq!(clip.packet_count, 0);
        assert_eq!(clip.duration_ms, 0);
        assert_eq!(ring.packet_count(), 2);
        assert_eq!(ring.resident_bytes(), charge(10) * 2);
    }

    #[test]
    fn a_full_flush_leaves_the_pending_configuration() {
        let mut ring = buffer(CaptureMode::Basic, 60_000, 1 << 20);
        ring.push(packet(PacketKind::Config, 0, 8)).unwrap();
        ring.push(packet(PacketKind::KeyFrame, 0, 16)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 33, 16)).unwrap();
        // A new configuration waits for the next key frame.
        ring.push(packet(PacketKind::Config, 1_000, 8)).unwrap();
        let clip = ring.flush_all();
        assert_eq!(clip.packet_count, 3);
        // The waiting configuration belongs to the next key frame, not to
        // this clip, so it stays.
        assert!(ring.inspect().pending_configuration);
        assert!(ring.is_empty());
    }

    #[test]
    fn an_audio_only_buffer_flushes_as_audio() {
        let mut ring = buffer(CaptureMode::Basic, 60_000, 1 << 20);
        ring.push(packet(PacketKind::Audio, 0, 64)).unwrap();
        ring.push(packet(PacketKind::Audio, 33, 64)).unwrap();
        let clip = ring.flush(33, 1_000).unwrap();
        assert_eq!(clip.packet_count, 2);
        assert_eq!(clip.video_packet_count, 0);
        assert_eq!(clip.audio_packet_count, 2);
        assert!(clip.starts_at_keyframe);
        assert!(!clip.front_trimmed);
        assert!(ring.is_empty());
    }

    #[test]
    fn a_clip_covers_at_least_the_requested_window() {
        let mut ring = buffer(CaptureMode::Basic, 60_000, 1 << 20);
        ring.push(packet(PacketKind::KeyFrame, 0, 10)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 100, 10)).unwrap();
        ring.push(packet(PacketKind::KeyFrame, 2_000, 10)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 2_100, 10)).unwrap();
        ring.push(packet(PacketKind::KeyFrame, 4_000, 10)).unwrap();
        // The requested window is [1100, 4100]; the newest key frame at or
        // before 1100 is the key frame at 0, so the clip reaches back to 0
        // and covers more than the window.
        let clip = ring.flush(4_100, 3_000).unwrap();
        assert_eq!(clip.requested_start_ms, 1_100);
        assert_eq!(clip.start_ms, 0);
        assert_eq!(clip.extended_by_ms, 1_100);
        assert!(!clip.front_trimmed);
        assert!(clip.starts_at_keyframe);
        assert!(clip.duration_ms >= 3_000);
        assert_eq!(clip.packet_count, 5);
        assert!(ring.is_empty());
    }

    #[test]
    fn a_flush_with_no_key_frame_at_the_window_start_trims_its_front() {
        let mut ring = buffer(CaptureMode::Basic, 60_000, 1 << 20);
        ring.push(packet(PacketKind::DeltaFrame, 0, 10)).unwrap();
        ring.push(packet(PacketKind::KeyFrame, 1_000, 10)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 1_100, 10)).unwrap();
        // The requested window is [600, 1100]; no key frame exists at or
        // before 600, so the clip starts at the first key frame and the
        // front is trimmed. The headless difference at 0 stays in the ring.
        let clip = ring.flush(1_100, 500).unwrap();
        assert_eq!(clip.requested_start_ms, 600);
        assert_eq!(clip.start_ms, 1_000);
        assert!(clip.front_trimmed);
        assert_eq!(clip.extended_by_ms, 0);
        assert!(clip.starts_at_keyframe);
        assert_eq!(clip.packet_count, 2);
        assert_eq!(ring.packet_count(), 1);
        assert_eq!(ring.retained[0].kind, PacketKind::DeltaFrame);
    }

    #[test]
    fn the_configuration_packet_travels_with_its_key_frame_into_the_clip() {
        let mut ring = buffer(CaptureMode::Basic, 60_000, 1 << 20);
        ring.push(packet(PacketKind::Config, 0, 8)).unwrap();
        ring.push(packet(PacketKind::KeyFrame, 0, 16)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 100, 16)).unwrap();
        let clip = ring.flush(100, 1_000).unwrap();
        assert_eq!(clip.packet_count, 3);
        assert_eq!(clip.video_packet_count, 2);
        assert!(clip.starts_at_keyframe);
        // The clip starts with the configuration packet.
        assert_eq!(clip.packets.first().unwrap().kind, PacketKind::Config);
        assert!(ring.is_empty());
    }

    #[test]
    fn audio_older_than_the_clip_video_start_is_left_out() {
        let mut ring = buffer(CaptureMode::Basic, 60_000, 1 << 20);
        ring.push(packet(PacketKind::KeyFrame, 1_000, 10)).unwrap();
        ring.push(packet(PacketKind::Audio, 950, 10)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 1_033, 10)).unwrap();
        ring.push(packet(PacketKind::Audio, 1_066, 10)).unwrap();
        let clip = ring.flush(1_066, 5_000).unwrap();
        // The clip starts at the key frame at 1000; the audio block at 950
        // belongs to earlier picture and is left out, the one at 1066 stays.
        assert_eq!(clip.audio_packet_count, 1);
        assert_eq!(clip.packets[0].kind, PacketKind::KeyFrame);
        assert!(clip
            .packets
            .iter()
            .any(|p| p.kind == PacketKind::Audio && p.pts_ms == 1_066));
        assert!(!clip
            .packets
            .iter()
            .any(|p| p.kind == PacketKind::Audio && p.pts_ms == 950));
        // The left-out block stays in the ring.
        assert_eq!(ring.packet_count(), 1);
        assert_eq!(ring.retained[0].kind, PacketKind::Audio);
        assert_eq!(ring.retained[0].pts_ms, 950);
    }

    #[test]
    fn packets_newer_than_the_flush_end_stay_in_the_ring() {
        let mut ring = buffer(CaptureMode::Basic, 60_000, 1 << 20);
        ring.push(packet(PacketKind::KeyFrame, 0, 10)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 100, 10)).unwrap();
        ring.push(packet(PacketKind::KeyFrame, 1_000, 10)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 1_100, 10)).unwrap();
        let clip = ring.flush(1_000, 5_000).unwrap();
        assert_eq!(clip.packet_count, 3);
        assert_eq!(clip.end_ms, 1_000);
        // The difference at 1100 is newer than the flush end and stays.
        assert_eq!(ring.packet_count(), 1);
        assert_eq!(ring.retained[0].pts_ms, 1_100);
    }

    #[test]
    fn a_full_flush_hands_over_everything() {
        let mut ring = buffer(CaptureMode::Basic, 60_000, 1 << 20);
        ring.push(packet(PacketKind::KeyFrame, 0, 10)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 33, 10)).unwrap();
        ring.push(packet(PacketKind::KeyFrame, 66, 10)).unwrap();
        let clip = ring.flush_all();
        assert_eq!(clip.packet_count, 3);
        assert_eq!(clip.start_ms, 0);
        assert_eq!(clip.end_ms, 66);
        assert!(ring.is_empty());
        // A full flush over a ring that began mid-group hands over the
        // headless lead-in and reports it.
        let mut ring = buffer(CaptureMode::Professional, 60_000, 1 << 20);
        ring.push(packet(PacketKind::DeltaFrame, 0, 10)).unwrap();
        ring.push(packet(PacketKind::KeyFrame, 66, 10)).unwrap();
        let clip = ring.flush_all();
        assert_eq!(clip.packet_count, 2);
        assert!(!clip.starts_at_keyframe);
    }

    #[test]
    fn flushing_an_empty_buffer_hands_over_nothing() {
        let mut ring = buffer(CaptureMode::Basic, 60_000, 1 << 20);
        let clip = ring.flush(1_000, 500).unwrap();
        assert_eq!(clip.packet_count, 0);
        assert_eq!(clip.duration_ms, 0);
        assert!(clip.starts_at_keyframe);
        let clip = ring.flush_all();
        assert_eq!(clip.packet_count, 0);
        assert_eq!(clip.start_ms, 0);
        assert_eq!(clip.end_ms, 0);
    }

    #[test]
    fn a_clip_from_a_group_that_started_before_the_buffer_began_reports_it() {
        let mut ring = buffer(CaptureMode::Basic, 60_000, 1 << 20);
        // The feed begins mid-group: two differences, then a key frame.
        ring.push(packet(PacketKind::DeltaFrame, 0, 10)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 33, 10)).unwrap();
        ring.push(packet(PacketKind::KeyFrame, 66, 10)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 99, 10)).unwrap();
        let clip = ring.flush(99, 100).unwrap();
        // The requested window is [0, 99]; no key frame exists at or before
        // 0 except the one at 66, which is after it, so the clip starts at
        // the key frame at 66 and the front is trimmed.
        assert_eq!(clip.start_ms, 66);
        assert!(clip.front_trimmed);
        assert!(clip.starts_at_keyframe);
        assert_eq!(clip.packet_count, 2);
        // The headless lead-in stays in the ring.
        assert_eq!(ring.packet_count(), 2);
    }

    #[test]
    fn both_capture_modes_run_the_same_buffer() {
        let feed = [
            (PacketKind::Config, 0u64, 8usize),
            (PacketKind::KeyFrame, 0, 16),
            (PacketKind::DeltaFrame, 33, 16),
            (PacketKind::Audio, 40, 64),
            (PacketKind::KeyFrame, 1_000, 16),
            (PacketKind::DeltaFrame, 1_033, 16),
        ];
        let mut clips = Vec::new();
        for mode in CaptureMode::all() {
            let mut ring = buffer(mode, 60_000, 1 << 20);
            for (kind, pts, size) in feed {
                ring.push(packet(kind, pts, size)).unwrap();
            }
            clips.push(ring.flush(1_033, 5_000).unwrap());
        }
        assert_eq!(clips[0].packets, clips[1].packets);
        assert_eq!(clips[0].start_ms, clips[1].start_ms);
        assert_eq!(clips[0].end_ms, clips[1].end_ms);
        assert_eq!(clips[0].duration_ms, clips[1].duration_ms);
        assert_eq!(clips[0].byte_count, clips[1].byte_count);
        assert_eq!(clips[0].mode, CaptureMode::Basic);
        assert_eq!(clips[1].mode, CaptureMode::Professional);
    }

    #[test]
    fn inspection_reports_the_buffer_truthfully() {
        let mut ring = buffer(CaptureMode::Professional, 2_000, 1_000);
        assert_eq!(ring.inspect(), ReplayWindow {
            mode: CaptureMode::Professional,
            packet_count: 0,
            resident_bytes: 0,
            budget_bytes: 1_000,
            headroom: 1_000,
            oldest_pts_ms: None,
            newest_pts_ms: None,
            span_ms: None,
            starts_at_keyframe: true,
            pending_configuration: false,
        });
        ring.push(packet(PacketKind::Config, 0, 8)).unwrap();
        assert!(ring.inspect().pending_configuration);
        assert_eq!(ring.inspect().resident_bytes, charge(8));
        ring.push(packet(PacketKind::KeyFrame, 100, 16)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 133, 16)).unwrap();
        // The configuration, the key frame and the difference are all
        // inside the two second window.
        let expected_resident = charge(8) + charge(16) + charge(16);
        let window = ring.inspect();
        assert_eq!(window.packet_count, 3);
        assert_eq!(window.resident_bytes, expected_resident);
        assert_eq!(window.headroom, 1_000 - expected_resident);
        assert_eq!(window.oldest_pts_ms, Some(0));
        assert_eq!(window.newest_pts_ms, Some(133));
        assert_eq!(window.span_ms, Some(133));
        assert!(window.starts_at_keyframe);
    }

    #[test]
    fn clearing_a_buffer_empties_it() {
        let mut ring = buffer(CaptureMode::Basic, 60_000, 1 << 20);
        ring.push(packet(PacketKind::Config, 0, 8)).unwrap();
        ring.push(packet(PacketKind::KeyFrame, 0, 16)).unwrap();
        ring.clear();
        assert!(ring.is_empty());
        assert_eq!(ring.resident_bytes(), 0);
        assert_eq!(ring.newest_pts_ms(), 0);
        assert!(!ring.inspect().pending_configuration);
        // The ring is reusable after a clear.
        ring.push(packet(PacketKind::KeyFrame, 5_000, 16)).unwrap();
        assert_eq!(ring.newest_pts_ms(), 5_000);
    }

    #[test]
    fn a_zero_millisecond_flush_window_is_refused() {
        let mut ring = buffer(CaptureMode::Basic, 60_000, 1 << 20);
        assert_eq!(ring.flush(1_000, 0).unwrap_err(), ReplayError::ZeroWindow);
    }

    #[test]
    fn the_receipt_reports_the_requested_and_the_actual_windows() {
        let mut ring = buffer(CaptureMode::Basic, 60_000, 1 << 20);
        ring.push(packet(PacketKind::KeyFrame, 0, 10)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 500, 10)).unwrap();
        let clip = ring.flush(500, 1_000).unwrap();
        assert_eq!(clip.requested_start_ms, 0);
        assert_eq!(clip.requested_end_ms, 500);
        assert_eq!(clip.start_ms, 0);
        assert_eq!(clip.end_ms, 500);
        assert_eq!(clip.duration_ms, 500);
        assert!(!clip.front_trimmed);
        assert_eq!(clip.extended_by_ms, 0);
    }

    #[test]
    fn reconfigure_preserves_packets_and_enforces_shrunk_window_and_budget() {
        let mut ring = buffer(CaptureMode::Basic, 10_000, 1024);
        ring.push(packet(PacketKind::Config, 0, 8)).unwrap();
        ring.push(packet(PacketKind::KeyFrame, 0, 100)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 500, 100)).unwrap();
        ring.push(packet(PacketKind::Config, 4_000, 8)).unwrap();
        ring.push(packet(PacketKind::KeyFrame, 4_000, 100)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 8_000, 100)).unwrap();
        ring.push(packet(PacketKind::Config, 9_000, 8)).unwrap();

        // Growing retention keeps mode, budget, packets, and pending config.
        let grown = ReplayConfig::new(CaptureMode::Basic, 30_000, 1024).unwrap();
        ring.reconfigure(grown);
        let w = ring.inspect();
        assert_eq!(w.mode, CaptureMode::Basic);
        assert_eq!(w.budget_bytes, 1024);
        assert_eq!(w.packet_count, 6);
        assert!(w.pending_configuration);

        // Shrinking retention immediately drops expired groups.
        let shrunk = ReplayConfig::new(CaptureMode::Basic, 4_000, 1024).unwrap();
        ring.reconfigure(shrunk);
        let w = ring.inspect();
        assert_eq!(w.oldest_pts_ms, Some(4_000));
        assert_eq!(w.packet_count, 3);
        assert!(w.starts_at_keyframe);

        // Shrinking budget immediately enforces resident_bytes <= budget_bytes.
        let tight = ReplayConfig::new(CaptureMode::Basic, 4_000, 120).unwrap();
        ring.reconfigure(tight);
        let w = ring.inspect();
        assert!(w.resident_bytes <= 120);
        assert_eq!(w.budget_bytes, 120);
    }

    #[test]
    fn audio_interleaved_window_trim_preserves_governing_keyframe() {
        let mut ring = buffer(CaptureMode::Basic, 2_000, 1 << 20);
        ring.push(packet(PacketKind::Config, 0, 8)).unwrap();
        ring.push(packet(PacketKind::KeyFrame, 0, 16)).unwrap();
        ring.push(packet(PacketKind::Audio, 1_500, 16)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 1_600, 16)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 3_500, 16)).unwrap();
        // Anchor is 3500; first_live is Audio(1500), followed by DeltaFrame(1600).
        // The governing KeyFrame(0) and Config(0) must remain so the delta frame is not orphaned.
        let w = ring.inspect();
        assert!(w.starts_at_keyframe);
        assert_eq!(w.oldest_pts_ms, Some(0));
    }

    #[test]
    fn multitrack_audio_roundtrips_wire_codes_and_flushes_all_tracks_aligned() {
        for idx in 0..PacketKind::MAX_AUDIO_TRACKS {
            let kind = PacketKind::audio_for_track(idx).expect("valid audio track");
            assert!(kind.is_audio());
            assert_eq!(kind.audio_track_index(), Some(idx));
            assert_eq!(kind.try_audio_track_index(), Ok(Some(idx)));
            assert_eq!(PacketKind::from_code(kind.code().unwrap()), Some(kind));
            assert!(!PacketKind::audio_track_label(idx).is_empty());
        }
        assert_eq!(PacketKind::from_code(0x86), None);
        assert_eq!(PacketKind::from_code(4), None);

        let mut ring = buffer(CaptureMode::Professional, 10_000, 1 << 20);
        ring.push(packet(PacketKind::Config, 0, 16)).unwrap();
        ring.push(packet(PacketKind::KeyFrame, 0, 64)).unwrap();
        // Audio before the second keyframe (t=500) must be excluded when flushing from t=1000..=2000.
        ring.push(packet(PacketKind::Audio, 500, 32)).unwrap();
        ring.push(packet(PacketKind::AudioAux(1), 500, 32)).unwrap();
        ring.push(packet(PacketKind::AudioAux(2), 500, 32)).unwrap();

        ring.push(packet(PacketKind::KeyFrame, 1_000, 64)).unwrap();
        ring.push(packet(PacketKind::Audio, 1_000, 32)).unwrap();
        ring.push(packet(PacketKind::AudioAux(1), 1_000, 32)).unwrap();
        ring.push(packet(PacketKind::AudioAux(2), 1_000, 32)).unwrap();
        ring.push(packet(PacketKind::AudioAux(3), 1_000, 32)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 1_500, 24)).unwrap();
        ring.push(packet(PacketKind::Audio, 1_500, 32)).unwrap();
        ring.push(packet(PacketKind::AudioAux(1), 1_500, 32)).unwrap();

        let clip = ring.flush(1_500, 500).unwrap();
        assert!(clip.starts_at_keyframe);
        assert_eq!(clip.video_packet_count, 2);
        assert_eq!(clip.audio_packet_count, 6);
        assert_eq!(clip.audio_track_indices(), vec![0, 1, 2, 3]);
        assert!(clip.packets.iter().all(|p| !p.kind.is_audio() || p.pts_ms >= 1_000));
    }

    #[test]
    fn invalid_auxiliary_audio_track_ids_return_scoped_error_without_aliasing() {
        for bad in [0u8, PacketKind::MAX_AUDIO_TRACKS, 99, 255] {
            let kind = PacketKind::AudioAux(bad);
            assert_eq!(
                kind.validate(),
                Err(ReplayError::InvalidAudioTrack {
                    track: bad,
                    max_track: PacketKind::MAX_AUDIO_TRACKS - 1,
                })
            );
            assert_eq!(kind.audio_track_index(), None);
            assert_eq!(
                kind.try_audio_track_index(),
                Err(ReplayError::InvalidAudioTrack {
                    track: bad,
                    max_track: PacketKind::MAX_AUDIO_TRACKS - 1,
                })
            );
            assert_eq!(
                kind.code(),
                Err(ReplayError::InvalidAudioTrack {
                    track: bad,
                    max_track: PacketKind::MAX_AUDIO_TRACKS - 1,
                })
            );
        }
        for bad_idx in [PacketKind::MAX_AUDIO_TRACKS, 7, 255] {
            assert_eq!(
                PacketKind::audio_for_track(bad_idx),
                Err(ReplayError::InvalidAudioTrack {
                    track: bad_idx,
                    max_track: PacketKind::MAX_AUDIO_TRACKS - 1,
                })
            );
            assert_eq!(
                PacketKind::try_audio_track_label(bad_idx),
                Err(ReplayError::InvalidAudioTrack {
                    track: bad_idx,
                    max_track: PacketKind::MAX_AUDIO_TRACKS - 1,
                })
            );
        }

        // Pushing an invalid auxiliary track fails with a scoped error and
        // leaves existing valid tracks untouched.
        let mut ring = buffer(CaptureMode::Professional, 60_000, 1 << 20);
        ring.push(packet(PacketKind::KeyFrame, 0, 32)).unwrap();
        ring.push(packet(PacketKind::AudioAux(1), 10, 16)).unwrap();
        let before_count = ring.packet_count();
        let before_bytes = ring.resident_bytes();
        for bad in [0u8, 6, 42] {
            let err = ring
                .push(ReplayPacket {
                    kind: PacketKind::AudioAux(bad),
                    pts_ms: 20,
                    bytes: vec![0xAA; 16],
                })
                .unwrap_err();
            assert_eq!(
                err,
                ReplayError::InvalidAudioTrack {
                    track: bad,
                    max_track: PacketKind::MAX_AUDIO_TRACKS - 1,
                }
            );
        }
        assert_eq!(ring.packet_count(), before_count);
        assert_eq!(ring.resident_bytes(), before_bytes);
    }

    #[test]
    fn zero_byte_packets_and_allocation_overhead_are_charged_without_packet_count_cap() {
        // Zero-byte packets still consume metadata bytes and are bounded by
        // budget_bytes, without any hardcoded packet-count ceiling.
        let meta = PACKET_METADATA_BYTES;
        assert!(meta > 0);
        let budget = meta * 5;
        let mut ring = buffer(CaptureMode::Basic, 60_000, budget);
        for i in 0..20u64 {
            ring.push(ReplayPacket {
                kind: PacketKind::KeyFrame,
                pts_ms: i * 10,
                bytes: Vec::new(),
            })
            .unwrap();
            assert!(
                ring.resident_bytes() <= budget,
                "resident {} exceeded budget {}",
                ring.resident_bytes(),
                budget
            );
        }
        assert!(ring.packet_count() <= 5);
        assert!(ring.resident_bytes() >= meta);

        // An over-allocated Vec<u8> (len 0, capacity 2048) is charged its real
        // heap allocation + overhead and refused when it exceeds the budget.
        let mut tight = buffer(CaptureMode::Basic, 60_000, 512);
        let bloated = ReplayPacket {
            kind: PacketKind::KeyFrame,
            pts_ms: 0,
            bytes: Vec::with_capacity(2048),
        };
        assert!(bloated.resident_bytes() >= 2048 + PACKET_METADATA_BYTES);
        assert!(matches!(
            tight.push(bloated),
            Err(ReplayError::PacketOverBudget { .. })
        ));
        assert!(tight.is_empty());

        // Under a YOLO / uncapped budget (u64::MAX), large numbers of packets
        // are admitted with no artificial packet-count cap.
        let mut yolo = buffer(CaptureMode::Basic, 60_000, u64::MAX);
        for i in 0..10_000u64 {
            yolo.push(ReplayPacket {
                kind: PacketKind::KeyFrame,
                pts_ms: i,
                bytes: Vec::new(),
            })
            .unwrap();
        }
        assert_eq!(yolo.packet_count(), 10_000);
        assert_eq!(yolo.resident_bytes(), 10_000 * meta);
    }

    #[test]
    fn pending_config_is_accounted_and_preserved_across_reconfigure_and_flush() {
        let p_cfg = charge(64);
        let p_kf = charge(64);
        let budget = p_cfg + p_kf;
        let mut ring = buffer(CaptureMode::Basic, 10_000, budget);

        ring.push(packet(PacketKind::Config, 0, 64)).unwrap();
        assert!(ring.inspect().pending_configuration);
        assert_eq!(ring.resident_bytes(), p_cfg);

        // A pending config that pushes retained + pending over budget trims
        // retained packets to honor budget_bytes while preserving pending_config.
        ring.push(packet(PacketKind::KeyFrame, 100, 64)).unwrap();
        assert!(!ring.inspect().pending_configuration);
        assert_eq!(ring.resident_bytes(), p_cfg + p_kf);
        ring.push(packet(PacketKind::Config, 200, 64)).unwrap();
        assert!(ring.inspect().pending_configuration);
        assert!(ring.resident_bytes() <= budget);

        // Reconfigure (retention change & budget shrink that still fits pending_config)
        // preserves pending_config and keeps resident_bytes exact.
        let still_fits = ReplayConfig::new(CaptureMode::Basic, 5_000, p_cfg).unwrap();
        ring.reconfigure(still_fits);
        assert!(ring.inspect().pending_configuration);
        assert_eq!(ring.resident_bytes(), p_cfg);

        // Reconfigure that shrinks budget below pending_config itself evicts it
        // cleanly so resident_bytes never exceeds budget_bytes.
        let too_small = ReplayConfig::new(CaptureMode::Basic, 5_000, p_cfg - 1).unwrap();
        ring.reconfigure(too_small);
        assert!(!ring.inspect().pending_configuration);
        assert_eq!(ring.resident_bytes(), 0);

        // Flush leaves pending_config in place and keeps its bytes accounted.
        let mut ring2 = buffer(CaptureMode::Basic, 10_000, 1 << 20);
        ring2.push(packet(PacketKind::KeyFrame, 0, 32)).unwrap();
        ring2.push(packet(PacketKind::Config, 500, 24)).unwrap();
        let _ = ring2.flush_all();
        assert!(ring2.is_empty());
        assert!(ring2.inspect().pending_configuration);
        assert_eq!(ring2.resident_bytes(), charge(24));
    }

    #[test]
    fn flush_after_keeps_ring_intact_on_publish_failure_and_removes_on_success() {
        let mut ring = buffer(CaptureMode::Basic, 60_000, 1 << 20);
        ring.push(packet(PacketKind::Config, 0, 16)).unwrap();
        ring.push(packet(PacketKind::KeyFrame, 0, 64)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 33, 32)).unwrap();
        let count_before = ring.packet_count();
        let bytes_before = ring.resident_bytes();

        // Failing publish must leave every packet intact in the ring.
        let err: Result<FlushedClip, String> = ring.flush_after(33, 1_000, |clip| {
            assert_eq!(clip.packet_count, 3);
            Err("simulated disk write error".to_string())
        });
        assert!(err.is_err());
        assert_eq!(ring.packet_count(), count_before);
        assert_eq!(ring.resident_bytes(), bytes_before);

        // Retrying with a succeeding publish delivers all packets and removes them.
        let saved: FlushedClip = ring
            .flush_after::<String, _>(33, 1_000, |clip| {
                assert_eq!(clip.packet_count, 3);
                Ok(())
            })
            .unwrap();
        assert_eq!(saved.packet_count, 3);
        assert!(ring.is_empty());
        assert_eq!(ring.resident_bytes(), 0);
    }

    #[test]
    fn the_module_starts_no_external_program_and_holds_no_unsafe() {
        // The module is one file, so the scan list is the file itself.
        // The test module is cut off first: it names the very needles it
        // looks for, and those names are test text, not product code.
        let source = include_str!("replay_buffer.rs");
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
}
