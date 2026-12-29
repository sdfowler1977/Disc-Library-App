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
    /// Isolated auxiliary audio track block (`1..=u32::MAX`, e.g. Track 1 = Microphone,
    /// Track 2 = VOD Clean, Track 3 = Desktop Audio, Track 4+ = additional isolated
    /// audio tracks) carried alongside Track 0 for multi-track instant replay clips.
    AudioAux(u32),
}

impl PacketKind {
    /// Highest auxiliary track index encoded in the single-byte legacy/compact
    /// wire range (`0x81..=0xFE`). Higher track indices use [`Self::EXTENDED_AUDIO_AUX_CODE`]
    /// followed by a 4-byte little-endian `u32` track index.
    pub const COMPACT_MAX_AUX_TRACK: u32 = 0x7E;

    /// Wire marker byte for auxiliary audio tracks with index > `COMPACT_MAX_AUX_TRACK`.
    pub const EXTENDED_AUDIO_AUX_CODE: u8 = 0xFF;

    /// Whether this packet carries audio samples (primary or auxiliary track).
    pub fn is_audio(self) -> bool {
        matches!(self, PacketKind::Audio | PacketKind::AudioAux(_))
    }

    /// Validate that this packet kind carries a legal track identifier.
    /// Auxiliary audio tracks must be non-zero (`>= 1`); Track 0 is `PacketKind::Audio`.
    pub fn validate(self) -> Result<(), ReplayError> {
        match self {
            PacketKind::AudioAux(0) => Err(ReplayError::InvalidAudioTrack { track: 0 }),
            _ => Ok(()),
        }
    }

    /// Zero-based audio track index (`0` = Program Mix, `1` = Microphone,
    /// `2` = VOD Clean, `3` = Desktop Audio, `4..` = Aux), or `None` for
    /// video/config or an invalid auxiliary track ID (`0`).
    pub fn audio_track_index(self) -> Option<u32> {
        match self {
            PacketKind::Audio => Some(0),
            PacketKind::AudioAux(track) if track >= 1 => Some(track),
            _ => None,
        }
    }

    /// Fallible zero-based audio track index: returns `Ok(None)` for non-audio
    /// packets and a scoped [`ReplayError::InvalidAudioTrack`] for auxiliary
    /// track ID `0` instead of aliasing it onto Track 0.
    pub fn try_audio_track_index(self) -> Result<Option<u32>, ReplayError> {
        match self {
            PacketKind::Audio => Ok(Some(0)),
            PacketKind::AudioAux(track) if track >= 1 => Ok(Some(track)),
            PacketKind::AudioAux(track) => Err(ReplayError::InvalidAudioTrack { track }),
            _ => Ok(None),
        }
    }

    /// Construct the packet kind for any zero-based audio track index (`0..=u32::MAX`).
    pub fn audio_for_track(track_index: u32) -> Result<PacketKind, ReplayError> {
        match track_index {
            0 => Ok(PacketKind::Audio),
            track => Ok(PacketKind::AudioAux(track)),
        }
    }

    /// Human-readable MP4/MKV track label for any zero-based audio track index.
    pub fn try_audio_track_label(
        track_index: u32,
    ) -> Result<std::borrow::Cow<'static, str>, ReplayError> {
        Ok(Self::audio_track_label(track_index))
    }

    /// Human-readable MP4/MKV track label for any zero-based audio track index.
    pub fn audio_track_label(track_index: u32) -> std::borrow::Cow<'static, str> {
        match track_index {
            0 => std::borrow::Cow::Borrowed("Program Mix"),
            1 => std::borrow::Cow::Borrowed("Microphone"),
            2 => std::borrow::Cow::Borrowed("VOD Clean"),
            3 => std::borrow::Cow::Borrowed("Desktop Audio"),
            other => {
                std::borrow::Cow::Owned(format!("Aux Track {}", u64::from(other).saturating_add(1)))
            }
        }
    }

    /// The primary wire byte for this kind.
    /// Primary stream packets use `0..=3`; compact auxiliary multi-track audio
    /// packets (`1..=126`, including legacy `1..=5` at `0x81..=0x85`) use
    /// `0x80 | track_index`; auxiliary tracks `>= 127` use
    /// [`Self::EXTENDED_AUDIO_AUX_CODE`] (`0xFF`) with a 4-byte little-endian
    /// track index written by [`Self::encode_wire`].
    pub fn code(self) -> Result<u8, ReplayError> {
        match self {
            PacketKind::Config => Ok(0),
            PacketKind::KeyFrame => Ok(1),
            PacketKind::DeltaFrame => Ok(2),
            PacketKind::Audio => Ok(3),
            PacketKind::AudioAux(0) => Err(ReplayError::InvalidAudioTrack { track: 0 }),
            PacketKind::AudioAux(track) if track <= Self::COMPACT_MAX_AUX_TRACK => {
                Ok(0x80 | (track as u8))
            }
            PacketKind::AudioAux(_) => Ok(Self::EXTENDED_AUDIO_AUX_CODE),
        }
    }

    /// The kind a single wire byte names, or `None` for bytes outside the
    /// single-byte set (including `0x80` and the extended marker `0xFF`, which
    /// requires [`Self::decode_wire`]).
    pub fn from_code(code: u8) -> Option<PacketKind> {
        Some(match code {
            0 => PacketKind::Config,
            1 => PacketKind::KeyFrame,
            2 => PacketKind::DeltaFrame,
            3 => PacketKind::Audio,
            0x81..=0xFE => PacketKind::AudioAux(u32::from(code & 0x7F)),
            _ => return None,
        })
    }

    /// Write the wire representation of this packet kind (1 byte for primary
    /// packets and auxiliary tracks `1..=126`, preserving legacy `DLC1` bytes
    /// `0..=3` and `0x81..=0x85`; 5 bytes `[0xFF, track_le_u32]` for tracks `>= 127`).
    pub fn encode_wire(self, out: &mut impl std::io::Write) -> Result<(), ReplayError> {
        let code = self.code()?;
        out.write_all(&[code])
            .map_err(|_| ReplayError::InvalidAudioTrack { track: 0 })?;
        if let PacketKind::AudioAux(track) = self {
            if track > Self::COMPACT_MAX_AUX_TRACK {
                out.write_all(&track.to_le_bytes())
                    .map_err(|_| ReplayError::InvalidAudioTrack { track })?;
            }
        }
        Ok(())
    }

    /// Decode a wire packet kind starting at `bytes[*offset]`, advancing
    /// `*offset` past the decoded kind bytes. Returns `Ok(kind)` on success,
    /// `Err(None)` on truncation, or `Err(Some(bad_byte))` on an unknown kind.
    pub fn decode_wire(bytes: &[u8], offset: &mut usize) -> Result<PacketKind, Option<u8>> {
        let Some(&code) = bytes.get(*offset) else {
            return Err(None);
        };
        if let Some(kind) = Self::from_code(code) {
            *offset += 1;
            return Ok(kind);
        }
        if code == Self::EXTENDED_AUDIO_AUX_CODE {
            let end = offset.checked_add(5).ok_or(None)?;
            if end > bytes.len() {
                return Err(None);
            }
            let track = u32::from_le_bytes(
                bytes[*offset + 1..end]
                    .try_into()
                    .expect("four bytes for extended track"),
            );
            if track == 0 {
                return Err(Some(code));
            }
            *offset = end;
            return Ok(PacketKind::AudioAux(track));
        }
        Err(Some(code))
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
    /// The Standard mode: automated, professional-grade recording of what plays.
    Standard,
    /// The Professional mode: the scene compositor and its outputs.
    Professional,
}

impl CaptureMode {
    /// The label the product shows for the mode. The Capture tab offers a
    /// Standard and a Professional button, and the label names the button.
    pub fn label(self) -> &'static str {
        match self {
            CaptureMode::Standard => "Standard Mode",
            CaptureMode::Professional => "Professional Mode",
        }
    }

    /// The value a saved configuration carries for the mode.
    pub fn saved_value(self) -> &'static str {
        match self {
            CaptureMode::Standard => "standard",
            CaptureMode::Professional => "professional",
        }
    }

    /// The mode a saved configuration value selects, or None for a value
    /// outside the set. Configurations saved before the mode names were
    /// standardized may carry `basic` (migrating to Standard) or `advanced`
    /// (migrating to Professional); the product writes `standard` or
    /// `professional` from that point on.
    pub fn from_saved_value(value: &str) -> Option<CaptureMode> {
        match value.trim().to_ascii_lowercase().as_str() {
            "standard" | "basic" => Some(CaptureMode::Standard),
            "professional" | "advanced" => Some(CaptureMode::Professional),
            _ => None,
        }
    }

    /// Every mode, in the order the product offers them.
    pub fn all() -> [CaptureMode; 2] {
        [CaptureMode::Standard, CaptureMode::Professional]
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
        ReplayConfig::default_for(CaptureMode::Standard)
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
    /// An auxiliary audio track index was invalid (auxiliary track 0 aliases
    /// primary Track 0).
    InvalidAudioTrack {
        /// The rejected track index.
        track: u32,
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
            ReplayError::InvalidAudioTrack { track } => write!(
                f,
                "auxiliary audio track {track} is invalid (auxiliary tracks must be >= 1; track 0 is PacketKind::Audio)"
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
    /// Recording-only layout. Isolated application stems can contain material
    /// deliberately excluded from streaming and must stay off the network.
    pub recording_labels: Vec<String>,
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
            recording_labels: self.recording_labels.clone(),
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
            recording_labels: Vec::new(),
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

    /// Heap bytes occupied by spare (unused) slots and allocator bookkeeping
    /// in `self.retained`'s backing vector.
    pub fn retained_capacity_overhead_bytes(&self) -> u64 {
        let cap = self.retained.capacity();
        if cap == 0 {
            return 0;
        }
        let spare = cap.saturating_sub(self.retained.len()) as u64;
        spare
            .saturating_mul(PACKET_METADATA_BYTES)
            .saturating_add(PACKET_ALLOCATION_OVERHEAD_BYTES)
    }

    fn recompute_resident(&mut self) {
        let retained_bytes = self
            .retained
            .iter()
            .fold(0u64, |acc, p| acc.saturating_add(p.resident_bytes()));
        self.resident = retained_bytes
            .saturating_add(self.retained_capacity_overhead_bytes())
            .saturating_add(self.pending_config_bytes());
    }

    fn reserve_for_retained(&mut self, additional: usize, incoming_packet_bytes: u64) {
        let needed_len = self.retained.len().saturating_add(additional);
        if needed_len <= self.retained.capacity() {
            return;
        }
        let natural_cap = self
            .retained
            .capacity()
            .saturating_mul(2)
            .max(needed_len)
            .max(4);
        let natural_spare = natural_cap.saturating_sub(needed_len) as u64;
        let natural_vec_overhead = natural_spare
            .saturating_mul(PACKET_METADATA_BYTES)
            .saturating_add(PACKET_ALLOCATION_OVERHEAD_BYTES);
        let current_items = self
            .resident
            .saturating_sub(self.retained_capacity_overhead_bytes());
        let projected_natural = current_items
            .saturating_add(incoming_packet_bytes)
            .saturating_add(natural_vec_overhead);
        if projected_natural > self.config.budget_bytes() {
            self.retained.reserve_exact(additional);
        }
    }

    fn maybe_shrink_retained(&mut self) {
        if self.retained.is_empty() {
            if self.retained.capacity() > 0 {
                self.retained = Vec::new();
            }
            self.recompute_resident();
            return;
        }
        let target = self.retained.len().saturating_mul(2).max(32);
        if self.retained.capacity() > target.saturating_mul(2) {
            self.retained.shrink_to(target);
        }
        self.recompute_resident();
        if self.resident > self.config.budget_bytes()
            && self.retained.capacity() > self.retained.len()
        {
            self.retained.shrink_to_fit();
            self.recompute_resident();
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
        let min_required = if packet.kind == PacketKind::Config {
            charge
        } else {
            charge.saturating_add(PACKET_ALLOCATION_OVERHEAD_BYTES)
        };
        if min_required > self.config.budget_bytes() {
            return Err(ReplayError::PacketOverBudget {
                bytes: min_required,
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
            self.pending_config = Some(packet);
            self.recompute_resident();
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
                self.reserve_for_retained(2, charge);
                self.retained.push(config);
                self.retained.push(packet);
            } else {
                self.reserve_for_retained(1, charge);
                self.retained.push(packet);
            }
        } else {
            self.reserve_for_retained(1, charge);
            self.retained.push(packet);
        }
        self.recompute_resident();
        self.window_trim();
        self.budget_trim();
        Ok(())
    }

    /// Non-destructive read of up to `max_packets` most recent retained audio
    /// packets as `(track_index, pts_ms, pcm_bytes)`.
    #[allow(dead_code)]
    pub fn retained_audio_packets(&self, max_packets: usize) -> Vec<(u32, u64, Vec<u8>)> {
        if max_packets == 0 {
            return Vec::new();
        }
        let mut out: Vec<(u32, u64, Vec<u8>)> = self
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

    /// Compute the exact heap bytes a non-destructive [`Self::snapshot`] for
    /// `(end_ms, window_ms)` will allocate, without copying any packet payload.
    pub fn snapshot_copy_bytes(&self, end_ms: u64, window_ms: u64) -> Result<u64, ReplayError> {
        let plan = self.plan_flush_indices(end_ms, window_ms)?;
        let mut total = 0u64;
        let mut count = 0usize;
        if let Some(cfg_idx) = plan.prepended_config {
            let cfg = &self.retained[cfg_idx];
            total = total.saturating_add(Self::cloned_packet_resident_bytes(cfg));
            count += 1;
        }
        for (i, packet) in self.retained.iter().enumerate() {
            if plan.delivered.get(i).copied().unwrap_or(false) {
                total = total.saturating_add(Self::cloned_packet_resident_bytes(packet));
                count += 1;
            }
        }
        if count > 0 {
            total = total.saturating_add(PACKET_ALLOCATION_OVERHEAD_BYTES);
        }
        Ok(total)
    }

    fn cloned_packet_resident_bytes(packet: &ReplayPacket) -> u64 {
        let payload_len = packet.bytes.len() as u64;
        let alloc_overhead = if payload_len > 0 {
            PACKET_ALLOCATION_OVERHEAD_BYTES
        } else {
            0
        };
        PACKET_METADATA_BYTES
            .saturating_add(payload_len)
            .saturating_add(alloc_overhead)
    }

    /// Build a non-destructive snapshot of the clip covering the window ending
    /// at `end_ms`, without removing any packets from the ring.
    #[allow(dead_code)]
    pub fn snapshot(&self, end_ms: u64, window_ms: u64) -> Result<FlushedClip, ReplayError> {
        let plan = self.plan_flush_indices(end_ms, window_ms)?;
        Ok(self.materialize_snapshot(&plan))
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
        let plan = self.plan_flush_indices(end_ms, window_ms)?;
        let clip = self.materialize_snapshot(&plan);
        publish(&clip)?;
        if !clip.packets.is_empty() {
            self.commit_flush(&plan.delivered);
        }
        Ok(clip)
    }

    fn plan_flush_indices(&self, end_ms: u64, window_ms: u64) -> Result<FlushPlan, ReplayError> {
        if window_ms == 0 {
            return Err(ReplayError::ZeroWindow);
        }
        let target = end_ms.saturating_sub(window_ms);
        if self.retained.is_empty() {
            return Ok(FlushPlan {
                target,
                end_ms,
                prepended_config: None,
                prepended_config_pts_ms: target,
                delivered: Vec::new(),
            });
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
            if let Some(first_key) = self
                .retained
                .iter()
                .position(|p| p.kind == PacketKind::KeyFrame)
            {
                start = Some(first_key);
            } else {
                // No key frame at all: the clip carries whatever is retained.
                aligned = false;
                match self.retained.iter().position(|p| p.pts_ms <= end_ms) {
                    Some(i) => start = Some(i),
                    None => {
                        return Ok(FlushPlan {
                            target,
                            end_ms,
                            prepended_config: None,
                            prepended_config_pts_ms: target,
                            delivered: Vec::new(),
                        });
                    }
                }
            }
        }
        let start_idx = start.unwrap();

        // The configuration packet governing `start_idx` belongs to the clip
        // and travels with it. If it sits directly before `start_idx`, it is
        // included in-place; if it sits before an earlier key frame in the
        // ring, it is carried into the clip without stealing it from the
        // earlier group.
        let mut prepended_config = None;
        let mut prepended_config_pts_ms = target;
        let clip_start = if aligned
            && start_idx > 0
            && self.retained[start_idx - 1].kind == PacketKind::Config
        {
            start_idx - 1
        } else {
            if aligned {
                if let Some(gov_cfg) = self.retained[..start_idx]
                    .iter()
                    .rposition(|p| p.kind == PacketKind::Config)
                {
                    prepended_config = Some(gov_cfg);
                    prepended_config_pts_ms = self.retained[start_idx].pts_ms;
                }
            }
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
        let mut any_delivered = false;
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
            any_delivered = true;
        }
        if !any_delivered {
            prepended_config = None;
        }

        Ok(FlushPlan {
            target,
            end_ms,
            prepended_config,
            prepended_config_pts_ms,
            delivered,
        })
    }

    fn materialize_snapshot(&self, plan: &FlushPlan) -> FlushedClip {
        let delivered_count = plan.delivered.iter().filter(|&&d| d).count();
        if delivered_count == 0 {
            return FlushedClip::empty(self.config.mode, plan.target, plan.end_ms);
        }
        let mut packets =
            Vec::with_capacity(delivered_count + usize::from(plan.prepended_config.is_some()));
        if let Some(cfg_idx) = plan.prepended_config {
            let mut cfg = self.retained[cfg_idx].clone();
            cfg.pts_ms = plan.prepended_config_pts_ms;
            packets.push(cfg);
        }
        for (i, packet) in self.retained.iter().enumerate() {
            if plan.delivered.get(i).copied().unwrap_or(false) {
                packets.push(packet.clone());
            }
        }
        self.receipt(packets, plan.target, plan.end_ms)
    }

    fn commit_flush(&mut self, delivered: &[bool]) {
        // If a remaining key frame loses its governing Config because that
        // Config was delivered with an earlier window, preserve a copy of the
        // governing Config so the remaining packets stay decodable.
        let preserved_cfg = self
            .retained
            .iter()
            .enumerate()
            .find(|(i, p)| {
                !delivered.get(*i).copied().unwrap_or(false) && p.kind == PacketKind::KeyFrame
            })
            .and_then(|(first_kept_kf, kf_pkt)| {
                let has_kept_cfg =
                    self.retained[..first_kept_kf]
                        .iter()
                        .enumerate()
                        .any(|(j, p)| {
                            !delivered.get(j).copied().unwrap_or(false)
                                && p.kind == PacketKind::Config
                        });
                if has_kept_cfg {
                    return None;
                }
                self.retained[..first_kept_kf]
                    .iter()
                    .rposition(|p| p.kind == PacketKind::Config)
                    .map(|cfg_idx| {
                        let mut cfg = self.retained[cfg_idx].clone();
                        cfg.pts_ms = kf_pkt.pts_ms;
                        (first_kept_kf, cfg)
                    })
            });

        let kept_count = self
            .retained
            .len()
            .saturating_sub(delivered.iter().filter(|&&d| d).count())
            + usize::from(preserved_cfg.is_some());
        let mut kept = Vec::with_capacity(kept_count);
        let mut preserved = preserved_cfg;
        for (i, packet) in self.retained.drain(..).enumerate() {
            if let Some((target_idx, _)) = preserved {
                if i == target_idx {
                    if let Some((_, cfg)) = preserved.take() {
                        kept.push(cfg);
                    }
                }
            }
            if !delivered.get(i).copied().unwrap_or(false) {
                kept.push(packet);
            }
        }
        self.retained = kept;
        self.recompute_resident();
        self.budget_trim();
        self.maybe_shrink_retained();
    }

    /// Hand the retained packets over as one clip covering the window that
    /// ends at `end_ms`, and remove the delivered packets from the ring.
    ///
    /// Moves delivered packets directly out of the ring without duplicating
    /// their payload buffers.
    pub fn flush(&mut self, end_ms: u64, window_ms: u64) -> Result<FlushedClip, ReplayError> {
        let plan = self.plan_flush_indices(end_ms, window_ms)?;
        let delivered_count = plan.delivered.iter().filter(|&&d| d).count();
        if delivered_count == 0 {
            return Ok(FlushedClip::empty(
                self.config.mode,
                plan.target,
                plan.end_ms,
            ));
        }
        let prepended = plan.prepended_config.map(|cfg_idx| {
            let mut cfg = self.retained[cfg_idx].clone();
            cfg.pts_ms = plan.prepended_config_pts_ms;
            cfg
        });
        let preserved_for_kept = self
            .retained
            .iter()
            .enumerate()
            .find(|(i, p)| {
                !plan.delivered.get(*i).copied().unwrap_or(false) && p.kind == PacketKind::KeyFrame
            })
            .and_then(|(first_kept_kf, kf_pkt)| {
                let has_kept_cfg =
                    self.retained[..first_kept_kf]
                        .iter()
                        .enumerate()
                        .any(|(j, p)| {
                            !plan.delivered.get(j).copied().unwrap_or(false)
                                && p.kind == PacketKind::Config
                        });
                if has_kept_cfg {
                    return None;
                }
                self.retained[..first_kept_kf]
                    .iter()
                    .rposition(|p| p.kind == PacketKind::Config)
                    .map(|cfg_idx| {
                        let mut cfg = self.retained[cfg_idx].clone();
                        cfg.pts_ms = kf_pkt.pts_ms;
                        (first_kept_kf, cfg)
                    })
            });

        let kept_count = self.retained.len().saturating_sub(delivered_count)
            + usize::from(preserved_for_kept.is_some());
        let mut packets = Vec::with_capacity(delivered_count + usize::from(prepended.is_some()));
        if let Some(cfg) = prepended {
            packets.push(cfg);
        }
        let mut kept = Vec::with_capacity(kept_count);
        let mut preserved = preserved_for_kept;
        for (i, packet) in std::mem::take(&mut self.retained).into_iter().enumerate() {
            if let Some((target_idx, _)) = preserved {
                if i == target_idx {
                    if let Some((_, cfg)) = preserved.take() {
                        kept.push(cfg);
                    }
                }
            }
            if plan.delivered.get(i).copied().unwrap_or(false) {
                packets.push(packet);
            } else {
                kept.push(packet);
            }
        }
        self.retained = kept;
        self.recompute_resident();
        self.budget_trim();
        self.maybe_shrink_retained();
        Ok(self.receipt(packets, plan.target, plan.end_ms))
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
        let target = packets.first().map(|p| p.pts_ms).unwrap_or(0);
        let end = packets.last().map(|p| p.pts_ms).unwrap_or(0);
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
        self.retained = Vec::new();
        self.resident = 0;
        self.anchor = 0;
        self.pending_config = None;
    }

    /// Build the clip receipt from delivered packets. `target` and `end`
    /// are the requested window boundaries.
    fn receipt(&self, packets: Vec<ReplayPacket>, target: u64, end: u64) -> FlushedClip {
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
            self.retained = Vec::new();
            self.recompute_resident();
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
            // Preserve the governing decoder configuration if the surviving
            // window starts with a key frame whose Config lived in an earlier
            // trimmed group.
            let carried_cfg = self.retained[start..]
                .iter()
                .position(|p| p.kind == PacketKind::KeyFrame)
                .and_then(|rel_kf| {
                    let has_local_cfg = self.retained[start..start + rel_kf]
                        .iter()
                        .any(|p| p.kind == PacketKind::Config);
                    if has_local_cfg {
                        return None;
                    }
                    self.retained[..start]
                        .iter()
                        .rposition(|p| p.kind == PacketKind::Config)
                        .map(|cfg_idx| {
                            let mut cfg = self.retained[cfg_idx].clone();
                            cfg.pts_ms = self.retained[start + rel_kf].pts_ms;
                            (rel_kf, cfg)
                        })
                });
            self.retained.drain(..start);
            if let Some((insert_at, cfg)) = carried_cfg {
                self.retained.insert(insert_at, cfg);
            }
            self.maybe_shrink_retained();
        }
    }

    /// Enforce the byte budget.
    ///
    /// Any waiting configuration packet is preserved whenever it fits within
    /// the budget on its own; only if a reconfiguration shrinks the budget
    /// below the pending configuration itself is it dropped. For retained
    /// packets, the ring keeps the newest group (together with its governing
    /// decoder configuration) that fits within the remaining budget, or drops
    /// from the front and repairs the head so no key frame is ever retained
    /// without its decoder configuration.
    fn budget_trim(&mut self) {
        self.recompute_resident();
        if self.resident <= self.config.budget_bytes() {
            return;
        }
        // First reclaim any spare vector capacity before dropping live packets.
        if self.retained.capacity() > self.retained.len() {
            self.retained.shrink_to_fit();
            self.recompute_resident();
            if self.resident <= self.config.budget_bytes() {
                return;
            }
        }
        let pending_bytes = self.pending_config_bytes();
        if pending_bytes > self.config.budget_bytes() {
            self.pending_config = None;
            self.recompute_resident();
            if self.resident <= self.config.budget_bytes() {
                return;
            }
        }
        let retained_budget = self
            .config
            .budget_bytes()
            .saturating_sub(self.pending_config_bytes());
        if let Some((start, carried_cfg_idx)) = self.aligned_suffix_plan(retained_budget) {
            if let Some(cfg_idx) = carried_cfg_idx {
                let mut cfg = self.retained[cfg_idx].clone();
                cfg.pts_ms = self.retained[start].pts_ms;
                self.retained.drain(..start);
                self.retained.insert(0, cfg);
            } else if start > 0 {
                self.retained.drain(..start);
            }
            self.recompute_resident();
            if self.resident > self.config.budget_bytes()
                && self.retained.capacity() > self.retained.len()
            {
                self.retained.shrink_to_fit();
                self.recompute_resident();
            }
            self.maybe_shrink_retained();
            return;
        }
        let had_config = self.retained.iter().any(|p| p.kind == PacketKind::Config);
        while self.resident > self.config.budget_bytes() && !self.retained.is_empty() {
            self.retained.remove(0);
            self.recompute_resident();
            if self.resident > self.config.budget_bytes()
                && self.retained.capacity() > self.retained.len()
            {
                self.retained.shrink_to_fit();
                self.recompute_resident();
            }
        }
        self.repair_head(had_config);
        self.maybe_shrink_retained();
    }

    /// The start of the newest group-aligned suffix that fits `retained_budget`,
    /// together with an optional earlier governing `Config` index when the
    /// key frame's configuration does not sit directly at `last_key - 1`.
    ///
    /// A key frame governed by a decoder configuration is never kept without
    /// that configuration: if the key frame plus its configuration exceeds
    /// `retained_budget`, no group-aligned suffix fits.
    fn aligned_suffix_plan(&self, retained_budget: u64) -> Option<(usize, Option<usize>)> {
        let last_key = self
            .retained
            .iter()
            .rposition(|p| p.kind == PacketKind::KeyFrame)?;
        let tail: u64 = self.retained[last_key..]
            .iter()
            .fold(0u64, |acc, p| acc.saturating_add(p.resident_bytes()));
        let gov_cfg = self.retained[..last_key]
            .iter()
            .rposition(|p| p.kind == PacketKind::Config);
        match gov_cfg {
            Some(cfg_idx) if cfg_idx == last_key - 1 => {
                let config_size = self.retained[cfg_idx].resident_bytes();
                let total = tail
                    .saturating_add(config_size)
                    .saturating_add(PACKET_ALLOCATION_OVERHEAD_BYTES);
                if total <= retained_budget {
                    Some((cfg_idx, None))
                } else {
                    None
                }
            }
            Some(cfg_idx) => {
                let config_size = self.retained[cfg_idx].resident_bytes();
                let total = tail
                    .saturating_add(config_size)
                    .saturating_add(PACKET_ALLOCATION_OVERHEAD_BYTES);
                if total <= retained_budget {
                    Some((last_key, Some(cfg_idx)))
                } else {
                    None
                }
            }
            None => {
                let total = tail.saturating_add(PACKET_ALLOCATION_OVERHEAD_BYTES);
                if total <= retained_budget {
                    Some((last_key, None))
                } else {
                    None
                }
            }
        }
    }

    /// Drop leading packets that cannot start a clip: differences whose key
    /// frame is gone, key frames whose governing decoder configuration was
    /// dropped during budget trimming, orphaned configs with no following key
    /// frame, and audio older than the first key frame the ring holds.
    fn repair_head(&mut self, mut require_config_for_video: bool) {
        loop {
            let Some(first) = self.retained.first() else {
                self.recompute_resident();
                return;
            };
            let keyframe = self
                .retained
                .iter()
                .position(|p| p.kind == PacketKind::KeyFrame);
            let drop_front = match first.kind {
                PacketKind::DeltaFrame => true,
                PacketKind::Config => {
                    if keyframe.is_some() {
                        require_config_for_video = false;
                        false
                    } else {
                        true
                    }
                }
                PacketKind::KeyFrame => require_config_for_video,
                PacketKind::Audio | PacketKind::AudioAux(_) => match keyframe {
                    Some(k) if k > 0 => first.pts_ms < self.retained[k].pts_ms,
                    _ => false,
                },
            };
            if !drop_front {
                self.recompute_resident();
                return;
            }
            self.retained.remove(0);
        }
    }
}

struct FlushPlan {
    target: u64,
    end_ms: u64,
    prepended_config: Option<usize>,
    prepended_config_pts_ms: u64,
    delivered: Vec<bool>,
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
    pub fn audio_track_indices(&self) -> Vec<u32> {
        let mut tracks: Vec<u32> = self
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
            ReplayConfig::new(CaptureMode::Standard, 0, 1024).unwrap_err(),
            ReplayError::ZeroRetention
        );
        assert!(ReplayConfig::new(CaptureMode::Professional, 0, 1024).is_err());
    }

    #[test]
    fn a_zero_byte_budget_is_refused() {
        assert!(ReplayConfig::new(CaptureMode::Standard, 1000, 0).is_err());
        assert!(ReplayConfig::new(CaptureMode::Professional, 1000, 0).is_err());
    }

    #[test]
    fn the_default_settings_carry_a_window_and_a_budget() {
        let config = ReplayConfig::default();
        assert_eq!(config.mode(), CaptureMode::Standard);
        assert!(config.retention_ms() > 0);
        assert!(config.budget_bytes() > 0);
        let professional = ReplayConfig::default_for(CaptureMode::Professional);
        assert_eq!(professional.mode(), CaptureMode::Professional);
        assert_eq!(professional.retention_ms(), config.retention_ms());
        assert_eq!(professional.budget_bytes(), config.budget_bytes());
    }

    #[test]
    fn the_modes_carry_their_labels() {
        assert_eq!(CaptureMode::Standard.label(), "Standard Mode");
        assert_eq!(CaptureMode::Professional.label(), "Professional Mode");
        assert_eq!(
            CaptureMode::all(),
            [CaptureMode::Standard, CaptureMode::Professional]
        );
    }

    #[test]
    fn a_saved_value_migrates_seamlessly() {
        // The value a saved configuration carries for each mode.
        assert_eq!(CaptureMode::Standard.saved_value(), "standard");
        assert_eq!(CaptureMode::Professional.saved_value(), "professional");
        // Every mode resolves from the value it writes.
        for mode in CaptureMode::all() {
            assert_eq!(
                CaptureMode::from_saved_value(mode.saved_value()),
                Some(mode)
            );
        }
        // Retired values migrate cleanly to Standard / Professional.
        assert_eq!(
            CaptureMode::from_saved_value("basic"),
            Some(CaptureMode::Standard)
        );
        assert_eq!(
            CaptureMode::from_saved_value("  Basic  "),
            Some(CaptureMode::Standard)
        );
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
        let exact = charge(100) + PACKET_ALLOCATION_OVERHEAD_BYTES;
        let mut ring = buffer(CaptureMode::Standard, 60_000, exact);
        assert!(ring.push(packet(PacketKind::KeyFrame, 0, 101)).is_err());
        assert!(ring.is_empty());
        assert_eq!(ring.resident_bytes(), 0);
        assert!(ring.push(packet(PacketKind::KeyFrame, 0, 100)).is_ok());
        assert_eq!(ring.packet_count(), 1);
        assert_eq!(ring.resident_bytes(), exact);
    }

    #[test]
    fn a_configuration_packet_waits_for_the_key_frame_it_configures() {
        let mut ring = buffer(CaptureMode::Standard, 60_000, 1024);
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
        let mut ring = buffer(CaptureMode::Standard, 1_000, 1 << 20);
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
        let mut ring = buffer(CaptureMode::Standard, 1_000, 1 << 20);
        ring.push(packet(PacketKind::KeyFrame, 0, 10)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 100, 10)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 1_200, 10))
            .unwrap();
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
        let mut ring = buffer(CaptureMode::Standard, 1_000, 1 << 20);
        // Two headless differences: the first is exactly one window old when
        // the second arrives, and the inclusive window keeps it.
        ring.push(packet(PacketKind::DeltaFrame, 0, 10)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 1_000, 10))
            .unwrap();
        assert_eq!(ring.packet_count(), 2);
        assert_eq!(ring.inspect().oldest_pts_ms, Some(0));
    }

    #[test]
    fn the_window_is_anchored_on_the_newest_timestamp_seen() {
        let mut ring = buffer(CaptureMode::Standard, 2_000, 1 << 20);
        ring.push(packet(PacketKind::KeyFrame, 5_000, 10)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 5_033, 10))
            .unwrap();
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
        let vec_ov = PACKET_ALLOCATION_OVERHEAD_BYTES;
        let mut ring = buffer(CaptureMode::Standard, 1_000_000, p100 * 2 + vec_ov + 10);
        ring.push(packet(PacketKind::KeyFrame, 0, 100)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 33, 100)).unwrap();
        assert_eq!(
            ring.resident_bytes(),
            p100 * 2 + ring.retained_capacity_overhead_bytes()
        );
        // The key frame at 1000 pushes the ring over the budget: the ring
        // truncates to the newest group, which is the key frame itself.
        ring.push(packet(PacketKind::KeyFrame, 1_000, 100)).unwrap();
        assert_eq!(
            ring.resident_bytes(),
            p100 + ring.retained_capacity_overhead_bytes()
        );
        assert!(ring.resident_bytes() <= ring.config().budget_bytes());
        assert_eq!(ring.retained[0].kind, PacketKind::KeyFrame);
        assert_eq!(ring.retained[0].pts_ms, 1_000);
        ring.push(packet(PacketKind::DeltaFrame, 1_033, 100))
            .unwrap();
        let window = ring.inspect();
        assert_eq!(window.packet_count, 2);
        assert_eq!(
            window.resident_bytes,
            p100 * 2 + ring.retained_capacity_overhead_bytes()
        );
        assert!(window.resident_bytes <= window.budget_bytes);
        assert!(window.starts_at_keyframe);
    }

    #[test]
    fn the_byte_budget_drops_a_group_it_cannot_hold() {
        let p100 = charge(100);
        let mut ring = buffer(
            CaptureMode::Standard,
            1_000_000,
            p100 + PACKET_ALLOCATION_OVERHEAD_BYTES + 50,
        );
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
        let vec_ov = PACKET_ALLOCATION_OVERHEAD_BYTES;
        // Budget holds two 30-byte packets plus the pending 10-byte config,
        // or [Config(10), KeyFrame(20)], but not all four packets together.
        let budget = p30 * 2 + p10 + vec_ov;
        let mut ring = buffer(CaptureMode::Standard, 1_000_000, budget);
        ring.push(packet(PacketKind::KeyFrame, 0, 30)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 33, 30)).unwrap();
        assert_eq!(
            ring.resident_bytes(),
            p30 * 2 + ring.retained_capacity_overhead_bytes()
        );
        ring.push(packet(PacketKind::Config, 100, 10)).unwrap();
        assert_eq!(
            ring.resident_bytes(),
            p30 * 2 + p10 + ring.retained_capacity_overhead_bytes()
        );
        ring.push(packet(PacketKind::KeyFrame, 100, 20)).unwrap();
        // The suffix [Config(10), KeyFrame(20)] fits, so it is kept.
        let window = ring.inspect();
        assert_eq!(
            window.resident_bytes,
            p10 + p20 + ring.retained_capacity_overhead_bytes()
        );
        assert!(window.resident_bytes <= budget);
        assert_eq!(window.packet_count, 2);
        assert_eq!(ring.retained[0].kind, PacketKind::Config);
        assert_eq!(ring.retained[0].pts_ms, 100);
    }

    #[test]
    fn a_flush_ending_before_every_packet_hands_over_nothing() {
        let mut ring = buffer(CaptureMode::Standard, 60_000, 1 << 20);
        ring.push(packet(PacketKind::KeyFrame, 5_000, 10)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 5_033, 10))
            .unwrap();
        // The flush ends at 1_000, before every packet, and no key frame
        // exists at or before the requested start, so the clip is empty and
        // the ring is untouched.
        let clip = ring.flush(1_000, 500).unwrap();
        assert_eq!(clip.packet_count, 0);
        assert_eq!(clip.duration_ms, 0);
        assert_eq!(ring.packet_count(), 2);
        assert_eq!(
            ring.resident_bytes(),
            charge(10) * 2 + ring.retained_capacity_overhead_bytes()
        );
    }

    #[test]
    fn a_full_flush_leaves_the_pending_configuration() {
        let mut ring = buffer(CaptureMode::Standard, 60_000, 1 << 20);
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
        let mut ring = buffer(CaptureMode::Standard, 60_000, 1 << 20);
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
        let mut ring = buffer(CaptureMode::Standard, 60_000, 1 << 20);
        ring.push(packet(PacketKind::KeyFrame, 0, 10)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 100, 10)).unwrap();
        ring.push(packet(PacketKind::KeyFrame, 2_000, 10)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 2_100, 10))
            .unwrap();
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
        let mut ring = buffer(CaptureMode::Standard, 60_000, 1 << 20);
        ring.push(packet(PacketKind::DeltaFrame, 0, 10)).unwrap();
        ring.push(packet(PacketKind::KeyFrame, 1_000, 10)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 1_100, 10))
            .unwrap();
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
        let mut ring = buffer(CaptureMode::Standard, 60_000, 1 << 20);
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
        let mut ring = buffer(CaptureMode::Standard, 60_000, 1 << 20);
        ring.push(packet(PacketKind::KeyFrame, 1_000, 10)).unwrap();
        ring.push(packet(PacketKind::Audio, 950, 10)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 1_033, 10))
            .unwrap();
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
        let mut ring = buffer(CaptureMode::Standard, 60_000, 1 << 20);
        ring.push(packet(PacketKind::KeyFrame, 0, 10)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 100, 10)).unwrap();
        ring.push(packet(PacketKind::KeyFrame, 1_000, 10)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 1_100, 10))
            .unwrap();
        let clip = ring.flush(1_000, 5_000).unwrap();
        assert_eq!(clip.packet_count, 3);
        assert_eq!(clip.end_ms, 1_000);
        // The difference at 1100 is newer than the flush end and stays.
        assert_eq!(ring.packet_count(), 1);
        assert_eq!(ring.retained[0].pts_ms, 1_100);
    }

    #[test]
    fn a_full_flush_hands_over_everything() {
        let mut ring = buffer(CaptureMode::Standard, 60_000, 1 << 20);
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
        let mut ring = buffer(CaptureMode::Standard, 60_000, 1 << 20);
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
        let mut ring = buffer(CaptureMode::Standard, 60_000, 1 << 20);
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
        assert_eq!(clips[0].mode, CaptureMode::Standard);
        assert_eq!(clips[1].mode, CaptureMode::Professional);
    }

    #[test]
    fn inspection_reports_the_buffer_truthfully() {
        let mut ring = buffer(CaptureMode::Professional, 2_000, 1_000);
        assert_eq!(
            ring.inspect(),
            ReplayWindow {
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
            }
        );
        ring.push(packet(PacketKind::Config, 0, 8)).unwrap();
        assert!(ring.inspect().pending_configuration);
        assert_eq!(ring.inspect().resident_bytes, charge(8));
        ring.push(packet(PacketKind::KeyFrame, 100, 16)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 133, 16)).unwrap();
        // The configuration, the key frame and the difference are all
        // inside the two second window, plus retained vector capacity overhead.
        let expected_resident =
            charge(8) + charge(16) + charge(16) + ring.retained_capacity_overhead_bytes();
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
        let mut ring = buffer(CaptureMode::Standard, 60_000, 1 << 20);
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
        let mut ring = buffer(CaptureMode::Standard, 60_000, 1 << 20);
        assert_eq!(ring.flush(1_000, 0).unwrap_err(), ReplayError::ZeroWindow);
    }

    #[test]
    fn the_receipt_reports_the_requested_and_the_actual_windows() {
        let mut ring = buffer(CaptureMode::Standard, 60_000, 1 << 20);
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
        let mut ring = buffer(CaptureMode::Standard, 10_000, 1024);
        ring.push(packet(PacketKind::Config, 0, 8)).unwrap();
        ring.push(packet(PacketKind::KeyFrame, 0, 100)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 500, 100)).unwrap();
        ring.push(packet(PacketKind::Config, 4_000, 8)).unwrap();
        ring.push(packet(PacketKind::KeyFrame, 4_000, 100)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 8_000, 100))
            .unwrap();
        ring.push(packet(PacketKind::Config, 9_000, 8)).unwrap();

        // Growing retention keeps mode, budget, packets, and pending config.
        let grown = ReplayConfig::new(CaptureMode::Standard, 30_000, 1024).unwrap();
        ring.reconfigure(grown);
        let w = ring.inspect();
        assert_eq!(w.mode, CaptureMode::Standard);
        assert_eq!(w.budget_bytes, 1024);
        assert_eq!(w.packet_count, 6);
        assert!(w.pending_configuration);

        // Shrinking retention immediately drops expired groups.
        let shrunk = ReplayConfig::new(CaptureMode::Standard, 4_000, 1024).unwrap();
        ring.reconfigure(shrunk);
        let w = ring.inspect();
        assert_eq!(w.oldest_pts_ms, Some(4_000));
        assert_eq!(w.packet_count, 3);
        assert!(w.starts_at_keyframe);

        // Shrinking budget immediately enforces resident_bytes <= budget_bytes.
        let tight = ReplayConfig::new(CaptureMode::Standard, 4_000, 120).unwrap();
        ring.reconfigure(tight);
        let w = ring.inspect();
        assert!(w.resident_bytes <= 120);
        assert_eq!(w.budget_bytes, 120);
    }

    #[test]
    fn audio_interleaved_window_trim_preserves_governing_keyframe() {
        let mut ring = buffer(CaptureMode::Standard, 2_000, 1 << 20);
        ring.push(packet(PacketKind::Config, 0, 8)).unwrap();
        ring.push(packet(PacketKind::KeyFrame, 0, 16)).unwrap();
        ring.push(packet(PacketKind::Audio, 1_500, 16)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 1_600, 16))
            .unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 3_500, 16))
            .unwrap();
        // Anchor is 3500; first_live is Audio(1500), followed by DeltaFrame(1600).
        // The governing KeyFrame(0) and Config(0) must remain so the delta frame is not orphaned.
        let w = ring.inspect();
        assert!(w.starts_at_keyframe);
        assert_eq!(w.oldest_pts_ms, Some(0));
    }

    #[test]
    fn multitrack_audio_roundtrips_wire_codes_and_flushes_all_tracks_aligned() {
        // Legacy tracks 0..=5 preserve single-byte wire codes (3, 0x81..=0x85),
        // compact tracks 6..=126 use single-byte 0x86..=0xFE, and arbitrary
        // higher tracks (127, 256, 1024, u32::MAX) round-trip via extended wire
        // encoding with no fixed MAX_AUDIO_TRACKS cap.
        for idx in [0u32, 1, 2, 3, 4, 5, 6, 12, 126, 127, 256, 1024, u32::MAX] {
            let kind = PacketKind::audio_for_track(idx).expect("valid audio track");
            assert!(kind.is_audio());
            assert_eq!(kind.audio_track_index(), Some(idx));
            assert_eq!(kind.try_audio_track_index(), Ok(Some(idx)));
            assert!(!PacketKind::audio_track_label(idx).is_empty());
            let mut wire = Vec::new();
            kind.encode_wire(&mut wire).expect("encode wire");
            let mut offset = 0usize;
            assert_eq!(PacketKind::decode_wire(&wire, &mut offset), Ok(kind));
            assert_eq!(offset, wire.len());
            if idx <= PacketKind::COMPACT_MAX_AUX_TRACK {
                assert_eq!(wire.len(), 1);
                assert_eq!(PacketKind::from_code(kind.code().unwrap()), Some(kind));
            } else {
                assert_eq!(wire.len(), 5);
                assert_eq!(wire[0], PacketKind::EXTENDED_AUDIO_AUX_CODE);
            }
        }
        assert_eq!(PacketKind::from_code(0x80), None);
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
        ring.push(packet(PacketKind::AudioAux(1), 1_000, 32))
            .unwrap();
        ring.push(packet(PacketKind::AudioAux(2), 1_000, 32))
            .unwrap();
        ring.push(packet(PacketKind::AudioAux(3), 1_000, 32))
            .unwrap();
        ring.push(packet(PacketKind::AudioAux(6), 1_000, 32))
            .unwrap();
        ring.push(packet(PacketKind::AudioAux(130), 1_000, 32))
            .unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 1_500, 24))
            .unwrap();
        ring.push(packet(PacketKind::Audio, 1_500, 32)).unwrap();
        ring.push(packet(PacketKind::AudioAux(1), 1_500, 32))
            .unwrap();

        let clip = ring.flush(1_500, 500).unwrap();
        assert!(clip.starts_at_keyframe);
        assert_eq!(clip.video_packet_count, 2);
        assert_eq!(clip.audio_packet_count, 8);
        assert_eq!(clip.audio_track_indices(), vec![0, 1, 2, 3, 6, 130]);
        assert!(clip.packets.iter().any(|p| p.kind == PacketKind::Config));
        assert!(clip
            .packets
            .iter()
            .all(|p| !p.kind.is_audio() || p.pts_ms >= 1_000));
    }

    #[test]
    fn invalid_auxiliary_audio_track_zero_returns_scoped_error_without_aliasing() {
        let kind = PacketKind::AudioAux(0);
        assert_eq!(
            kind.validate(),
            Err(ReplayError::InvalidAudioTrack { track: 0 })
        );
        assert_eq!(kind.audio_track_index(), None);
        assert_eq!(
            kind.try_audio_track_index(),
            Err(ReplayError::InvalidAudioTrack { track: 0 })
        );
        assert_eq!(
            kind.code(),
            Err(ReplayError::InvalidAudioTrack { track: 0 })
        );

        // Pushing AudioAux(0) fails with a scoped error and leaves valid tracks untouched.
        let mut ring = buffer(CaptureMode::Professional, 60_000, 1 << 20);
        ring.push(packet(PacketKind::KeyFrame, 0, 32)).unwrap();
        ring.push(packet(PacketKind::AudioAux(1), 10, 16)).unwrap();
        let before_count = ring.packet_count();
        let before_bytes = ring.resident_bytes();
        let err = ring
            .push(ReplayPacket {
                kind: PacketKind::AudioAux(0),
                pts_ms: 20,
                bytes: vec![0xAA; 16],
            })
            .unwrap_err();
        assert_eq!(err, ReplayError::InvalidAudioTrack { track: 0 });
        assert_eq!(ring.packet_count(), before_count);
        assert_eq!(ring.resident_bytes(), before_bytes);
    }

    #[test]
    fn zero_byte_packets_and_allocation_overhead_are_charged_without_packet_count_cap() {
        // Zero-byte packets and retained vector capacity overhead are bounded
        // by budget_bytes without any hardcoded packet-count ceiling.
        let meta = PACKET_METADATA_BYTES;
        assert!(meta > 0);
        let budget = meta * 5 + PACKET_ALLOCATION_OVERHEAD_BYTES;
        let mut ring = buffer(CaptureMode::Standard, 60_000, budget);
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
        let mut tight = buffer(CaptureMode::Standard, 60_000, 512);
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
        // are admitted with no artificial packet-count cap, and resident_bytes
        // truthfully includes the backing vector's full allocated capacity.
        let mut yolo = buffer(CaptureMode::Standard, 60_000, u64::MAX);
        for i in 0..10_000u64 {
            yolo.push(ReplayPacket {
                kind: PacketKind::KeyFrame,
                pts_ms: i,
                bytes: Vec::new(),
            })
            .unwrap();
        }
        assert_eq!(yolo.packet_count(), 10_000);
        assert_eq!(
            yolo.resident_bytes(),
            10_000 * meta + yolo.retained_capacity_overhead_bytes()
        );
        assert!(
            yolo.resident_bytes()
                >= (yolo.retained.capacity() as u64) * meta + PACKET_ALLOCATION_OVERHEAD_BYTES
        );
    }

    #[test]
    fn pending_config_is_accounted_and_preserved_across_reconfigure_and_flush() {
        let p_cfg = charge(64);
        let p_kf = charge(64);
        let budget = p_cfg + p_kf + PACKET_ALLOCATION_OVERHEAD_BYTES;
        let mut ring = buffer(CaptureMode::Standard, 10_000, budget);

        ring.push(packet(PacketKind::Config, 0, 64)).unwrap();
        assert!(ring.inspect().pending_configuration);
        assert_eq!(ring.resident_bytes(), p_cfg);

        // A pending config that pushes retained + pending over budget trims
        // retained packets to honor budget_bytes while preserving pending_config.
        ring.push(packet(PacketKind::KeyFrame, 100, 64)).unwrap();
        assert!(!ring.inspect().pending_configuration);
        assert_eq!(
            ring.resident_bytes(),
            p_cfg + p_kf + ring.retained_capacity_overhead_bytes()
        );
        ring.push(packet(PacketKind::Config, 200, 64)).unwrap();
        assert!(ring.inspect().pending_configuration);
        assert!(ring.resident_bytes() <= budget);

        // Reconfigure (retention change & budget shrink that still fits pending_config)
        // preserves pending_config and keeps resident_bytes exact.
        let still_fits = ReplayConfig::new(CaptureMode::Standard, 5_000, p_cfg).unwrap();
        ring.reconfigure(still_fits);
        assert!(ring.inspect().pending_configuration);
        assert_eq!(ring.resident_bytes(), p_cfg);

        // Reconfigure that shrinks budget below pending_config itself evicts it
        // cleanly so resident_bytes never exceeds budget_bytes.
        let too_small = ReplayConfig::new(CaptureMode::Standard, 5_000, p_cfg - 1).unwrap();
        ring.reconfigure(too_small);
        assert!(!ring.inspect().pending_configuration);
        assert_eq!(ring.resident_bytes(), 0);

        // Flush leaves pending_config in place and keeps its bytes accounted.
        let mut ring2 = buffer(CaptureMode::Standard, 10_000, 1 << 20);
        ring2.push(packet(PacketKind::KeyFrame, 0, 32)).unwrap();
        ring2.push(packet(PacketKind::Config, 500, 24)).unwrap();
        let _ = ring2.flush_all();
        assert!(ring2.is_empty());
        assert!(ring2.inspect().pending_configuration);
        assert_eq!(ring2.resident_bytes(), charge(24));
    }

    #[test]
    fn budget_trim_never_retains_a_keyframe_without_its_decoder_config() {
        // Case 1: Config arrives once at t=0, followed by two keyframes at t=0
        // and t=1000. When budget trimming evicts the first group, the second
        // keyframe MUST keep the governing Config rather than becoming config-less.
        let p_cfg = charge(16);
        let p_kf = charge(64);
        let p_delta = charge(48);
        let vec_ov = PACKET_ALLOCATION_OVERHEAD_BYTES;
        let budget = p_cfg + p_kf + p_delta + vec_ov + 16;
        let mut ring = buffer(CaptureMode::Professional, 60_000, budget);
        ring.push(packet(PacketKind::Config, 0, 16)).unwrap();
        ring.push(packet(PacketKind::KeyFrame, 0, 64)).unwrap();
        ring.push(packet(PacketKind::DeltaFrame, 33, 48)).unwrap();
        // Pushing a second keyframe exceeds budget -> trims first group,
        // carrying Config(0) forward to govern KeyFrame(1000).
        ring.push(packet(PacketKind::KeyFrame, 1_000, 64)).unwrap();
        assert!(ring.resident_bytes() <= budget);
        assert_eq!(ring.retained.len(), 2);
        assert_eq!(ring.retained[0].kind, PacketKind::Config);
        assert_eq!(ring.retained[0].pts_ms, 1_000);
        assert_eq!(ring.retained[1].kind, PacketKind::KeyFrame);
        assert_eq!(ring.retained[1].pts_ms, 1_000);

        // Case 2: If budget shrinks so KeyFrame fits alone but Config + KeyFrame
        // does not, budget_trim MUST NOT drop Config while keeping the KeyFrame.
        let tight_no_cfg = p_kf + vec_ov;
        assert!(tight_no_cfg < p_cfg + p_kf + vec_ov);
        ring.reconfigure(
            ReplayConfig::new(CaptureMode::Professional, 60_000, tight_no_cfg).unwrap(),
        );
        assert!(ring.resident_bytes() <= tight_no_cfg);
        assert!(
            !ring.retained.iter().any(|p| p.kind == PacketKind::KeyFrame)
                || ring.retained.iter().any(|p| p.kind == PacketKind::Config),
            "budget trim must never retain a keyframe without its decoder config"
        );
        assert!(ring.is_empty());

        // Case 3: Partial flush starting at a later keyframe whose Config arrived
        // with an earlier keyframe carries the Config into the flushed clip AND
        // leaves the earlier group intact.
        let mut multi = buffer(CaptureMode::Professional, 60_000, 1 << 20);
        multi.push(packet(PacketKind::Config, 0, 16)).unwrap();
        multi.push(packet(PacketKind::KeyFrame, 0, 64)).unwrap();
        multi.push(packet(PacketKind::DeltaFrame, 33, 24)).unwrap();
        multi.push(packet(PacketKind::KeyFrame, 2_000, 64)).unwrap();
        multi
            .push(packet(PacketKind::DeltaFrame, 2_500, 24))
            .unwrap();
        let snap_bytes = multi.snapshot_copy_bytes(2_500, 400).unwrap();
        assert!(snap_bytes > 0);
        let clip = multi.snapshot(2_500, 400).unwrap();
        assert!(clip.starts_at_keyframe);
        assert_eq!(clip.packets[0].kind, PacketKind::Config);
        assert_eq!(clip.packets[0].pts_ms, 2_000);
        assert_eq!(clip.packets[1].kind, PacketKind::KeyFrame);
        assert_eq!(clip.packets[1].pts_ms, 2_000);
    }

    #[test]
    fn retained_vector_capacity_is_accounted_and_reclaimed_on_clear_and_trim() {
        let mut ring = buffer(CaptureMode::Standard, 60_000, 1 << 20);
        for i in 0..500u64 {
            ring.push(packet(PacketKind::KeyFrame, i * 10, 8)).unwrap();
        }
        let cap_before = ring.retained.capacity();
        assert!(cap_before >= 500);
        let expected = ring
            .retained
            .iter()
            .map(ReplayPacket::resident_bytes)
            .sum::<u64>()
            + ring.retained_capacity_overhead_bytes();
        assert_eq!(ring.resident_bytes(), expected);

        // Window trim shrinks excessive vector capacity and updates resident_bytes.
        ring.reconfigure(ReplayConfig::new(CaptureMode::Standard, 50, 1 << 20).unwrap());
        assert!(ring.retained.capacity() < cap_before);
        let after_expected = ring
            .retained
            .iter()
            .map(ReplayPacket::resident_bytes)
            .sum::<u64>()
            + ring.retained_capacity_overhead_bytes();
        assert_eq!(ring.resident_bytes(), after_expected);

        // Clear releases the backing vector allocation completely.
        ring.clear();
        assert_eq!(ring.retained.capacity(), 0);
        assert_eq!(ring.resident_bytes(), 0);
    }

    #[test]
    fn flush_after_keeps_ring_intact_on_publish_failure_and_removes_on_success() {
        let mut ring = buffer(CaptureMode::Standard, 60_000, 1 << 20);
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
