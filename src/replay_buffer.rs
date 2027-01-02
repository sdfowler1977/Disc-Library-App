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
    pub fn try_audio_track_label(track_index: u32) -> Result<std::borrow::Cow<'static, str>, ReplayError> {
        Ok(Self::audio_track_label(track_index))
    }

    /// Human-readable MP4/MKV track label for any zero-based audio track index.
    pub fn audio_track_label(track_index: u32) -> std::borrow::Cow<'static, str> {
        match track_index {
            0 => std::borrow::Cow::Borrowed("Program Mix"),
            1 => std::borrow::Cow::Borrowed("Microphone"),
            2 => std::borrow::Cow::Borrowed("VOD Clean"),
            3 => std::borrow::Cow::Borrowed("Desktop Audio"),
            other => std::borrow::Cow::Owned(format!(
                "Aux Track {}",
                u64::from(other).saturating_add(1)
            )),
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
        if self.resident > self.config.budget_bytes() && self.retained.capacity() > self.retained.len()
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

    fn plan_flush_indices(
        &self,
        end_ms: u64,
        window_ms: u64,
    ) -> Result<FlushPlan, ReplayError> {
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
        let mut packets = Vec::with_capacity(
            delivered_count + usize::from(plan.prepended_config.is_some()),
        );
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
            .find(|(i, p)| !delivered.get(*i).copied().unwrap_or(false) && p.kind == PacketKind::KeyFrame)
            .and_then(|(first_kept_kf, kf_pkt)| {
                let has_kept_cfg = self.retained[..first_kept_kf]
                    .iter()
                    .enumerate()
                    .any(|(j, p)| !delivered.get(j).copied().unwrap_or(false) && p.kind == PacketKind::Config);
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
            return Ok(FlushedClip::empty(self.config.mode, plan.target, plan.end_ms));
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
                let has_kept_cfg = self.retained[..first_kept_kf]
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
        self.retained = Vec::new();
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
        let had_config = self
            .retained
            .iter()
            .any(|p| p.kind == PacketKind::Config);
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

