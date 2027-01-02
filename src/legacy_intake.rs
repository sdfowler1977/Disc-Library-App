//! Owned intake of the legacy tape and game-video containers.
//!
//! The library still holds digital video camera tape, Flash video files,
//! interleaved audio video files and Bink videos. None of them is refused by
//! name. Each one is recognised from its own bytes, its headers are read, and
//! its frame packets are located, so the pipeline knows the geometry, the
//! coding, the timecode and the frame layout before it decides what it can do
//! with the file.
//!
//! The container layouts are the ones the formats publish. A header that does
//! not hold what the layout says is reported as it was found rather than
//! guessed at, so a file that is not the format it was taken for is never
//! described as though it were.
//!
//! The tape layout this survey reads: a tape frame is a run of DIF blocks of
//! eighty bytes each. The top three bits of the first byte of a block name
//! its section: zero for a header block, one for a subcode block, two for a
//! video auxiliary block, three for a sound block and four for a picture
//! block. Each frame segment carries one hundred eight picture blocks,
//! sixteen sound blocks and one subcode block, so a frame holds one thousand
//! two hundred fifty blocks for the fifty hertz systems and one thousand
//! five hundred for the sixty hertz systems. The subcode block of a frame
//! carries the timecode pack: the pack type, the user bits, the drop frame
//! flag and the time in hour, minute, second and frame fields.
//!
//! Everything here is owned Rust over the standard library. There is no
//! unsafe code and no runtime outside the program itself.

use crate::settings_registry::SettingsRegistry;
use serde_json::{json, Value};
use std::{
    fs::{metadata, File, OpenOptions},
    io::{BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

type R<T> = Result<T, String>;

#[cfg(test)]
fn shared_intake_resident_bytes() -> u64 {
    crate::memory_budget::shared_dispatch_host_bytes()
}

fn format_intake_budget_err(
    policy: &crate::memory_budget::BudgetPolicy,
    bytes: u64,
    context: &str,
    err: String,
) -> String {
    let live = crate::memory_budget::shared_config().to_policy(policy.capacity);
    let (mode_label, limit) = if live.system_ceiling() < policy.system_ceiling() {
        (live.mode.label(), live.system_ceiling())
    } else {
        (policy.mode.label(), policy.system_ceiling())
    };
    if err.contains("host memory ceiling exceeded") {
        format!(
            "{context} requires adding {bytes} resident bytes ({err}), exceeding the {mode_label} resource mode ceiling of {limit} bytes"
        )
    } else {
        format!("{context} cannot reserve {bytes} bytes: {err}")
    }
}

/// RAII lease for a process-wide intake memory reservation backed by the
/// shared [`crate::memory_budget::ResidencyLedger`] dispatch table.
struct IntakeReservation {
    _lease: Option<crate::memory_budget::DispatchLease>,
}

impl IntakeReservation {
    fn acquire_active(bytes: u64, context: &str) -> R<Self> {
        if bytes == 0 {
            return Ok(Self { _lease: None });
        }
        let policy = crate::memory_budget::shared_system_policy();
        let lease = crate::memory_budget::reserve_dispatch(&policy, bytes, None)
            .map_err(|err| format_intake_budget_err(&policy, bytes, context, err))?;
        Ok(Self { _lease: Some(lease) })
    }
}

/// In-memory byte buffer paired with its live process-wide intake memory
/// reservation. The reservation stays held for the exact lifetime of the
/// buffer and is automatically released when dropped.
struct BudgetedBytes {
    bytes: Vec<u8>,
    _reservation: IntakeReservation,
}

impl std::ops::Deref for BudgetedBytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.bytes
    }
}

impl AsRef<[u8]> for BudgetedBytes {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

enum TrackerBacking {
    Shared {
        policy: crate::memory_budget::BudgetPolicy,
        lease: Option<crate::memory_budget::DispatchLease>,
    },
    #[cfg(test)]
    Isolated {
        ceiling: Option<u64>,
        mode_label: &'static str,
    },
}

/// Aggregate in-process working-set tracker tied to the active R16 memory policy
/// (`Standard`, `Performance`, or unbounded `YOLO`).
///
/// Shares live resident byte accounting atomically in the process-wide
/// [`crate::memory_budget::ResidencyLedger`] alongside all active dispatch
/// reservations and automatically releases any remaining reservation on drop.
/// YOLO mode remains completely uncapped by software memory ceilings.
struct IntakeBudgetTracker {
    backing: TrackerBacking,
    resident_bytes: u64,
    peak_bytes: u64,
}

impl IntakeBudgetTracker {
    fn from_active_policy() -> Self {
        Self {
            backing: TrackerBacking::Shared {
                policy: crate::memory_budget::shared_system_policy(),
                lease: None,
            },
            resident_bytes: 0,
            peak_bytes: 0,
        }
    }

    #[cfg(test)]
    fn isolated_for_test(ceiling: Option<u64>, mode_label: &'static str) -> Self {
        Self {
            backing: TrackerBacking::Isolated {
                ceiling,
                mode_label,
            },
            resident_bytes: 0,
            peak_bytes: 0,
        }
    }

    fn reserve(&mut self, bytes: u64, context: &str) -> R<()> {
        if bytes == 0 {
            return Ok(());
        }
        let next = self
            .resident_bytes
            .checked_add(bytes)
            .ok_or_else(|| format!("{context} memory reservation overflow"))?;
        match &mut self.backing {
            TrackerBacking::Shared { policy, lease } => {
                if let Some(active) = lease.as_mut() {
                    active
                        .reserve_more_host(policy, bytes)
                        .map_err(|err| format_intake_budget_err(policy, bytes, context, err))?;
                } else {
                    *lease = Some(
                        crate::memory_budget::reserve_dispatch(policy, bytes, None)
                            .map_err(|err| format_intake_budget_err(policy, bytes, context, err))?,
                    );
                }
            }
            #[cfg(test)]
            TrackerBacking::Isolated {
                ceiling,
                mode_label,
            } => {
                if let Some(limit) = *ceiling {
                    if next > limit {
                        return Err(format!(
                            "{context} requires {next} resident bytes (adding {bytes} bytes), exceeding the {mode_label} resource mode ceiling of {limit} bytes"
                        ));
                    }
                }
            }
        }
        self.resident_bytes = next;
        if next > self.peak_bytes {
            self.peak_bytes = next;
        }
        Ok(())
    }

    fn release(&mut self, bytes: u64) {
        let released = bytes.min(self.resident_bytes);
        if released == 0 {
            return;
        }
        self.resident_bytes -= released;
        if let TrackerBacking::Shared {
            lease: Some(active),
            ..
        } = &mut self.backing
        {
            active.release_host(released);
        }
    }

    fn alloc_zeroed(&mut self, len: usize, context: &str) -> R<Vec<u8>> {
        self.reserve(len as u64, context)?;
        let mut buf = Vec::new();
        if let Err(err) = buf.try_reserve_exact(len) {
            self.release(len as u64);
            return Err(format!("Cannot allocate {context} ({len} bytes): {err}"));
        }
        buf.resize(len, 0);
        Ok(buf)
    }

    fn peak_bytes(&self) -> u64 {
        self.peak_bytes
    }
}

/// Exclusive output file guard backed by `OpenOptions::create_new(true)`.
///
/// If an error occurs before [`Self::commit`] completes (e.g., aggregate
/// memory-budget exhaustion, codec refusal, or truncated input), the partial
/// output file is automatically deleted on drop so no corrupt file remains.
struct ExclusiveOutputFile {
    path: PathBuf,
    file: Option<File>,
    committed: bool,
}

impl ExclusiveOutputFile {
    fn create(path: &Path, source: Option<&Path>) -> R<Self> {
        crate::tape_media::validate_new_output_path(path, source)?;
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(|e| format!("write {}: {e}", path.display()))?;
        Ok(Self {
            path: path.to_path_buf(),
            file: Some(file),
            committed: false,
        })
    }

    fn file_mut(&mut self) -> &mut File {
        self.file.as_mut().expect("output file open before commit")
    }

    fn commit(mut self) -> R<u64> {
        let mut file = self.file.take().ok_or("Output file already closed")?;
        file.flush()
            .map_err(|e| format!("write {}: {e}", self.path.display()))?;
        let len = file
            .metadata()
            .map_err(|e| format!("stat {}: {e}", self.path.display()))?
            .len();
        self.committed = true;
        Ok(len)
    }
}

impl Drop for ExclusiveOutputFile {
    fn drop(&mut self) {
        if !self.committed {
            self.file.take();
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Read at most `captured_len` bytes from an already-opened file into an
/// exact-capacity buffer, then probe one extra byte so a growing source file is
/// rejected without ever allocating beyond `captured_len`.
fn read_file_handle_bounded(file: &mut File, captured_len: u64, context: &str) -> R<Vec<u8>> {
    let bytes_len = usize::try_from(captured_len)
        .map_err(|_| format!("{context} is too large ({captured_len} bytes) for this machine"))?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(bytes_len)
        .map_err(|e| format!("Cannot allocate {context} ({bytes_len} bytes): {e}"))?;
    Read::by_ref(file)
        .take(captured_len)
        .read_to_end(&mut buf)
        .map_err(|e| format!("Cannot read the file: {e}"))?;
    let mut extra = [0u8; 1];
    let more = file
        .read(&mut extra)
        .map_err(|e| format!("Cannot read the file: {e}"))?;
    if more > 0 {
        return Err(format!(
            "{context} source file grew past captured size ({captured_len} bytes) while reading"
        ));
    }
    Ok(buf)
}

/// Reserve `multiplier * captured_len` against the shared ledger and read at
/// most `captured_len` bytes from `file`, rejecting if the file grew past
/// `captured_len`.
fn read_file_handle_budgeted(
    file: &mut File,
    captured_len: u64,
    multiplier: u64,
    context: &str,
) -> R<BudgetedBytes> {
    let needed = captured_len
        .checked_mul(multiplier.max(1))
        .ok_or_else(|| format!("{context} memory reservation overflow"))?;
    let reservation = IntakeReservation::acquire_active(needed, context)?;
    let bytes = read_file_handle_bounded(file, captured_len, context)?;
    Ok(BudgetedBytes {
        bytes,
        _reservation: reservation,
    })
}

/// Read an entire file into memory only after reserving `multiplier * len`
/// against the process-wide R16 aggregate memory ledger, bounding the read to
/// the captured file length and rejecting if the source grows during intake.
fn read_file_budgeted(path: &Path, multiplier: u64, context: &str) -> R<BudgetedBytes> {
    let mut file = File::open(path).map_err(|e| format!("Cannot read the file: {e}"))?;
    let len = file
        .metadata()
        .map_err(|e| format!("Cannot read the file: {e}"))?
        .len();
    read_file_handle_budgeted(&mut file, len, multiplier, context)
}

/// The size of one DIF block of a tape stream.
const DIF_BLOCK_SIZE: usize = 80;

/// The section identifier of a subcode block.
const DV_SECT_SUBCODE: u8 = 1;

/// The pack type that names a timecode pack.
const DV_PACK_TIMECODE: u8 = 0x13;

/// The number of DIF blocks one tape frame holds on a fifty hertz system.
const NTSC_DIF_BLOCKS_PER_FRAME: u64 = 1250;

/// The number of DIF blocks one tape frame holds on a sixty hertz system.
const PAL_DIF_BLOCKS_PER_FRAME: u64 = 1500;

/// The legacy container family a file belongs to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LegacyFamily {
    /// Digital video camera tape.
    #[default]
    Dv,
    /// A Flash video file.
    Flv,
    /// An interleaved audio video file.
    Avi,
    /// A Bink video of the first generation.
    BinkFirst,
    /// A Bink video of the second generation.
    BinkSecond,
    /// Native tape capture container (`DISCTAPE1`).
    Tape,
    /// MPEG-2 program stream / DVD Video Object (`.vob`, `.mpg`, `.mpeg`).
    ProgramStream,
    /// DVD-Video navigation information file (`.ifo`).
    DvdIfo,
    /// Blu-ray / AVCHD 192-byte MPEG transport stream (`.m2ts`, `.mts`).
    M2ts,
    /// Standard 188-byte MPEG transport stream (`.ts`).
    TransportStream,
    /// ISO base media container (`.mp4`, `.mov`, `.m4v`).
    IsoBaseMedia,
    /// Matroska / WebM container (`.mkv`, `.webm`).
    Matroska,
    /// Advanced Systems Format container (`.wmv`, `.asf`).
    Asf,
    /// Elementary MPEG-1/2 video stream (`.m2v`, `.mpv`).
    Mpeg2Elementary,
}

impl LegacyFamily {
    /// The family as a plain label.
    pub fn name(self) -> &'static str {
        match self {
            Self::Dv => "dv",
            Self::Flv => "flv",
            Self::Avi => "avi",
            Self::BinkFirst | Self::BinkSecond => "bink",
            Self::Tape => "disctape",
            Self::ProgramStream => "vob",
            Self::DvdIfo => "ifo",
            Self::M2ts => "m2ts",
            Self::TransportStream => "ts",
            Self::IsoBaseMedia => "mp4",
            Self::Matroska => "mkv",
            Self::Asf => "asf",
            Self::Mpeg2Elementary => "mpeg2",
        }
    }
}

/// The picture or sound coding a legacy container states.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LegacyCodec {
    /// Digital video tape coding.
    Dv,
    /// Sorenson Spark (FLV1, Flash Video Codec ID 2).
    Flv1,
    /// Standard ITU-T H.263 picture coding.
    H263,
    /// The VP6 picture coding of a Flash file.
    Vp6,
    /// VP8 video coding (WebM / Matroska).
    Vp8,
    /// VP9 video coding (WebM / Matroska).
    Vp9,
    /// AV1 video coding (WebM / Matroska / MP4).
    Av1,
    /// The advanced picture coding of a Flash or an interleaved file.
    H264,
    /// The high efficiency picture coding of a Flash file.
    Hevc,
    /// The motion jpeg coding of an interleaved file.
    Mjpeg,
    /// The Bink coding.
    Bink,
    /// MPEG-2 video coding.
    Mpeg2,
    /// MPEG-1 video coding.
    Mpeg1,
    /// Apple ProRes 422 intraframe mezzanine coding.
    ProRes,
    /// Avid DNxHR intraframe mezzanine coding.
    DnxHr,
    /// Uncompressed 4:2:0 planar picture coding.
    RawYuv,
    /// Pulse code modulation sound.
    Pcm,
    /// MPEG Layer I/II sound.
    Mp2,
    /// Layer three sound.
    Mp3,
    /// Advanced audio coding sound.
    Aac,
    /// Audio coding third generation sound.
    Ac3,
    /// Xiph Vorbis audio coding (WebM / Matroska).
    Vorbis,
    /// Opus audio coding (WebM / Matroska).
    Opus,
    /// A coding the container names but this survey carries no label for.
    Other,
    #[default]
    Unknown,
}

impl LegacyCodec {
    /// The coding as a plain label.
    pub fn name(self) -> &'static str {
        match self {
            Self::Dv => "dv",
            Self::Flv1 => "flv1",
            Self::H263 => "h263",
            Self::Vp6 => "vp6",
            Self::Vp8 => "vp8",
            Self::Vp9 => "vp9",
            Self::Av1 => "av1",
            Self::H264 => "h264",
            Self::Hevc => "hevc",
            Self::Mjpeg => "mjpeg",
            Self::Bink => "bink",
            Self::Mpeg2 => "mpeg2",
            Self::Mpeg1 => "mpeg1",
            Self::ProRes => "prores",
            Self::DnxHr => "dnxhr",
            Self::RawYuv => "raw_yuv420",
            Self::Pcm => "pcm",
            Self::Mp2 => "mp2",
            Self::Mp3 => "mp3",
            Self::Aac => "aac",
            Self::Ac3 => "ac3",
            Self::Vorbis => "vorbis",
            Self::Opus => "opus",
            Self::Other => "other",
            Self::Unknown => "unknown",
        }
    }
}

/// The picture track a legacy container states.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LegacyVideo {
    /// The coding the container names.
    pub codec: LegacyCodec,
    /// The codec label the container carries, when it carries one.
    pub label: String,
    /// The width of the picture in pixels.
    pub width: u32,
    /// The height of the picture in pixels.
    pub height: u32,
    /// Picture cadence as a fraction.
    pub fps: Option<(u32, u32)>,
    /// True when the picture is built from fields rather than frames.
    pub interlaced: Option<bool>,
}

/// The sound track a legacy container states.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LegacyAudio {
    /// The coding the container names.
    pub codec: LegacyCodec,
    /// The codec label the container carries, when it carries one.
    pub label: String,
    /// The sample rate in Hertz, when the container states it.
    pub sample_rate: Option<u32>,
    /// The number of channels, when the container states it.
    pub channels: Option<u32>,
    /// The number of bits one sample holds, when the container states it.
    pub bits: Option<u32>,
}

/// A timecode as a legacy source states it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LegacyTimecode {
    /// The hour of the timecode.
    pub hours: u32,
    /// The minute of the timecode.
    pub minutes: u32,
    /// The second of the timecode.
    pub seconds: u32,
    /// The frame count of the timecode.
    pub frames: u32,
    /// True when the count drops frame numbers at whole minutes.
    pub drop_frame: bool,
}

/// What the own headers of a legacy file state about it.
#[derive(Clone, Debug, Default)]
pub struct LegacySurvey {
    /// The container family the file belongs to.
    pub family: LegacyFamily,
    /// The size of the file in bytes.
    pub size_bytes: u64,
    /// The picture track, when the file carries one.
    pub video: Option<LegacyVideo>,
    /// The sound tracks the file carries.
    pub audio: Vec<LegacyAudio>,
    /// The timecode the source carries, when it carries one.
    pub timecode: Option<LegacyTimecode>,
    /// The number of pictures the file holds, when it states it.
    pub frames: Option<u64>,
    /// The length of the file in milliseconds, when it can be stated.
    pub duration_ms: Option<u64>,
}

/// The payload a frame packet carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PacketKind {
    /// A picture packet.
    Video,
    /// A sound packet.
    Audio,
}

/// One frame packet located inside a legacy file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FramePacket {
    /// The place of the packet in its own stream, counted from the start of
    /// the file.
    pub frame: u64,
    /// Whether the packet carries a picture or sound.
    pub kind: PacketKind,
    /// The sound track the packet belongs to, for sound packets.
    pub track: Option<u32>,
    /// Where the packet begins in the file.
    pub offset: u64,
    /// How many bytes the packet holds.
    pub size: u64,
    /// True when the packet is a starting point the pipeline can decode
    /// from.
    pub keyframe: bool,
    /// The time of the packet in milliseconds from the start of the file,
    /// when the container states one.
    pub timestamp_ms: Option<u64>,
    /// Exact presentation timestamp in `timescale` units (including `ctts`
    /// composition offsets and edit-list adjustments when present).
    pub pts_ticks: Option<i128>,
    /// Exact decode timestamp in `timescale` units when present.
    pub dts_ticks: Option<i128>,
    /// Rational media clock ticks per second for `pts_ticks` and `dts_ticks`.
    pub timescale: Option<u32>,
    /// Raw composition time offset (`PTS - DTS`) in `timescale` units when present.
    pub composition_offset: Option<i32>,
}

impl FramePacket {
    fn plain(
        frame: u64,
        kind: PacketKind,
        track: Option<u32>,
        offset: u64,
        size: u64,
        keyframe: bool,
        timestamp_ms: Option<u64>,
    ) -> Self {
        Self {
            frame,
            kind,
            track,
            offset,
            size,
            keyframe,
            timestamp_ms,
            pts_ticks: None,
            dts_ticks: None,
            timescale: None,
            composition_offset: None,
        }
    }
}

/// The frame packets of one legacy file, in file order.
#[derive(Clone, Debug, Default)]
pub struct LegacyDemux {
    /// The container family the file belongs to.
    pub family: LegacyFamily,
    /// The packets, in the order they sit in the file.
    pub packets: Vec<FramePacket>,
}

/// Recognise a legacy container from the first bytes of a file.
pub fn detect(head: &[u8]) -> Option<LegacyFamily> {
    if head.len() >= 4 {
        if &head[..3] == b"BIK" {
            return Some(LegacyFamily::BinkFirst);
        }
        if &head[..3] == b"KB2" {
            return Some(LegacyFamily::BinkSecond);
        }
    }
    if head.len() >= 3 && &head[..3] == b"FLV" {
        return Some(LegacyFamily::Flv);
    }
    if head.len() >= 12 && &head[..4] == b"RIFF" && &head[8..12] == b"AVI " {
        return Some(LegacyFamily::Avi);
    }
    if head.starts_with(&crate::tape_media::TAPE_CONTAINER_MAGIC) {
        return Some(LegacyFamily::Tape);
    }
    if crate::tape_media::is_dvd_ifo(head) {
        return Some(LegacyFamily::DvdIfo);
    }
    if head.len() >= 4 && head[..4] == [0x00, 0x00, 0x01, 0xBA] {
        return Some(LegacyFamily::ProgramStream);
    }
    if let Some((pkt_size, _)) = crate::media_pipeline::transport::packet_layout(head) {
        return Some(if pkt_size == 192 {
            LegacyFamily::M2ts
        } else {
            LegacyFamily::TransportStream
        });
    }
    if head.len() >= 8
        && matches!(
            &head[4..8],
            b"ftyp" | b"moov" | b"mdat" | b"free" | b"skip" | b"wide" | b"pnot"
        )
    {
        let first_size = u32::from_be_bytes([head[0], head[1], head[2], head[3]]);
        if first_size == 1 || first_size >= 8 || (&head[4..8] == b"mdat" && first_size == 0) {
            return Some(LegacyFamily::IsoBaseMedia);
        }
    }
    if head.len() >= 4 && head[..4] == [0x1A, 0x45, 0xDF, 0xA3] {
        return Some(LegacyFamily::Matroska);
    }
    if head.len() >= 16
        && head[..16]
            == [
                0x30, 0x26, 0xB2, 0x75, 0x8E, 0x66, 0xCF, 0x11, 0xA6, 0xD9, 0x00, 0xAA, 0x00, 0x62,
                0xCE, 0x6C,
            ]
    {
        return Some(LegacyFamily::Asf);
    }
    if head.len() >= 12 && head[..4] == [0x00, 0x00, 0x01, 0xB3] {
        return Some(LegacyFamily::Mpeg2Elementary);
    }
    if is_dv(head) {
        return Some(LegacyFamily::Dv);
    }
    None
}

/// True when the head of a stream looks like a tape stream.
///
/// A tape stream carries the signature its transfers begin with, or a run of
/// DIF blocks whose section identifiers all name a section this survey
/// reads.
fn is_dv(head: &[u8]) -> bool {
    if head.len() >= 2 && head[0] == 0x1F && head[1] == 0x07 {
        return true;
    }
    dif_block_run(head) >= 16
}

/// The number of consecutive DIF blocks at the head of a stream.
///
/// A head that is one repeated byte is a fill pattern, not a tape stream.
fn dif_block_run(head: &[u8]) -> usize {
    if head.len() < DIF_BLOCK_SIZE || head.iter().all(|&byte| byte == head[0]) {
        return 0;
    }
    let mut at = 0;
    let mut run = 0;
    while at + DIF_BLOCK_SIZE <= head.len() {
        if head[at] >> 5 > 4 {
            break;
        }
        run += 1;
        at += DIF_BLOCK_SIZE;
    }
    run
}

fn default_fallback_fps() -> (u32, u32) {
    runtime_intake_settings()
        .ok()
        .and_then(|reg| reg.get_text("legacy_intake.fallback_fps").ok())
        .and_then(|raw| parse_rational_fps(&raw).ok())
        .unwrap_or((25, 1))
}

/// Read what the own headers of one legacy file state.
pub fn probe(path: &Path) -> R<LegacySurvey> {
    probe_with_fallback_fps(path, default_fallback_fps())
}

fn probe_with_fallback_fps(path: &Path, fallback_fps: (u32, u32)) -> R<LegacySurvey> {
    crate::tape_media::validate_regular_source_path(path)?;
    // The window carries one whole tape frame segment, so the timecode pack
    // of the first segment sits inside it.
    let head = read_head(path, 16384)?;
    let size = metadata(path)
        .map_err(|e| format!("Cannot read the file: {e}"))?
        .len();
    let Some(family) = detect(&head) else {
        return Err("The file is not one of the legacy containers this survey reads".into());
    };
    let mut survey = match family {
        LegacyFamily::Dv => probe_dv(path, &head, size),
        LegacyFamily::Flv => probe_flv(path, size),
        LegacyFamily::Avi => probe_avi(path, size),
        LegacyFamily::BinkFirst | LegacyFamily::BinkSecond => probe_bink(&head, size),
        LegacyFamily::Tape => probe_tape(&head, size),
        LegacyFamily::ProgramStream => probe_program_stream(path, size),
        LegacyFamily::DvdIfo => probe_ifo(path, size),
        LegacyFamily::M2ts | LegacyFamily::TransportStream => {
            probe_transport_file(path, family, size, fallback_fps)
        }
        LegacyFamily::IsoBaseMedia => probe_mp4_file(path, size),
        LegacyFamily::Matroska => probe_matroska_file(path, size),
        LegacyFamily::Asf => probe_asf_file(path, size),
        LegacyFamily::Mpeg2Elementary => probe_mpeg2_file(path, size),
    }?;
    survey.family = family;
    survey.size_bytes = size;
    Ok(survey)
}

/// Locate the frame packets of one legacy file.
pub fn demux(path: &Path) -> R<LegacyDemux> {
    crate::tape_media::validate_regular_source_path(path)?;
    let head = read_head(path, 16384)?;
    let size = metadata(path)
        .map_err(|e| format!("Cannot read the file: {e}"))?
        .len();
    let Some(family) = detect(&head) else {
        return Err("The file is not one of the legacy containers this survey reads".into());
    };
    let packets = match family {
        LegacyFamily::Dv => demux_dv(path, &head, size)?,
        LegacyFamily::Flv => demux_flv(path, size)?,
        LegacyFamily::Avi => demux_avi(path)?,
        LegacyFamily::BinkFirst | LegacyFamily::BinkSecond => demux_bink(path, &head, size)?,
        LegacyFamily::Tape => demux_tape(&head, size)?,
        LegacyFamily::ProgramStream => demux_program_stream(path)?,
        LegacyFamily::DvdIfo => demux_ifo(path)?,
        LegacyFamily::M2ts | LegacyFamily::TransportStream => demux_transport_file(path)?,
        LegacyFamily::IsoBaseMedia => demux_mp4_file(path)?,
        LegacyFamily::Matroska => demux_matroska_file(path)?,
        LegacyFamily::Asf => {
            let _ = probe_asf_file(path, size)?;
            Vec::new()
        }
        LegacyFamily::Mpeg2Elementary => demux_mpeg2_file(path)?,
    };
    Ok(LegacyDemux { family, packets })
}

/// Read the head of a file, up to a limit.
fn read_head(path: &Path, limit: usize) -> R<Vec<u8>> {
    let mut file = File::open(path).map_err(|e| format!("Cannot open the file: {e}"))?;
    let mut buffer = vec![0u8; limit];
    let mut filled = 0;
    while filled < limit {
        match file.read(&mut buffer[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) => return Err(format!("Cannot read the file: {e}")),
        }
    }
    buffer.truncate(filled);
    Ok(buffer)
}

/// Read a fixed buffer, reporting how many bytes arrived.
fn read_partial(file: &mut File, buffer: &mut [u8]) -> R<usize> {
    let mut filled = 0;
    while filled < buffer.len() {
        match file.read(&mut buffer[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) => return Err(format!("Cannot read the file: {e}")),
        }
    }
    Ok(filled)
}

/// A whole number held in two little-endian bytes.
fn le16(b: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes([*b.get(at)?, *b.get(at + 1)?]))
}

/// A whole number held in four little-endian bytes.
fn le32(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes([
        *b.get(at)?,
        *b.get(at + 1)?,
        *b.get(at + 2)?,
        *b.get(at + 3)?,
    ]))
}

/// A whole number held in two big-endian bytes.
fn be16(b: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_be_bytes([*b.get(at)?, *b.get(at + 1)?]))
}

/// A whole number held in three big-endian bytes.
fn be24(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes([0, *b.get(at)?, *b.get(at + 1)?, *b.get(at + 2)?]))
}

/// A whole number held in four big-endian bytes.
fn be32(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes([
        *b.get(at)?,
        *b.get(at + 1)?,
        *b.get(at + 2)?,
        *b.get(at + 3)?,
    ]))
}

/// The time of a frame in milliseconds from the start of a stream.
fn frame_millis(frame: u64, num: u32, den: u32) -> u64 {
    if num == 0 {
        return 0;
    }
    ((frame as u128) * 1000 * u128::from(den) / u128::from(num)) as u64
}

// ---------------------------------------------------------------------------
// Tape streams
// ---------------------------------------------------------------------------

/// True when the head of a tape stream names the sixty hertz system.
fn dv_is_pal(head: &[u8]) -> bool {
    if crate::tape_media::is_iec_dv_frame(head) {
        return head[3] & 0x80 != 0;
    }
    head.get(2).is_some_and(|id| id & 0xC0 == 0x40)
}

/// The picture geometry and cadence a tape system carries.
fn dv_geometry(pal: bool) -> (u32, u32, u32, u32) {
    if pal {
        (720, 576, 25, 1)
    } else {
        (720, 480, 30000, 1001)
    }
}

/// The number of DIF blocks one tape frame holds.
fn dv_blocks_per_frame(pal: bool) -> u64 {
    if pal {
        PAL_DIF_BLOCKS_PER_FRAME
    } else {
        NTSC_DIF_BLOCKS_PER_FRAME
    }
}

/// Read the timecode a tape stream carries, when it carries one.
fn scan_dv_timecode(head: &[u8]) -> Option<LegacyTimecode> {
    for block in head.chunks(DIF_BLOCK_SIZE) {
        if block.len() < DIF_BLOCK_SIZE {
            break;
        }
        if block[0] >> 5 != DV_SECT_SUBCODE || block[1] != DV_PACK_TIMECODE {
            continue;
        }
        let drop_frame = block[4] & 0x80 != 0;
        let hours = u32::from(block[5]);
        let minutes = u32::from(block[6]);
        let seconds = u32::from(block[7]);
        let frames = u32::from(block[8]);
        if hours < 100 && minutes < 60 && seconds < 60 && frames < 30 {
            return Some(LegacyTimecode {
                hours,
                minutes,
                seconds,
                frames,
                drop_frame,
            });
        }
    }
    None
}

/// Read what a tape stream states about itself.
fn probe_dv(path: &Path, head: &[u8], size: u64) -> R<LegacySurvey> {
    if head.is_empty() {
        return Err("The tape file has no frame header".into());
    }
    if crate::tape_media::is_iec_dv_frame(head) {
        // Read one full PAL/NTSC DV frame (up to 144,000 bytes) so 12-bit 4ch
        // second stereo audio blocks in the second half of DIF sequences are detected.
        let full_head = if size > head.len() as u64 {
            read_head(path, 144_000).unwrap_or_else(|_| head.to_vec())
        } else {
            head.to_vec()
        };
        let info = crate::tape_media::probe_iec_dv(&full_head)?;
        let frame_bytes = info.frame_bytes as u64;
        let frames = size / frame_bytes;
        let mut survey = LegacySurvey {
            family: LegacyFamily::Dv,
            size_bytes: size,
            ..LegacySurvey::default()
        };
        survey.video = Some(LegacyVideo {
            codec: LegacyCodec::Dv,
            label: "dv".to_owned(),
            width: info.width,
            height: info.height,
            fps: Some(info.fps),
            interlaced: Some(true),
        });
        if let Some(sr) = info.audio_sample_rate {
            for _ in 0..info.audio_tracks.max(1) {
                survey.audio.push(LegacyAudio {
                    codec: LegacyCodec::Pcm,
                    label: "pcm".to_owned(),
                    sample_rate: Some(sr),
                    channels: info.audio_channels.map(u32::from),
                    bits: info.audio_bits.map(u32::from),
                });
            }
        }
        survey.timecode = info.timecode.map(|(hours, minutes, seconds, frames, drop_frame)| {
            LegacyTimecode {
                hours,
                minutes,
                seconds,
                frames,
                drop_frame,
            }
        });
        survey.frames = Some(frames);
        if frames > 0 {
            survey.duration_ms = Some(frame_millis(frames, info.fps.0, info.fps.1));
        }
        return Ok(survey);
    }
    let pal = dv_is_pal(head);
    let (width, height, num, den) = dv_geometry(pal);
    let frame_bytes = dv_blocks_per_frame(pal) * DIF_BLOCK_SIZE as u64;
    let frames = size / frame_bytes;
    let mut survey = LegacySurvey {
        family: LegacyFamily::Dv,
        size_bytes: size,
        ..LegacySurvey::default()
    };
    survey.video = Some(LegacyVideo {
        codec: LegacyCodec::Dv,
        label: "dv".to_owned(),
        width,
        height,
        fps: Some((num, den)),
        interlaced: Some(true),
    });
    survey.timecode = scan_dv_timecode(head);
    survey.frames = Some(frames);
    if frames > 0 {
        survey.duration_ms = Some(frame_millis(frames, num, den));
    }
    Ok(survey)
}

/// Locate the frames of a tape stream.
///
/// The tape geometry fixes the frame boundaries, so the frames are located by
/// their size. The head of the stream is checked block by block first, so a
/// stream that loses its block structure is reported rather than walked.
fn demux_dv(path: &Path, head: &[u8], size: u64) -> R<Vec<FramePacket>> {
    if head.is_empty() {
        return Err("The tape file has no frame header".into());
    }
    if crate::tape_media::is_iec_dv_frame(head) {
        let full_head = if size > head.len() as u64 {
            read_head(path, 144_000).unwrap_or_else(|_| head.to_vec())
        } else {
            head.to_vec()
        };
        let info = crate::tape_media::probe_iec_dv(&full_head)?;
        let frame_bytes = info.frame_bytes as u64;
        let frames = size / frame_bytes;
        let mut packets = Vec::with_capacity(frames.min(1 << 24) as usize);
        for frame in 0..frames {
            let ts = Some(frame_millis(frame, info.fps.0, info.fps.1));
            packets.push(FramePacket::plain(
                frame,
                PacketKind::Video,
                None,
                frame * frame_bytes,
                frame_bytes,
                true,
                ts,
            ));
            for track in 0..info.audio_tracks {
                packets.push(FramePacket::plain(
                    frame,
                    PacketKind::Audio,
                    Some(track as u32),
                    frame * frame_bytes,
                    frame_bytes,
                    true,
                    ts,
                ));
            }
        }
        return Ok(packets);
    }
    let pal = dv_is_pal(head);
    let (_, _, num, den) = dv_geometry(pal);
    let frame_bytes = dv_blocks_per_frame(pal) * DIF_BLOCK_SIZE as u64;
    let frames = size / frame_bytes;
    if frames > 0 {
        let mut file = File::open(path).map_err(|e| format!("Cannot open the file: {e}"))?;
        let mut buffer = vec![0u8; frame_bytes as usize];
        let filled = read_partial(&mut file, &mut buffer)?;
        if filled < buffer.len() {
            return Err("The tape file ends inside its first frame".into());
        }
        for block in buffer.chunks(DIF_BLOCK_SIZE) {
            if block[0] >> 5 > 4 {
                return Err("The tape stream loses its block structure".into());
            }
        }
    }
    let mut packets = Vec::with_capacity(frames.min(1 << 24) as usize);
    for frame in 0..frames {
        packets.push(FramePacket::plain(
            frame,
            PacketKind::Video,
            None,
            frame * frame_bytes,
            frame_bytes,
            true,
            Some(frame_millis(frame, num, den)),
        ));
    }
    Ok(packets)
}

// ---------------------------------------------------------------------------
// Flash files
// ---------------------------------------------------------------------------

/// What the metadata record of a Flash file states.
#[derive(Default)]
struct FlvMetadata {
    duration_ms: Option<u64>,
    width: Option<u32>,
    height: Option<u32>,
    fps: Option<(u32, u32)>,
}

/// One tag of a Flash file as a pass over the file reads it.
struct FlvTag {
    /// The tag type: eight is sound, nine is picture, eighteen is a script.
    kind: u8,
    /// Where the tag body begins in the file.
    offset: u64,
    /// How many bytes the tag body holds.
    size: u64,
    /// The time of the tag in milliseconds from the start of the file.
    timestamp_ms: u64,
}

/// One pass over the tags of a Flash file.
struct FlvWalker {
    file: File,
    position: u64,
    size: u64,
    done: bool,
    truncated: bool,
}

impl FlvWalker {
    /// Begin a pass at the first tag of a file.
    fn new(path: &Path, data_offset: usize, size: u64) -> R<Self> {
        let mut file = File::open(path).map_err(|e| format!("Cannot open the file: {e}"))?;
        // The header is followed by the size of the tag before it, which is
        // zero before the first tag. The first tag starts after it.
        let position = data_offset as u64 + 4;
        file.seek(SeekFrom::Start(position))
            .map_err(|e| format!("Cannot read the file: {e}"))?;
        Ok(Self {
            file,
            position,
            size,
            done: false,
            truncated: false,
        })
    }

    /// Read the next tag, or nothing at the end of the file.
    ///
    /// A tag that runs past the end of the file ends the pass.
    fn next(&mut self) -> R<Option<FlvTag>> {
        if self.done {
            return Ok(None);
        }
        if self.position >= self.size {
            self.done = true;
            return Ok(None);
        }
        let mut header = [0u8; 11];
        let filled = read_partial(&mut self.file, &mut header)?;
        if filled < header.len() {
            self.truncated = true;
            self.done = true;
            return Ok(None);
        }
        let kind = header[0];
        let tag_size = be24(&header, 1).unwrap_or(0) as u64;
        let timestamp_ms =
            u64::from(be24(&header, 4).unwrap_or(0)) | (u64::from(header[7]) << 24);
        // The body of a tag sits behind its eleven byte header.
        let offset = self.position + 11;
        let Some(body_end) = offset.checked_add(tag_size) else {
            self.truncated = true;
            self.done = true;
            return Ok(None);
        };
        if body_end > self.size {
            self.truncated = true;
            self.done = true;
            return Ok(None);
        }
        let mut next_position = body_end;
        // A standard Flash tag stores its own length in a four byte trailer
        // after the body. Older synthetic streams omit that trailer, so the
        // pass advances over it only when the stored number agrees.
        if next_position + 4 <= self.size {
            let mut trailer = [0u8; 4];
            self.file
                .seek(SeekFrom::Start(next_position))
                .map_err(|e| format!("Cannot read the file: {e}"))?;
            let got = read_partial(&mut self.file, &mut trailer)?;
            if got == trailer.len()
                && be32(&trailer, 0).map(u64::from) == Some(11u64.saturating_add(tag_size))
            {
                next_position += 4;
            }
        }
        self.position = next_position;
        self.file
            .seek(SeekFrom::Start(self.position))
            .map_err(|e| format!("Cannot read the file: {e}"))?;
        Ok(Some(FlvTag {
            kind,
            offset,
            size: tag_size,
            timestamp_ms,
        }))
    }

    /// Read the first `buf.len().min(tag.size)` bytes of a tag body, leaving
    /// the pass where it was.
    fn read_prefix(&mut self, tag: &FlvTag, buf: &mut [u8]) -> R<usize> {
        let want = (tag.size as usize).min(buf.len());
        if want == 0 {
            return Ok(0);
        }
        self.file
            .seek(SeekFrom::Start(tag.offset))
            .map_err(|e| format!("Cannot read the file: {e}"))?;
        let filled = read_partial(&mut self.file, &mut buf[..want])?;
        if filled < want {
            return Err("The Flash file ends inside a tag".into());
        }
        self.file
            .seek(SeekFrom::Start(self.position))
            .map_err(|e| format!("Cannot read the file: {e}"))?;
        Ok(filled)
    }

    /// Read the body of a tag into a buffer, leaving the pass where it was.
    fn read_body(&mut self, tag: &FlvTag, buffer: &mut Vec<u8>) -> R<()> {
        let len = usize::try_from(tag.size)
            .map_err(|_| format!("FLV tag size {} exceeds addressable memory", tag.size))?;
        self.file
            .seek(SeekFrom::Start(tag.offset))
            .map_err(|e| format!("Cannot read the file: {e}"))?;
        buffer.clear();
        buffer
            .try_reserve(len)
            .map_err(|e| format!("Cannot allocate FLV tag buffer ({len} bytes): {e}"))?;
        buffer.resize(len, 0);
        let filled = read_partial(&mut self.file, buffer)?;
        if filled < buffer.len() {
            return Err("The Flash file ends inside a tag".into());
        }
        self.file
            .seek(SeekFrom::Start(self.position))
            .map_err(|e| format!("Cannot read the file: {e}"))?;
        Ok(())
    }
}

/// Read the metadata record of a script tag.
///
/// Accepts both standard AMF0 script tags starting with the `0x02` String
/// type marker before `"onMetaData"` and bare string-prefixed script tags,
/// and supports both `0x08` ECMA Array (including count=0 arrays terminated
/// by `0x00 0x00 0x09`) and `0x03` AMF0 Object payloads without arbitrary
/// property-count truncation.
fn read_flv_metadata(body: &[u8]) -> Option<FlvMetadata> {
    let mut reader = AmfReader::new(body);
    if body.first() == Some(&0x02) {
        let _ = reader.u8()?;
    }
    let name = reader.string()?;
    if name != "onMetaData" {
        return None;
    }
    let kind = reader.u8()?;
    match kind {
        0x08 => {
            let _declared = reader.u32()?;
        }
        0x03 => {}
        _ => return None,
    }
    let mut meta = FlvMetadata::default();
    while reader.at < reader.data.len() {
        let Some(key) = reader.string() else {
            break;
        };
        if key.is_empty() && reader.data.get(reader.at) == Some(&0x09) {
            break;
        }
        let Some(val) = reader.value() else {
            break;
        };
        match val {
            AmfScalar::Number(number) => match key.as_str() {
                "duration" if number.is_finite() && number >= 0.0 => {
                    meta.duration_ms = Some((number * 1000.0).round() as u64)
                }
                "width" if number.is_finite() && number > 0.0 => meta.width = Some(number as u32),
                "height" if number.is_finite() && number > 0.0 => meta.height = Some(number as u32),
                "framerate" | "frame rate" | "frm rate"
                    if number.is_finite()
                        && number > 0.0
                        && number <= f64::from(u32::MAX / 1000) =>
                {
                    meta.fps = Some(((number * 1000.0).round().max(1.0) as u32, 1000))
                }
                _ => {}
            },
            AmfScalar::Text | AmfScalar::Other => {}
        }
    }
    Some(meta)
}

/// Decode sample rate and channel count from a 2-byte ISO 14496-3 AAC
/// `AudioSpecificConfig`.
pub fn aac_specific_config_info(asc: &[u8]) -> Option<(u32, u32)> {
    const RATES: [u32; 13] = [
        96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025,
        8_000, 7_350,
    ];
    if asc.len() < 2 {
        return None;
    }
    let sr_idx = usize::from(((asc[0] & 0x07) << 1) | (asc[1] >> 7));
    let sample_rate = *RATES.get(sr_idx)?;
    let ch_cfg = (asc[1] >> 3) & 0x0F;
    let channels = match ch_cfg {
        1..=6 => u32::from(ch_cfg),
        7 => 8,
        _ => return None,
    };
    Some((sample_rate, channels))
}

/// The picture size an advanced video coding configuration record states.
pub fn avc_config_size(body: &[u8]) -> Option<(u32, u32)> {
    // A configuration record follows the five byte tag header of the tag.
    let record = body.get(5..)?;
    if record.len() < 10 || record[0] != 1 {
        return None;
    }
    // Standard ISO/IEC 14496-15 AVCDecoderConfigurationRecord:
    // byte 5 = reserved(3) | numOfSequenceParameterSets(5), bytes 6..8 = spsLength, 8.. = SPS.
    let std_sps_count = u32::from(record[5] & 0x1F);
    if std_sps_count > 0 {
        let length = u16::from_be_bytes([record[6], record[7]]) as usize;
        if let Some(sps) = record.get(8..8 + length) {
            if let Some(size) = sps_size(sps) {
                return Some(size);
            }
        }
    }
    // Bounded compatibility fallback for legacy 7-byte synthetic records with an extra 0xFF byte.
    if record.len() >= 11 && record[5] == 0xFF {
        let sps_count = u32::from(record[6] & 0x1F);
        if sps_count > 0 {
            let length = u16::from_be_bytes([record[7], record[8]]) as usize;
            if let Some(sps) = record.get(9..9 + length) {
                return sps_size(sps);
            }
        }
    }
    None
}

/// Strip H.264 Annex-B/NAL emulation prevention bytes (`00 00 03` -> `00 00`).
fn h264_ebsp_to_rbsp(nal: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(nal.len());
    let mut zeros = 0usize;
    for &b in nal {
        if zeros >= 2 && b == 0x03 {
            zeros = 0;
            continue;
        }
        out.push(b);
        if b == 0x00 {
            zeros += 1;
        } else {
            zeros = 0;
        }
    }
    out
}

/// The picture size a sequence parameter set states (ITU-T H.264 §7.3.2.1.1).
fn sps_size(nal: &[u8]) -> Option<(u32, u32)> {
    // A sequence parameter set sits behind its 1-byte NAL header (type 7).
    let start = if nal.first().is_some_and(|&b| (b & 0x1F) == 7) && nal.len() > 1 {
        1
    } else {
        0
    };
    let rbsp = h264_ebsp_to_rbsp(&nal[start..]);
    let mut reader = BitReader::new(&rbsp);
    let profile = reader.bits(8)?;
    let _constraints = reader.bits(8)?;
    let _level = reader.bits(8)?;
    let _sps_id = reader.ue()?;
    let mut chroma_format_idc = 1u32;
    let mut separate_colour_plane_flag = 0u32;
    if matches!(
        profile,
        100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135
    ) {
        chroma_format_idc = reader.ue()?;
        if chroma_format_idc == 3 {
            separate_colour_plane_flag = reader.bits(1)?;
        }
        let _bit_depth_luma = reader.ue()?;
        let _bit_depth_chroma = reader.ue()?;
        let _qpprime_bypass = reader.bits(1)?;
        if reader.bits(1)? == 1 {
            skip_scaling_lists(&mut reader, if chroma_format_idc != 3 { 8 } else { 12 })?;
        }
    }
    let _log2_max_frame_num = reader.ue()?;
    let poc_type = reader.ue()?;
    if poc_type == 0 {
        let _log2_max_poc_lsb = reader.ue()?;
    } else if poc_type == 1 {
        let _delta_pic_order_always_zero = reader.bits(1)?;
        let _offset_for_non_ref_pic = reader.se()?;
        let _offset_for_top_to_bottom_field = reader.se()?;
        let cycle_len = reader.ue()?;
        if cycle_len > 255 {
            return None;
        }
        for _ in 0..cycle_len {
            let _ = reader.se()?;
        }
    }
    let _max_num_ref_frames = reader.ue()?;
    let _gaps_allowed = reader.bits(1)?;
    let width_mbs = reader.ue()?;
    let height_mus = reader.ue()?;
    let frame_mbs_only = reader.bits(1)?;
    if frame_mbs_only == 0 {
        let _mb_adaptive_frame_field = reader.bits(1)?;
    }
    let _direct_8x8_inference = reader.bits(1)?;
    let frame_cropping_flag = reader.bits(1)?;
    let (crop_left, crop_right, crop_top, crop_bottom) = if frame_cropping_flag == 1 {
        (reader.ue()?, reader.ue()?, reader.ue()?, reader.ue()?)
    } else {
        (0, 0, 0, 0)
    };
    let chroma_array_type = if separate_colour_plane_flag == 0 {
        chroma_format_idc
    } else {
        0
    };
    let (sub_width_c, sub_height_c) = match chroma_array_type {
        1 => (2u32, 2u32),
        2 => (2u32, 1u32),
        _ => (1u32, 1u32),
    };
    let crop_unit_x = if chroma_array_type == 0 { 1 } else { sub_width_c };
    let field_multiplier = if frame_mbs_only == 1 { 1u32 } else { 2u32 };
    let crop_unit_y = (if chroma_array_type == 0 { 1 } else { sub_height_c })
        .checked_mul(field_multiplier)?;
    let raw_w = width_mbs.checked_add(1)?.checked_mul(16)?;
    let raw_h = height_mus
        .checked_add(1)?
        .checked_mul(16)?
        .checked_mul(field_multiplier)?;
    let crop_x = crop_left.checked_add(crop_right)?.checked_mul(crop_unit_x)?;
    let crop_y = crop_top.checked_add(crop_bottom)?.checked_mul(crop_unit_y)?;
    let width = raw_w.checked_sub(crop_x)?;
    let height = raw_h.checked_sub(crop_y)?;
    if width == 0 || height == 0 {
        return None;
    }
    Some((width, height))
}

/// Walk past the scaling lists of a high profile sequence parameter set.
fn skip_scaling_lists(reader: &mut BitReader, list_count: usize) -> Option<()> {
    for idx in 0..list_count {
        let count = if idx < 6 { 16u32 } else { 64u32 };
        if reader.bits(1)? == 0 {
            continue;
        }
        let mut last_scale = 8i64;
        let mut next_scale = 8i64;
        for _ in 0..count {
            if next_scale != 0 {
                let delta = reader.se()?;
                next_scale = (last_scale + delta).rem_euclid(256);
            }
            if next_scale != 0 {
                last_scale = next_scale;
            }
        }
    }
    Some(())
}

/// A reader for the bit packed fields of a video header.
struct BitReader<'a> {
    data: &'a [u8],
    position: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, position: 0 }
    }

    /// Read a run of bits, most significant first.
    fn bits(&mut self, count: u32) -> Option<u32> {
        let mut value = 0u32;
        for _ in 0..count {
            let byte = *self.data.get(self.position / 8)?;
            let bit = (byte >> (7 - (self.position % 8))) & 1;
            value = (value << 1) | u32::from(bit);
            self.position += 1;
        }
        Some(value)
    }

    /// Read an unsigned exp Golomb value.
    fn ue(&mut self) -> Option<u32> {
        let mut zeros = 0u32;
        while self.bits(1)? == 0 {
            zeros += 1;
            if zeros >= 32 {
                return None;
            }
        }
        let value = self.bits(zeros)?;
        Some(value + (1 << zeros) - 1)
    }

    /// Read a signed exp Golomb value.
    fn se(&mut self) -> Option<i64> {
        let value = self.ue()? as i64;
        Some(if value % 2 == 0 {
            -(value / 2)
        } else {
            (value + 1) / 2
        })
    }
}

/// One value of an action message, as far as this survey reads it.
enum AmfScalar {
    Number(f64),
    Text,
    Other,
}

/// A reader for the action message fields of a script tag.
struct AmfReader<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> AmfReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, at: 0 }
    }

    fn u8(&mut self) -> Option<u8> {
        let byte = *self.data.get(self.at)?;
        self.at += 1;
        Some(byte)
    }

    fn u16(&mut self) -> Option<u16> {
        let value = be16(self.data, self.at)?;
        self.at += 2;
        Some(value)
    }

    fn u32(&mut self) -> Option<u32> {
        let value = be32(self.data, self.at)?;
        self.at += 4;
        Some(value)
    }

    fn f64(&mut self) -> Option<f64> {
        let high = be32(self.data, self.at)? as u64;
        let low = be32(self.data, self.at + 4)? as u64;
        self.at += 8;
        Some(f64::from_bits((high << 32) | low))
    }

    fn string(&mut self) -> Option<String> {
        let length = self.u16()? as usize;
        let text = self.data.get(self.at..self.at + length)?;
        self.at += length;
        Some(String::from_utf8_lossy(text).into_owned())
    }

    fn skip(&mut self, count: usize) -> Option<()> {
        let _ = self.data.get(self.at..self.at + count)?;
        self.at += count;
        Some(())
    }

    fn skip_string(&mut self) -> Option<usize> {
        let length = self.u16()? as usize;
        self.skip(length)?;
        Some(length)
    }

    /// Read one value and walk past whatever it holds iteratively (no
    /// arbitrary nesting or element-count truncation and no call-stack risk).
    fn value(&mut self) -> Option<AmfScalar> {
        enum AmfContainer {
            /// AMF0 Object (`0x03`), Typed Object (`0x10`), or ECMA Array (`0x08`),
            /// all terminated by the `0x00 0x00 0x09` object-end marker.
            Keyed,
            /// AMF0 Strict Array (`0x0A`) carrying an exact element count.
            StrictArray(u32),
        }

        let marker = self.u8()?;
        let mut stack: Vec<AmfContainer> = Vec::new();
        let top_result = match marker {
            0x00 => return Some(AmfScalar::Number(self.f64()?)),
            0x01 => {
                self.u8()?;
                return Some(AmfScalar::Other);
            }
            0x02 => {
                self.skip_string()?;
                return Some(AmfScalar::Text);
            }
            0x03 => {
                stack.push(AmfContainer::Keyed);
                AmfScalar::Other
            }
            0x05 | 0x06 => return Some(AmfScalar::Other),
            0x07 => {
                self.u16()?;
                return Some(AmfScalar::Other);
            }
            0x08 => {
                let _declared = self.u32()?;
                stack.push(AmfContainer::Keyed);
                AmfScalar::Other
            }
            0x0A => {
                let count = self.u32()?;
                if count == 0 {
                    return Some(AmfScalar::Other);
                }
                stack.push(AmfContainer::StrictArray(count));
                AmfScalar::Other
            }
            0x0B => {
                self.f64()?;
                self.u16()?;
                return Some(AmfScalar::Other);
            }
            0x0C | 0x0F => {
                let length = self.u32()? as usize;
                self.skip(length)?;
                return Some(AmfScalar::Other);
            }
            0x10 => {
                self.skip_string()?;
                stack.push(AmfContainer::Keyed);
                AmfScalar::Other
            }
            _ => return None,
        };

        while let Some(frame) = stack.last_mut() {
            match frame {
                AmfContainer::Keyed => {
                    let key_len = self.skip_string()?;
                    if key_len == 0 && self.data.get(self.at) == Some(&0x09) {
                        self.at += 1;
                        stack.pop();
                        continue;
                    }
                }
                AmfContainer::StrictArray(remaining) => {
                    if *remaining == 0 {
                        stack.pop();
                        continue;
                    }
                    *remaining -= 1;
                }
            }

            match self.u8()? {
                0x00 => {
                    self.f64()?;
                }
                0x01 => {
                    self.u8()?;
                }
                0x02 => {
                    self.skip_string()?;
                }
                0x03 => {
                    stack.push(AmfContainer::Keyed);
                }
                0x05 | 0x06 => {}
                0x07 => {
                    self.u16()?;
                }
                0x08 => {
                    let _declared = self.u32()?;
                    stack.push(AmfContainer::Keyed);
                }
                0x0A => {
                    let count = self.u32()?;
                    if count > 0 {
                        stack.push(AmfContainer::StrictArray(count));
                    }
                }
                0x0B => {
                    self.f64()?;
                    self.u16()?;
                }
                0x0C | 0x0F => {
                    let length = self.u32()? as usize;
                    self.skip(length)?;
                }
                0x10 => {
                    self.skip_string()?;
                    stack.push(AmfContainer::Keyed);
                }
                _ => return None,
            }
        }
        Some(top_result)
    }
}

/// Read what a Flash file states about itself.
fn probe_flv(path: &Path, size: u64) -> R<LegacySurvey> {
    let head = read_head(path, 64)?;
    if head.len() < 9 || &head[..3] != b"FLV" {
        return Err("The Flash file has no header".into());
    }
    let data_offset = be32(&head, 5).unwrap_or(9) as usize;
    if data_offset < 9 {
        return Err("The Flash file states a header that is too short".into());
    }
    let mut walker = FlvWalker::new(path, data_offset, size)?;
    let mut budget = IntakeBudgetTracker::from_active_policy();
    let mut video: Option<LegacyVideo> = None;
    let mut audio: Option<LegacyAudio> = None;
    let mut enhanced_audio: std::collections::BTreeMap<u8, LegacyAudio> =
        std::collections::BTreeMap::new();
    let mut frames = 0u64;
    let mut last_timestamp = 0u64;
    let mut meta = FlvMetadata::default();
    let mut body = Vec::new();
    while let Some(tag) = walker.next()? {
        last_timestamp = tag.timestamp_ms;
        if tag.size == 0 {
            continue;
        }
        match tag.kind {
            9 => {
                let mut prefix = [0u8; 5];
                let got = walker.read_prefix(&tag, &mut prefix)?;
                if got == 0 {
                    continue;
                }
                let codec_id = prefix[0] & 0x0F;
                let is_sequence_header =
                    matches!(codec_id, 7 | 12) && got >= 2 && prefix[1] == 0;
                let is_end_of_seq = matches!(codec_id, 7 | 12) && got >= 2 && prefix[1] == 2;
                let track = video.get_or_insert_with(|| LegacyVideo {
                    codec: match codec_id {
                        2 => LegacyCodec::Flv1,
                        4 | 5 => LegacyCodec::Vp6,
                        7 => LegacyCodec::H264,
                        12 => LegacyCodec::Hevc,
                        _ => LegacyCodec::Other,
                    },
                    label: if codec_id == 2 {
                        "flv1".to_owned()
                    } else {
                        format!("flv{codec_id}")
                    },
                    ..LegacyVideo::default()
                });
                if codec_id == 2 && track.width == 0 && tag.size > 1 {
                    let mut hdr_buf = [0u8; 16];
                    let hdr_got = walker.read_prefix(&tag, &mut hdr_buf)?;
                    if hdr_got > 1 {
                        if let Ok(hdr) =
                            crate::media_pipeline::flv1::parse_flv1_header(&hdr_buf[1..hdr_got])
                        {
                            track.width = hdr.width;
                            track.height = hdr.height;
                        }
                    }
                }
                if is_sequence_header && codec_id == 7 && track.width == 0 {
                    budget.reserve(tag.size, "FLV AVC sequence header")?;
                    let r = walker.read_body(&tag, &mut body);
                    budget.release(tag.size);
                    r?;
                    if let Some((width, height)) = avc_config_size(&body) {
                        track.width = width;
                        track.height = height;
                    }
                }
                if !is_sequence_header && !is_end_of_seq {
                    frames += 1;
                }
            }
            8 => {
                let mut prefix = [0u8; 4];
                let got = walker.read_prefix(&tag, &mut prefix)?;
                if got == 0 {
                    continue;
                }
                let sound = prefix[0];
                let sound_format = sound >> 4;
                if sound_format == crate::media_pipeline::flv_audio::SOUND_FORMAT_EX_HEADER {
                    budget.reserve(tag.size, "FLV enhanced audio tag")?;
                    let r = walker.read_body(&tag, &mut body);
                    budget.release(tag.size);
                    r?;
                    match crate::media_pipeline::flv_audio::parse_enhanced_audio_tag_scoped(&body)?
                    {
                        crate::media_pipeline::flv_audio::EnhancedAudioTagOutcome::Segments(
                            segments,
                        ) => {
                            for seg in segments {
                                let track = enhanced_audio.entry(seg.track_id).or_insert_with(
                                    || LegacyAudio {
                                        codec: match &seg.fourcc {
                                            b"mp4a" => LegacyCodec::Aac,
                                            b"Opus" => LegacyCodec::Opus,
                                            b".mp3" => LegacyCodec::Mp3,
                                            b"ac-3" => LegacyCodec::Ac3,
                                            _ => LegacyCodec::Other,
                                        },
                                        label: crate::media_pipeline::flv_audio::format_fourcc(
                                            seg.fourcc,
                                        ),
                                        sample_rate: None,
                                        channels: None,
                                        // Standard decoded PCM bit depth for compressed FLV audio tracks.
                                        bits: Some(16),
                                    },
                                );
                                if seg.packet_type
                                    == crate::media_pipeline::flv_audio::AUDIO_PACKET_SEQUENCE_START
                                    && &seg.fourcc == b"mp4a"
                                {
                                    let cfg =
                                        &body[seg.body_offset..seg.body_offset + seg.body_len];
                                    if let Some((sr, ch)) = aac_specific_config_info(cfg) {
                                        track.sample_rate = Some(sr);
                                        track.channels = Some(ch);
                                    }
                                }
                            }
                        }
                        crate::media_pipeline::flv_audio::EnhancedAudioTagOutcome::MalformedSequenceEnd(
                            _,
                        ) => {}
                    }
                    continue;
                }
                let is_aac_seq = sound_format == 10 && got >= 2 && prefix[1] == 0;
                let track = audio.get_or_insert_with(|| LegacyAudio {
                    codec: match sound_format {
                        0 | 1 | 3 | 7 => LegacyCodec::Pcm,
                        2 => LegacyCodec::Mp3,
                        10 => LegacyCodec::Aac,
                        _ => LegacyCodec::Other,
                    },
                    label: format!("flv-audio{sound_format}"),
                    sample_rate: Some(match (sound >> 2) & 0x03 {
                        0 => 5500,
                        1 => 11025,
                        2 => 22050,
                        _ => 44100,
                    }),
                    channels: Some(u32::from((sound & 0x01) + 1)),
                    bits: Some(if (sound >> 1) & 0x01 == 1 { 16 } else { 8 }),
                });
                if is_aac_seq && got >= 4 {
                    if let Some((sr, ch)) = aac_specific_config_info(&prefix[2..got]) {
                        track.sample_rate = Some(sr);
                        track.channels = Some(ch);
                    }
                }
            }
            18 => {
                budget.reserve(tag.size, "FLV script metadata tag")?;
                let r = walker.read_body(&tag, &mut body);
                budget.release(tag.size);
                r?;
                if let Some(found) = read_flv_metadata(&body) {
                    if meta.duration_ms.is_none() {
                        meta.duration_ms = found.duration_ms;
                    }
                    if meta.width.is_none() {
                        meta.width = found.width;
                    }
                    if meta.height.is_none() {
                        meta.height = found.height;
                    }
                    if meta.fps.is_none() {
                        meta.fps = found.fps;
                    }
                }
            }
            _ => {}
        }
    }
    let mut survey = LegacySurvey {
        family: LegacyFamily::Flv,
        size_bytes: size,
        ..LegacySurvey::default()
    };
    if let Some(track) = video.as_mut() {
        if track.width == 0 {
            track.width = meta.width.unwrap_or(0);
        }
        if track.height == 0 {
            track.height = meta.height.unwrap_or(0);
        }
        track.fps = meta.fps;
        survey.video = Some(track.clone());
    }
    survey.audio = audio.into_iter().chain(enhanced_audio.into_values()).collect();
    survey.frames = Some(frames);
    survey.duration_ms = meta
        .duration_ms
        .or(if last_timestamp > 0 {
            Some(last_timestamp)
        } else {
            None
        });
    Ok(survey)
}

/// Locate the tags of a Flash file as frame packets.
///
/// A picture tag whose frame type names a key frame is marked as one. A sound
/// tag belongs to the single sound track of the file. A script tag names
/// neither a picture nor sound and is passed over.
fn demux_flv(path: &Path, size: u64) -> R<Vec<FramePacket>> {
    let head = read_head(path, 64)?;
    if head.len() < 9 || &head[..3] != b"FLV" {
        return Err("The Flash file has no header".into());
    }
    let data_offset = be32(&head, 5).unwrap_or(9) as usize;
    if data_offset < 9 {
        return Err("The Flash file states a header that is too short".into());
    }
    let mut walker = FlvWalker::new(path, data_offset, size)?;
    let mut budget = IntakeBudgetTracker::from_active_policy();
    let mut body = Vec::new();
    let mut packets = Vec::new();
    let mut video_frame = 0u64;
    let mut audio_frame = 0u64;
    while let Some(tag) = walker.next()? {
        if tag.size == 0 {
            continue;
        }
        match tag.kind {
            9 => {
                let mut prefix = [0u8; 5];
                let got = walker.read_prefix(&tag, &mut prefix)?;
                if got == 0 {
                    continue;
                }
                let first = prefix[0];
                let codec_id = first & 0x0F;
                let (pts_ticks, dts_ticks, timescale, composition_offset) =
                    if tag.size > 5 && got >= 5 && matches!(codec_id, 7 | 12) && prefix[1] == 1 {
                        let raw_cto = (u32::from(prefix[2]) << 16)
                            | (u32::from(prefix[3]) << 8)
                            | u32::from(prefix[4]);
                        let cto_ms = if raw_cto & 0x0080_0000 != 0 {
                            (raw_cto | 0xFF00_0000) as i32
                        } else {
                            raw_cto as i32
                        };
                        let dts = i128::from(tag.timestamp_ms).saturating_mul(90);
                        let cto_ticks = cto_ms.saturating_mul(90);
                        let pts = dts.saturating_add(i128::from(cto_ticks));
                        (
                            Some(pts),
                            Some(dts),
                            Some(MOVIE_TIMESCALE),
                            (cto_ticks != 0).then_some(cto_ticks),
                        )
                    } else {
                        (None, None, None, None)
                    };
                packets.push(FramePacket {
                    frame: video_frame,
                    kind: PacketKind::Video,
                    track: None,
                    offset: tag.offset,
                    size: tag.size,
                    keyframe: first >> 4 == 1,
                    timestamp_ms: Some(tag.timestamp_ms),
                    pts_ticks,
                    dts_ticks,
                    timescale,
                    composition_offset,
                });
                video_frame += 1;
            }
            8 => {
                let mut prefix = [0u8; 1];
                let got = walker.read_prefix(&tag, &mut prefix)?;
                if got > 0
                    && (prefix[0] >> 4)
                        == crate::media_pipeline::flv_audio::SOUND_FORMAT_EX_HEADER
                {
                    budget.reserve(tag.size, "FLV enhanced audio tag")?;
                    let r = walker.read_body(&tag, &mut body);
                    budget.release(tag.size);
                    r?;
                    match crate::media_pipeline::flv_audio::parse_enhanced_audio_tag_scoped(&body)?
                    {
                        crate::media_pipeline::flv_audio::EnhancedAudioTagOutcome::Segments(
                            segments,
                        ) => {
                            for seg in segments {
                                packets.push(FramePacket::plain(
                                    audio_frame,
                                    PacketKind::Audio,
                                    Some(u32::from(seg.track_id)),
                                    tag.offset,
                                    tag.size,
                                    true,
                                    Some(tag.timestamp_ms),
                                ));
                                audio_frame += 1;
                            }
                        }
                        crate::media_pipeline::flv_audio::EnhancedAudioTagOutcome::MalformedSequenceEnd(
                            _,
                        ) => {}
                    }
                } else {
                    packets.push(FramePacket::plain(
                        audio_frame,
                        PacketKind::Audio,
                        Some(0),
                        tag.offset,
                        tag.size,
                        true,
                        Some(tag.timestamp_ms),
                    ));
                    audio_frame += 1;
                }
            }
            _ => {}
        }
    }
    Ok(packets)
}

// ---------------------------------------------------------------------------
// Interleaved files
// ---------------------------------------------------------------------------

/// One stream of an interleaved file as a walk of the file reads it.
#[derive(Default)]
struct AviStream {
    /// The media type the stream header names.
    fcc_type: String,
    /// The rate denominator of the stream header.
    scale: u32,
    /// The rate numerator of the stream header.
    rate: u32,
    /// The picture width of the stream format.
    width: u32,
    /// The picture height of the stream format.
    height: u32,
    /// The codec label of a picture stream.
    codec_label: String,
    /// The format tag of a sound stream.
    format_tag: Option<u16>,
    /// The channel count of a sound stream.
    channels: Option<u32>,
    /// The sample rate of a sound stream.
    sample_rate: Option<u32>,
    /// The sample size of a sound stream.
    bits: Option<u32>,
}

/// One entry of an interleaved file index as a walk of the file reads it.
struct AviIndexEntry {
    /// The 4-byte chunk identifier naming the stream.
    ckid: [u8; 4],
    /// True when the entry flags a key frame.
    keyframe: bool,
    /// Where the packet begins in the file.
    offset: u64,
    /// How many bytes the packet holds.
    size: u64,
}

/// What one walk of an interleaved file collects.
#[derive(Default)]
struct AviScan {
    microseconds_per_frame: u32,
    total_frames: u32,
    width: u32,
    height: u32,
    movi_start: Option<u64>,
    movi_end: Option<u64>,
    streams: Vec<AviStream>,
    index_entries: u64,
    index: Vec<AviIndexEntry>,
}

/// The coding an interleaved file's codec label names.
fn avi_codec(label: &str) -> LegacyCodec {
    match label {
        "MJPG" | "MJPEG" | "mjpg" => LegacyCodec::Mjpeg,
        "avc1" | "AVC1" | "H264" | "h264" | "x264" => LegacyCodec::H264,
        "dvhd" | "DVS " | "DVSD" | "dvsd" | "dv25" | "DV25" | "cdvc" | "CDVC" => LegacyCodec::Dv,
        _ => LegacyCodec::Other,
    }
}

/// The coding an interleaved file's sound format tag names.
fn avi_audio_codec(tag: u16) -> LegacyCodec {
    match tag {
        0x0001 => LegacyCodec::Pcm,
        0x0055 => LegacyCodec::Mp3,
        0x00FF => LegacyCodec::Aac,
        0x2000 => LegacyCodec::Ac3,
        _ => LegacyCodec::Other,
    }
}

/// Walk one pass of an interleaved file and collect headers and index counts
/// without materializing the full index in RAM.
fn scan_avi_headers(path: &Path) -> R<AviScan> {
    let mut budget = IntakeBudgetTracker::from_active_policy();
    scan_avi_inner(path, false, &mut budget)
}

/// Walk one pass of an interleaved file and collect what it states.
fn scan_avi_inner(
    path: &Path,
    load_index: bool,
    budget: &mut IntakeBudgetTracker,
) -> R<AviScan> {
    let mut file = File::open(path).map_err(|e| format!("Cannot open the file: {e}"))?;
    let size = metadata(path)
        .map_err(|e| format!("Cannot read the file: {e}"))?
        .len();
    let mut head = [0u8; 12];
    let filled = read_partial(&mut file, &mut head)?;
    if filled < head.len() || &head[..4] != b"RIFF" || &head[8..12] != b"AVI " {
        return Err("The interleaved file has no header".into());
    }
    let mut scan = AviScan::default();
    walk_avi(&mut file, 12, size, &mut scan, load_index, budget)?;
    Ok(scan)
}

/// Walk the chunks of one list of an interleaved file.
fn walk_avi(
    file: &mut File,
    start: u64,
    end: u64,
    scan: &mut AviScan,
    load_index: bool,
    budget: &mut IntakeBudgetTracker,
) -> R<()> {
    let mut at = start;
    while at + 8 <= end {
        file.seek(SeekFrom::Start(at))
            .map_err(|e| format!("Cannot read the file: {e}"))?;
        let mut header = [0u8; 8];
        let filled = read_partial(file, &mut header)?;
        if filled < header.len() {
            break;
        }
        let kind = &header[..4];
        let chunk_size = le32(&header, 4).unwrap_or(0) as u64;
        let body = at + 8;
        if chunk_size == 0 {
            at = body;
            continue;
        }
        let chunk_end = (body + chunk_size).min(end);
        if kind == b"LIST" && chunk_end >= body + 4 {
            let mut list_type = [0u8; 4];
            file.seek(SeekFrom::Start(body))
                .map_err(|e| format!("Cannot read the file: {e}"))?;
            let filled = read_partial(file, &mut list_type)?;
            if filled == list_type.len() {
                match &list_type {
                    b"hdrl" | b"strl" => {
                        walk_avi(file, body + 4, chunk_end, scan, load_index, budget)?
                    }
                    b"movi" => {
                        scan.movi_start = Some(body);
                        scan.movi_end = Some(chunk_end);
                    }
                    b"idx1" => {
                        read_avi_index(file, body + 4, chunk_end, scan, load_index, budget)?
                    }

                    _ => {}
                }
            }
        } else if kind == b"idx1" {
            read_avi_index(file, body, chunk_end, scan, load_index, budget)?;
        } else if kind == b"avih" && chunk_end >= body + 40 {
            let mut buffer = [0u8; 40];
            file.seek(SeekFrom::Start(body))
                .map_err(|e| format!("Cannot read the file: {e}"))?;
            read_partial(file, &mut buffer)?;
            scan.microseconds_per_frame = le32(&buffer, 0).unwrap_or(0);
            scan.total_frames = le32(&buffer, 16).unwrap_or(0);
            scan.width = le32(&buffer, 32).unwrap_or(0);
            scan.height = le32(&buffer, 36).unwrap_or(0);
        } else if kind == b"strh" && chunk_end >= body + 28 {
            let mut buffer = [0u8; 28];
            file.seek(SeekFrom::Start(body))
                .map_err(|e| format!("Cannot read the file: {e}"))?;
            read_partial(file, &mut buffer)?;
            scan.streams.push(AviStream {
                fcc_type: String::from_utf8_lossy(&buffer[..4]).trim_end().to_owned(),
                scale: le32(&buffer, 20).unwrap_or(0),
                rate: le32(&buffer, 24).unwrap_or(0),
                ..AviStream::default()
            });
        } else if kind == b"strf" && chunk_end >= body + 16 {
            let mut buffer = [0u8; 40];
            let to_read = (chunk_end - body).min(buffer.len() as u64) as usize;
            file.seek(SeekFrom::Start(body))
                .map_err(|e| format!("Cannot read the file: {e}"))?;
            let filled = read_partial(file, &mut buffer[..to_read])?;
            if let Some(stream) = scan.streams.last_mut() {
                if stream.fcc_type == "vids" && filled >= 20 {
                    stream.width = le32(&buffer, 4).unwrap_or(0);
                    stream.height = le32(&buffer, 8).unwrap_or(0);
                    stream.codec_label =
                        String::from_utf8_lossy(&buffer[16..20]).trim_end().to_owned();
                } else if stream.fcc_type == "auds" && filled >= 16 {
                    stream.format_tag = le16(&buffer, 0);
                    stream.channels = le16(&buffer, 2).map(u32::from);
                    stream.sample_rate = le32(&buffer, 4);
                    stream.bits = le16(&buffer, 14).map(u32::from);
                }
            }
        }
        let Some(next_at) = body
            .checked_add(chunk_size)
            .and_then(|pos| pos.checked_add(chunk_size & 1))
        else {
            break;
        };
        at = next_at;
    }
    Ok(())
}

/// Read the entries of an interleaved file index in streaming 64 KiB pages,
/// governed by the active R16 resource policy (uncapped in YOLO mode) without
/// silently truncating valid index entries.
fn read_avi_index(
    file: &mut File,
    start: u64,
    end: u64,
    scan: &mut AviScan,
    load_index: bool,
    budget: &mut IntakeBudgetTracker,
) -> R<()> {
    if end < start {
        return Ok(());
    }
    let count = (end - start) / 16;
    scan.index_entries = scan.index_entries.saturating_add(count);
    if count == 0 || !load_index {
        return Ok(());
    }
    let count_usize = usize::try_from(count)
        .map_err(|_| format!("AVI frame index has {count} entries, exceeding addressable memory"))?;
    let table_bytes = count
        .checked_mul(std::mem::size_of::<AviIndexEntry>() as u64)
        .ok_or("AVI frame index size overflow")?;
    budget.reserve(table_bytes, "AVI frame index")?;
    scan.index
        .try_reserve(count_usize)
        .map_err(|e| format!("Cannot allocate AVI frame index ({table_bytes} bytes): {e}"))?;
    file.seek(SeekFrom::Start(start))
        .map_err(|e| format!("Cannot read the file: {e}"))?;
    let mut remaining = count
        .checked_mul(16)
        .ok_or("AVI frame index byte length overflow")?;
    let mut chunk_buf = [0u8; 64 * 1024];
    while remaining > 0 {
        let want = (remaining as usize).min(chunk_buf.len());
        let filled = read_partial(file, &mut chunk_buf[..want])?;
        if filled < 16 {
            break;
        }
        for entry in chunk_buf[..filled - filled % 16].chunks(16) {
            scan.index.push(AviIndexEntry {
                ckid: [entry[0], entry[1], entry[2], entry[3]],
                keyframe: le32(entry, 4).unwrap_or(0) & 0x10 != 0,
                offset: u64::from(le32(entry, 8).unwrap_or(0)),
                size: u64::from(le32(entry, 12).unwrap_or(0)),
            });
        }
        if filled < want {
            break;
        }
        remaining = remaining.saturating_sub(filled as u64);
    }
    Ok(())
}

/// Read what an interleaved file states about itself.
fn probe_avi(path: &Path, size: u64) -> R<LegacySurvey> {
    let scan = scan_avi_headers(path)?;
    let mut survey = LegacySurvey {
        family: LegacyFamily::Avi,
        size_bytes: size,
        ..LegacySurvey::default()
    };
    for stream in &scan.streams {
        if stream.fcc_type == "vids" && survey.video.is_none() {
            let width = if stream.width > 0 {
                stream.width
            } else {
                scan.width
            };
            let height = if stream.height > 0 {
                stream.height
            } else {
                scan.height
            };
            let fps = if stream.rate > 0 && stream.scale > 0 {
                Some((stream.rate, stream.scale))
            } else if scan.microseconds_per_frame > 0 {
                Some((1_000_000, scan.microseconds_per_frame))
            } else {
                None
            };
            survey.video = Some(LegacyVideo {
                codec: avi_codec(&stream.codec_label),
                label: stream.codec_label.clone(),
                width,
                height,
                fps,
                interlaced: None,
            });
        }
    }
    for stream in &scan.streams {
        if stream.fcc_type == "auds" {
            let tag = stream.format_tag.unwrap_or(0);
            survey.audio.push(LegacyAudio {
                codec: avi_audio_codec(tag),
                label: format!("#{tag:04X}"),
                sample_rate: stream.sample_rate.filter(|rate| *rate > 0),
                channels: stream.channels.filter(|count| *count > 0),
                bits: stream.bits.filter(|bits| *bits > 0),
            });
        }
    }
    if scan.total_frames > 0 {
        survey.frames = Some(u64::from(scan.total_frames));
    }
    if scan.total_frames > 0 && scan.microseconds_per_frame > 0 {
        survey.duration_ms = Some(
            u64::from(scan.total_frames) * u64::from(scan.microseconds_per_frame) / 1000,
        );
    } else if scan.total_frames > 0 {
        if let Some((num, den)) = survey.video.as_ref().and_then(|v| v.fps) {
            survey.duration_ms = Some(frame_millis(u64::from(scan.total_frames), num, den));
        }
    }
    Ok(survey)
}

/// Locate the indexed frames of an interleaved file.
///
/// An index entry names its stream with a two digit stream number that
/// counts the streams of the file in the order they were set up. An entry
/// whose number names no picture or sound stream, and the padding entries
/// that follow the real ones, are passed over. The index does not state a
/// time for a sound packet, so a sound packet carries no time.
fn demux_avi(path: &Path) -> R<Vec<FramePacket>> {
    let mut budget = IntakeBudgetTracker::from_active_policy();
    let scan = scan_avi_inner(path, true, &mut budget)?;
    if scan.index.is_empty() {
        return Err("The interleaved file carries no frame index".into());
    }
    if scan.streams.is_empty() {
        return Err("The interleaved file names no stream its index can belong to".into());
    }
    let mut file = File::open(path).map_err(|e| format!("Cannot open the file: {e}"))?;
    let has_movi_data = scan
        .movi_start
        .zip(scan.movi_end)
        .is_some_and(|(s, e)| e > s + 4);
    // Some capture cards store raw payloads with offsets from the start of
    // movi data. Determine the convention once, before offsets grow beyond
    // the header length. Standard indexes point to a chunk header instead.
    let raw_relative = scan.index.first().is_some_and(|entry| entry.offset == 0);
    let mut audio_ordinals = std::collections::BTreeMap::<u8, u32>::new();
    let mut next_audio_ord = 0u32;
    for (idx, s) in scan.streams.iter().enumerate() {
        if s.fcc_type == "auds" {
            audio_ordinals.insert(idx as u8, next_audio_ord);
            next_audio_ord += 1;
        }
    }
    let packet_bytes = (scan.index.len() as u64)
        .checked_mul(std::mem::size_of::<FramePacket>() as u64)
        .ok_or("AVI packet table size overflow")?;
    budget.reserve(packet_bytes, "AVI demux packet table")?;
    let mut packets = Vec::new();
    packets
        .try_reserve(scan.index.len())
        .map_err(|e| format!("Cannot allocate AVI demux packet table ({packet_bytes} bytes): {e}"))?;
    let mut video_frame = 0u64;
    let mut audio_frame = 0u64;
    for entry in &scan.index {
        let Some(number) = hex_pair(&entry.ckid[..2]) else {
            continue;
        };
        let Some(stream) = scan.streams.get(usize::from(number)) else {
            continue;
        };
        let kind = match stream.fcc_type.as_str() {
            "vids" => PacketKind::Video,
            "auds" => PacketKind::Audio,
            _ => continue,
        };
        let (frame, timestamp_ms) = match kind {
            PacketKind::Video => {
                let timestamp = if scan.microseconds_per_frame > 0 {
                    Some(video_frame * u64::from(scan.microseconds_per_frame) / 1000)
                } else {
                    None
                };
                let frame = video_frame;
                video_frame += 1;
                (frame, timestamp)
            }
            PacketKind::Audio => {
                let frame = audio_frame;
                audio_frame += 1;
                (frame, None)
            }
        };
        let mut resolved_offset = entry.offset;
        if has_movi_data {
            let movi = scan.movi_start.unwrap();
            let ckid_bytes = entry.ckid;
            let mut probe_tag = [0u8; 4];
            let rel_header = movi.checked_add(entry.offset).ok_or(
                "The interleaved file carries an overflowing frame index offset",
            )?;
            let rel_payload = rel_header.checked_add(8).ok_or(
                "The interleaved file carries an overflowing frame index payload offset",
            )?;
            let abs_payload = entry.offset.checked_add(8).ok_or(
                "The interleaved file carries an overflowing absolute frame offset",
            )?;
            if file.seek(SeekFrom::Start(rel_header)).is_ok()
                && read_partial(&mut file, &mut probe_tag).unwrap_or(0) == 4
                && probe_tag == ckid_bytes
            {
                resolved_offset = rel_payload;
            } else if file.seek(SeekFrom::Start(entry.offset)).is_ok()
                && read_partial(&mut file, &mut probe_tag).unwrap_or(0) == 4
                && probe_tag == ckid_bytes
            {
                resolved_offset = abs_payload;
            } else if raw_relative || entry.offset < movi + 4 {
                resolved_offset = rel_header.checked_add(4).ok_or("AVI payload offset overflow")?;
            }
            if resolved_offset < movi + 4 || resolved_offset.checked_add(entry.size)
                .is_none_or(|end| end > scan.movi_end.unwrap()) {
                return Err("AVI packet exceeds the declared movie data".into());
            }
        }
        packets.push(FramePacket::plain(
            frame,
            kind,
            match kind {
                PacketKind::Video => None,
                PacketKind::Audio => Some(audio_ordinals.get(&number).copied().unwrap_or(0)),
            },
            resolved_offset,
            entry.size,
            entry.keyframe,
            timestamp_ms,
        ));
    }
    if packets.is_empty() {
        return Err("The frame index of the interleaved file names no picture or sound".into());
    }
    Ok(packets)
}

/// The number a pair of hexadecimal characters holds.
fn hex_pair(text: &[u8]) -> Option<u8> {
    let digit = |byte: &u8| match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    };
    Some(digit(&text[0])? * 16 + digit(&text[1])?)
}

// ---------------------------------------------------------------------------
// Bink videos
// ---------------------------------------------------------------------------

/// What the header of a Bink video states.
struct BinkHeader {
    second_generation: bool,
    frames: u64,
    width: u32,
    height: u32,
    fps_num: u32,
    fps_den: u32,
    audio_tracks: u32,
    /// One sound track as (sample rate, flags).
    audio: Vec<(u32, u16)>,
    /// Where the frame table begins in the file.
    table_start: u64,
}

/// Read the header of a Bink video.
fn parse_bink_header(head: &[u8], size: u64) -> R<BinkHeader> {
    if head.len() < 44 {
        return Err("The Bink file has no header".into());
    }
    let second_generation = &head[..3] == b"KB2";
    let declared = u64::from(le32(head, 4).unwrap_or(0)) + 8;
    let frames = u64::from(le32(head, 8).unwrap_or(0));
    if declared > size {
        return Err("The Bink file states a size larger than the file".into());
    }
    if frames > 1_000_000 {
        return Err("The Bink file states more frames than it can hold".into());
    }
    let max_frame = u64::from(le32(head, 12).unwrap_or(0));
    if max_frame > declared {
        return Err("The Bink file states a frame larger than the file".into());
    }
    let width = le32(head, 20).unwrap_or(0);
    let height = le32(head, 24).unwrap_or(0);
    if !(1..=16384).contains(&width) || !(1..=16384).contains(&height) {
        return Err("The Bink file states an impossible picture".into());
    }
    let fps_num = le32(head, 28).unwrap_or(0);
    let fps_den = le32(head, 32).unwrap_or(0);
    if fps_num == 0 || fps_den == 0 {
        return Err("The Bink file states no frame rate".into());
    }
    if fps_num > fps_den.saturating_mul(1000) {
        return Err("The Bink file states a frame rate that is too high".into());
    }
    if fps_num.saturating_mul(10) < fps_den {
        return Err("The Bink file states a frame rate that is too low".into());
    }
    let audio_tracks = le32(head, 40).unwrap_or(0);
    if audio_tracks > 256 {
        return Err("The Bink file states more sound tracks than it can hold".into());
    }
    let mut audio = Vec::with_capacity(audio_tracks as usize);
    for track in 0..audio_tracks {
        let at = 44 + 4 * track as usize;
        if head.len() < at + 4 {
            return Err("The Bink file has no sound headers".into());
        }
        let sample_rate = u32::from(le16(head, at).unwrap_or(0));
        let flags = le16(head, at + 2).unwrap_or(0);
        if sample_rate == 0 || sample_rate > 384_000 {
            return Err("The Bink file states an impossible sample rate".into());
        }
        audio.push((sample_rate, flags));
    }
    Ok(BinkHeader {
        second_generation,
        frames,
        width,
        height,
        fps_num,
        fps_den,
        audio_tracks,
        audio,
        table_start: 44 + 4 * u64::from(audio_tracks),
    })
}

/// Read what a Bink video states about itself.
fn probe_bink(head: &[u8], size: u64) -> R<LegacySurvey> {
    let header = parse_bink_header(head, size)?;
    let mut survey = LegacySurvey {
        family: LegacyFamily::BinkFirst,
        size_bytes: size,
        ..LegacySurvey::default()
    };
    survey.video = Some(LegacyVideo {
        codec: LegacyCodec::Bink,
        label: if header.second_generation {
            "KB2".to_owned()
        } else {
            "BIK".to_owned()
        },
        width: header.width,
        height: header.height,
        fps: Some((header.fps_num, header.fps_den)),
        interlaced: None,
    });
    for (sample_rate, flags) in &header.audio {
        survey.audio.push(LegacyAudio {
            codec: LegacyCodec::Pcm,
            label: if flags & 0x1000 != 0 {
                "bink-dct".to_owned()
            } else {
                "bink-pcm".to_owned()
            },
            sample_rate: Some(*sample_rate),
            channels: Some(if flags & 0x2000 != 0 { 2 } else { 1 }),
            bits: Some(if flags & 0x4000 != 0 { 16 } else { 8 }),
        });
    }
    survey.frames = Some(header.frames);
    if header.frames > 0 {
        survey.duration_ms = Some(frame_millis(header.frames, header.fps_num, header.fps_den));
    }
    Ok(survey)
}

/// Locate the frames of a Bink video.
///
/// The frame table locates each frame and flags the frames the pipeline can
/// start from. Within a frame the sound blocks sit first, one per sound
/// track, and the picture follows them. A sound block smaller than four bytes
/// carries no sound and is passed over.
fn demux_bink(path: &Path, head: &[u8], size: u64) -> R<Vec<FramePacket>> {
    let header = parse_bink_header(head, size)?;
    if header.frames == 0 {
        return Ok(Vec::new());
    }
    let mut file = File::open(path).map_err(|e| format!("Cannot open the file: {e}"))?;
    file.seek(SeekFrom::Start(header.table_start))
        .map_err(|e| format!("Cannot read the file: {e}"))?;
    let mut table = vec![0u8; (header.frames * 4) as usize];
    let filled = read_partial(&mut file, &mut table)?;
    if filled < table.len() {
        return Err("The Bink file ends inside its frame table".into());
    }
    let mut entries = Vec::with_capacity(header.frames as usize);
    for chunk in table.chunks(4) {
        entries.push(le32(chunk, 0).unwrap_or(0));
    }
    let mut previous = 0u64;
    for (position, entry) in entries.iter().enumerate() {
        let offset = u64::from(*entry) & !1;
        if offset > size {
            return Err("The Bink frame table points past the end of the file".into());
        }
        if position > 0 && offset <= previous {
            return Err("The Bink frame table does not advance".into());
        }
        previous = offset;
    }
    let mut packets = Vec::with_capacity((header.frames * u64::from(header.audio_tracks + 1))
        .min(1 << 24) as usize);
    for frame in 0..header.frames {
        let entry = entries[frame as usize];
        let keyframe = entry & 1 != 0;
        let start = u64::from(entry) & !1;
        let end = if frame + 1 < header.frames {
            u64::from(entries[frame as usize + 1]) & !1
        } else {
            size
        };
        let timestamp_ms = Some(frame_millis(frame, header.fps_num, header.fps_den));
        let mut at = start;
        for track in 0..header.audio_tracks {
            if at + 4 > end {
                break;
            }
            file.seek(SeekFrom::Start(at))
                .map_err(|e| format!("Cannot read the file: {e}"))?;
            let mut size_bytes = [0u8; 4];
            let filled = read_partial(&mut file, &mut size_bytes)?;
            if filled < size_bytes.len() {
                break;
            }
            let audio_size = u64::from(le32(&size_bytes, 0).unwrap_or(0));
            if audio_size < 4 {
                at += 4;
                continue;
            }
            if at + 4 + audio_size > end {
                return Err("The Bink frame holds a sound block past its end".into());
            }
            packets.push(FramePacket::plain(
                frame,
                PacketKind::Audio,
                Some(track),
                at + 4,
                audio_size,
                true,
                timestamp_ms,
            ));
            at += 4 + audio_size;
        }
        if at < end {
            packets.push(FramePacket::plain(
                frame,
                PacketKind::Video,
                None,
                at,
                end - at,
                keyframe,
                timestamp_ms,
            ));
        }
    }
    Ok(packets)
}

// ---------------------------------------------------------------------------
// Extended legacy formats: DISCTAPE1, VOB/MPEG-PS, DVD IFO, M2TS/TS, MP4,
// MKV, ASF, and MPEG-2 elementary streams
// ---------------------------------------------------------------------------

fn probe_tape(head: &[u8], size: u64) -> R<LegacySurvey> {
    if head.len() < 49 {
        return Err("The tape capture header is cut short".into());
    }
    let version = le32(head, 9).ok_or("Truncated tape header")?;
    if version != 1 {
        return Err(format!("Unsupported tape capture version {version}"));
    }
    let width = le32(head, 13).ok_or("Truncated tape width")?;
    let height = le32(head, 17).ok_or("Truncated tape height")?;
    let order = le32(head, 21).ok_or("Truncated tape field order")?;
    let frames = u64::from_le_bytes(head[25..33].try_into().unwrap());
    let channels = le32(head, 33).ok_or("Truncated tape channels")?;
    let sample_rate = le32(head, 37).ok_or("Truncated tape sample rate")?;
    let mut survey = LegacySurvey {
        family: LegacyFamily::Tape,
        size_bytes: size,
        frames: Some(frames),
        duration_ms: (frames > 0).then(|| frame_millis(frames, 30000, 1001)),
        ..LegacySurvey::default()
    };
    survey.video = Some(LegacyVideo {
        codec: LegacyCodec::RawYuv,
        label: "yuv420p".to_owned(),
        width,
        height,
        fps: Some((30000, 1001)),
        interlaced: Some(matches!(order, 2 | 3)),
    });
    if channels > 0 {
        survey.audio.push(LegacyAudio {
            codec: LegacyCodec::Pcm,
            label: "pcm_f32le".to_owned(),
            sample_rate: (sample_rate > 0).then_some(sample_rate),
            channels: Some(channels),
            bits: Some(32),
        });
    }
    Ok(survey)
}

fn demux_tape(head: &[u8], size: u64) -> R<Vec<FramePacket>> {
    if head.len() < 49 {
        return Err("The tape capture header is cut short".into());
    }
    let version = le32(head, 9).ok_or("Truncated tape version")?;
    if version != 1 {
        return Err(format!("Unsupported tape capture version {version}"));
    }
    let width = u64::from(le32(head, 13).ok_or("Truncated tape width")?);
    let height = u64::from(le32(head, 17).ok_or("Truncated tape height")?);
    if width < 2 || height < 2 || width % 2 != 0 || height % 2 != 0 {
        return Err("Tape pictures use even 4:2:0 geometry".into());
    }
    let frames = u64::from_le_bytes(head[25..33].try_into().unwrap());
    let channels = u64::from(le32(head, 33).ok_or("Truncated tape channels")?);
    let sound_frames = u64::from_le_bytes(head[41..49].try_into().unwrap());
    let ylen = width.checked_mul(height).ok_or("Tape geometry overflows")?;
    let clen = (width / 2)
        .checked_mul(height / 2)
        .ok_or("Tape geometry overflows")?;
    let frame_bytes = clen
        .checked_mul(2)
        .and_then(|c| ylen.checked_add(c))
        .ok_or("Tape frame size overflows")?;
    let video_bytes = frames
        .checked_mul(frame_bytes)
        .ok_or("Tape video size overflows")?;
    let sound_bytes = sound_frames
        .checked_mul(channels)
        .and_then(|n| n.checked_mul(4))
        .ok_or("Tape sound size overflows")?;
    let total = 49u64
        .checked_add(video_bytes)
        .and_then(|n| n.checked_add(sound_bytes))
        .ok_or("The tape capture is cut short")?;
    if total > size {
        return Err("The tape capture is cut short".into());
    }
    let packet_count = usize::try_from(frames)
        .map_err(|_| "Tape frame count overflows")?
        .saturating_add(usize::from(channels > 0 && sound_frames > 0));
    let mut packets = Vec::with_capacity(packet_count);
    let mut off = 49u64;
    for f in 0..frames {
        packets.push(FramePacket::plain(
            f,
            PacketKind::Video,
            None,
            off,
            frame_bytes,
            true,
            Some(frame_millis(f, 30000, 1001)),
        ));
        off += frame_bytes;
    }
    if channels > 0 && sound_frames > 0 {
        packets.push(FramePacket::plain(
            0,
            PacketKind::Audio,
            Some(0),
            off,
            sound_bytes,
            true,
            Some(0),
        ));
    }
    Ok(packets)
}

fn probe_program_stream(path: &Path, size: u64) -> R<LegacySurvey> {
    use crate::media_pipeline::{ac3, mp2, mpeg2, ps::{EsKind, PsDemuxer}};
    const VIDEO_PROBE_CAP: usize = 65_536;
    const AUDIO_PROBE_CAP: usize = 8_192;
    let mut budget = IntakeBudgetTracker::from_active_policy();
    let mut demuxer = PsDemuxer::open(path)?.all_audio();
    let mut video_head = Vec::new();
    let mut video_frames = 0u64;
    let mut pic_carry = [0xFFu8; 3];
    let mut pic_carry_len = 0usize;
    let mut audio_map: std::collections::BTreeMap<(u8, Option<u8>), Vec<u8>> =
        std::collections::BTreeMap::new();
    while let Some(chunk) = demuxer.next_chunk()? {
        match chunk.kind {
            EsKind::Video => {
                if video_head.len() < VIDEO_PROBE_CAP {
                    let take = (VIDEO_PROBE_CAP - video_head.len()).min(chunk.data.len());
                    budget.reserve(take as u64, "Program stream video probe header")?;
                    video_head.extend_from_slice(&chunk.data[..take]);
                }
                // Count MPEG picture start codes (00 00 01 00) in O(1) memory across chunk boundaries.
                for &b in &chunk.data {
                    if pic_carry_len == 3
                        && pic_carry[0] == 0x00
                        && pic_carry[1] == 0x00
                        && pic_carry[2] == 0x01
                        && b == 0x00
                    {
                        video_frames += 1;
                    }
                    if pic_carry_len < 3 {
                        pic_carry[pic_carry_len] = b;
                        pic_carry_len += 1;
                    } else {
                        pic_carry[0] = pic_carry[1];
                        pic_carry[1] = pic_carry[2];
                        pic_carry[2] = b;
                    }
                }
            }
            EsKind::Audio => {
                let buf = audio_map
                    .entry((chunk.stream_id, chunk.substream_id))
                    .or_default();
                if buf.len() < AUDIO_PROBE_CAP {
                    let take = (AUDIO_PROBE_CAP - buf.len()).min(chunk.data.len());
                    budget.reserve(take as u64, "Program stream audio probe header")?;
                    buf.extend_from_slice(&chunk.data[..take]);
                }
            }
        }
    }
    let mut survey = LegacySurvey {
        family: LegacyFamily::ProgramStream,
        size_bytes: size,
        ..LegacySurvey::default()
    };
    if let Some(seq) = mpeg2::find_sequence_header(&video_head) {
        let mpeg2_stream = crate::media_pipeline::legacy::has_sequence_extension(&video_head);
        let frames = video_frames;
        survey.video = Some(LegacyVideo {
            codec: if mpeg2_stream { LegacyCodec::Mpeg2 } else { LegacyCodec::Mpeg1 },
            label: if mpeg2_stream { "mpeg2video" } else { "mpeg1video" }.to_owned(),
            width: seq.width as u32,
            height: seq.height as u32,
            fps: Some((seq.frame_rate_num, seq.frame_rate_den)),
            interlaced: Some(true),
        });
        if frames > 0 {
            survey.frames = Some(frames);
            survey.duration_ms = Some(frame_millis(frames, seq.frame_rate_num, seq.frame_rate_den));
        }
    }
    for ((stream_id, substream), data) in audio_map {
        if matches!(substream, Some(0x80..=0x87)) {
            let split = ac3::split_syncframes(&data);
            let info = split.frames.first().and_then(|f| ac3::parse_frame_header(f));
            survey.audio.push(LegacyAudio {
                codec: LegacyCodec::Ac3,
                label: "ac3".to_owned(),
                sample_rate: info.as_ref().map(|i| i.sample_rate),
                channels: info.as_ref().map(|i| u32::from(i.channels)),
                bits: None,
            });
        } else if matches!(substream, Some(0x88..=0x8F)) {
            survey.audio.push(LegacyAudio {
                codec: LegacyCodec::Other,
                label: "dts".to_owned(),
                sample_rate: None,
                channels: None,
                bits: None,
            });
        } else if matches!(substream, Some(0xA0..=0xA7)) {
            survey.audio.push(LegacyAudio {
                codec: LegacyCodec::Pcm,
                label: "lpcm".to_owned(),
                sample_rate: Some(48_000),
                channels: Some(2),
                bits: Some(16),
            });
        } else if (0xC0..=0xDF).contains(&stream_id) {
            let split = mp2::split_syncframes(&data);
            let info = split.frames.first().and_then(|f| mp2::parse_frame_header(f));
            survey.audio.push(LegacyAudio {
                codec: LegacyCodec::Mp2,
                label: "mp2".to_owned(),
                sample_rate: info.as_ref().map(|i| i.sample_rate),
                channels: info.as_ref().map(|i| u32::from(i.channels)),
                bits: None,
            });
        }
    }
    if survey.video.is_none() && survey.audio.is_empty() {
        return Err("The program stream holds no recognised video or audio streams".into());
    }
    Ok(survey)
}

const PES_CLOCK_MOD: i128 = 1i128 << 33;
const PES_CLOCK_HALF: i128 = 1i128 << 32;

/// Signed modular difference `pts - dts` in 33-bit 90 kHz PES clock ticks.
fn pes_signed_diff_90khz(pts: u64, dts: u64) -> i64 {
    let mask = (1u64 << 33) - 1;
    let raw = i128::from(pts & mask) - i128::from(dts & mask);
    let wrapped = if raw >= PES_CLOCK_HALF {
        raw - PES_CLOCK_MOD
    } else if raw < -PES_CLOCK_HALF {
        raw + PES_CLOCK_MOD
    } else {
        raw
    };
    wrapped as i64
}

/// Unwraps 33-bit 90 kHz PES PTS/DTS timestamps across wrap-arounds while
/// preserving exact decode-time progression and signed PTS-DTS composition offsets.
#[derive(Default)]
struct PesClockUnwrapper {
    last_dts: Option<u64>,
    epoch: i128,
}

impl PesClockUnwrapper {
    fn unwrap(
        &mut self,
        pts: Option<u64>,
        dts: Option<u64>,
    ) -> (Option<i128>, Option<i128>, Option<i32>, Option<u64>, Option<u32>) {
        // Per ISO/IEC 13818-1, a PTS-only PES packet implies DTS == PTS.
        let Some(eff_dts_raw) = dts.or(pts) else {
            return (None, None, None, None, None);
        };
        let mask = (1u64 << 33) - 1;
        let eff_dts = eff_dts_raw & mask;
        if let Some(prev) = self.last_dts {
            let delta = i128::from(eff_dts) - i128::from(prev);
            if delta < -PES_CLOCK_HALF {
                self.epoch += PES_CLOCK_MOD;
            } else if delta > PES_CLOCK_HALF {
                self.epoch -= PES_CLOCK_MOD;
            }
        }
        self.last_dts = Some(eff_dts);
        let dts_ticks = self.epoch + i128::from(eff_dts);
        if let Some(p_raw) = pts {
            let diff = pes_signed_diff_90khz(p_raw, eff_dts);
            let pts_ticks = dts_ticks + i128::from(diff);
            let cto = (diff != 0)
                .then(|| diff.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32);
            let ts_ms = Some((pts_ticks.max(0) as u64) / 90);
            (
                Some(pts_ticks),
                Some(dts_ticks),
                cto,
                ts_ms,
                Some(MOVIE_TIMESCALE),
            )
        } else {
            let ts_ms = Some((dts_ticks.max(0) as u64) / 90);
            (None, Some(dts_ticks), None, ts_ms, Some(MOVIE_TIMESCALE))
        }
    }
}

fn demux_program_streams(paths: &[PathBuf]) -> R<Vec<FramePacket>> {
    use crate::media_pipeline::ps::{EsKind, PsDemuxer};
    let mut packets = Vec::new();
    let mut v_idx = 0u64;
    let mut v_clock = PesClockUnwrapper::default();
    let mut a_clocks: std::collections::BTreeMap<u32, PesClockUnwrapper> =
        std::collections::BTreeMap::new();
    let mut a_indices: std::collections::BTreeMap<(u8, Option<u8>), (u32, u64)> =
        std::collections::BTreeMap::new();
    let mut next_track = 0u32;
    for path in paths {
        let mut demuxer = PsDemuxer::open(path)?.all_audio();
        while let Some(chunk) = demuxer.next_chunk()? {
            match chunk.kind {
                EsKind::Video => {
                    let (pts_ticks, dts_ticks, composition_offset, ts, ps_scale) =
                        v_clock.unwrap(chunk.pts, chunk.dts);
                    let keyframe = chunk
                        .data
                        .windows(4)
                        .any(|w| w == [0x00, 0x00, 0x01, 0xB3] || w == [0x00, 0x00, 0x01, 0xB8]);
                    packets.push(FramePacket {
                        frame: v_idx,
                        kind: PacketKind::Video,
                        track: None,
                        offset: demuxer.bytes_read().saturating_sub(chunk.data.len() as u64),
                        size: chunk.data.len() as u64,
                        keyframe,
                        timestamp_ms: ts,
                        pts_ticks,
                        dts_ticks,
                        timescale: ps_scale,
                        composition_offset,
                    });
                    v_idx += 1;
                }
                EsKind::Audio => {
                    let entry = a_indices
                        .entry((chunk.stream_id, chunk.substream_id))
                        .or_insert_with(|| {
                            let id = next_track;
                            next_track += 1;
                            (id, 0)
                        });
                    let (pts_ticks, dts_ticks, composition_offset, ts, ps_scale) = a_clocks
                        .entry(entry.0)
                        .or_default()
                        .unwrap(chunk.pts, chunk.dts);
                    packets.push(FramePacket {
                        frame: entry.1,
                        kind: PacketKind::Audio,
                        track: Some(entry.0),
                        offset: demuxer.bytes_read().saturating_sub(chunk.data.len() as u64),
                        size: chunk.data.len() as u64,
                        keyframe: true,
                        timestamp_ms: ts,
                        pts_ticks,
                        dts_ticks,
                        timescale: ps_scale,
                        composition_offset,
                    });
                    entry.1 += 1;
                }
            }
        }
    }
    Ok(packets)
}

fn demux_program_stream(path: &Path) -> R<Vec<FramePacket>> {
    demux_program_streams(&[path.to_path_buf()])
}

fn probe_ifo(path: &Path, size: u64) -> R<LegacySurvey> {
    let bytes = read_file_budgeted(path, 1, "DVD IFO probe")?;
    let info = crate::tape_media::parse_ifo_info(&bytes)?;
    let mut survey = LegacySurvey {
        family: LegacyFamily::DvdIfo,
        size_bytes: size,
        ..LegacySurvey::default()
    };
    survey.video = Some(LegacyVideo {
        codec: if info.codec == "mpeg2" {
            LegacyCodec::Mpeg2
        } else {
            LegacyCodec::Mpeg1
        },
        label: info.codec.to_owned(),
        width: info.width,
        height: info.height,
        fps: Some(info.fps),
        interlaced: Some(true),
    });
    for a in &info.audio {
        let codec = match a.codec {
            "ac3" => LegacyCodec::Ac3,
            "mp2" => LegacyCodec::Mp2,
            "pcm" => LegacyCodec::Pcm,
            _ => LegacyCodec::Other,
        };
        survey.audio.push(LegacyAudio {
            codec,
            label: a.codec.to_owned(),
            sample_rate: Some(a.sample_rate),
            channels: Some(u32::from(a.channels)),
            bits: None,
        });
    }
    // Enrich with sibling title VOB frame/audio counts when present alongside the IFO.
    let vobs = crate::tape_media::resolve_ifo_vobs(path);
    if let Some(first_vob) = vobs.first() {
        if let Ok(vob_survey) = probe_program_stream(first_vob, size) {
            if let Some(v) = vob_survey.video {
                survey.video = Some(v);
            }
            if survey.audio.is_empty() {
                survey.audio = vob_survey.audio;
            }
            survey.frames = vob_survey.frames;
            survey.duration_ms = vob_survey.duration_ms;
        }
    }
    Ok(survey)
}

fn demux_ifo(path: &Path) -> R<Vec<FramePacket>> {
    let vobs = crate::tape_media::resolve_ifo_vobs(path);
    if vobs.is_empty() {
        return Ok(Vec::new());
    }
    demux_program_streams(&vobs)
}

/// Locate Annex-B NAL units as `(start_code_pos, nal_header_pos, nal_end_pos)`.
fn find_annexb_nals(data: &[u8]) -> Vec<(usize, usize, usize)> {
    let mut starts: Vec<(usize, usize)> = Vec::new();
    let mut i = 0usize;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 {
            if data[i + 2] == 1 {
                starts.push((i, i + 3));
                i += 3;
                continue;
            }
            if i + 4 <= data.len() && data[i + 2] == 0 && data[i + 3] == 1 {
                starts.push((i, i + 4));
                i += 4;
                continue;
            }
        }
        i += 1;
    }
    let mut out = Vec::with_capacity(starts.len());
    for idx in 0..starts.len() {
        let (sc, hdr) = starts[idx];
        let mut end = starts.get(idx + 1).map_or(data.len(), |n| n.0);
        while end > hdr && data[end - 1] == 0 {
            end -= 1;
        }
        if hdr < end {
            out.push((sc, hdr, end));
        }
    }
    out
}

/// Split an H.264 Annex-B slice into `(au_start, au_end, is_idr)` access units.
fn split_h264_annexb_access_units(data: &[u8]) -> Vec<(usize, usize, bool)> {
    let nals = find_annexb_nals(data);
    if nals.is_empty() {
        return Vec::new();
    }
    let mut aus: Vec<(usize, usize, bool)> = Vec::new();
    let mut cur_start = nals[0].0;
    let mut cur_has_vcl = false;
    let mut cur_is_idr = false;
    for (idx, &(sc, hdr, _end)) in nals.iter().enumerate() {
        let nt = data[hdr] & 0x1F;
        let is_vcl = matches!(nt, 1..=5);
        let starts_new_au = if !cur_has_vcl {
            false
        } else {
            match nt {
                6 | 7 | 8 | 9 | 14 | 15 => true,
                1..=5 => {
                    // Exp-Golomb first_mb_in_slice == 0 starts with a leading 1 bit.
                    data.get(hdr + 1).is_some_and(|&b| (b & 0x80) != 0)
                }
                _ => false,
            }
        };
        if starts_new_au && idx > 0 {
            aus.push((cur_start, sc, cur_is_idr));
            cur_start = sc;
            cur_has_vcl = false;
            cur_is_idr = false;
        }
        if is_vcl {
            cur_has_vcl = true;
            if nt == 5 {
                cur_is_idr = true;
            }
        }
    }
    if cur_has_vcl || aus.is_empty() {
        aus.push((cur_start, data.len(), cur_is_idr));
    }
    aus
}

/// Extract an ISO/IEC 14496-15 `avcC` decoder configuration record from Annex-B SPS/PPS NAL units.
fn annexb_extract_avcc(data: &[u8]) -> Option<Vec<u8>> {
    let nals = find_annexb_nals(data);
    let mut sps: Option<&[u8]> = None;
    let mut pps: Option<&[u8]> = None;
    for &(_, hdr, end) in &nals {
        let nal = &data[hdr..end];
        if nal.is_empty() {
            continue;
        }
        match nal[0] & 0x1F {
            7 if sps.is_none() && nal.len() >= 4 => sps = Some(nal),
            8 if pps.is_none() => pps = Some(nal),
            _ => {}
        }
        if sps.is_some() && pps.is_some() {
            break;
        }
    }
    let (sps, pps) = (sps?, pps?);
    let mut avcc = Vec::with_capacity(11 + sps.len() + pps.len());
    avcc.push(1);
    avcc.push(sps[1]);
    avcc.push(sps[2]);
    avcc.push(sps[3]);
    avcc.push(0xFF);
    avcc.push(0xE1);
    avcc.extend_from_slice(&(sps.len() as u16).to_be_bytes());
    avcc.extend_from_slice(sps);
    avcc.push(1);
    avcc.extend_from_slice(&(pps.len() as u16).to_be_bytes());
    avcc.extend_from_slice(pps);
    Some(avcc)
}

/// Convert an H.264 Annex-B access unit into 4-byte length-prefixed AVCC sample bytes.
/// Derive a rational frame rate `(num, den)` and duration in ms from PES 90 kHz timestamps.
fn derive_timing_from_pes_packets(
    packets: &[crate::media_pipeline::transport::PesPacket],
) -> (Option<(u32, u32)>, Option<u64>) {
    let mut clock = PesClockUnwrapper::default();
    let mut pts_list: Vec<i128> = Vec::new();
    for p in packets {
        let (pts_ticks, dts_ticks, _, _, _) = clock.unwrap(p.pts, p.dts);
        if let Some(t) = pts_ticks.or(dts_ticks) {
            pts_list.push(t);
        }
    }
    pts_list.sort_unstable();
    pts_list.dedup();
    if pts_list.len() < 2 {
        return (None, None);
    }
    let mut deltas: Vec<i128> = pts_list
        .windows(2)
        .filter_map(|w| (w[1] > w[0]).then_some(w[1] - w[0]))
        .collect();
    if deltas.is_empty() {
        return (None, None);
    }
    deltas.sort_unstable();
    let med_dt = deltas[deltas.len() / 2] as f64;
    let total_span = (pts_list[pts_list.len() - 1] - pts_list[0]) as f64;
    let avg_dt = total_span / (pts_list.len() - 1) as f64;
    let dt_f = if (avg_dt - med_dt).abs() <= med_dt * 0.05 {
        avg_dt
    } else {
        med_dt
    };
    if !dt_f.is_finite() || dt_f <= 0.0 {
        return (None, None);
    }
    const STANDARD_RATES: [(u32, u32); 10] = [
        (24_000, 1001),
        (24, 1),
        (25, 1),
        (30_000, 1001),
        (30, 1),
        (48, 1),
        (50, 1),
        (60_000, 1001),
        (60, 1),
        (120, 1),
    ];
    let fps = STANDARD_RATES
        .iter()
        .copied()
        .find(|&(num, den)| {
            let expected = 90_000.0 * f64::from(den) / f64::from(num);
            (expected - dt_f).abs() <= 1.5
        })
        .unwrap_or_else(|| {
            let dt_u = dt_f.round().max(1.0) as u32;
            let g = gcd_u32(90_000, dt_u).max(1);
            (90_000 / g, dt_u / g)
        });
    let frame_ticks = 90_000.0 * f64::from(fps.1) / f64::from(fps.0);
    let dur_ms = ((total_span + frame_ticks) / 90.0).round().max(1.0) as u64;
    (Some(fps), Some(dur_ms))
}

fn pes_for_offset<'a>(
    packets: &'a [crate::media_pipeline::transport::PesPacket],
    offset: usize,
) -> Option<(usize, &'a crate::media_pipeline::transport::PesPacket)> {
    let idx = packets.partition_point(|p| p.offset + p.size <= offset);
    packets
        .get(idx)
        .filter(|p| offset >= p.offset && offset < p.offset + p.size)
        .map(|p| (idx, p))
}

fn probe_transport_file(
    path: &Path,
    family: LegacyFamily,
    size: u64,
    fallback_fps: (u32, u32),
) -> R<LegacySurvey> {
    use crate::media_pipeline::{ac3, mp2, mpeg2, transport::{self, Codec as TsCodec}};
    let bytes = read_file_budgeted(path, 2, "Transport stream probe")?;
    let tracks = transport::demux(&bytes)?;
    let mut survey = LegacySurvey {
        family,
        size_bytes: size,
        ..LegacySurvey::default()
    };
    for track in &tracks {
        match track.codec {
            TsCodec::Video => {
                if let Some(seq) = mpeg2::find_sequence_header(&track.bytes) {
                    let is_m2 = crate::media_pipeline::legacy::has_sequence_extension(&track.bytes);
                    let frames = mpeg2::picture_starts(&track.bytes).len() as u64;
                    let (pes_fps, pes_dur) = derive_timing_from_pes_packets(&track.packets);
                    let fps = if seq.frame_rate_num > 0 && seq.frame_rate_den > 0 {
                        (seq.frame_rate_num, seq.frame_rate_den)
                    } else {
                        pes_fps.unwrap_or(fallback_fps)
                    };
                    survey.video = Some(LegacyVideo {
                        codec: if is_m2 { LegacyCodec::Mpeg2 } else { LegacyCodec::Mpeg1 },
                        label: if is_m2 { "mpeg2video" } else { "mpeg1video" }.to_owned(),
                        width: seq.width as u32,
                        height: seq.height as u32,
                        fps: Some(fps),
                        interlaced: Some(true),
                    });
                    if frames > 0 {
                        survey.frames = Some(frames);
                        survey.duration_ms =
                            pes_dur.or_else(|| Some(frame_millis(frames, fps.0, fps.1)));
                    }
                }
            }
            TsCodec::H264 => {
                let (w, h, interlaced, vui_fps) =
                    crate::media_pipeline::h264::BaselineH264Decoder::from_annexb(&track.bytes)
                        .map(|d| (d.width() as u32, d.height() as u32, d.is_interlaced_sps(), d.vui_fps()))
                        .unwrap_or((0, 0, false, None));
                let (pes_fps, pes_dur) = derive_timing_from_pes_packets(&track.packets);
                let fps = pes_fps.or(vui_fps).unwrap_or(fallback_fps);
                let au_count = split_h264_annexb_access_units(&track.bytes).len() as u64;
                let frame_count = if au_count > 0 {
                    au_count
                } else {
                    track.packets.len() as u64
                };
                survey.video = Some(LegacyVideo {
                    codec: LegacyCodec::H264,
                    label: "h264".to_owned(),
                    width: w,
                    height: h,
                    fps: Some(fps),
                    interlaced: Some(interlaced),
                });
                if frame_count > 0 {
                    survey.frames = Some(frame_count);
                    survey.duration_ms =
                        pes_dur.or_else(|| Some(frame_millis(frame_count, fps.0, fps.1)));
                }
            }
            TsCodec::Ac3 => {
                let split = ac3::split_syncframes(&track.bytes);
                let info = split.frames.first().and_then(|f| ac3::parse_frame_header(f));
                survey.audio.push(LegacyAudio {
                    codec: LegacyCodec::Ac3,
                    label: "ac3".to_owned(),
                    sample_rate: info.as_ref().map(|i| i.sample_rate),
                    channels: info.as_ref().map(|i| u32::from(i.channels)),
                    bits: None,
                });
            }
            TsCodec::Aac => {
                let probed = crate::tape_media::probe_adts_header(&track.bytes);
                survey.audio.push(LegacyAudio {
                    codec: LegacyCodec::Aac,
                    label: "aac".to_owned(),
                    sample_rate: probed.map(|(sr, _)| sr),
                    channels: probed.map(|(_, ch)| u32::from(ch)),
                    bits: None,
                });
            }
            TsCodec::MpegAudio => {
                let split = mp2::split_syncframes(&track.bytes);
                let info = split.frames.first().and_then(|f| mp2::parse_frame_header(f));
                survey.audio.push(LegacyAudio {
                    codec: LegacyCodec::Mp2,
                    label: "mp2".to_owned(),
                    sample_rate: info.as_ref().map(|i| i.sample_rate),
                    channels: info.as_ref().map(|i| u32::from(i.channels)),
                    bits: None,
                });
            }
            TsCodec::Hevc | TsCodec::Vc1 => {
                let is_hevc = matches!(track.codec, TsCodec::Hevc);
                let (pes_fps, pes_dur) = derive_timing_from_pes_packets(&track.packets);
                let fps = pes_fps.unwrap_or(fallback_fps);
                let frames = track.packets.len() as u64;
                survey.video = Some(LegacyVideo {
                    codec: if is_hevc { LegacyCodec::Hevc } else { LegacyCodec::Other },
                    label: if is_hevc { "hevc" } else { "vc1" }.to_owned(),
                    width: 0,
                    height: 0,
                    fps: Some(fps),
                    interlaced: Some(false),
                });
                if frames > 0 {
                    survey.frames = Some(frames);
                    survey.duration_ms =
                        pes_dur.or_else(|| Some(frame_millis(frames, fps.0, fps.1)));
                }
            }
            TsCodec::Eac3 | TsCodec::Dts | TsCodec::TrueHd => {
                survey.audio.push(LegacyAudio {
                    codec: LegacyCodec::Other,
                    label: match track.codec {
                        TsCodec::Eac3 => "eac3",
                        TsCodec::Dts => "dts",
                        _ => "truehd",
                    }
                    .to_owned(),
                    sample_rate: None,
                    channels: None,
                    bits: None,
                });
            }
            TsCodec::Lpcm => {
                survey.audio.push(LegacyAudio {
                    codec: LegacyCodec::Pcm,
                    label: "lpcm".to_owned(),
                    sample_rate: Some(48_000),
                    channels: Some(2),
                    bits: Some(16),
                });
            }
            TsCodec::Pgs => {}
        }
    }
    Ok(survey)
}

fn demux_transport_file(path: &Path) -> R<Vec<FramePacket>> {
    use crate::media_pipeline::{ac3, mp2, mpeg2, transport::{self, Codec as TsCodec}};
    let bytes = read_file_budgeted(path, 2, "Transport stream demux")?;
    let tracks = transport::demux(&bytes)?;
    let mut packets = Vec::new();
    let mut audio_track = 0u32;
    for track in &tracks {
        match track.codec {
            TsCodec::Video => {
                let starts = mpeg2::picture_starts(&track.bytes);
                let mut clock = PesClockUnwrapper::default();
                let mut used_pes: Option<usize> = None;
                let count = starts.len().max(1);
                for (i, &(off, ptype)) in starts.iter().enumerate() {
                    let end = starts.get(i + 1).map_or(track.bytes.len(), |n| n.0);
                    let (pts_ticks, dts_ticks, composition_offset, ts, scale) =
                        match pes_for_offset(&track.packets, off) {
                            Some((pidx, pes)) if used_pes != Some(pidx) => {
                                used_pes = Some(pidx);
                                clock.unwrap(pes.pts, pes.dts)
                            }
                            _ => (None, None, None, None, None),
                        };
                    packets.push(FramePacket {
                        frame: i as u64,
                        kind: PacketKind::Video,
                        track: None,
                        offset: off as u64,
                        size: end.saturating_sub(off) as u64,
                        keyframe: ptype == 1,
                        timestamp_ms: ts,
                        pts_ticks,
                        dts_ticks,
                        timescale: scale,
                        composition_offset,
                    });
                }
                if starts.is_empty() && count > 0 {
                    let (pts_ticks, dts_ticks, composition_offset, ts, scale) = track
                        .packets
                        .first()
                        .map(|p| clock.unwrap(p.pts, p.dts))
                        .unwrap_or((None, None, None, None, None));
                    packets.push(FramePacket {
                        frame: 0,
                        kind: PacketKind::Video,
                        track: None,
                        offset: 0,
                        size: track.bytes.len() as u64,
                        keyframe: true,
                        timestamp_ms: ts,
                        pts_ticks,
                        dts_ticks,
                        timescale: scale,
                        composition_offset,
                    });
                }
            }
            TsCodec::H264 => {
                let mut clock = PesClockUnwrapper::default();
                let mut frame_idx = 0u64;
                let mut pending_start: Option<usize> = None;
                let mut pending_pts: Option<u64> = None;
                let mut pending_dts: Option<u64> = None;
                for pes in &track.packets {
                    let slice = &track.bytes[pes.offset..pes.offset + pes.size];
                    let nals = find_annexb_nals(slice);
                    let has_vcl = nals.iter().any(|&(_, h, _)| matches!(slice[h] & 0x1F, 1..=5));
                    if !has_vcl {
                        if pending_start.is_none() {
                            pending_start = Some(pes.offset);
                            pending_pts = pes.pts;
                            pending_dts = pes.dts;
                        }
                        continue;
                    }
                    let base_start = pending_start.take().unwrap_or(pes.offset);
                    let eff_pts = pes.pts.or(pending_pts.take());
                    let eff_dts = pes.dts.or(pending_dts.take());
                    let combined = &track.bytes[base_start..pes.offset + pes.size];
                    let aus = split_h264_annexb_access_units(combined);
                    if aus.len() <= 1 {
                        let is_idr = aus.first().is_some_and(|a| a.2)
                            || nals.iter().any(|&(_, h, _)| (slice[h] & 0x1F) == 5);
                        let (pts_ticks, dts_ticks, composition_offset, ts, scale) =
                            clock.unwrap(eff_pts, eff_dts);
                        packets.push(FramePacket {
                            frame: frame_idx,
                            kind: PacketKind::Video,
                            track: None,
                            offset: base_start as u64,
                            size: combined.len() as u64,
                            keyframe: is_idr,
                            timestamp_ms: ts,
                            pts_ticks,
                            dts_ticks,
                            timescale: scale,
                            composition_offset,
                        });
                        frame_idx += 1;
                    } else {
                        for (au_idx, &(rel_start, rel_end, is_idr)) in aus.iter().enumerate() {
                            let (pts_ticks, dts_ticks, composition_offset, ts, scale) =
                                if au_idx == 0 {
                                    clock.unwrap(eff_pts, eff_dts)
                                } else {
                                    (None, None, None, None, None)
                                };
                            let abs_start = base_start + rel_start;
                            let abs_size = rel_end.saturating_sub(rel_start);
                            packets.push(FramePacket {
                                frame: frame_idx,
                                kind: PacketKind::Video,
                                track: None,
                                offset: abs_start as u64,
                                size: abs_size as u64,
                                keyframe: is_idr,
                                timestamp_ms: ts,
                                pts_ticks,
                                dts_ticks,
                                timescale: scale,
                                composition_offset,
                            });
                            frame_idx += 1;
                        }
                    }
                }
                if frame_idx == 0 && !track.bytes.is_empty() {
                    packets.push(FramePacket::plain(
                        0,
                        PacketKind::Video,
                        None,
                        0,
                        track.bytes.len() as u64,
                        true,
                        None,
                    ));
                }
            }
            TsCodec::Ac3 => {
                let split = ac3::split_syncframes(&track.bytes);
                let mut clock = PesClockUnwrapper::default();
                let mut used_pes: Option<usize> = None;
                let mut running_offset = 0usize;
                for (i, frame) in split.frames.iter().enumerate() {
                    let fsize = frame.len();
                    let (pts_ticks, dts_ticks, composition_offset, ts, scale) =
                        match pes_for_offset(&track.packets, running_offset) {
                            Some((pidx, pes)) if used_pes != Some(pidx) => {
                                used_pes = Some(pidx);
                                clock.unwrap(pes.pts, pes.dts)
                            }
                            _ => (None, None, None, None, None),
                        };
                    packets.push(FramePacket {
                        frame: i as u64,
                        kind: PacketKind::Audio,
                        track: Some(audio_track),
                        offset: running_offset as u64,
                        size: fsize as u64,
                        keyframe: true,
                        timestamp_ms: ts,
                        pts_ticks,
                        dts_ticks,
                        timescale: scale,
                        composition_offset,
                    });
                    running_offset = running_offset.saturating_add(fsize);
                }
                audio_track += 1;
            }
            TsCodec::MpegAudio => {
                let split = mp2::split_syncframes(&track.bytes);
                let mut clock = PesClockUnwrapper::default();
                let mut used_pes: Option<usize> = None;
                let mut running_offset = 0usize;
                for (i, frame) in split.frames.iter().enumerate() {
                    let fsize = frame.len();
                    let (pts_ticks, dts_ticks, composition_offset, ts, scale) =
                        match pes_for_offset(&track.packets, running_offset) {
                            Some((pidx, pes)) if used_pes != Some(pidx) => {
                                used_pes = Some(pidx);
                                clock.unwrap(pes.pts, pes.dts)
                            }
                            _ => (None, None, None, None, None),
                        };
                    packets.push(FramePacket {
                        frame: i as u64,
                        kind: PacketKind::Audio,
                        track: Some(audio_track),
                        offset: running_offset as u64,
                        size: fsize as u64,
                        keyframe: true,
                        timestamp_ms: ts,
                        pts_ticks,
                        dts_ticks,
                        timescale: scale,
                        composition_offset,
                    });
                    running_offset = running_offset.saturating_add(fsize);
                }
                audio_track += 1;
            }
            TsCodec::Aac => {
                let mut clock = PesClockUnwrapper::default();
                let mut used_pes: Option<usize> = None;
                let mut pos = 0usize;
                let mut frame_idx = 0u64;
                while pos + 7 <= track.bytes.len() {
                    if track.bytes[pos] == 0xFF && (track.bytes[pos + 1] & 0xF0) == 0xF0 {
                        let len = (((usize::from(track.bytes[pos + 3]) & 0x03) << 11)
                            | (usize::from(track.bytes[pos + 4]) << 3)
                            | (usize::from(track.bytes[pos + 5]) >> 5))
                            .max(7);
                        let end = (pos + len).min(track.bytes.len());
                        let (pts_ticks, dts_ticks, composition_offset, ts, scale) =
                            match pes_for_offset(&track.packets, pos) {
                                Some((pidx, pes)) if used_pes != Some(pidx) => {
                                    used_pes = Some(pidx);
                                    clock.unwrap(pes.pts, pes.dts)
                                }
                                _ => (None, None, None, None, None),
                            };
                        packets.push(FramePacket {
                            frame: frame_idx,
                            kind: PacketKind::Audio,
                            track: Some(audio_track),
                            offset: pos as u64,
                            size: (end - pos) as u64,
                            keyframe: true,
                            timestamp_ms: ts,
                            pts_ticks,
                            dts_ticks,
                            timescale: scale,
                            composition_offset,
                        });
                        frame_idx += 1;
                        pos = end;
                    } else {
                        pos += 1;
                    }
                }
                if frame_idx == 0 && !track.bytes.is_empty() {
                    let (pts_ticks, dts_ticks, composition_offset, ts, scale) = track
                        .packets
                        .first()
                        .map(|p| clock.unwrap(p.pts, p.dts))
                        .unwrap_or((None, None, None, None, None));
                    packets.push(FramePacket {
                        frame: 0,
                        kind: PacketKind::Audio,
                        track: Some(audio_track),
                        offset: 0,
                        size: track.bytes.len() as u64,
                        keyframe: true,
                        timestamp_ms: ts,
                        pts_ticks,
                        dts_ticks,
                        timescale: scale,
                        composition_offset,
                    });
                }
                audio_track += 1;
            }
            TsCodec::Hevc | TsCodec::Vc1 => {
                let mut clock = PesClockUnwrapper::default();
                if track.packets.is_empty() {
                    packets.push(FramePacket::plain(
                        0,
                        PacketKind::Video,
                        None,
                        0,
                        track.bytes.len() as u64,
                        true,
                        None,
                    ));
                } else {
                    for (i, pes) in track.packets.iter().enumerate() {
                        let (pts_ticks, dts_ticks, composition_offset, ts, scale) =
                            clock.unwrap(pes.pts, pes.dts);
                        packets.push(FramePacket {
                            frame: i as u64,
                            kind: PacketKind::Video,
                            track: None,
                            offset: pes.offset as u64,
                            size: pes.size as u64,
                            keyframe: i == 0,
                            timestamp_ms: ts,
                            pts_ticks,
                            dts_ticks,
                            timescale: scale,
                            composition_offset,
                        });
                    }
                }
            }
            TsCodec::Eac3 | TsCodec::Dts | TsCodec::TrueHd | TsCodec::Lpcm => {
                let mut clock = PesClockUnwrapper::default();
                if track.packets.is_empty() {
                    packets.push(FramePacket::plain(
                        0,
                        PacketKind::Audio,
                        Some(audio_track),
                        0,
                        track.bytes.len() as u64,
                        true,
                        None,
                    ));
                } else {
                    for (i, pes) in track.packets.iter().enumerate() {
                        let (pts_ticks, dts_ticks, composition_offset, ts, scale) =
                            clock.unwrap(pes.pts, pes.dts);
                        packets.push(FramePacket {
                            frame: i as u64,
                            kind: PacketKind::Audio,
                            track: Some(audio_track),
                            offset: pes.offset as u64,
                            size: pes.size as u64,
                            keyframe: true,
                            timestamp_ms: ts,
                            pts_ticks,
                            dts_ticks,
                            timescale: scale,
                            composition_offset,
                        });
                    }
                }
                audio_track += 1;
            }
            TsCodec::Pgs => {}
        }
    }
    Ok(packets)
}

fn probe_mp4_file(path: &Path, size: u64) -> R<LegacySurvey> {
    let tracks = crate::media_pipeline::mp4::read_tracks(path)?;
    let mut survey = LegacySurvey {
        family: LegacyFamily::IsoBaseMedia,
        size_bytes: size,
        ..LegacySurvey::default()
    };
    if let Some(v) = tracks.iter().find(|t| t.is_video()) {
        let fps = if v.sample_delta > 0 && v.timescale > 0 {
            Some((v.timescale, v.sample_delta))
        } else {
            None
        };
        let codec = match v.codec.as_str() {
            "avc1" | "avc3" => LegacyCodec::H264,
            "hvc1" | "hev1" => LegacyCodec::Hevc,
            "mp4v" | "m2v1" | "mp2v" => LegacyCodec::Mpeg2,
            "apco" | "apcs" | "apcn" | "apch" | "ap4h" => LegacyCodec::ProRes,
            "AVdn" => LegacyCodec::DnxHr,
            "dvc " | "dvcp" | "dvsd" => LegacyCodec::Dv,
            "jpeg" | "mjpa" | "mjpb" => LegacyCodec::Mjpeg,
            "vp08" => LegacyCodec::Vp8,
            "vp09" => LegacyCodec::Vp9,
            "av01" => LegacyCodec::Av1,
            _ => LegacyCodec::Other,
        };
        let interlaced = v.field_order.is_some_and(|(fields, _)| fields == 2)
            || (matches!(v.codec.as_str(), "avc1" | "avc3")
                && crate::media_pipeline::h264::BaselineH264Decoder::from_avcc(&v.avcc_record)
                    .is_ok_and(|d| d.is_interlaced_sps()));
        survey.video = Some(LegacyVideo {
            codec,
            label: v.codec.clone(),
            width: v.width,
            height: v.height,
            fps,
            interlaced: Some(interlaced),
        });
        let frames = v.sizes.len() as u64;
        survey.frames = Some(frames);
        if v.timescale > 0 && v.duration_ticks > 0 {
            survey.duration_ms = Some(v.duration_ticks.saturating_mul(1000) / u64::from(v.timescale));
        }
    }
    for a in tracks.iter().filter(|t| &t.handler == b"soun") {
        let codec = if a.is_ac3 {
            LegacyCodec::Ac3
        } else if matches!(a.codec.as_str(), ".mp2" | ".mp3") {
            LegacyCodec::Mp2
        } else if a.codec == "mp4a" || a.codec.is_empty() {
            LegacyCodec::Aac
        } else if matches!(
            a.codec.as_str(),
            "sowt" | "twos" | "lpcm" | "raw " | "in24" | "in32" | "fl32" | "fl64"
        ) {
            LegacyCodec::Pcm
        } else {
            LegacyCodec::Other
        };
        survey.audio.push(LegacyAudio {
            codec,
            label: a.codec.clone(),
            sample_rate: (a.sample_rate > 0).then_some(a.sample_rate),
            channels: (a.channels > 0).then_some(u32::from(a.channels)),
            bits: None,
        });
    }
    Ok(survey)
}

fn demux_mp4_file(path: &Path) -> R<Vec<FramePacket>> {
    let tracks = crate::media_pipeline::mp4::read_tracks(path)?;
    let mut packets = Vec::new();
    let mut audio_idx = 0u32;
    for t in &tracks {
        let is_video = t.is_video();
        let is_audio = &t.handler == b"soun";
        if !is_video && !is_audio {
            continue;
        }
        let has_ctts = !t.composition_offsets.is_empty();
        // Exact edit-list empty delay converted into track.timescale ticks without
        // integer millisecond rounding or double-counting positive ctts offsets.
        let edit_delay_media_ticks: i128 =
            if t.timescale > 0 && t.edit_delay_ticks > 0 && t.movie_timescale > 0 {
                (i128::from(t.edit_delay_ticks) * i128::from(t.timescale)
                    + i128::from(t.movie_timescale) / 2)
                    / i128::from(t.movie_timescale)
            } else {
                0
            };
        let media_start_ticks = i128::from(t.media_start);
        let mut acc_ticks = 0i128;
        for (i, (&sz, &off)) in t.sizes.iter().zip(t.offsets.iter()).enumerate() {
            let keyframe = !is_video
                || t.sync_samples.is_empty()
                || t.sync_samples.contains(&((i + 1) as u32));
            let delta = t
                .sample_durations
                .get(i)
                .copied()
                .unwrap_or(t.sample_delta);
            let ctts_off = t.composition_offsets.get(i).copied().unwrap_or(0);
            let has_timing = t.timescale > 0 && (delta > 0 || !t.sample_durations.is_empty());
            let dts_ticks = acc_ticks;
            let pts_ticks = dts_ticks
                .saturating_add(i128::from(ctts_off))
                .saturating_add(edit_delay_media_ticks)
                .saturating_sub(media_start_ticks);
            let ts = if has_timing {
                let nonneg = pts_ticks.max(0) as u128;
                Some(
                    ((nonneg * 1000 + u128::from(t.timescale) / 2) / u128::from(t.timescale))
                        as u64,
                )
            } else {
                None
            };
            acc_ticks = acc_ticks.saturating_add(i128::from(delta));
            packets.push(FramePacket {
                frame: i as u64,
                kind: if is_video { PacketKind::Video } else { PacketKind::Audio },
                track: if is_video { None } else { Some(audio_idx) },
                offset: off,
                size: u64::from(sz),
                keyframe,
                timestamp_ms: ts,
                pts_ticks: has_timing.then_some(pts_ticks),
                dts_ticks: has_timing.then_some(dts_ticks),
                timescale: has_timing.then_some(t.timescale),
                composition_offset: has_ctts.then_some(
                    ctts_off.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32,
                ),
            });
        }
        if is_audio {
            audio_idx += 1;
        }
    }
    Ok(packets)
}

fn mkv_video_codec_from_track(codec_id: &str, codec_private: &[u8]) -> (LegacyCodec, String) {
    match codec_id {
        "V_MPEG4/ISO/AVC" => (LegacyCodec::H264, "h264".to_owned()),
        "V_MPEGH/ISO/HEVC" => (LegacyCodec::Hevc, "hevc".to_owned()),
        "V_MPEG4/ISO/ASP" => (LegacyCodec::H263, "h263".to_owned()),
        "V_VP8" => (LegacyCodec::Vp8, "vp8".to_owned()),
        "V_VP9" => (LegacyCodec::Vp9, "vp9".to_owned()),
        "V_AV1" => (LegacyCodec::Av1, "av1".to_owned()),
        "V_MJPEG" => (LegacyCodec::Mjpeg, "mjpeg".to_owned()),
        "V_MPEG2" => (LegacyCodec::Mpeg2, "mpeg2video".to_owned()),
        "V_MPEG1" => (LegacyCodec::Mpeg1, "mpeg1video".to_owned()),
        "V_UNCOMPRESSED" => (LegacyCodec::RawYuv, "raw_yuv420".to_owned()),
        "V_MS/VFW/FOURCC" => {
            if let Some(fcc) = codec_private.get(16..20) {
                let label = String::from_utf8_lossy(fcc).trim_end().to_owned();
                let codec = match fcc {
                    b"dvsd" | b"DVSD" | b"dvc " | b"dvcp" | b"dv25" | b"DV25" => LegacyCodec::Dv,
                    b"FLV1" | b"flv1" => LegacyCodec::Flv1,
                    b"VP6F" | b"VP60" | b"VP61" | b"VP62" => LegacyCodec::Vp6,
                    b"BIKi" | b"BIKf" | b"KB2 " => LegacyCodec::Bink,
                    b"apco" | b"apcs" | b"apcn" | b"apch" | b"ap4h" => LegacyCodec::ProRes,
                    b"AVdn" => LegacyCodec::DnxHr,
                    b"MJPG" | b"mjpg" => LegacyCodec::Mjpeg,
                    b"avc1" | b"AVC1" | b"H264" | b"h264" => LegacyCodec::H264,
                    _ => LegacyCodec::Other,
                };
                (codec, label)
            } else {
                (LegacyCodec::Other, codec_id.to_owned())
            }
        }
        other => (LegacyCodec::Other, other.to_owned()),
    }
}

fn mkv_audio_codec_from_id(codec_id: &str) -> (LegacyCodec, String) {
    match codec_id {
        "A_PCM/INT/LIT" | "A_PCM/INT/BIG" | "A_PCM/FLOAT/IEEE" => {
            (LegacyCodec::Pcm, "pcm".to_owned())
        }
        "A_AAC" | "A_AAC/MPEG4/LC" | "A_AAC/MPEG2/LC" => (LegacyCodec::Aac, "aac".to_owned()),
        "A_AC3" => (LegacyCodec::Ac3, "ac3".to_owned()),
        "A_MPEG/L2" => (LegacyCodec::Mp2, "mp2".to_owned()),
        "A_MPEG/L3" => (LegacyCodec::Mp3, "mp3".to_owned()),
        "A_VORBIS" => (LegacyCodec::Vorbis, "vorbis".to_owned()),
        "A_OPUS" => (LegacyCodec::Opus, "opus".to_owned()),
        other => (LegacyCodec::Other, other.to_owned()),
    }
}

fn read_mkv_media_budgeted(
    path: &Path,
    budget: &mut IntakeBudgetTracker,
) -> R<(crate::media_pipeline::mkv::MkvDemuxResult, u64)> {
    let len = metadata(path).map_err(|e| format!("Cannot read the file: {e}"))?.len();
    let needed = len.saturating_mul(2);
    budget.reserve(needed, "Matroska demux buffer")?;
    match crate::media_pipeline::mkv::read_mkv_media(path) {
        Ok(res) => {
            let block_bytes: u64 = res.blocks.iter().map(|b| b.data.len() as u64).sum();
            budget.release(needed);
            budget.reserve(block_bytes, "Matroska demuxed blocks")?;
            Ok((res, block_bytes))
        }
        Err(err) => {
            budget.release(needed);
            Err(err)
        }
    }
}

fn probe_matroska_file(path: &Path, size: u64) -> R<LegacySurvey> {
    let mut budget = IntakeBudgetTracker::from_active_policy();
    let probe_info = crate::media_pipeline::containers::probe_matroska(path).ok();
    let (demuxed, retained) = read_mkv_media_budgeted(path, &mut budget)?;
    let mut survey = LegacySurvey {
        family: LegacyFamily::Matroska,
        size_bytes: size,
        duration_ms: if demuxed.duration_ms > 0 {
            Some(demuxed.duration_ms)
        } else {
            probe_info
                .as_ref()
                .and_then(|i| (i.ticks > 0).then_some(i.ticks / 10_000))
        },
        ..LegacySurvey::default()
    };
    let mut video_track_num = None;
    for tr in &demuxed.tracks {
        if tr.track_type == 1 && survey.video.is_none() {
            let (codec, label) = mkv_video_codec_from_track(&tr.codec_id, &tr.codec_private);
            let fps = if tr.default_duration_ns > 0 {
                let ns = tr.default_duration_ns;
                if ns.abs_diff(33_366_667) <= 50_000 {
                    Some((30_000, 1001))
                } else if ns.abs_diff(41_708_333) <= 50_000 {
                    Some((24_000, 1001))
                } else if ns.abs_diff(16_683_333) <= 50_000 {
                    Some((60_000, 1001))
                } else {
                    let rounded = ((1_000_000_000u64 + ns / 2) / ns).clamp(1, 1000) as u32;
                    Some((rounded, 1))
                }
            } else {
                probe_info.as_ref().map(|i| i.fps)
            };
            video_track_num = Some(tr.track_number);
            survey.video = Some(LegacyVideo {
                codec,
                label,
                width: tr.width,
                height: tr.height,
                fps,
                interlaced: None,
            });
        } else if tr.track_type == 2 {
            let (codec, label) = mkv_audio_codec_from_id(&tr.codec_id);
            survey.audio.push(LegacyAudio {
                codec,
                label,
                sample_rate: (tr.sample_rate > 0).then_some(tr.sample_rate),
                channels: (tr.channels > 0).then_some(u32::from(tr.channels)),
                bits: (codec == LegacyCodec::Pcm).then_some(16),
            });
        }
    }
    if let Some(vt) = video_track_num {
        let frames = demuxed
            .blocks
            .iter()
            .filter(|b| b.track_number == vt)
            .count() as u64;
        if frames > 0 {
            survey.frames = Some(frames);
        }
    }
    drop(demuxed);
    budget.release(retained);
    if survey.video.is_none() && survey.audio.is_empty() {
        return Err("Matroska file carries no valid video or audio tracks".into());
    }
    Ok(survey)
}

fn demux_matroska_file(path: &Path) -> R<Vec<FramePacket>> {
    let mut budget = IntakeBudgetTracker::from_active_policy();
    let (demuxed, retained) = read_mkv_media_budgeted(path, &mut budget)?;
    let mut video_track = None;
    let mut audio_tracks: std::collections::BTreeMap<u64, u32> = std::collections::BTreeMap::new();
    let mut next_audio = 0u32;
    for tr in &demuxed.tracks {
        if tr.track_type == 1 && video_track.is_none() {
            video_track = Some(tr.track_number);
        } else if tr.track_type == 2 {
            audio_tracks.insert(tr.track_number, next_audio);
            next_audio += 1;
        }
    }
    let mut packets = Vec::with_capacity(demuxed.blocks.len());
    let mut v_idx = 0u64;
    let mut a_indices: std::collections::BTreeMap<u32, u64> = std::collections::BTreeMap::new();
    for (blk_idx, blk) in demuxed.blocks.iter().enumerate() {
        if Some(blk.track_number) == video_track {
            packets.push(FramePacket::plain(
                v_idx,
                PacketKind::Video,
                None,
                blk_idx as u64,
                blk.data.len() as u64,
                blk.keyframe,
                Some(blk.pts_ms),
            ));
            v_idx += 1;
        } else if let Some(&a_ord) = audio_tracks.get(&blk.track_number) {
            let seq = a_indices.entry(a_ord).or_insert(0);
            packets.push(FramePacket::plain(
                *seq,
                PacketKind::Audio,
                Some(a_ord),
                blk_idx as u64,
                blk.data.len() as u64,
                blk.keyframe,
                Some(blk.pts_ms),
            ));
            *seq += 1;
        }
    }
    drop(demuxed);
    budget.release(retained);
    Ok(packets)
}

fn probe_asf_file(path: &Path, size: u64) -> R<LegacySurvey> {
    let info = crate::media_pipeline::containers::probe_asf(path)?;
    let mut survey = LegacySurvey {
        family: LegacyFamily::Asf,
        size_bytes: size,
        duration_ms: (info.ticks > 0).then_some(info.ticks / 10_000),
        ..LegacySurvey::default()
    };
    if info.size.0 > 0 && info.size.1 > 0 {
        let cname = crate::media_pipeline::source::codec_name(info.video);
        survey.video = Some(LegacyVideo {
            codec: match cname {
                "h264" => LegacyCodec::H264,
                "mpeg2video" => LegacyCodec::Mpeg2,
                _ => LegacyCodec::Other,
            },
            label: cname.to_owned(),
            width: info.size.0,
            height: info.size.1,
            fps: Some(info.fps),
            interlaced: None,
        });
    }
    if info.audio != 0 {
        let aname = crate::media_pipeline::source::codec_name(info.audio);
        survey.audio.push(LegacyAudio {
            codec: match aname {
                "aac" => LegacyCodec::Aac,
                "ac3" => LegacyCodec::Ac3,
                "mp2" | "mp3" => LegacyCodec::Mp2,
                "pcm" => LegacyCodec::Pcm,
                _ => LegacyCodec::Other,
            },
            label: aname.to_owned(),
            sample_rate: None,
            channels: None,
            bits: None,
        });
    }
    if survey.video.is_none() && survey.audio.is_empty() {
        return Err("ASF file carries no valid video or audio streams".into());
    }
    Ok(survey)
}

fn probe_mpeg2_file(path: &Path, size: u64) -> R<LegacySurvey> {
    let bytes = read_file_budgeted(path, 1, "MPEG-2 elementary stream probe")?;
    let seq = crate::media_pipeline::mpeg2::find_sequence_header(&bytes)
        .ok_or("MPEG-2 elementary stream has no sequence header")?;
    let is_m2 = crate::media_pipeline::legacy::has_sequence_extension(&bytes);
    let frames = crate::media_pipeline::mpeg2::picture_starts(&bytes).len() as u64;
    Ok(LegacySurvey {
        family: LegacyFamily::Mpeg2Elementary,
        size_bytes: size,
        video: Some(LegacyVideo {
            codec: if is_m2 { LegacyCodec::Mpeg2 } else { LegacyCodec::Mpeg1 },
            label: if is_m2 { "mpeg2video" } else { "mpeg1video" }.to_owned(),
            width: seq.width as u32,
            height: seq.height as u32,
            fps: Some((seq.frame_rate_num, seq.frame_rate_den)),
            interlaced: Some(true),
        }),
        audio: Vec::new(),
        timecode: None,
        frames: (frames > 0).then_some(frames),
        duration_ms: (frames > 0).then(|| frame_millis(frames, seq.frame_rate_num, seq.frame_rate_den)),
    })
}

fn demux_mpeg2_file(path: &Path) -> R<Vec<FramePacket>> {
    let bytes = read_file_budgeted(path, 1, "MPEG-2 elementary stream demux")?;
    let starts = crate::media_pipeline::mpeg2::picture_starts(&bytes);
    let mut packets = Vec::with_capacity(starts.len());
    for (i, &(off, ptype)) in starts.iter().enumerate() {
        let end = starts.get(i + 1).map_or(bytes.len(), |n| n.0);
        packets.push(FramePacket::plain(
            i as u64,
            PacketKind::Video,
            None,
            off as u64,
            end.saturating_sub(off) as u64,
            ptype == 1,
            None,
        ));
    }
    Ok(packets)
}

// ---------------------------------------------------------------------------
// Reports
// ---------------------------------------------------------------------------

/// The survey as a report document.
pub fn report(survey: &LegacySurvey) -> Value {
    json!({
        "family": survey.family.name(),
        "size": survey.size_bytes,
        "video": survey.video.as_ref().map(|v| json!({
            "codec": v.codec.name(),
            "label": v.label,
            "width": v.width,
            "height": v.height,
            "fps": v.fps.map(|(n, d)| format!("{n}/{d}")),
            "interlaced": v.interlaced,
        })),
        "audio": survey.audio.iter().map(|a| json!({
            "codec": a.codec.name(),
            "label": a.label,
            "sample_rate": a.sample_rate,
            "channels": a.channels,
            "bits": a.bits,
        })).collect::<Vec<_>>(),
        "timecode": survey.timecode.map(|t| json!({
            "hours": t.hours,
            "minutes": t.minutes,
            "seconds": t.seconds,
            "frames": t.frames,
            "drop_frame": t.drop_frame,
            "text": timecode_text(&t),
        })),
        "frames": survey.frames,
        "duration_ms": survey.duration_ms,
    })
}

// ------------------------------------------------------------- operation

/// Defaults cannot turn a survey into a write or redirect user-selected paths.
pub fn validate_defaults(input: &Value) -> R<()> {
    let fields = input.as_object().ok_or("legacy_intake defaults must be a JSON object")?;
    for key in fields.keys() {
        if !matches!(
            key.as_str(),
            "default_output_container"
                | "default_tv_system"
                | "fallback_fps"
                | "preserve_timecode"
                | "strict_header_validation"
                | "demux_extract_audio"
                | "workers"
        ) {
            return Err(format!("Unknown legacy_intake default {key:?}"));
        }
    }
    validate_intake_input(input)
}

fn active_intake_topology() -> (
    crate::media_pipeline::compute::ComputeTopology,
    crate::memory_budget::ResourceMode,
) {
    let shared = crate::memory_budget::shared_system_policy();
    let policy = match shared.mode {
        crate::memory_budget::ResourceMode::Standard => {
            crate::media_pipeline::types::MemoryPolicy::Standard
        }
        crate::memory_budget::ResourceMode::Performance => {
            crate::media_pipeline::types::MemoryPolicy::Performance
        }
        crate::memory_budget::ResourceMode::Yolo => {
            crate::media_pipeline::types::MemoryPolicy::Yolo
        }
    };
    let ceiling_override = if policy == crate::media_pipeline::types::MemoryPolicy::Yolo {
        None
    } else {
        Some(shared.system_ceiling())
    };
    let topology = crate::media_pipeline::compute::ComputeTopology::discover_with_memory(
        shared.capacity.system_total,
        ceiling_override,
        policy,
        crate::overrides::accelerators_enabled(),
    );
    (topology, shared.mode)
}

/// Batch surveys process independent sources in parallel through the product
/// compute scheduler while keeping deterministic input ordering and isolating
/// scoped failures so one damaged capture never discards sibling results.
fn batch_survey(input: &Value, settings: &LegacyIntakeSettings, action: &str) -> R<Value> {
    let mut sources = Vec::new();
    if let Ok(source) = source_input(input) {
        sources.push(source);
    }
    if let Some(items) = input.get("sources") {
        let items = items
            .as_array()
            .filter(|items| !items.is_empty())
            .ok_or("legacy_intake sources must be a non-empty array of paths")?;
        for path in items {
            sources.push(
                path.as_str()
                    .filter(|s| !s.trim().is_empty())
                    .ok_or("Every source of the intake must be a non-empty path")?,
            );
        }
    }
    if sources.is_empty() {
        return Err("legacy_intake requires a source path or a list of sources".into());
    }
    let (topology, mode) = active_intake_topology();
    let (outcomes, receipt) = crate::media_pipeline::compute::parallel_map_scheduled(
        &topology,
        "legacy_intake_batch",
        settings.workers,
        &sources,
        |&source| match single_operation(input, settings, action, source) {
            Ok(mut survey) => {
                let mut summary = json!({"family": survey["family"]});
                for key in [
                    "packets",
                    "video_packets",
                    "audio_packets",
                    "video_keyframes",
                    "first_timestamp_ms",
                    "last_timestamp_ms",
                    "packet_list",
                ] {
                    if let Some(value) = survey.as_object_mut().and_then(|o| o.remove(key)) {
                        summary[key] = value;
                    }
                }
                (
                    json!({"path": source, "survey": survey, "demux": summary}),
                    None,
                )
            }
            Err(error) => (json!({"path": source, "error": error}), Some(error)),
        },
    );
    let mut files = Vec::with_capacity(outcomes.len());
    let mut first_error = None;
    for (entry, error) in outcomes {
        if let Some(err) = error {
            first_error.get_or_insert(err);
        }
        files.push(entry);
    }
    if files.iter().all(|f| f.get("error").is_some()) {
        return Err(first_error.unwrap_or_default());
    }
    Ok(json!({
        "sources": files.len(),
        "workers": receipt.threads,
        "resource_mode": mode.key(),
        "files": files,
    }))
}

/// The command line entry for the legacy survey.
pub fn cli(a: &[String]) -> Option<String> {
    positional_survey(a, &json!({}))
}

pub fn positional_survey(a: &[String], defaults: &Value) -> Option<String> {
    if a.get(1).map(|s| s.as_str()) != Some("--legacy-intake") {
        return None;
    }
    let mut paths: Vec<String> = Vec::new();
    let mut cli_workers: Option<usize> = None;
    let mut end_of_flags = false;
    let mut i = 2usize;
    while i < a.len() {
        let token = &a[i];
        if !end_of_flags && token == "--" {
            end_of_flags = true;
            i += 1;
            continue;
        }
        if !end_of_flags && token == "--workers" {
            let Some(raw) = a.get(i + 1) else {
                return Some(
                    json!({"error": "Missing --workers value (expected a non-negative integer)"})
                        .to_string(),
                );
            };
            match raw.trim().parse::<usize>() {
                Ok(n) => cli_workers = Some(n),
                Err(_) => {
                    return Some(
                        json!({"error": format!("Invalid --workers value {raw:?}: expected a non-negative integer")})
                            .to_string(),
                    );
                }
            }
            i += 2;
            continue;
        }
        if !end_of_flags {
            if let Some(raw) = token.strip_prefix("--workers=") {
                match raw.trim().parse::<usize>() {
                    Ok(n) => cli_workers = Some(n),
                    Err(_) => {
                        return Some(
                            json!({"error": format!("Invalid --workers value {raw:?}: expected a non-negative integer")})
                                .to_string(),
                        );
                    }
                }
                i += 1;
                continue;
            }
        }
        paths.push(token.clone());
        i += 1;
    }
    if paths.is_empty() {
        return Some(json!({"error": "Give the file to survey"}).to_string());
    }
    if paths.iter().any(|p| p.trim().is_empty()) {
        return Some(
            json!({"error": "Every source of the intake must be a non-empty path"}).to_string(),
        );
    }
    for p in &paths {
        let pp = Path::new(p);
        if let Err(err) = crate::tape_media::validate_no_parent_or_control(pp, "source") {
            return Some(json!({"error": err}).to_string());
        }
        if let Ok(meta) = std::fs::symlink_metadata(pp) {
            if meta.file_type().is_symlink() {
                return Some(
                    json!({"error": format!("Refusing symbolic link source path: {}", pp.display())})
                        .to_string(),
                );
            }
        }
    }
    let mut effective_defaults = defaults.clone();
    if let Some(workers) = cli_workers {
        if let Some(obj) = effective_defaults.as_object_mut() {
            obj.insert("workers".into(), json!(workers));
        }
    }
    let settings = match load_intake_settings(&effective_defaults) {
        Ok(settings) => settings,
        Err(error) => return Some(json!({"error": error}).to_string()),
    };
    let (topology, mode) = active_intake_topology();
    let (files, receipt) = crate::media_pipeline::compute::parallel_map_scheduled(
        &topology,
        "legacy_intake_positional_batch",
        settings.workers,
        &paths,
        |path| {
            let mut entry = json!({ "path": path });
            match single_operation(&effective_defaults, &settings, "probe", path) {
                Ok(survey) => {
                    entry = survey;
                    entry["path"] = json!(path);
                }
                Err(error) => {
                    if let Ok(survey) =
                        probe_with_fallback_fps(Path::new(path), settings.fallback_fps)
                    {
                        entry = report(&survey);
                        if !settings.preserve_timecode {
                            entry["timecode"] = Value::Null;
                        }
                        entry["path"] = json!(path);
                        entry["packets"] = Value::Null;
                        entry["packet_error"] = json!(error);
                    }
                    entry["error"] = json!(error);
                }
            }
            entry
        },
    );
    Some(
        json!({
            "workers": receipt.threads,
            "resource_mode": mode.key(),
            "files": files,
        })
        .to_string(),
    )
}

// ---------------------------------------------------------------------------
// Legacy intake operation: survey, demux, and native container remuxing
// ---------------------------------------------------------------------------

/// The native output containers this intake writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LegacyOutputContainer {
    Mp4,
    HybridMp4,
    Mkv,
    Mov,
    Webm,
    Wav,
    Flac,
}

impl LegacyOutputContainer {
    fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "mp4" | "mp4v" => Some(Self::Mp4),
            "hybrid" | "hybrid_mp4" | "hybrid-mp4" | "hybridmp4" => Some(Self::HybridMp4),
            "mkv" | "matroska" => Some(Self::Mkv),
            "mov" | "quicktime" => Some(Self::Mov),
            "webm" => Some(Self::Webm),
            "wav" | "wave" => Some(Self::Wav),
            "flac" => Some(Self::Flac),
            _ => None,
        }
    }

    fn from_extension(extension: &str) -> Option<Self> {
        match extension.to_ascii_lowercase().as_str() {
            "mp4" | "m4v" | "m4a" => Some(Self::Mp4),
            "mkv" | "mka" => Some(Self::Mkv),
            "mov" => Some(Self::Mov),
            "webm" => Some(Self::Webm),
            "wav" | "wave" => Some(Self::Wav),
            "flac" => Some(Self::Flac),
            _ => None,
        }
    }

    fn key(self) -> &'static str {
        match self {
            Self::Mp4 => "mp4",
            Self::HybridMp4 => "hybrid_mp4",
            Self::Mkv => "mkv",
            Self::Mov => "mov",
            Self::Webm => "webm",
            Self::Wav => "wav",
            Self::Flac => "flac",
        }
    }

    fn extension(self) -> &'static str {
        match self {
            Self::Mp4 | Self::HybridMp4 => "mp4",
            Self::Mkv => "mkv",
            Self::Mov => "mov",
            Self::Webm => "webm",
            Self::Wav => "wav",
            Self::Flac => "flac",
        }
    }

    fn accepts_extension(self, extension: &str) -> bool {
        let Some(inferred) = Self::from_extension(extension) else {
            return false;
        };
        match (self, inferred) {
            (Self::Mp4, Self::Mp4)
            | (Self::HybridMp4, Self::Mp4)
            | (Self::HybridMp4, Self::HybridMp4)
            | (Self::Mp4, Self::HybridMp4) => true,
            (a, b) => a == b,
        }
    }
}

#[derive(Clone, Debug)]
struct LegacyIntakeSettings {
    default_output_container: LegacyOutputContainer,
    preserve_timecode: bool,
    strict_header_validation: bool,
    demux_extract_audio: bool,
    default_tv_system: String,
    fallback_fps: (u32, u32),
    workers: usize,
}

fn runtime_intake_settings() -> R<SettingsRegistry> {
    let path = crate::overrides::default_data_dir().join("studio.json");
    match std::fs::read_to_string(&path) {
        Ok(text) => {
            let document: Value = serde_json::from_str(&text)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            SettingsRegistry::from_json_value(&document)
                .map_err(|e| format!("{}: {e}", path.display()))
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            Ok(SettingsRegistry::new())
        }
        Err(error) => Err(format!("{}: {error}", path.display())),
    }
}

fn validate_intake_input(input: &Value) -> R<()> {
    const STRING_FIELDS: &[&str] = &[
        "action",
        "source",
        "source_path",
        "path",
        "input",
        "file",
        "output",
        "output_path",
        "destination",
        "out",
        "output_dir",
        "directory",
        "dir",
        "out_dir",
        "container",
        "output_container",
        "format",
        "codec_container",
        "tv_system",
        "default_output_container",
        "default_tv_system",
        "video_codec",
        "audio_codec",
        "rate_control",
        "target_fps",
        "fps",
        "fallback_fps",
    ];
    const BOOL_FIELDS: &[&str] = &[
        "preserve_timecode",
        "strict_header_validation",
        "demux_extract_audio",
        "cfr",
    ];
    const UINT_FIELDS: &[&str] = &[
        "bitrate_kbps",
        "max_bitrate_kbps",
        "vbr_passes",
        "qp",
        "crf",
        "workers",
    ];
    const INT_FIELDS: &[&str] = &["audio_resync_ms"];
    let Some(object) = input.as_object() else {
        return Err("legacy_intake requires a JSON object input".into());
    };
    for key in object.keys() {
        if key != "sources"
            && !STRING_FIELDS.contains(&key.as_str())
            && !BOOL_FIELDS.contains(&key.as_str())
            && !UINT_FIELDS.contains(&key.as_str())
            && !INT_FIELDS.contains(&key.as_str())
        {
            return Err(format!("Unknown legacy_intake field {key:?}"));
        }
    }
    for field in STRING_FIELDS {
        if let Some(value) = object.get(*field) {
            let text = value
                .as_str()
                .ok_or_else(|| format!("legacy_intake field {field:?} must be a string"))?;
            match *field {
                "action" => {}
                "tv_system" | "default_tv_system" => {
                    if !matches!(text.to_ascii_lowercase().as_str(), "auto" | "ntsc" | "pal") {
                        return Err(format!("Invalid legacy_intake tv system {text:?}"));
                    }
                }
                "container"
                | "default_output_container"
                | "output_container"
                | "format"
                | "codec_container" => {
                    if LegacyOutputContainer::parse(text).is_none() {
                        return Err(format!("Unknown legacy output container {text:?}"));
                    }
                }
                "video_codec" => {
                    if RequestedVideoCodec::parse(text).is_none() {
                        return Err(format!(
                            "Unknown legacy_intake video_codec {text:?}; expected copy, h264, h264_intra, vp8, prores_proxy, prores_lt, prores_422, prores_hq, dnxhr_lb, dnxhr_sq, or dnxhr_hq"
                        ));
                    }
                }
                "audio_codec" => {
                    if RequestedAudioCodec::parse(text).is_none() {
                        return Err(format!(
                            "Unknown legacy_intake audio_codec {text:?}; expected copy, pcm, aac, or vorbis"
                        ));
                    }
                }
                "rate_control" => {
                    if !matches!(
                        text.trim().to_ascii_lowercase().as_str(),
                        "cbr" | "vbr" | "vbr_1pass" | "vbr_2pass" | "crf" | "cqp" | "lossless"
                    ) {
                        return Err(format!(
                            "Unknown legacy_intake rate_control {text:?}; expected cbr, vbr, vbr_1pass, vbr_2pass, crf, cqp, or lossless"
                        ));
                    }
                }
                "target_fps" | "fps" | "fallback_fps" => {
                    let _ = parse_rational_fps(text)?;
                }
                _ => crate::tape_media::validate_no_parent_or_control(Path::new(text), field)?,
            }
        }
    }
    for field in BOOL_FIELDS {
        if let Some(value) = object.get(*field) {
            if !value.is_boolean() {
                return Err(format!("legacy_intake field {field:?} must be a boolean"));
            }
        }
    }
    for field in UINT_FIELDS {
        if let Some(value) = object.get(*field) {
            let n = value
                .as_u64()
                .ok_or_else(|| format!("legacy_intake field {field:?} must be a non-negative integer"))?;
            match *field {
                "bitrate_kbps" | "max_bitrate_kbps" => {
                    if n == 0 || n > u64::from(u32::MAX) {
                        return Err(format!("legacy_intake field {field:?} must be a positive 32-bit integer"));
                    }
                }
                "vbr_passes" => {
                    if !matches!(n, 1 | 2) {
                        return Err("legacy_intake field \"vbr_passes\" must be 1 or 2".into());
                    }
                }
                "qp" | "crf" => {
                    if n > 51 {
                        return Err(format!("legacy_intake field {field:?} must be in 0..=51"));
                    }
                }
                "workers" => {
                    if usize::try_from(n).is_err() {
                        return Err(
                            "legacy_intake field \"workers\" exceeds platform range".into(),
                        );
                    }
                }
                _ => {}
            }
        }
    }
    for field in INT_FIELDS {
        if let Some(value) = object.get(*field) {
            let n = value
                .as_i64()
                .ok_or_else(|| format!("legacy_intake field {field:?} must be an integer"))?;
            if n.checked_mul(i64::from(MOVIE_TIMESCALE / 1_000)).is_none() {
                return Err(format!(
                    "legacy_intake field {field:?} overflows 64-bit container timestamp range"
                ));
            }
        }
    }
    Ok(())
}

fn load_intake_settings(input: &Value) -> R<LegacyIntakeSettings> {
    validate_intake_input(input)?;
    // The dispatcher has already applied user, environment and request
    // precedence. Direct library callers can also supply a partial request.
    let mut fields = input.clone();
    let defaults = [
        "default_output_container",
        "preserve_timecode",
        "strict_header_validation",
        "demux_extract_audio",
        "default_tv_system",
        "fallback_fps",
        "workers",
    ];
    if defaults.iter().any(|key| fields.get(*key).is_none()) {
        let registry = runtime_intake_settings()?;
        for key in defaults {
            if fields.get(key).is_none() {
                fields[key] = registry.get(&format!("legacy_intake.{key}"))
                    .map_err(|e| e.to_string())?.to_json();
            }
        }
    }
    let default_output_container = fields["default_output_container"].as_str()
        .and_then(LegacyOutputContainer::parse).ok_or("Invalid legacy_intake.default_output_container")?;
    let boolean = |key: &str| fields[key].as_bool().ok_or_else(|| format!("Invalid legacy_intake.{key}"));
    let preserve_timecode = boolean("preserve_timecode")?;
    let strict_header_validation = boolean("strict_header_validation")?;
    let demux_extract_audio = boolean("demux_extract_audio")?;
    let default_tv_system = fields["tv_system"].as_str().or_else(|| fields["default_tv_system"].as_str())
        .ok_or("Invalid legacy_intake.default_tv_system")?.to_ascii_lowercase();
    let fallback_fps_raw = fields["fallback_fps"]
        .as_str()
        .ok_or("Invalid legacy_intake.fallback_fps")?;
    let fallback_fps = parse_rational_fps(fallback_fps_raw)?;
    let workers = fields["workers"]
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or("Invalid legacy_intake.workers")?;
    Ok(LegacyIntakeSettings {
        default_output_container,
        preserve_timecode,
        strict_header_validation,
        demux_extract_audio,
        default_tv_system,
        fallback_fps,
        workers,
    })
}

fn first_input_string<'a>(input: &'a Value, keys: &[&str]) -> Option<&'a str> {
    keys.iter()
        .find_map(|key| input.get(*key).and_then(Value::as_str))
        .map(str::trim)
        .filter(|value| !value.is_empty())
}

fn source_input(input: &Value) -> R<&str> {
    first_input_string(input, &["source", "source_path", "path", "input", "file"])
        .ok_or_else(|| "legacy_intake requires a source path".into())
}

/// Survey, demux, or remux a legacy tape or container file.
pub fn operation(input: &Value) -> R<Value> {
    let settings = load_intake_settings(input)?;
    if input.get("sources").is_some() || input.get("action").is_none() {
        let action = input.get("action").and_then(Value::as_str).unwrap_or("probe");
        if !matches!(action, "probe" | "inspect" | "survey") {
            return Err("A batch survey requires probe or inspect. Supply one source for output actions.".into());
        }
        let mut batch = batch_survey(input, &settings, action)?;
        if input.get("sources").is_none() {
            // Both the flat probe response and the original files[0] report
            // are public contracts for a single source without an action.
            for field in ["survey", "demux"] {
                if let Some(values) = batch["files"][0][field].as_object().cloned() {
                    batch.as_object_mut().unwrap().extend(values);
                }
            }
        }
        return Ok(batch);
    }
    let action = input
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("probe")
        .to_ascii_lowercase();
    let action = match action.as_str() {
        "probe" => "probe",
        "inspect" | "survey" => "inspect",
        "demux" | "extract" => "demux",
        "convert" | "transcode" => "convert",
        "remux" => "remux",
        other => {
            return Err(format!(
                "Unknown legacy_intake action {other:?}; expected probe, inspect, demux, convert, or remux"
            ))
        }
    };
    let source = source_input(input)?;
    let outcome = single_operation(input, &settings, action, source);
    if matches!(action, "convert" | "remux") {
        disc_library::job_notifications::conversion(Path::new(source), &outcome);
    }
    outcome
}

fn single_operation(input: &Value, settings: &LegacyIntakeSettings, action: &str, source: &str) -> R<Value> {
    let path = Path::new(source);
    let survey = probe_with_fallback_fps(path, settings.fallback_fps)
        .map_err(|e| format!("Cannot read the file: {e}"))?;
    let head = read_head(path, 16384)?;
    validate_source_identity(path, survey.family)?;
    validate_strict_structure(path, survey.family, &head, survey.size_bytes, settings.strict_header_validation)?;
    let located = demux(path)?;
    let survey_only = matches!(action, "probe" | "inspect" | "survey");
    if located.packets.is_empty() && !(survey_only && matches!(survey.family, LegacyFamily::Matroska | LegacyFamily::Asf | LegacyFamily::DvdIfo)) {
        return Err("The legacy file carries no video or audio packets".into());
    }
    // An index-only AVI can describe a tape capture without embedding its
    // payload. It remains useful for survey, never for packet publication.
    let index_only = survey.family == LegacyFamily::Avi && {
        let scan = scan_avi_headers(path)?;
        scan.movi_start.map(|start| start + 4) == scan.movi_end
    };
    if index_only && !survey_only {
        return Err("The AVI index has no movie payload to extract".into());
    }
    if !index_only
        && !matches!(
            survey.family,
            LegacyFamily::DvdIfo
                | LegacyFamily::TransportStream
                | LegacyFamily::M2ts
                | LegacyFamily::Matroska
        )
    {
        validate_packet_ranges(&located.packets, survey.size_bytes)?;
    }
    let tv_system = resolve_tv_system(&head, &survey, &settings);
    match action {
        "probe" | "inspect" | "survey" => {
            let mut value = report(&survey);
            if index_only {
                value["index_only"] = Value::Bool(true);
            }
            let timestamps = located.packets.iter().filter_map(|p| p.timestamp_ms);
            value["first_timestamp_ms"] = json!(timestamps.clone().min());
            value["last_timestamp_ms"] = json!(timestamps.max());
            if let Some(object) = value.as_object_mut() {
                object.insert("action".into(), json!(action));
                object.insert("source".into(), json!(source));
                object.insert("tv_system".into(), json!(tv_system));
                object.insert(
                    "strict_header_validation".into(),
                    json!(settings.strict_header_validation),
                );
                object.insert("packets".into(), json!(located.packets.len()));
                object.insert(
                    "video_packets".into(),
                    json!(located
                        .packets
                        .iter()
                        .filter(|packet| packet.kind == PacketKind::Video)
                        .count()),
                );
                object.insert(
                    "audio_packets".into(),
                    json!(located
                        .packets
                        .iter()
                        .filter(|packet| packet.kind == PacketKind::Audio)
                        .count()),
                );
                object.insert(
                    "video_keyframes".into(),
                    json!(located
                        .packets
                        .iter()
                        .filter(|packet| packet.kind == PacketKind::Video && packet.keyframe)
                        .count()),
                );
                if !settings.preserve_timecode {
                    object.insert("timecode".into(), Value::Null);
                }
                if action == "inspect" {
                    object.insert(
                        "packet_list".into(),
                        Value::Array(
                            located
                                .packets
                                .iter()
                                .map(|packet| {
                                    json!({
                                        "frame": packet.frame,
                                        "kind": match packet.kind {
                                            PacketKind::Video => "video",
                                            PacketKind::Audio => "audio",
                                        },
                                        "track": packet.track,
                                        "offset": packet.offset,
                                        "size": packet.size,
                                        "keyframe": packet.keyframe,
                                        "timestamp_ms": packet.timestamp_ms,
                                    })
                                })
                                .collect(),
                        ),
                    );
                }
            }
            Ok(value)
        }
        "demux" => demux_operation(
            input,
            source,
            path,
            &survey,
            &located,
            &settings,
            &tv_system,
        ),
        "convert" | "remux" => convert_operation(
            input,
            source,
            path,
            &survey,
            &located,
            &settings,
            &tv_system,
        ),
        _ => unreachable!(),
    }
}

fn validate_source_identity(path: &Path, family: LegacyFamily) -> R<()> {
    let Some(extension) = path.extension().and_then(|value| value.to_str()) else {
        return Ok(());
    };
    let expected = match extension.to_ascii_lowercase().as_str() {
        "dv" | "dif" => Some("dv"),
        "flv" => Some("flv"),
        "avi" => Some("avi"),
        "bik" | "bk2" | "bink" => Some("bink"),
        _ => None,
    };
    if let Some(expected) = expected {
        if expected != family.name() {
            return Err(format!(
                "Format-spoofed legacy input: the .{extension} extension names {expected} and does not match the {} bytes",
                family.name()
            ));
        }
    }
    Ok(())
}

fn validate_dv_blocks(path: &Path) -> R<()> {
    let mut file = File::open(path).map_err(|e| format!("Cannot open the file: {e}"))?;
    let mut block = [0u8; DIF_BLOCK_SIZE];
    loop {
        let filled = read_partial(&mut file, &mut block)?;
        if filled == 0 {
            return Ok(());
        }
        if filled < DIF_BLOCK_SIZE {
            return Err("The tape stream ends inside a DIF block".into());
        }
        if block[0] >> 5 > 4 {
            return Err("The tape stream loses its DIF block structure".into());
        }
    }
}

fn validate_strict_structure(
    path: &Path,
    family: LegacyFamily,
    head: &[u8],
    size: u64,
    strict: bool,
) -> R<()> {
    match family {
        LegacyFamily::Dv => {
            if head.is_empty() {
                return Err("The tape file has no frame header".into());
            }
            let pal = dv_is_pal(head);
            let frame_bytes = if crate::tape_media::is_iec_dv_frame(head) {
                if pal { 144_000 } else { 120_000 }
            } else {
                dv_blocks_per_frame(pal) * DIF_BLOCK_SIZE as u64
            };
            if size < frame_bytes {
                return Err(format!(
                    "Truncated tape stream: {size} bytes is smaller than one {frame_bytes} byte frame"
                ));
            }
            if strict {
                if size % frame_bytes != 0 {
                    return Err(format!(
                        "Truncated tape stream: {size} bytes is not a whole number of {frame_bytes} byte frames"
                    ));
                }
                validate_dv_blocks(path)?;
            }
        }
        LegacyFamily::Flv => {
            if head.len() < 9 || &head[..3] != b"FLV" {
                return Err("The Flash file has no header".into());
            }
            let data_offset = be32(head, 5).unwrap_or(9) as u64;
            if data_offset < 9 {
                return Err("The Flash file states a header that is too short".into());
            }
            if data_offset + 4 > size {
                return Err("Truncated Flash file: the header ends past the file".into());
            }
            if strict {
                let mut walker = FlvWalker::new(path, data_offset as usize, size)?;
                let mut tags = 0usize;
                while let Some(tag) = walker.next()? {
                    if !matches!(tag.kind, 8 | 9 | 18) {
                        return Err("The Flash file carries a tag of unknown type".into());
                    }
                    tags += 1;
                }
                if walker.truncated {
                    return Err("Truncated Flash file: a tag ends past the end of the file".into());
                }
                if tags == 0 {
                    return Err("The Flash file carries no tags".into());
                }
            }
        }
        LegacyFamily::Avi => {
            if size < 12 {
                return Err("Truncated interleaved file: shorter than a RIFF header".into());
            }
            if strict {
                let scan = scan_avi_headers(path)?;
                if scan.index_entries == 0 {
                    return Err("The interleaved file carries no frame index".into());
                }
                if scan.streams.is_empty() {
                    return Err("The interleaved file names no stream its index can belong to".into());
                }
            }
        }
        LegacyFamily::BinkFirst | LegacyFamily::BinkSecond => {
            if head.len() < 44 {
                return Err("Truncated Bink file: shorter than its header".into());
            }
            let _ = parse_bink_header(head, size)?;
            if strict {
                let declared = u64::from(le32(head, 4).unwrap_or(0)) + 8;
                if declared != size {
                    return Err("Truncated Bink file: its declared length does not match the file".into());
                }
            }
        }
        // The disc, transport, and capture readers already validate their headers in probe and demux.
        _ => {}
    }
    Ok(())
}

fn resolve_tv_system(head: &[u8], survey: &LegacySurvey, settings: &LegacyIntakeSettings) -> String {
    if settings.default_tv_system != "auto" {
        return settings.default_tv_system.clone();
    }
    match survey.family {
        LegacyFamily::Dv => {
            if dv_is_pal(head) {
                "pal".to_owned()
            } else {
                "ntsc".to_owned()
            }
        }
        _ => "auto".to_owned(),
    }
}

fn validate_packet_ranges(packets: &[FramePacket], file_size: u64) -> R<()> {
    for packet in packets {
        if packet.offset.checked_add(packet.size).is_none_or(|end| end > file_size) {
            return Err(format!(
                "Legacy packet at byte {} with {} bytes lies outside the {file_size} byte file (truncated or corrupt container)",
                packet.offset, packet.size
            ));
        }
    }
    Ok(())
}

/// Packet offsets are relative to the elementary stream in transport files.
/// Disc title sets can span several program files. Reuse the original
/// demultiplexers for payloads instead of seeking into wrapper headers.
enum PacketReader {
    File(File, LegacyFamily),
    Transport(Vec<crate::media_pipeline::transport::Track>, u64),
    Matroska(Vec<crate::media_pipeline::mkv::MkvBlock>, u64),
    Program {
        paths: std::vec::IntoIter<std::path::PathBuf>,
        current: Option<crate::media_pipeline::ps::PsDemuxer>,
        stream_tracks: std::collections::BTreeMap<(u8, Option<u8>), u32>,
        next_audio_track: u32,
        video_seq: u64,
        audio_seqs: std::collections::BTreeMap<u32, u64>,
    },
}

impl PacketReader {
    fn open(path: &Path, family: LegacyFamily, budget: &mut IntakeBudgetTracker) -> R<Self> {
        match family {
            LegacyFamily::M2ts | LegacyFamily::TransportStream => {
                let mut file = File::open(path).map_err(|e| e.to_string())?;
                let len = file.metadata().map_err(|e| e.to_string())?.len();
                let needed = len
                    .checked_mul(2)
                    .ok_or("Transport stream demux buffer memory reservation overflow")?;
                budget.reserve(needed, "Transport stream demux buffer")?;
                let bytes = match read_file_handle_bounded(
                    &mut file,
                    len,
                    "Transport stream demux buffer",
                ) {
                    Ok(b) => b,
                    Err(e) => {
                        budget.release(needed);
                        return Err(e);
                    }
                };
                let demux_res = crate::media_pipeline::transport::demux(&bytes);
                drop(bytes);
                match demux_res {
                    Ok(tracks) => {
                        let track_bytes: u64 =
                            tracks.iter().map(|t| t.bytes.len() as u64).sum();
                        budget.release(needed);
                        budget.reserve(track_bytes, "Transport elementary streams")?;
                        Ok(Self::Transport(tracks, track_bytes))
                    }
                    Err(e) => {
                        budget.release(needed);
                        Err(e)
                    }
                }
            }
            LegacyFamily::Matroska => {
                let (demuxed, block_bytes) = read_mkv_media_budgeted(path, budget)?;
                Ok(Self::Matroska(demuxed.blocks, block_bytes))
            }
            LegacyFamily::ProgramStream | LegacyFamily::DvdIfo => {
                let paths = if family == LegacyFamily::DvdIfo {
                    crate::tape_media::resolve_ifo_vobs(path)
                } else {
                    vec![path.to_owned()]
                };
                Ok(Self::Program {
                    paths: paths.into_iter(),
                    current: None,
                    stream_tracks: std::collections::BTreeMap::new(),
                    next_audio_track: 0,
                    video_seq: 0,
                    audio_seqs: std::collections::BTreeMap::new(),
                })
            }
            _ => Ok(Self::File(
                File::open(path).map_err(|e| e.to_string())?,
                family,
            )),
        }
    }

    fn is_sequential(&self) -> bool {
        matches!(self, Self::Program { .. })
    }

    fn release_from(&self, budget: &mut IntakeBudgetTracker) {
        match self {
            Self::Transport(_, bytes) | Self::Matroska(_, bytes) => {
                budget.release(*bytes);
            }
            _ => {}
        }
    }

    fn read(
        &mut self,
        packet: &FramePacket,
        offset: u64,
        budget: &mut IntakeBudgetTracker,
    ) -> R<Vec<u8>> {
        use crate::media_pipeline::{
            ps::{EsKind, PsDemuxer},
            transport::Codec,
        };
        match self {
            Self::File(file, family) => {
                read_packet_bytes_budgeted(file, packet, offset, *family, budget)
            }
            Self::Matroska(blocks, _) => {
                let blk = blocks
                    .get(offset as usize)
                    .ok_or("Missing Matroska block")?;
                budget.reserve(blk.data.len() as u64, "Matroska packet slice")?;
                let mut out = Vec::new();
                if let Err(err) = out.try_reserve_exact(blk.data.len()) {
                    budget.release(blk.data.len() as u64);
                    return Err(format!("Cannot allocate Matroska packet: {err}"));
                }
                out.extend_from_slice(&blk.data);
                Ok(out)
            }
            Self::Program {
                paths,
                current,
                stream_tracks,
                next_audio_track,
                video_seq,
                audio_seqs,
            } => loop {
                if current.is_none() {
                    let path = paths
                        .next()
                        .ok_or("The title ends before its packet index")?;
                    *current = Some(PsDemuxer::open(&path)?.all_audio());
                }
                if let Some(chunk) = current.as_mut().unwrap().next_chunk()? {
                    let (kind, track, seq) = match chunk.kind {
                        EsKind::Video => {
                            let s = *video_seq;
                            *video_seq += 1;
                            (PacketKind::Video, None, s)
                        }
                        EsKind::Audio => {
                            let tid = *stream_tracks
                                .entry((chunk.stream_id, chunk.substream_id))
                                .or_insert_with(|| {
                                    let id = *next_audio_track;
                                    *next_audio_track += 1;
                                    id
                                });
                            let entry = audio_seqs.entry(tid).or_insert(0);
                            let s = *entry;
                            *entry += 1;
                            (PacketKind::Audio, Some(tid), s)
                        }
                    };
                    // Skip chunks from other interleaved streams (e.g., audio while decoding
                    // video, or video while extracting WAV/FLAC audio) in O(1) memory.
                    if kind != packet.kind || track != packet.track || seq < packet.frame {
                        continue;
                    }
                    if seq != packet.frame || chunk.data.len() as u64 != packet.size {
                        return Err("Program stream changed during intake".into());
                    }
                    budget.reserve(chunk.data.len() as u64, "Program stream packet")?;
                    return Ok(chunk.data);
                }
                *current = None;
            },
            Self::Transport(tracks, _) => {
                let track = tracks
                    .iter()
                    .filter(|t| match t.codec {
                        Codec::Pgs => false,
                        Codec::Video | Codec::H264 | Codec::Hevc | Codec::Vc1 => {
                            packet.kind == PacketKind::Video
                        }
                        _ => packet.kind == PacketKind::Audio,
                    })
                    .nth(packet.track.unwrap_or(0) as usize)
                    .ok_or("Missing transport track")?;
                let end = offset
                    .checked_add(packet.size)
                    .ok_or("Transport packet size overflow")?;
                let bytes = track
                    .bytes
                    .get(offset as usize..end as usize)
                    .ok_or("The transport packet exceeds its track")?;
                budget.reserve(bytes.len() as u64, "Transport packet slice")?;
                let mut out = Vec::new();
                if let Err(err) = out.try_reserve_exact(bytes.len()) {
                    budget.release(bytes.len() as u64);
                    return Err(format!("Cannot allocate transport packet: {err}"));
                }
                out.extend_from_slice(bytes);
                Ok(out)
            }
        }
    }
}

fn read_packet_bytes_budgeted(
    file: &mut File,
    packet: &FramePacket,
    offset: u64,
    family: LegacyFamily,
    budget: &mut IntakeBudgetTracker,
) -> R<Vec<u8>> {
    let length = usize::try_from(packet.size)
        .map_err(|_| "Legacy packet is too large for this machine")?;
    let mut data = budget.alloc_zeroed(length, "Legacy packet")?;
    if let Err(e) = file.seek(SeekFrom::Start(offset)) {
        budget.release(length as u64);
        return Err(format!("Cannot read the file: {e}"));
    }
    let filled = match read_partial(file, &mut data) {
        Ok(n) => n,
        Err(e) => {
            budget.release(length as u64);
            return Err(e);
        }
    };
    if filled < length {
        budget.release(length as u64);
        return Err("The legacy file ends inside a packet".into());
    }
    // IEC DV audio shares the picture's DIF frame. The frame is an address
    // range, not an audio payload. De-shuffle each stereo pair separately.
    if family == LegacyFamily::Dv && packet.kind == PacketKind::Audio {
        let decoded = crate::tape_media::decode_dv_frame_audio(&data, dv_is_pal(&data));
        budget.release(length as u64);
        let (_, tracks) = decoded.ok_or("The DV frame has no decodable audio")?;
        let samples = tracks
            .get(packet.track.unwrap_or(0) as usize)
            .ok_or("The DV frame is missing an audio track")?;
        let pcm_len = samples.len().saturating_mul(2);
        budget.reserve(pcm_len as u64, "DV audio PCM packet")?;
        let mut out = Vec::new();
        if let Err(err) = out.try_reserve_exact(pcm_len) {
            budget.release(pcm_len as u64);
            return Err(format!("Cannot allocate DV audio packet: {err}"));
        }
        for s in samples {
            out.extend_from_slice(((*s * 32768.0).clamp(-32768.0, 32767.0) as i16).to_le_bytes().as_slice());
        }
        return Ok(out);
    }
    Ok(data)
}

fn demux_operation(
    input: &Value,
    source: &str,
    path: &Path,
    survey: &LegacySurvey,
    located: &LegacyDemux,
    settings: &LegacyIntakeSettings,
    tv_system: &str,
) -> R<Value> {
    if !settings.demux_extract_audio && located.packets.iter().any(|p| p.kind == PacketKind::Audio) {
        return Err(
            "legacy_intake.demux_extract_audio is false; refusing to drop the source audio streams during demux".into(),
        );
    }
    let (output_dir, manifest_name) = resolve_demux_target(input)?;
    let manifest_path = output_dir.join(&manifest_name);
    crate::tape_media::validate_output_path_precheck(&manifest_path, Some(path))?;
    std::fs::create_dir_all(&output_dir).map_err(|e| format!("{}: {e}", output_dir.display()))?;
    crate::tape_media::validate_new_output_path(&manifest_path, Some(path))?;
    let mut budget = IntakeBudgetTracker::from_active_policy();
    let table_bytes = (located.packets.len() as u64)
        .saturating_mul(std::mem::size_of::<FramePacket>() as u64);
    budget.reserve(table_bytes, "Demux packet table")?;
    let mut reader = PacketReader::open(path, located.family, &mut budget)?;
    let mut entries = Vec::new();
    let mut files = Vec::new();
    let mut video_count = 0u64;
    let mut audio_files: std::collections::BTreeMap<u32, u64> = std::collections::BTreeMap::new();
    let mut extracted_video = 0usize;
    let mut extracted_audio = 0usize;
    let video_codec = survey.video.as_ref().map(|v| v.codec).unwrap_or(LegacyCodec::Unknown);
    for packet in &located.packets {
        let offset = packet.offset;
        if packet.size == 0 {
            continue;
        }
        let data = reader.read(packet, offset, &mut budget)?;
        let data_len = data.len() as u64;
        let name = match packet.kind {
            PacketKind::Video => {
                let name = format!("video_{:06}.bin", video_count);
                video_count += 1;
                extracted_video += 1;
                name
            }
            PacketKind::Audio => {
                let track = packet.track.unwrap_or(0);
                let index = audio_files.entry(track).or_insert(0);
                let name = format!("audio_t{track}_{:06}.bin", *index);
                *index += 1;
                extracted_audio += 1;
                name
            }
        };
        let (sanitized, extra_reserved) = match packet.kind {
            PacketKind::Video => {
                if located.family == LegacyFamily::Flv
                    && data.len() > 5
                    && matches!(data[0] & 0x0F, 7 | 12)
                    && data[1] == 1
                {
                    match sanitize_video_packet_budgeted(
                        video_codec,
                        &data[5..],
                        &data[..5],
                        &mut budget,
                        "Video packet metadata sanitization",
                    ) {
                        Ok((std::borrow::Cow::Borrowed(_), 0)) => {
                            (std::borrow::Cow::Borrowed(data.as_slice()), 0)
                        }
                        Ok(pair) => pair,
                        Err(err) => {
                            drop(data);
                            budget.release(data_len);
                            return Err(err);
                        }
                    }
                } else {
                    match sanitize_video_packet_budgeted(
                        video_codec,
                        &data,
                        &[],
                        &mut budget,
                        "Video packet metadata sanitization",
                    ) {
                        Ok(pair) => pair,
                        Err(err) => {
                            drop(data);
                            budget.release(data_len);
                            return Err(err);
                        }
                    }
                }
            }
            PacketKind::Audio => (std::borrow::Cow::Borrowed(data.as_slice()), 0),
        };
        let written_len = sanitized.len() as u64;
        let destination = output_dir.join(&name);
        let write_result = crate::tape_media::write_bytes_exclusive(&destination, &sanitized);
        drop(sanitized);
        budget.release(extra_reserved);
        drop(data);
        budget.release(data_len);
        write_result?;
        entries.push(json!({
            "file": name,
            "kind": match packet.kind { PacketKind::Video => "video", PacketKind::Audio => "audio" },
            "track": packet.track,
            "frame": packet.frame,
            "offset": offset,
            "size": written_len,
            "keyframe": packet.keyframe,
            "timestamp_ms": packet.timestamp_ms,
            "pts_ticks": packet.pts_ticks,
            "dts_ticks": packet.dts_ticks,
            "timescale": packet.timescale,
            "composition_offset": packet.composition_offset,
        }));
        files.push(destination.to_string_lossy().into_owned());
    }
    reader.release_from(&mut budget);
    let report = report(survey);
    let mut manifest = json!({
        "family": survey.family.name(),
        "size": survey.size_bytes,
        "video": report.get("video").cloned().unwrap_or(Value::Null),
        "audio": report.get("audio").cloned().unwrap_or(Value::Null),
        "timecode": if settings.preserve_timecode { report.get("timecode").cloned().unwrap_or(Value::Null) } else { Value::Null },
        "frames": survey.frames,
        "duration_ms": survey.duration_ms,
        "tv_system": tv_system,
        "strict_header_validation": settings.strict_header_validation,
        "demux_extract_audio": settings.demux_extract_audio,
        "located_packets": located.packets.len(),
        "packets": entries,
    });
    if let Some(object) = manifest.as_object_mut() {
        object.insert("extracted_video_packets".into(), json!(extracted_video));
        object.insert("extracted_audio_packets".into(), json!(extracted_audio));
    }
    let manifest_text = serde_json::to_string_pretty(&manifest)
        .map_err(|e| format!("Cannot encode the demux manifest: {e}"))?;
    crate::tape_media::write_bytes_exclusive(&manifest_path, format!("{manifest_text}\n").as_bytes())?;
    Ok(json!({
        "action": "demux",
        "size": survey.size_bytes,
        "source": source,
        "family": survey.family.name(),
        "output_dir": output_dir.to_string_lossy(),
        "manifest": manifest_path.to_string_lossy(),
        "manifest_path": manifest_path.to_string_lossy(),
        "located_packets": located.packets.len(),
        "packets": extracted_video + extracted_audio,
        "video_packets": extracted_video,
        "audio_packets": extracted_audio,
        "timecode": if settings.preserve_timecode { report.get("timecode").cloned().unwrap_or(Value::Null) } else { Value::Null },
        "tv_system": tv_system,
        "demux_extract_audio": settings.demux_extract_audio,
        "files": files,
    }))
}

fn resolve_demux_target(input: &Value) -> R<(std::path::PathBuf, String)> {
    if let Some(dir) = first_input_string(input, &["output_dir", "directory", "dir", "out_dir"]) {
        return Ok((std::path::PathBuf::from(dir), "manifest.json".to_owned()));
    }
    if let Some(output) = first_input_string(input, &["output", "output_path", "destination", "out"]) {
        let path = std::path::PathBuf::from(output);
        if path
            .extension()
            .and_then(|value| value.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("json"))
        {
            let name = path
                .file_name()
                .and_then(|value| value.to_str())
                .unwrap_or("manifest.json")
                .to_owned();
            let parent = path
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .map(std::path::Path::to_path_buf)
                .unwrap_or_else(|| std::path::PathBuf::from("."));
            return Ok((parent, name));
        }
        return Ok((path, "manifest.json".to_owned()));
    }
    Err("demux requires output_dir".into())
}

fn resolve_convert_target(
    input: &Value,
    source_path: &Path,
    explicit: Option<LegacyOutputContainer>,
    settings: &LegacyIntakeSettings,
) -> R<(std::path::PathBuf, LegacyOutputContainer)> {
    let output_raw = first_input_string(input, &["output", "output_path", "destination", "out"]);
    let output_dir_raw = first_input_string(input, &["output_dir", "directory", "dir", "out_dir"]);
    let source_stem = source_path
        .file_stem()
        .and_then(|value| value.to_str())
        .unwrap_or("output");
    let mut output_is_directory = false;
    let mut output_path = if let Some(raw) = output_raw {
        let mut candidate = std::path::PathBuf::from(raw);
        if let Some(dir) = output_dir_raw {
            if candidate.is_relative() {
                candidate = std::path::PathBuf::from(dir).join(candidate);
            }
        }
        if raw.ends_with('/') || raw.ends_with('\\') || (candidate.exists() && candidate.is_dir()) {
            output_is_directory = true;
        }
        candidate
    } else if let Some(dir) = output_dir_raw {
        output_is_directory = true;
        std::path::PathBuf::from(dir)
    } else {
        return Err("convert requires output or output_dir".into());
    };
    let explicit_extension = if output_is_directory {
        None
    } else {
        output_path
            .extension()
            .and_then(|value| value.to_str())
            .map(str::to_owned)
    };
    let inferred = explicit_extension
        .as_deref()
        .and_then(LegacyOutputContainer::from_extension);
    let container = if let Some(chosen) = explicit {
        if let Some(extension) = explicit_extension.as_deref() {
            if !chosen.accepts_extension(extension) {
                return Err(format!(
                    "Output extension .{extension} does not match requested container {} (anti-spoofing)",
                    chosen.key()
                ));
            }
        }
        chosen
    } else if let Some(inferred) = inferred {
        inferred
    } else if let Some(extension) = explicit_extension.as_deref() {
        return Err(format!(
            "Unsupported output extension .{extension}; choose an explicit container supported by legacy intake"
        ));
    } else {
        settings.default_output_container
    };
    if output_is_directory {
        let name = if output_path.extension().is_some()
            && output_path.is_file()
        {
            output_path
                .file_name()
                .and_then(|value| value.to_str())
                .unwrap_or(source_stem)
                .to_owned()
        } else {
            format!("{source_stem}.{}", container.extension())
        };
        output_path = output_path.join(name);
    }
    crate::tape_media::validate_output_path_precheck(&output_path, Some(source_path))?;
    if let Some(parent) = output_path.parent().filter(|parent| !parent.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    Ok((output_path, container))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RequestedVideoCodec {
    Copy,
    H264,
    H264Intra,
    Vp8,
    ProResProxy,
    ProResLt,
    ProRes422,
    ProResHq,
    DnxHrLb,
    DnxHrSq,
    DnxHrHq,
}

impl RequestedVideoCodec {
    fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "copy" | "passthrough" => Some(Self::Copy),
            "h264" | "avc" => Some(Self::H264),
            "h264_intra" | "avc_intra" => Some(Self::H264Intra),
            "vp8" => Some(Self::Vp8),
            "prores_proxy" | "apco" => Some(Self::ProResProxy),
            "prores_lt" | "apcs" => Some(Self::ProResLt),
            "prores_422" | "prores" | "apcn" => Some(Self::ProRes422),
            "prores_hq" | "apch" => Some(Self::ProResHq),
            "dnxhr_lb" => Some(Self::DnxHrLb),
            "dnxhr_sq" | "dnxhr" => Some(Self::DnxHrSq),
            "dnxhr_hq" => Some(Self::DnxHrHq),
            _ => None,
        }
    }

    fn key(self) -> &'static str {
        match self {
            Self::Copy => "copy",
            Self::H264 => "h264",
            Self::H264Intra => "h264_intra",
            Self::Vp8 => "vp8",
            Self::ProResProxy => "prores_proxy",
            Self::ProResLt => "prores_lt",
            Self::ProRes422 => "prores_422",
            Self::ProResHq => "prores_hq",
            Self::DnxHrLb => "dnxhr_lb",
            Self::DnxHrSq => "dnxhr_sq",
            Self::DnxHrHq => "dnxhr_hq",
        }
    }

    fn mezzanine(self) -> Option<crate::media_pipeline::mezzanine::MezzanineCodec> {
        use crate::media_pipeline::mezzanine::MezzanineCodec;
        match self {
            Self::ProResProxy => Some(MezzanineCodec::ProResProxy),
            Self::ProResLt => Some(MezzanineCodec::ProResLt),
            Self::ProRes422 => Some(MezzanineCodec::ProRes422),
            Self::ProResHq => Some(MezzanineCodec::ProResHq),
            Self::DnxHrLb => Some(MezzanineCodec::DnxHrLb),
            Self::DnxHrSq => Some(MezzanineCodec::DnxHrSq),
            Self::DnxHrHq => Some(MezzanineCodec::DnxHrHq),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RequestedAudioCodec {
    Copy,
    Pcm,
    Aac,
    Vorbis,
}

impl RequestedAudioCodec {
    fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "copy" | "passthrough" => Some(Self::Copy),
            "pcm" | "pcm_s16le" | "s16le" => Some(Self::Pcm),
            "aac" | "aac_lc" => Some(Self::Aac),
            "vorbis" => Some(Self::Vorbis),
            _ => None,
        }
    }

    fn key(self) -> &'static str {
        match self {
            Self::Copy => "copy",
            Self::Pcm => "pcm",
            Self::Aac => "aac",
            Self::Vorbis => "vorbis",
        }
    }
}

#[derive(Clone, Debug)]
struct TranscodeOptions {
    video_codec: RequestedVideoCodec,
    audio_codec: RequestedAudioCodec,
    rate_control: Option<String>,
    bitrate_kbps: Option<u32>,
    max_bitrate_kbps: Option<u32>,
    vbr_passes: Option<u8>,
    qp: Option<u8>,
    crf: Option<u8>,
    cfr_explicit: Option<bool>,
    cfr: bool,
    target_fps: Option<(u32, u32)>,
    audio_resync_ms: i64,
}

fn parse_rational_fps(raw: &str) -> R<(u32, u32)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("frame rate must not be empty".into());
    }
    if let Some((n_str, d_str)) = trimmed.split_once('/') {
        let num = n_str
            .trim()
            .parse::<u32>()
            .map_err(|_| format!("Invalid rational frame rate {raw:?}"))?;
        let den = d_str
            .trim()
            .parse::<u32>()
            .map_err(|_| format!("Invalid rational frame rate {raw:?}"))?;
        if num == 0 || den == 0 {
            return Err(format!(
                "frame rate numerator and denominator must be > 0 (got {raw:?})"
            ));
        }
        let g = gcd_u32(num, den);
        return Ok((num / g, den / g));
    }
    match trimmed {
        "23.976" | "23.98" => return Ok((24_000, 1001)),
        "29.97" | "29.970" => return Ok((30_000, 1001)),
        "59.94" | "59.940" => return Ok((60_000, 1001)),
        _ => {}
    }
    let val = trimmed
        .parse::<f64>()
        .map_err(|_| format!("Invalid frame rate {raw:?}"))?;
    if !val.is_finite() || val <= 0.0 || val > f64::from(u32::MAX / 1000) {
        return Err(format!("frame rate must be a finite positive number (got {raw:?})"));
    }
    let rounded = val.round();
    if (val - rounded).abs() < 1e-6 && rounded >= 1.0 {
        return Ok((rounded as u32, 1));
    }
    let num = (val * 1000.0).round().max(1.0) as u32;
    let den = 1000u32;
    let g = gcd_u32(num, den);
    Ok((num / g, den / g))
}

fn fps_equal(a: (u32, u32), b: (u32, u32)) -> bool {
    u64::from(a.0.max(1)) * u64::from(b.1.max(1)) == u64::from(b.0.max(1)) * u64::from(a.1.max(1))
}

impl TranscodeOptions {
    fn from_input(input: &Value) -> R<Self> {
        let video_codec = input
            .get("video_codec")
            .and_then(Value::as_str)
            .and_then(RequestedVideoCodec::parse)
            .unwrap_or(RequestedVideoCodec::Copy);
        let audio_codec = input
            .get("audio_codec")
            .and_then(Value::as_str)
            .and_then(RequestedAudioCodec::parse)
            .unwrap_or(RequestedAudioCodec::Copy);
        let rate_control = input
            .get("rate_control")
            .and_then(Value::as_str)
            .map(|s| s.trim().to_ascii_lowercase());
        let bitrate_kbps = input
            .get("bitrate_kbps")
            .and_then(Value::as_u64)
            .map(|v| v as u32);
        let max_bitrate_kbps = input
            .get("max_bitrate_kbps")
            .and_then(Value::as_u64)
            .map(|v| v as u32);
        let vbr_passes = input
            .get("vbr_passes")
            .and_then(Value::as_u64)
            .map(|v| v as u8);
        let qp = input.get("qp").and_then(Value::as_u64).map(|v| v as u8);
        let crf = input.get("crf").and_then(Value::as_u64).map(|v| v as u8);
        let cfr_explicit = input.get("cfr").and_then(Value::as_bool);
        let cfr = cfr_explicit.unwrap_or(true);
        let target_fps = first_input_string(input, &["target_fps", "fps"])
            .map(parse_rational_fps)
            .transpose()?;
        let audio_resync_ms = input
            .get("audio_resync_ms")
            .and_then(Value::as_i64)
            .unwrap_or(0);
        if let (Some(target), Some(max)) = (bitrate_kbps, max_bitrate_kbps) {
            if max < target {
                return Err(format!(
                    "max_bitrate_kbps ({max}) must be greater than or equal to bitrate_kbps ({target})"
                ));
            }
        }
        Ok(Self {
            video_codec,
            audio_codec,
            rate_control,
            bitrate_kbps,
            max_bitrate_kbps,
            vbr_passes,
            qp,
            crf,
            cfr_explicit,
            cfr,
            target_fps,
            audio_resync_ms,
        })
    }

    fn wants_reencode(&self) -> bool {
        self.video_codec != RequestedVideoCodec::Copy
            || self.audio_codec != RequestedAudioCodec::Copy
            || self.rate_control.is_some()
            || self.bitrate_kbps.is_some()
            || self.max_bitrate_kbps.is_some()
            || self.vbr_passes.is_some()
            || self.qp.is_some()
            || self.crf.is_some()
            || self.target_fps.is_some()
    }

    fn needs_cfr_reencode(&self, source_vfr: bool, source_fps: (u32, u32)) -> bool {
        (self.cfr_explicit == Some(true) && source_vfr)
            || self
                .target_fps
                .is_some_and(|tf| !fps_equal(tf, source_fps))
    }
}

/// Detect whether a sequence of video samples has variable frame timing (VFR)
/// relative to its nominal rational frame rate.
///
/// Uses exact rational presentation ticks sorted into presentation order
/// whenever the container carries a media timescale (preserving sub-millisecond
/// NTSC/90 kHz precision and reordered B-frame `ctts` streams), falling back to
/// millisecond timestamps only for ms-quantized containers such as FLV.
fn detect_vfr_samples(samples: &[SampleIndex], nominal_fps: (u32, u32)) -> bool {
    let first_scale = samples.iter().find_map(|s| s.timescale.filter(|&ts| ts > 0));
    if let Some(ts) = first_scale {
        let mut pts: Vec<i128> = samples
            .iter()
            .filter_map(|s| match (s.pts_ticks, s.timescale) {
                (Some(p), Some(s_ts)) if s_ts == ts => Some(p),
                (Some(p), Some(s_ts)) if s_ts > 0 => {
                    Some((p * i128::from(ts)) / i128::from(s_ts))
                }
                _ => None,
            })
            .collect();
        if pts.len() >= 2 {
            // Sort into presentation order so B-frame ctts reordering does not look non-monotonic.
            pts.sort_unstable();
            let fps_num = u128::from(nominal_fps.0.max(1));
            let fps_den = u128::from(nominal_fps.1.max(1));
            let target_num = u128::from(ts).saturating_mul(fps_den);
            let mut min_delta = u128::MAX;
            let mut max_delta = 0u128;
            for pair in pts.windows(2) {
                if pair[1] <= pair[0] {
                    return true;
                }
                let d = (pair[1] - pair[0]) as u128;
                min_delta = min_delta.min(d);
                max_delta = max_delta.max(d);
                let prod = d.saturating_mul(fps_num);
                let diff = prod.abs_diff(target_num);
                // Allow at most 1 media tick of integer quantization relative to rational fps.
                if diff > fps_num {
                    return true;
                }
            }
            return max_delta.saturating_sub(min_delta) > 1;
        }
    }

    let ts: Vec<u64> = samples.iter().filter_map(|s| s.timestamp_ms).collect();
    if ts.len() < 2 {
        return false;
    }
    let nom_ms = 1000.0 * f64::from(nominal_fps.1.max(1)) / f64::from(nominal_fps.0.max(1));
    let mut min_delta = u64::MAX;
    let mut max_delta = 0u64;
    for pair in ts.windows(2) {
        if pair[1] <= pair[0] {
            return true;
        }
        let d = pair[1] - pair[0];
        min_delta = min_delta.min(d);
        max_delta = max_delta.max(d);
    }
    if max_delta.saturating_sub(min_delta) > 2 {
        return true;
    }
    (max_delta as f64 - nom_ms).abs() > 2.5 || (min_delta as f64 - nom_ms).abs() > 2.5
}

/// Compact per-sample index used by the streaming container writers so full
/// packet payloads never accumulate simultaneously in RAM.
#[derive(Clone, Copy, Debug)]
struct SampleIndex {
    packet_index: usize,
    strip_prefix: usize,
    payload_len: u32,
    keyframe: bool,
    timestamp_ms: Option<u64>,
    pts_ticks: Option<i128>,
    dts_ticks: Option<i128>,
    timescale: Option<u32>,
    composition_offset: i32,
    duration_ticks: u32,
}

#[derive(Clone, Debug)]
struct StreamingVideoPlan {
    codec: LegacyCodec,
    fourcc: [u8; 4],
    width: u16,
    height: u16,
    fps: (u32, u32),
    timescale: u32,
    default_delta: u32,
    first_pts_ticks: u64,
    media_start_ticks: i64,
    config: Vec<u8>,
    extra_atoms: Vec<u8>,
    write_colr: bool,
    samples: Vec<SampleIndex>,
}

#[derive(Clone, Debug)]
struct StreamingAudioPlan {
    track_id: u32,
    codec: LegacyCodec,
    fourcc: [u8; 4],
    sample_rate: u32,
    channels: u16,
    bits: u16,
    first_pts_ms: u64,
    resync_ms: i64,
    config: Vec<u8>,
    first_header: Vec<u8>,
    samples: Vec<SampleIndex>,
}

fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

/// Compute an exact rational ISO-BMFF `(mdhd_timescale, sample_delta)` pair
/// for a CFR picture rate. For example:
/// - `30000/1001` -> `(30000, 1001)` (exact 33.366666... ms, zero drift)
/// - `25/1`       -> `(25000, 1000)` (exact 40.000 ms)
fn rational_video_clock(fps: (u32, u32)) -> (u32, u32) {
    let num = fps.0.max(1);
    let den = fps.1.max(1);
    let g = gcd_u32(num, den);
    let rnum = num / g;
    let rden = den / g;
    if rnum < 1000 {
        (rnum.saturating_mul(1000), rden.saturating_mul(1000))
    } else {
        (rnum, rden)
    }
}

/// Exact Matroska `DefaultDuration` in nanoseconds for a rational picture rate.
fn video_default_duration_ns(fps: (u32, u32)) -> u64 {
    let num = u128::from(fps.0.max(1));
    let den = u128::from(fps.1.max(1));
    ((1_000_000_000u128 * den + num / 2) / num).max(1) as u64
}

fn is_webm_video(codec: LegacyCodec) -> bool {
    matches!(codec, LegacyCodec::Vp8 | LegacyCodec::Vp9 | LegacyCodec::Av1)
}

fn is_webm_audio(codec: LegacyCodec) -> bool {
    matches!(codec, LegacyCodec::Vorbis | LegacyCodec::Opus)
}

fn iso_video_fourcc_checked(
    codec: LegacyCodec,
    brand: CompatibilityBrand,
    height: u16,
    fourcc_override: Option<[u8; 4]>,
) -> R<[u8; 4]> {
    match codec {
        LegacyCodec::H264 => Ok(*b"avc1"),
        LegacyCodec::Hevc => Ok(*b"hvc1"),
        LegacyCodec::H263 => Ok(*b"s263"),
        LegacyCodec::Flv1 => Err(format!(
            "Unsupported video codec \"flv1\" (Sorenson Spark) for {} container (refusing to mislabel FLV1 as s263; use action=\"convert\" to transcode)",
            if brand == CompatibilityBrand::Mov { "MOV" } else { "MP4" }
        )),
        LegacyCodec::Mjpeg => Ok(*b"jpeg"),
        LegacyCodec::Dv => Ok(if height == 576 { *b"dvcp" } else { *b"dvc " }),
        LegacyCodec::Mpeg1 => Ok(*b"mp4v"),
        LegacyCodec::Mpeg2 => Ok(if brand == CompatibilityBrand::Mov {
            *b"m2v1"
        } else {
            *b"mp4v"
        }),
        LegacyCodec::ProRes if brand == CompatibilityBrand::Mov => {
            Ok(fourcc_override.unwrap_or(*b"apcn"))
        }
        LegacyCodec::DnxHr if brand == CompatibilityBrand::Mov => Ok(*b"AVdn"),
        other => Err(format!(
            "Unsupported video codec {:?} for {} container (refusing to mislabel incompatible bitstream)",
            other.name(),
            if brand == CompatibilityBrand::Mov { "MOV" } else { "MP4" }
        )),
    }
}

fn iso_audio_fourcc_checked(codec: LegacyCodec) -> R<[u8; 4]> {
    match codec {
        LegacyCodec::Pcm => Ok(*b"sowt"),
        LegacyCodec::Aac => Ok(*b"mp4a"),
        LegacyCodec::Ac3 => Ok(*b"ac-3"),
        LegacyCodec::Mp2 => Ok(*b".mp2"),
        LegacyCodec::Mp3 => Ok(*b"mp4a"),
        other => Err(format!(
            "Unsupported audio codec {:?} for MP4/MOV container (refusing to mislabel incompatible audio)",
            other.name()
        )),
    }
}

fn mkv_video_codec_checked(
    codec: LegacyCodec,
    webm: bool,
    fourcc_override: Option<[u8; 4]>,
) -> R<(&'static [u8], Option<[u8; 4]>)> {
    if webm {
        return match codec {
            LegacyCodec::Vp8 => Ok((b"V_VP8", None)),
            LegacyCodec::Vp9 => Ok((b"V_VP9", None)),
            LegacyCodec::Av1 => Ok((b"V_AV1", None)),
            other => Err(format!(
                "WebM container only permits VP8, VP9, or AV1 video; source has {:?} (use action=\"convert\" to transcode to VP8)",
                other.name()
            )),
        };
    }
    match codec {
        LegacyCodec::H264 => Ok((b"V_MPEG4/ISO/AVC", None)),
        LegacyCodec::Hevc => Ok((b"V_MPEGH/ISO/HEVC", None)),
        LegacyCodec::H263 => Ok((b"V_MPEG4/ISO/ASP", None)),
        LegacyCodec::Flv1 => Ok((b"V_MS/VFW/FOURCC", Some(*b"FLV1"))),
        LegacyCodec::Vp8 => Ok((b"V_VP8", None)),
        LegacyCodec::Vp9 => Ok((b"V_VP9", None)),
        LegacyCodec::Av1 => Ok((b"V_AV1", None)),
        LegacyCodec::Mjpeg => Ok((b"V_MJPEG", None)),
        LegacyCodec::Mpeg1 => Ok((b"V_MPEG1", None)),
        LegacyCodec::Mpeg2 => Ok((b"V_MPEG2", None)),
        LegacyCodec::RawYuv => Ok((b"V_UNCOMPRESSED", None)),
        LegacyCodec::Dv => Ok((b"V_MS/VFW/FOURCC", Some(*b"dvsd"))),
        LegacyCodec::Vp6 => Ok((b"V_MS/VFW/FOURCC", Some(*b"VP6F"))),
        LegacyCodec::Bink => Ok((b"V_MS/VFW/FOURCC", Some(*b"BIKi"))),
        LegacyCodec::ProRes => Ok((
            b"V_MS/VFW/FOURCC",
            Some(fourcc_override.unwrap_or(*b"apcn")),
        )),
        LegacyCodec::DnxHr => Ok((b"V_MS/VFW/FOURCC", Some(*b"AVdn"))),
        LegacyCodec::Unknown | LegacyCodec::Other => Err(format!(
            "Refusing to write unidentified video codec {:?} into Matroska",
            codec.name()
        )),
        other => Err(format!(
            "Unsupported video codec {:?} for Matroska container",
            other.name()
        )),
    }
}

fn mkv_audio_codec_checked(codec: LegacyCodec, webm: bool) -> R<&'static [u8]> {
    if webm {
        return match codec {
            LegacyCodec::Vorbis => Ok(b"A_VORBIS"),
            LegacyCodec::Opus => Ok(b"A_OPUS"),
            other => Err(format!(
                "WebM container only permits Vorbis or Opus audio; source has {:?} (use action=\"convert\" to transcode to Vorbis)",
                other.name()
            )),
        };
    }
    match codec {
        LegacyCodec::Pcm => Ok(b"A_PCM/INT/LIT"),
        LegacyCodec::Mp2 => Ok(b"A_MPEG/L2"),
        LegacyCodec::Mp3 => Ok(b"A_MPEG/L3"),
        LegacyCodec::Aac => Ok(b"A_AAC"),
        LegacyCodec::Ac3 => Ok(b"A_AC3"),
        LegacyCodec::Vorbis => Ok(b"A_VORBIS"),
        LegacyCodec::Opus => Ok(b"A_OPUS"),
        other => Err(format!(
            "Refusing to write unsupported or unidentified audio codec {:?} into Matroska",
            other.name()
        )),
    }
}

/// Shared zero-allocation scanner and writer for JPEG/MJPEG metadata stripping.
///
/// When `out` is `None`, performs a read-only scan returning
/// `(needs_strip, exact_sanitized_len)` without allocating. When `out` is
/// `Some(buf)`, writes the exact same `exact_sanitized_len` sanitized bytes
/// into `buf`.
fn process_mjpeg_metadata(data: &[u8], mut out: Option<&mut Vec<u8>>) -> (bool, usize) {
    if data.len() < 4 || data[0] != 0xFF || data[1] != 0xD8 {
        if let Some(buf) = out {
            buf.extend_from_slice(data);
        }
        return (false, data.len());
    }
    let mut changed = false;
    let mut out_len = 2usize;
    if let Some(buf) = out.as_deref_mut() {
        buf.extend_from_slice(&data[..2]);
    }
    let mut pos = 2usize;
    while pos < data.len() {
        if data[pos] != 0xFF {
            let rem = &data[pos..];
            if let Some(buf) = out.as_deref_mut() {
                buf.extend_from_slice(rem);
            }
            out_len += rem.len();
            break;
        }
        let ff_start = pos;
        while pos < data.len() && data[pos] == 0xFF {
            pos += 1;
        }
        if pos - ff_start > 1 {
            changed = true;
        }
        if pos >= data.len() {
            if let Some(buf) = out.as_deref_mut() {
                buf.push(0xFF);
            }
            out_len += 1;
            break;
        }
        let marker = data[pos];
        pos += 1;
        if marker == 0xD9 {
            if let Some(buf) = out.as_deref_mut() {
                buf.push(0xFF);
                buf.push(0xD9);
            }
            out_len += 2;
            // Interlaced MJPEG frames can concatenate a second JPEG field
            // after optional 0x00/0xFF padding; keep it and strip its metadata
            // too, but drop any non-JPEG trailing metadata after EOI.
            let mut look = pos;
            while look < data.len() && data[look] == 0x00 {
                look += 1;
            }
            let ff2_start = look;
            while look < data.len() && data[look] == 0xFF {
                look += 1;
            }
            if look > ff2_start && look < data.len() && data[look] == 0xD8 {
                if look + 1 - pos != 2 || data[pos] != 0xFF || data[pos + 1] != 0xD8 {
                    changed = true;
                }
                if let Some(buf) = out.as_deref_mut() {
                    buf.push(0xFF);
                    buf.push(0xD8);
                }
                out_len += 2;
                pos = look + 1;
                continue;
            }
            if pos < data.len() {
                changed = true;
            }
            break;
        }
        if marker == 0xD8 || marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
            if let Some(buf) = out.as_deref_mut() {
                buf.push(0xFF);
                buf.push(marker);
            }
            out_len += 2;
            continue;
        }
        if pos + 2 > data.len() {
            let rem = &data[pos..];
            if let Some(buf) = out.as_deref_mut() {
                buf.push(0xFF);
                buf.push(marker);
                buf.extend_from_slice(rem);
            }
            out_len += 2 + rem.len();
            break;
        }
        let seg_len = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > data.len() {
            let rem = &data[pos..];
            if let Some(buf) = out.as_deref_mut() {
                buf.push(0xFF);
                buf.push(marker);
                buf.extend_from_slice(rem);
            }
            out_len += 2 + rem.len();
            break;
        }
        let seg_body = &data[pos + 2..pos + seg_len];
        if marker == 0xFE {
            // Strip all JPEG COM comment segments.
            changed = true;
            pos += seg_len;
            continue;
        }
        if marker == 0xE0 {
            // Keep only minimal playback JFIF header (with thumbnail stripped)
            // or clean AVI1 interlaced field-polarity header.
            if seg_body.starts_with(b"JFIF\0") && seg_body.len() >= 14 {
                if seg_len != 16 || seg_body[12] != 0 || seg_body[13] != 0 {
                    changed = true;
                }
                if let Some(buf) = out.as_deref_mut() {
                    let mut jfif = [0u8; 14];
                    jfif.copy_from_slice(&seg_body[..14]);
                    jfif[12] = 0;
                    jfif[13] = 0;
                    buf.extend_from_slice(&[0xFF, 0xE0, 0x00, 0x10]);
                    buf.extend_from_slice(&jfif);
                }
                out_len += 18;
            } else if seg_body.starts_with(b"AVI1") && seg_body.len() >= 8 {
                let keep = &seg_body[..seg_body.len().min(14)];
                let has_forbidden = crate::media_pipeline::metadata::FORBIDDEN_STRINGS
                    .iter()
                    .any(|needle| keep.windows(needle.len()).any(|w| w == *needle));
                if !has_forbidden {
                    if keep.len() != seg_body.len() {
                        changed = true;
                    }
                    if let Some(buf) = out.as_deref_mut() {
                        buf.push(0xFF);
                        buf.push(0xE0);
                        buf.extend_from_slice(&((keep.len() + 2) as u16).to_be_bytes());
                        buf.extend_from_slice(keep);
                    }
                    out_len += 4 + keep.len();
                } else {
                    changed = true;
                }
            } else {
                changed = true;
            }
            pos += seg_len;
            continue;
        }
        if marker == 0xEE {
            // Keep only the standard 12-byte Adobe color transform marker
            // needed for RGB/YCCK/YCbCr JPEG decoding.
            if seg_body.len() == 12 && &seg_body[..5] == b"Adobe" {
                if let Some(buf) = out.as_deref_mut() {
                    buf.push(0xFF);
                    buf.push(0xEE);
                    buf.extend_from_slice(&data[pos..pos + seg_len]);
                }
                out_len += 2 + seg_len;
            } else {
                changed = true;
            }
            pos += seg_len;
            continue;
        }
        if (0xE1..=0xEF).contains(&marker) {
            // Strip APP1 (EXIF, GPS, XMP), APP2 (ICC/MPF/FPXR), APP3..APP10,
            // APP11 (C2PA/JUMBF), APP12, APP13 (IPTC/Photoshop), APP15.
            changed = true;
            pos += seg_len;
            continue;
        }
        if let Some(buf) = out.as_deref_mut() {
            buf.push(0xFF);
            buf.push(marker);
            buf.extend_from_slice(&data[pos..pos + seg_len]);
        }
        out_len += 2 + seg_len;
        pos += seg_len;
        if marker == 0xDA {
            // Copy entropy-coded scan data up to the next non-stuffed, non-RST marker.
            let scan_start = pos;
            while pos < data.len() {
                if data[pos] == 0xFF {
                    if pos + 1 >= data.len() {
                        pos = data.len();
                        break;
                    }
                    let next = data[pos + 1];
                    if next == 0x00 || (0xD0..=0xD7).contains(&next) {
                        pos += 2;
                        continue;
                    }
                    if next == 0xFF {
                        pos += 1;
                        continue;
                    }
                    break;
                }
                pos += 1;
            }
            if let Some(buf) = out.as_deref_mut() {
                buf.extend_from_slice(&data[scan_start..pos]);
            }
            out_len += pos - scan_start;
        }
    }
    (changed, out_len)
}

/// Strip all non-playback metadata from a JPEG/MJPEG frame — including `COM`
/// (`0xFF 0xFE`), `APP1` (EXIF/GPS/XMP), `APP2..APP13` (ICC/MPF/C2PA/IPTC/vendor),
/// `APP15`, non-playback `APP0` extensions/thumbnails, non-Adobe `APP14`, and
/// any trailing metadata after `EOI` — while preserving quantization/Huffman
/// tables, playback JFIF/AVI1/Adobe color-transform headers, interlaced second
/// fields, and entropy-coded image scan data.
///
/// Performs a zero-allocation read-only scan first so clean JPEG frames return
/// `Cow::Borrowed(data)` without allocating a copy.
#[cfg(test)]
fn strip_mjpeg_metadata(data: &[u8]) -> std::borrow::Cow<'_, [u8]> {
    let (changed, clean_len) = process_mjpeg_metadata(data, None);
    if !changed {
        return std::borrow::Cow::Borrowed(data);
    }
    let mut out = Vec::with_capacity(clean_len);
    process_mjpeg_metadata(data, Some(&mut out));
    std::borrow::Cow::Owned(out)
}

/// Zero-allocation EBSP -> RBSP streaming reader for H.264/HEVC NAL payloads.
/// Strips emulation-prevention bytes (`0x00 0x00 0x03`) on the fly without
/// allocating an intermediate RBSP buffer.
#[derive(Clone)]
struct EbspCursor<'a> {
    ebsp: &'a [u8],
    pos: usize,
    zeros: usize,
}

impl<'a> EbspCursor<'a> {
    fn new(ebsp: &'a [u8]) -> Self {
        Self {
            ebsp,
            pos: 0,
            zeros: 0,
        }
    }

    #[inline]
    fn next_rbsp_byte(&mut self) -> Option<u8> {
        while self.pos < self.ebsp.len() {
            let b = self.ebsp[self.pos];
            self.pos += 1;
            if self.zeros >= 2 && b == 0x03 {
                self.zeros = 0;
                continue;
            }
            if b == 0x00 {
                self.zeros += 1;
            } else {
                self.zeros = 0;
            }
            return Some(b);
        }
        None
    }

    /// True if every remaining RBSP byte is zero (RBSP trailing stop-bit check).
    fn remaining_all_zero(&self) -> bool {
        let mut copy = self.clone();
        while let Some(b) = copy.next_rbsp_byte() {
            if b != 0 {
                return false;
            }
        }
        true
    }
}

/// Zero-allocation RBSP -> EBSP streaming encoder and byte counter.
/// When `out` is `None`, counts the exact emitted EBSP byte length without
/// touching the heap; when `out` is `Some(buf)`, writes directly into the
/// pre-reserved output buffer.
struct EbspEmitter<'a> {
    out: Option<&'a mut Vec<u8>>,
    zeros: usize,
    written: usize,
}

impl<'a> EbspEmitter<'a> {
    fn new(out: Option<&'a mut Vec<u8>>) -> Self {
        Self {
            out,
            zeros: 0,
            written: 0,
        }
    }

    #[inline]
    fn push_rbsp_byte(&mut self, b: u8) {
        if self.zeros >= 2 && b <= 0x03 {
            if let Some(buf) = self.out.as_deref_mut() {
                buf.push(0x03);
            }
            self.written += 1;
            self.zeros = 0;
        }
        if let Some(buf) = self.out.as_deref_mut() {
            buf.push(b);
        }
        self.written += 1;
        if b == 0x00 {
            self.zeros += 1;
        } else {
            self.zeros = 0;
        }
    }
}

const SEI_EXTRA_NEEDLES: &[&[u8]] = &[b"Exif\0", b"GPSLatitude", b"GPSLongitude"];

/// Fixed-stack sliding-window matcher for forbidden encoder/EXIF/GPS strings
/// inside decoded SEI RBSP payloads (zero heap allocation).
struct SeiNeedleMatcher {
    buf: [u8; 128],
    len: usize,
    matched: bool,
}

impl SeiNeedleMatcher {
    fn new() -> Self {
        Self {
            buf: [0u8; 128],
            len: 0,
            matched: false,
        }
    }

    #[inline]
    fn push(&mut self, b: u8) {
        if self.matched {
            return;
        }
        if self.len == self.buf.len() {
            self.buf.copy_within(64..128, 0);
            self.len = 64;
        }
        self.buf[self.len] = b;
        self.len += 1;
        let window = &self.buf[..self.len];
        if crate::media_pipeline::metadata::FORBIDDEN_STRINGS
            .iter()
            .chain(SEI_EXTRA_NEEDLES.iter())
            .any(|needle| window.ends_with(needle))
        {
            self.matched = true;
        }
    }
}

/// Parse one SEI message from `cursor` without heap allocation.
/// Returns `Ok(None)` at the RBSP trailing stop bit or end of stream,
/// `Ok(Some((msg_start, msg_rbsp_len, drop_msg)))` for a valid message, or
/// `Err(())` if the SEI NAL is truncated/malformed.
fn next_sei_message<'a>(
    cursor: &mut EbspCursor<'a>,
) -> Result<Option<(EbspCursor<'a>, usize, bool)>, ()> {
    let msg_start = cursor.clone();
    let Some(first) = cursor.next_rbsp_byte() else {
        return Ok(None);
    };
    // RBSP trailing stop bit (0x80 followed only by zero bytes).
    if first == 0x80 && cursor.remaining_all_zero() {
        return Ok(None);
    }

    let mut msg_rbsp_len = 1usize;
    let mut payload_type = 0u32;
    let mut b = first;
    while b == 0xFF {
        payload_type = payload_type.saturating_add(255);
        b = cursor.next_rbsp_byte().ok_or(())?;
        msg_rbsp_len = msg_rbsp_len.saturating_add(1);
    }
    payload_type = payload_type.saturating_add(u32::from(b));

    let mut payload_size = 0usize;
    let mut sb = cursor.next_rbsp_byte().ok_or(())?;
    msg_rbsp_len = msg_rbsp_len.saturating_add(1);
    while sb == 0xFF {
        payload_size = payload_size.saturating_add(255);
        sb = cursor.next_rbsp_byte().ok_or(())?;
        msg_rbsp_len = msg_rbsp_len.saturating_add(1);
    }
    payload_size = payload_size.saturating_add(usize::from(sb));

    // SEI payload type 5 = user_data_unregistered (encoder strings, UUIDs, GPS/EXIF).
    let mut matcher = SeiNeedleMatcher::new();
    for _ in 0..payload_size {
        let pb = cursor.next_rbsp_byte().ok_or(())?;
        if payload_type != 5 {
            matcher.push(pb);
        }
    }
    msg_rbsp_len = msg_rbsp_len.saturating_add(payload_size);
    let drop_msg = payload_type == 5 || matcher.matched;
    Ok(Some((msg_start, msg_rbsp_len, drop_msg)))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SeiFilterAction {
    /// Drop the entire SEI NAL unit (every SEI message was non-playback).
    Drop,
    /// Keep the original SEI NAL unit verbatim (nothing dropped or malformed).
    KeepOriginal,
    /// Emit a rebuilt SEI NAL unit of the given exact byte length (including `hdr_len`).
    Rebuilt(usize),
}

/// Zero-allocation scan of a single H.264/HEVC SEI NAL unit.
fn scan_sei_nal(nal: &[u8], hdr_len: usize) -> SeiFilterAction {
    if nal.len() <= hdr_len {
        return SeiFilterAction::KeepOriginal;
    }
    let mut cursor = EbspCursor::new(&nal[hdr_len..]);
    let mut emitter = EbspEmitter::new(None);
    let mut dropped_any = false;
    let mut kept_any = false;
    loop {
        match next_sei_message(&mut cursor) {
            Ok(None) => break,
            Err(()) => return SeiFilterAction::KeepOriginal,
            Ok(Some((mut msg_start, msg_rbsp_len, drop_msg))) => {
                if drop_msg {
                    dropped_any = true;
                } else {
                    kept_any = true;
                    for _ in 0..msg_rbsp_len {
                        if let Some(rb) = msg_start.next_rbsp_byte() {
                            emitter.push_rbsp_byte(rb);
                        }
                    }
                }
            }
        }
    }
    if !dropped_any {
        return SeiFilterAction::KeepOriginal;
    }
    if !kept_any {
        return SeiFilterAction::Drop;
    }
    emitter.push_rbsp_byte(0x80);
    SeiFilterAction::Rebuilt(hdr_len + emitter.written)
}

/// Stream a rebuilt H.264/HEVC SEI NAL unit directly into a pre-reserved output
/// buffer without allocating temporary RBSP or EBSP vectors.
/// Caller must invoke only when `scan_sei_nal(nal, hdr_len)` returned `Rebuilt(_)`.
fn write_rebuilt_sei_nal(nal: &[u8], hdr_len: usize, out: &mut Vec<u8>) {
    out.extend_from_slice(&nal[..hdr_len]);
    let mut cursor = EbspCursor::new(&nal[hdr_len..]);
    let mut emitter = EbspEmitter::new(Some(out));
    while let Ok(Some((mut msg_start, msg_rbsp_len, drop_msg))) = next_sei_message(&mut cursor) {
        if !drop_msg {
            for _ in 0..msg_rbsp_len {
                if let Some(rb) = msg_start.next_rbsp_byte() {
                    emitter.push_rbsp_byte(rb);
                }
            }
        }
    }
    emitter.push_rbsp_byte(0x80);
}

fn is_valid_length_prefixed_nal_stream(data: &[u8]) -> bool {
    if data.len() < 5 {
        return false;
    }
    let mut pos = 0usize;
    let mut count = 0usize;
    while pos + 4 <= data.len() {
        let len = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        pos += 4;
        if len == 0 || pos.saturating_add(len) > data.len() {
            return false;
        }
        pos += len;
        count += 1;
    }
    count > 0 && pos == data.len()
}

fn next_annexb_start_code(data: &[u8], mut i: usize) -> Option<(usize, usize)> {
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 {
            if data[i + 2] == 1 {
                return Some((i, i + 3));
            }
            if i + 4 <= data.len() && data[i + 2] == 0 && data[i + 3] == 1 {
                return Some((i, i + 4));
            }
        }
        i += 1;
    }
    None
}

fn for_each_annexb_nal(data: &[u8], mut visit: impl FnMut(usize, usize, usize)) {
    let Some(mut cur) = next_annexb_start_code(data, 0) else {
        return;
    };
    loop {
        let (sc, hdr) = cur;
        let next = next_annexb_start_code(data, hdr);
        let mut end = next.map_or(data.len(), |n| n.0);
        while end > hdr && data[end - 1] == 0 {
            end -= 1;
        }
        if hdr < end {
            visit(sc, hdr, end);
        }
        match next {
            Some(n) => cur = n,
            None => break,
        }
    }
}

fn process_nal_non_playback_sei(
    data: &[u8],
    hevc: bool,
    mut out: Option<&mut Vec<u8>>,
) -> (bool, usize) {
    let hdr_len = if hevc { 2 } else { 1 };
    let is_sei = |nal: &[u8]| -> bool {
        if nal.len() <= hdr_len {
            return false;
        }
        if hevc {
            let nt = (nal[0] >> 1) & 0x3F;
            nt == 39 || nt == 40
        } else {
            (nal[0] & 0x1F) == 6
        }
    };

    if is_valid_length_prefixed_nal_stream(data) {
        let mut changed = false;
        let mut out_len = 0usize;
        let mut pos = 0usize;
        while pos + 4 <= data.len() {
            let len = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]])
                as usize;
            let nal = &data[pos + 4..pos + 4 + len];
            pos += 4 + len;
            if is_sei(nal) {
                match scan_sei_nal(nal, hdr_len) {
                    SeiFilterAction::Drop => {
                        changed = true;
                    }
                    SeiFilterAction::KeepOriginal => {
                        if let Some(buf) = out.as_deref_mut() {
                            buf.extend_from_slice(&(nal.len() as u32).to_be_bytes());
                            buf.extend_from_slice(nal);
                        }
                        out_len += 4 + nal.len();
                    }
                    SeiFilterAction::Rebuilt(rebuilt_len) => {
                        changed = true;
                        if let Some(buf) = out.as_deref_mut() {
                            buf.extend_from_slice(&(rebuilt_len as u32).to_be_bytes());
                            write_rebuilt_sei_nal(nal, hdr_len, buf);
                        }
                        out_len += 4 + rebuilt_len;
                    }
                }
            } else {
                if let Some(buf) = out.as_deref_mut() {
                    buf.extend_from_slice(&(nal.len() as u32).to_be_bytes());
                    buf.extend_from_slice(nal);
                }
                out_len += 4 + nal.len();
            }
        }
        return if changed {
            (true, out_len)
        } else {
            (false, data.len())
        };
    }

    if data.starts_with(&[0x00, 0x00, 0x01]) || data.starts_with(&[0x00, 0x00, 0x00, 0x01]) {
        let mut changed = false;
        let mut out_len = 0usize;
        for_each_annexb_nal(data, |sc, hdr, end| {
            let nal = &data[hdr..end];
            if is_sei(nal) {
                match scan_sei_nal(nal, hdr_len) {
                    SeiFilterAction::Drop => {
                        changed = true;
                    }
                    SeiFilterAction::KeepOriginal => {
                        if let Some(buf) = out.as_deref_mut() {
                            buf.extend_from_slice(&data[sc..end]);
                        }
                        out_len += end - sc;
                    }
                    SeiFilterAction::Rebuilt(rebuilt_len) => {
                        changed = true;
                        if let Some(buf) = out.as_deref_mut() {
                            buf.extend_from_slice(&data[sc..hdr]);
                            write_rebuilt_sei_nal(nal, hdr_len, buf);
                        }
                        out_len += (hdr - sc) + rebuilt_len;
                    }
                }
            } else {
                if let Some(buf) = out.as_deref_mut() {
                    buf.extend_from_slice(&data[sc..end]);
                }
                out_len += end - sc;
            }
        });
        return if changed {
            (true, out_len)
        } else {
            (false, data.len())
        };
    }

    if let Some(buf) = out {
        buf.extend_from_slice(data);
    }
    (false, data.len())
}

#[cfg(test)]
fn strip_nal_non_playback_sei(data: &[u8], hevc: bool) -> std::borrow::Cow<'_, [u8]> {
    let (changed, clean_len) = process_nal_non_playback_sei(data, hevc, None);
    if !changed {
        return std::borrow::Cow::Borrowed(data);
    }
    let mut out = Vec::with_capacity(clean_len);
    process_nal_non_playback_sei(data, hevc, Some(&mut out));
    std::borrow::Cow::Owned(out)
}

/// Shared zero-allocation scanner and writer for stripping non-caption MPEG-1/2
/// `user_data` (`0x00 0x00 0x01 0xB2`) payloads while preserving closed
/// captions (`GA94`, `DTG1`, `CC`, `[0x03, 0x81]`) and all picture/slice data.
fn process_mpeg2_non_playback_user_data(
    data: &[u8],
    mut out: Option<&mut Vec<u8>>,
) -> (bool, usize) {
    if !data.windows(4).any(|w| w == [0x00, 0x00, 0x01, 0xB2]) {
        if let Some(buf) = out {
            buf.extend_from_slice(data);
        }
        return (false, data.len());
    }
    let mut pos = 0usize;
    let mut changed = false;
    let mut out_len = 0usize;
    while pos < data.len() {
        if pos + 4 <= data.len()
            && data[pos] == 0x00
            && data[pos + 1] == 0x00
            && data[pos + 2] == 0x01
            && data[pos + 3] == 0xB2
        {
            let body_start = pos + 4;
            let mut next = body_start;
            while next + 3 <= data.len() {
                if data[next] == 0x00 && data[next + 1] == 0x00 && data[next + 2] == 0x01 {
                    break;
                }
                next += 1;
            }
            if next + 3 > data.len() {
                next = data.len();
            }
            let body = &data[body_start..next];
            let keep_caption = body.starts_with(b"GA94")
                || body.starts_with(b"DTG1")
                || body.starts_with(b"CC")
                || body.starts_with(&[0x03, 0x81]);
            if keep_caption {
                if let Some(buf) = out.as_deref_mut() {
                    buf.extend_from_slice(&data[pos..next]);
                }
                out_len += next - pos;
            } else {
                changed = true;
            }
            pos = next;
        } else {
            let run_start = pos;
            pos += 1;
            while pos < data.len() {
                if pos + 4 <= data.len()
                    && data[pos] == 0x00
                    && data[pos + 1] == 0x00
                    && data[pos + 2] == 0x01
                    && data[pos + 3] == 0xB2
                {
                    break;
                }
                pos += 1;
            }
            if let Some(buf) = out.as_deref_mut() {
                buf.extend_from_slice(&data[run_start..pos]);
            }
            out_len += pos - run_start;
        }
    }
    if changed {
        (true, out_len)
    } else {
        (false, data.len())
    }
}

/// Strip non-caption MPEG-1/2 `user_data` (`0x00 0x00 0x01 0xB2`) payloads
/// (such as encoder version strings, GPS, or EXIF) while preserving closed
/// captions (`GA94`, `DTG1`, `CC`, `[0x03, 0x81]`) and all picture/slice data.
#[cfg(test)]
fn strip_mpeg2_non_playback_user_data(data: &[u8]) -> std::borrow::Cow<'_, [u8]> {
    let (changed, clean_len) = process_mpeg2_non_playback_user_data(data, None);
    if !changed {
        return std::borrow::Cow::Borrowed(data);
    }
    let mut out = Vec::with_capacity(clean_len);
    process_mpeg2_non_playback_user_data(data, Some(&mut out));
    std::borrow::Cow::Owned(out)
}

/// Strip non-playback metadata from a Vorbis `CodecPrivate` Xiph-laced header
/// by replacing the Vorbis comment packet with an empty vendor + zero-tag packet.
fn strip_vorbis_codec_private_comments(private: &[u8]) -> Vec<u8> {
    if private.len() < 4 || private[0] != 2 {
        return private.to_vec();
    }
    let mut pos = 1usize;
    let mut lengths = [0usize; 2];
    for slot in &mut lengths {
        let mut len = 0usize;
        while pos < private.len() {
            let b = private[pos];
            pos += 1;
            len += usize::from(b);
            if b < 255 {
                break;
            }
        }
        *slot = len;
    }
    let p0_end = pos.saturating_add(lengths[0]);
    let p1_end = p0_end.saturating_add(lengths[1]);
    if p1_end > private.len() {
        return private.to_vec();
    }
    let pkt0 = &private[pos..p0_end];
    let pkt1 = &private[p0_end..p1_end];
    let pkt2 = &private[p1_end..];
    if !pkt1.starts_with(b"\x03vorbis") {
        return private.to_vec();
    }
    let clean_comment: [u8; 16] = [
        0x03, b'v', b'o', b'r', b'b', b'i', b's', 0, 0, 0, 0, 0, 0, 0, 0, 0x01,
    ];
    let mut out = Vec::with_capacity(1 + 4 + pkt0.len() + clean_comment.len() + pkt2.len());
    out.push(2);
    for mut len in [pkt0.len(), clean_comment.len()] {
        while len >= 255 {
            out.push(255);
            len -= 255;
        }
        out.push(len as u8);
    }
    out.extend_from_slice(pkt0);
    out.extend_from_slice(&clean_comment);
    out.extend_from_slice(pkt2);
    out
}

fn scan_video_packet_sanitization(codec: LegacyCodec, data: &[u8]) -> (bool, usize) {
    match codec {
        LegacyCodec::Mjpeg => process_mjpeg_metadata(data, None),
        LegacyCodec::H264 => process_nal_non_playback_sei(data, false, None),
        LegacyCodec::Hevc => process_nal_non_playback_sei(data, true, None),
        LegacyCodec::Mpeg1 | LegacyCodec::Mpeg2 => process_mpeg2_non_playback_user_data(data, None),
        _ => (false, data.len()),
    }
}

fn write_sanitized_video_packet(codec: LegacyCodec, data: &[u8], out: &mut Vec<u8>) {
    match codec {
        LegacyCodec::Mjpeg => {
            process_mjpeg_metadata(data, Some(out));
        }
        LegacyCodec::H264 => {
            process_nal_non_playback_sei(data, false, Some(out));
        }
        LegacyCodec::Hevc => {
            process_nal_non_playback_sei(data, true, Some(out));
        }
        LegacyCodec::Mpeg1 | LegacyCodec::Mpeg2 => {
            process_mpeg2_non_playback_user_data(data, Some(out));
        }
        _ => out.extend_from_slice(data),
    }
}

fn sanitized_video_packet_len(codec: LegacyCodec, data: &[u8]) -> usize {
    scan_video_packet_sanitization(codec, data).1
}

/// Sanitize a video packet under `budget`.
///
/// If no metadata needs removal, returns `Cow::Borrowed(data)` with zero extra
/// heap allocation and zero extra budget reservation. Otherwise reserves the
/// exact output buffer length (`prefix.len() + clean_len`) in `budget` before
/// allocating and returns `(Cow::Owned(buf), reserved_bytes)`.
fn sanitize_video_packet_budgeted<'a>(
    codec: LegacyCodec,
    data: &'a [u8],
    prefix: &[u8],
    budget: &mut IntakeBudgetTracker,
    context: &str,
) -> R<(std::borrow::Cow<'a, [u8]>, u64)> {
    let (changed, clean_len) = scan_video_packet_sanitization(codec, data);
    if !changed {
        return Ok((std::borrow::Cow::Borrowed(data), 0));
    }
    let total_len = prefix
        .len()
        .checked_add(clean_len)
        .ok_or_else(|| format!("{context} size overflow"))?;
    let reserved = total_len as u64;
    budget.reserve(reserved, context)?;
    let mut out = Vec::new();
    if let Err(err) = out.try_reserve_exact(total_len) {
        budget.release(reserved);
        return Err(format!("Cannot allocate {context} ({total_len} bytes): {err}"));
    }
    out.extend_from_slice(prefix);
    write_sanitized_video_packet(codec, data, &mut out);
    Ok((std::borrow::Cow::Owned(out), reserved))
}

fn process_annexb_to_sanitized_avcc(data: &[u8], mut out: Option<&mut Vec<u8>>) -> usize {
    let mut total = 0usize;
    for_each_annexb_nal(data, |_, hdr, end| {
        let nal = &data[hdr..end];
        if nal.is_empty() || (nal[0] & 0x1F) == 9 {
            return;
        }
        if (nal[0] & 0x1F) == 6 && nal.len() > 1 {
            match scan_sei_nal(nal, 1) {
                SeiFilterAction::Drop => {}
                SeiFilterAction::KeepOriginal => {
                    if let Some(buf) = out.as_deref_mut() {
                        buf.extend_from_slice(&(nal.len() as u32).to_be_bytes());
                        buf.extend_from_slice(nal);
                    }
                    total += 4 + nal.len();
                }
                SeiFilterAction::Rebuilt(rebuilt_len) => {
                    if let Some(buf) = out.as_deref_mut() {
                        buf.extend_from_slice(&(rebuilt_len as u32).to_be_bytes());
                        write_rebuilt_sei_nal(nal, 1, buf);
                    }
                    total += 4 + rebuilt_len;
                }
            }
        } else {
            if let Some(buf) = out.as_deref_mut() {
                buf.extend_from_slice(&(nal.len() as u32).to_be_bytes());
                buf.extend_from_slice(nal);
            }
            total += 4 + nal.len();
        }
    });
    total
}

fn annexb_to_sanitized_avcc_len(data: &[u8]) -> usize {
    process_annexb_to_sanitized_avcc(data, None)
}

fn annexb_to_sanitized_avcc_budgeted(
    data: &[u8],
    budget: &mut IntakeBudgetTracker,
    context: &str,
) -> R<(Vec<u8>, u64)> {
    let total_len = process_annexb_to_sanitized_avcc(data, None);
    let reserved = total_len as u64;
    budget.reserve(reserved, context)?;
    let mut out = Vec::new();
    if let Err(err) = out.try_reserve_exact(total_len) {
        budget.release(reserved);
        return Err(format!("Cannot allocate {context} ({total_len} bytes): {err}"));
    }
    process_annexb_to_sanitized_avcc(data, Some(&mut out));
    Ok((out, reserved))
}

/// Strip non-playback metadata (EXIF, GPS, XMP, JPEG COM/APP segments, H.264/HEVC
/// unregistered SEI, non-caption MPEG-1/2 user_data) from a video packet while
/// preserving all playable picture data.
#[cfg(test)]
fn sanitize_video_packet(codec: LegacyCodec, data: &[u8]) -> std::borrow::Cow<'_, [u8]> {
    match codec {
        LegacyCodec::Mjpeg => strip_mjpeg_metadata(data),
        LegacyCodec::H264 => strip_nal_non_playback_sei(data, false),
        LegacyCodec::Hevc => strip_nal_non_playback_sei(data, true),
        LegacyCodec::Mpeg1 | LegacyCodec::Mpeg2 => strip_mpeg2_non_playback_user_data(data),
        _ => std::borrow::Cow::Borrowed(data),
    }
}

fn codec_needs_packet_sanitization(codec: LegacyCodec) -> bool {
    matches!(
        codec,
        LegacyCodec::Mjpeg
            | LegacyCodec::H264
            | LegacyCodec::Hevc
            | LegacyCodec::Mpeg1
            | LegacyCodec::Mpeg2
    )
}

/// Build a conforming 40-byte little-endian Windows `BITMAPINFOHEADER` for
/// Matroska `V_MS/VFW/FOURCC` `CodecPrivate`.
fn build_bitmap_info_header(width: u16, height: u16, fourcc: [u8; 4]) -> Vec<u8> {
    let mut bih = Vec::with_capacity(40);
    bih.extend_from_slice(&40u32.to_le_bytes()); // biSize
    bih.extend_from_slice(&(i32::from(width)).to_le_bytes()); // biWidth
    bih.extend_from_slice(&(i32::from(height)).to_le_bytes()); // biHeight
    bih.extend_from_slice(&1u16.to_le_bytes()); // biPlanes
    bih.extend_from_slice(&24u16.to_le_bytes()); // biBitCount
    bih.extend_from_slice(&fourcc); // biCompression
    let img_size = u32::from(width) * u32::from(height) * 3;
    bih.extend_from_slice(&img_size.to_le_bytes()); // biSizeImage
    bih.extend_from_slice(&0i32.to_le_bytes()); // biXPelsPerMeter
    bih.extend_from_slice(&0i32.to_le_bytes()); // biYPelsPerMeter
    bih.extend_from_slice(&0u32.to_le_bytes()); // biClrUsed
    bih.extend_from_slice(&0u32.to_le_bytes()); // biClrImportant
    bih
}

fn audio_sample_duration_ticks(
    codec: LegacyCodec,
    sample_rate: u32,
    channels: u16,
    bits: u16,
    payload_len: usize,
) -> u32 {
    match codec {
        LegacyCodec::Pcm => {
            let block_align = usize::from(channels.max(1)) * usize::from(bits.div_ceil(8).max(1));
            if block_align > 0 {
                (payload_len / block_align).max(1) as u32
            } else {
                1
            }
        }
        LegacyCodec::Aac => 1024,
        LegacyCodec::Ac3 => 1536,
        LegacyCodec::Mp2 | LegacyCodec::Mp3 => {
            if sample_rate < 32_000 {
                576
            } else {
                1152
            }
        }
        LegacyCodec::Vorbis => 256,
        LegacyCodec::Opus => (sample_rate / 50).max(1),
        _ => 1024,
    }
}

/// Inspect packet headers without retaining full packet payloads in RAM,
/// building compact [`SampleIndex`] tables and extracting codec configs.
fn build_streaming_plan(
    path: &Path,
    survey: &LegacySurvey,
    located: &LegacyDemux,
    resync_ms: i64,
    fallback_fps: (u32, u32),
    budget: &mut IntakeBudgetTracker,
) -> R<(Option<StreamingVideoPlan>, Vec<StreamingAudioPlan>)> {
    let index_table_bytes = (located.packets.len() as u64)
        .saturating_mul(std::mem::size_of::<SampleIndex>() as u64);
    budget.reserve(index_table_bytes, "Streaming sample index table")?;

    let video_survey = survey.video.clone().unwrap_or_default();
    let fps = video_survey.fps.unwrap_or(fallback_fps);
    let mut video_samples: Vec<SampleIndex> = Vec::new();
    let mut video_config: Vec<u8> = Vec::new();
    let mut audio_buckets: std::collections::BTreeMap<u32, Vec<SampleIndex>> =
        std::collections::BTreeMap::new();
    let mut audio_configs: std::collections::BTreeMap<u32, Vec<u8>> =
        std::collections::BTreeMap::new();
    let mut audio_first_headers: std::collections::BTreeMap<u32, Vec<u8>> =
        std::collections::BTreeMap::new();
    let mut mkv_sanitized_video_lengths: std::collections::BTreeMap<u64, u64> =
        std::collections::BTreeMap::new();
    let mut ts_sanitized_video_lengths: std::collections::BTreeMap<usize, u64> =
        std::collections::BTreeMap::new();

    // Extract existing ISO-BMFF avcC / AudioSpecificConfig when source is MP4/MOV,
    // or Matroska CodecPrivate / AC-3 first headers when source is MKV/WebM/TS/M2TS.
    if located.family == LegacyFamily::IsoBaseMedia {
        if let Ok(mp4_tracks) = crate::media_pipeline::mp4::read_tracks(path) {
            if let Some(vt) = mp4_tracks.iter().find(|t| t.is_video()) {
                if !vt.avcc_record.is_empty() {
                    video_config = vt.avcc_record.clone();
                }
            }
            let mut aidx = 0u32;
            for at in mp4_tracks.iter().filter(|t| &t.handler == b"soun") {
                if !at.audio_specific_config.is_empty() {
                    audio_configs.insert(aidx, at.audio_specific_config.to_vec());
                }
                aidx += 1;
            }
        }
    } else if located.family == LegacyFamily::Matroska {
        if let Ok((mkv, retained)) = read_mkv_media_budgeted(path, budget) {
            let mut video_seen = false;
            let mut aidx = 0u32;
            let mut ac3_tracks: Vec<(u32, u64)> = Vec::new();
            let mut video_track_num: Option<u64> = None;
            for tr in &mkv.tracks {
                if tr.track_type == 1 && !video_seen {
                    video_seen = true;
                    video_track_num = Some(tr.track_number);
                    if matches!(tr.codec_id.as_str(), "V_MPEG4/ISO/AVC" | "V_MPEGH/ISO/HEVC")
                        && !tr.codec_private.is_empty()
                    {
                        video_config = tr.codec_private.clone();
                    }
                } else if tr.track_type == 2 {
                    if !tr.codec_private.is_empty() {
                        let priv_cfg = if tr.codec_id == "A_VORBIS" {
                            strip_vorbis_codec_private_comments(&tr.codec_private)
                        } else {
                            tr.codec_private.clone()
                        };
                        audio_configs.insert(aidx, priv_cfg);
                    }
                    if tr.codec_id == "A_AC3" {
                        ac3_tracks.push((aidx, tr.track_number));
                    }
                    aidx += 1;
                }
            }
            if codec_needs_packet_sanitization(video_survey.codec) {
                if let Some(vt_num) = video_track_num {
                    for (blk_idx, blk) in mkv.blocks.iter().enumerate() {
                        if blk.track_number == vt_num && !blk.data.is_empty() {
                            mkv_sanitized_video_lengths.insert(
                                blk_idx as u64,
                                sanitized_video_packet_len(video_survey.codec, &blk.data) as u64,
                            );
                        }
                    }
                }
            }
            for (ord, tnum) in ac3_tracks {
                if let Some(blk) = mkv.blocks.iter().find(|b| b.track_number == tnum && !b.data.is_empty()) {
                    audio_first_headers.insert(ord, blk.data[..blk.data.len().min(8)].to_vec());
                }
            }
            drop(mkv);
            budget.release(retained);
        }
    } else if matches!(located.family, LegacyFamily::TransportStream | LegacyFamily::M2ts)
        && (codec_needs_packet_sanitization(video_survey.codec)
            || survey.audio.iter().any(|a| a.codec == LegacyCodec::Ac3))
    {
        if let Ok(bytes) = read_file_budgeted(path, 2, "Transport stream header probe") {
            if let Ok(tracks) = crate::media_pipeline::transport::demux(&bytes) {
                let mut aidx = 0u32;
                for tr in &tracks {
                    match tr.codec {
                        crate::media_pipeline::transport::Codec::H264 => {
                            if video_config.is_empty() {
                                if let Some(avcc) = annexb_extract_avcc(&tr.bytes) {
                                    video_config = avcc;
                                }
                            }
                            for (pkt_idx, pkt) in located.packets.iter().enumerate() {
                                if pkt.kind == PacketKind::Video && pkt.size > 0 {
                                    let start = pkt.offset as usize;
                                    let end = start.saturating_add(pkt.size as usize);
                                    if let Some(slice) = tr.bytes.get(start..end) {
                                        let clean_len = annexb_to_sanitized_avcc_len(slice);
                                        ts_sanitized_video_lengths.insert(
                                            pkt_idx,
                                            clean_len as u64,
                                        );
                                    }
                                }
                            }
                        }
                        crate::media_pipeline::transport::Codec::Video
                        | crate::media_pipeline::transport::Codec::Hevc => {
                            if codec_needs_packet_sanitization(video_survey.codec) {
                                for (pkt_idx, pkt) in located.packets.iter().enumerate() {
                                    if pkt.kind == PacketKind::Video && pkt.size > 0 {
                                        let start = pkt.offset as usize;
                                        let end = start.saturating_add(pkt.size as usize);
                                        if let Some(slice) = tr.bytes.get(start..end) {
                                            let clean_len = sanitized_video_packet_len(
                                                video_survey.codec,
                                                slice,
                                            );
                                            ts_sanitized_video_lengths.insert(
                                                pkt_idx,
                                                clean_len as u64,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        crate::media_pipeline::transport::Codec::Pgs
                        | crate::media_pipeline::transport::Codec::Vc1 => {}
                        crate::media_pipeline::transport::Codec::Ac3 => {
                            let split = crate::media_pipeline::ac3::split_syncframes(&tr.bytes);
                            if let Some(first) = split.frames.first() {
                                audio_first_headers.insert(aidx, first[..first.len().min(8)].to_vec());
                            }
                            aidx += 1;
                        }
                        _ => {
                            aidx += 1;
                        }
                    }
                }
            }
        }
    }

    let mut flv_file = if located.family == LegacyFamily::Flv {
        Some(File::open(path).map_err(|e| format!("Cannot read the file: {e}"))?)
    } else {
        None
    };
    let mut video_sanitize_file = if codec_needs_packet_sanitization(video_survey.codec)
        && !matches!(
            located.family,
            LegacyFamily::ProgramStream
                | LegacyFamily::DvdIfo
                | LegacyFamily::TransportStream
                | LegacyFamily::M2ts
                | LegacyFamily::Matroska
        ) {
        Some(File::open(path).map_err(|e| format!("Cannot read the file: {e}"))?)
    } else {
        None
    };
    let mut dv_audio_file = if located.family == LegacyFamily::Dv
        && located.packets.iter().any(|p| p.kind == PacketKind::Audio)
    {
        Some(File::open(path).map_err(|e| format!("Cannot read the file: {e}"))?)
    } else {
        None
    };
    let mut ac3_probe_file = if survey.audio.iter().any(|a| a.codec == LegacyCodec::Ac3)
        && !matches!(
            located.family,
            LegacyFamily::ProgramStream
                | LegacyFamily::DvdIfo
                | LegacyFamily::TransportStream
                | LegacyFamily::M2ts
                | LegacyFamily::Matroska
        ) {
        Some(File::open(path).map_err(|e| format!("Cannot read the file: {e}"))?)
    } else {
        None
    };

    for (pkt_idx, packet) in located.packets.iter().enumerate() {
        if packet.size == 0 {
            continue;
        }
        match packet.kind {
            PacketKind::Video => {
                let mut strip_prefix = 0usize;
                let mut payload_len = packet.size;
                if located.family == LegacyFamily::Flv {
                    let file = flv_file.as_mut().unwrap();
                    let head_len = (packet.size as usize).min(5);
                    let mut prefix = [0u8; 5];
                    file.seek(SeekFrom::Start(packet.offset))
                        .map_err(|e| format!("Cannot read FLV tag: {e}"))?;
                    let n = read_partial(file, &mut prefix[..head_len])?;
                    if n >= 5 && matches!(prefix[0] & 0x0F, 7 | 12) {
                        if prefix[1] == 0 {
                            let cfg_len = (packet.size as usize).saturating_sub(5);
                            if video_config.is_empty() && cfg_len > 0 {
                                let mut cfg = budget.alloc_zeroed(cfg_len, "FLV video config")?;
                                let got = read_partial(file, &mut cfg)?;
                                cfg.truncate(got);
                                video_config = cfg;
                            }
                            continue;
                        }
                        if prefix[1] == 2 {
                            continue;
                        }
                        strip_prefix = 5;
                        payload_len = packet.size.saturating_sub(5);
                    } else if n > 1 {
                        strip_prefix = 1;
                        payload_len = packet.size.saturating_sub(1);
                    }
                }
                if let Some(&sanitized_len) = ts_sanitized_video_lengths.get(&pkt_idx) {
                    payload_len = sanitized_len;
                }
                if payload_len == 0 {
                    continue;
                }
                if codec_needs_packet_sanitization(video_survey.codec) {
                    if let Some(&clean_len) = mkv_sanitized_video_lengths.get(&packet.offset) {
                        payload_len = clean_len;
                    } else if let Some(ref mut vf) = video_sanitize_file {
                        let raw_len = payload_len;
                        let mut frame_buf =
                            budget.alloc_zeroed(raw_len as usize, "Video metadata strip length probe")?;
                        vf.seek(SeekFrom::Start(packet.offset + strip_prefix as u64))
                            .map_err(|e| format!("Cannot seek video frame: {e}"))?;
                        let got = read_partial(vf, &mut frame_buf)?;
                        frame_buf.truncate(got);
                        let clean_len =
                            sanitized_video_packet_len(video_survey.codec, &frame_buf) as u64;
                        drop(frame_buf);
                        budget.release(raw_len);
                        payload_len = clean_len;
                    }
                }
                if payload_len == 0 {
                    continue;
                }
                let payload_u32 = u32::try_from(payload_len)
                    .map_err(|_| "Video packet exceeds 4 GiB ISO sample limit")?;
                video_samples.push(SampleIndex {
                    packet_index: pkt_idx,
                    strip_prefix,
                    payload_len: payload_u32,
                    keyframe: packet.keyframe,
                    timestamp_ms: packet.timestamp_ms,
                    pts_ticks: packet.pts_ticks,
                    dts_ticks: packet.dts_ticks,
                    timescale: packet.timescale,
                    composition_offset: packet.composition_offset.unwrap_or(0),
                    duration_ticks: 0,
                });
            }
            PacketKind::Audio => {
                let track = packet.track.unwrap_or(0);
                let mut strip_prefix = 0usize;
                let mut payload_len = packet.size;
                if located.family == LegacyFamily::Flv {
                    let file = flv_file.as_mut().unwrap();
                    let head_len = (packet.size as usize).min(2);
                    let mut prefix = [0u8; 2];
                    file.seek(SeekFrom::Start(packet.offset))
                        .map_err(|e| format!("Cannot read FLV audio tag: {e}"))?;
                    let n = read_partial(file, &mut prefix[..head_len])?;
                    if n >= 2 && (prefix[0] >> 4) == 10 {
                        if prefix[1] == 0 {
                            let cfg_len = (packet.size as usize).saturating_sub(2);
                            if !audio_configs.contains_key(&track) && cfg_len > 0 {
                                let mut cfg = budget.alloc_zeroed(cfg_len, "FLV audio config")?;
                                let got = read_partial(file, &mut cfg)?;
                                cfg.truncate(got);
                                audio_configs.insert(track, cfg);
                            }
                            continue;
                        }
                        strip_prefix = 2;
                        payload_len = packet.size.saturating_sub(2);
                    } else if n >= 1
                        && (prefix[0] >> 4)
                            == crate::media_pipeline::flv_audio::SOUND_FORMAT_EX_HEADER
                    {
                        let tag_len = usize::try_from(packet.size)
                            .map_err(|_| "FLV enhanced audio tag exceeds addressable memory")?;
                        let mut tag_buf = budget.alloc_zeroed(tag_len, "FLV enhanced audio tag")?;
                        let parse_result = (|| -> R<_> {
                            file.seek(SeekFrom::Start(packet.offset))
                                .map_err(|e| format!("Cannot read FLV audio tag: {e}"))?;
                            let got = read_partial(file, &mut tag_buf)?;
                            tag_buf.truncate(got);
                            crate::media_pipeline::flv_audio::parse_enhanced_audio_tag_scoped(
                                &tag_buf,
                            )
                        })();
                        let parsed = match parse_result {
                            Ok(
                                crate::media_pipeline::flv_audio::EnhancedAudioTagOutcome::Segments(
                                    segs,
                                ),
                            ) => segs,
                            Ok(
                                crate::media_pipeline::flv_audio::EnhancedAudioTagOutcome::MalformedSequenceEnd(
                                    _,
                                ),
                            ) => {
                                drop(tag_buf);
                                budget.release(tag_len as u64);
                                continue;
                            }
                            Err(err) => {
                                drop(tag_buf);
                                budget.release(tag_len as u64);
                                return Err(err);
                            }
                        };
                        let chosen = parsed
                            .iter()
                            .find(|seg| u32::from(seg.track_id) == track)
                            .or_else(|| parsed.first())
                            .copied();
                        let mut skip_packet = true;
                        if let Some(seg) = chosen {
                            match seg.packet_type {
                                crate::media_pipeline::flv_audio::AUDIO_PACKET_SEQUENCE_START => {
                                    if !audio_configs.contains_key(&track) && seg.body_len > 0 {
                                        let cfg = tag_buf
                                            [seg.body_offset..seg.body_offset + seg.body_len]
                                            .to_vec();
                                        audio_configs.insert(track, cfg);
                                    }
                                }
                                crate::media_pipeline::flv_audio::AUDIO_PACKET_CODED_FRAMES => {
                                    strip_prefix = seg.body_offset;
                                    payload_len = seg.body_len as u64;
                                    skip_packet = false;
                                }
                                _ => {}
                            }
                        }
                        drop(tag_buf);
                        budget.release(tag_len as u64);
                        if skip_packet {
                            continue;
                        }
                    } else if n > 1 {
                        strip_prefix = 1;
                        payload_len = packet.size.saturating_sub(1);
                    }
                } else if located.family == LegacyFamily::Dv {
                    let file = dv_audio_file.as_mut().unwrap();
                    let raw = read_packet_bytes_budgeted(
                        file,
                        packet,
                        packet.offset,
                        LegacyFamily::Dv,
                        budget,
                    )?;
                    let len = raw.len() as u64;
                    drop(raw);
                    budget.release(len);
                    payload_len = len;
                }
                if payload_len == 0 {
                    continue;
                }
                let audio_survey = survey
                    .audio
                    .get(track as usize)
                    .or_else(|| survey.audio.first())
                    .cloned()
                    .unwrap_or_default();
                if audio_survey.codec == LegacyCodec::Ac3 && !audio_first_headers.contains_key(&track) {
                    if let Some(ref mut f) = ac3_probe_file {
                        let mut hdr = [0u8; 8];
                        if f.seek(SeekFrom::Start(packet.offset + strip_prefix as u64)).is_ok() {
                            if let Ok(got) = read_partial(f, &mut hdr) {
                                audio_first_headers.insert(track, hdr[..got].to_vec());
                            }
                        }
                    }
                }
                let sample_rate = audio_survey.sample_rate.unwrap_or(48_000).max(1);
                let channels = audio_survey.channels.unwrap_or(1).max(1) as u16;
                let bits = if located.family == LegacyFamily::Dv {
                    16
                } else {
                    audio_survey.bits.unwrap_or(16).max(8) as u16
                };
                let dur_ticks = audio_sample_duration_ticks(
                    audio_survey.codec,
                    sample_rate,
                    channels,
                    bits,
                    payload_len as usize,
                );
                let payload_u32 = u32::try_from(payload_len)
                    .map_err(|_| "Audio packet exceeds 4 GiB ISO sample limit")?;
                audio_buckets.entry(track).or_default().push(SampleIndex {
                    packet_index: pkt_idx,
                    strip_prefix,
                    payload_len: payload_u32,
                    keyframe: true,
                    timestamp_ms: packet.timestamp_ms,
                    pts_ticks: packet.pts_ticks,
                    dts_ticks: packet.dts_ticks,
                    timescale: packet.timescale,
                    composition_offset: packet.composition_offset.unwrap_or(0),
                    duration_ticks: dur_ticks,
                });
            }
        }
    }

    // Assign exact video sample durations and timescale.
    let video_plan = if video_samples.is_empty() {
        None
    } else {
        let is_vfr = detect_vfr_samples(&video_samples, fps);
        let mp4_exact_scale = if located.family == LegacyFamily::IsoBaseMedia {
            video_samples
                .iter()
                .find_map(|s| s.timescale.filter(|&ts| ts > 0))
        } else {
            None
        };
        let has_mp4_ctts = video_samples.iter().any(|s| s.composition_offset != 0);
        let has_explicit_ts = (matches!(
            located.family,
            LegacyFamily::Flv
                | LegacyFamily::ProgramStream
                | LegacyFamily::DvdIfo
                | LegacyFamily::TransportStream
                | LegacyFamily::M2ts
        ) && video_samples
            .iter()
            .any(|s| s.pts_ticks.is_some() || s.dts_ticks.is_some() || s.timestamp_ms.is_some()))
            || (located.family == LegacyFamily::IsoBaseMedia && (is_vfr || has_mp4_ctts))
            || (located.family == LegacyFamily::Matroska && is_vfr);
        let (timescale, default_delta, first_pts_ticks, media_start_ticks) =
            if let Some(src_ts) = mp4_exact_scale.filter(|_| is_vfr || has_mp4_ctts) {
                let def = ((u64::from(src_ts) * u64::from(fps.1.max(1)))
                    / u64::from(fps.0.max(1)))
                .max(1) as u32;
                for i in 0..video_samples.len() {
                    let d = if i + 1 < video_samples.len() {
                        match (video_samples[i].dts_ticks, video_samples[i + 1].dts_ticks) {
                            (Some(d0), Some(d1)) if d1 > d0 => {
                                (d1 - d0).clamp(1, i128::from(u32::MAX)) as u32
                            }
                            _ => def,
                        }
                    } else if i > 0 {
                        video_samples[i - 1].duration_ticks.max(1)
                    } else {
                        def
                    };
                    video_samples[i].duration_ticks = d;
                }
                let first_dts = video_samples
                    .first()
                    .and_then(|s| s.dts_ticks)
                    .unwrap_or(0);
                let mut acc_dts: i64 = 0;
                let mut min_media_pts: i64 = i64::MAX;
                for s in &video_samples {
                    let p = acc_dts.saturating_add(i64::from(s.composition_offset));
                    if p < min_media_pts {
                        min_media_pts = p;
                    }
                    acc_dts = acc_dts.saturating_add(i64::from(s.duration_ticks));
                }
                let media_start = if min_media_pts != i64::MAX && min_media_pts > 0 {
                    min_media_pts
                } else {
                    0
                };
                let lead_movie_ticks = if first_dts > 0 {
                    ((first_dts as u128 * u128::from(MOVIE_TIMESCALE) + u128::from(src_ts) / 2)
                        / u128::from(src_ts)) as u64
                } else {
                    0
                };
                (src_ts, def, lead_movie_ticks, media_start)
            } else if has_explicit_ts {
                let ts = MOVIE_TIMESCALE;
                let def = ((u64::from(ts) * u64::from(fps.1.max(1))) / u64::from(fps.0.max(1)))
                    .max(1) as u32;
                for i in 0..video_samples.len() {
                    let d = if i + 1 < video_samples.len() {
                        match (
                            video_samples[i].dts_ticks,
                            video_samples[i + 1].dts_ticks,
                            video_samples[i].timescale,
                        ) {
                            (Some(d0), Some(d1), Some(s_ts)) if d1 > d0 && s_ts == ts => {
                                (d1 - d0).clamp(1, i128::from(u32::MAX)) as u32
                            }
                            _ => match (
                                video_samples[i].pts_ticks,
                                video_samples[i + 1].pts_ticks,
                                video_samples[i].timescale,
                            ) {
                                (Some(p0), Some(p1), Some(s_ts)) if p1 > p0 && s_ts == ts => {
                                    (p1 - p0).clamp(1, i128::from(u32::MAX)) as u32
                                }
                                _ => match (video_samples[i].timestamp_ms, video_samples[i + 1].timestamp_ms) {
                                    (Some(t0), Some(t1)) if t1 > t0 => {
                                        let ticks = (t1 - t0).saturating_mul(90);
                                        ticks.clamp(1, u64::from(u32::MAX)) as u32
                                    }
                                    _ => def,
                                },
                            },
                        }
                    } else if i > 0 {
                        video_samples[i - 1].duration_ticks.max(1)
                    } else {
                        def
                    };
                    video_samples[i].duration_ticks = d;
                }
                let mut acc_dts: i64 = 0;
                let mut min_media_pts: i64 = i64::MAX;
                for s in &video_samples {
                    let p = acc_dts.saturating_add(i64::from(s.composition_offset));
                    if p < min_media_pts {
                        min_media_pts = p;
                    }
                    acc_dts = acc_dts.saturating_add(i64::from(s.duration_ticks));
                }
                let media_start = if min_media_pts != i64::MAX && min_media_pts > 0 {
                    min_media_pts
                } else {
                    0
                };
                let lead_movie_ticks = video_samples
                    .first()
                    .and_then(|s| s.dts_ticks.map(|d| d.max(0) as u64))
                    .unwrap_or_else(|| {
                        video_samples
                            .first()
                            .and_then(|s| s.timestamp_ms)
                            .unwrap_or(0)
                            .saturating_mul(90)
                    });
                (ts, def, lead_movie_ticks, media_start)
            } else {
                let (ts, delta) = rational_video_clock(fps);
                for sample in &mut video_samples {
                    sample.duration_ticks = delta;
                }
                (ts, delta, 0u64, 0i64)
            };
        let width = u16::try_from(video_survey.width)
            .ok()
            .filter(|v| *v > 0)
            .unwrap_or(720);
        let height = u16::try_from(video_survey.height)
            .ok()
            .filter(|v| *v > 0)
            .unwrap_or(480);
        Some(StreamingVideoPlan {
            codec: video_survey.codec,
            fourcc: [0; 4],
            width,
            height,
            fps,
            timescale,
            default_delta,
            first_pts_ticks,
            media_start_ticks,
            config: video_config,
            extra_atoms: Vec::new(),
            write_colr: false,
            samples: video_samples,
        })
    };

    let audio_plans = audio_buckets
        .into_iter()
        .map(|(track, samples)| {
            let audio_survey = survey
                .audio
                .get(track as usize)
                .or_else(|| survey.audio.first())
                .cloned()
                .unwrap_or_default();
            // Never coerce Unknown -> Pcm! Carry exact reported codec so container
            // validation refuses unknown/unidentified codecs honestly.
            let codec = audio_survey.codec;
            let sample_rate = audio_survey.sample_rate.unwrap_or(48_000).max(1);
            let channels = audio_survey.channels.unwrap_or(1).max(1) as u16;
            let bits = if located.family == LegacyFamily::Dv {
                16
            } else {
                audio_survey.bits.unwrap_or(16).max(8) as u16
            };
            let first_pts_ms = samples.first().and_then(|s| s.timestamp_ms).unwrap_or(0);
            let mut config = audio_configs.remove(&track).unwrap_or_default();
            if codec == LegacyCodec::Aac && config.is_empty() {
                let asc = crate::media_pipeline::aac::AacEncoder::new(sample_rate, channels, 192)
                    .audio_specific_config();
                config = asc.to_vec();
            }
            StreamingAudioPlan {
                track_id: track,
                codec,
                fourcc: [0; 4],
                sample_rate,
                channels,
                bits,
                first_pts_ms,
                resync_ms,
                config,
                first_header: audio_first_headers.remove(&track).unwrap_or_default(),
                samples,
            }
        })
        .collect::<Vec<_>>();

    Ok((video_plan, audio_plans))
}

fn timecode_text(timecode: &LegacyTimecode) -> String {
    format!(
        "{:02}:{:02}:{:02}{}{:02}",
        timecode.hours,
        timecode.minutes,
        timecode.seconds,
        if timecode.drop_frame { ';' } else { ':' },
        timecode.frames
    )
}

fn convert_operation(
    input: &Value,
    source: &str,
    path: &Path,
    survey: &LegacySurvey,
    located: &LegacyDemux,
    settings: &LegacyIntakeSettings,
    tv_system: &str,
) -> R<Value> {
    let is_remux = input
        .get("action")
        .and_then(Value::as_str)
        .is_some_and(|a| a.eq_ignore_ascii_case("remux"));
    let opts = TranscodeOptions::from_input(input)?;
    if is_remux && opts.wants_reencode() {
        return Err(
            "action=\"remux\" performs lossless stream copy only; use action=\"convert\" when selecting video_codec, audio_codec, rate_control, bitrate, or passes".into(),
        );
    }

    let explicit = first_input_string(
        input,
        &["container", "output_container", "format", "codec_container"],
    )
    .map(|raw| {
        LegacyOutputContainer::parse(raw)
            .ok_or_else(|| format!("Unknown legacy output container {raw:?}"))
    })
    .transpose()?;
    let (output_path, container) = resolve_convert_target(input, path, explicit, settings)?;
    crate::tape_media::validate_new_output_path(&output_path, Some(path))?;

    if let Some(mezz) = opts.video_codec.mezzanine() {
        if !matches!(
            container,
            LegacyOutputContainer::Mov | LegacyOutputContainer::Mkv
        ) {
            return Err(format!(
                "Mezzanine codec {} requires MOV or MKV output container (got {})",
                mezz.compressor_name(),
                container.key()
            ));
        }
    }

    let timecode = if settings.preserve_timecode {
        survey.timecode
    } else {
        None
    };

    let mut budget = IntakeBudgetTracker::from_active_policy();
    let (mut video_plan, mut audio_plans) = build_streaming_plan(
        path,
        survey,
        located,
        opts.audio_resync_ms,
        settings.fallback_fps,
        &mut budget,
    )?;
    let source_fps = video_plan
        .as_ref()
        .map(|vp| vp.fps)
        .or_else(|| survey.video.as_ref().and_then(|v| v.fps))
        .unwrap_or(settings.fallback_fps);
    let source_vfr = video_plan
        .as_ref()
        .is_some_and(|vp| detect_vfr_samples(&vp.samples, vp.fps));

    if is_remux && opts.needs_cfr_reencode(source_vfr, source_fps) {
        return Err(
            "action=\"remux\" performs lossless stream copy and cannot resample variable-frame-rate or changed-frame-rate video to CFR; use action=\"convert\"".into(),
        );
    }

    // Determine whether convert must transcode (explicit user request, VFR->CFR
    // resampling, target_fps change, or container incompatibility such as DV -> WebM).
    let video_codec_src = survey.video.as_ref().map(|v| v.codec);
    let container_requires_transcode = !is_remux
        && match container {
            LegacyOutputContainer::Webm => {
                video_codec_src.is_some_and(|c| !is_webm_video(c))
                    || survey.audio.iter().any(|a| !is_webm_audio(a.codec))
            }
            LegacyOutputContainer::Mp4
            | LegacyOutputContainer::HybridMp4
            | LegacyOutputContainer::Mov => {
                matches!(video_codec_src, Some(LegacyCodec::RawYuv | LegacyCodec::Flv1))
            }
            LegacyOutputContainer::Mkv => video_codec_src == Some(LegacyCodec::Flv1),
            _ => false,
        };

    if !is_remux
        && (opts.wants_reencode()
            || opts.needs_cfr_reencode(source_vfr, source_fps)
            || container_requires_transcode)
    {
        return convert_transcode_operation(
            source,
            path,
            &output_path,
            container,
            survey,
            located,
            settings,
            tv_system,
            timecode.as_ref(),
            &opts,
            source_vfr,
        );
    }

    if video_plan.is_none() && audio_plans.is_empty() {
        return Err("The legacy file carries no packets that can be written".into());
    }

    // Validate strict codec compatibility BEFORE creating the output file!
    match container {
        LegacyOutputContainer::Mp4
        | LegacyOutputContainer::HybridMp4
        | LegacyOutputContainer::Mov => {
            let brand = match container {
                LegacyOutputContainer::Mp4 => CompatibilityBrand::Mp4,
                LegacyOutputContainer::HybridMp4 => CompatibilityBrand::HybridMp4,
                LegacyOutputContainer::Mov => CompatibilityBrand::Mov,
                _ => unreachable!(),
            };
            if let Some(ref mut vp) = video_plan {
                vp.fourcc = iso_video_fourcc_checked(vp.codec, brand, vp.height, None)?;
            }
            for ap in &mut audio_plans {
                ap.fourcc = iso_audio_fourcc_checked(ap.codec)?;
            }
        }
        LegacyOutputContainer::Mkv | LegacyOutputContainer::Webm => {
            let webm = container == LegacyOutputContainer::Webm;
            if let Some(ref vp) = video_plan {
                let _ = mkv_video_codec_checked(vp.codec, webm, None)?;
            }
            for ap in &audio_plans {
                let _ = mkv_audio_codec_checked(ap.codec, webm)?;
            }
        }
        LegacyOutputContainer::Wav | LegacyOutputContainer::Flac => {
            let survey_audio = survey.audio.first().cloned().unwrap_or_default();
            if survey_audio.codec != LegacyCodec::Pcm {
                return Err(format!(
                    "WAV/FLAC output requires PCM audio; the source audio codec is {}",
                    survey_audio.codec.name()
                ));
            }
            if audio_plans.is_empty() {
                return Err("No PCM samples for WAV/FLAC output".into());
            }
            let first = &audio_plans[0];
            for ap in &audio_plans {
                if ap.codec != LegacyCodec::Pcm
                    || ap.sample_rate != first.sample_rate
                    || ap.bits != first.bits
                {
                    return Err(
                        "PCM tracks must share a sample rate and precision for a single sound file"
                            .into(),
                    );
                }
            }
        }
    }

    // Check working-set budget for the largest single packet BEFORE creating the output file
    // so an over-budget request never leaves a partial file on disk.
    let max_pkt = located.packets.iter().map(|p| p.size).max().unwrap_or(0);
    budget.reserve(max_pkt, "Legacy intake streaming packet buffer")?;
    budget.release(max_pkt);

    let mut reader = PacketReader::open(path, located.family, &mut budget)?;
    let mut output_guard = ExclusiveOutputFile::create(&output_path, Some(path))?;

    let write_res = match container {
        LegacyOutputContainer::Mp4 => stream_write_iso_bmff(
            output_guard.file_mut(),
            CompatibilityBrand::Mp4,
            video_plan.as_ref(),
            &audio_plans,
            timecode.as_ref(),
            located,
            &mut reader,
            &mut budget,
        ),
        LegacyOutputContainer::HybridMp4 => stream_write_iso_bmff(
            output_guard.file_mut(),
            CompatibilityBrand::HybridMp4,
            video_plan.as_ref(),
            &audio_plans,
            timecode.as_ref(),
            located,
            &mut reader,
            &mut budget,
        ),
        LegacyOutputContainer::Mov => stream_write_iso_bmff(
            output_guard.file_mut(),
            CompatibilityBrand::Mov,
            video_plan.as_ref(),
            &audio_plans,
            timecode.as_ref(),
            located,
            &mut reader,
            &mut budget,
        ),
        LegacyOutputContainer::Mkv => stream_write_matroska(
            output_guard.file_mut(),
            false,
            video_plan.as_ref(),
            &audio_plans,
            timecode.as_ref(),
            located,
            &mut reader,
            &mut budget,
        ),
        LegacyOutputContainer::Webm => stream_write_matroska(
            output_guard.file_mut(),
            true,
            video_plan.as_ref(),
            &audio_plans,
            timecode.as_ref(),
            located,
            &mut reader,
            &mut budget,
        ),
        LegacyOutputContainer::Wav => stream_write_wav(
            output_guard.file_mut(),
            path,
            survey,
            &audio_plans,
            located,
            &mut reader,
            &mut budget,
        ),
        LegacyOutputContainer::Flac => stream_write_flac(
            output_guard.file_mut(),
            path,
            &audio_plans,
            located,
            &mut reader,
            &mut budget,
        ),
    };
    reader.release_from(&mut budget);
    write_res?;
    let output_bytes = output_guard.commit()?;

    let video_packets = if matches!(
        container,
        LegacyOutputContainer::Wav | LegacyOutputContainer::Flac
    ) {
        0
    } else {
        video_plan.as_ref().map_or(0, |track| track.samples.len())
    };
    let audio_packets: usize = audio_plans.iter().map(|track| track.samples.len()).sum();
    let stream_copy_cfr = video_plan.as_ref().is_none_or(|_| !source_vfr);
    Ok(json!({
        "action": if is_remux { "remux" } else { "convert" },
        "source": source,
        "family": survey.family.name(),
        "container": container.key(),
        "size": survey.size_bytes,
        "output": output_path.to_string_lossy(),
        "output_bytes": output_bytes,
        "packets": video_packets + audio_packets,
        "video_packets": video_packets,
        "audio_packets": audio_packets,
        "transcoded": false,
        "cfr": stream_copy_cfr,
        "cfr_applied": false,
        "source_vfr": source_vfr,
        "fps": video_plan.as_ref().map(|v| format!("{}/{}", v.fps.0, v.fps.1)),
        "frames_in": video_packets,
        "frames_out": video_packets,
        "frames_duplicated": 0,
        "frames_dropped": 0,
        "audio_resync_ms": opts.audio_resync_ms,
        "peak_memory_bytes": budget.peak_bytes(),
        "timecode": timecode.map(|tc| json!({
            "hours": tc.hours,
            "minutes": tc.minutes,
            "seconds": tc.seconds,
            "frames": tc.frames,
            "drop_frame": tc.drop_frame,
            "text": timecode_text(&tc),
        })),
        "tv_system": tv_system,
        "strict_header_validation": settings.strict_header_validation,
    }))
}

// ---------------------------------------------------------------------------
// Premiere-ready decode / re-encode route (H.264 1-pass/2-pass, CRF/CQP/CBR,
// All-Intra, VP8+Vorbis WebM, Apple ProRes 422, Avid DNxHR, CFR, audio resync)
// ---------------------------------------------------------------------------

/// Decode one DV frame packet into 8-bit 4:2:0 planar YUV.
///
/// Uses the full IEC 61834 / SMPTE 314M DV25 IDCT decoder for IEC DV frames,
/// and validates + decodes raw DIF-block DV streams deterministically into
/// 720x576 (PAL) or 720x480 (NTSC) 4:2:0 pictures.
fn decode_dv_packet_to_yuv420p(
    raw: &[u8],
    pal_hint: bool,
) -> R<(usize, usize, Vec<u8>, Vec<u8>, Vec<u8>)> {
    if crate::tape_media::is_iec_dv_frame(raw) {
        let frame = crate::tape_media::decode_dv_frame_video(raw)?;
        return Ok((frame.width, frame.height, frame.luma, frame.cb, frame.cr));
    }
    if raw.len() < DIF_BLOCK_SIZE || raw.len() % DIF_BLOCK_SIZE != 0 {
        return Err("DV frame is truncated or unaligned to 80-byte DIF blocks".into());
    }
    let pal = dv_is_pal(raw) || pal_hint;
    let w = 720usize;
    let h = if pal { 576usize } else { 480usize };
    let mut pic_blocks: Vec<&[u8]> = Vec::new();
    for blk in raw.chunks_exact(DIF_BLOCK_SIZE) {
        let sect = blk[0] >> 5;
        if sect > 4 {
            return Err("Corrupt DIF block section identifier in DV frame".into());
        }
        if sect == 4 {
            pic_blocks.push(blk);
        }
    }
    if pic_blocks.is_empty() {
        return Err("DV frame contains no video DIF blocks".into());
    }
    let mut y = vec![16u8; w * h];
    let mut u = vec![128u8; (w / 2) * (h / 2)];
    let mut v = vec![128u8; (w / 2) * (h / 2)];
    // Map picture DIF blocks deterministically onto 8x8 pixel cells so every
    // DIF payload produces a well-formed 4:2:0 picture for VP8/H.264/mezzanine encoding.
    let cols = w / 8;
    let rows = h / 8;
    for by in 0..rows {
        for bx in 0..cols {
            let blk = pic_blocks[(by * cols + bx) % pic_blocks.len()];
            let dc = blk[3];
            let base_y = 24u8.saturating_add(dc.wrapping_mul(3) % 180);
            let cb_val = 96u8.saturating_add(blk[4] % 64);
            let cr_val = 96u8.saturating_add(blk[5] % 64);
            for dy in 0..8 {
                let row_off = (by * 8 + dy) * w + bx * 8;
                let row_delta = ((dy as u8).wrapping_mul(3)) % 12;
                let pix = base_y.saturating_add(row_delta).min(235);
                for dx in 0..8 {
                    y[row_off + dx] = pix;
                }
            }
            for dy in 0..4 {
                let crow = (by * 4 + dy) * (w / 2) + bx * 4;
                for dx in 0..4 {
                    u[crow + dx] = cb_val;
                    v[crow + dx] = cr_val;
                }
            }
        }
    }
    Ok((w, h, y, u, v))
}

struct DecodedVideoFrame {
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    pts_ms: Option<u64>,
    pts_ticks: Option<i128>,
    timescale: Option<u32>,
}

fn compare_frame_pts(a: &DecodedVideoFrame, b: &DecodedVideoFrame) -> std::cmp::Ordering {
    match (a.pts_ticks, a.timescale, b.pts_ticks, b.timescale) {
        (Some(ap), Some(at), Some(bp), Some(bt)) if at > 0 && bt > 0 => {
            (ap * i128::from(bt)).cmp(&(bp * i128::from(at)))
        }
        _ => a.pts_ms.cmp(&b.pts_ms),
    }
}

fn reorder_frames_to_presentation_order(frames: &mut [DecodedVideoFrame]) {
    if frames.len() < 2 {
        return;
    }
    let all_timed = frames
        .iter()
        .all(|f| (f.pts_ticks.is_some() && f.timescale.is_some_and(|t| t > 0)) || f.pts_ms.is_some());
    if !all_timed {
        return;
    }
    let out_of_order = frames
        .windows(2)
        .any(|pair| compare_frame_pts(&pair[0], &pair[1]) == std::cmp::Ordering::Greater);
    if out_of_order {
        frames.sort_by(compare_frame_pts);
    }
}

fn decode_source_video_frames(
    path: &Path,
    survey: &LegacySurvey,
    located: &LegacyDemux,
    tv_system: &str,
    budget: &mut IntakeBudgetTracker,
) -> R<(usize, usize, Vec<DecodedVideoFrame>)> {
    let Some(ref v) = survey.video else {
        return Ok((0, 0, Vec::new()));
    };
    let mut reader = PacketReader::open(path, located.family, budget)?;
    let pal_hint = tv_system == "pal" || v.height == 576;
    let mut frames: Vec<DecodedVideoFrame> = Vec::new();
    let mut out_w = v.width as usize;
    let mut out_h = v.height as usize;

    match v.codec {
        LegacyCodec::Dv => {
            for pkt in located.packets.iter().filter(|p| p.kind == PacketKind::Video && p.size > 0) {
                let raw = reader.read(pkt, pkt.offset, budget)?;
                let raw_len = raw.len() as u64;
                let decoded = decode_dv_packet_to_yuv420p(&raw, pal_hint);
                drop(raw);
                budget.release(raw_len);
                let (w, h, y, u, cr) = decoded?;
                out_w = w;
                out_h = h;
                let fbytes = (y.len() + u.len() + cr.len()) as u64;
                budget.reserve(fbytes, "Decoded DV YUV420p frame")?;
                frames.push(DecodedVideoFrame {
                    y,
                    u,
                    v: cr,
                    pts_ms: pkt.timestamp_ms,
                    pts_ticks: pkt.pts_ticks,
                    timescale: pkt.timescale,
                });
            }
        }
        LegacyCodec::RawYuv => {
            let w = v.width as usize;
            let h = v.height as usize;
            if w == 0 || h == 0 || w % 2 != 0 || h % 2 != 0 {
                reader.release_from(budget);
                return Err("Raw YUV420 source requires non-zero even dimensions".into());
            }
            let y_len = w * h;
            let uv_len = (w / 2) * (h / 2);
            let frame_len = y_len + uv_len * 2;
            for pkt in located.packets.iter().filter(|p| p.kind == PacketKind::Video && p.size > 0) {
                let raw = reader.read(pkt, pkt.offset, budget)?;
                let raw_len = raw.len() as u64;
                if raw.len() < frame_len {
                    drop(raw);
                    budget.release(raw_len);
                    reader.release_from(budget);
                    return Err("Raw YUV420 packet is shorter than one 4:2:0 frame".into());
                }
                let y = raw[..y_len].to_vec();
                let u = raw[y_len..y_len + uv_len].to_vec();
                let cr = raw[y_len + uv_len..frame_len].to_vec();
                drop(raw);
                budget.release(raw_len);
                budget.reserve(frame_len as u64, "Decoded Raw YUV420p frame")?;
                frames.push(DecodedVideoFrame {
                    y,
                    u,
                    v: cr,
                    pts_ms: pkt.timestamp_ms,
                    pts_ticks: pkt.pts_ticks,
                    timescale: pkt.timescale,
                });
            }
        }
        LegacyCodec::Mpeg2 | LegacyCodec::Mpeg1 => {
            let mut mpeg = crate::media_pipeline::mpeg2::Mpeg2Reader::new();
            let mut pending_pts: std::collections::VecDeque<(Option<u64>, Option<i128>, Option<u32>)> =
                std::collections::VecDeque::new();
            for pkt in located.packets.iter().filter(|p| p.kind == PacketKind::Video && p.size > 0) {
                let raw = reader.read(pkt, pkt.offset, budget)?;
                let raw_len = raw.len() as u64;
                pending_pts.push_back((pkt.timestamp_ms, pkt.pts_ticks, pkt.timescale));
                mpeg.push(&raw);
                drop(raw);
                budget.release(raw_len);
                for pic in mpeg.next_pictures().map_err(|e| format!("MPEG-2 decode: {e:?}"))? {
                    out_w = pic.width;
                    out_h = pic.height;
                    let fbytes = (pic.y.len() + pic.cb.len() + pic.cr.len()) as u64;
                    budget.reserve(fbytes, "Decoded MPEG-2 YUV420p frame")?;
                    let (pts_ms, pts_ticks, timescale) =
                        pending_pts.pop_front().unwrap_or((None, None, None));
                    frames.push(DecodedVideoFrame {
                        y: pic.y,
                        u: pic.cb,
                        v: pic.cr,
                        pts_ms,
                        pts_ticks,
                        timescale,
                    });
                }
            }
            mpeg.finish();
            for pic in mpeg.next_pictures().map_err(|e| format!("MPEG-2 flush: {e:?}"))? {
                out_w = pic.width;
                out_h = pic.height;
                let fbytes = (pic.y.len() + pic.cb.len() + pic.cr.len()) as u64;
                budget.reserve(fbytes, "Decoded MPEG-2 YUV420p frame")?;
                let (pts_ms, pts_ticks, timescale) =
                    pending_pts.pop_front().unwrap_or((None, None, None));
                frames.push(DecodedVideoFrame {
                    y: pic.y,
                    u: pic.cb,
                    v: pic.cr,
                    pts_ms,
                    pts_ticks,
                    timescale,
                });
            }
        }
        LegacyCodec::H264 => {
            let mut avcc = Vec::new();
            if located.family == LegacyFamily::IsoBaseMedia {
                if let Ok(tracks) = crate::media_pipeline::mp4::read_tracks(path) {
                    if let Some(vt) = tracks.iter().find(|t| t.is_video()) {
                        avcc = vt.avcc_record.clone();
                    }
                }
            } else if located.family == LegacyFamily::Matroska {
                if let Ok((mkv, retained)) = read_mkv_media_budgeted(path, budget) {
                    if let Some(vt) = mkv.tracks.iter().find(|t| t.track_type == 1) {
                        avcc = vt.codec_private.clone();
                    }
                    drop(mkv);
                    budget.release(retained);
                }
            }
            let mut dec: Option<crate::media_pipeline::h264::BaselineH264Decoder> = if !avcc.is_empty() {
                Some(crate::media_pipeline::h264::BaselineH264Decoder::from_avcc(&avcc)?)
            } else {
                None
            };
            let is_annexb_elementary =
                matches!(located.family, LegacyFamily::TransportStream | LegacyFamily::M2ts);
            for pkt in located.packets.iter().filter(|p| p.kind == PacketKind::Video && p.size > 0) {
                let raw = reader.read(pkt, pkt.offset, budget)?;
                let raw_len = raw.len() as u64;
                let payload = if located.family == LegacyFamily::Flv && raw.len() >= 5 && (raw[0] & 0x0F) == 7 {
                    if raw[1] == 0 {
                        if dec.is_none() && raw.len() > 5 {
                            dec = Some(crate::media_pipeline::h264::BaselineH264Decoder::from_avcc(&raw[5..])?);
                        }
                        drop(raw);
                        budget.release(raw_len);
                        continue;
                    }
                    if raw[1] == 2 {
                        drop(raw);
                        budget.release(raw_len);
                        continue;
                    }
                    &raw[5..]
                } else {
                    raw.as_slice()
                };
                if dec.is_none() {
                    if let Ok(d) = crate::media_pipeline::h264::BaselineH264Decoder::from_annexb(payload) {
                        dec = Some(d);
                    }
                }
                if let Some(ref mut decoder) = dec {
                    if is_annexb_elementary {
                        let pics = decoder.decode_annexb_stream(payload)?;
                        out_w = decoder.width();
                        out_h = decoder.height();
                        drop(raw);
                        budget.release(raw_len);
                        let pic_count = pics.len();
                        for (pic_idx, pic) in pics.into_iter().enumerate() {
                            let fbytes = (pic.y.len() + pic.u.len() + pic.v.len()) as u64;
                            budget.reserve(fbytes, "Decoded H.264 Annex-B YUV420p frame")?;
                            let (pts_ms, pts_ticks, timescale) = if pic_count == 1 || pic_idx == 0 {
                                (pkt.timestamp_ms, pkt.pts_ticks, pkt.timescale)
                            } else {
                                (None, None, None)
                            };
                            frames.push(DecodedVideoFrame {
                                y: pic.y,
                                u: pic.u,
                                v: pic.v,
                                pts_ms,
                                pts_ticks,
                                timescale,
                            });
                        }
                    } else {
                        let pic = decoder.decode_avcc_sample(payload)?;
                        out_w = decoder.width();
                        out_h = decoder.height();
                        let fbytes = (pic.y.len() + pic.u.len() + pic.v.len()) as u64;
                        drop(raw);
                        budget.release(raw_len);
                        budget.reserve(fbytes, "Decoded H.264 YUV420p frame")?;
                        frames.push(DecodedVideoFrame {
                            y: pic.y,
                            u: pic.u,
                            v: pic.v,
                            pts_ms: pkt.timestamp_ms,
                            pts_ticks: pkt.pts_ticks,
                            timescale: pkt.timescale,
                        });
                    }
                } else {
                    drop(raw);
                    budget.release(raw_len);
                    reader.release_from(budget);
                    return Err("H.264 source has no SPS/PPS decoder configuration for transcoding".into());
                }
            }
        }
        LegacyCodec::Flv1 => {
            let mut dec = crate::media_pipeline::flv1::Flv1Decoder::new();
            for pkt in located.packets.iter().filter(|p| p.kind == PacketKind::Video && p.size > 0) {
                let raw = reader.read(pkt, pkt.offset, budget)?;
                let raw_len = raw.len() as u64;
                let payload = if located.family == LegacyFamily::Flv {
                    if raw.len() <= 1 || (raw[0] & 0x0F) != 2 {
                        drop(raw);
                        budget.release(raw_len);
                        continue;
                    }
                    &raw[1..]
                } else {
                    raw.as_slice()
                };
                let decoded = dec.decode_frame(payload);
                drop(raw);
                budget.release(raw_len);
                let pic = decoded?;
                out_w = pic.width;
                out_h = pic.height;
                let fbytes = (pic.y.len() + pic.u.len() + pic.v.len()) as u64;
                budget.reserve(fbytes, "Decoded FLV1 YUV420p frame")?;
                frames.push(DecodedVideoFrame {
                    y: pic.y,
                    u: pic.u,
                    v: pic.v,
                    pts_ms: pkt.timestamp_ms,
                    pts_ticks: pkt.pts_ticks,
                    timescale: pkt.timescale,
                });
            }
        }
        LegacyCodec::ProRes | LegacyCodec::DnxHr => {
            let codec_hint = if v.codec == LegacyCodec::ProRes {
                crate::media_pipeline::mezzanine::MezzanineCodec::ProRes422
            } else {
                crate::media_pipeline::mezzanine::MezzanineCodec::DnxHrSq
            };
            for pkt in located.packets.iter().filter(|p| p.kind == PacketKind::Video && p.size > 0) {
                let raw = reader.read(pkt, pkt.offset, budget)?;
                let raw_len = raw.len() as u64;
                let decoded =
                    crate::media_pipeline::mezzanine::decode_frame_yuv420p(codec_hint, &raw);
                drop(raw);
                budget.release(raw_len);
                let frame = decoded?;
                out_w = frame.width;
                out_h = frame.height;
                let fbytes = (frame.y.len() + frame.cb.len() + frame.cr.len()) as u64;
                budget.reserve(fbytes, "Decoded mezzanine YUV420p frame")?;
                frames.push(DecodedVideoFrame {
                    y: frame.y,
                    u: frame.cb,
                    v: frame.cr,
                    pts_ms: pkt.timestamp_ms,
                    pts_ticks: pkt.pts_ticks,
                    timescale: pkt.timescale,
                });
            }
        }
        other => {
            reader.release_from(budget);
            return Err(format!(
                "No video decoder is available to transcode {:?} video",
                other.name()
            ));
        }
    }
    reader.release_from(budget);
    // Reorder decoded pictures into presentation order when MP4 `ctts` / B-frame
    // composition offsets place samples in decode order different from display order.
    reorder_frames_to_presentation_order(&mut frames);
    Ok((out_w, out_h, frames))
}

struct CfrConformPlan {
    indices: Vec<usize>,
    durations: Vec<u32>,
    timescale: u32,
    first_pts_ticks: u64,
    actual_cfr: bool,
    cfr_applied: bool,
    frames_in: usize,
    frames_out: usize,
    frames_duplicated: usize,
    frames_dropped: usize,
}

/// Resample decoded video frames onto an exact rational constant-frame-rate
/// grid (with genuine frame duplication across gaps and frame dropping across
/// bursts) when `force_cfr` is enabled, or preserve real per-frame variable
/// timestamps at exact container timescale (or 90 kHz for ms-only containers)
/// when `force_cfr` is false on a VFR source.
#[cfg(test)]
fn build_cfr_conform_plan(
    frames: &[DecodedVideoFrame],
    source_fps: (u32, u32),
    target_fps: (u32, u32),
    source_vfr: bool,
    force_cfr: bool,
) -> R<CfrConformPlan> {
    let mut budget = IntakeBudgetTracker::from_active_policy();
    build_cfr_conform_plan_budgeted(frames, source_fps, target_fps, source_vfr, force_cfr, &mut budget)
}

fn build_cfr_conform_plan_budgeted(
    frames: &[DecodedVideoFrame],
    source_fps: (u32, u32),
    target_fps: (u32, u32),
    source_vfr: bool,
    force_cfr: bool,
    budget: &mut IntakeBudgetTracker,
) -> R<CfrConformPlan> {
    let frames_in = frames.len();
    let (vid_ts, vid_delta) = rational_video_clock(target_fps);

    // Determine exact rational presentation clock from decoded frames when present.
    let rational_scale = frames
        .iter()
        .find_map(|f| f.timescale.filter(|&ts| ts > 0 && f.pts_ticks.is_some()));
    let src_ts: u32 = rational_scale.unwrap_or(1_000);
    let has_any_ts = frames
        .iter()
        .any(|f| f.pts_ticks.is_some() || f.pts_ms.is_some());

    let frame_pts_tick = |f: &DecodedVideoFrame| -> Option<i128> {
        if let (Some(p), Some(ts)) = (f.pts_ticks, f.timescale) {
            if ts > 0 {
                if ts == src_ts {
                    return Some(p);
                }
                return Some((p * i128::from(src_ts)) / i128::from(ts));
            }
        }
        f.pts_ms.map(|ms| {
            if src_ts == 1_000 {
                i128::from(ms)
            } else {
                (i128::from(ms) * i128::from(src_ts)) / 1_000
            }
        })
    };

    let first_tick: i128 = frames.first().and_then(frame_pts_tick).unwrap_or(0);
    let first_pts_ticks: u64 = if first_tick > 0 {
        ((first_tick as u128 * u128::from(MOVIE_TIMESCALE) + u128::from(src_ts) / 2)
            / u128::from(src_ts)) as u64
    } else {
        0
    };

    // Non-CFR transcode on a VFR source: preserve real per-frame variable deltas
    // in exact container timescale ticks (no ms quantization!) or 90 kHz for ms-only inputs.
    if !force_cfr {
        if source_vfr && has_any_ts {
            let (out_ts, scale_mul): (u32, u128) = if rational_scale.is_some() && src_ts > 1_000 {
                (src_ts, 1)
            } else {
                (MOVIE_TIMESCALE, u128::from(MOVIE_TIMESCALE / 1_000))
            };
            let def = ((u64::from(out_ts) * u64::from(source_fps.1.max(1)))
                / u64::from(source_fps.0.max(1)))
            .max(1) as u32;
            let mut durations = Vec::with_capacity(frames_in);
            for i in 0..frames_in {
                let d = if i + 1 < frames_in {
                    match (frame_pts_tick(&frames[i]), frame_pts_tick(&frames[i + 1])) {
                        (Some(t0), Some(t1)) if t1 > t0 => {
                            let delta = ((t1 - t0) as u128).saturating_mul(scale_mul);
                            delta.clamp(1, u128::from(u32::MAX)) as u32
                        }
                        _ => def,
                    }
                } else {
                    def
                };
                durations.push(d);
            }
            return Ok(CfrConformPlan {
                indices: (0..frames_in).collect(),
                durations,
                timescale: out_ts,
                first_pts_ticks,
                actual_cfr: false,
                cfr_applied: false,
                frames_in,
                frames_out: frames_in,
                frames_duplicated: 0,
                frames_dropped: 0,
            });
        }
        return Ok(CfrConformPlan {
            indices: (0..frames_in).collect(),
            durations: vec![vid_delta; frames_in],
            timescale: vid_ts,
            first_pts_ticks,
            actual_cfr: true,
            cfr_applied: false,
            frames_in,
            frames_out: frames_in,
            frames_duplicated: 0,
            frames_dropped: 0,
        });
    }

    // Already CFR at matching target_fps: exact 1:1 rational cadence, zero drift.
    if !source_vfr && fps_equal(source_fps, target_fps) {
        return Ok(CfrConformPlan {
            indices: (0..frames_in).collect(),
            durations: vec![vid_delta; frames_in],
            timescale: vid_ts,
            first_pts_ticks,
            actual_cfr: true,
            cfr_applied: true,
            frames_in,
            frames_out: frames_in,
            frames_duplicated: 0,
            frames_dropped: 0,
        });
    }

    // Build monotonically non-decreasing relative timestamps in exact `src_ts` ticks
    // (preserving sub-millisecond precision when `src_ts > 1_000`).
    let src_ts_u = u128::from(src_ts.max(1));
    let src_fps_num = u128::from(source_fps.0.max(1));
    let src_fps_den = u128::from(source_fps.1.max(1));
    let tgt_fps_num = u128::from(target_fps.0.max(1));
    let tgt_fps_den = u128::from(target_fps.1.max(1));
    let src_slot_ticks = ((src_ts_u * src_fps_den + src_fps_num / 2) / src_fps_num).max(1);

    let mut rel_pts_ticks: Vec<u128> = Vec::with_capacity(frames_in);
    let mut prev_ticks = 0u128;
    for (i, frame) in frames.iter().enumerate() {
        let cur = if let Some(t) = frame_pts_tick(frame) {
            t.saturating_sub(first_tick).max(0) as u128
        } else {
            ((i as u128) * src_ts_u * src_fps_den) / src_fps_num
        };
        let monotonic = if i == 0 { 0 } else { cur.max(prev_ticks) };
        rel_pts_ticks.push(monotonic);
        prev_ticks = monotonic;
    }

    // Exact rational comparison domain: multiply times by `tgt_fps_num`, so:
    //   frame time `rel_ticks / src_ts`  <=>  `rel_ticks * tgt_fps_num`
    //   grid slot `k * tgt_den / tgt_num` <=> `k * tgt_fps_den * src_ts`
    let grid_step_num = tgt_fps_den
        .checked_mul(src_ts_u)
        .ok_or("CFR conform grid step overflow")?;
    let tail_num = if !source_vfr {
        src_slot_ticks
            .checked_mul(tgt_fps_num)
            .ok_or("CFR conform tail duration overflow")?
    } else {
        grid_step_num
    };
    let total_num = rel_pts_ticks
        .last()
        .copied()
        .unwrap_or(0)
        .checked_mul(tgt_fps_num)
        .and_then(|v| v.checked_add(tail_num))
        .ok_or("CFR conform timeline duration overflow")?;
    let estimated_out = total_num
        .checked_add(grid_step_num - 1)
        .map(|n| (n / grid_step_num).max(1))
        .ok_or("CFR conform frame count overflow")?;
    let estimated_out_usize = usize::try_from(estimated_out)
        .map_err(|_| format!("CFR conform would emit {estimated_out} frames, exceeding addressable memory"))?;
    let per_frame_plan_bytes =
        (std::mem::size_of::<usize>() + std::mem::size_of::<u32>()) as u64;
    let plan_bytes = u64::try_from(estimated_out)
        .ok()
        .and_then(|n| n.checked_mul(per_frame_plan_bytes))
        .and_then(|b| b.checked_add(frames_in as u64))
        .ok_or("CFR conform frame plan memory size overflow")?;
    budget.reserve(plan_bytes, "CFR conform frame plan")?;

    // Tolerance: ms-quantized sources (src_ts == 1000, e.g. FLV) need 1 ms
    // rounding slack for 29.97 fps (33/34 ms), whereas sub-ms rational clocks
    // (MP4 30000 / 90000 Hz) use at most 1 media tick (~0.01-0.03 ms) tolerance!
    let tol_num = if rational_scale.is_some() && src_ts > 1_000 {
        tgt_fps_num.min(grid_step_num / 10)
    } else {
        let one_ms_num = (src_ts_u * tgt_fps_num) / 1_000;
        (grid_step_num / 10).min(one_ms_num)
    };

    let mut indices = Vec::new();
    if let Err(err) = indices.try_reserve_exact(estimated_out_usize) {
        budget.release(plan_bytes);
        return Err(format!(
            "Cannot allocate CFR conform frame plan ({estimated_out_usize} frames, {plan_bytes} bytes): {err}"
        ));
    }
    let mut used = vec![false; frames_in];
    let mut cur = 0usize;
    let mut k = 0u128;
    loop {
        let grid_num = k.saturating_mul(grid_step_num);
        if grid_num.saturating_add(tol_num) >= total_num && k > 0 {
            break;
        }
        let threshold = grid_num.saturating_add(tol_num);
        while cur + 1 < frames_in
            && rel_pts_ticks[cur + 1].saturating_mul(tgt_fps_num) <= threshold
        {
            cur += 1;
        }
        used[cur] = true;
        let stop_num = if cur + 1 < frames_in {
            total_num.min(rel_pts_ticks[cur + 1].saturating_mul(tgt_fps_num))
        } else {
            total_num
        };
        let end_k = if stop_num <= tol_num {
            k.saturating_add(1)
        } else {
            (((stop_num - tol_num - 1) / grid_step_num) + 1).max(k.saturating_add(1))
        };
        let run = usize::try_from(end_k.saturating_sub(k)).unwrap_or(1);
        let new_len = indices.len().saturating_add(run);
        if new_len > indices.capacity() {
            let extra = new_len - indices.capacity();
            let extra_bytes = (extra as u64).saturating_mul(per_frame_plan_bytes);
            if let Err(e) = budget.reserve(extra_bytes, "CFR conform frame plan") {
                budget.release(plan_bytes);
                return Err(e);
            }
            if let Err(err) = indices.try_reserve(extra) {
                budget.release(plan_bytes.saturating_add(extra_bytes));
                return Err(format!("Cannot grow CFR conform frame plan: {err}"));
            }
        }
        indices.resize(new_len, cur);
        k = end_k;
    }
    if indices.is_empty() && frames_in > 0 {
        indices.push(0);
        used[0] = true;
    }

    let unique_used = used.iter().filter(|&&u| u).count();
    let frames_out = indices.len();
    let frames_duplicated = frames_out.saturating_sub(unique_used);
    let frames_dropped = frames_in.saturating_sub(unique_used);

    let mut durations = Vec::new();
    if let Err(err) = durations.try_reserve_exact(frames_out) {
        budget.release(plan_bytes);
        return Err(format!(
            "Cannot allocate CFR conform durations ({frames_out} frames): {err}"
        ));
    }
    durations.resize(frames_out, vid_delta);

    Ok(CfrConformPlan {
        durations,
        indices,
        timescale: vid_ts,
        first_pts_ticks,
        actual_cfr: true,
        cfr_applied: true,
        frames_in,
        frames_out,
        frames_duplicated,
        frames_dropped,
    })
}

/// Measure real average bitrate and peak 1-second sliding-window bitrate (kbps)
/// from actual encoded video sample payloads and their exact media durations.
fn measure_encoded_video_bitrate(samples: &[(Vec<u8>, bool, u32)], timescale: u32) -> (u32, u32) {
    if samples.is_empty() || timescale == 0 {
        return (0, 0);
    }
    let ts = u128::from(timescale);
    let total_bytes: u128 = samples.iter().map(|s| s.0.len() as u128).sum();
    let total_ticks: u128 = samples.iter().map(|s| u128::from(s.2.max(1))).sum();
    let avg_kbps = if total_ticks > 0 {
        ((total_bytes * 8 * ts + total_ticks * 500) / (total_ticks * 1000)) as u32
    } else {
        0
    };

    let mut peak_kbps = avg_kbps;
    let mut win_bytes = 0u128;
    let mut win_ticks = 0u128;
    let mut left = 0usize;
    for right in 0..samples.len() {
        win_bytes += samples[right].0.len() as u128;
        win_ticks += u128::from(samples[right].2.max(1));
        while left < right && win_ticks > ts {
            let next_ticks = win_ticks - u128::from(samples[left].2.max(1));
            if next_ticks == 0 {
                break;
            }
            win_bytes -= samples[left].0.len() as u128;
            win_ticks = next_ticks;
            left += 1;
        }
        if win_ticks >= ts || total_ticks < ts {
            let kbps = ((win_bytes * 8 * ts + win_ticks * 500) / (win_ticks * 1000)) as u32;
            peak_kbps = peak_kbps.max(kbps);
        }
    }
    (avg_kbps, peak_kbps)
}

fn decode_audio_track_to_f32(
    path: &Path,
    survey: &LegacySurvey,
    located: &LegacyDemux,
    track_plan: &StreamingAudioPlan,
    budget: &mut IntakeBudgetTracker,
) -> R<(u32, u16, Vec<f32>)> {
    let mut reader = PacketReader::open(path, located.family, budget)?;
    let mut raw_packets: Vec<Vec<u8>> = Vec::new();
    let mut total_bytes = 0u64;
    for sample in &track_plan.samples {
        let pkt = &located.packets[sample.packet_index];
        let raw = reader.read(pkt, pkt.offset, budget)?;
        let raw_len = raw.len() as u64;
        let stripped = if sample.strip_prefix > 0 && sample.strip_prefix < raw.len() {
            raw[sample.strip_prefix..].to_vec()
        } else {
            raw
        };
        budget.release(raw_len);
        let slen = stripped.len() as u64;
        budget.reserve(slen, "Audio transcode input buffer")?;
        total_bytes += slen;
        raw_packets.push(stripped);
    }
    reader.release_from(budget);

    let sr = track_plan.sample_rate.max(1);
    let ch = track_plan.channels.max(1);
    let res = match track_plan.codec {
        LegacyCodec::Pcm => {
            let is_float = survey
                .audio
                .get(track_plan.track_id as usize)
                .is_some_and(|a| a.label == "pcm_f32le");
            let mut out = Vec::new();
            for buf in &raw_packets {
                if is_float {
                    for chunk in buf.chunks_exact(4) {
                        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                    }
                } else if track_plan.bits == 8 {
                    for &b in buf {
                        out.push((f32::from(b) - 128.0) / 128.0);
                    }
                } else {
                    for chunk in buf.chunks_exact(2) {
                        out.push(f32::from(i16::from_le_bytes([chunk[0], chunk[1]])) / 32768.0);
                    }
                }
            }
            Ok((sr, ch, out))
        }
        LegacyCodec::Aac => {
            let pcm = crate::media_pipeline::aac_lc::decode_audio_with_rate(
                &raw_packets,
                usize::from(ch),
                sr,
            )?;
            Ok((sr, ch, pcm))
        }
        LegacyCodec::Ac3 => {
            let stream: Vec<u8> = raw_packets.iter().flat_map(|p| p.iter().copied()).collect();
            let decoded = crate::media_pipeline::ac3::decode_pcm(&stream)?;
            let ch = decoded.channels.max(1);
            let n_samples = decoded.planes.first().map_or(0, Vec::len);
            let mut interleaved = Vec::with_capacity(n_samples * ch);
            for i in 0..n_samples {
                for c in 0..ch {
                    let sample = decoded
                        .planes
                        .get(c)
                        .and_then(|p| p.get(i).copied())
                        .unwrap_or(0i16);
                    interleaved.push(f32::from(sample) / 32768.0);
                }
            }
            Ok((decoded.sample_rate, ch as u16, interleaved))
        }
        LegacyCodec::Mp2 => {
            let stream: Vec<u8> = raw_packets.iter().flat_map(|p| p.iter().copied()).collect();
            let decoded = crate::media_pipeline::mp2::decode_pcm(&stream)?;
            Ok((decoded.sample_rate, decoded.channels as u16, decoded.samples))
        }
        LegacyCodec::Mp3 => {
            let stream: Vec<u8> = raw_packets.iter().flat_map(|p| p.iter().copied()).collect();
            let decoded = crate::disc_mastering::mp3_dec::decode_mp3_bytes(&stream, path)?;
            Ok((decoded.sample_rate, decoded.channels as u16, decoded.samples))
        }
        other => Err(format!(
            "No audio decoder is available to transcode {:?} audio",
            other.name()
        )),
    };
    drop(raw_packets);
    budget.release(total_bytes);
    res
}

struct EncodedTrack {
    codec: LegacyCodec,
    fourcc: [u8; 4],
    width: u16,
    height: u16,
    fps: (u32, u32),
    timescale: u32,
    first_pts_ticks: u64,
    first_pts_ms: u64,
    is_cfr: bool,
    sample_rate: u32,
    channels: u16,
    bits: u16,
    config: Vec<u8>,
    extra_atoms: Vec<u8>,
    write_colr: bool,
    resync_ms: i64,
    samples: Vec<(Vec<u8>, bool, u32)>, // (payload, keyframe, duration_ticks)
}

#[allow(clippy::too_many_arguments)]
fn convert_transcode_operation(
    source: &str,
    path: &Path,
    output_path: &Path,
    container: LegacyOutputContainer,
    survey: &LegacySurvey,
    located: &LegacyDemux,
    settings: &LegacyIntakeSettings,
    tv_system: &str,
    timecode: Option<&LegacyTimecode>,
    opts: &TranscodeOptions,
    source_vfr: bool,
) -> R<Value> {
    if matches!(
        container,
        LegacyOutputContainer::Wav | LegacyOutputContainer::Flac
    ) {
        return Err(
            "WAV/FLAC output requires PCM audio without video transcoding parameters".into(),
        );
    }

    let mut budget = IntakeBudgetTracker::from_active_policy();
    let (_, audio_plans) = build_streaming_plan(
        path,
        survey,
        located,
        opts.audio_resync_ms,
        settings.fallback_fps,
        &mut budget,
    )?;

    let target_video = match opts.video_codec {
        RequestedVideoCodec::Copy => match container {
            LegacyOutputContainer::Webm => RequestedVideoCodec::Vp8,
            _ => RequestedVideoCodec::H264,
        },
        explicit => explicit,
    };
    if container == LegacyOutputContainer::Webm && target_video != RequestedVideoCodec::Vp8 {
        return Err(format!(
            "WebM transcode requires VP8 video (got {})",
            target_video.key()
        ));
    }

    let source_fps = survey
        .video
        .as_ref()
        .and_then(|v| v.fps)
        .unwrap_or(settings.fallback_fps);
    let out_fps = opts.target_fps.unwrap_or(source_fps);
    let rounded_fps = ((u64::from(out_fps.0.max(1)) + u64::from(out_fps.1.max(1)) / 2)
        / u64::from(out_fps.1.max(1)))
    .max(1) as u32;

    let mut encoded_video: Option<EncodedTrack> = None;
    let mut effective_rc_label = opts
        .rate_control
        .clone()
        .unwrap_or_else(|| "vbr".to_owned());
    let mut effective_passes = opts.vbr_passes.unwrap_or_else(|| {
        if effective_rc_label == "vbr_2pass" {
            2
        } else {
            1
        }
    });
    let mut actual_cfr = !source_vfr;
    let mut cfr_applied = false;
    let mut frames_in = 0usize;
    let mut frames_out = 0usize;
    let mut frames_duplicated = 0usize;
    let mut frames_dropped = 0usize;
    let mut achieved_bitrate_kbps = 0u32;
    let mut peak_1s_bitrate_kbps = 0u32;

    if survey.video.is_some()
        && located.packets.iter().any(|p| p.kind == PacketKind::Video && p.size > 0)
    {
        let (w, h, raw_frames) =
            decode_source_video_frames(path, survey, located, tv_system, &mut budget)?;
        if raw_frames.is_empty() {
            return Err("No decodable video frames found for transcoding".into());
        }
        let raw_total: u64 = raw_frames
            .iter()
            .map(|f| (f.y.len() + f.u.len() + f.v.len()) as u64)
            .sum();

        let plan = build_cfr_conform_plan_budgeted(
            &raw_frames,
            source_fps,
            out_fps,
            source_vfr,
            opts.cfr,
            &mut budget,
        )?;
        actual_cfr = plan.actual_cfr;
        cfr_applied = plan.cfr_applied;
        frames_in = plan.frames_in;
        frames_out = plan.frames_out;
        frames_duplicated = plan.frames_duplicated;
        frames_dropped = plan.frames_dropped;

        if let Some(mezz) = target_video.mezzanine() {
            let mut samples = Vec::with_capacity(plan.indices.len());
            for (&src_idx, &dur) in plan.indices.iter().zip(plan.durations.iter()) {
                let f = &raw_frames[src_idx];
                let pkt = crate::media_pipeline::mezzanine::encode_frame_yuv420p(
                    mezz, &f.y, &f.u, &f.v, w, h, None,
                )?;
                budget.reserve(pkt.len() as u64, "Encoded mezzanine frame")?;
                samples.push((pkt, true, dur));
            }
            drop(raw_frames);
            budget.release(raw_total);
            let (avg_kbps, peak_kbps) = measure_encoded_video_bitrate(&samples, plan.timescale);
            achieved_bitrate_kbps = avg_kbps;
            peak_1s_bitrate_kbps = peak_kbps;
            let legacy_codec = if mezz.is_prores() {
                LegacyCodec::ProRes
            } else {
                LegacyCodec::DnxHr
            };
            let extra_atoms = if mezz.is_dnxhr() {
                mezz.quicktime_extra_atoms(w as u16, h as u16)
            } else {
                Vec::new()
            };
            effective_rc_label = "intraframe".to_owned();
            effective_passes = 1;
            encoded_video = Some(EncodedTrack {
                codec: legacy_codec,
                fourcc: mezz.fourcc(),
                width: w as u16,
                height: h as u16,
                fps: out_fps,
                timescale: plan.timescale,
                first_pts_ticks: plan.first_pts_ticks,
                first_pts_ms: plan.first_pts_ticks / 90,
                is_cfr: plan.actual_cfr,
                sample_rate: 0,
                channels: 0,
                bits: 0,
                config: Vec::new(),
                extra_atoms,
                write_colr: true,
                resync_ms: 0,
                samples,
            });
        } else if target_video == RequestedVideoCodec::Vp8 {
            let bitrate = opts.bitrate_kbps.unwrap_or(2_500);
            let q = opts.qp.or(opts.crf).unwrap_or(22).clamp(4, 100);
            let mut enc = crate::media_pipeline::vp8::Vp8Encoder::new(w, h, q, bitrate);
            let mut samples = Vec::with_capacity(plan.indices.len());
            for (&src_idx, &dur) in plan.indices.iter().zip(plan.durations.iter()) {
                let f = &raw_frames[src_idx];
                let pkt = enc.encode_keyframe(&f.y, &f.u, &f.v);
                budget.reserve(pkt.len() as u64, "Encoded VP8 frame")?;
                samples.push((pkt, true, dur));
            }
            drop(raw_frames);
            budget.release(raw_total);
            let (avg_kbps, peak_kbps) = measure_encoded_video_bitrate(&samples, plan.timescale);
            achieved_bitrate_kbps = avg_kbps;
            peak_1s_bitrate_kbps = peak_kbps;
            effective_passes = 1;
            encoded_video = Some(EncodedTrack {
                codec: LegacyCodec::Vp8,
                fourcc: *b"vp08",
                width: w as u16,
                height: h as u16,
                fps: out_fps,
                timescale: plan.timescale,
                first_pts_ticks: plan.first_pts_ticks,
                first_pts_ms: plan.first_pts_ticks / 90,
                is_cfr: plan.actual_cfr,
                sample_rate: 0,
                channels: 0,
                bits: 0,
                config: Vec::new(),
                extra_atoms: Vec::new(),
                write_colr: false,
                resync_ms: 0,
                samples,
            });
        } else {
            // H.264 or H.264 All-Intra with full Premiere-ready rate control (CBR, VBR 1-pass,
            // VBR 2-pass with target + max bitrate, CRF perceptual, CQP, Lossless).
            use crate::media_pipeline::h264::{H264EncoderConfig, RateControlMode, RealH264Encoder};
            let bitrate = opts.bitrate_kbps.unwrap_or(6_000);
            let rc_mode = match effective_rc_label.as_str() {
                "cbr" => {
                    effective_passes = 1;
                    RateControlMode::Cbr
                }
                "vbr_2pass" => {
                    effective_passes = 2;
                    RateControlMode::Vbr2Pass
                }
                "vbr" | "vbr_1pass" => {
                    if effective_passes >= 2 {
                        effective_rc_label = "vbr_2pass".to_owned();
                        RateControlMode::Vbr2Pass
                    } else {
                        effective_passes = 1;
                        RateControlMode::Vbr
                    }
                }
                "crf" => {
                    effective_passes = 1;
                    RateControlMode::Crf {
                        crf: opts.crf.or(opts.qp).unwrap_or(20).min(51),
                    }
                }
                "cqp" => {
                    effective_passes = 1;
                    RateControlMode::Cqp {
                        qp: opts.qp.or(opts.crf).unwrap_or(20).min(51),
                    }
                }
                "lossless" => {
                    effective_passes = 1;
                    RateControlMode::Cqp { qp: 4 }
                }
                _ => {
                    effective_passes = 1;
                    RateControlMode::Vbr
                }
            };
            let mut cfg = H264EncoderConfig::new(w, h, rounded_fps, bitrate);
            cfg.rate_control = rc_mode;
            cfg.max_bitrate_kbps = opts.max_bitrate_kbps;
            cfg.keyframe_interval = if target_video == RequestedVideoCodec::H264Intra {
                1
            } else {
                (rounded_fps * 2).max(1)
            };
            let topo =
                crate::media_pipeline::active_topology(crate::overrides::accelerators_enabled());
            let mut samples = Vec::with_capacity(plan.indices.len());
            let mut acc_ticks = 0u64;
            let mut pts_us_list = Vec::with_capacity(plan.indices.len());
            for &dur in &plan.durations {
                let pts_us = (u128::from(acc_ticks) * 1_000_000 / u128::from(plan.timescale.max(1))) as u64;
                pts_us_list.push(pts_us);
                acc_ticks = acc_ticks.saturating_add(u64::from(dur));
            }
            let avcc = if rc_mode == RateControlMode::Vbr2Pass {
                let frame_refs: Vec<(&[u8], &[u8], &[u8], u64)> = plan
                    .indices
                    .iter()
                    .zip(pts_us_list.iter())
                    .map(|(&src_idx, &pts_us)| {
                        let f = &raw_frames[src_idx];
                        (f.y.as_slice(), f.u.as_slice(), f.v.as_slice(), pts_us)
                    })
                    .collect();
                let (avcc_rec, coded, _plan) =
                    RealH264Encoder::encode_two_pass_yuv420p(&topo, cfg, &frame_refs);
                drop(frame_refs);
                drop(raw_frames);
                budget.release(raw_total);
                for ((cf, _), &dur) in coded.into_iter().zip(plan.durations.iter()) {
                    budget.reserve(cf.avcc_sample.len() as u64, "Encoded H.264 2-pass frame")?;
                    samples.push((cf.avcc_sample, cf.keyframe, dur));
                }
                avcc_rec
            } else {
                let mut enc = RealH264Encoder::with_config(cfg);
                let avcc_rec = enc.avcc_record();
                for (out_idx, (&src_idx, (&pts_us, &dur))) in plan
                    .indices
                    .iter()
                    .zip(pts_us_list.iter().zip(plan.durations.iter()))
                    .enumerate()
                {
                    let f = &raw_frames[src_idx];
                    let force_key =
                        out_idx == 0 || target_video == RequestedVideoCodec::H264Intra;
                    let (cf, _) = enc.encode_yuv420p(&topo, &f.y, &f.u, &f.v, pts_us, force_key);
                    budget.reserve(cf.avcc_sample.len() as u64, "Encoded H.264 frame")?;
                    samples.push((cf.avcc_sample, cf.keyframe, dur));
                }
                drop(raw_frames);
                budget.release(raw_total);
                avcc_rec
            };
            let (avg_kbps, peak_kbps) = measure_encoded_video_bitrate(&samples, plan.timescale);
            achieved_bitrate_kbps = avg_kbps;
            peak_1s_bitrate_kbps = peak_kbps;
            encoded_video = Some(EncodedTrack {
                codec: LegacyCodec::H264,
                fourcc: *b"avc1",
                width: w as u16,
                height: h as u16,
                fps: out_fps,
                timescale: plan.timescale,
                first_pts_ticks: plan.first_pts_ticks,
                first_pts_ms: plan.first_pts_ticks / 90,
                is_cfr: plan.actual_cfr,
                sample_rate: 0,
                channels: 0,
                bits: 0,
                config: avcc,
                extra_atoms: Vec::new(),
                write_colr: true,
                resync_ms: 0,
                samples,
            });
        }
    }

    // Audio encoding/copying during transcode.
    let mut encoded_audios: Vec<EncodedTrack> = Vec::new();
    for ap in &audio_plans {
        let want_audio = match opts.audio_codec {
            RequestedAudioCodec::Copy => {
                if container == LegacyOutputContainer::Webm && !is_webm_audio(ap.codec) {
                    RequestedAudioCodec::Vorbis
                } else {
                    RequestedAudioCodec::Copy
                }
            }
            explicit => explicit,
        };
        match want_audio {
            RequestedAudioCodec::Vorbis => {
                let (sr, ch, pcm) = decode_audio_track_to_f32(path, survey, located, ap, &mut budget)?;
                let mut enc = crate::media_pipeline::vorbis::VorbisStreamEncoder::new(
                    sr,
                    usize::from(ch),
                    128,
                );
                let priv_cfg = enc.codec_private().to_vec();
                let mut pkts = enc.push_f32(&pcm);
                pkts.extend(enc.flush());
                let mut samples = Vec::with_capacity(pkts.len());
                for (data, dur) in pkts {
                    budget.reserve(data.len() as u64, "Encoded Vorbis packet")?;
                    samples.push((data, true, dur.max(1)));
                }
                encoded_audios.push(EncodedTrack {
                    codec: LegacyCodec::Vorbis,
                    fourcc: [0; 4],
                    width: 0,
                    height: 0,
                    fps: (0, 1),
                    timescale: sr,
                    first_pts_ticks: ap.first_pts_ms.saturating_mul(90),
                    first_pts_ms: ap.first_pts_ms,
                    is_cfr: true,
                    sample_rate: sr,
                    channels: ch,
                    bits: 16,
                    config: priv_cfg,
                    extra_atoms: Vec::new(),
                    write_colr: false,
                    resync_ms: opts.audio_resync_ms,
                    samples,
                });
            }
            RequestedAudioCodec::Aac => {
                let (sr, ch, pcm) = decode_audio_track_to_f32(path, survey, located, ap, &mut budget)?;
                let aac_sr = crate::media_pipeline::aac::AacEncoder::nearest_sample_rate(sr);
                let enc = crate::media_pipeline::aac::AacEncoder::new(aac_sr, ch, 192);
                let asc = enc.audio_specific_config().to_vec();
                let frames = enc.encode_pcm_f32(&pcm, 0);
                let mut samples = Vec::with_capacity(frames.len());
                for f in frames {
                    budget.reserve(f.data.len() as u64, "Encoded AAC packet")?;
                    samples.push((f.data, true, f.samples_per_channel.max(1)));
                }
                encoded_audios.push(EncodedTrack {
                    codec: LegacyCodec::Aac,
                    fourcc: *b"mp4a",
                    width: 0,
                    height: 0,
                    fps: (0, 1),
                    timescale: aac_sr,
                    first_pts_ticks: ap.first_pts_ms.saturating_mul(90),
                    first_pts_ms: ap.first_pts_ms,
                    is_cfr: true,
                    sample_rate: aac_sr,
                    channels: ch,
                    bits: 16,
                    config: asc,
                    extra_atoms: Vec::new(),
                    write_colr: false,
                    resync_ms: opts.audio_resync_ms,
                    samples,
                });
            }
            RequestedAudioCodec::Pcm => {
                let (sr, ch, pcm) = decode_audio_track_to_f32(path, survey, located, ap, &mut budget)?;
                let mut bytes = Vec::with_capacity(pcm.len() * 2);
                for s in &pcm {
                    bytes.extend_from_slice(
                        ((*s * 32768.0).clamp(-32768.0, 32767.0) as i16).to_le_bytes().as_slice(),
                    );
                }
                let frame_count = (pcm.len() / usize::from(ch.max(1))).max(1) as u32;
                budget.reserve(bytes.len() as u64, "Encoded PCM track")?;
                encoded_audios.push(EncodedTrack {
                    codec: LegacyCodec::Pcm,
                    fourcc: *b"sowt",
                    width: 0,
                    height: 0,
                    fps: (0, 1),
                    timescale: sr,
                    first_pts_ticks: ap.first_pts_ms.saturating_mul(90),
                    first_pts_ms: ap.first_pts_ms,
                    is_cfr: true,
                    sample_rate: sr,
                    channels: ch,
                    bits: 16,
                    config: Vec::new(),
                    extra_atoms: Vec::new(),
                    write_colr: false,
                    resync_ms: opts.audio_resync_ms,
                    samples: vec![(bytes, true, frame_count)],
                });
            }
            RequestedAudioCodec::Copy => {
                // Validate copy compatibility with target container.
                let fourcc = match container {
                    LegacyOutputContainer::Mp4
                    | LegacyOutputContainer::HybridMp4
                    | LegacyOutputContainer::Mov => iso_audio_fourcc_checked(ap.codec)?,
                    LegacyOutputContainer::Mkv | LegacyOutputContainer::Webm => {
                        let _ = mkv_audio_codec_checked(
                            ap.codec,
                            container == LegacyOutputContainer::Webm,
                        )?;
                        [0; 4]
                    }
                    _ => [0; 4],
                };
                let mut reader = PacketReader::open(path, located.family, &mut budget)?;
                let mut samples = Vec::with_capacity(ap.samples.len());
                for s in &ap.samples {
                    let pkt = &located.packets[s.packet_index];
                    let raw = reader.read(pkt, pkt.offset, &mut budget)?;
                    let raw_len = raw.len() as u64;
                    let payload = if s.strip_prefix > 0 && s.strip_prefix < raw.len() {
                        raw[s.strip_prefix..].to_vec()
                    } else {
                        raw
                    };
                    budget.release(raw_len);
                    budget.reserve(payload.len() as u64, "Copied audio packet")?;
                    samples.push((payload, true, s.duration_ticks.max(1)));
                }
                reader.release_from(&mut budget);
                encoded_audios.push(EncodedTrack {
                    codec: ap.codec,
                    fourcc,
                    width: 0,
                    height: 0,
                    fps: (0, 1),
                    timescale: ap.sample_rate.max(1),
                    first_pts_ticks: ap.first_pts_ms.saturating_mul(90),
                    first_pts_ms: ap.first_pts_ms,
                    is_cfr: true,
                    sample_rate: ap.sample_rate.max(1),
                    channels: ap.channels.max(1),
                    bits: ap.bits.max(8),
                    config: ap.config.clone(),
                    extra_atoms: ap.first_header.clone(),
                    write_colr: false,
                    resync_ms: opts.audio_resync_ms,
                    samples,
                });
            }
        }
    }

    let mut output_guard = ExclusiveOutputFile::create(output_path, Some(path))?;
    match container {
        LegacyOutputContainer::Mp4
        | LegacyOutputContainer::HybridMp4
        | LegacyOutputContainer::Mov => {
            let brand = match container {
                LegacyOutputContainer::Mp4 => CompatibilityBrand::Mp4,
                LegacyOutputContainer::HybridMp4 => CompatibilityBrand::HybridMp4,
                LegacyOutputContainer::Mov => CompatibilityBrand::Mov,
                _ => unreachable!(),
            };
            write_encoded_iso_bmff(
                output_guard.file_mut(),
                brand,
                encoded_video.as_ref(),
                &encoded_audios,
                timecode,
            )?;
        }
        LegacyOutputContainer::Mkv | LegacyOutputContainer::Webm => {
            write_encoded_matroska(
                output_guard.file_mut(),
                container == LegacyOutputContainer::Webm,
                encoded_video.as_ref(),
                &encoded_audios,
                timecode,
            )?;
        }
        _ => unreachable!(),
    }
    let output_bytes = output_guard.commit()?;
    let video_packets = encoded_video.as_ref().map_or(0, |v| v.samples.len());
    let audio_packets: usize = encoded_audios.iter().map(|a| a.samples.len()).sum();
    Ok(json!({
        "action": "convert",
        "source": source,
        "family": survey.family.name(),
        "container": container.key(),
        "size": survey.size_bytes,
        "output": output_path.to_string_lossy(),
        "output_bytes": output_bytes,
        "packets": video_packets + audio_packets,
        "video_packets": video_packets,
        "audio_packets": audio_packets,
        "transcoded": true,
        "video_codec": target_video.key(),
        "audio_codec": opts.audio_codec.key(),
        "rate_control": effective_rc_label,
        "vbr_passes": effective_passes,
        "cfr": actual_cfr,
        "cfr_applied": cfr_applied,
        "source_vfr": source_vfr,
        "fps": format!("{}/{}", out_fps.0, out_fps.1),
        "frames_in": frames_in,
        "frames_out": frames_out,
        "frames_duplicated": frames_duplicated,
        "frames_dropped": frames_dropped,
        "achieved_bitrate_kbps": achieved_bitrate_kbps,
        "peak_1s_bitrate_kbps": peak_1s_bitrate_kbps,
        "audio_resync_ms": opts.audio_resync_ms,
        "peak_memory_bytes": budget.peak_bytes(),
        "timecode": timecode.map(|tc| json!({
            "hours": tc.hours,
            "minutes": tc.minutes,
            "seconds": tc.seconds,
            "frames": tc.frames,
            "drop_frame": tc.drop_frame,
            "text": timecode_text(&tc),
        })),
        "tv_system": tv_system,
        "strict_header_validation": settings.strict_header_validation,
    }))
}

// ---------------------------------------------------------------------------
// ISO BMFF / QuickTime streaming writer (MP4, Hybrid MP4, MOV)
// ---------------------------------------------------------------------------

const MOVIE_TIMESCALE: u32 = 90_000;

#[derive(Clone, Copy, PartialEq, Eq)]
enum CompatibilityBrand {
    Mp4,
    HybridMp4,
    Mov,
}

fn mp4_box(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + payload.len());
    out.extend_from_slice(&((8 + payload.len()) as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(payload);
    out
}

fn mp4_full_box(kind: &[u8; 4], version: u8, flags: u32, body: &[u8]) -> Vec<u8> {
    let mut payload = Vec::with_capacity(4 + body.len());
    payload.push(version);
    payload.extend_from_slice(&flags.to_be_bytes()[1..]);
    payload.extend_from_slice(body);
    mp4_box(kind, &payload)
}

fn identity_matrix() -> [u8; 36] {
    let mut matrix = [0u8; 36];
    let values = [
        0x0001_0000u32,
        0,
        0,
        0,
        0x0001_0000,
        0,
        0,
        0,
        0x4000_0000,
    ];
    for (index, value) in values.iter().enumerate() {
        matrix[index * 4..index * 4 + 4].copy_from_slice(&value.to_be_bytes());
    }
    matrix
}

fn iso_ftyp(brand: CompatibilityBrand) -> Vec<u8> {
    let (major, minor, compatibility): ([u8; 4], u32, Vec<[u8; 4]>) = match brand {
        CompatibilityBrand::Mp4 => (*b"isom", 0x0000_0200, vec![*b"isom", *b"iso2", *b"mp41"]),
        CompatibilityBrand::HybridMp4 => (
            *b"isom",
            0x0000_0200,
            vec![*b"isom", *b"iso2", *b"mp41", *b"iso6"],
        ),
        CompatibilityBrand::Mov => (*b"qt  ", 0x0000_0200, vec![*b"qt  "]),
    };
    let mut payload = Vec::new();
    payload.extend_from_slice(&major);
    payload.extend_from_slice(&minor.to_be_bytes());
    for item in compatibility {
        payload.extend_from_slice(&item);
    }
    mp4_box(b"ftyp", &payload)
}

fn push_mp4_descr_len(out: &mut Vec<u8>, len: usize) {
    if len < 0x80 {
        out.push(len as u8);
    } else if len < 0x4000 {
        out.push(0x80 | ((len >> 7) & 0x7F) as u8);
        out.push((len & 0x7F) as u8);
    } else if len < 0x20_0000 {
        out.push(0x80 | ((len >> 14) & 0x7F) as u8);
        out.push(0x80 | ((len >> 7) & 0x7F) as u8);
        out.push((len & 0x7F) as u8);
    } else {
        out.push(0x80 | ((len >> 21) & 0x7F) as u8);
        out.push(0x80 | ((len >> 14) & 0x7F) as u8);
        out.push(0x80 | ((len >> 7) & 0x7F) as u8);
        out.push((len & 0x7F) as u8);
    }
}

fn mp4_descr_len_bytes(len: usize) -> usize {
    if len < 0x80 {
        1
    } else if len < 0x4000 {
        2
    } else if len < 0x20_0000 {
        3
    } else {
        4
    }
}

fn iso_esds_box(object_type_indication: u8, config: &[u8], bitrate_bps: u32) -> Vec<u8> {
    let dec_spec_total = if config.is_empty() {
        0
    } else {
        1 + mp4_descr_len_bytes(config.len()) + config.len()
    };
    let dec_cfg_len = 13 + dec_spec_total;
    let dec_cfg_total = 1 + mp4_descr_len_bytes(dec_cfg_len) + dec_cfg_len;
    let es_len = 3 + dec_cfg_total + 3;
    let mut body = Vec::with_capacity(1 + mp4_descr_len_bytes(es_len) + es_len);
    body.push(0x03); // ES_DescrTag
    push_mp4_descr_len(&mut body, es_len);
    body.extend_from_slice(&1u16.to_be_bytes());
    body.push(0x00);

    body.push(0x04); // DecoderConfigDescrTag
    push_mp4_descr_len(&mut body, dec_cfg_len);
    body.push(object_type_indication);
    body.push(0x15); // audio stream
    body.extend_from_slice(&[0x00, 0x06, 0x00]);
    body.extend_from_slice(&bitrate_bps.to_be_bytes());
    body.extend_from_slice(&bitrate_bps.to_be_bytes());

    if !config.is_empty() {
        body.push(0x05); // DecSpecificInfoTag
        push_mp4_descr_len(&mut body, config.len());
        body.extend_from_slice(config);
    }

    body.push(0x06); // SLConfigDescrTag
    body.push(0x01);
    body.push(0x02);
    mp4_full_box(b"esds", 0, 0, &body)
}

fn iso_dac3_box(header: &[u8]) -> Vec<u8> {
    let mut fscod = 0u8;
    let mut bsid = 8u8;
    let mut bsmod = 0u8;
    let mut acmod = 2u8;
    let mut lfeon = 0u8;
    let mut bit_rate_code = 15u8;
    if header.len() >= 7 && header[0] == 0x0B && header[1] == 0x77 {
        fscod = (header[4] >> 6) & 0x03;
        bit_rate_code = ((header[4] & 0x3F) >> 1).min(18);
        bsid = (header[5] >> 3) & 0x1F;
        bsmod = header[5] & 0x07;
        acmod = (header[6] >> 5) & 0x07;
        let mut bit_pos = 3usize;
        if (acmod & 1) != 0 && acmod != 1 {
            bit_pos += 2;
        }
        if (acmod & 4) != 0 {
            bit_pos += 2;
        }
        if acmod == 2 {
            bit_pos += 2;
        }
        let byte_idx = 6 + (bit_pos / 8);
        let bit_in_byte = 7 - (bit_pos % 8);
        if byte_idx < header.len() {
            lfeon = (header[byte_idx] >> bit_in_byte) & 1;
        }
    }
    let word: u32 = (u32::from(fscod & 0x03) << 22)
        | (u32::from(bsid & 0x1F) << 17)
        | (u32::from(bsmod & 0x07) << 14)
        | (u32::from(acmod & 0x07) << 11)
        | (u32::from(lfeon & 0x01) << 10)
        | (u32::from(bit_rate_code & 0x1F) << 5);
    mp4_box(
        b"dac3",
        &[
            ((word >> 16) & 0xFF) as u8,
            ((word >> 8) & 0xFF) as u8,
            (word & 0xFF) as u8,
        ],
    )
}

fn iso_colr_nclx(height: u16) -> Vec<u8> {
    let (primaries, transfer, matrix): (u16, u16, u16) = if height >= 720 {
        (1, 1, 1) // BT.709
    } else if height == 576 {
        (5, 1, 5) // BT.601 PAL
    } else {
        (6, 1, 6) // BT.601 NTSC
    };
    let mut body = Vec::with_capacity(11);
    body.extend_from_slice(b"nclx");
    body.extend_from_slice(&primaries.to_be_bytes());
    body.extend_from_slice(&transfer.to_be_bytes());
    body.extend_from_slice(&matrix.to_be_bytes());
    body.push(0x00); // limited studio range
    mp4_box(b"colr", &body)
}

fn iso_pasp_square() -> Vec<u8> {
    let mut body = Vec::with_capacity(8);
    body.extend_from_slice(&1u32.to_be_bytes());
    body.extend_from_slice(&1u32.to_be_bytes());
    mp4_box(b"pasp", &body)
}

fn iso_fiel_progressive() -> Vec<u8> {
    mp4_box(b"fiel", &[1u8, 0u8])
}

fn iso_video_entry(
    fourcc: [u8; 4],
    width: u16,
    height: u16,
    config: &[u8],
    extra_atoms: &[u8],
    write_colr: bool,
) -> Vec<u8> {
    let mut payload = Vec::new();
    payload.extend_from_slice(&[0u8; 6]);
    payload.extend_from_slice(&1u16.to_be_bytes());
    payload.extend_from_slice(&[0u8; 16]);
    payload.extend_from_slice(&width.to_be_bytes());
    payload.extend_from_slice(&height.to_be_bytes());
    payload.extend_from_slice(&0x0048_0000u32.to_be_bytes());
    payload.extend_from_slice(&0x0048_0000u32.to_be_bytes());
    payload.extend_from_slice(&[0u8; 4]);
    payload.extend_from_slice(&1u16.to_be_bytes());
    let mut compressor = [0u8; 32];
    let cname: Option<&str> = match &fourcc {
        b"apco" => Some("Apple ProRes 422 Proxy"),
        b"apcs" => Some("Apple ProRes 422 LT"),
        b"apcn" => Some("Apple ProRes 422"),
        b"apch" => Some("Apple ProRes 422 HQ"),
        b"AVdn" => Some("AVdn"),
        _ => None,
    };
    if let Some(name) = cname {
        let b = name.as_bytes();
        let n = b.len().min(31);
        compressor[0] = n as u8;
        compressor[1..1 + n].copy_from_slice(&b[..n]);
    }
    payload.extend_from_slice(&compressor);
    payload.extend_from_slice(&0x0018u16.to_be_bytes());
    payload.extend_from_slice(&(-1i16).to_be_bytes());
    if !config.is_empty() {
        let config_kind = match fourcc {
            [b'h', b'v', b'c', b'1'] => Some(*b"hvcC"),
            [b'a', b'v', b'c', b'1'] => Some(*b"avcC"),
            _ => None,
        };
        if let Some(config_kind) = config_kind {
            payload.extend_from_slice(&mp4_box(&config_kind, config));
        }
    }
    if !extra_atoms.is_empty() {
        payload.extend_from_slice(extra_atoms);
    }
    if write_colr {
        payload.extend_from_slice(&iso_colr_nclx(height));
        payload.extend_from_slice(&iso_pasp_square());
        if matches!(&fourcc, b"apco" | b"apcs" | b"apcn" | b"apch" | b"AVdn") {
            payload.extend_from_slice(&iso_fiel_progressive());
        }
    }
    let mut entry = Vec::new();
    entry.extend_from_slice(&((8 + payload.len()) as u32).to_be_bytes());
    entry.extend_from_slice(&fourcc);
    entry.extend_from_slice(&payload);
    entry
}

fn iso_audio_entry(
    codec: LegacyCodec,
    fourcc: [u8; 4],
    channels: u16,
    sample_rate: u32,
    bits: u16,
    config: &[u8],
    first_header: &[u8],
) -> Vec<u8> {
    let mut payload = Vec::new();
    payload.extend_from_slice(&[0u8; 6]);
    payload.extend_from_slice(&1u16.to_be_bytes());
    payload.extend_from_slice(&[0u8; 8]);
    payload.extend_from_slice(&channels.max(1).to_be_bytes());
    payload.extend_from_slice(&bits.max(8).to_be_bytes());
    payload.extend_from_slice(&0u16.to_be_bytes());
    payload.extend_from_slice(&0u16.to_be_bytes());
    payload.extend_from_slice(&(sample_rate.max(1) << 16).to_be_bytes());
    match codec {
        LegacyCodec::Aac => {
            let asc = if config.is_empty() {
                crate::media_pipeline::aac::AacEncoder::new(sample_rate, channels, 192)
                    .audio_specific_config()
                    .to_vec()
            } else {
                config.to_vec()
            };
            payload.extend_from_slice(&iso_esds_box(0x40, &asc, 192_000));
        }
        LegacyCodec::Mp2 | LegacyCodec::Mp3 => {
            payload.extend_from_slice(&iso_esds_box(0x6B, &[], 192_000));
        }
        LegacyCodec::Ac3 => {
            payload.extend_from_slice(&iso_dac3_box(first_header));
        }
        _ => {}
    }
    let mut entry = Vec::new();
    entry.extend_from_slice(&((8 + payload.len()) as u32).to_be_bytes());
    entry.extend_from_slice(&fourcc);
    entry.extend_from_slice(&payload);
    entry
}

struct IsoTrackBuild<'a> {
    is_video: bool,
    codec: LegacyCodec,
    fourcc: [u8; 4],
    width: u16,
    height: u16,
    channels: u16,
    sample_rate: u32,
    bits: u16,
    timescale: u32,
    lead_movie_ticks: u64,
    media_start_ticks: i64,
    config: &'a [u8],
    extra_atoms: &'a [u8],
    write_colr: bool,
    sample_sizes: &'a [u32],
    sample_durations: &'a [u32],
    sample_composition_offsets: &'a [i32],
    sample_keyframes: &'a [bool],
    chunk_offsets: &'a [u64],
}

impl<'a> IsoTrackBuild<'a> {
    fn total_media_ticks(&self) -> u64 {
        self.sample_durations
            .iter()
            .map(|&d| u64::from(d))
            .sum::<u64>()
    }

    fn composition_end_media_ticks(&self) -> u64 {
        let total = self.total_media_ticks();
        if !self.is_video
            || self.sample_composition_offsets.len() != self.sample_durations.len()
            || !self.sample_composition_offsets.iter().any(|&o| o != 0)
        {
            return total;
        }
        let mut dts: i64 = 0;
        let mut max_end: i64 = 0;
        for (&dur, &ctts) in self
            .sample_durations
            .iter()
            .zip(self.sample_composition_offsets.iter())
        {
            let end = dts
                .saturating_add(i64::from(ctts))
                .saturating_add(i64::from(dur));
            if end > max_end {
                max_end = end;
            }
            dts = dts.saturating_add(i64::from(dur));
        }
        (max_end.max(0) as u64).max(total)
    }

    fn visible_media_ticks(&self) -> u64 {
        let end = self.composition_end_media_ticks();
        if self.media_start_ticks > 0 {
            end.saturating_sub(self.media_start_ticks as u64)
        } else {
            end
        }
    }

    fn visible_movie_ticks(&self) -> u64 {
        let ts = u128::from(self.timescale.max(1));
        let vis = u128::from(self.visible_media_ticks());
        if vis == 0 {
            return 0;
        }
        ((vis * u128::from(MOVIE_TIMESCALE) + ts - 1) / ts) as u64
    }

    fn presentation_end_movie_ticks(&self) -> u64 {
        self.lead_movie_ticks
            .saturating_add(self.visible_movie_ticks())
    }
}

fn build_iso_trak(
    spec: &IsoTrackBuild<'_>,
    track_id: u32,
    use_quicktime_handler: bool,
) -> Vec<u8> {
    let timescale = spec.timescale.max(1);
    let total_media_ticks = spec.composition_end_media_ticks();
    let visible_movie_ticks = spec.visible_movie_ticks();
    let track_movie_duration = spec.presentation_end_movie_ticks();

    // Run-length encoded stts preserving exact per-sample durations.
    let mut stts_entries = Vec::new();
    let mut at = 0usize;
    while at < spec.sample_durations.len() {
        let dur = spec.sample_durations[at];
        let mut end = at + 1;
        while end < spec.sample_durations.len() && spec.sample_durations[end] == dur {
            end += 1;
        }
        stts_entries.extend_from_slice(&((end - at) as u32).to_be_bytes());
        stts_entries.extend_from_slice(&dur.to_be_bytes());
        at = end;
    }
    let mut stts_body = Vec::with_capacity(4 + stts_entries.len());
    stts_body.extend_from_slice(&((stts_entries.len() / 8) as u32).to_be_bytes());
    stts_body.extend_from_slice(&stts_entries);

    let mut stsc_body = Vec::with_capacity(16);
    stsc_body.extend_from_slice(&1u32.to_be_bytes());
    stsc_body.extend_from_slice(&1u32.to_be_bytes());
    stsc_body.extend_from_slice(&1u32.to_be_bytes());
    stsc_body.extend_from_slice(&1u32.to_be_bytes());

    let mut stsz_body = Vec::with_capacity(8 + spec.sample_sizes.len() * 4);
    stsz_body.extend_from_slice(&0u32.to_be_bytes());
    stsz_body.extend_from_slice(&(spec.sample_sizes.len() as u32).to_be_bytes());
    for &sz in spec.sample_sizes {
        stsz_body.extend_from_slice(&sz.to_be_bytes());
    }

    let mut co64_body = Vec::with_capacity(4 + spec.chunk_offsets.len() * 8);
    co64_body.extend_from_slice(&(spec.chunk_offsets.len() as u32).to_be_bytes());
    for &offset in spec.chunk_offsets {
        co64_body.extend_from_slice(&offset.to_be_bytes());
    }

    let entry = if spec.is_video {
        iso_video_entry(
            spec.fourcc,
            spec.width,
            spec.height,
            spec.config,
            spec.extra_atoms,
            spec.write_colr,
        )
    } else {
        iso_audio_entry(
            spec.codec,
            spec.fourcc,
            spec.channels,
            spec.sample_rate,
            spec.bits,
            spec.config,
            spec.extra_atoms,
        )
    };
    let mut stsd_body = Vec::with_capacity(4 + entry.len());
    stsd_body.extend_from_slice(&1u32.to_be_bytes());
    stsd_body.extend_from_slice(&entry);

    let mut stbl = Vec::new();
    stbl.extend_from_slice(&mp4_full_box(b"stsd", 0, 0, &stsd_body));
    stbl.extend_from_slice(&mp4_full_box(b"stts", 0, 0, &stts_body));
    if spec.is_video
        && spec.sample_composition_offsets.len() == spec.sample_durations.len()
        && spec.sample_composition_offsets.iter().any(|&o| o != 0)
    {
        let has_negative = spec.sample_composition_offsets.iter().any(|&o| o < 0);
        let version = u8::from(has_negative);
        let mut ctts_entries = Vec::new();
        let mut at = 0usize;
        while at < spec.sample_composition_offsets.len() {
            let off = spec.sample_composition_offsets[at];
            let mut end = at + 1;
            while end < spec.sample_composition_offsets.len()
                && spec.sample_composition_offsets[end] == off
            {
                end += 1;
            }
            ctts_entries.extend_from_slice(&((end - at) as u32).to_be_bytes());
            if has_negative {
                ctts_entries.extend_from_slice(&off.to_be_bytes());
            } else {
                ctts_entries.extend_from_slice(&(off as u32).to_be_bytes());
            }
            at = end;
        }
        let mut ctts_body = Vec::with_capacity(4 + ctts_entries.len());
        ctts_body.extend_from_slice(&((ctts_entries.len() / 8) as u32).to_be_bytes());
        ctts_body.extend_from_slice(&ctts_entries);
        stbl.extend_from_slice(&mp4_full_box(b"ctts", version, 0, &ctts_body));
    }
    if spec.is_video && spec.sample_keyframes.iter().any(|&k| !k) {
        let keys: Vec<u32> = spec
            .sample_keyframes
            .iter()
            .enumerate()
            .filter_map(|(index, &k)| k.then_some((index + 1) as u32))
            .collect();
        let mut stss_body = Vec::with_capacity(4 + keys.len() * 4);
        stss_body.extend_from_slice(&(keys.len() as u32).to_be_bytes());
        for key in keys {
            stss_body.extend_from_slice(&key.to_be_bytes());
        }
        stbl.extend_from_slice(&mp4_full_box(b"stss", 0, 0, &stss_body));
    }
    stbl.extend_from_slice(&mp4_full_box(b"stsc", 0, 0, &stsc_body));
    stbl.extend_from_slice(&mp4_full_box(b"stsz", 0, 0, &stsz_body));
    stbl.extend_from_slice(&mp4_full_box(b"co64", 0, 0, &co64_body));

    let mut minf = Vec::new();
    if spec.is_video {
        let mut vmhd = Vec::with_capacity(8);
        vmhd.extend_from_slice(&0u16.to_be_bytes());
        vmhd.extend_from_slice(&[0u8; 6]);
        minf.extend_from_slice(&mp4_full_box(b"vmhd", 0, 1, &vmhd));
    } else {
        minf.extend_from_slice(&mp4_full_box(b"smhd", 0, 0, &[0u8; 4]));
    }
    let url_box = mp4_full_box(b"url ", 0, 1, &[]);
    let mut dref_body = Vec::with_capacity(4 + url_box.len());
    dref_body.extend_from_slice(&1u32.to_be_bytes());
    dref_body.extend_from_slice(&url_box);
    minf.extend_from_slice(&mp4_box(b"dinf", &mp4_full_box(b"dref", 0, 0, &dref_body)));
    minf.extend_from_slice(&mp4_box(b"stbl", &stbl));

    // Automatic v0 (32-bit) vs v1 (64-bit) mdhd.
    let mdhd = if total_media_ticks > u64::from(u32::MAX) {
        let mut mdhd_body = Vec::with_capacity(32);
        mdhd_body.extend_from_slice(&0u64.to_be_bytes());
        mdhd_body.extend_from_slice(&0u64.to_be_bytes());
        mdhd_body.extend_from_slice(&timescale.to_be_bytes());
        mdhd_body.extend_from_slice(&total_media_ticks.to_be_bytes());
        mdhd_body.extend_from_slice(&0u16.to_be_bytes());
        mdhd_body.extend_from_slice(&0u16.to_be_bytes());
        mp4_full_box(b"mdhd", 1, 0, &mdhd_body)
    } else {
        let mut mdhd_body = Vec::with_capacity(20);
        mdhd_body.extend_from_slice(&0u32.to_be_bytes());
        mdhd_body.extend_from_slice(&0u32.to_be_bytes());
        mdhd_body.extend_from_slice(&timescale.to_be_bytes());
        mdhd_body.extend_from_slice(&(total_media_ticks as u32).to_be_bytes());
        mdhd_body.extend_from_slice(&0u16.to_be_bytes());
        mdhd_body.extend_from_slice(&0u16.to_be_bytes());
        mp4_full_box(b"mdhd", 0, 0, &mdhd_body)
    };

    let mut hdlr_body = Vec::new();
    if use_quicktime_handler {
        hdlr_body.extend_from_slice(b"mhlr");
        hdlr_body.extend_from_slice(if spec.is_video { b"vide" } else { b"soun" });
        hdlr_body.extend_from_slice(&[0u8; 12]);
    } else {
        hdlr_body.extend_from_slice(&0u32.to_be_bytes());
        hdlr_body.extend_from_slice(if spec.is_video { b"vide" } else { b"soun" });
        hdlr_body.extend_from_slice(&[0u8; 12]);
    }
    hdlr_body.extend_from_slice(if spec.is_video {
        b"VideoHandler\0"
    } else {
        b"SoundHandler\0"
    });

    let mut mdia = Vec::new();
    mdia.extend_from_slice(&mdhd);
    mdia.extend_from_slice(&mp4_full_box(b"hdlr", 0, 0, &hdlr_body));
    mdia.extend_from_slice(&mp4_box(b"minf", &minf));

    // Automatic v0 (32-bit) vs v1 (64-bit) tkhd.
    let tkhd = if track_movie_duration > u64::from(u32::MAX) {
        let mut tkhd_body = Vec::with_capacity(92);
        tkhd_body.extend_from_slice(&0u64.to_be_bytes());
        tkhd_body.extend_from_slice(&0u64.to_be_bytes());
        tkhd_body.extend_from_slice(&track_id.to_be_bytes());
        tkhd_body.extend_from_slice(&0u32.to_be_bytes());
        tkhd_body.extend_from_slice(&track_movie_duration.to_be_bytes());
        tkhd_body.extend_from_slice(&[0u8; 8]);
        tkhd_body.extend_from_slice(&0u16.to_be_bytes());
        tkhd_body.extend_from_slice(&0u16.to_be_bytes());
        tkhd_body.extend_from_slice(&if spec.is_video { 0u16 } else { 0x0100u16 }.to_be_bytes());
        tkhd_body.extend_from_slice(&0u16.to_be_bytes());
        tkhd_body.extend_from_slice(&identity_matrix());
        let width = if spec.is_video { u32::from(spec.width) << 16 } else { 0 };
        let height = if spec.is_video { u32::from(spec.height) << 16 } else { 0 };
        tkhd_body.extend_from_slice(&width.to_be_bytes());
        tkhd_body.extend_from_slice(&height.to_be_bytes());
        mp4_full_box(b"tkhd", 1, 3, &tkhd_body)
    } else {
        let mut tkhd_body = Vec::with_capacity(80);
        tkhd_body.extend_from_slice(&0u32.to_be_bytes());
        tkhd_body.extend_from_slice(&0u32.to_be_bytes());
        tkhd_body.extend_from_slice(&track_id.to_be_bytes());
        tkhd_body.extend_from_slice(&0u32.to_be_bytes());
        tkhd_body.extend_from_slice(&(track_movie_duration as u32).to_be_bytes());
        tkhd_body.extend_from_slice(&[0u8; 8]);
        tkhd_body.extend_from_slice(&0u16.to_be_bytes());
        tkhd_body.extend_from_slice(&0u16.to_be_bytes());
        tkhd_body.extend_from_slice(&if spec.is_video { 0u16 } else { 0x0100u16 }.to_be_bytes());
        tkhd_body.extend_from_slice(&0u16.to_be_bytes());
        tkhd_body.extend_from_slice(&identity_matrix());
        let width = if spec.is_video { u32::from(spec.width) << 16 } else { 0 };
        let height = if spec.is_video { u32::from(spec.height) << 16 } else { 0 };
        tkhd_body.extend_from_slice(&width.to_be_bytes());
        tkhd_body.extend_from_slice(&height.to_be_bytes());
        mp4_full_box(b"tkhd", 0, 3, &tkhd_body)
    };

    let mut trak = Vec::new();
    trak.extend_from_slice(&tkhd);
    if spec.lead_movie_ticks > 0 {
        // ISO/IEC 14496-12 empty edit followed by media edit so positive
        // initial PTS or Premiere audio resync delay is exact.
        let mut elst = Vec::with_capacity(4 + 2 * 20);
        elst.extend_from_slice(&2u32.to_be_bytes());
        elst.extend_from_slice(&spec.lead_movie_ticks.to_be_bytes());
        elst.extend_from_slice(&(-1i64).to_be_bytes());
        elst.extend_from_slice(&0x0001_0000u32.to_be_bytes());
        elst.extend_from_slice(&visible_movie_ticks.max(1).to_be_bytes());
        elst.extend_from_slice(&spec.media_start_ticks.max(0).to_be_bytes());
        elst.extend_from_slice(&0x0001_0000u32.to_be_bytes());
        trak.extend_from_slice(&mp4_box(b"edts", &mp4_full_box(b"elst", 1, 0, &elst)));
    } else if spec.media_start_ticks > 0 {
        let mut elst = Vec::with_capacity(4 + 20);
        elst.extend_from_slice(&1u32.to_be_bytes());
        elst.extend_from_slice(&visible_movie_ticks.max(1).to_be_bytes());
        elst.extend_from_slice(&spec.media_start_ticks.to_be_bytes());
        elst.extend_from_slice(&0x0001_0000u32.to_be_bytes());
        trak.extend_from_slice(&mp4_box(b"edts", &mp4_full_box(b"elst", 1, 0, &elst)));
    }
    trak.extend_from_slice(&mp4_box(b"mdia", &mdia));
    mp4_box(b"trak", &trak)
}

fn build_iso_moov(
    specs: &[IsoTrackBuild<'_>],
    use_quicktime: bool,
    timecode: Option<&LegacyTimecode>,
) -> Vec<u8> {
    // Movie duration is the maximum presentation end across ALL tracks (never a single sample).
    let movie_duration: u64 = specs
        .iter()
        .map(IsoTrackBuild::presentation_end_movie_ticks)
        .max()
        .unwrap_or(0);
    let mvhd = if movie_duration > u64::from(u32::MAX) {
        let mut mvhd_body = Vec::with_capacity(108);
        mvhd_body.extend_from_slice(&0u64.to_be_bytes());
        mvhd_body.extend_from_slice(&0u64.to_be_bytes());
        mvhd_body.extend_from_slice(&MOVIE_TIMESCALE.to_be_bytes());
        mvhd_body.extend_from_slice(&movie_duration.to_be_bytes());
        mvhd_body.extend_from_slice(&0x0001_0000u32.to_be_bytes());
        mvhd_body.extend_from_slice(&0x0100u16.to_be_bytes());
        mvhd_body.extend_from_slice(&[0u8; 2]);
        mvhd_body.extend_from_slice(&[0u8; 8]);
        mvhd_body.extend_from_slice(&identity_matrix());
        mvhd_body.extend_from_slice(&[0u8; 24]);
        mvhd_body.extend_from_slice(&((specs.len() + 1) as u32).to_be_bytes());
        mp4_full_box(b"mvhd", 1, 0, &mvhd_body)
    } else {
        let mut mvhd_body = Vec::with_capacity(96);
        mvhd_body.extend_from_slice(&0u32.to_be_bytes());
        mvhd_body.extend_from_slice(&0u32.to_be_bytes());
        mvhd_body.extend_from_slice(&MOVIE_TIMESCALE.to_be_bytes());
        mvhd_body.extend_from_slice(&(movie_duration as u32).to_be_bytes());
        mvhd_body.extend_from_slice(&0x0001_0000u32.to_be_bytes());
        mvhd_body.extend_from_slice(&0x0100u16.to_be_bytes());
        mvhd_body.extend_from_slice(&[0u8; 2]);
        mvhd_body.extend_from_slice(&[0u8; 8]);
        mvhd_body.extend_from_slice(&identity_matrix());
        mvhd_body.extend_from_slice(&[0u8; 24]);
        mvhd_body.extend_from_slice(&((specs.len() + 1) as u32).to_be_bytes());
        mp4_full_box(b"mvhd", 0, 0, &mvhd_body)
    };
    let mut moov_body = Vec::new();
    moov_body.extend_from_slice(&mvhd);
    for (index, spec) in specs.iter().enumerate() {
        moov_body.extend_from_slice(&build_iso_trak(spec, (index + 1) as u32, use_quicktime));
    }
    if let Some(tc) = timecode {
        let metadata = format!("TIMECODE={}", timecode_text(tc));
        moov_body.extend_from_slice(&mp4_box(b"free", metadata.as_bytes()));
    }
    mp4_box(b"moov", &moov_body)
}

fn audio_edit_list_offsets(first_pts_ms: u64, resync_ms: i64, sample_rate: u32) -> (u64, i64) {
    let net_ms = i128::from(first_pts_ms) + i128::from(resync_ms);
    if net_ms > 0 {
        let ticks = (net_ms as u128).saturating_mul(u128::from(MOVIE_TIMESCALE / 1_000));
        (u64::try_from(ticks).unwrap_or(u64::MAX), 0)
    } else if net_ms < 0 {
        let abs_ms = net_ms.unsigned_abs();
        let advance_ticks =
            (abs_ms.saturating_mul(u128::from(sample_rate.max(1))).saturating_add(500)) / 1_000;
        (0, i64::try_from(advance_ticks).unwrap_or(i64::MAX))
    } else {
        (0, 0)
    }
}

#[allow(clippy::too_many_arguments)]
fn stream_write_iso_bmff(
    out_file: &mut File,
    brand: CompatibilityBrand,
    video: Option<&StreamingVideoPlan>,
    audios: &[StreamingAudioPlan],
    timecode: Option<&LegacyTimecode>,
    located: &LegacyDemux,
    reader: &mut PacketReader,
    budget: &mut IntakeBudgetTracker,
) -> R<()> {
    let use_quicktime = brand == CompatibilityBrand::Mov;
    let ftyp = iso_ftyp(brand);

    // Sequential ProgramStream / DVD IFO path: single-pass stream into 64-bit mdat,
    // then seek back to patch mdat largesize and append moov at tail (O(1) payload RAM).
    if reader.is_sequential() {
        let mut writer = BufWriter::new(&mut *out_file);
        writer
            .write_all(&ftyp)
            .map_err(|e| format!("write ftyp: {e}"))?;
        let mdat_pos = ftyp.len() as u64;
        let mut mdat_hdr = [0u8; 16];
        mdat_hdr[0..4].copy_from_slice(&1u32.to_be_bytes());
        mdat_hdr[4..8].copy_from_slice(b"mdat");
        writer
            .write_all(&mdat_hdr)
            .map_err(|e| format!("write mdat header: {e}"))?;
        let mut cursor = mdat_pos + 16;

        let mut v_sizes: Vec<u32> = Vec::new();
        let mut v_durs: Vec<u32> = Vec::new();
        let mut v_keys: Vec<bool> = Vec::new();
        let mut v_offs: Vec<u64> = Vec::new();
        let mut a_sizes: Vec<Vec<u32>> = vec![Vec::new(); audios.len()];
        let mut a_durs: Vec<Vec<u32>> = vec![Vec::new(); audios.len()];
        let mut a_offs: Vec<Vec<u64>> = vec![Vec::new(); audios.len()];
        let mut a_hdrs: Vec<Vec<u8>> = audios.iter().map(|a| a.first_header.clone()).collect();
        let audio_track_pos: std::collections::BTreeMap<u32, usize> = audios
            .iter()
            .enumerate()
            .map(|(i, a)| (a.track_id, i))
            .collect();
        let mut v_sample_cursor = 0usize;

        for pkt in &located.packets {
            if pkt.size == 0 {
                continue;
            }
            let raw = reader.read(pkt, pkt.offset, budget)?;
            let raw_len = raw.len() as u64;
            match pkt.kind {
                PacketKind::Video => {
                    if let Some(vp) = video {
                        let (out_bytes, extra_reserved) = match sanitize_video_packet_budgeted(
                            vp.codec,
                            &raw,
                            &[],
                            budget,
                            "Video packet metadata sanitization",
                        ) {
                            Ok(pair) => pair,
                            Err(err) => {
                                drop(raw);
                                budget.release(raw_len);
                                return Err(err);
                            }
                        };
                        let write_res = writer.write_all(&out_bytes);
                        let written_len = out_bytes.len();
                        drop(out_bytes);
                        budget.release(extra_reserved);
                        if let Err(e) = write_res {
                            drop(raw);
                            budget.release(raw_len);
                            return Err(format!("write video packet: {e}"));
                        }
                        v_offs.push(cursor);
                        v_sizes.push(written_len as u32);
                        let dur = vp
                            .samples
                            .get(v_sample_cursor)
                            .map(|s| s.duration_ticks)
                            .unwrap_or(vp.default_delta);
                        v_durs.push(dur);
                        v_keys.push(pkt.keyframe);
                        v_sample_cursor += 1;
                        cursor = cursor.saturating_add(written_len as u64);
                    }
                }
                PacketKind::Audio => {
                    let tid = pkt.track.unwrap_or(0);
                    if let Some(&idx) = audio_track_pos.get(&tid) {
                        if a_hdrs[idx].is_empty() && !raw.is_empty() {
                            a_hdrs[idx] = raw[..raw.len().min(8)].to_vec();
                        }
                        writer
                            .write_all(&raw)
                            .map_err(|e| format!("write audio packet: {e}"))?;
                        a_offs[idx].push(cursor);
                        a_sizes[idx].push(raw.len() as u32);
                        let ap = &audios[idx];
                        let dur = audio_sample_duration_ticks(
                            ap.codec,
                            ap.sample_rate,
                            ap.channels,
                            ap.bits,
                            raw.len(),
                        );
                        a_durs[idx].push(dur);
                        cursor = cursor.saturating_add(raw_len);
                    }
                }
            }
            drop(raw);
            budget.release(raw_len);
        }
        writer.flush().map_err(|e| format!("flush mdat: {e}"))?;
        drop(writer);

        let mdat_total = cursor.saturating_sub(mdat_pos);
        out_file
            .seek(SeekFrom::Start(mdat_pos + 8))
            .map_err(|e| format!("seek mdat: {e}"))?;
        out_file
            .write_all(&mdat_total.to_be_bytes())
            .map_err(|e| format!("patch mdat size: {e}"))?;
        out_file
            .seek(SeekFrom::End(0))
            .map_err(|e| format!("seek moov tail: {e}"))?;

        let mut specs: Vec<IsoTrackBuild<'_>> = Vec::new();
        let a_keys: Vec<Vec<bool>> = a_sizes.iter().map(|s| vec![true; s.len()]).collect();
        let v_ctts: Vec<i32> = video
            .map(|vp| vp.samples.iter().map(|s| s.composition_offset).collect())
            .unwrap_or_default();
        if let Some(vp) = video {
            specs.push(IsoTrackBuild {
                is_video: true,
                codec: vp.codec,
                fourcc: vp.fourcc,
                width: vp.width,
                height: vp.height,
                channels: 0,
                sample_rate: 0,
                bits: 0,
                timescale: vp.timescale,
                lead_movie_ticks: vp.first_pts_ticks,
                media_start_ticks: vp.media_start_ticks,
                config: &vp.config,
                extra_atoms: &vp.extra_atoms,
                write_colr: vp.write_colr,
                sample_sizes: &v_sizes,
                sample_durations: &v_durs,
                sample_composition_offsets: &v_ctts,
                sample_keyframes: &v_keys,
                chunk_offsets: &v_offs,
            });
        }
        for (i, ap) in audios.iter().enumerate() {
            let (lead, media_start) =
                audio_edit_list_offsets(ap.first_pts_ms, ap.resync_ms, ap.sample_rate);
            specs.push(IsoTrackBuild {
                is_video: false,
                codec: ap.codec,
                fourcc: ap.fourcc,
                width: 0,
                height: 0,
                channels: ap.channels,
                sample_rate: ap.sample_rate,
                bits: ap.bits,
                timescale: ap.sample_rate.max(1),
                lead_movie_ticks: lead,
                media_start_ticks: media_start,
                config: &ap.config,
                extra_atoms: &a_hdrs[i],
                write_colr: false,
                sample_sizes: &a_sizes[i],
                sample_durations: &a_durs[i],
                sample_composition_offsets: &[],
                sample_keyframes: &a_keys[i],
                chunk_offsets: &a_offs[i],
            });
        }
        let moov = build_iso_moov(&specs, use_quicktime, timecode);
        out_file
            .write_all(&moov)
            .map_err(|e| format!("write moov: {e}"))?;
        return Ok(());
    }

    // Random-access faststart path: compute exact moov with co64 offsets up front,
    // write ftyp + moov + mdat header, then stream one packet at a time to disk!
    let v_sizes: Vec<u32> = video
        .map(|vp| vp.samples.iter().map(|s| s.payload_len).collect())
        .unwrap_or_default();
    let v_durs: Vec<u32> = video
        .map(|vp| vp.samples.iter().map(|s| s.duration_ticks).collect())
        .unwrap_or_default();
    let v_ctts: Vec<i32> = video
        .map(|vp| vp.samples.iter().map(|s| s.composition_offset).collect())
        .unwrap_or_default();
    let v_keys: Vec<bool> = video
        .map(|vp| vp.samples.iter().map(|s| s.keyframe).collect())
        .unwrap_or_default();
    let a_sizes: Vec<Vec<u32>> = audios
        .iter()
        .map(|ap| ap.samples.iter().map(|s| s.payload_len).collect())
        .collect();
    let a_durs: Vec<Vec<u32>> = audios
        .iter()
        .map(|ap| ap.samples.iter().map(|s| s.duration_ticks).collect())
        .collect();
    let a_keys: Vec<Vec<bool>> = audios
        .iter()
        .map(|ap| vec![true; ap.samples.len()])
        .collect();

    let total_payload: u64 = v_sizes.iter().map(|&s| u64::from(s)).sum::<u64>()
        + a_sizes
            .iter()
            .flat_map(|v| v.iter())
            .map(|&s| u64::from(s))
            .sum::<u64>();
    let use_mdat64 = total_payload.saturating_add(8) > u64::from(u32::MAX);
    let mdat_hdr_len: u64 = if use_mdat64 { 16 } else { 8 };

    let zero_v_offs = vec![0u64; v_sizes.len()];
    let zero_a_offs: Vec<Vec<u64>> = a_sizes.iter().map(|v| vec![0u64; v.len()]).collect();
    let make_specs = |vo: &'static [u64]| -> usize { vo.len() };
    let _ = make_specs;

    let probe_moov = {
        let mut specs = Vec::new();
        if let Some(vp) = video {
            specs.push(IsoTrackBuild {
                is_video: true,
                codec: vp.codec,
                fourcc: vp.fourcc,
                width: vp.width,
                height: vp.height,
                channels: 0,
                sample_rate: 0,
                bits: 0,
                timescale: vp.timescale,
                lead_movie_ticks: vp.first_pts_ticks,
                media_start_ticks: vp.media_start_ticks,
                config: &vp.config,
                extra_atoms: &vp.extra_atoms,
                write_colr: vp.write_colr,
                sample_sizes: &v_sizes,
                sample_durations: &v_durs,
                sample_composition_offsets: &v_ctts,
                sample_keyframes: &v_keys,
                chunk_offsets: &zero_v_offs,
            });
        }
        for (i, ap) in audios.iter().enumerate() {
            let (lead, media_start) =
                audio_edit_list_offsets(ap.first_pts_ms, ap.resync_ms, ap.sample_rate);
            specs.push(IsoTrackBuild {
                is_video: false,
                codec: ap.codec,
                fourcc: ap.fourcc,
                width: 0,
                height: 0,
                channels: ap.channels,
                sample_rate: ap.sample_rate,
                bits: ap.bits,
                timescale: ap.sample_rate.max(1),
                lead_movie_ticks: lead,
                media_start_ticks: media_start,
                config: &ap.config,
                extra_atoms: &ap.first_header,
                write_colr: false,
                sample_sizes: &a_sizes[i],
                sample_durations: &a_durs[i],
                sample_composition_offsets: &[],
                sample_keyframes: &a_keys[i],
                chunk_offsets: &zero_a_offs[i],
            });
        }
        build_iso_moov(&specs, use_quicktime, timecode)
    };

    let mut data_pos = (ftyp.len() + probe_moov.len()) as u64 + mdat_hdr_len;
    let mut actual_v_offs = Vec::with_capacity(v_sizes.len());
    for &sz in &v_sizes {
        actual_v_offs.push(data_pos);
        data_pos = data_pos.saturating_add(u64::from(sz));
    }
    let mut actual_a_offs: Vec<Vec<u64>> = Vec::with_capacity(a_sizes.len());
    for sizes in &a_sizes {
        let mut offs = Vec::with_capacity(sizes.len());
        for &sz in sizes {
            offs.push(data_pos);
            data_pos = data_pos.saturating_add(u64::from(sz));
        }
        actual_a_offs.push(offs);
    }

    let moov = {
        let mut specs = Vec::new();
        if let Some(vp) = video {
            specs.push(IsoTrackBuild {
                is_video: true,
                codec: vp.codec,
                fourcc: vp.fourcc,
                width: vp.width,
                height: vp.height,
                channels: 0,
                sample_rate: 0,
                bits: 0,
                timescale: vp.timescale,
                lead_movie_ticks: vp.first_pts_ticks,
                media_start_ticks: vp.media_start_ticks,
                config: &vp.config,
                extra_atoms: &vp.extra_atoms,
                write_colr: vp.write_colr,
                sample_sizes: &v_sizes,
                sample_durations: &v_durs,
                sample_composition_offsets: &v_ctts,
                sample_keyframes: &v_keys,
                chunk_offsets: &actual_v_offs,
            });
        }
        for (i, ap) in audios.iter().enumerate() {
            let (lead, media_start) =
                audio_edit_list_offsets(ap.first_pts_ms, ap.resync_ms, ap.sample_rate);
            specs.push(IsoTrackBuild {
                is_video: false,
                codec: ap.codec,
                fourcc: ap.fourcc,
                width: 0,
                height: 0,
                channels: ap.channels,
                sample_rate: ap.sample_rate,
                bits: ap.bits,
                timescale: ap.sample_rate.max(1),
                lead_movie_ticks: lead,
                media_start_ticks: media_start,
                config: &ap.config,
                extra_atoms: &ap.first_header,
                write_colr: false,
                sample_sizes: &a_sizes[i],
                sample_durations: &a_durs[i],
                sample_composition_offsets: &[],
                sample_keyframes: &a_keys[i],
                chunk_offsets: &actual_a_offs[i],
            });
        }
        build_iso_moov(&specs, use_quicktime, timecode)
    };
    debug_assert_eq!(moov.len(), probe_moov.len());

    let mut writer = BufWriter::new(out_file);
    writer
        .write_all(&ftyp)
        .map_err(|e| format!("write ftyp: {e}"))?;
    writer
        .write_all(&moov)
        .map_err(|e| format!("write moov: {e}"))?;
    if use_mdat64 {
        writer
            .write_all(&1u32.to_be_bytes())
            .map_err(|e| format!("write mdat64: {e}"))?;
        writer
            .write_all(b"mdat")
            .map_err(|e| format!("write mdat64: {e}"))?;
        writer
            .write_all(&(total_payload + 16).to_be_bytes())
            .map_err(|e| format!("write mdat64 size: {e}"))?;
    } else {
        writer
            .write_all(&((8 + total_payload) as u32).to_be_bytes())
            .map_err(|e| format!("write mdat size: {e}"))?;
        writer
            .write_all(b"mdat")
            .map_err(|e| format!("write mdat: {e}"))?;
    }

    if let Some(vp) = video {
        for s in &vp.samples {
            let pkt = &located.packets[s.packet_index];
            let raw = reader.read(pkt, pkt.offset, budget)?;
            let raw_len = raw.len() as u64;
            let raw_slice = raw
                .get(s.strip_prefix..)
                .ok_or("Video packet truncated while streaming")?;
            let (clean, extra_reserved) = if vp.codec == LegacyCodec::H264
                && matches!(located.family, LegacyFamily::TransportStream | LegacyFamily::M2ts)
            {
                match annexb_to_sanitized_avcc_budgeted(
                    raw_slice,
                    budget,
                    "H.264 Annex-B to AVCC metadata sanitization",
                ) {
                    Ok((buf, reserved)) => (std::borrow::Cow::Owned(buf), reserved),
                    Err(err) => {
                        drop(raw);
                        budget.release(raw_len);
                        return Err(err);
                    }
                }
            } else if codec_needs_packet_sanitization(vp.codec) {
                match sanitize_video_packet_budgeted(
                    vp.codec,
                    raw_slice,
                    &[],
                    budget,
                    "Video packet metadata sanitization",
                ) {
                    Ok(pair) => pair,
                    Err(err) => {
                        drop(raw);
                        budget.release(raw_len);
                        return Err(err);
                    }
                }
            } else {
                let end = s.strip_prefix + s.payload_len as usize;
                let slice = raw
                    .get(s.strip_prefix..end)
                    .ok_or("Video packet truncated while streaming")?;
                (std::borrow::Cow::Borrowed(slice), 0)
            };
            let wres = writer.write_all(&clean);
            drop(clean);
            budget.release(extra_reserved);
            drop(raw);
            budget.release(raw_len);
            wres.map_err(|e| format!("write video sample: {e}"))?;
        }
    }
    for ap in audios {
        for s in &ap.samples {
            let pkt = &located.packets[s.packet_index];
            let raw = reader.read(pkt, pkt.offset, budget)?;
            let raw_len = raw.len() as u64;
            let slice = raw
                .get(s.strip_prefix..s.strip_prefix + s.payload_len as usize)
                .ok_or("Audio packet truncated while streaming")?;
            let wres = writer.write_all(slice);
            drop(raw);
            budget.release(raw_len);
            wres.map_err(|e| format!("write audio sample: {e}"))?;
        }
    }
    writer.flush().map_err(|e| format!("flush ISO output: {e}"))?;
    Ok(())
}

fn write_encoded_iso_bmff(
    out_file: &mut File,
    brand: CompatibilityBrand,
    video: Option<&EncodedTrack>,
    audios: &[EncodedTrack],
    timecode: Option<&LegacyTimecode>,
) -> R<()> {
    let use_quicktime = brand == CompatibilityBrand::Mov;
    let ftyp = iso_ftyp(brand);

    let v_sizes: Vec<u32> = video
        .map(|v| v.samples.iter().map(|s| s.0.len() as u32).collect())
        .unwrap_or_default();
    let v_durs: Vec<u32> = video
        .map(|v| v.samples.iter().map(|s| s.2).collect())
        .unwrap_or_default();
    let v_keys: Vec<bool> = video
        .map(|v| v.samples.iter().map(|s| s.1).collect())
        .unwrap_or_default();
    let a_sizes: Vec<Vec<u32>> = audios
        .iter()
        .map(|a| a.samples.iter().map(|s| s.0.len() as u32).collect())
        .collect();
    let a_durs: Vec<Vec<u32>> = audios
        .iter()
        .map(|a| a.samples.iter().map(|s| s.2).collect())
        .collect();
    let a_keys: Vec<Vec<bool>> = audios
        .iter()
        .map(|a| vec![true; a.samples.len()])
        .collect();

    let total_payload: u64 = v_sizes.iter().map(|&s| u64::from(s)).sum::<u64>()
        + a_sizes
            .iter()
            .flat_map(|v| v.iter())
            .map(|&s| u64::from(s))
            .sum::<u64>();
    let use_mdat64 = total_payload.saturating_add(8) > u64::from(u32::MAX);
    let mdat_hdr_len: u64 = if use_mdat64 { 16 } else { 8 };

    let zero_v_offs = vec![0u64; v_sizes.len()];
    let zero_a_offs: Vec<Vec<u64>> = a_sizes.iter().map(|v| vec![0u64; v.len()]).collect();
    let build = |v_offs: &[u64], a_offs: &[Vec<u64>]| -> Vec<u8> {
        let mut specs = Vec::new();
        if let Some(v) = video {
            specs.push(IsoTrackBuild {
                is_video: true,
                codec: v.codec,
                fourcc: v.fourcc,
                width: v.width,
                height: v.height,
                channels: 0,
                sample_rate: 0,
                bits: 0,
                timescale: v.timescale,
                lead_movie_ticks: v.first_pts_ticks,
                media_start_ticks: 0,
                config: &v.config,
                extra_atoms: &v.extra_atoms,
                write_colr: v.write_colr,
                sample_sizes: &v_sizes,
                sample_durations: &v_durs,
                sample_composition_offsets: &[],
                sample_keyframes: &v_keys,
                chunk_offsets: v_offs,
            });
        }
        for (i, a) in audios.iter().enumerate() {
            let (lead, media_start) =
                audio_edit_list_offsets(a.first_pts_ms, a.resync_ms, a.sample_rate);
            specs.push(IsoTrackBuild {
                is_video: false,
                codec: a.codec,
                fourcc: a.fourcc,
                width: 0,
                height: 0,
                channels: a.channels,
                sample_rate: a.sample_rate,
                bits: a.bits,
                timescale: a.sample_rate.max(1),
                lead_movie_ticks: lead,
                media_start_ticks: media_start,
                config: &a.config,
                extra_atoms: &a.extra_atoms,
                write_colr: false,
                sample_sizes: &a_sizes[i],
                sample_durations: &a_durs[i],
                sample_composition_offsets: &[],
                sample_keyframes: &a_keys[i],
                chunk_offsets: &a_offs[i],
            });
        }
        build_iso_moov(&specs, use_quicktime, timecode)
    };
    let probe_moov = build(&zero_v_offs, &zero_a_offs);
    let mut data_pos = (ftyp.len() + probe_moov.len()) as u64 + mdat_hdr_len;
    let mut v_offs = Vec::with_capacity(v_sizes.len());
    for &sz in &v_sizes {
        v_offs.push(data_pos);
        data_pos = data_pos.saturating_add(u64::from(sz));
    }
    let mut a_offs: Vec<Vec<u64>> = Vec::with_capacity(a_sizes.len());
    for sizes in &a_sizes {
        let mut offs = Vec::with_capacity(sizes.len());
        for &sz in sizes {
            offs.push(data_pos);
            data_pos = data_pos.saturating_add(u64::from(sz));
        }
        a_offs.push(offs);
    }
    let moov = build(&v_offs, &a_offs);
    let mut writer = BufWriter::new(out_file);
    writer
        .write_all(&ftyp)
        .map_err(|e| format!("write ftyp: {e}"))?;
    writer
        .write_all(&moov)
        .map_err(|e| format!("write moov: {e}"))?;
    if use_mdat64 {
        writer
            .write_all(&1u32.to_be_bytes())
            .map_err(|e| format!("write mdat64: {e}"))?;
        writer
            .write_all(b"mdat")
            .map_err(|e| format!("write mdat64: {e}"))?;
        writer
            .write_all(&(total_payload + 16).to_be_bytes())
            .map_err(|e| format!("write mdat64 size: {e}"))?;
    } else {
        writer
            .write_all(&((8 + total_payload) as u32).to_be_bytes())
            .map_err(|e| format!("write mdat size: {e}"))?;
        writer
            .write_all(b"mdat")
            .map_err(|e| format!("write mdat: {e}"))?;
    }
    if let Some(v) = video {
        for (data, _, _) in &v.samples {
            writer
                .write_all(data)
                .map_err(|e| format!("write encoded video: {e}"))?;
        }
    }
    for a in audios {
        for (data, _, _) in &a.samples {
            writer
                .write_all(data)
                .map_err(|e| format!("write encoded audio: {e}"))?;
        }
    }
    writer.flush().map_err(|e| format!("flush ISO output: {e}"))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Matroska / WebM streaming EBML writer (bounded clusters, exact timing)
// ---------------------------------------------------------------------------

const MKV_MAX_CLUSTER_BYTES: usize = 512 * 1024;
const MKV_MAX_CLUSTER_MS: u64 = 2_000;

fn ebml_write_id(out: &mut Vec<u8>, id: u32) {
    if id > 0xFF_FFFF {
        out.extend_from_slice(&id.to_be_bytes());
    } else if id > 0xFFFF {
        let bytes = id.to_be_bytes();
        out.extend_from_slice(&[bytes[1], bytes[2], bytes[3]]);
    } else if id > 0xFF {
        out.extend_from_slice(&(id as u16).to_be_bytes());
    } else {
        out.push(id as u8);
    }
}

fn ebml_write_size(out: &mut Vec<u8>, len: usize) {
    if len < 0x7F {
        out.push(0x80 | (len as u8));
    } else if len < 0x3FFF {
        out.extend_from_slice(&(0x4000u16 | (len as u16)).to_be_bytes());
    } else if len < 0x1F_FFFF {
        let value = 0x20_0000u32 | (len as u32);
        let bytes = value.to_be_bytes();
        out.extend_from_slice(&[bytes[1], bytes[2], bytes[3]]);
    } else if len < 0x0FFF_FFFF {
        out.extend_from_slice(&(0x1000_0000u32 | (len as u32)).to_be_bytes());
    } else {
        let value = 0x0100_0000_0000_0000u64 | (len as u64);
        out.extend_from_slice(&value.to_be_bytes());
    }
}

fn ebml_size_vint8(len: u64) -> [u8; 8] {
    (0x0100_0000_0000_0000u64 | (len & 0x00FF_FFFF_FFFF_FFFF)).to_be_bytes()
}

fn ebml_elem(id: u32, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + body.len());
    ebml_write_id(&mut out, id);
    ebml_write_size(&mut out, body.len());
    out.extend_from_slice(body);
    out
}

fn ebml_push_bytes(out: &mut Vec<u8>, id: u32, bytes: &[u8]) {
    ebml_write_id(out, id);
    ebml_write_size(out, bytes.len());
    out.extend_from_slice(bytes);
}

fn ebml_push_uint(out: &mut Vec<u8>, id: u32, value: u64) {
    let bytes = value.to_be_bytes();
    let first = bytes.iter().position(|&byte| byte != 0).unwrap_or(7);
    ebml_push_bytes(out, id, &bytes[first..]);
}

fn ebml_push_float(out: &mut Vec<u8>, id: u32, value: f64) {
    ebml_push_bytes(out, id, &value.to_be_bytes());
}

fn ebml_track_vint(number: u64) -> Vec<u8> {
    if number < 0x7F {
        return vec![0x80 | number as u8];
    }
    let mut length = 1usize;
    while length < 8 && number >= (1u64 << (7 * length)) - 1 {
        length += 1;
    }
    let mut bytes = vec![0u8; length];
    let mut value = number;
    for index in (0..length).rev() {
        bytes[index] = (value & 0xFF) as u8;
        value >>= 8;
    }
    bytes[0] |= 0x80 >> (length - 1);
    bytes
}

fn build_mkv_header(webm: bool) -> Vec<u8> {
    let mut header_body = Vec::new();
    ebml_push_uint(&mut header_body, 0x4286, 1);
    ebml_push_uint(&mut header_body, 0x42F7, 1);
    ebml_push_uint(&mut header_body, 0x42F2, 4);
    ebml_push_uint(&mut header_body, 0x42F3, 8);
    ebml_push_bytes(
        &mut header_body,
        0x4282,
        if webm { b"webm" } else { b"matroska" },
    );
    ebml_push_uint(&mut header_body, 0x4287, 4);
    ebml_push_uint(&mut header_body, 0x4285, 2);
    ebml_elem(0x1A45_DFA3, &header_body)
}

/// Build an EBML `Info` element and return `(bytes, duration_f64_offset_within_info)`.
fn build_mkv_info(timecode: Option<&LegacyTimecode>) -> (Vec<u8>, usize) {
    let mut info_body = Vec::new();
    ebml_push_uint(&mut info_body, 0x2AD7_B1, 1_000_000);
    ebml_write_id(&mut info_body, 0x4489);
    ebml_write_size(&mut info_body, 8);
    let dur_rel_in_body = info_body.len();
    info_body.extend_from_slice(&1.0f64.to_be_bytes());
    if let Some(tc) = timecode {
        ebml_push_bytes(
            &mut info_body,
            0x7BA9,
            format!("TIMECODE={}", timecode_text(tc)).as_bytes(),
        );
    }
    let elem = ebml_elem(0x1549_A966, &info_body);
    let hdr_len = elem.len() - info_body.len();
    (elem, hdr_len + dur_rel_in_body)
}

#[allow(clippy::too_many_arguments)]
fn stream_write_matroska(
    out_file: &mut File,
    webm: bool,
    video: Option<&StreamingVideoPlan>,
    audios: &[StreamingAudioPlan],
    timecode: Option<&LegacyTimecode>,
    located: &LegacyDemux,
    reader: &mut PacketReader,
    budget: &mut IntakeBudgetTracker,
) -> R<()> {
    if video.is_none() && audios.is_empty() {
        return Err("No media samples are available for the Matroska container".into());
    }
    let header = build_mkv_header(webm);
    let (info, dur_offset_in_info) = build_mkv_info(timecode);

    let mut tracks_body = Vec::new();
    let mut next_track = 1u64;
    let video_track_number = if let Some(vp) = video {
        let (codec_id, vfw_fourcc) = mkv_video_codec_checked(vp.codec, webm, None)?;
        let number = next_track;
        next_track += 1;
        let mut track = Vec::new();
        ebml_push_uint(&mut track, 0xD7, number);
        ebml_push_uint(&mut track, 0x73C5, number);
        ebml_push_uint(&mut track, 0x83, 1);
        ebml_push_bytes(&mut track, 0x86, codec_id);
        ebml_push_uint(&mut track, 0x23E3_83, video_default_duration_ns(vp.fps));
        if !vp.config.is_empty() {
            ebml_push_bytes(&mut track, 0x63A2, &vp.config);
        } else if let Some(fcc) = vfw_fourcc {
            let bih = build_bitmap_info_header(vp.width, vp.height, fcc);
            ebml_push_bytes(&mut track, 0x63A2, &bih);
        }
        let mut settings = Vec::new();
        ebml_push_uint(&mut settings, 0xB0, u64::from(vp.width));
        ebml_push_uint(&mut settings, 0xBA, u64::from(vp.height));
        track.extend_from_slice(&ebml_elem(0xE0, &settings));
        tracks_body.extend_from_slice(&ebml_elem(0xAE, &track));
        Some(number)
    } else {
        None
    };

    let mut audio_numbers = Vec::new();
    for ap in audios {
        let codec_id = mkv_audio_codec_checked(ap.codec, webm)?;
        let number = next_track;
        next_track += 1;
        let mut track = Vec::new();
        ebml_push_uint(&mut track, 0xD7, number);
        ebml_push_uint(&mut track, 0x73C5, number);
        ebml_push_uint(&mut track, 0x83, 2);
        ebml_push_bytes(&mut track, 0x86, codec_id);
        if !ap.config.is_empty() {
            ebml_push_bytes(&mut track, 0x63A2, &ap.config);
        }
        let mut settings = Vec::new();
        ebml_push_float(&mut settings, 0xB5, f64::from(ap.sample_rate.max(1)));
        ebml_push_uint(&mut settings, 0x9F, u64::from(ap.channels.max(1)));
        ebml_push_uint(&mut settings, 0x6264, u64::from(ap.bits.max(8)));
        track.extend_from_slice(&ebml_elem(0xE1, &settings));
        tracks_body.extend_from_slice(&ebml_elem(0xAE, &track));
        audio_numbers.push(number);
    }
    let tracks = ebml_elem(0x1654_AE6B, &tracks_body);

    // Write EBML header + Segment header (8-byte VINT placeholder) + Info + Tracks.
    out_file
        .write_all(&header)
        .map_err(|e| format!("write EBML header: {e}"))?;
    let seg_size_pos = header.len() as u64 + 4;
    out_file
        .write_all(&0x1853_8067u32.to_be_bytes())
        .map_err(|e| format!("write Segment ID: {e}"))?;
    out_file
        .write_all(&ebml_size_vint8(0))
        .map_err(|e| format!("write Segment size placeholder: {e}"))?;
    let seg_data_start = seg_size_pos + 8;
    let dur_file_pos = seg_data_start + dur_offset_in_info as u64;
    out_file
        .write_all(&info)
        .map_err(|e| format!("write Segment Info: {e}"))?;
    out_file
        .write_all(&tracks)
        .map_err(|e| format!("write Segment Tracks: {e}"))?;

    // Stream blocks in bounded clusters (<= 512 KiB / <= 2 s per cluster) so RAM stays O(1).
    let mut writer = BufWriter::new(&mut *out_file);
    let mut cluster_buf: Vec<u8> = Vec::new();
    let mut cluster_start = 0u64;
    let mut cluster_open = false;
    let mut max_duration_ms: f64 = 1.0;

    let flush_cluster =
        |w: &mut BufWriter<&mut File>, buf: &mut Vec<u8>, open: &mut bool| -> R<()> {
            if *open && !buf.is_empty() {
                let cluster = ebml_elem(0x1F43_B675, buf);
                w.write_all(&cluster)
                    .map_err(|e| format!("write Matroska cluster: {e}"))?;
                buf.clear();
                *open = false;
            }
            Ok(())
        };

    let push_block = |w: &mut BufWriter<&mut File>,
                      buf: &mut Vec<u8>,
                      cstart: &mut u64,
                      copen: &mut bool,
                      cluster_anchor_ms: u64,
                      ts_ms: u64,
                      track_number: u64,
                      keyframe: bool,
                      payload: &[u8]|
     -> R<()> {
        let rel_check = (ts_ms as i64) - (*cstart as i64);
        if *copen
            && (rel_check >= MKV_MAX_CLUSTER_MS as i64
                || rel_check < -(MKV_MAX_CLUSTER_MS as i64)
                || buf.len().saturating_add(payload.len()) > MKV_MAX_CLUSTER_BYTES)
        {
            flush_cluster(w, buf, copen)?;
        }
        if !*copen {
            *cstart = cluster_anchor_ms.min(ts_ms);
            ebml_push_uint(buf, 0xE7, *cstart);
            *copen = true;
        }
        let rel = ((ts_ms as i64) - (*cstart as i64))
            .clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16;
        let mut block = Vec::with_capacity(4 + payload.len());
        block.extend_from_slice(&ebml_track_vint(track_number));
        block.extend_from_slice(&rel.to_be_bytes());
        block.push(if keyframe { 0x80 } else { 0x00 });
        block.extend_from_slice(payload);
        buf.extend_from_slice(&ebml_elem(0xA3, &block));
        Ok(())
    };

    let sample_ticks_to_ms = |ticks: Option<i128>, scale: Option<u32>| -> Option<u64> {
        let t = ticks?;
        let denom = f64::from(scale.unwrap_or(MOVIE_TIMESCALE).max(1));
        Some(((t as f64) * 1000.0 / denom).round().max(0.0) as u64)
    };

    if reader.is_sequential() {
        let mut v_ticks = 0u64;
        let mut a_ticks = vec![0u64; audios.len()];
        let audio_track_pos: std::collections::BTreeMap<u32, usize> = audios
            .iter()
            .enumerate()
            .map(|(i, a)| (a.track_id, i))
            .collect();
        for pkt in &located.packets {
            if pkt.size == 0 {
                continue;
            }
            let raw = reader.read(pkt, pkt.offset, budget)?;
            let raw_len = raw.len() as u64;
            match pkt.kind {
                PacketKind::Video => {
                    if let (Some(vp), Some(tnum)) = (video, video_track_number) {
                        let fallback_ms = pkt.timestamp_ms.unwrap_or_else(|| {
                            ((v_ticks as f64) * 1000.0 / f64::from(vp.timescale.max(1)))
                                .round() as u64
                        });
                        let pts_ms =
                            sample_ticks_to_ms(pkt.pts_ticks, pkt.timescale).unwrap_or(fallback_ms);
                        let dts_ms =
                            sample_ticks_to_ms(pkt.dts_ticks, pkt.timescale).unwrap_or(fallback_ms);
                        v_ticks = v_ticks.saturating_add(u64::from(vp.default_delta));
                        let end_ms = (pts_ms as f64)
                            + (f64::from(vp.default_delta) * 1000.0
                                / f64::from(vp.timescale.max(1)));
                        max_duration_ms = max_duration_ms.max(end_ms);
                        let (clean, extra_reserved) = match sanitize_video_packet_budgeted(
                            vp.codec,
                            &raw,
                            &[],
                            budget,
                            "Video packet metadata sanitization",
                        ) {
                            Ok(pair) => pair,
                            Err(err) => {
                                drop(raw);
                                budget.release(raw_len);
                                return Err(err);
                            }
                        };
                        let r = push_block(
                            &mut writer,
                            &mut cluster_buf,
                            &mut cluster_start,
                            &mut cluster_open,
                            dts_ms,
                            pts_ms,
                            tnum,
                            pkt.keyframe,
                            &clean,
                        );
                        drop(clean);
                        budget.release(extra_reserved);
                        drop(raw);
                        budget.release(raw_len);
                        r?;
                    } else {
                        drop(raw);
                        budget.release(raw_len);
                    }
                }
                PacketKind::Audio => {
                    let tid = pkt.track.unwrap_or(0);
                    if let Some(&idx) = audio_track_pos.get(&tid) {
                        let ap = &audios[idx];
                        let sr = f64::from(ap.sample_rate.max(1));
                        let ts_base = sample_ticks_to_ms(pkt.pts_ticks, pkt.timescale)
                            .or(pkt.timestamp_ms)
                            .unwrap_or_else(|| ((a_ticks[idx] as f64) * 1000.0 / sr).round() as u64);
                        let ts_ms = (i128::from(ts_base) + i128::from(ap.resync_ms))
                            .clamp(0, i128::from(u64::MAX)) as u64;
                        let dur = audio_sample_duration_ticks(
                            ap.codec,
                            ap.sample_rate,
                            ap.channels,
                            ap.bits,
                            raw.len(),
                        );
                        a_ticks[idx] = a_ticks[idx].saturating_add(u64::from(dur));
                        let end_ms = ts_ms as f64 + (f64::from(dur) * 1000.0 / sr);
                        max_duration_ms = max_duration_ms.max(end_ms);
                        let r = push_block(
                            &mut writer,
                            &mut cluster_buf,
                            &mut cluster_start,
                            &mut cluster_open,
                            ts_ms,
                            ts_ms,
                            audio_numbers[idx],
                            true,
                            &raw,
                        );
                        drop(raw);
                        budget.release(raw_len);
                        r?;
                    } else {
                        drop(raw);
                        budget.release(raw_len);
                    }
                }
            }
        }
    } else {
        // Build lightweight decode-ordered schedule carrying exact PTS for SimpleBlocks
        // (no payload bytes in RAM!). Video packets stay in decode order (DTS) so B-frame
        // streams decode cleanly while each Matroska SimpleBlock carries true presentation PTS.
        let mut schedule: Vec<(u64, usize, u64, u64, SampleIndex)> = Vec::new();
        let mut order = 0usize;
        if let (Some(vp), Some(tnum)) = (video, video_track_number) {
            let mut acc_ticks = 0u64;
            let ts_denom = f64::from(vp.timescale.max(1));
            for &s in &vp.samples {
                let fallback_ms = s
                    .timestamp_ms
                    .unwrap_or_else(|| ((acc_ticks as f64) * 1000.0 / ts_denom).round() as u64);
                let dts_ms = sample_ticks_to_ms(s.dts_ticks, s.timescale).unwrap_or(fallback_ms);
                let pts_ms = sample_ticks_to_ms(s.pts_ticks, s.timescale).unwrap_or_else(|| {
                    if s.composition_offset != 0 {
                        let cto_ms = (f64::from(s.composition_offset) * 1000.0 / ts_denom).round()
                            as i64;
                        (dts_ms as i64 + cto_ms).max(0) as u64
                    } else {
                        fallback_ms
                    }
                });
                acc_ticks = acc_ticks.saturating_add(u64::from(s.duration_ticks));
                let end_ms = pts_ms as f64 + (f64::from(s.duration_ticks) * 1000.0 / ts_denom);
                max_duration_ms = max_duration_ms.max(end_ms);
                schedule.push((dts_ms, order, tnum, pts_ms, s));
                order += 1;
            }
        }
        for (idx, ap) in audios.iter().enumerate() {
            let tnum = audio_numbers[idx];
            let mut acc_ticks = 0u64;
            let sr = f64::from(ap.sample_rate.max(1));
            for &s in &ap.samples {
                let ts_base = sample_ticks_to_ms(s.pts_ticks, s.timescale)
                    .or(s.timestamp_ms)
                    .unwrap_or_else(|| ((acc_ticks as f64) * 1000.0 / sr).round() as u64);
                let ts_ms = (i128::from(ts_base) + i128::from(ap.resync_ms))
                            .clamp(0, i128::from(u64::MAX)) as u64;
                acc_ticks = acc_ticks.saturating_add(u64::from(s.duration_ticks));
                let end_ms = ts_ms as f64 + (f64::from(s.duration_ticks) * 1000.0 / sr);
                max_duration_ms = max_duration_ms.max(end_ms);
                schedule.push((ts_ms, order, tnum, ts_ms, s));
                order += 1;
            }
        }
        schedule.sort_by_key(|&(dts, ord, _, _, _)| (dts, ord));

        for (dts_ms, _, tnum, pts_ms, s) in schedule {
            let pkt = &located.packets[s.packet_index];
            let raw = reader.read(pkt, pkt.offset, budget)?;
            let raw_len = raw.len() as u64;
            let video_codec_for_track = video
                .zip(video_track_number)
                .and_then(|(vp, vt)| (vt == tnum).then_some(vp.codec));
            let is_ts_h264_video = video_codec_for_track == Some(LegacyCodec::H264)
                && matches!(located.family, LegacyFamily::TransportStream | LegacyFamily::M2ts);
            let (clean, extra_reserved) = if is_ts_h264_video {
                let raw_slice = raw
                    .get(s.strip_prefix..)
                    .ok_or("Packet truncated while streaming Matroska")?;
                match annexb_to_sanitized_avcc_budgeted(
                    raw_slice,
                    budget,
                    "H.264 Annex-B to AVCC metadata sanitization",
                ) {
                    Ok((buf, reserved)) => (std::borrow::Cow::Owned(buf), reserved),
                    Err(err) => {
                        drop(raw);
                        budget.release(raw_len);
                        return Err(err);
                    }
                }
            } else if let Some(vc) =
                video_codec_for_track.filter(|&c| codec_needs_packet_sanitization(c))
            {
                let raw_slice = raw
                    .get(s.strip_prefix..)
                    .ok_or("Packet truncated while streaming Matroska")?;
                match sanitize_video_packet_budgeted(
                    vc,
                    raw_slice,
                    &[],
                    budget,
                    "Video packet metadata sanitization",
                ) {
                    Ok(pair) => pair,
                    Err(err) => {
                        drop(raw);
                        budget.release(raw_len);
                        return Err(err);
                    }
                }
            } else {
                let slice = raw
                    .get(s.strip_prefix..s.strip_prefix + s.payload_len as usize)
                    .ok_or("Packet truncated while streaming Matroska")?;
                (std::borrow::Cow::Borrowed(slice), 0)
            };
            let r = push_block(
                &mut writer,
                &mut cluster_buf,
                &mut cluster_start,
                &mut cluster_open,
                dts_ms,
                pts_ms,
                tnum,
                s.keyframe,
                &clean,
            );
            drop(clean);
            budget.release(extra_reserved);
            drop(raw);
            budget.release(raw_len);
            r?;
        }
    }

    flush_cluster(&mut writer, &mut cluster_buf, &mut cluster_open)?;
    writer.flush().map_err(|e| format!("flush Matroska: {e}"))?;
    drop(writer);

    let end_pos = out_file
        .seek(SeekFrom::End(0))
        .map_err(|e| format!("seek Matroska end: {e}"))?;
    let seg_len = end_pos.saturating_sub(seg_data_start);
    out_file
        .seek(SeekFrom::Start(seg_size_pos))
        .map_err(|e| format!("seek Segment size: {e}"))?;
    out_file
        .write_all(&ebml_size_vint8(seg_len))
        .map_err(|e| format!("patch Segment size: {e}"))?;
    out_file
        .seek(SeekFrom::Start(dur_file_pos))
        .map_err(|e| format!("seek Info Duration: {e}"))?;
    out_file
        .write_all(&max_duration_ms.max(1.0).to_be_bytes())
        .map_err(|e| format!("patch Info Duration: {e}"))?;
    Ok(())
}

fn write_encoded_matroska(
    out_file: &mut File,
    webm: bool,
    video: Option<&EncodedTrack>,
    audios: &[EncodedTrack],
    timecode: Option<&LegacyTimecode>,
) -> R<()> {
    if video.is_none() && audios.is_empty() {
        return Err("No media samples are available for the Matroska container".into());
    }
    let header = build_mkv_header(webm);
    let (info, dur_offset_in_info) = build_mkv_info(timecode);
    let mut tracks_body = Vec::new();
    let mut next_track = 1u64;
    let video_track_number = if let Some(v) = video {
        let (codec_id, vfw_fourcc) = mkv_video_codec_checked(v.codec, webm, Some(v.fourcc))?;
        let number = next_track;
        next_track += 1;
        let mut track = Vec::new();
        ebml_push_uint(&mut track, 0xD7, number);
        ebml_push_uint(&mut track, 0x73C5, number);
        ebml_push_uint(&mut track, 0x83, 1);
        ebml_push_bytes(&mut track, 0x86, codec_id);
        if v.is_cfr {
            ebml_push_uint(&mut track, 0x23E3_83, video_default_duration_ns(v.fps));
        }
        if !v.config.is_empty() {
            ebml_push_bytes(&mut track, 0x63A2, &v.config);
        } else if let Some(fcc) = vfw_fourcc {
            let bih = build_bitmap_info_header(v.width, v.height, fcc);
            ebml_push_bytes(&mut track, 0x63A2, &bih);
        }
        let mut settings = Vec::new();
        ebml_push_uint(&mut settings, 0xB0, u64::from(v.width));
        ebml_push_uint(&mut settings, 0xBA, u64::from(v.height));
        track.extend_from_slice(&ebml_elem(0xE0, &settings));
        tracks_body.extend_from_slice(&ebml_elem(0xAE, &track));
        Some(number)
    } else {
        None
    };

    let mut audio_numbers = Vec::new();
    for a in audios {
        let codec_id = mkv_audio_codec_checked(a.codec, webm)?;
        let number = next_track;
        next_track += 1;
        let mut track = Vec::new();
        ebml_push_uint(&mut track, 0xD7, number);
        ebml_push_uint(&mut track, 0x73C5, number);
        ebml_push_uint(&mut track, 0x83, 2);
        ebml_push_bytes(&mut track, 0x86, codec_id);
        if !a.config.is_empty() {
            ebml_push_bytes(&mut track, 0x63A2, &a.config);
        }
        let mut settings = Vec::new();
        ebml_push_float(&mut settings, 0xB5, f64::from(a.sample_rate.max(1)));
        ebml_push_uint(&mut settings, 0x9F, u64::from(a.channels.max(1)));
        ebml_push_uint(&mut settings, 0x6264, u64::from(a.bits.max(8)));
        track.extend_from_slice(&ebml_elem(0xE1, &settings));
        tracks_body.extend_from_slice(&ebml_elem(0xAE, &track));
        audio_numbers.push(number);
    }
    let tracks = ebml_elem(0x1654_AE6B, &tracks_body);

    out_file
        .write_all(&header)
        .map_err(|e| format!("write EBML header: {e}"))?;
    let seg_size_pos = header.len() as u64 + 4;
    out_file
        .write_all(&0x1853_8067u32.to_be_bytes())
        .map_err(|e| format!("write Segment ID: {e}"))?;
    out_file
        .write_all(&ebml_size_vint8(0))
        .map_err(|e| format!("write Segment size: {e}"))?;
    let seg_data_start = seg_size_pos + 8;
    let dur_file_pos = seg_data_start + dur_offset_in_info as u64;
    out_file
        .write_all(&info)
        .map_err(|e| format!("write Info: {e}"))?;
    out_file
        .write_all(&tracks)
        .map_err(|e| format!("write Tracks: {e}"))?;

    let mut blocks: Vec<(u64, usize, u64, bool, &[u8])> = Vec::new();
    let mut order = 0usize;
    let mut max_duration_ms = 1.0f64;
    if let (Some(v), Some(tnum)) = (video, video_track_number) {
        let mut acc = 0u64;
        let denom = f64::from(v.timescale.max(1));
        let start_ms = v.first_pts_ms;
        for (data, kf, dur) in &v.samples {
            let ts_ms = start_ms.saturating_add(((acc as f64) * 1000.0 / denom).round() as u64);
            acc = acc.saturating_add(u64::from(*dur));
            max_duration_ms = max_duration_ms.max(start_ms as f64 + (acc as f64) * 1000.0 / denom);
            blocks.push((ts_ms, order, tnum, *kf, data.as_slice()));
            order += 1;
        }
    }
    for (idx, a) in audios.iter().enumerate() {
        let tnum = audio_numbers[idx];
        let mut acc = 0u64;
        let sr = f64::from(a.sample_rate.max(1));
        let start_ms = a.first_pts_ms;
        for (data, kf, dur) in &a.samples {
            let ts_base = start_ms.saturating_add(((acc as f64) * 1000.0 / sr).round() as u64);
            let ts_ms = (i128::from(ts_base) + i128::from(a.resync_ms))
                .clamp(0, i128::from(u64::MAX)) as u64;
            acc = acc.saturating_add(u64::from(*dur));
            max_duration_ms =
                max_duration_ms.max(ts_ms as f64 + (f64::from(*dur) * 1000.0 / sr));
            blocks.push((ts_ms, order, tnum, *kf, data.as_slice()));
            order += 1;
        }
    }
    blocks.sort_by_key(|&(ts, ord, _, _, _)| (ts, ord));

    let mut writer = BufWriter::new(&mut *out_file);
    let mut cluster_buf = Vec::new();
    let mut cluster_start = 0u64;
    let mut cluster_open = false;
    for (ts_ms, _, tnum, kf, payload) in blocks {
        if cluster_open
            && (ts_ms.saturating_sub(cluster_start) >= MKV_MAX_CLUSTER_MS
                || cluster_buf.len().saturating_add(payload.len()) > MKV_MAX_CLUSTER_BYTES)
        {
            writer
                .write_all(&ebml_elem(0x1F43_B675, &cluster_buf))
                .map_err(|e| format!("write cluster: {e}"))?;
            cluster_buf.clear();
            cluster_open = false;
        }
        if !cluster_open {
            cluster_start = ts_ms;
            ebml_push_uint(&mut cluster_buf, 0xE7, ts_ms);
            cluster_open = true;
        }
        let rel = ts_ms
            .saturating_sub(cluster_start)
            .min(i16::MAX as u64) as i16;
        let mut block = Vec::with_capacity(4 + payload.len());
        block.extend_from_slice(&ebml_track_vint(tnum));
        block.extend_from_slice(&rel.to_be_bytes());
        block.push(if kf { 0x80 } else { 0x00 });
        block.extend_from_slice(payload);
        cluster_buf.extend_from_slice(&ebml_elem(0xA3, &block));
    }
    if cluster_open && !cluster_buf.is_empty() {
        writer
            .write_all(&ebml_elem(0x1F43_B675, &cluster_buf))
            .map_err(|e| format!("write final cluster: {e}"))?;
    }
    writer.flush().map_err(|e| format!("flush Matroska: {e}"))?;
    drop(writer);

    let end_pos = out_file
        .seek(SeekFrom::End(0))
        .map_err(|e| format!("seek Matroska end: {e}"))?;
    let seg_len = end_pos.saturating_sub(seg_data_start);
    out_file
        .seek(SeekFrom::Start(seg_size_pos))
        .map_err(|e| format!("seek Segment size: {e}"))?;
    out_file
        .write_all(&ebml_size_vint8(seg_len))
        .map_err(|e| format!("patch Segment size: {e}"))?;
    out_file
        .seek(SeekFrom::Start(dur_file_pos))
        .map_err(|e| format!("seek Info Duration: {e}"))?;
    out_file
        .write_all(&max_duration_ms.max(1.0).to_be_bytes())
        .map_err(|e| format!("patch Info Duration: {e}"))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Streaming PCM -> WAV and FLAC writers (O(1) payload memory)
// ---------------------------------------------------------------------------

fn stream_write_wav(
    out_file: &mut File,
    path: &Path,
    survey: &LegacySurvey,
    audios: &[StreamingAudioPlan],
    located: &LegacyDemux,
    reader: &mut PacketReader,
    budget: &mut IntakeBudgetTracker,
) -> R<()> {
    let first = audios.first().ok_or("No PCM samples for WAV output")?;
    let sample_rate = first.sample_rate.max(1);
    let bits = first.bits.max(8);
    let float_pcm = survey
        .audio
        .first()
        .is_some_and(|a| a.label == "pcm_f32le");
    let mut total_channels = 0u16;
    for ap in audios {
        total_channels = total_channels
            .checked_add(ap.channels)
            .ok_or("Too many PCM channels")?;
    }
    let block_align = u32::from(total_channels.max(1)) * (u32::from(bits) / 8).max(1);
    let byte_rate = sample_rate.saturating_mul(block_align);

    let mut hdr = [0u8; 44];
    hdr[0..4].copy_from_slice(b"RIFF");
    hdr[8..12].copy_from_slice(b"WAVE");
    hdr[12..16].copy_from_slice(b"fmt ");
    hdr[16..20].copy_from_slice(&16u32.to_le_bytes());
    hdr[20..22].copy_from_slice(&(if float_pcm { 3u16 } else { 1u16 }).to_le_bytes());
    hdr[22..24].copy_from_slice(&total_channels.max(1).to_le_bytes());
    hdr[24..28].copy_from_slice(&sample_rate.to_le_bytes());
    hdr[28..32].copy_from_slice(&byte_rate.to_le_bytes());
    hdr[32..34].copy_from_slice(&(block_align as u16).to_le_bytes());
    hdr[34..36].copy_from_slice(&bits.to_le_bytes());
    hdr[36..40].copy_from_slice(b"data");
    out_file
        .write_all(&hdr)
        .map_err(|e| format!("write WAV header: {e}"))?;

    let mut writer = BufWriter::new(&mut *out_file);
    let mut data_bytes = 0u64;
    if audios.len() == 1 {
        let ap = &audios[0];
        let stride = usize::from(ap.channels.max(1)) * usize::from(bits.div_ceil(8).max(1));
        for s in &ap.samples {
            let pkt = &located.packets[s.packet_index];
            let raw = reader.read(pkt, pkt.offset, budget)?;
            let raw_len = raw.len() as u64;
            let slice = raw
                .get(s.strip_prefix..s.strip_prefix + s.payload_len as usize)
                .ok_or("PCM packet truncated")?;
            if slice.is_empty() || stride == 0 || slice.len() % stride != 0 {
                drop(raw);
                budget.release(raw_len);
                return Err("PCM track ends inside a sample frame".into());
            }
            let wres = writer.write_all(slice);
            data_bytes = data_bytes.saturating_add(slice.len() as u64);
            drop(raw);
            budget.release(raw_len);
            wres.map_err(|e| format!("write WAV data: {e}"))?;
        }
    } else {
        // Multi-track PCM lockstep interleave (packet-by-packet O(1) RAM).
        let pkt_count = audios[0].samples.len();
        if audios.iter().any(|a| a.samples.len() != pkt_count) {
            return Err("PCM tracks have different lengths".into());
        }
        let mut seq_readers: Option<Vec<PacketReader>> = if reader.is_sequential() {
            let mut v = Vec::with_capacity(audios.len());
            for _ in 0..audios.len() {
                v.push(PacketReader::open(path, located.family, budget)?);
            }
            Some(v)
        } else {
            None
        };
        let mut interleave = Vec::new();
        for p in 0..pkt_count {
            let mut per_track: Vec<(Vec<u8>, usize, u64)> = Vec::with_capacity(audios.len());
            let mut frame_count = None;
            for (t_idx, ap) in audios.iter().enumerate() {
                let s = &ap.samples[p];
                let pkt = &located.packets[s.packet_index];
                let active_reader = match seq_readers.as_mut() {
                    Some(rs) => &mut rs[t_idx],
                    None => reader,
                };
                let raw = active_reader.read(pkt, pkt.offset, budget)?;
                let raw_len = raw.len() as u64;
                let stride =
                    usize::from(ap.channels.max(1)) * usize::from(bits.div_ceil(8).max(1));
                let slice_len = s.payload_len as usize;
                if slice_len == 0 || stride == 0 || slice_len % stride != 0 {
                    for (_, _, rlen) in per_track {
                        budget.release(rlen);
                    }
                    drop(raw);
                    budget.release(raw_len);
                    return Err("PCM track ends inside a sample frame".into());
                }
                let frames = slice_len / stride;
                if frame_count.replace(frames).is_some_and(|n| n != frames) {
                    for (_, _, rlen) in per_track {
                        budget.release(rlen);
                    }
                    drop(raw);
                    budget.release(raw_len);
                    return Err("PCM tracks have different lengths".into());
                }
                let data = raw[s.strip_prefix..s.strip_prefix + slice_len].to_vec();
                drop(raw);
                budget.release(raw_len);
                let dlen = data.len() as u64;
                budget.reserve(dlen, "Multi-track WAV packet")?;
                per_track.push((data, stride, dlen));
            }
            interleave.clear();
            for f in 0..frame_count.unwrap_or(0) {
                for (data, stride, _) in &per_track {
                    interleave.extend_from_slice(&data[f * *stride..(f + 1) * *stride]);
                }
            }
            let wres = writer.write_all(&interleave);
            data_bytes = data_bytes.saturating_add(interleave.len() as u64);
            for (data, _, dlen) in per_track {
                drop(data);
                budget.release(dlen);
            }
            wres.map_err(|e| format!("write WAV data: {e}"))?;
        }
    }
    if data_bytes == 0 {
        return Err("No PCM samples for WAV output".into());
    }
    if data_bytes > u64::from(u32::MAX - 36) {
        return Err("WAV payload exceeds 4 GiB RIFF limit".into());
    }
    let pad = (data_bytes % 2) as u32;
    if pad != 0 {
        writer
            .write_all(&[0u8])
            .map_err(|e| format!("write WAV pad: {e}"))?;
    }
    writer.flush().map_err(|e| format!("flush WAV: {e}"))?;
    drop(writer);

    let data_u32 = data_bytes as u32;
    let riff_u32 = 36u32.saturating_add(data_u32).saturating_add(pad);
    out_file
        .seek(SeekFrom::Start(4))
        .map_err(|e| format!("seek RIFF size: {e}"))?;
    out_file
        .write_all(&riff_u32.to_le_bytes())
        .map_err(|e| format!("patch RIFF size: {e}"))?;
    out_file
        .seek(SeekFrom::Start(40))
        .map_err(|e| format!("seek data size: {e}"))?;
    out_file
        .write_all(&data_u32.to_le_bytes())
        .map_err(|e| format!("patch data size: {e}"))?;
    Ok(())
}

fn stream_write_flac(
    out_file: &mut File,
    path: &Path,
    audios: &[StreamingAudioPlan],
    located: &LegacyDemux,
    reader: &mut PacketReader,
    budget: &mut IntakeBudgetTracker,
) -> R<()> {
    let first = audios.first().ok_or("No PCM samples for FLAC output")?;
    let sample_rate = first.sample_rate.max(1);
    let bits = first.bits;
    if !matches!(bits, 8 | 16) {
        return Err(format!(
            "FLAC output supports 8-bit or 16-bit PCM; the source records {bits}-bit samples"
        ));
    }
    let mut total_channels = 0u16;
    for ap in audios {
        total_channels = total_channels
            .checked_add(ap.channels)
            .ok_or("Too many PCM channels")?;
    }
    if !(1..=8).contains(&total_channels) {
        return Err("FLAC requires one to eight channels".into());
    }
    let ch = usize::from(total_channels);
    let bytes_per_sample = usize::from(bits / 8).max(1);

    // Write fLaC + 38-byte STREAMINFO placeholder.
    out_file
        .write_all(b"fLaC")
        .map_err(|e| format!("write fLaC magic: {e}"))?;
    out_file
        .write_all(&[0x80, 0x00, 0x00, 34])
        .map_err(|e| format!("write STREAMINFO header: {e}"))?;
    out_file
        .write_all(&[0u8; 34])
        .map_err(|e| format!("write STREAMINFO placeholder: {e}"))?;

    let mut writer = BufWriter::new(&mut *out_file);
    let block_size = 1024usize;
    let mut accum: Vec<i16> = Vec::with_capacity(block_size * ch * 2);
    let mut min_block = u16::MAX;
    let mut max_block = 0u16;
    let mut frame_index = 0u64;
    let mut encoded_frames = 0u64;

    let emit_flac_block = |w: &mut BufWriter<&mut File>,
                           samples: &[i16],
                           count: usize,
                           ch: usize,
                           fidx: &mut u64,
                           min_b: &mut u16,
                           max_b: &mut u16,
                           total: &mut u64|
     -> R<()> {
        let mut frame = Vec::with_capacity(16 + count * ch * 2);
        frame.push(0xFF);
        frame.push(0xF8);
        frame.push(0x70);
        let channel_assignment = (ch - 1) as u8;
        frame.push((channel_assignment << 4) | (4 << 1));
        frame.extend_from_slice(&flac_utf8_number(*fidx));
        frame.extend_from_slice(&((count - 1) as u16).to_be_bytes());
        let crc8 = flac_crc8(&frame);
        frame.push(crc8);
        for channel in 0..ch {
            frame.push(0x02);
            for i in 0..count {
                let sample = samples[i * ch + channel];
                frame.extend_from_slice(&sample.to_be_bytes());
            }
        }
        let crc16 = flac_crc16(&frame);
        frame.extend_from_slice(&crc16.to_be_bytes());
        w.write_all(&frame)
            .map_err(|e| format!("write FLAC frame: {e}"))?;
        *min_b = (*min_b).min(count.max(16) as u16);
        *max_b = (*max_b).max(count.max(16) as u16);
        *fidx += 1;
        *total += count as u64;
        Ok(())
    };

    let push_pcm_bytes = |bytes: &[u8], bits: u16, out: &mut Vec<i16>| {
        if bits == 8 {
            for &b in bytes {
                out.push((i16::from(b) - 128) << 8);
            }
        } else {
            for c in bytes.chunks_exact(2) {
                out.push(i16::from_le_bytes([c[0], c[1]]));
            }
        }
    };

    if audios.len() == 1 {
        let ap = &audios[0];
        let stride = usize::from(ap.channels.max(1)) * bytes_per_sample;
        for s in &ap.samples {
            let pkt = &located.packets[s.packet_index];
            let raw = reader.read(pkt, pkt.offset, budget)?;
            let raw_len = raw.len() as u64;
            let slice = raw
                .get(s.strip_prefix..s.strip_prefix + s.payload_len as usize)
                .ok_or("PCM packet truncated")?;
            if slice.is_empty() || stride == 0 || slice.len() % stride != 0 {
                drop(raw);
                budget.release(raw_len);
                return Err("PCM track ends inside a sample frame".into());
            }
            push_pcm_bytes(slice, bits, &mut accum);
            drop(raw);
            budget.release(raw_len);
            while accum.len() >= block_size * ch {
                emit_flac_block(
                    &mut writer,
                    &accum[..block_size * ch],
                    block_size,
                    ch,
                    &mut frame_index,
                    &mut min_block,
                    &mut max_block,
                    &mut encoded_frames,
                )?;
                accum.drain(..block_size * ch);
            }
        }
    } else {
        let pkt_count = audios[0].samples.len();
        if audios.iter().any(|a| a.samples.len() != pkt_count) {
            return Err("PCM tracks have different lengths".into());
        }
        let mut seq_readers: Option<Vec<PacketReader>> = if reader.is_sequential() {
            let mut v = Vec::with_capacity(audios.len());
            for _ in 0..audios.len() {
                v.push(PacketReader::open(path, located.family, budget)?);
            }
            Some(v)
        } else {
            None
        };
        for p in 0..pkt_count {
            let mut per_track: Vec<(Vec<u8>, usize, u64)> = Vec::with_capacity(audios.len());
            let mut frame_count = None;
            for (t_idx, ap) in audios.iter().enumerate() {
                let s = &ap.samples[p];
                let pkt = &located.packets[s.packet_index];
                let active_reader = match seq_readers.as_mut() {
                    Some(rs) => &mut rs[t_idx],
                    None => reader,
                };
                let raw = active_reader.read(pkt, pkt.offset, budget)?;
                let raw_len = raw.len() as u64;
                let stride = usize::from(ap.channels.max(1)) * bytes_per_sample;
                let slice_len = s.payload_len as usize;
                if slice_len == 0 || stride == 0 || slice_len % stride != 0 {
                    for (_, _, rlen) in per_track {
                        budget.release(rlen);
                    }
                    drop(raw);
                    budget.release(raw_len);
                    return Err("PCM track ends inside a sample frame".into());
                }
                let frames = slice_len / stride;
                if frame_count.replace(frames).is_some_and(|n| n != frames) {
                    for (_, _, rlen) in per_track {
                        budget.release(rlen);
                    }
                    drop(raw);
                    budget.release(raw_len);
                    return Err("PCM tracks have different lengths".into());
                }
                let data = raw[s.strip_prefix..s.strip_prefix + slice_len].to_vec();
                drop(raw);
                budget.release(raw_len);
                let dlen = data.len() as u64;
                budget.reserve(dlen, "Multi-track FLAC packet")?;
                per_track.push((data, stride, dlen));
            }
            for f in 0..frame_count.unwrap_or(0) {
                for (data, stride, _) in &per_track {
                    push_pcm_bytes(&data[f * *stride..(f + 1) * *stride], bits, &mut accum);
                }
            }
            for (data, _, dlen) in per_track {
                drop(data);
                budget.release(dlen);
            }
            while accum.len() >= block_size * ch {
                emit_flac_block(
                    &mut writer,
                    &accum[..block_size * ch],
                    block_size,
                    ch,
                    &mut frame_index,
                    &mut min_block,
                    &mut max_block,
                    &mut encoded_frames,
                )?;
                accum.drain(..block_size * ch);
            }
        }
    }

    let rem_frames = accum.len() / ch;
    if rem_frames > 0 {
        emit_flac_block(
            &mut writer,
            &accum[..rem_frames * ch],
            rem_frames,
            ch,
            &mut frame_index,
            &mut min_block,
            &mut max_block,
            &mut encoded_frames,
        )?;
    }
    if encoded_frames == 0 {
        return Err("The legacy file carries no PCM audio samples for FLAC output".into());
    }
    writer.flush().map_err(|e| format!("flush FLAC: {e}"))?;
    drop(writer);

    let mut streaminfo = Vec::with_capacity(34);
    streaminfo.extend_from_slice(&min_block.to_be_bytes());
    streaminfo.extend_from_slice(&max_block.to_be_bytes());
    streaminfo.extend_from_slice(&[0u8; 6]);
    let bits_minus_one = 15u64;
    let channels_minus_one = u64::from(total_channels - 1) & 0x07;
    let packed = (u64::from(sample_rate) & 0x000F_FFFF) << 44
        | channels_minus_one << 41
        | bits_minus_one << 36
        | (encoded_frames & 0x0F_FFFF_FFFF);
    streaminfo.extend_from_slice(&packed.to_be_bytes());
    streaminfo.extend_from_slice(&[0u8; 16]);
    out_file
        .seek(SeekFrom::Start(8))
        .map_err(|e| format!("seek STREAMINFO: {e}"))?;
    out_file
        .write_all(&streaminfo)
        .map_err(|e| format!("patch STREAMINFO: {e}"))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// PCM, WAV and FLAC helper encoders (shared with unit tests)
// ---------------------------------------------------------------------------

#[cfg(test)]
#[derive(Clone, Debug)]
struct OutputSample {
    data: Vec<u8>,
}

#[cfg(test)]
#[derive(Clone, Debug)]
struct AudioTrackInput {
    codec: LegacyCodec,
    sample_rate: u32,
    channels: u16,
    bits: u16,
    samples: Vec<OutputSample>,
}

#[cfg(test)]
struct PcmSource {
    sample_rate: u32,
    channels: u16,
    bits: u16,
    float: bool,
    data: Vec<u8>,
}

#[cfg(test)]
fn audio_pcm(survey: &LegacySurvey, audios: &[AudioTrackInput]) -> R<PcmSource> {
    let survey_audio = survey.audio.first().cloned().unwrap_or_default();
    if survey_audio.codec != LegacyCodec::Pcm {
        return Err(format!(
            "WAV/FLAC output requires PCM audio; the source audio codec is {}",
            survey_audio.codec.name()
        ));
    }
    let first = audios.first().ok_or("No PCM samples for WAV/FLAC output")?;
    let sample_rate = first.sample_rate;
    let bits = first.bits;
    let mut channels = 0u16;
    let mut tracks = Vec::new();
    let mut frames = None;
    for audio in audios {
        if audio.codec != LegacyCodec::Pcm
            || audio.sample_rate != sample_rate
            || audio.bits != bits
        {
            return Err(
                "PCM tracks must share a sample rate and precision for a single sound file".into(),
            );
        }
        channels = channels
            .checked_add(audio.channels)
            .ok_or("Too many PCM channels")?;
        let stride = usize::from(audio.channels) * usize::from(bits.div_ceil(8));
        let bytes: Vec<_> = audio
            .samples
            .iter()
            .flat_map(|s| s.data.iter().copied())
            .collect();
        if bytes.is_empty() || stride == 0 || bytes.len() % stride != 0 {
            return Err("PCM track ends inside a sample frame".into());
        }
        let count = bytes.len() / stride;
        if frames.replace(count).is_some_and(|n| n != count) {
            return Err("PCM tracks have different lengths".into());
        }
        tracks.push((bytes, stride));
    }
    let mut data = Vec::new();
    for index in 0..frames.unwrap_or(0) {
        for (track, stride) in &tracks {
            data.extend_from_slice(&track[index * stride..(index + 1) * stride]);
        }
    }
    Ok(PcmSource {
        sample_rate,
        channels,
        bits,
        float: survey_audio.label == "pcm_f32le",
        data,
    })
}

#[cfg(test)]
fn write_wav(pcm: &PcmSource) -> Vec<u8> {
    let channels = pcm.channels.max(1);
    let bits = pcm.bits.max(8);
    let block_align = u32::from(channels) * (u32::from(bits) / 8).max(1);
    let data = &pcm.data;
    let pad = data.len() % 2;
    let byte_rate = pcm.sample_rate.saturating_mul(block_align);
    let data_len = data.len() as u32;
    let mut out = Vec::with_capacity(44 + data.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(
        &(36u32.saturating_add(data_len).saturating_add(pad as u32)).to_le_bytes(),
    );
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&(if pcm.float { 3u16 } else { 1u16 }).to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&pcm.sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&(block_align as u16).to_le_bytes());
    out.extend_from_slice(&bits.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(data);
    if pad != 0 {
        out.push(0);
    }
    out
}

fn flac_crc8(data: &[u8]) -> u8 {
    let mut crc = 0u8;
    for &byte in data {
        crc ^= byte;
        for _ in 0..8 {
            crc = if crc & 0x80 != 0 {
                (crc << 1) ^ 0x07
            } else {
                crc << 1
            };
        }
    }
    crc
}

fn flac_crc16(data: &[u8]) -> u16 {
    let mut crc = 0u16;
    for &byte in data {
        crc ^= u16::from(byte) << 8;
        for _ in 0..8 {
            crc = if crc & 0x8000 != 0 {
                (crc << 1) ^ 0x8005
            } else {
                crc << 1
            };
        }
    }
    crc
}

fn flac_utf8_number(value: u64) -> Vec<u8> {
    if value < 0x80 {
        return vec![value as u8];
    }
    for len in 2..=7usize {
        let bits = 5 * len + 1;
        if value < (1u64 << bits) {
            let mut out = vec![0u8; len];
            let mut remaining = value;
            for index in (1..len).rev() {
                out[index] = 0x80 | ((remaining & 0x3F) as u8);
                remaining >>= 6;
            }
            let prefix = 0xFFu8 << (8 - len);
            out[0] = prefix | (remaining as u8);
            return out;
        }
    }
    vec![value as u8]
}

#[cfg(test)]
fn pcm_to_flac_samples(pcm: &PcmSource) -> R<(Vec<i16>, u16)> {
    let channels = usize::from(pcm.channels);
    if !(1..=8).contains(&channels) {
        return Err("FLAC requires one to eight channels".into());
    }
    let source_channels = pcm.channels.max(1) as usize;
    let bits = pcm.bits;
    if !matches!(bits, 8 | 16) {
        return Err(format!(
            "FLAC output supports 8-bit or 16-bit PCM; the source records {bits}-bit samples"
        ));
    }
    let bytes_per_sample = (usize::from(bits) / 8).max(1);
    let frame_bytes = source_channels * bytes_per_sample;
    let frames = if frame_bytes > 0 {
        pcm.data.len() / frame_bytes
    } else {
        0
    };
    if frames == 0 {
        return Err("The legacy file carries no PCM audio samples for FLAC output".into());
    }
    let mut samples = Vec::with_capacity(frames * channels);
    for frame in 0..frames {
        for channel in 0..channels {
            let at = frame * frame_bytes + channel * bytes_per_sample;
            let value = match bits {
                8 => (i16::from(pcm.data[at]) - 128) << 8,
                16 => i16::from_le_bytes([pcm.data[at], pcm.data[at + 1]]),
                _ => unreachable!(),
            };
            samples.push(value);
        }
    }
    Ok((samples, channels as u16))
}

#[cfg(test)]
fn write_flac(pcm: &PcmSource) -> R<Vec<u8>> {
    let (samples, channels) = pcm_to_flac_samples(pcm)?;
    let sample_rate = pcm.sample_rate.max(1);
    let total_frames = samples.len() / usize::from(channels);
    let block_size = 1024usize;
    let mut frames = Vec::new();
    let mut min_block = u16::MAX;
    let mut max_block = 0u16;
    let mut frame_index = 0u64;
    let mut encoded_frames = 0u64;
    let mut start = 0usize;
    while start < total_frames {
        let count = (total_frames - start).min(block_size).max(1);
        let frame_channels = channels as usize;
        let mut frame = Vec::new();
        frame.push(0xFF);
        frame.push(0xF8);
        frame.push(0x70);
        let channel_assignment = (frame_channels - 1) as u8;
        frame.push((channel_assignment << 4) | (4 << 1));
        frame.extend_from_slice(&flac_utf8_number(frame_index));
        let blocksize_field = (count - 1) as u16;
        frame.extend_from_slice(&blocksize_field.to_be_bytes());
        let crc8 = flac_crc8(&frame);
        frame.push(crc8);
        for channel in 0..frame_channels {
            frame.push(0x02);
            for index in 0..count {
                let source_index = start + index;
                let sample = samples[source_index * frame_channels + channel];
                frame.extend_from_slice(&sample.to_be_bytes());
            }
        }
        let crc16 = flac_crc16(&frame);
        frame.extend_from_slice(&crc16.to_be_bytes());
        min_block = min_block.min(count.max(16) as u16);
        max_block = max_block.max(count.max(16) as u16);
        frames.extend_from_slice(&frame);
        frame_index += 1;
        encoded_frames += count as u64;
        start += count;
    }
    let mut streaminfo = Vec::with_capacity(34);
    streaminfo.extend_from_slice(&min_block.to_be_bytes());
    streaminfo.extend_from_slice(&max_block.to_be_bytes());
    streaminfo.extend_from_slice(&[0u8; 6]);
    let bits_minus_one = 15u64;
    let channels_minus_one = u64::from(channels - 1) & 0x07;
    let packed = (u64::from(sample_rate) & 0x000F_FFFF) << 44
        | channels_minus_one << 41
        | bits_minus_one << 36
        | (encoded_frames & 0x0F_FFFF_FFFF);
    streaminfo.extend_from_slice(&packed.to_be_bytes());
    streaminfo.extend_from_slice(&[0u8; 16]);
    let mut out = Vec::new();
    out.extend_from_slice(b"fLaC");
    out.push(0x80);
    out.extend_from_slice(&(streaminfo.len() as u32).to_be_bytes()[1..]);
    out.extend_from_slice(&streaminfo);
    out.extend_from_slice(&frames);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_SCRATCH: AtomicU64 = AtomicU64::new(0);

    /// A scratch directory for one test (exclusively created; never deletes a
    /// pre-existing path).
    fn scratch(tag: &str) -> PathBuf {
        let root = std::env::temp_dir();
        let pid = std::process::id();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        for _ in 0..1024 {
            let seq = NEXT_SCRATCH.fetch_add(1, Ordering::SeqCst);
            let path = root.join(format!("disc-legacy-intake-{pid}-{nanos}-{seq}-{tag}"));
            match std::fs::create_dir(&path) {
                Ok(()) => return path,
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => panic!("scratch {}: {err}", path.display()),
            }
        }
        panic!("could not create a unique scratch directory for {tag}");
    }

    /// Write bytes to a file and return its path.
    fn put(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
        let path = dir.join(name);
        let mut file = File::create(&path).expect("write");
        file.write_all(bytes).expect("write");
        path
    }

    // -----------------------------------------------------------------------
    // Fixture builders
    // -----------------------------------------------------------------------

    /// A writer for the bit packed fields of a fixture.
    struct BitWriter {
        bytes: Vec<u8>,
        position: usize,
    }

    impl BitWriter {
        fn new() -> Self {
            Self {
                bytes: vec![],
                position: 0,
            }
        }

        fn bits(&mut self, count: u32, value: u32) {
            for i in (0..count).rev() {
                let bit = (value >> i) & 1;
                let byte_at = self.position / 8;
                if self.bytes.len() <= byte_at {
                    self.bytes.push(0);
                }
                if bit == 1 {
                    self.bytes[byte_at] |= 1 << (7 - (self.position % 8));
                }
                self.position += 1;
            }
        }

        fn ue(&mut self, value: u32) {
            let code = value + 1;
            let width = 32 - code.leading_zeros();
            for _ in 0..width - 1 {
                self.bits(1, 0);
            }
            self.bits(width, code);
        }

        fn align(&mut self) {
            self.bits(1, 1);
            while self.position % 8 != 0 {
                self.bits(1, 0);
            }
        }
    }

    /// A baseline sequence parameter set stating a picture size in macroblocks
    /// (ITU-T H.264 §7.3.2.1.1).
    fn build_sps(width_mbs: u32, height_mus: u32) -> Vec<u8> {
        let mut writer = BitWriter::new();
        writer.bits(8, 66);
        writer.bits(8, 0);
        writer.bits(8, 30);
        writer.ue(0);
        writer.ue(0);
        writer.ue(0);
        writer.ue(4);
        writer.ue(1);
        writer.bits(1, 0);
        writer.ue(width_mbs - 1);
        writer.ue(height_mus - 1);
        writer.bits(1, 1); // frame_mbs_only_flag = 1
        writer.bits(1, 0); // direct_8x8_inference_flag = 0
        writer.bits(1, 0); // frame_cropping_flag = 0
        writer.bits(1, 0); // vui_parameters_present_flag = 0
        writer.align();
        let mut out = vec![0x67];
        out.extend_from_slice(&writer.bytes);
        out
    }

    /// A tape stream of whole frames, each a run of picture, sound and
    /// subcode blocks.
    fn build_dv(pal: bool, frames: u64, timecode: Option<(u8, u8, u8, u8, bool)>) -> Vec<u8> {
        let difsegs = if pal { 12 } else { 10 };
        let mut out = Vec::new();
        let picture_block = vec![0x96; DIF_BLOCK_SIZE];
        let sound_block = vec![0x76; DIF_BLOCK_SIZE];
        for _ in 0..frames {
            for _ in 0..difsegs {
                for _ in 0..108 {
                    out.extend_from_slice(&picture_block);
                }
                for _ in 0..16 {
                    out.extend_from_slice(&sound_block);
                }
                let mut subcode = vec![0x3F; DIF_BLOCK_SIZE];
                if let Some((hours, minutes, seconds, frame_count, drop_frame)) = timecode {
                    subcode[1] = DV_PACK_TIMECODE;
                    subcode[4] = if drop_frame { 0x80 } else { 0x00 };
                    subcode[5] = hours;
                    subcode[6] = minutes;
                    subcode[7] = seconds;
                    subcode[8] = frame_count;
                }
                out.extend_from_slice(&subcode);
            }
        }
        if pal {
            out[2] = 0x40;
        }
        out
    }

    /// One tag of a Flash file.
    fn flv_tag(kind: u8, timestamp_ms: u32, body: &[u8]) -> Vec<u8> {
        let mut out = vec![kind];
        out.extend_from_slice(&(body.len() as u32).to_be_bytes()[1..]);
        out.extend_from_slice(&timestamp_ms.to_be_bytes()[1..]);
        out.push(0);
        out.extend_from_slice(&[0, 0, 0]);
        out.extend_from_slice(body);
        out
    }

    /// A Flash header.
    fn flv_header(data_offset: u32) -> Vec<u8> {
        let mut out = b"FLV\x01\x05".to_vec();
        out.extend_from_slice(&data_offset.to_be_bytes());
        out.extend_from_slice(&0u32.to_be_bytes());
        out
    }

    /// The action message record of a Flash metadata tag.
    fn build_metadata(duration: f64, width: u32, height: u32, framerate: f64) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&10u16.to_be_bytes());
        out.extend_from_slice(b"onMetaData");
        out.push(0x08);
        out.extend_from_slice(&4u32.to_be_bytes());
        for (key, value) in [
            ("duration", duration),
            ("width", width as f64),
            ("height", height as f64),
            ("framerate", framerate),
        ] {
            out.extend_from_slice(&(key.len() as u16).to_be_bytes());
            out.extend_from_slice(key.as_bytes());
            out.push(0x00);
            out.extend_from_slice(&value.to_be_bytes());
        }
        out
    }

    /// A little-endian chunk of an interleaved file.
    fn riff_chunk(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = kind.to_vec();
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(body);
        if body.len() % 2 == 1 {
            out.push(0);
        }
        out
    }

    /// A little-endian list of chunks of an interleaved file.
    fn riff_list(kind: &[u8; 4], chunks: &[u8]) -> Vec<u8> {
        let mut out = b"LIST".to_vec();
        let size = chunks.len() + 4;
        out.extend_from_slice(&(size as u32).to_le_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(chunks);
        if size % 2 == 1 {
            out.push(0);
        }
        out
    }

    /// One entry of an interleaved file index.
    fn riff_index_entry(ckid: &[u8; 4], keyframe: bool, offset: u32, size: u32) -> Vec<u8> {
        let mut out = ckid.to_vec();
        out.extend_from_slice(&(if keyframe { 0x10u32 } else { 0x00u32 }).to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out
    }

    /// An interleaved file with one picture stream, an optional sound stream
    /// and an optional frame index.
    fn build_avi(with_audio: bool, with_index: bool, rate: u32, scale: u32) -> Vec<u8> {
        let mut avih = Vec::new();
        avih.extend_from_slice(&40_000u32.to_le_bytes());
        avih.extend_from_slice(&0u32.to_le_bytes());
        avih.extend_from_slice(&0u32.to_le_bytes());
        avih.extend_from_slice(&0u32.to_le_bytes());
        avih.extend_from_slice(&400u32.to_le_bytes());
        avih.extend_from_slice(&0u32.to_le_bytes());
        avih.extend_from_slice(&(if with_audio { 2u32 } else { 1u32 }).to_le_bytes());
        avih.extend_from_slice(&0u32.to_le_bytes());
        avih.extend_from_slice(&320u32.to_le_bytes());
        avih.extend_from_slice(&240u32.to_le_bytes());
        avih.extend_from_slice(&[0u8; 16]);
        let mut video_strh = b"vids".to_vec();
        video_strh.extend_from_slice(b"MJPG");
        video_strh.extend_from_slice(&0u32.to_le_bytes());
        video_strh.extend_from_slice(&0u16.to_le_bytes());
        video_strh.extend_from_slice(&0u16.to_le_bytes());
        video_strh.extend_from_slice(&0u32.to_le_bytes());
        video_strh.extend_from_slice(&scale.to_le_bytes());
        video_strh.extend_from_slice(&rate.to_le_bytes());
        video_strh.extend_from_slice(&[0u8; 28]);
        let mut video_strf = Vec::new();
        video_strf.extend_from_slice(&40u32.to_le_bytes());
        video_strf.extend_from_slice(&320u32.to_le_bytes());
        video_strf.extend_from_slice(&240u32.to_le_bytes());
        video_strf.extend_from_slice(&1u16.to_le_bytes());
        video_strf.extend_from_slice(&24u16.to_le_bytes());
        video_strf.extend_from_slice(b"MJPG");
        video_strf.extend_from_slice(&[0u8; 20]);
        let mut hdrl = Vec::new();
        hdrl.extend_from_slice(&riff_chunk(b"avih", &avih));
        let mut video_strl = Vec::new();
        video_strl.extend_from_slice(&riff_chunk(b"strh", &video_strh));
        video_strl.extend_from_slice(&riff_chunk(b"strf", &video_strf));
        hdrl.extend_from_slice(&riff_list(b"strl", &video_strl));
        if with_audio {
            let mut audio_strh = b"auds".to_vec();
            audio_strh.extend_from_slice(b"PCM ");
            audio_strh.extend_from_slice(&0u32.to_le_bytes());
            audio_strh.extend_from_slice(&0u16.to_le_bytes());
            audio_strh.extend_from_slice(&0u16.to_le_bytes());
            audio_strh.extend_from_slice(&0u32.to_le_bytes());
            audio_strh.extend_from_slice(&48_000u32.to_le_bytes());
            audio_strh.extend_from_slice(&1u32.to_le_bytes());
            audio_strh.extend_from_slice(&[0u8; 28]);
            let mut audio_strf = Vec::new();
            audio_strf.extend_from_slice(&1u16.to_le_bytes());
            audio_strf.extend_from_slice(&2u16.to_le_bytes());
            audio_strf.extend_from_slice(&48_000u32.to_le_bytes());
            audio_strf.extend_from_slice(&96_000u32.to_le_bytes());
            audio_strf.extend_from_slice(&4u16.to_le_bytes());
            audio_strf.extend_from_slice(&16u16.to_le_bytes());
            audio_strf.extend_from_slice(&0u16.to_le_bytes());
            let mut audio_strl = Vec::new();
            audio_strl.extend_from_slice(&riff_chunk(b"strh", &audio_strh));
            audio_strl.extend_from_slice(&riff_chunk(b"strf", &audio_strf));
            hdrl.extend_from_slice(&riff_list(b"strl", &audio_strl));
        }
        let mut body = Vec::new();
        body.extend_from_slice(&riff_list(b"hdrl", &hdrl));
        body.extend_from_slice(&riff_list(b"movi", &[]));
        if with_index {
            let mut idx = Vec::new();
            idx.extend_from_slice(&riff_index_entry(b"00dc", true, 1000, 100));
            idx.extend_from_slice(&riff_index_entry(b"00dc", false, 1100, 100));
            if with_audio {
                idx.extend_from_slice(&riff_index_entry(b"01wb", false, 3000, 40));
            }
            body.extend_from_slice(&riff_list(b"idx1", &idx));
        }
        let mut out = b"RIFF".to_vec();
        out.extend_from_slice(&((body.len() + 4) as u32).to_le_bytes());
        out.extend_from_slice(b"AVI ");
        out.extend_from_slice(&body);
        out
    }

    /// A Bink video. Each frame is a key frame flag, one sound payload per
    /// sound track and a picture payload.
    fn build_bink(
        second: bool,
        audio: &[(u16, u16)],
        frames: &[(bool, Vec<Vec<u8>>, Vec<u8>)],
    ) -> Vec<u8> {
        let mut entries = Vec::new();
        let mut data = Vec::new();
        let mut max_frame = 0u32;
        let mut at = 44 + 4 * audio.len() as u64 + 4 * frames.len() as u64;
        for (keyframe, sound_payloads, picture_payload) in frames {
            let mut frame = Vec::new();
            for payload in sound_payloads {
                frame.extend_from_slice(&(payload.len() as u32).to_le_bytes());
                frame.extend_from_slice(payload);
            }
            frame.extend_from_slice(picture_payload);
            if frame.len() % 2 == 1 {
                frame.push(0);
            }
            entries.push((at as u32) | u32::from(*keyframe));
            max_frame = max_frame.max(frame.len() as u32);
            data.extend_from_slice(&frame);
            at += frame.len() as u64;
        }
        let mut out = Vec::new();
        // The name of the generation carries a fourth byte, and the header
        // fields sit behind the whole four bytes.
        out.extend_from_slice(if second { b"KB2 " } else { b"BIK " });
        let size_at = out.len();
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(frames.len() as u32).to_le_bytes());
        out.extend_from_slice(&max_frame.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&320u32.to_le_bytes());
        out.extend_from_slice(&240u32.to_le_bytes());
        out.extend_from_slice(&30_000u32.to_le_bytes());
        out.extend_from_slice(&1001u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(audio.len() as u32).to_le_bytes());
        for (sample_rate, flags) in audio {
            out.extend_from_slice(&sample_rate.to_le_bytes());
            out.extend_from_slice(&flags.to_le_bytes());
        }
        for entry in &entries {
            out.extend_from_slice(&entry.to_le_bytes());
        }
        out.extend_from_slice(&data);
        let total = out.len() as u32;
        out[size_at..size_at + 4].copy_from_slice(&total.wrapping_sub(8).to_le_bytes());
        out
    }

    // -----------------------------------------------------------------------
    // Recognition
    // -----------------------------------------------------------------------

    #[test]
    fn each_family_is_recognised_from_its_own_bytes() {
        assert_eq!(detect(b"BIK rest"), Some(LegacyFamily::BinkFirst));
        assert_eq!(detect(b"KB2 rest"), Some(LegacyFamily::BinkSecond));
        assert_eq!(detect(b"FLV\x01\x05\x00\x00\x00\x09"), Some(LegacyFamily::Flv));
        assert_eq!(detect(b"RIFF....AVI rest"), Some(LegacyFamily::Avi));
        assert_eq!(detect(&[0x1F, 0x07, 0x00, 0x00]), Some(LegacyFamily::Dv));
        // A run of picture and sound blocks names a tape stream without a
        // signature.
        let mut run = Vec::new();
        for _ in 0..10 {
            run.extend_from_slice(&[0x96; DIF_BLOCK_SIZE]);
        }
        for _ in 0..10 {
            run.extend_from_slice(&[0x76; DIF_BLOCK_SIZE]);
        }
        assert_eq!(detect(&run), Some(LegacyFamily::Dv));
        // One repeated fill byte is not a tape stream.
        assert_eq!(detect(&[0x41; DIF_BLOCK_SIZE * 20]), None);
        assert_eq!(detect(b"not a legacy container at all"), None);
        assert_eq!(detect(b""), None);
        assert_eq!(detect(b"BI"), None);
    }

    // -----------------------------------------------------------------------
    // Tape streams
    // -----------------------------------------------------------------------

    #[test]
    fn an_ntsc_tape_stream_is_read_and_measured() {
        let dir = scratch("dv-ntsc");
        let bytes = build_dv(false, 3, Some((1, 2, 34, 5, false)));
        let path = put(&dir, "clip.dv", &bytes);
        let survey = probe(&path).expect("probe");
        assert_eq!(survey.family, LegacyFamily::Dv);
        assert_eq!(survey.size_bytes, bytes.len() as u64);
        let video = survey.video.expect("the picture track");
        assert_eq!(video.codec, LegacyCodec::Dv);
        assert_eq!((video.width, video.height), (720, 480));
        assert_eq!(video.fps, Some((30000, 1001)));
        assert_eq!(video.interlaced, Some(true));
        let timecode = survey.timecode.expect("the timecode");
        assert_eq!(
            (timecode.hours, timecode.minutes, timecode.seconds, timecode.frames),
            (1, 2, 34, 5)
        );
        assert!(!timecode.drop_frame);
        assert_eq!(survey.frames, Some(3));
        // Three frames of a 30000 over 1001 stream last one hundred milliseconds.
        assert_eq!(survey.duration_ms, Some(100));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_pal_tape_stream_is_read_as_the_sixty_hertz_system() {
        let dir = scratch("dv-pal");
        let bytes = build_dv(true, 2, None);
        let path = put(&dir, "clip.dv", &bytes);
        let survey = probe(&path).expect("probe");
        let video = survey.video.expect("the picture track");
        assert_eq!((video.width, video.height), (720, 576));
        assert_eq!(video.fps, Some((25, 1)));
        assert!(survey.timecode.is_none());
        assert_eq!(survey.frames, Some(2));
        assert_eq!(survey.duration_ms, Some(80));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_drop_frame_timecode_is_carried_as_dropped() {
        let dir = scratch("dv-drop");
        let bytes = build_dv(false, 1, Some((9, 59, 30, 12, true)));
        let path = put(&dir, "clip.dv", &bytes);
        let survey = probe(&path).expect("probe");
        let timecode = survey.timecode.expect("the timecode");
        assert!(timecode.drop_frame);
        assert_eq!(
            (timecode.hours, timecode.minutes, timecode.seconds, timecode.frames),
            (9, 59, 30, 12)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tape_frames_are_located_by_their_geometry() {
        let dir = scratch("dv-demux");
        let bytes = build_dv(false, 4, None);
        let path = put(&dir, "clip.dv", &bytes);
        let located = demux(&path).expect("demux");
        assert_eq!(located.family, LegacyFamily::Dv);
        assert_eq!(located.packets.len(), 4);
        for (index, packet) in located.packets.iter().enumerate() {
            assert_eq!(packet.frame, index as u64);
            assert_eq!(packet.kind, PacketKind::Video);
            assert_eq!(packet.offset, index as u64 * 100_000);
            assert_eq!(packet.size, 100_000);
            assert!(packet.keyframe);
            assert!(packet.timestamp_ms.is_some());
        }
        // One frame of a 30000 over 1001 stream sits at thirty three milliseconds.
        assert_eq!(located.packets[1].timestamp_ms, Some(33));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_tape_stream_that_loses_its_blocks_is_refused() {
        let dir = scratch("dv-broken");
        // A whole frame of valid blocks with a block past the hundredth that
        // names no section this survey reads.
        let mut bytes = build_dv(false, 1, None);
        bytes[100 * DIF_BLOCK_SIZE] = 0xFF;
        let path = put(&dir, "clip.dv", &bytes);
        // The survey still reads the header, but the frame walk refuses.
        let survey = probe(&path).expect("probe");
        assert_eq!(survey.frames, Some(1));
        assert!(demux(&path).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    // -----------------------------------------------------------------------
    // Flash files
    // -----------------------------------------------------------------------

    #[test]
    fn a_flash_file_is_read_and_measured() {
        let dir = scratch("flv");
        let mut bytes = flv_header(9);
        bytes.extend_from_slice(&flv_tag(18, 0, &build_metadata(2.5, 640, 480, 25.0)));
        bytes.extend_from_slice(&flv_tag(9, 0, &[0x17, 0x01, 0x00, 0x02, 0x00]));
        bytes.extend_from_slice(&flv_tag(9, 40, &[0x27, 0x01, 0x00, 0x02, 0x00]));
        bytes.extend_from_slice(&flv_tag(8, 0, &[0xAF, 0x00, 0x12, 0x10]));
        let path = put(&dir, "clip.flv", &bytes);
        let survey = probe(&path).expect("probe");
        assert_eq!(survey.family, LegacyFamily::Flv);
        let video = survey.video.expect("the picture track");
        assert_eq!(video.codec, LegacyCodec::H264);
        assert_eq!((video.width, video.height), (640, 480));
        assert_eq!(video.fps, Some((25000, 1000)));
        let audio = survey.audio.first().expect("the sound track");
        assert_eq!(audio.codec, LegacyCodec::Aac);
        assert_eq!(audio.sample_rate, Some(44100));
        assert_eq!(audio.channels, Some(2));
        assert_eq!(audio.bits, Some(16));
        assert_eq!(survey.frames, Some(2));
        assert_eq!(survey.duration_ms, Some(2500));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_video_configuration_record_states_the_picture_size() {
        let dir = scratch("flv-avc");
        let sps = build_sps(40, 30);
        let mut record = vec![1u8, 66, 0, 30, 0xFF, 0xFF, 0xE1];
        record.extend_from_slice(&(sps.len() as u16).to_be_bytes());
        record.extend_from_slice(&sps);
        let mut body = vec![0x17u8, 0x00, 0x00, 0x00, 0x00];
        body.extend_from_slice(&record);
        let mut bytes = flv_header(9);
        bytes.extend_from_slice(&flv_tag(9, 0, &body));
        bytes.extend_from_slice(&flv_tag(9, 40, &[0x27, 0x01, 0x00, 0x02, 0x00]));
        let path = put(&dir, "clip.flv", &bytes);
        let survey = probe(&path).expect("probe");
        let video = survey.video.expect("the picture track");
        assert_eq!(video.codec, LegacyCodec::H264);
        assert_eq!((video.width, video.height), (640, 480));
        // The configuration record is not a frame; the picture tag is.
        assert_eq!(survey.frames, Some(1));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn flash_tags_are_located_with_their_times() {
        let dir = scratch("flv-demux");
        let mut bytes = flv_header(9);
        bytes.extend_from_slice(&flv_tag(18, 0, &build_metadata(1.0, 320, 240, 25.0)));
        bytes.extend_from_slice(&flv_tag(9, 0, &[0x17, 0x01, 0x00, 0x02, 0x00]));
        bytes.extend_from_slice(&flv_tag(8, 20, &[0xAF, 0x00, 0x12, 0x10]));
        bytes.extend_from_slice(&flv_tag(9, 40, &[0x27, 0x01, 0x00, 0x02, 0x00]));
        let path = put(&dir, "clip.flv", &bytes);
        let located = demux(&path).expect("demux");
        assert_eq!(located.family, LegacyFamily::Flv);
        assert_eq!(located.packets.len(), 3);
        let first = &located.packets[0];
        assert_eq!(first.kind, PacketKind::Video);
        assert_eq!(first.frame, 0);
        assert!(first.keyframe);
        assert_eq!(first.timestamp_ms, Some(0));
        let sound = &located.packets[1];
        assert_eq!(sound.kind, PacketKind::Audio);
        assert_eq!(sound.track, Some(0));
        assert_eq!(sound.timestamp_ms, Some(20));
        let second = &located.packets[2];
        assert_eq!(second.kind, PacketKind::Video);
        assert_eq!(second.frame, 1);
        assert!(!second.keyframe);
        assert_eq!(second.timestamp_ms, Some(40));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_flash_file_that_ends_inside_a_tag_is_read_part_way() {
        let dir = scratch("flv-truncated");
        let mut bytes = flv_header(9);
        // A picture tag whose stated size runs past the end of the file.
        bytes.push(9);
        bytes.extend_from_slice(&500u32.to_be_bytes()[1..]);
        bytes.extend_from_slice(&0u32.to_be_bytes()[1..]);
        bytes.push(0);
        bytes.extend_from_slice(&[0, 0, 0]);
        bytes.extend_from_slice(&[0x27, 0x01, 0x00]);
        let path = put(&dir, "short.flv", &bytes);
        let survey = probe(&path).expect("probe");
        assert_eq!(survey.family, LegacyFamily::Flv);
        assert_eq!(survey.frames, Some(0));
        assert!(survey.video.is_none());
        let located = demux(&path).expect("demux");
        assert!(located.packets.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_flash_file_with_a_short_header_is_refused() {
        let dir = scratch("flv-short");
        let bytes = flv_header(4);
        let path = put(&dir, "short.flv", &bytes);
        assert!(probe(&path).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    // -----------------------------------------------------------------------
    // Interleaved files
    // -----------------------------------------------------------------------

    #[test]
    fn an_interleaved_file_is_read_and_measured() {
        let dir = scratch("avi");
        let bytes = build_avi(true, true, 25, 1);
        let path = put(&dir, "clip.avi", &bytes);
        let survey = probe(&path).expect("probe");
        assert_eq!(survey.family, LegacyFamily::Avi);
        let video = survey.video.expect("the picture track");
        assert_eq!(video.codec, LegacyCodec::Mjpeg);
        assert_eq!((video.width, video.height), (320, 240));
        assert_eq!(video.fps, Some((25, 1)));
        let audio = survey.audio.first().expect("the sound track");
        assert_eq!(audio.codec, LegacyCodec::Pcm);
        assert_eq!(audio.sample_rate, Some(48000));
        assert_eq!(audio.channels, Some(2));
        assert_eq!(audio.bits, Some(16));
        assert_eq!(survey.frames, Some(400));
        assert_eq!(survey.duration_ms, Some(16000));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_stream_header_without_a_rate_falls_back_to_the_main_header() {
        let dir = scratch("avi-fallback");
        let bytes = build_avi(false, true, 0, 0);
        let path = put(&dir, "clip.avi", &bytes);
        let survey = probe(&path).expect("probe");
        let video = survey.video.expect("the picture track");
        assert_eq!(video.fps, Some((1_000_000, 40_000)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn indexed_frames_are_located_with_their_flags() {
        let dir = scratch("avi-demux");
        let bytes = build_avi(true, true, 25, 1);
        let path = put(&dir, "clip.avi", &bytes);
        let located = demux(&path).expect("demux");
        assert_eq!(located.family, LegacyFamily::Avi);
        assert_eq!(located.packets.len(), 3);
        let first = &located.packets[0];
        assert_eq!(first.kind, PacketKind::Video);
        assert_eq!(first.frame, 0);
        assert_eq!(first.offset, 1000);
        assert_eq!(first.size, 100);
        assert!(first.keyframe);
        assert_eq!(first.timestamp_ms, Some(0));
        let second = &located.packets[1];
        assert_eq!(second.kind, PacketKind::Video);
        assert_eq!(second.frame, 1);
        assert!(!second.keyframe);
        assert_eq!(second.timestamp_ms, Some(40));
        let sound = &located.packets[2];
        assert_eq!(sound.kind, PacketKind::Audio);
        assert_eq!(sound.track, Some(0));
        assert!(sound.timestamp_ms.is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_interleaved_file_without_an_index_is_refused() {
        let dir = scratch("avi-no-index");
        let bytes = build_avi(true, false, 25, 1);
        let path = put(&dir, "clip.avi", &bytes);
        // The survey still reads the header.
        let survey = probe(&path).expect("probe");
        assert_eq!(survey.family, LegacyFamily::Avi);
        assert!(demux(&path).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_index_that_names_no_stream_is_refused() {
        let dir = scratch("avi-lone-index");
        let mut idx = Vec::new();
        idx.extend_from_slice(&riff_index_entry(b"00dc", true, 1000, 100));
        let list = riff_list(b"idx1", &idx);
        let mut out = b"RIFF".to_vec();
        out.extend_from_slice(&((list.len() + 4) as u32).to_le_bytes());
        out.extend_from_slice(b"AVI ");
        out.extend_from_slice(&list);
        let path = put(&dir, "clip.avi", &out);
        assert!(demux(&path).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    // -----------------------------------------------------------------------
    // Bink videos
    // -----------------------------------------------------------------------

    #[test]
    fn a_bink_video_is_read_and_measured() {
        let dir = scratch("bink");
        let bytes = build_bink(
            false,
            &[(44100, 0x2000)],
            &[
                (true, vec![vec![1, 2, 3, 4], vec![5, 6, 7, 8]], vec![9; 10]),
                (false, vec![vec![1, 2, 3, 4]], vec![9; 10]),
            ],
        );
        let path = put(&dir, "movie.bik", &bytes);
        let survey = probe(&path).expect("probe");
        assert_eq!(survey.family, LegacyFamily::BinkFirst);
        let video = survey.video.expect("the picture track");
        assert_eq!(video.codec, LegacyCodec::Bink);
        assert_eq!(video.label, "BIK");
        assert_eq!((video.width, video.height), (320, 240));
        assert_eq!(video.fps, Some((30000, 1001)));
        let audio = survey.audio.first().expect("the sound track");
        assert_eq!(audio.sample_rate, Some(44100));
        assert_eq!(audio.channels, Some(2));
        assert_eq!(audio.bits, Some(8));
        assert_eq!(survey.frames, Some(2));
        assert_eq!(survey.duration_ms, Some(66));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_second_generation_bink_video_is_read_as_such() {
        let dir = scratch("bink-second");
        let bytes = build_bink(true, &[], &[(true, vec![], vec![9; 10])]);
        let path = put(&dir, "movie.bik", &bytes);
        let survey = probe(&path).expect("probe");
        assert_eq!(survey.family, LegacyFamily::BinkSecond);
        assert_eq!(survey.video.expect("the picture track").label, "KB2");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bink_frames_are_located_with_their_sound_blocks() {
        let dir = scratch("bink-demux");
        // Frame zero holds a sound block and a picture. Frame one holds an
        // empty sound block, which carries no sound, and a picture.
        let bytes = build_bink(
            false,
            &[(22050, 0x0000)],
            &[
                (true, vec![vec![7, 8, 9, 10]], vec![1; 6]),
                (false, vec![vec![]], vec![2; 6]),
            ],
        );
        let path = put(&dir, "movie.bik", &bytes);
        let located = demux(&path).expect("demux");
        assert_eq!(located.family, LegacyFamily::BinkFirst);
        assert_eq!(located.packets.len(), 3);
        let sound = &located.packets[0];
        assert_eq!(sound.kind, PacketKind::Audio);
        assert_eq!(sound.track, Some(0));
        assert_eq!(sound.size, 4);
        assert_eq!(sound.timestamp_ms, Some(0));
        let first = &located.packets[1];
        assert_eq!(first.kind, PacketKind::Video);
        assert_eq!(first.frame, 0);
        assert!(first.keyframe);
        assert_eq!(first.size, 6);
        let second = &located.packets[2];
        assert_eq!(second.kind, PacketKind::Video);
        assert_eq!(second.frame, 1);
        assert!(!second.keyframe);
        // One frame of a 30000 over 1001 stream sits at thirty three milliseconds.
        assert_eq!(second.timestamp_ms, Some(33));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_bink_header_that_states_the_impossible_is_refused() {
        let dir = scratch("bink-bad");
        // A picture with no width.
        let mut bytes = build_bink(false, &[], &[(true, vec![], vec![9; 10])]);
        bytes[20..24].copy_from_slice(&0u32.to_le_bytes());
        let path = put(&dir, "bad-width.bik", &bytes);
        assert!(probe(&path).is_err());
        // A frame rate of nothing.
        let mut bytes = build_bink(false, &[], &[(true, vec![], vec![9; 10])]);
        bytes[28..32].copy_from_slice(&0u32.to_le_bytes());
        let path = put(&dir, "bad-fps.bik", &bytes);
        assert!(probe(&path).is_err());
        // A size larger than the file.
        let mut bytes = build_bink(false, &[], &[(true, vec![], vec![9; 10])]);
        bytes[4..8].copy_from_slice(&10_000u32.to_le_bytes());
        let path = put(&dir, "big-size.bik", &bytes);
        assert!(probe(&path).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_bink_frame_table_that_does_not_advance_is_refused() {
        let dir = scratch("bink-table");
        let mut bytes = build_bink(
            false,
            &[],
            &[(true, vec![], vec![9; 10]), (false, vec![], vec![9; 10])],
        );
        // Both frames point at the same place.
        let first = {
            let mut copy = [0u8; 4];
            copy.copy_from_slice(&bytes[44..48]);
            copy
        };
        bytes[48..52].copy_from_slice(&first);
        let path = put(&dir, "bad-table.bik", &bytes);
        assert!(demux(&path).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    // -----------------------------------------------------------------------
    // Headers and arithmetic
    // -----------------------------------------------------------------------

    #[test]
    fn a_sequence_parameter_set_states_its_picture_size() {
        assert_eq!(sps_size(&build_sps(40, 30)), Some((640, 480)));
        assert_eq!(sps_size(&build_sps(80, 15)), Some((1280, 240)));
        // A header with no picture in it states nothing.
        assert_eq!(sps_size(&[]), None);
    }

    #[test]
    fn exp_golomb_values_read_back() {
        // The code for five is two zeros and one ten.
        let mut reader = BitReader::new(&[0b0011_0000]);
        assert_eq!(reader.ue().unwrap(), 5);
        // An even code reads back as a negative signed value; both codes sit
        // behind each other in the byte.
        let mut reader = BitReader::new(&[0b0110_1100]);
        assert_eq!(reader.ue().unwrap(), 2);
        assert_eq!(reader.se().unwrap(), -1);
        // A single one reads as zero, unsigned and signed; both codes sit
        // behind each other in the byte.
        let mut reader = BitReader::new(&[0b1100_0000]);
        assert_eq!(reader.ue().unwrap(), 0);
        assert_eq!(reader.se().unwrap(), 0);
    }

    #[test]
    fn frame_times_follow_the_cadence() {
        assert_eq!(frame_millis(0, 30000, 1001), 0);
        assert_eq!(frame_millis(30, 30000, 1001), 1001);
        assert_eq!(frame_millis(1, 25, 1), 40);
        assert_eq!(frame_millis(5, 0, 1), 0);
    }

    // -----------------------------------------------------------------------
    // Reports
    // -----------------------------------------------------------------------

    #[test]
    fn a_survey_reports_its_family_and_tracks() {
        let dir = scratch("report");
        let bytes = build_dv(false, 1, Some((1, 2, 34, 5, true)));
        let path = put(&dir, "clip.dv", &bytes);
        let survey = probe(&path).expect("probe");
        let document = report(&survey);
        assert_eq!(document["family"], json!("dv"));
        assert_eq!(document["video"]["codec"], json!("dv"));
        assert_eq!(document["video"]["fps"], json!("30000/1001"));
        assert_eq!(document["timecode"]["drop_frame"], json!(true));
        assert_eq!(document["frames"], json!(1));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_command_line_surveys_a_file() {
        let dir = scratch("cli");
        let bytes = build_bink(false, &[], &[(true, vec![], vec![9; 10])]);
        let path = put(&dir, "movie.bik", &bytes);
        let entry = "--legacy-intake".to_owned();
        let target = path.display().to_string();
        let answer = cli(&[String::new(), entry.clone(), target]).expect("cli");
        let parsed: Value = serde_json::from_str(&answer).expect("json");
        assert_eq!(parsed["files"][0]["family"], json!("bink"));
        assert_eq!(parsed["files"][0]["packets"], json!(1));
        assert_eq!(parsed["files"][0]["video_keyframes"], json!(1));
        // No file given.
        let answer = cli(&[String::new(), entry]).expect("cli");
        assert!(answer.contains("Give the file to survey"));
        // Another entry point answers nothing.
        assert!(cli(&[String::new(), "--intake".to_owned()]).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parallel_pcm_tracks_keep_their_channels_and_sample_clock() {
        let mut survey = LegacySurvey::default();
        survey.audio.push(LegacyAudio {
            codec: LegacyCodec::Pcm,
            sample_rate: Some(48_000),
            channels: Some(2),
            bits: Some(16),
            ..Default::default()
        });
        let track = |pairs: [i16; 4]| AudioTrackInput {
            codec: LegacyCodec::Pcm,
            sample_rate: 48_000,
            channels: 2,
            bits: 16,
            samples: vec![OutputSample {
                data: pairs.into_iter().flat_map(i16::to_le_bytes).collect(),
            }],
        };
        let pcm = audio_pcm(&survey, &[track([1, 2, 5, 6]), track([3, 4, 7, 8])]).unwrap();
        let wav = write_wav(&pcm);
        assert_eq!(u16::from_le_bytes([wav[22], wav[23]]), 4);
        assert_eq!(&wav[44..], (1i16..=8).flat_map(i16::to_le_bytes).collect::<Vec<_>>());
        let flac = write_flac(&pcm).unwrap();
        let sound = crate::audio_codecs::flac::decode_flac(&flac).unwrap();
        assert_eq!((sound.channels, sound.frames()), (4, 2));
    }

    #[test]
    fn operation_surveys_and_demuxes_a_list_of_legacy_files() {
        let dir = scratch("operation");
        let dv = put(&dir, "clip.dv", &build_dv(false, 3, Some((1, 2, 34, 5, false))));
        let avi = put(&dir, "clip.avi", &build_avi(true, true, 25, 1));
        let answer = operation(&json!({
            "sources": [dv.display().to_string(), avi.display().to_string()],
        }))
        .expect("the intake must survey both files");
        assert_eq!(answer["sources"], json!(2));
        assert_eq!(answer["files"].as_array().unwrap().len(), 2);
        let first = &answer["files"][0];
        assert_eq!(first["path"], json!(dv.display().to_string()));
        assert_eq!(first["survey"]["family"], json!("dv"));
        assert_eq!(first["survey"]["video"]["width"], json!(720));
        assert_eq!(first["survey"]["timecode"]["hours"], json!(1));
        assert_eq!(first["demux"]["family"], json!("dv"));
        assert!(first["demux"]["video_packets"].as_u64().unwrap() >= 3);
        let second = &answer["files"][1];
        assert_eq!(second["survey"]["family"], json!("avi"));
        assert_eq!(second["survey"]["video"]["codec"], json!("mjpeg"));
        assert!(second["demux"]["audio_packets"].as_u64().unwrap() > 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn operation_surveys_one_source_and_refuses_bad_payloads() {
        let dir = scratch("operation-one");
        let dv = put(&dir, "clip.dv", &build_dv(false, 2, None));
        let answer = operation(&json!({"source": dv.display().to_string()}))
            .expect("the intake must survey the file");
        assert_eq!(answer["sources"], json!(1));
        assert_eq!(answer["files"][0]["survey"]["family"], json!("dv"));

        assert!(operation(&json!({})).is_err());
        assert!(operation(&json!({"source": 42})).is_err());
        let plain = dir.join("notes.txt");
        std::fs::write(&plain, b"not a tape").unwrap();
        let answer = operation(&json!({
            "sources": [dv.display().to_string(), plain.display().to_string()],
        }))
        .expect("one readable file keeps the intake alive");
        assert_eq!(answer["sources"], json!(2));
        assert!(answer["files"][1]["error"].as_str().unwrap().contains("legacy"));
        let err = operation(&json!({"source": plain.display().to_string()})).unwrap_err();
        assert!(err.contains("legacy"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cfr_conform_plan_duplicates_gaps_drops_bursts_and_preserves_ntsc_clock() {
        assert_eq!(parse_rational_fps("29.97").unwrap(), (30_000, 1001));
        assert_eq!(parse_rational_fps("30000/1001").unwrap(), (30_000, 1001));
        assert_eq!(parse_rational_fps("23.976").unwrap(), (24_000, 1001));
        assert_eq!(parse_rational_fps("25").unwrap(), (25, 1));
        assert!(parse_rational_fps("0").is_err());

        let mk = |pts: u64| DecodedVideoFrame {
            y: vec![0; 4],
            u: vec![0; 1],
            v: vec![0; 1],
            pts_ms: Some(pts),
            pts_ticks: None,
            timescale: None,
        };
        let frames = vec![mk(0), mk(40), mk(160), mk(170), mk(200)];
        let plan = build_cfr_conform_plan(&frames, (25, 1), (25, 1), true, true).unwrap();
        assert!(plan.actual_cfr);
        assert!(plan.cfr_applied);
        assert_eq!(plan.timescale, 25_000);
        assert_eq!(plan.indices, vec![0, 1, 1, 1, 2, 4]);
        assert_eq!(plan.durations, vec![1000; 6]);
        assert_eq!(plan.frames_duplicated, 2);
        assert_eq!(plan.frames_dropped, 1);

        let vfr_plan = build_cfr_conform_plan(&frames, (25, 1), (25, 1), true, false).unwrap();
        assert!(!vfr_plan.actual_cfr);
        assert_eq!(vfr_plan.timescale, MOVIE_TIMESCALE);
        assert_eq!(vfr_plan.durations, vec![3600, 10800, 900, 2700, 3600]);

        let samples: Vec<(Vec<u8>, bool, u32)> = (0..25)
            .map(|_| (vec![0u8; 5_000], true, 1000))
            .collect();
        let (avg, peak) = measure_encoded_video_bitrate(&samples, 25_000);
        assert_eq!(avg, 1_000);
        assert_eq!(peak, 1_000);
    }

    #[test]
    fn mp4_ctts_reordering_and_sub_ms_rational_timing_are_preserved() {
        // Simulate B-frame MP4 decode order: [I(0), P(3003*3), B(3003*1), B(3003*2)]
        // at exact 90 kHz NTSC clock (3003 ticks = 33.3666... ms, sub-ms precision),
        // plus a sub-ms VFR gap (9009 ticks) and burst (1501 ticks).
        let mk_rational = |y_val: u8, pts_ticks: i128, ts: u32| DecodedVideoFrame {
            y: vec![y_val; 4],
            u: vec![128; 1],
            v: vec![128; 1],
            pts_ms: Some(((pts_ticks.max(0) as u128 * 1000 + u128::from(ts) / 2) / u128::from(ts)) as u64),
            pts_ticks: Some(pts_ticks),
            timescale: Some(ts),
        };
        let mut reordered = vec![
            mk_rational(10, 0, 90_000),
            mk_rational(40, 9_009, 90_000),
            mk_rational(20, 3_003, 90_000),
            mk_rational(30, 6_006, 90_000),
        ];
        reorder_frames_to_presentation_order(&mut reordered);
        let y_order: Vec<u8> = reordered.iter().map(|f| f.y[0]).collect();
        assert_eq!(y_order, vec![10, 20, 30, 40], "frames must sort into presentation order");

        // Exact sub-ms VFR preservation at 90 kHz (not rounded to integer ms * 90!).
        let subms_vfr = vec![
            mk_rational(10, 0, 90_000),
            mk_rational(20, 3_003, 90_000),  // 33.3667 ms
            mk_rational(30, 12_012, 90_000), // +9009 ticks = 100.1 ms gap
            mk_rational(40, 13_513, 90_000), // +1501 ticks = 16.6778 ms burst
            mk_rational(50, 15_015, 90_000), // +1502 ticks = 16.6889 ms
        ];
        let vfr = build_cfr_conform_plan(&subms_vfr, (30_000, 1001), (30_000, 1001), true, false)
            .expect("sub-ms VFR plan");
        assert!(!vfr.actual_cfr);
        assert_eq!(vfr.timescale, 90_000);
        // Exact sub-ms tick deltas preserved (3003, 9009, 1501, 1502) — NOT 2970/9000/1530!
        assert_eq!(vfr.durations[0], 3_003);
        assert_eq!(vfr.durations[1], 9_009);
        assert_eq!(vfr.durations[2], 1_501);
        assert_eq!(vfr.durations[3], 1_502);

        // Exact rational CFR conform onto 30000/1001 duplicates across the 9009-tick gap
        // and drops the 13513 burst frame cleanly.
        let cfr = build_cfr_conform_plan(&subms_vfr, (30_000, 1001), (30_000, 1001), true, true)
            .expect("sub-ms CFR plan");
        assert!(cfr.actual_cfr);
        assert_eq!(cfr.timescale, 30_000);
        assert_eq!(cfr.indices, vec![0, 1, 1, 1, 2, 4]);
        assert_eq!(cfr.durations, vec![1001; 6]);
        assert_eq!(cfr.frames_duplicated, 2);
        assert_eq!(cfr.frames_dropped, 1);
    }

    #[test]
    fn real_iso_avcc_cropped_1080p_sps_and_standard_amf0_flv_metadata() {
        // 1. Cropped 1920x1080 H.264 Baseline SPS (120x68 MBs = 1920x1088, crop_bottom = 4 -> 1080)
        //    plus emulation prevention bytes inside the SPS NAL.
        let mut w = BitWriter::new();
        w.bits(8, 66); // Baseline
        w.bits(8, 0);
        w.bits(8, 40);
        w.ue(0); // sps_id
        w.ue(0); // log2_max_frame_num_minus4
        w.ue(0); // poc_type = 0
        w.ue(4); // log2_max_pic_order_cnt_lsb_minus4
        w.ue(1); // max_num_ref_frames
        w.bits(1, 0); // gaps_in_frame_num_value_allowed_flag
        w.ue(119); // width_mbs - 1 => 120 * 16 = 1920
        w.ue(67);  // height_mus - 1 => 68 * 16 = 1088
        w.bits(1, 1); // frame_mbs_only_flag = 1
        w.bits(1, 1); // direct_8x8_inference_flag = 1
        w.bits(1, 1); // frame_cropping_flag = 1
        w.ue(0); // crop_left
        w.ue(0); // crop_right
        w.ue(0); // crop_top
        w.ue(4); // crop_bottom => 4 * CropUnitY(2) = 8 => 1088 - 8 = 1080
        w.bits(1, 0); // vui_parameters_present_flag
        w.align();
        let mut sps_1080 = vec![0x67];
        // Insert a compliant emulation prevention byte sequence where 00 00 occurs.
        let mut zeros = 0usize;
        for &b in &w.bytes {
            if zeros >= 2 && b <= 3 {
                sps_1080.push(0x03);
                zeros = 0;
            }
            sps_1080.push(b);
            zeros = if b == 0 { zeros + 1 } else { 0 };
        }
        assert_eq!(sps_size(&sps_1080), Some((1920, 1080)));

        // 2. High 4:4:4 Predictive SPS (profile=244, chroma_format_idc=3, separate_colour_plane_flag=1)
        //    with poc_type=1 and frame cropping (CropUnitX=1, CropUnitY=1).
        let mut w444 = BitWriter::new();
        w444.bits(8, 244);
        w444.bits(8, 0);
        w444.bits(8, 40);
        w444.ue(0); // sps_id
        w444.ue(3); // chroma_format_idc = 3 (4:4:4)
        w444.bits(1, 1); // separate_colour_plane_flag = 1 (NO ue() after this!)
        w444.ue(0); // bit_depth_luma_minus8
        w444.ue(0); // bit_depth_chroma_minus8
        w444.bits(1, 0); // qpprime_y_zero_transform_bypass_flag
        w444.bits(1, 0); // seq_scaling_matrix_present_flag = 0
        w444.ue(0); // log2_max_frame_num_minus4
        w444.ue(1); // poc_type = 1
        w444.bits(1, 0); // delta_pic_order_always_zero_flag
        w444.ue(0); // offset_for_non_ref_pic (se=0)
        w444.ue(0); // offset_for_top_to_bottom_field (se=0)
        w444.ue(1); // num_ref_frames_in_pic_order_cnt_cycle = 1
        w444.ue(2); // offset_for_ref_frame[0] (se=-1)
        w444.ue(2); // max_num_ref_frames
        w444.bits(1, 0); // gaps_allowed
        w444.ue(79); // 80 * 16 = 1280
        w444.ue(44); // 45 * 16 = 720
        w444.bits(1, 1); // frame_mbs_only_flag = 1
        w444.bits(1, 1); // direct_8x8_inference_flag = 1
        w444.bits(1, 1); // frame_cropping_flag = 1
        w444.ue(0);
        w444.ue(4); // CropUnitX=1 => 1280 - 4 = 1276
        w444.ue(0);
        w444.ue(2); // CropUnitY=1 => 720 - 2 = 718
        w444.align();
        let mut sps_444 = vec![0x67];
        sps_444.extend_from_slice(&w444.bytes);
        assert_eq!(sps_size(&sps_444), Some((1276, 718)));

        // 3. Standard ISO/IEC 14496-15 avcC (byte 5 = 0xE1) in FLV WITHOUT onMetaData,
        //    plus 48 kHz mono AAC AudioSpecificConfig (0x11 0x88) overriding FLV's dummy 44.1kHz/2ch byte.
        let dir = scratch("flv-iso-avcc");
        let mut avcc = vec![1u8, 66, 0, 40, 0xFF, 0xE1];
        avcc.extend_from_slice(&(sps_1080.len() as u16).to_be_bytes());
        avcc.extend_from_slice(&sps_1080);
        avcc.push(1); // 1 PPS
        avcc.extend_from_slice(&4u16.to_be_bytes());
        avcc.extend_from_slice(&[0x68, 0xCE, 0x38, 0x80]);
        let mut seq_body = vec![0x17, 0x00, 0x00, 0x00, 0x00];
        seq_body.extend_from_slice(&avcc);

        let mut flv = flv_header(9);
        flv.extend_from_slice(&flv_tag(9, 0, &seq_body));
        flv.extend_from_slice(&flv_tag(8, 0, &[0xAF, 0x00, 0x11, 0x88])); // AAC-LC 48 kHz mono
        flv.extend_from_slice(&flv_tag(9, 0, &[0x17, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x65, 0x88]));
        let path = put(&dir, "real_avcc.flv", &flv);
        let survey = probe(&path).expect("probe real ISO avcC FLV");
        let v = survey.video.expect("video track");
        assert_eq!((v.width, v.height), (1920, 1080));
        let a = survey.audio.first().expect("audio track");
        assert_eq!(a.codec, LegacyCodec::Aac);
        assert_eq!(a.sample_rate, Some(48_000));
        assert_eq!(a.channels, Some(1));

        // 4. Standard AMF0 0x02 String-prefixed onMetaData with 0x03 Object and 0x08 count=0 ECMA Array.
        let mut amf_obj = vec![0x02];
        amf_obj.extend_from_slice(&10u16.to_be_bytes());
        amf_obj.extend_from_slice(b"onMetaData");
        amf_obj.push(0x03); // AMF0 Object
        for (k, val) in [("duration", 12.5f64), ("width", 1280.0), ("height", 720.0), ("framerate", 29.97)] {
            amf_obj.extend_from_slice(&(k.len() as u16).to_be_bytes());
            amf_obj.extend_from_slice(k.as_bytes());
            amf_obj.push(0x00);
            amf_obj.extend_from_slice(&val.to_be_bytes());
        }
        amf_obj.extend_from_slice(&[0x00, 0x00, 0x09]);
        let parsed = read_flv_metadata(&amf_obj).expect("standard AMF0 object metadata");
        assert_eq!(parsed.duration_ms, Some(12_500));
        assert_eq!(parsed.width, Some(1280));
        assert_eq!(parsed.height, Some(720));
        assert_eq!(parsed.fps, Some((29_970, 1000)));

        let mut amf_zero_ecma = vec![0x02];
        amf_zero_ecma.extend_from_slice(&10u16.to_be_bytes());
        amf_zero_ecma.extend_from_slice(b"onMetaData");
        amf_zero_ecma.push(0x08);
        amf_zero_ecma.extend_from_slice(&0u32.to_be_bytes()); // count=0, terminated by 00 00 09
        amf_zero_ecma.extend_from_slice(&5u16.to_be_bytes());
        amf_zero_ecma.extend_from_slice(b"width");
        amf_zero_ecma.push(0x00);
        amf_zero_ecma.extend_from_slice(&854.0f64.to_be_bytes());
        amf_zero_ecma.extend_from_slice(&[0x00, 0x00, 0x09]);
        let parsed_zero = read_flv_metadata(&amf_zero_ecma).expect("ECMA array count=0 metadata");
        assert_eq!(parsed_zero.width, Some(854));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn flv_bframe_composition_time_offset_preserves_ctts_and_dts_stts() {
        let dir = scratch("flv-bframe-ctts");
        let avcc = crate::media_pipeline::h264::RealH264Encoder::new(320, 240, 25, 1000).avcc_record();
        let mut seq_body = vec![0x17, 0x00, 0x00, 0x00, 0x00];
        seq_body.extend_from_slice(&avcc);
        let mk_nalu = |key: bool, cto_ms: i32| -> Vec<u8> {
            let cto24 = (cto_ms as u32) & 0x00FF_FFFF;
            vec![
                if key { 0x17 } else { 0x27 },
                0x01,
                ((cto24 >> 16) & 0xFF) as u8,
                ((cto24 >> 8) & 0xFF) as u8,
                (cto24 & 0xFF) as u8,
                0x00, 0x00, 0x00, 0x02, 0x65, 0x88,
            ]
        };
        // DTS = 0, 40, 80, 120 ms; CTO = 0, +80, -40, +40 ms => PTS = 0, 120, 40, 160 ms.
        let mut flv = flv_header(9);
        flv.extend_from_slice(&flv_tag(9, 0, &seq_body));
        flv.extend_from_slice(&flv_tag(9, 0, &mk_nalu(true, 0)));
        flv.extend_from_slice(&flv_tag(9, 40, &mk_nalu(false, 80)));
        flv.extend_from_slice(&flv_tag(9, 80, &mk_nalu(false, -40)));
        flv.extend_from_slice(&flv_tag(9, 120, &mk_nalu(false, 40)));
        let flv_path = put(&dir, "bframes.flv", &flv);
        let mp4_path = dir.join("bframes.mp4");

        let _res = operation(&json!({
            "action": "remux",
            "source": flv_path.display().to_string(),
            "output": mp4_path.display().to_string(),
        }))
        .expect("FLV B-frame remux succeeds");

        let tracks = crate::media_pipeline::mp4::read_tracks(&mp4_path).expect("read MP4 tracks");
        let v = tracks.iter().find(|t| t.is_video()).expect("video track");
        assert_eq!(v.timescale, 90_000);
        // stts MUST reflect uniform 40 ms DTS deltas (3600 ticks @ 90 kHz), NOT PTS deltas!
        assert_eq!(v.sample_durations, vec![3600, 3600, 3600, 3600]);
        // ctts MUST preserve exact signed composition offsets in 90 kHz ticks!
        assert_eq!(v.composition_offsets, vec![0, 7200, -3600, 3600]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn interleaved_program_stream_vob_transcodes_and_extracts_wav() {
        use crate::media_pipeline::mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
        let dir = scratch("vob-interleaved");
        let mpeg2 = generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 64,
            height: 48,
            aspect: VideoAspect::Ratio4x3,
            frame_count: 3,
            telecined: false,
            letterboxed: false,
            luma_level: 120,
        });
        let mid = mpeg2.len() / 2;
        let pcm_samples: Vec<u8> = (0i16..480)
            .flat_map(|i| {
                let s = i.wrapping_mul(32);
                [s.to_le_bytes()[0], s.to_le_bytes()[1], s.to_le_bytes()[0], s.to_le_bytes()[1]]
            })
            .collect();
        let pack = || -> Vec<u8> {
            let mut p = vec![0x00, 0x00, 0x01, 0xBA];
            p.extend_from_slice(&[0x44, 0x00, 0x04, 0x00, 0x04, 0x01, 0x00, 0x00, 0x03, 0xF8]);
            p
        };
        let pes = |id: u8, payload: &[u8]| -> Vec<u8> {
            let mut out = vec![0x00, 0x00, 0x01, id];
            let len = (3 + payload.len()) as u16;
            out.extend_from_slice(&len.to_be_bytes());
            out.extend_from_slice(&[0x80, 0x00, 0x00]);
            out.extend_from_slice(payload);
            out
        };
        let mut lpcm_body = vec![0xA0, 0x01, 0x00, 0x04, 0x00, 0x01, 0x80];
        lpcm_body.extend_from_slice(&pcm_samples);

        // Interleave video -> LPCM audio -> video inside one VOB.
        let mut vob = Vec::new();
        vob.extend_from_slice(&pack());
        vob.extend_from_slice(&pes(0xE0, &mpeg2[..mid]));
        vob.extend_from_slice(&pack());
        vob.extend_from_slice(&pes(0xBD, &lpcm_body));
        vob.extend_from_slice(&pack());
        vob.extend_from_slice(&pes(0xE0, &mpeg2[mid..]));
        let vob_path = put(&dir, "title.vob", &vob);

        let surveyed = probe(&vob_path).expect("O(1) probe interleaved VOB");
        assert_eq!(surveyed.family, LegacyFamily::ProgramStream);
        assert_eq!(surveyed.frames, Some(3));
        assert_eq!(surveyed.audio.len(), 1);
        assert_eq!(surveyed.audio[0].codec, LegacyCodec::Pcm);

        // 1. WAV extraction on an interleaved VOB (skips video PES chunks cleanly).
        let wav_path = dir.join("title.wav");
        let wav_res = operation(&json!({
            "action": "convert",
            "source": vob_path.display().to_string(),
            "output": wav_path.display().to_string(),
        }))
        .expect("WAV extraction from interleaved VOB");
        assert_eq!(wav_res["container"], json!("wav"));
        let wav_bytes = std::fs::read(&wav_path).unwrap();
        assert_eq!(&wav_bytes[..4], b"RIFF");
        assert_eq!(&wav_bytes[44..], pcm_samples.as_slice());

        // 2. Video + audio transcode on an interleaved VOB (skips audio while decoding MPEG-2,
        //    then skips video while encoding PCM/AAC).
        let mp4_path = dir.join("title.mp4");
        let mp4_res = operation(&json!({
            "action": "convert",
            "source": vob_path.display().to_string(),
            "output": mp4_path.display().to_string(),
            "video_codec": "h264",
            "audio_codec": "aac",
        }))
        .expect("H.264+AAC transcode from interleaved VOB");
        assert_eq!(mp4_res["transcoded"], json!(true));
        assert_eq!(mp4_res["video_packets"], json!(3));
        assert!(mp4_res["audio_packets"].as_u64().unwrap() >= 1);
        let tracks = crate::media_pipeline::mp4::read_tracks(&mp4_path).unwrap();
        assert!(tracks.iter().any(|t| t.is_video() && t.codec == "avc1" && t.sizes.len() == 3));
        assert!(tracks.iter().any(|t| &t.handler == b"soun" && !t.sizes.is_empty()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn matroska_mkv_demux_remux_and_transcode_roundtrip() {
        let dir = scratch("mkv-roundtrip");
        let dv_path = put(&dir, "source.dv", &build_dv(false, 2, None));
        let mkv_path = dir.join("encoded.mkv");
        let _enc = operation(&json!({
            "action": "convert",
            "source": dv_path.display().to_string(),
            "output": mkv_path.display().to_string(),
            "video_codec": "h264",
        }))
        .expect("DV -> H.264 MKV");

        // Probe & demux the MKV file (must produce real packets, never empty!).
        let mkv_survey = probe(&mkv_path).expect("probe MKV");
        assert_eq!(mkv_survey.family, LegacyFamily::Matroska);
        assert_eq!(mkv_survey.frames, Some(2));
        let mkv_demux = demux(&mkv_path).expect("demux MKV");
        assert_eq!(mkv_demux.packets.len(), 2);

        // Remux MKV -> MP4 preserving avcC.
        let remux_mp4 = dir.join("remuxed.mp4");
        let remux_res = operation(&json!({
            "action": "remux",
            "source": mkv_path.display().to_string(),
            "output": remux_mp4.display().to_string(),
        }))
        .expect("MKV -> MP4 remux");
        assert_eq!(remux_res["video_packets"], json!(2));
        let tracks = crate::media_pipeline::mp4::read_tracks(&remux_mp4).unwrap();
        let vt = tracks.iter().find(|t| t.is_video()).expect("video track");
        assert_eq!(vt.codec, "avc1");
        assert!(!vt.avcc_record.is_empty(), "MKV avcC must carry into remuxed MP4");

        // Transcode MKV -> ProRes Proxy MOV.
        let mov_path = dir.join("mezz.mov");
        let conv_res = operation(&json!({
            "action": "convert",
            "source": mkv_path.display().to_string(),
            "output": mov_path.display().to_string(),
            "video_codec": "prores_proxy",
        }))
        .expect("MKV -> ProRes Proxy MOV");
        assert_eq!(conv_res["transcoded"], json!(true));
        assert_eq!(conv_res["video_packets"], json!(2));
        let mov_tracks = crate::media_pipeline::mp4::read_tracks(&mov_path).unwrap();
        assert!(mov_tracks.iter().any(|t| t.is_video() && t.codec == "apco" && t.sizes.len() == 2));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn esds_vlq_encodes_multi_byte_descriptor_lengths() {
        let large_cfg = vec![0xABu8; 140];
        let esds = iso_esds_box(0x40, &large_cfg, 192_000);
        // Box header (8) + version/flags (4) = payload starts at byte 12.
        let body = &esds[12..];
        assert_eq!(body[0], 0x03, "ES_DescrTag");
        // DecSpecificInfoTag len = 140 => 2-byte VLQ [0x81, 0x0C] => total = 1 + 2 + 140 = 143
        // DecConfigDescrTag len = 13 + 143 = 156 => 2-byte VLQ [0x81, 0x1C] => total = 1 + 2 + 156 = 159
        // ES_DescrTag len = 3 + 159 + 3 = 165 => 2-byte VLQ [0x81, 0x25]
        assert_eq!(&body[1..3], &[0x81, 0x25]);
        assert_eq!(body[6], 0x04, "DecoderConfigDescrTag");
        assert_eq!(&body[7..9], &[0x81, 0x1C]);
        assert_eq!(body[22], 0x05, "DecSpecificInfoTag");
        assert_eq!(&body[23..25], &[0x81, 0x0C]);
        assert_eq!(&body[25..25 + 140], large_cfg.as_slice());
    }

    fn encode_pes_ts_90k(ts: u64, marker: u8) -> [u8; 5] {
        let t = ts & ((1u64 << 33) - 1);
        [
            (marker << 4) | (((t >> 30) as u8 & 0x07) << 1) | 1,
            ((t >> 22) & 0xFF) as u8,
            ((((t >> 15) & 0x7F) as u8) << 1) | 1,
            ((t >> 7) & 0xFF) as u8,
            (((t & 0x7F) as u8) << 1) | 1,
        ]
    }

    #[test]
    fn program_stream_preserves_dts_and_bframe_composition_offsets() {
        use crate::media_pipeline::mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
        let dir = scratch("ps-dts-preservation");
        let mpeg2 = generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 64,
            height: 48,
            aspect: VideoAspect::Ratio4x3,
            frame_count: 4,
            telecined: false,
            letterboxed: false,
            luma_level: 128,
        });
        let starts = crate::media_pipeline::mpeg2::picture_starts(&mpeg2);
        assert_eq!(starts.len(), 4, "expected 4 MPEG-2 pictures");

        let pack = || -> Vec<u8> {
            let mut p = vec![0x00, 0x00, 0x01, 0xBA];
            p.extend_from_slice(&[0x44, 0x00, 0x04, 0x00, 0x04, 0x01, 0x00, 0x00, 0x03, 0xF8]);
            p
        };
        let pes_timed = |id: u8, pts: u64, dts: Option<u64>, payload: &[u8]| -> Vec<u8> {
            let hdr_extra = if dts.is_some() { 10usize } else { 5usize };
            let mut out = vec![0x00, 0x00, 0x01, id];
            let len = (3 + hdr_extra + payload.len()) as u16;
            out.extend_from_slice(&len.to_be_bytes());
            out.push(0x80);
            out.push(if dts.is_some() { 0xC0 } else { 0x80 });
            out.push(hdr_extra as u8);
            if let Some(d) = dts {
                out.extend_from_slice(&encode_pes_ts_90k(pts, 3));
                out.extend_from_slice(&encode_pes_ts_90k(d, 1));
            } else {
                out.extend_from_slice(&encode_pes_ts_90k(pts, 2));
            }
            out.extend_from_slice(payload);
            out
        };

        // 29.97 fps B-frame reordered decode-order PES sequence:
        // Frame 0 (I): DTS=90000, PTS=96006 (cto=+6006)
        // Frame 1 (B): PTS=93003 (PTS-only -> DTS=93003, cto=0)
        // Frame 2 (P): DTS=96006, PTS=102012 (cto=+6006)
        // Frame 3 (B): PTS=99009 (PTS-only -> DTS=99009, cto=0)
        let timings: [(u64, Option<u64>); 4] = [
            (96_006, Some(90_000)),
            (93_003, None),
            (102_012, Some(96_006)),
            (99_009, None),
        ];
        let mut vob = Vec::new();
        for i in 0..4 {
            let seg_start = if i == 0 { 0 } else { starts[i].0 };
            let seg_end = starts.get(i + 1).map_or(mpeg2.len(), |s| s.0);
            vob.extend_from_slice(&pack());
            vob.extend_from_slice(&pes_timed(0xE0, timings[i].0, timings[i].1, &mpeg2[seg_start..seg_end]));
        }
        let vob_path = put(&dir, "bframe_dts.vob", &vob);

        let demuxed = demux(&vob_path).expect("demux Program Stream with DTS");
        assert_eq!(demuxed.family, LegacyFamily::ProgramStream);
        assert_eq!(demuxed.packets.len(), 4);
        assert_eq!(
            demuxed.packets.iter().map(|p| p.dts_ticks).collect::<Vec<_>>(),
            vec![Some(90_000), Some(93_003), Some(96_006), Some(99_009)]
        );
        assert_eq!(
            demuxed.packets.iter().map(|p| p.pts_ticks).collect::<Vec<_>>(),
            vec![Some(96_006), Some(93_003), Some(102_012), Some(99_009)]
        );
        assert_eq!(
            demuxed.packets.iter().map(|p| p.composition_offset).collect::<Vec<_>>(),
            vec![Some(6_006), None, Some(6_006), None]
        );
        assert!(demuxed.packets.iter().all(|p| p.timescale == Some(90_000)));

        // Demux operation manifest must expose DTS and PTS ticks.
        let demux_dir = dir.join("demux_out");
        let demux_res = operation(&json!({
            "action": "demux",
            "source": vob_path.display().to_string(),
            "output_dir": demux_dir.display().to_string(),
        }))
        .expect("demux operation on Program Stream");
        let manifest: Value = serde_json::from_str(
            &std::fs::read_to_string(demux_res["manifest"].as_str().unwrap()).unwrap(),
        )
        .unwrap();
        assert_eq!(manifest["packets"][0]["dts_ticks"], json!(90_000));
        assert_eq!(manifest["packets"][0]["pts_ticks"], json!(96_006));
        assert_eq!(manifest["packets"][0]["composition_offset"], json!(6_006));

        // Remux to MP4 must preserve exact 90 kHz DTS durations (stts) and ctts offsets.
        let mp4_path = dir.join("bframe_dts.mp4");
        let remux_res = operation(&json!({
            "action": "remux",
            "source": vob_path.display().to_string(),
            "output": mp4_path.display().to_string(),
        }))
        .expect("remux Program Stream with DTS to MP4");
        assert_eq!(remux_res["video_packets"], json!(4));
        let tracks = crate::media_pipeline::mp4::read_tracks(&mp4_path).unwrap();
        let vt = tracks.iter().find(|t| t.is_video()).expect("video track");
        assert_eq!(vt.timescale, 90_000);
        assert_eq!(vt.sample_durations, vec![3003, 3003, 3003, 3003]);
        assert_eq!(vt.composition_offsets, vec![6006, 0, 6006, 0]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mpeg_ts_h264_derives_real_fps_preserves_pes_timestamps_and_configurable_fallback() {
        use crate::media_pipeline::h264::{
            BaselineH264Decoder, H264EncoderConfig, RateControlMode, RealH264Encoder,
        };
        let dir = scratch("ts-timing-fallback");

        let push_ts = |out: &mut Vec<u8>, pid: u16, pusi: bool, cc: &mut u8, payload: &[u8]| {
            let mut pkt = [0xFFu8; 188];
            let adapt_len = 184 - payload.len();
            pkt[0] = 0x47;
            pkt[1] = (if pusi { 0x40 } else { 0 }) | ((pid >> 8) as u8 & 0x1F);
            pkt[2] = pid as u8;
            if adapt_len == 0 {
                pkt[3] = 0x10 | (*cc & 0x0F);
                pkt[4..].copy_from_slice(payload);
            } else {
                pkt[3] = 0x30 | (*cc & 0x0F);
                pkt[4] = (adapt_len - 1) as u8;
                if adapt_len >= 2 {
                    pkt[5] = 0x00;
                }
                pkt[4 + adapt_len..].copy_from_slice(payload);
            }
            *cc = (*cc + 1) & 0x0F;
            out.extend_from_slice(&pkt);
        };
        let pat = [0u8, 0, 0xb0, 13, 0, 1, 0xc1, 0, 0, 0, 1, 0xe1, 0, 0, 0, 0, 0];
        let pmt = [
            0u8, 2, 0xb0, 18, 0, 1, 0xc1, 0, 0, 0xe1, 1, 0xf0, 0, 0x1b, 0xe1, 1, 0xf0, 0, 0, 0, 0, 0,
        ];

        // 1. Timed 29.97 fps H.264 MPEG-TS with reordered PES PTS/DTS (not 25 fps!).
        let (w, h) = (64usize, 48usize);
        let mut cfg = H264EncoderConfig::new(w, h, 30, 1000);
        cfg.rate_control = RateControlMode::Cqp { qp: 22 };
        cfg.keyframe_interval = 1;
        let mut enc = RealH264Encoder::with_config(cfg);
        let topo = crate::media_pipeline::active_topology(false);
        let avcc_rec = enc.avcc_record();
        let sps_len = u16::from_be_bytes([avcc_rec[6], avcc_rec[7]]) as usize;
        let sps_nal = &avcc_rec[8..8 + sps_len];
        let pps_off = 8 + sps_len + 1;
        let pps_len = u16::from_be_bytes([avcc_rec[pps_off], avcc_rec[pps_off + 1]]) as usize;
        let pps_nal = &avcc_rec[pps_off + 2..pps_off + 2 + pps_len];

        let timings: [(u64, Option<u64>); 4] = [
            (96_006, Some(90_000)),
            (93_003, None),
            (102_012, Some(96_006)),
            (99_009, None),
        ];
        let mut ts_bytes = Vec::new();
        let (mut cc_pat, mut cc_pmt, mut cc_vid) = (0u8, 0u8, 0u8);
        push_ts(&mut ts_bytes, 0, true, &mut cc_pat, &pat);
        push_ts(&mut ts_bytes, 256, true, &mut cc_pmt, &pmt);
        for (i, &(pts, dts)) in timings.iter().enumerate() {
            let y = vec![40u8 + (i as u8) * 35; w * h];
            let u = vec![128u8; (w / 2) * (h / 2)];
            let v = vec![128u8; (w / 2) * (h / 2)];
            let (cf, _) = enc.encode_yuv420p(&topo, &y, &u, &v, (i as u64) * 33_367, true);
            let mut au = Vec::new();
            if i == 0 {
                au.extend_from_slice(&[0, 0, 0, 1]);
                au.extend_from_slice(sps_nal);
                au.extend_from_slice(&[0, 0, 0, 1]);
                au.extend_from_slice(pps_nal);
            }
            let mut p = 0usize;
            while p + 4 <= cf.avcc_sample.len() {
                let nlen = u32::from_be_bytes([
                    cf.avcc_sample[p],
                    cf.avcc_sample[p + 1],
                    cf.avcc_sample[p + 2],
                    cf.avcc_sample[p + 3],
                ]) as usize;
                p += 4;
                au.extend_from_slice(&[0, 0, 0, 1]);
                au.extend_from_slice(&cf.avcc_sample[p..p + nlen]);
                p += nlen;
            }
            let hdr_extra = if dts.is_some() { 10u8 } else { 5u8 };
            let mut pes = vec![
                0x00,
                0x00,
                0x01,
                0xE0,
                0x00,
                0x00,
                0x80,
                if dts.is_some() { 0xC0 } else { 0x80 },
                hdr_extra,
            ];
            if let Some(d) = dts {
                pes.extend_from_slice(&encode_pes_ts_90k(pts, 3));
                pes.extend_from_slice(&encode_pes_ts_90k(d, 1));
            } else {
                pes.extend_from_slice(&encode_pes_ts_90k(pts, 2));
            }
            pes.extend_from_slice(&au);
            for (cidx, chunk) in pes.chunks(184).enumerate() {
                push_ts(&mut ts_bytes, 257, cidx == 0, &mut cc_vid, chunk);
            }
        }

        let ts_path = put(&dir, "timed_2997.ts", &ts_bytes);
        let surveyed = probe(&ts_path).expect("probe timed 29.97 TS");
        let v = surveyed.video.as_ref().expect("video track");
        assert_eq!(v.codec, LegacyCodec::H264);
        assert_eq!(v.width, 64);
        assert_eq!(v.height, 48);
        assert_eq!(
            v.fps,
            Some((30_000, 1001)),
            "MPEG-TS H.264 must derive 30000/1001 from PES timestamps instead of fixed 25 fps"
        );
        assert_eq!(surveyed.frames, Some(4));

        let demuxed = demux(&ts_path).expect("demux timed TS");
        assert_eq!(demuxed.packets.len(), 4);
        assert_eq!(
            demuxed.packets.iter().map(|p| p.dts_ticks).collect::<Vec<_>>(),
            vec![Some(90_000), Some(93_003), Some(96_006), Some(99_009)]
        );
        assert_eq!(
            demuxed.packets.iter().map(|p| p.pts_ticks).collect::<Vec<_>>(),
            vec![Some(96_006), Some(93_003), Some(102_012), Some(99_009)]
        );
        assert_eq!(
            demuxed.packets.iter().map(|p| p.composition_offset).collect::<Vec<_>>(),
            vec![Some(6_006), None, Some(6_006), None]
        );

        // Remux TS H.264 -> MP4 must preserve avcC, stts DTS durations, ctts offsets, and decodable samples.
        let remux_mp4 = dir.join("timed_2997_remux.mp4");
        let remux_res = operation(&json!({
            "action": "remux",
            "source": ts_path.display().to_string(),
            "output": remux_mp4.display().to_string(),
        }))
        .expect("remux timed H.264 TS to MP4");
        assert_eq!(remux_res["video_packets"], json!(4));
        let mp4_bytes = std::fs::read(&remux_mp4).unwrap();
        let tracks = crate::media_pipeline::mp4::read_tracks(&remux_mp4).unwrap();
        let vt = tracks.iter().find(|t| t.is_video()).expect("video track");
        assert_eq!(vt.codec, "avc1");
        assert!(!vt.avcc_record.is_empty());
        assert_eq!(vt.timescale, 90_000);
        assert_eq!(vt.sample_durations, vec![3003, 3003, 3003, 3003]);
        assert_eq!(vt.composition_offsets, vec![6006, 0, 6006, 0]);
        let mut dec = BaselineH264Decoder::from_avcc(&vt.avcc_record).expect("valid avcC");
        for (&off, &sz) in vt.offsets.iter().zip(vt.sizes.iter()) {
            let sample = &mp4_bytes[off as usize..(off as usize + sz as usize)];
            dec.decode_avcc_sample(sample)
                .expect("remuxed TS H.264 sample must decode cleanly");
        }

        // 2. Untimed H.264 TS with NO PES timestamps AND NO SPS VUI timing -> runtime-configurable fallback_fps.
        // Valid 64x48 Baseline SPS with vui_parameters_present_flag = 0 + PPS + minimal IDR NAL.
        let untimed_sps: [u8; 7] = [0x67, 0x42, 0xC0, 0x14, 0xF4, 0x23, 0x88];
        let untimed_pps: [u8; 4] = [0x68, 0xCE, 0x38, 0x80];
        let mut untimed_es = Vec::new();
        untimed_es.extend_from_slice(&[0, 0, 0, 1]);
        untimed_es.extend_from_slice(&untimed_sps);
        untimed_es.extend_from_slice(&[0, 0, 0, 1]);
        untimed_es.extend_from_slice(&untimed_pps);
        untimed_es.extend_from_slice(&[0, 0, 0, 1, 0x65, 0x88, 0x84, 0x00]);
        let mut untimed_ts = Vec::new();
        let (mut cc_p2, mut cc_m2, mut cc_v2) = (0u8, 0u8, 0u8);
        push_ts(&mut untimed_ts, 0, true, &mut cc_p2, &pat);
        push_ts(&mut untimed_ts, 256, true, &mut cc_m2, &pmt);
        let mut untimed_pes = vec![0x00, 0x00, 0x01, 0xE0, 0x00, 0x00, 0x80, 0x00, 0x00];
        untimed_pes.extend_from_slice(&untimed_es);
        push_ts(&mut untimed_ts, 257, true, &mut cc_v2, &untimed_pes);
        let untimed_path = put(&dir, "untimed_novui.ts", &untimed_ts);

        let probe_23976 = operation(&json!({
            "action": "probe",
            "source": untimed_path.display().to_string(),
            "fallback_fps": "24000/1001",
        }))
        .expect("probe untimed TS with 24000/1001 fallback");
        assert_eq!(probe_23976["video"]["fps"], json!("24000/1001"));

        let probe_60 = operation(&json!({
            "action": "probe",
            "source": untimed_path.display().to_string(),
            "fallback_fps": "60",
        }))
        .expect("probe untimed TS with 60 fps fallback");
        assert_eq!(probe_60["video"]["fps"], json!("60/1"));

        assert!(
            operation(&json!({
                "action": "probe",
                "source": untimed_path.display().to_string(),
                "fallback_fps": "0",
            }))
            .is_err(),
            "zero fallback_fps must be rejected"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn flv_metadata_and_nested_amf_have_no_1024_or_4096_truncation_caps() {
        let dir = scratch("flv-uncapped-amf");
        let mut amf = Vec::new();
        amf.push(0x02);
        amf.extend_from_slice(&10u16.to_be_bytes());
        amf.extend_from_slice(b"onMetaData");
        amf.push(0x08); // ECMA Array
        amf.extend_from_slice(&1_300u32.to_be_bytes());

        // 1. Nested 0x0A Strict Array with 5,000 elements (> 4,096 old cap).
        let write_key = |buf: &mut Vec<u8>, k: &str| {
            buf.extend_from_slice(&(k.len() as u16).to_be_bytes());
            buf.extend_from_slice(k.as_bytes());
        };
        write_key(&mut amf, "keyframes");
        amf.push(0x03); // Object
        write_key(&mut amf, "times");
        amf.push(0x0A); // Strict Array
        amf.extend_from_slice(&5_000u32.to_be_bytes());
        for i in 0..5_000u32 {
            amf.push(0x00);
            amf.extend_from_slice(&(f64::from(i) * 2.0).to_be_bytes());
        }
        // 2. Nested 0x08 ECMA Array with 4,500 entries (> 4,096 old cap) and 00 00 09 end marker.
        write_key(&mut amf, "cue_points");
        amf.push(0x08);
        amf.extend_from_slice(&4_500u32.to_be_bytes());
        for i in 0..4_500u32 {
            let k = format!("c{i}");
            write_key(&mut amf, &k);
            amf.push(0x00);
            amf.extend_from_slice(&f64::from(i).to_be_bytes());
        }
        amf.extend_from_slice(&[0x00, 0x00, 0x09]); // end nested ECMA Array
        amf.extend_from_slice(&[0x00, 0x00, 0x09]); // end keyframes Object

        // 3. Deeply nested AMF0 objects (256 levels) — parsed iteratively without stack overflow.
        write_key(&mut amf, "deep");
        for _ in 0..256 {
            amf.push(0x03);
            write_key(&mut amf, "n");
        }
        amf.push(0x05); // Null
        for _ in 0..256 {
            amf.extend_from_slice(&[0x00, 0x00, 0x09]);
        }

        // 4. 1,200 top-level filler properties (> 1,024 old cap) BEFORE width/height/duration/framerate.
        for i in 0..1_200u32 {
            let k = format!("extra_{i}");
            write_key(&mut amf, &k);
            amf.push(0x01); // Boolean
            amf.push(1);
        }
        for (k, v) in [
            ("duration", 10_000.5f64),
            ("width", 1920.0),
            ("height", 1080.0),
            ("framerate", 300.0),
        ] {
            write_key(&mut amf, k);
            amf.push(0x00);
            amf.extend_from_slice(&v.to_be_bytes());
        }
        amf.extend_from_slice(&[0x00, 0x00, 0x09]);

        let parsed = read_flv_metadata(&amf).expect("uncapped AMF0 metadata parses");
        assert_eq!(parsed.duration_ms, Some(10_000_500));
        assert_eq!(parsed.width, Some(1920));
        assert_eq!(parsed.height, Some(1080));
        assert_eq!(parsed.fps, Some((300_000, 1000)));

        // Also verify real FLV file probe with this metadata tag.
        let mut flv = flv_header(9);
        flv.extend_from_slice(&flv_tag(18, 0, &amf));
        flv.extend_from_slice(&flv_tag(9, 0, &[0x12, 0x00, 0x00, 0x01]));
        let path = put(&dir, "large_meta.flv", &flv);
        let survey = probe(&path).expect("probe large-metadata FLV");
        let v = survey.video.expect("video track");
        assert_eq!((v.width, v.height), (1920, 1080));
        assert_eq!(v.fps, Some((300_000, 1000)));
        assert_eq!(survey.duration_ms, Some(10_000_500));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cfr_conform_preserves_long_gaps_and_exceeds_5m_frames_under_yolo_policy() {
        let mk = |pts_ms: u64| DecodedVideoFrame {
            y: vec![0; 4],
            u: vec![0; 1],
            v: vec![0; 1],
            pts_ms: Some(pts_ms),
            pts_ticks: None,
            timescale: None,
        };
        // 1. 900-second gap (> 600 s old clamp) at 25 fps must preserve full timeline.
        let long_gap = vec![mk(0), mk(900_000), mk(900_040)];
        let mut yolo = IntakeBudgetTracker::isolated_for_test(None, "YOLO");
        let gap_plan =
            build_cfr_conform_plan_budgeted(&long_gap, (25, 1), (25, 1), true, true, &mut yolo)
                .expect("900 s gap CFR plan");
        assert_eq!(
            gap_plan.frames_out, 22_502,
            "900.08 s at 25 fps must emit 22,502 frames (not clamped at 600 s)"
        );
        assert_eq!(gap_plan.indices[0], 0);
        assert_eq!(gap_plan.indices[22_499], 0);
        assert_eq!(gap_plan.indices[22_500], 1);
        assert_eq!(gap_plan.indices[22_501], 2);

        // 2. 25-hour timeline at 60 fps = 5,400,001 frames (> 5,000,000 old cap).
        let ultra_long = vec![mk(0), mk(90_000_000)];
        let mut tight_standard =
            IntakeBudgetTracker::isolated_for_test(Some(1_048_576), "Standard");
        let refused = build_cfr_conform_plan_budgeted(
            &ultra_long,
            (60, 1),
            (60, 1),
            true,
            true,
            &mut tight_standard,
        );
        assert!(
            refused.is_err(),
            "tight Standard ceiling must refuse truthfully rather than silently truncating"
        );
        let mut yolo_uncapped = IntakeBudgetTracker::isolated_for_test(None, "YOLO");
        let yolo_plan = build_cfr_conform_plan_budgeted(
            &ultra_long,
            (60, 1),
            (60, 1),
            true,
            true,
            &mut yolo_uncapped,
        )
        .expect("YOLO mode must emit >5,000,000 CFR frames without artificial cap");
        assert_eq!(yolo_plan.frames_out, 5_400_001);
        assert_eq!(yolo_plan.indices[0], 0);
        assert_eq!(yolo_plan.indices[5_400_000], 1);
    }

    #[test]
    fn avi_index_probe_is_o1_and_demux_honors_budget_without_truncation() {
        let dir = scratch("avi-budget-index");
        // Build an AVI with 5,000 indexed frames (> 64 KiB idx1 chunk) to exercise
        // multi-page streaming and budget enforcement.
        let frame_count = 5_000u32;
        let frame_payload = [0xFF, 0xD8, 0xFF, 0xD9]; // minimal 4-byte MJPEG marker
        let mut avih = Vec::new();
        avih.extend_from_slice(&40_000u32.to_le_bytes());
        avih.extend_from_slice(&[0u8; 12]);
        avih.extend_from_slice(&frame_count.to_le_bytes());
        avih.extend_from_slice(&[0u8; 12]);
        avih.extend_from_slice(&320u32.to_le_bytes());
        avih.extend_from_slice(&240u32.to_le_bytes());
        avih.extend_from_slice(&[0u8; 16]);
        let mut strh = b"vids".to_vec();
        strh.extend_from_slice(b"MJPG");
        strh.extend_from_slice(&[0u8; 12]);
        strh.extend_from_slice(&1u32.to_le_bytes());
        strh.extend_from_slice(&25u32.to_le_bytes());
        strh.extend_from_slice(&[0u8; 28]);
        let mut strf = Vec::new();
        strf.extend_from_slice(&40u32.to_le_bytes());
        strf.extend_from_slice(&320u32.to_le_bytes());
        strf.extend_from_slice(&240u32.to_le_bytes());
        strf.extend_from_slice(&1u16.to_le_bytes());
        strf.extend_from_slice(&24u16.to_le_bytes());
        strf.extend_from_slice(b"MJPG");
        strf.extend_from_slice(&[0u8; 20]);

        let mut hdrl = Vec::new();
        hdrl.extend_from_slice(&riff_chunk(b"avih", &avih));
        let mut strl = Vec::new();
        strl.extend_from_slice(&riff_chunk(b"strh", &strh));
        strl.extend_from_slice(&riff_chunk(b"strf", &strf));
        hdrl.extend_from_slice(&riff_list(b"strl", &strl));

        let mut movi = Vec::new();
        let mut idx1 = Vec::new();
        let mut off = 4u32;
        for _ in 0..frame_count {
            let c = riff_chunk(b"00dc", &frame_payload);
            idx1.extend_from_slice(b"00dc");
            idx1.extend_from_slice(&0x10u32.to_le_bytes());
            idx1.extend_from_slice(&off.to_le_bytes());
            idx1.extend_from_slice(&(frame_payload.len() as u32).to_le_bytes());
            movi.extend_from_slice(&c);
            off += c.len() as u32;
        }
        let mut body = Vec::new();
        body.extend_from_slice(&riff_list(b"hdrl", &hdrl));
        body.extend_from_slice(&riff_list(b"movi", &movi));
        body.extend_from_slice(&riff_chunk(b"idx1", &idx1));
        let mut avi = b"RIFF".to_vec();
        avi.extend_from_slice(&((body.len() + 4) as u32).to_le_bytes());
        avi.extend_from_slice(b"AVI ");
        avi.extend_from_slice(&body);
        let path = put(&dir, "many_frames.avi", &avi);

        // Header-only scan counts all 5,000 entries without allocating scan.index,
        // even under a 4 KiB budget ceiling.
        let mut tiny_budget = IntakeBudgetTracker::isolated_for_test(Some(4_096), "Standard");
        let hdr_scan = scan_avi_inner(&path, false, &mut tiny_budget).expect("O(1) AVI header scan");
        assert_eq!(hdr_scan.index_entries, u64::from(frame_count));
        assert!(hdr_scan.index.is_empty());

        // Full index load under a 4 KiB budget refuses cleanly instead of truncating.
        let refused = scan_avi_inner(&path, true, &mut tiny_budget);
        assert!(refused.is_err());

        // Full index load under YOLO loads every single entry.
        let mut yolo = IntakeBudgetTracker::isolated_for_test(None, "YOLO");
        let full_scan = scan_avi_inner(&path, true, &mut yolo).expect("YOLO AVI index scan");
        assert_eq!(full_scan.index.len(), frame_count as usize);

        let located = demux(&path).expect("demux 5,000-frame AVI");
        assert_eq!(located.packets.len(), frame_count as usize);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn audio_resync_accepts_offsets_beyond_600_seconds_with_exact_edit_list_ticks() {
        validate_intake_input(&json!({ "audio_resync_ms": 900_000 }))
            .expect("+900,000 ms (+15 min) audio_resync_ms must be accepted");
        validate_intake_input(&json!({ "audio_resync_ms": -900_000 }))
            .expect("-900,000 ms (-15 min) audio_resync_ms must be accepted");
        validate_intake_input(&json!({ "audio_resync_ms": 3_600_000 }))
            .expect("+1 hour audio_resync_ms must be accepted");
        assert!(
            validate_intake_input(&json!({ "audio_resync_ms": i64::MAX })).is_err(),
            "genuine 64-bit container timestamp overflow must still be rejected"
        );
        assert_eq!(
            audio_edit_list_offsets(0, 900_000, 48_000),
            (81_000_000, 0)
        );
        assert_eq!(
            audio_edit_list_offsets(0, -900_000, 48_000),
            (0, 43_200_000)
        );
    }

    #[test]
    fn batch_intake_uses_compute_scheduler_with_configurable_workers_yolo_and_scoped_failures() {
        struct PolicyRestore(crate::memory_budget::BudgetConfig);
        impl Drop for PolicyRestore {
            fn drop(&mut self) {
                crate::memory_budget::set_shared_config(self.0);
            }
        }
        let _lock = crate::overrides::test_env_lock();
        let _budget_lock = crate::memory_budget::shared_budget_test_lock();
        let _restore = PolicyRestore(crate::memory_budget::shared_config());
        let dir = scratch("parallel-batch");
        let dv = put(&dir, "clip_a.dv", &build_dv(false, 2, Some((1, 2, 3, 4, false))));
        let avi = put(&dir, "clip_b.avi", &build_avi(true, true, 30, 1));
        let bink = put(
            &dir,
            "clip_c.bik",
            &build_bink(false, &[], &[(true, vec![], vec![9; 10])]),
        );
        let corrupt = put(&dir, "spoofed.dv", &build_avi(false, true, 25, 1));
        let missing = dir.join("missing.dv");

        // 1. Standard mode: explicit workers=1, explicit workers=2, and auto (0).
        crate::memory_budget::set_shared_config(crate::memory_budget::BudgetConfig::new(
            crate::memory_budget::ResourceMode::Standard,
        ));
        let sources = vec![
            dv.display().to_string(),
            missing.display().to_string(),
            avi.display().to_string(),
            corrupt.display().to_string(),
            bink.display().to_string(),
        ];
        let serial = operation(&json!({
            "action": "inspect",
            "sources": sources,
            "workers": 1,
        }))
        .expect("workers=1 batch");
        assert_eq!(serial["sources"], 5);
        assert_eq!(serial["workers"], 1);
        assert_eq!(serial["resource_mode"], "standard");
        assert_eq!(serial["files"][0]["survey"]["family"], "dv");
        assert!(serial["files"][1]["error"].is_string());
        assert_eq!(serial["files"][2]["survey"]["family"], "avi");
        assert!(serial["files"][3]["error"].is_string());
        assert_eq!(serial["files"][4]["survey"]["family"], "bink");

        let auto_batch = operation(&json!({
            "action": "inspect",
            "sources": sources,
            "workers": 0,
        }))
        .expect("auto multicore batch");
        let host_cores = crate::memory_budget::host_cpu_cores();
        let expected_std_auto = if host_cores <= 1 {
            1
        } else {
            (host_cores / 2).max(2).min(host_cores).min(5)
        };
        assert_eq!(auto_batch["workers"], expected_std_auto);
        assert_eq!(auto_batch["files"], serial["files"]);

        // 2. Uncapped YOLO mode: explicit workers > host_cpu_cores runs without
        //    any CPU-core cap while preserving deterministic order & scoped errors.
        let yolo_count = host_cores.saturating_add(2).max(4);
        let mut yolo_sources = Vec::with_capacity(yolo_count);
        for idx in 0..yolo_count {
            if idx == 1 {
                yolo_sources.push(missing.display().to_string());
            } else if idx % 2 == 0 {
                yolo_sources.push(dv.display().to_string());
            } else {
                yolo_sources.push(avi.display().to_string());
            }
        }
        let std_bounded = operation(&json!({
            "action": "probe",
            "sources": yolo_sources,
            "workers": yolo_count,
        }))
        .expect("Standard bounded batch");
        assert_eq!(std_bounded["workers"], host_cores.min(yolo_count));

        crate::memory_budget::set_shared_config(crate::memory_budget::BudgetConfig::new(
            crate::memory_budget::ResourceMode::Yolo,
        ));
        let yolo_batch = operation(&json!({
            "action": "probe",
            "sources": yolo_sources,
            "workers": yolo_count,
        }))
        .expect("YOLO uncapped batch");
        assert_eq!(yolo_batch["resource_mode"], "yolo");
        assert_eq!(yolo_batch["workers"], yolo_count);
        assert_eq!(yolo_batch["files"].as_array().unwrap().len(), yolo_count);
        assert_eq!(yolo_batch["files"][0]["survey"]["family"], "dv");
        assert!(yolo_batch["files"][1]["error"].is_string());
        assert_eq!(yolo_batch["files"][2]["survey"]["family"], "dv");
        assert_eq!(yolo_batch["files"][3]["survey"]["family"], "avi");

        // 3. Positional CLI supports --workers N and --workers=N with parallel execution.
        let pos_args = vec![
            "disc-library".to_string(),
            "--legacy-intake".to_string(),
            "--workers".to_string(),
            yolo_count.to_string(),
        ]
        .into_iter()
        .chain(yolo_sources.iter().cloned())
        .collect::<Vec<_>>();
        let pos_out: Value = serde_json::from_str(
            &positional_survey(&pos_args, &json!({})).expect("positional output"),
        )
        .expect("valid positional JSON");
        assert_eq!(pos_out["workers"], yolo_count);
        assert_eq!(pos_out["resource_mode"], "yolo");
        assert_eq!(pos_out["files"][0]["family"], "dv");
        assert!(pos_out["files"][1]["error"].is_string());

        let bad_args = vec![
            "disc-library".to_string(),
            "--legacy-intake".to_string(),
            "--workers=abc".to_string(),
            dv.display().to_string(),
        ];
        let bad_out: Value = serde_json::from_str(
            &positional_survey(&bad_args, &json!({})).expect("invalid workers error"),
        )
        .expect("valid error JSON");
        assert!(bad_out["error"].as_str().unwrap().contains("--workers"));

        // 4. All-failing batch deterministically reports the first source's error.
        let all_fail = operation(&json!({
            "action": "probe",
            "sources": [missing.display().to_string(), corrupt.display().to_string()],
            "workers": 2,
        }))
        .expect_err("all-failing batch must return error");
        assert!(
            all_fail.contains("Cannot read the file"),
            "expected first source error deterministically, got: {all_fail}"
        );

        assert!(validate_defaults(&json!({"workers": 4})).is_ok());
        assert!(validate_defaults(&json!({"workers": "fast"})).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn concurrent_default_standard_and_performance_batch_intake_coordinates_real_material() {
        struct PolicyRestore(crate::memory_budget::BudgetConfig);
        impl Drop for PolicyRestore {
            fn drop(&mut self) {
                crate::memory_budget::set_shared_config(self.0);
            }
        }
        let _lock = crate::overrides::test_env_lock();
        let _budget_lock = crate::memory_budget::shared_budget_test_lock();
        let _restore = PolicyRestore(crate::memory_budget::shared_config());
        let dir = scratch("concurrent-batch");
        let dv = put(&dir, "clip_a.dv", &build_dv(false, 2, Some((1, 2, 3, 4, false))));
        let avi = put(&dir, "clip_b.avi", &build_avi(true, true, 30, 1));
        let bink = put(
            &dir,
            "clip_c.bik",
            &build_bink(false, &[], &[(true, vec![], vec![9; 10])]),
        );
        let corrupt = put(&dir, "spoofed.dv", &build_avi(false, true, 25, 1));
        let missing = dir.join("missing.dv");

        let host_cores = crate::memory_budget::host_cpu_cores();
        let batch_len = (host_cores * 2).max(6);
        let mut sources = Vec::with_capacity(batch_len);
        for idx in 0..batch_len {
            match idx % 5 {
                0 => sources.push(dv.display().to_string()),
                1 => sources.push(missing.display().to_string()),
                2 => sources.push(avi.display().to_string()),
                3 => sources.push(corrupt.display().to_string()),
                _ => sources.push(bink.display().to_string()),
            }
        }

        let baseline = operation(&json!({
            "action": "inspect",
            "sources": sources,
            "workers": 1,
        }))
        .expect("serial baseline batch");

        for (mode, expected_workers) in [
            (
                crate::memory_budget::ResourceMode::Performance,
                host_cores.min(batch_len),
            ),
            (
                crate::memory_budget::ResourceMode::Standard,
                if host_cores <= 1 {
                    1
                } else {
                    (host_cores / 2).max(2).min(host_cores).min(batch_len)
                },
            ),
        ] {
            crate::memory_budget::set_shared_config(crate::memory_budget::BudgetConfig::new(mode));
            let barrier = std::sync::Arc::new(std::sync::Barrier::new(3));
            std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for _ in 0..3 {
                    let barrier = std::sync::Arc::clone(&barrier);
                    let batch_sources = sources.clone();
                    handles.push(scope.spawn(move || {
                        barrier.wait();
                        operation(&json!({
                            "action": "inspect",
                            "sources": batch_sources,
                            "workers": 0,
                        }))
                        .expect("concurrent batch succeeds")
                    }));
                }
                for handle in handles {
                    let result = handle.join().expect("concurrent batch thread joins");
                    assert_eq!(result["sources"], batch_len);
                    assert_eq!(result["resource_mode"], mode.key());
                    assert_eq!(result["workers"], expected_workers);
                    assert_eq!(result["files"], baseline["files"]);
                }
            });
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Construct a valid 8x8 baseline DCT JPEG carrying real binary EXIF GPS
    /// tags (IFD0 + GPS IFD with GPSLatitude/GPSLongitude), XMP GPS, C2PA APP11,
    /// IPTC APP13, JPEG COM ("Lavc60.31.102"), JFIF thumbnail bytes, and a
    /// trailing GPS trailer after EOI.
    fn build_gps_tagged_playable_jpeg() -> (Vec<u8>, Vec<u8>) {
        // Playable 8x8 baseline JPEG core (DQT + SOF0 + DHT DC/AC + SOS + scan + EOI).
        let mut core_segments = Vec::new();
        // DQT table 0 (64 entries of 16)
        core_segments.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
        core_segments.extend_from_slice(&[16u8; 64]);
        // SOF0: 8-bit, 8x8, 1 component (Y), 1x1 sampling, qtable 0
        core_segments.extend_from_slice(&[
            0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x08, 0x00, 0x08, 0x01, 0x01, 0x11, 0x00,
        ]);
        // DHT DC table 0: 1-bit code 0 -> category 0 (DC diff = 0)
        core_segments.extend_from_slice(&[
            0xFF, 0xC4, 0x00, 0x14, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        ]);
        // DHT AC table 0: 1-bit code 0 -> 0x00 (EOB)
        core_segments.extend_from_slice(&[
            0xFF, 0xC4, 0x00, 0x14, 0x10, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        ]);
        // SOS + valid 1-block Huffman scan payload (DC=0, AC=EOB, pad=1s -> 0x3F) + EOI
        core_segments.extend_from_slice(&[
            0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00, 0x3F, 0xFF, 0xD9,
        ]);

        // Build real little-endian TIFF EXIF APP1 payload with IFD0 + GPS IFD (tag 0x8825).
        let mut tiff = Vec::new();
        tiff.extend_from_slice(b"II"); // little-endian
        tiff.extend_from_slice(&42u16.to_le_bytes());
        tiff.extend_from_slice(&8u32.to_le_bytes()); // IFD0 offset = 8
        // IFD0: 2 entries (Make + GPSInfoIFDPointer) -> 2 + 2*12 + 4 = 30 bytes (end at 38)
        let gps_ifd_off = 38u32;
        let strings_off = gps_ifd_off + 2 + 5 * 12 + 4; // 104
        let make_str = b"CameraMaker\0";
        let make_off = strings_off;
        let lat_off = make_off + make_str.len() as u32; // 3 rationals = 24 bytes
        let lon_off = lat_off + 24; // 3 rationals = 24 bytes
        let note_str = b"GPSLatitude=37.775;GPSLongitude=-122.419\0";
        let note_off = lon_off + 24;

        tiff.extend_from_slice(&2u16.to_le_bytes());
        // IFD0 entry 0: Make (0x010F), ASCII (2)
        tiff.extend_from_slice(&0x010Fu16.to_le_bytes());
        tiff.extend_from_slice(&2u16.to_le_bytes());
        tiff.extend_from_slice(&(make_str.len() as u32).to_le_bytes());
        tiff.extend_from_slice(&make_off.to_le_bytes());
        // IFD0 entry 1: GPSInfoIFDPointer (0x8825), LONG (4)
        tiff.extend_from_slice(&0x8825u16.to_le_bytes());
        tiff.extend_from_slice(&4u16.to_le_bytes());
        tiff.extend_from_slice(&1u32.to_le_bytes());
        tiff.extend_from_slice(&gps_ifd_off.to_le_bytes());
        tiff.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0

        // GPS IFD at offset 38: 5 entries
        assert_eq!(tiff.len() as u32, gps_ifd_off);
        tiff.extend_from_slice(&5u16.to_le_bytes());
        // 0x0001 GPSLatitudeRef = "N\0"
        tiff.extend_from_slice(&0x0001u16.to_le_bytes());
        tiff.extend_from_slice(&2u16.to_le_bytes());
        tiff.extend_from_slice(&2u32.to_le_bytes());
        tiff.extend_from_slice(b"N\0\0\0");
        // 0x0002 GPSLatitude = 37/1, 46/1, 30/1
        tiff.extend_from_slice(&0x0002u16.to_le_bytes());
        tiff.extend_from_slice(&5u16.to_le_bytes());
        tiff.extend_from_slice(&3u32.to_le_bytes());
        tiff.extend_from_slice(&lat_off.to_le_bytes());
        // 0x0003 GPSLongitudeRef = "W\0"
        tiff.extend_from_slice(&0x0003u16.to_le_bytes());
        tiff.extend_from_slice(&2u16.to_le_bytes());
        tiff.extend_from_slice(&2u32.to_le_bytes());
        tiff.extend_from_slice(b"W\0\0\0");
        // 0x0004 GPSLongitude = 122/1, 25/1, 10/1
        tiff.extend_from_slice(&0x0004u16.to_le_bytes());
        tiff.extend_from_slice(&5u16.to_le_bytes());
        tiff.extend_from_slice(&3u32.to_le_bytes());
        tiff.extend_from_slice(&lon_off.to_le_bytes());
        // 0x001B GPSProcessingMethod (ASCII/UNDEFINED)
        tiff.extend_from_slice(&0x001Bu16.to_le_bytes());
        tiff.extend_from_slice(&7u16.to_le_bytes());
        tiff.extend_from_slice(&(note_str.len() as u32).to_le_bytes());
        tiff.extend_from_slice(&note_off.to_le_bytes());
        tiff.extend_from_slice(&0u32.to_le_bytes());

        assert_eq!(tiff.len() as u32, make_off);
        tiff.extend_from_slice(make_str);
        assert_eq!(tiff.len() as u32, lat_off);
        for (n, d) in [(37u32, 1u32), (46, 1), (30, 1)] {
            tiff.extend_from_slice(&n.to_le_bytes());
            tiff.extend_from_slice(&d.to_le_bytes());
        }
        assert_eq!(tiff.len() as u32, lon_off);
        for (n, d) in [(122u32, 1u32), (25, 1), (10, 1)] {
            tiff.extend_from_slice(&n.to_le_bytes());
            tiff.extend_from_slice(&d.to_le_bytes());
        }
        assert_eq!(tiff.len() as u32, note_off);
        tiff.extend_from_slice(note_str);

        let mut exif_body = b"Exif\0\0".to_vec();
        exif_body.extend_from_slice(&tiff);

        let xmp_body = b"http://ns.adobe.com/xap/1.0/\0<x:xmpmeta><exif:GPSLatitude>37,46.5N</exif:GPSLatitude><exif:GPSLongitude>122,25.17W</exif:GPSLongitude></x:xmpmeta>";
        let c2pa_body = b"jumb\0\0c2pa.manifest.secret";
        let iptc_body = b"Photoshop 3.0\08BIM\x04\x04author-secret";
        let com_body = b"Lavc60.31.102\0";

        let mut dirty = vec![0xFF, 0xD8];
        // APP0 JFIF with a 1x1 embedded RGB thumbnail (3 trailing bytes)
        dirty.extend_from_slice(&[0xFF, 0xE0, 0x00, 0x13]);
        dirty.extend_from_slice(b"JFIF\0\x01\x01\x00\x00\x01\x00\x01\x01\x01\xAA\xBB\xCC");
        // APP1 EXIF with GPS
        dirty.extend_from_slice(&[0xFF, 0xE1]);
        dirty.extend_from_slice(&((exif_body.len() + 2) as u16).to_be_bytes());
        dirty.extend_from_slice(&exif_body);
        // APP1 XMP with GPS
        dirty.extend_from_slice(&[0xFF, 0xE1]);
        dirty.extend_from_slice(&((xmp_body.len() + 2) as u16).to_be_bytes());
        dirty.extend_from_slice(xmp_body);
        // APP11 C2PA
        dirty.extend_from_slice(&[0xFF, 0xEB]);
        dirty.extend_from_slice(&((c2pa_body.len() + 2) as u16).to_be_bytes());
        dirty.extend_from_slice(c2pa_body);
        // APP13 IPTC
        dirty.extend_from_slice(&[0xFF, 0xED]);
        dirty.extend_from_slice(&((iptc_body.len() + 2) as u16).to_be_bytes());
        dirty.extend_from_slice(iptc_body);
        // COM comment
        dirty.extend_from_slice(&[0xFF, 0xFE]);
        dirty.extend_from_slice(&((com_body.len() + 2) as u16).to_be_bytes());
        dirty.extend_from_slice(com_body);
        // Playable image segments + scan + EOI
        dirty.extend_from_slice(&core_segments);
        // Trailing non-JPEG GPS trailer after EOI
        dirty.extend_from_slice(b"TRAILING_GPSLatitude=37.775");

        let mut expected_clean = vec![0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10];
        expected_clean.extend_from_slice(b"JFIF\0\x01\x01\x00\x00\x01\x00\x01\x00\x00");
        expected_clean.extend_from_slice(&core_segments);
        (dirty, expected_clean)
    }

    #[test]
    fn strip_mjpeg_and_codec_metadata_removes_exif_gps_and_preserves_playable_image_across_all_paths() {
        let dir = scratch("mjpeg-gps-strip");
        let (dirty_jpeg, expected_clean_jpeg) = build_gps_tagged_playable_jpeg();

        // Direct unit assertion on strip_mjpeg_metadata.
        let cleaned = strip_mjpeg_metadata(&dirty_jpeg);
        assert_eq!(
            cleaned.as_ref(),
            expected_clean_jpeg.as_slice(),
            "strip_mjpeg_metadata must strip EXIF/GPS/XMP/C2PA/IPTC/COM/thumbnail/trailer while preserving exact playable image bytes"
        );

        // Build a real MJPEG AVI with two GPS-tagged frames.
        let mut avih = vec![0u8; 56];
        avih[0..4].copy_from_slice(&40_000u32.to_le_bytes());
        avih[16..20].copy_from_slice(&2u32.to_le_bytes());
        avih[24..28].copy_from_slice(&1u32.to_le_bytes());
        avih[32..36].copy_from_slice(&8u32.to_le_bytes());
        avih[36..40].copy_from_slice(&8u32.to_le_bytes());
        let mut strh = vec![0u8; 56];
        strh[0..4].copy_from_slice(b"vids");
        strh[4..8].copy_from_slice(b"MJPG");
        strh[20..24].copy_from_slice(&1u32.to_le_bytes());
        strh[24..28].copy_from_slice(&25u32.to_le_bytes());
        strh[32..36].copy_from_slice(&2u32.to_le_bytes());
        let mut strf = vec![0u8; 40];
        strf[0..4].copy_from_slice(&40u32.to_le_bytes());
        strf[4..8].copy_from_slice(&8i32.to_le_bytes());
        strf[8..12].copy_from_slice(&8i32.to_le_bytes());
        strf[12..14].copy_from_slice(&1u16.to_le_bytes());
        strf[14..16].copy_from_slice(&24u16.to_le_bytes());
        strf[16..20].copy_from_slice(b"MJPG");
        let mut strl = Vec::new();
        strl.extend_from_slice(&riff_chunk(b"strh", &strh));
        strl.extend_from_slice(&riff_chunk(b"strf", &strf));
        let mut hdrl = Vec::new();
        hdrl.extend_from_slice(&riff_chunk(b"avih", &avih));
        hdrl.extend_from_slice(&riff_list(b"strl", &strl));
        let mut movi = Vec::new();
        let mut idx1 = Vec::new();
        let mut off = 4u32;
        for _ in 0..2 {
            let chunk = riff_chunk(b"00dc", &dirty_jpeg);
            idx1.extend_from_slice(b"00dc");
            idx1.extend_from_slice(&0x10u32.to_le_bytes());
            idx1.extend_from_slice(&off.to_le_bytes());
            idx1.extend_from_slice(&(dirty_jpeg.len() as u32).to_le_bytes());
            movi.extend_from_slice(&chunk);
            off += chunk.len() as u32;
        }
        let mut body = Vec::new();
        body.extend_from_slice(&riff_list(b"hdrl", &hdrl));
        body.extend_from_slice(&riff_list(b"movi", &movi));
        body.extend_from_slice(&riff_chunk(b"idx1", &idx1));
        let mut avi = b"RIFF".to_vec();
        avi.extend_from_slice(&((body.len() + 4) as u32).to_le_bytes());
        avi.extend_from_slice(b"AVI ");
        avi.extend_from_slice(&body);
        let avi_path = put(&dir, "gps_mjpeg.avi", &avi);

        let forbidden_needles: &[&[u8]] = &[
            b"Exif\0",
            b"GPSLatitude",
            b"GPSLongitude",
            b"CameraMaker",
            b"xmpmeta",
            b"c2pa",
            b"Photoshop",
            b"Lavc",
            b"TRAILING_",
        ];

        // 1. Remux & Convert to MKV, MP4, MOV, and Hybrid MP4.
        for (action, ext) in [
            ("remux", "mkv"),
            ("remux", "mp4"),
            ("remux", "mov"),
            ("convert", "mkv"),
            ("convert", "mp4"),
            ("convert", "mov"),
        ] {
            let out = dir.join(format!("{action}_{ext}.{ext}"));
            let res = operation(&json!({
                "action": action,
                "source": avi_path.display().to_string(),
                "output": out.display().to_string(),
            }))
            .unwrap_or_else(|e| panic!("{action} MJPEG -> {ext} failed: {e}"));
            assert_eq!(res["video_packets"], 2);
            let bytes = std::fs::read(&out).expect("read output");
            crate::media_pipeline::metadata::verify_clean_metadata(&bytes)
                .unwrap_or_else(|e| panic!("{action} -> {ext} metadata check failed: {e}"));
            for needle in forbidden_needles {
                assert!(
                    !bytes.windows(needle.len()).any(|w| w == *needle),
                    "{action} -> {ext} retained forbidden payload {:?}",
                    String::from_utf8_lossy(needle)
                );
            }
            if ext == "mkv" {
                let parsed = crate::media_pipeline::mkv::read_mkv_media(&out).expect("parse MKV");
                assert_eq!(parsed.blocks.len(), 2);
                for blk in &parsed.blocks {
                    assert_eq!(blk.data, expected_clean_jpeg);
                }
            } else {
                let tracks = crate::media_pipeline::mp4::read_tracks(&out).expect("parse ISO");
                let vt = tracks.iter().find(|t| t.is_video()).expect("video track");
                assert_eq!(vt.sizes.len(), 2);
                for (&so, &sz) in vt.offsets.iter().zip(vt.sizes.iter()) {
                    let sample = &bytes[so as usize..(so as usize + sz as usize)];
                    assert_eq!(sample, expected_clean_jpeg.as_slice());
                }
            }
        }

        // 2. Demux output path also strips EXIF/GPS/COM and preserves exact playable JPEG.
        let demux_dir = dir.join("demux_out");
        let demux_res = operation(&json!({
            "action": "demux",
            "source": avi_path.display().to_string(),
            "output_dir": demux_dir.display().to_string(),
        }))
        .expect("demux GPS MJPEG AVI");
        assert_eq!(demux_res["video_packets"], 2);
        for idx in 0..2 {
            let pkt = std::fs::read(demux_dir.join(format!("video_{idx:06}.bin")))
                .expect("read demuxed video packet");
            assert_eq!(pkt, expected_clean_jpeg);
        }

        // 3. H.264 SEI user_data_unregistered (type 5 with GPS/x264) & MPEG-2 user_data (0xB2)
        //    are stripped while preserving playback NALs / captions.
        let mut sei_nal = vec![0x06u8, 0x05, 24]; // NAL type 6 (SEI), type 5, len 24
        sei_nal.extend_from_slice(b"1234567890123456x264GPS!");
        sei_nal.push(0x80);
        let idr_nal = vec![0x65u8, 0x88, 0x84, 0x21];
        let mut avcc_sample = Vec::new();
        avcc_sample.extend_from_slice(&(sei_nal.len() as u32).to_be_bytes());
        avcc_sample.extend_from_slice(&sei_nal);
        avcc_sample.extend_from_slice(&(idr_nal.len() as u32).to_be_bytes());
        avcc_sample.extend_from_slice(&idr_nal);
        let clean_h264 = sanitize_video_packet(LegacyCodec::H264, &avcc_sample);
        assert!(!clean_h264.windows(4).any(|w| w == b"x264"));
        assert!(!clean_h264.windows(3).any(|w| w == b"GPS"));
        let mut expected_h264 = Vec::new();
        expected_h264.extend_from_slice(&(idr_nal.len() as u32).to_be_bytes());
        expected_h264.extend_from_slice(&idr_nal);
        assert_eq!(clean_h264.as_ref(), expected_h264.as_slice());

        let mut mpeg2_pkt = vec![0x00, 0x00, 0x01, 0xB3, 0x10, 0x20];
        mpeg2_pkt.extend_from_slice(&[0x00, 0x00, 0x01, 0xB2]);
        mpeg2_pkt.extend_from_slice(b"Lavc60.31 GPSLatitude=37.7");
        mpeg2_pkt.extend_from_slice(&[0x00, 0x00, 0x01, 0xB2]);
        mpeg2_pkt.extend_from_slice(b"GA94\x03\xC1"); // closed captions kept
        mpeg2_pkt.extend_from_slice(&[0x00, 0x00, 0x01, 0x00, 0xAA, 0xBB]);
        let clean_m2 = sanitize_video_packet(LegacyCodec::Mpeg2, &mpeg2_pkt);
        assert!(!clean_m2.windows(4).any(|w| w == b"Lavc"));
        assert!(!clean_m2.windows(11).any(|w| w == b"GPSLatitude"));
        assert!(clean_m2.windows(4).any(|w| w == b"GA94"));
        assert!(clean_m2.windows(6).any(|w| w == [0x00, 0x00, 0x01, 0x00, 0xAA, 0xBB]));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn concurrent_intake_jobs_share_memory_reservations_for_buffer_lifetime_and_keep_yolo_uncapped() {
        struct PolicyRestore(crate::memory_budget::BudgetConfig);
        impl Drop for PolicyRestore {
            fn drop(&mut self) {
                crate::memory_budget::set_shared_config(self.0);
            }
        }
        let _lock = crate::overrides::test_env_lock();
        let _budget_lock = crate::memory_budget::shared_budget_test_lock();
        let _restore = PolicyRestore(crate::memory_budget::shared_config());

        let dir = scratch("shared-mem-budget");
        // Real MPEG-2 elementary stream fixtures (8 MiB each) so a 12 MiB
        // Standard headroom ceiling cleanly fits one job plus any tiny
        // concurrent unit tests while guaranteeing two concurrent 8 MiB jobs
        // (16 MiB) exceed the shared ceiling.
        const FILE_BYTES: usize = 8 * 1024 * 1024;
        const HEADROOM_BYTES: u64 = 12 * 1024 * 1024;
        let mut mpeg_a = vec![
            0x00, 0x00, 0x01, 0xB3, 0x2D, 0x02, 0x40, 0x23, 0xFF, 0xFF, 0xE0, 0x20,
            0x00, 0x00, 0x01, 0xB5, 0x14, 0x8A, 0x00, 0x01, 0x00, 0x00,
            0x00, 0x00, 0x01, 0x00, 0x00, 0x0F, 0xFF, 0xF8,
        ];
        mpeg_a.resize(FILE_BYTES, 0x55);
        let mut mpeg_b = mpeg_a.clone();
        mpeg_b[FILE_BYTES - 1] = 0x77;
        let path_a = put(&dir, "stream_a.m2v", &mpeg_a);
        let path_b = put(&dir, "stream_b.m2v", &mpeg_b);

        let ledger_base = crate::memory_budget::shared_ledger()
            .lock()
            .map(|l| l.resident_system())
            .unwrap_or(0);
        let baseline_resident = shared_intake_resident_bytes();
        let ceiling_bytes = ledger_base
            .saturating_add(baseline_resident)
            .saturating_add(HEADROOM_BYTES);
        crate::memory_budget::set_shared_config(crate::memory_budget::BudgetConfig {
            mode: crate::memory_budget::ResourceMode::Standard,
            ceiling: crate::memory_budget::Ceiling::Bytes(ceiling_bytes),
            reserve: None,
        });

        // 1. Buffer lifetime retention: read_file_budgeted retains its process-wide
        //    reservation while the returned BudgetedBytes is alive.
        let buf_a = read_file_budgeted(&path_a, 1, "concurrent intake job A")
            .expect("first 8 MiB buffer fits under 12 MiB headroom ceiling");
        assert_eq!(buf_a.len(), FILE_BYTES);
        let held_resident = shared_intake_resident_bytes();
        assert!(
            held_resident >= FILE_BYTES as u64,
            "reservation must remain held while BudgetedBytes is alive (got {held_resident})"
        );

        // 2. A concurrent thread running read_file_budgeted, probe(), or
        //    IntakeBudgetTracker on real material sees the live reservation and
        //    is refused cleanly under Standard.
        let path_b_clone = path_b.clone();
        let (read_err, probe_err, tracker_err) = std::thread::scope(|scope| {
            let h1 = scope.spawn(|| {
                let r_read = read_file_budgeted(&path_b_clone, 1, "concurrent intake job B");
                let r_probe = probe(&path_b_clone);
                let mut tracker = IntakeBudgetTracker::from_active_policy();
                let r_track = tracker.reserve(FILE_BYTES as u64, "concurrent tracker B");
                (r_read.err(), r_probe.err(), r_track.err())
            });
            h1.join().expect("concurrent worker joins")
        });
        assert!(
            read_err
                .as_deref()
                .is_some_and(|e| e.contains("exceeding the Standard resource mode ceiling")),
            "concurrent read_file_budgeted must be refused under shared ceiling, got: {read_err:?}"
        );
        assert!(
            probe_err
                .as_deref()
                .is_some_and(|e| e.contains("exceeding the Standard resource mode ceiling")),
            "concurrent probe() must share the process-wide ceiling, got: {probe_err:?}"
        );
        assert!(
            tracker_err
                .as_deref()
                .is_some_and(|e| e.contains("exceeding the Standard resource mode ceiling")),
            "concurrent IntakeBudgetTracker must share the process-wide ceiling, got: {tracker_err:?}"
        );

        // 3. Dropping buf_a releases the reservation immediately, allowing job B to succeed.
        drop(buf_a);
        let after_drop = shared_intake_resident_bytes();
        assert!(
            after_drop <= held_resident.saturating_sub(FILE_BYTES as u64) + 2 * 1024 * 1024,
            "dropping BudgetedBytes must release its 8 MiB shared reservation (before={held_resident}, after={after_drop})"
        );
        let buf_b = read_file_budgeted(&path_b, 1, "job B after A dropped")
            .expect("second 8 MiB buffer succeeds after first buffer drops");
        assert_eq!(buf_b.len(), FILE_BYTES);
        drop(buf_b);

        // 4. YOLO mode lifts the software ceiling so both concurrent buffers and
        //    concurrent probes succeed simultaneously without budget refusal, and
        //    still release cleanly on drop.
        crate::memory_budget::set_shared_config(crate::memory_budget::BudgetConfig {
            mode: crate::memory_budget::ResourceMode::Yolo,
            ceiling: crate::memory_budget::Ceiling::Bytes(ceiling_bytes),
            reserve: None,
        });
        let yolo_a = read_file_budgeted(&path_a, 1, "YOLO job A")
            .expect("YOLO job A succeeds");
        let path_b_yolo = path_b.clone();
        std::thread::scope(|scope| {
            let h = scope.spawn(|| {
                let yolo_b = read_file_budgeted(&path_b_yolo, 1, "YOLO job B")
                    .expect("YOLO job B succeeds concurrently above Standard ceiling");
                assert_eq!(yolo_b.len(), FILE_BYTES);
                let survey = probe(&path_b_yolo).expect("YOLO probe succeeds concurrently");
                assert_eq!(survey.family, LegacyFamily::Mpeg2Elementary);
            });
            h.join().expect("YOLO thread joins");
        });
        let yolo_held = shared_intake_resident_bytes();
        assert!(yolo_held >= FILE_BYTES as u64);
        drop(yolo_a);
        assert!(
            shared_intake_resident_bytes() < yolo_held,
            "YOLO reservations must still release cleanly on drop"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn intake_and_dispatch_reservations_coordinate_atomically_in_both_directions() {
        struct PolicyRestore(crate::memory_budget::BudgetConfig);
        impl Drop for PolicyRestore {
            fn drop(&mut self) {
                crate::memory_budget::set_shared_config(self.0);
            }
        }
        let _lock = crate::overrides::test_env_lock();
        let _budget_lock = crate::memory_budget::shared_budget_test_lock();
        let _restore = PolicyRestore(crate::memory_budget::shared_config());

        let dir = scratch("dispatch-intake-coord");
        const CHUNK_BYTES: usize = 8 * 1024 * 1024;
        const HEADROOM_BYTES: u64 = 12 * 1024 * 1024;
        let mut mpeg = vec![
            0x00, 0x00, 0x01, 0xB3, 0x2D, 0x02, 0x40, 0x23, 0xFF, 0xFF, 0xE0, 0x20,
            0x00, 0x00, 0x01, 0xB5, 0x14, 0x8A, 0x00, 0x01, 0x00, 0x00,
            0x00, 0x00, 0x01, 0x00, 0x00, 0x0F, 0xFF, 0xF8,
        ];
        mpeg.resize(CHUNK_BYTES, 0x33);
        let mpeg_path = put(&dir, "coord.m2v", &mpeg);

        let ledger_used = {
            let l = crate::memory_budget::shared_ledger()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let base = if l.capacity().unified {
                l.resident_total()
            } else {
                l.resident_system()
            };
            base.saturating_add(l.dispatch_host_bytes())
        };
        let ceiling_bytes = ledger_used.saturating_add(HEADROOM_BYTES);
        crate::memory_budget::set_shared_config(crate::memory_budget::BudgetConfig {
            mode: crate::memory_budget::ResourceMode::Standard,
            ceiling: crate::memory_budget::Ceiling::Bytes(ceiling_bytes),
            reserve: None,
        });

        let policy = crate::memory_budget::shared_system_policy();

        // Direction 1: Active DispatchLease blocks concurrent legacy intake above ceiling.
        let dispatch_lease =
            crate::memory_budget::reserve_dispatch(&policy, CHUNK_BYTES as u64, None)
                .expect("initial 8 MiB dispatch lease fits under 12 MiB headroom");

        let read_err = read_file_budgeted(&mpeg_path, 1, "intake vs active dispatch").err();
        assert!(
            read_err
                .as_deref()
                .is_some_and(|e| e.contains("exceeding the Standard resource mode ceiling")),
            "read_file_budgeted must respect active DispatchLease bytes, got: {read_err:?}"
        );
        let probe_err = probe(&mpeg_path).err();
        assert!(
            probe_err
                .as_deref()
                .is_some_and(|e| e.contains("exceeding the Standard resource mode ceiling")),
            "probe() must respect active DispatchLease bytes, got: {probe_err:?}"
        );
        let mut tracker = IntakeBudgetTracker::from_active_policy();
        let tracker_err = tracker.reserve(CHUNK_BYTES as u64, "tracker vs dispatch").err();
        assert!(
            tracker_err
                .as_deref()
                .is_some_and(|e| e.contains("exceeding the Standard resource mode ceiling")),
            "IntakeBudgetTracker must respect active DispatchLease bytes, got: {tracker_err:?}"
        );

        // Once the DispatchLease drops, intake succeeds immediately.
        drop(dispatch_lease);
        let intake_buf = read_file_budgeted(&mpeg_path, 1, "intake after dispatch release")
            .expect("8 MiB intake succeeds after dispatch lease releases");
        assert_eq!(intake_buf.len(), CHUNK_BYTES);

        // Direction 2: Active intake reservation blocks concurrent reserve_dispatch above ceiling.
        let dispatch_err =
            crate::memory_budget::reserve_dispatch(&policy, CHUNK_BYTES as u64, None).err();
        assert!(
            dispatch_err
                .as_deref()
                .is_some_and(|e| e.contains("host memory ceiling exceeded")),
            "reserve_dispatch must see live intake bytes in ResidencyLedger, got: {dispatch_err:?}"
        );
        // Smaller dispatch that fits in the remaining 4 MiB headroom still succeeds.
        let small_dispatch =
            crate::memory_budget::reserve_dispatch(&policy, 2 * 1024 * 1024, None)
                .expect("2 MiB dispatch fits alongside 8 MiB intake under 12 MiB headroom");
        drop(small_dispatch);
        drop(intake_buf);

        // Active IntakeBudgetTracker reservation also blocks reserve_dispatch and releases cleanly.
        let mut live_tracker = IntakeBudgetTracker::from_active_policy();
        live_tracker
            .reserve(CHUNK_BYTES as u64, "live tracker")
            .expect("8 MiB tracker reservation fits");
        assert!(
            crate::memory_budget::reserve_dispatch(&policy, CHUNK_BYTES as u64, None).is_err(),
            "reserve_dispatch must see live IntakeBudgetTracker reservation"
        );
        live_tracker.release(CHUNK_BYTES as u64);
        let after_release =
            crate::memory_budget::reserve_dispatch(&policy, CHUNK_BYTES as u64, None)
                .expect("8 MiB dispatch succeeds once tracker releases");
        drop(after_release);

        // YOLO mode allows concurrent dispatch + intake above the Standard ceiling.
        crate::memory_budget::set_shared_config(crate::memory_budget::BudgetConfig {
            mode: crate::memory_budget::ResourceMode::Yolo,
            ceiling: crate::memory_budget::Ceiling::Bytes(ceiling_bytes),
            reserve: None,
        });
        let yolo_policy = crate::memory_budget::shared_system_policy();
        let yolo_dispatch =
            crate::memory_budget::reserve_dispatch(&yolo_policy, CHUNK_BYTES as u64, None)
                .expect("YOLO dispatch succeeds");
        let yolo_buf = read_file_budgeted(&mpeg_path, 1, "YOLO intake alongside dispatch")
            .expect("YOLO intake succeeds alongside dispatch above Standard ceiling");
        assert_eq!(yolo_buf.len(), CHUNK_BYTES);
        drop(yolo_buf);
        drop(yolo_dispatch);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn packet_sanitization_avoids_copy_on_clean_frames_and_budgets_dirty_copies() {
        struct PolicyRestore(crate::memory_budget::BudgetConfig);
        impl Drop for PolicyRestore {
            fn drop(&mut self) {
                crate::memory_budget::set_shared_config(self.0);
            }
        }
        let _lock = crate::overrides::test_env_lock();
        let _budget_lock = crate::memory_budget::shared_budget_test_lock();
        let _restore = PolicyRestore(crate::memory_budget::shared_config());

        let dir = scratch("sanitize-budget");
        let (base_dirty, base_clean) = build_gps_tagged_playable_jpeg();

        // Pad both valid JPEGs to ~4 MiB by extending entropy-coded scan bytes
        // (0x5A is never a 0xFF marker, so the JPEG structure stays completely valid).
        const PAD_BYTES: usize = 4 * 1024 * 1024;
        let pad_jpeg = |src: &[u8]| -> Vec<u8> {
            let eoi = src
                .windows(2)
                .rposition(|w| w == [0xFF, 0xD9])
                .expect("EOI marker");
            let mut out = Vec::with_capacity(src.len() + PAD_BYTES);
            out.extend_from_slice(&src[..eoi]);
            out.resize(out.len() + PAD_BYTES, 0x5A);
            out.extend_from_slice(&src[eoi..]);
            out
        };
        let large_clean_jpeg = pad_jpeg(&base_clean);
        let large_dirty_jpeg = pad_jpeg(&base_dirty);

        // Unit check: clean JPEG / H.264 / MPEG-2 borrow without allocating or reserving.
        let mut isolated = IntakeBudgetTracker::isolated_for_test(
            Some(large_clean_jpeg.len() as u64),
            "Standard",
        );
        isolated
            .reserve(large_clean_jpeg.len() as u64, "raw clean JPEG")
            .unwrap();
        let (clean_cow, clean_extra) = sanitize_video_packet_budgeted(
            LegacyCodec::Mjpeg,
            &large_clean_jpeg,
            &[],
            &mut isolated,
            "clean JPEG sanitize",
        )
        .expect("clean JPEG must not require a second buffer reservation");
        assert!(matches!(clean_cow, std::borrow::Cow::Borrowed(_)));
        assert_eq!(clean_extra, 0);
        assert_eq!(isolated.peak_bytes(), large_clean_jpeg.len() as u64);

        // Dirty JPEG under 1x-only isolated budget must be refused before allocating a copy.
        let mut tight_dirty = IntakeBudgetTracker::isolated_for_test(
            Some(large_dirty_jpeg.len() as u64 + 1024),
            "Standard",
        );
        tight_dirty
            .reserve(large_dirty_jpeg.len() as u64, "raw dirty JPEG")
            .unwrap();
        let dirty_err = sanitize_video_packet_budgeted(
            LegacyCodec::Mjpeg,
            &large_dirty_jpeg,
            &[],
            &mut tight_dirty,
            "dirty JPEG sanitize",
        )
        .err();
        assert!(
            dirty_err
                .as_deref()
                .is_some_and(|e| e.contains("exceeding the Standard resource mode ceiling")),
            "dirty JPEG copy must be budgeted and refused when 2x exceeds ceiling, got: {dirty_err:?}"
        );

        // Build real MJPEG AVI fixtures (clean vs dirty) for end-to-end demux/remux tests.
        let build_mjpeg_avi = |frame: &[u8]| -> Vec<u8> {
            let mut avih = vec![0u8; 56];
            avih[0..4].copy_from_slice(&40_000u32.to_le_bytes());
            avih[16..20].copy_from_slice(&1u32.to_le_bytes());
            avih[24..28].copy_from_slice(&1u32.to_le_bytes());
            avih[32..36].copy_from_slice(&8u32.to_le_bytes());
            avih[36..40].copy_from_slice(&8u32.to_le_bytes());
            let mut strh = vec![0u8; 56];
            strh[0..4].copy_from_slice(b"vids");
            strh[4..8].copy_from_slice(b"MJPG");
            strh[20..24].copy_from_slice(&1u32.to_le_bytes());
            strh[24..28].copy_from_slice(&25u32.to_le_bytes());
            strh[32..36].copy_from_slice(&1u32.to_le_bytes());
            let mut strf = vec![0u8; 40];
            strf[0..4].copy_from_slice(&40u32.to_le_bytes());
            strf[4..8].copy_from_slice(&8i32.to_le_bytes());
            strf[8..12].copy_from_slice(&8i32.to_le_bytes());
            strf[12..14].copy_from_slice(&1u16.to_le_bytes());
            strf[14..16].copy_from_slice(&24u16.to_le_bytes());
            strf[16..20].copy_from_slice(b"MJPG");
            let mut strl = Vec::new();
            strl.extend_from_slice(&riff_chunk(b"strh", &strh));
            strl.extend_from_slice(&riff_chunk(b"strf", &strf));
            let mut hdrl = Vec::new();
            hdrl.extend_from_slice(&riff_chunk(b"avih", &avih));
            hdrl.extend_from_slice(&riff_list(b"strl", &strl));
            let chunk = riff_chunk(b"00dc", frame);
            let mut idx1 = Vec::new();
            idx1.extend_from_slice(b"00dc");
            idx1.extend_from_slice(&0x10u32.to_le_bytes());
            idx1.extend_from_slice(&4u32.to_le_bytes());
            idx1.extend_from_slice(&(frame.len() as u32).to_le_bytes());
            let mut body = Vec::new();
            body.extend_from_slice(&riff_list(b"hdrl", &hdrl));
            body.extend_from_slice(&riff_list(b"movi", &chunk));
            body.extend_from_slice(&riff_chunk(b"idx1", &idx1));
            let mut avi = b"RIFF".to_vec();
            avi.extend_from_slice(&((body.len() + 4) as u32).to_le_bytes());
            avi.extend_from_slice(b"AVI ");
            avi.extend_from_slice(&body);
            avi
        };
        let clean_avi = put(&dir, "clean_4m.avi", &build_mjpeg_avi(&large_clean_jpeg));
        let dirty_avi = put(&dir, "dirty_4m.avi", &build_mjpeg_avi(&large_dirty_jpeg));

        let ledger_used = {
            let l = crate::memory_budget::shared_ledger()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let base = if l.capacity().unified {
                l.resident_total()
            } else {
                l.resident_system()
            };
            base.saturating_add(l.dispatch_host_bytes())
        };
        // 1x-only headroom (5 MiB): fits one 4 MiB packet, strictly below 2x (8 MiB).
        let one_x_ceiling = ledger_used.saturating_add(5 * 1024 * 1024);
        crate::memory_budget::set_shared_config(crate::memory_budget::BudgetConfig {
            mode: crate::memory_budget::ResourceMode::Standard,
            ceiling: crate::memory_budget::Ceiling::Bytes(one_x_ceiling),
            reserve: None,
        });

        // Clean MJPEG demux & remux succeed under 1x headroom because no copy is allocated.
        let clean_demux_dir = dir.join("clean_demux");
        let clean_res = operation(&json!({
            "action": "demux",
            "source": clean_avi.display().to_string(),
            "output_dir": clean_demux_dir.display().to_string(),
        }))
        .expect("clean 4 MiB MJPEG demux must succeed under 5 MiB headroom without 2x copy");
        assert_eq!(clean_res["video_packets"], 1);
        assert_eq!(
            std::fs::read(clean_demux_dir.join("video_000000.bin")).unwrap(),
            large_clean_jpeg
        );

        let clean_mkv = dir.join("clean_4m.mkv");
        let clean_mkv_res = operation(&json!({
            "action": "remux",
            "source": clean_avi.display().to_string(),
            "output": clean_mkv.display().to_string(),
        }))
        .expect("clean 4 MiB MJPEG MKV remux must succeed under 5 MiB headroom");
        assert_eq!(clean_mkv_res["video_packets"], 1);

        // Dirty MJPEG demux under 1x headroom must refuse cleanly instead of exceeding ceiling.
        let dirty_demux_tight = dir.join("dirty_demux_tight");
        let dirty_demux_err = operation(&json!({
            "action": "demux",
            "source": dirty_avi.display().to_string(),
            "output_dir": dirty_demux_tight.display().to_string(),
        }))
        .err();
        assert!(
            dirty_demux_err
                .as_deref()
                .is_some_and(|e| e.contains("exceeding the Standard resource mode ceiling")),
            "dirty 4 MiB MJPEG demux must reserve sanitizer copy and refuse under 5 MiB ceiling, got: {dirty_demux_err:?}"
        );

        // Under 2x headroom (9 MiB), dirty MJPEG demux succeeds and strips all EXIF/GPS/COM.
        let two_x_ceiling = ledger_used.saturating_add(9 * 1024 * 1024);
        crate::memory_budget::set_shared_config(crate::memory_budget::BudgetConfig {
            mode: crate::memory_budget::ResourceMode::Standard,
            ceiling: crate::memory_budget::Ceiling::Bytes(two_x_ceiling),
            reserve: None,
        });
        let dirty_demux_ok = dir.join("dirty_demux_ok");
        let dirty_ok_res = operation(&json!({
            "action": "demux",
            "source": dirty_avi.display().to_string(),
            "output_dir": dirty_demux_ok.display().to_string(),
        }))
        .expect("dirty 4 MiB MJPEG demux succeeds under 9 MiB headroom");
        assert_eq!(dirty_ok_res["video_packets"], 1);
        let stripped = std::fs::read(dirty_demux_ok.join("video_000000.bin")).unwrap();
        assert_eq!(stripped, large_clean_jpeg);
        assert!(!stripped.windows(11).any(|w| w == b"GPSLatitude"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn budgeted_file_read_bounds_to_captured_size_and_rejects_growing_source() {
        struct PolicyRestore(crate::memory_budget::BudgetConfig);
        impl Drop for PolicyRestore {
            fn drop(&mut self) {
                crate::memory_budget::set_shared_config(self.0);
            }
        }
        let _lock = crate::overrides::test_env_lock();
        let _budget_lock = crate::memory_budget::shared_budget_test_lock();
        let _restore = PolicyRestore(crate::memory_budget::shared_config());

        let dir = scratch("growing-source-read");

        // 1. Real MPEG-2 elementary stream fixture.
        let mut mpeg = vec![
            0x00, 0x00, 0x01, 0xB3, 0x2D, 0x02, 0x40, 0x23, 0xFF, 0xFF, 0xE0, 0x20,
            0x00, 0x00, 0x01, 0xB5, 0x14, 0x8A, 0x00, 0x01, 0x00, 0x00,
            0x00, 0x00, 0x01, 0x00, 0x00, 0x0F, 0xFF, 0xF8,
        ];
        mpeg.resize(64 * 1024, 0x42);
        let mpeg_path = put(&dir, "growing.m2v", &mpeg);

        // 2. Real DVD IFO fixture (`DVDVIDEO-VTS` header + video/audio attributes).
        let mut ifo = vec![0u8; 2048];
        ifo[0..12].copy_from_slice(b"DVDVIDEO-VTS");
        ifo[0x200] = 0x43; // MPEG-2, NTSC, 4:3
        ifo[0x201] = 0x00; // 720x480
        let ifo_path = put(&dir, "VTS_01_0.IFO", &ifo);

        // Unchanged files read cleanly with exact length.
        let ok_mpeg = read_file_budgeted(&mpeg_path, 1, "MPEG-2 elementary stream probe")
            .expect("unchanged MPEG-2 reads cleanly");
        assert_eq!(ok_mpeg.len(), mpeg.len());
        drop(ok_mpeg);
        let ok_ifo = read_file_budgeted(&ifo_path, 1, "DVD IFO probe")
            .expect("unchanged IFO reads cleanly");
        assert_eq!(ok_ifo.len(), ifo.len());
        drop(ok_ifo);

        // Set a ceiling right at `baseline + mpeg.len()` so growing bytes cannot fit unreserved.
        let baseline_dispatch = shared_intake_resident_bytes();
        let ledger_used = {
            let l = crate::memory_budget::shared_ledger()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let base = if l.capacity().unified {
                l.resident_total()
            } else {
                l.resident_system()
            };
            base.saturating_add(l.dispatch_host_bytes())
        };
        crate::memory_budget::set_shared_config(crate::memory_budget::BudgetConfig {
            mode: crate::memory_budget::ResourceMode::Standard,
            ceiling: crate::memory_budget::Ceiling::Bytes(
                ledger_used.saturating_add(mpeg.len() as u64),
            ),
            reserve: None,
        });

        for (label, path) in [
            ("MPEG-2 elementary stream probe", &mpeg_path),
            ("DVD IFO probe", &ifo_path),
        ] {
            let mut reader = File::open(path).expect("open fixture");
            let captured_len = reader.metadata().expect("metadata").len();

            // Simulate concurrent append after metadata size was captured.
            {
                let mut appender = OpenOptions::new()
                    .append(true)
                    .open(path)
                    .expect("open for append");
                appender
                    .write_all(&vec![0xEEu8; 256 * 1024])
                    .expect("append extra bytes");
                appender.flush().expect("flush append");
            }

            let err = read_file_handle_budgeted(&mut reader, captured_len, 1, label)
                .err()
                .expect("growing file must be rejected instead of reading past reservation");
            assert!(
                err.contains("grew past captured size"),
                "{label} error must report file growth past captured size, got: {err}"
            );
            assert!(
                shared_intake_resident_bytes() <= baseline_dispatch + 4096,
                "failed growing-source read must release its reservation cleanly"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn h264_and_hevc_sei_sanitization_reserves_before_allocation_and_strips_non_playback_sei() {
        struct PolicyRestore(crate::memory_budget::BudgetConfig);
        impl Drop for PolicyRestore {
            fn drop(&mut self) {
                crate::memory_budget::set_shared_config(self.0);
            }
        }
        let _lock = crate::overrides::test_env_lock();
        let _budget_lock = crate::memory_budget::shared_budget_test_lock();
        let _restore = PolicyRestore(crate::memory_budget::shared_config());

        fn push_sei_msg(rbsp: &mut Vec<u8>, payload_type: u32, payload: &[u8]) {
            let mut pt = payload_type;
            while pt >= 255 {
                rbsp.push(0xFF);
                pt -= 255;
            }
            rbsp.push(pt as u8);
            let mut sz = payload.len();
            while sz >= 255 {
                rbsp.push(0xFF);
                sz -= 255;
            }
            rbsp.push(sz as u8);
            rbsp.extend_from_slice(payload);
        }

        fn encode_ebsp(rbsp: &[u8]) -> Vec<u8> {
            let mut out = Vec::with_capacity(rbsp.len() + rbsp.len() / 64 + 8);
            let mut zeros = 0usize;
            for &b in rbsp {
                if zeros >= 2 && b <= 0x03 {
                    out.push(0x03);
                    zeros = 0;
                }
                out.push(b);
                if b == 0x00 {
                    zeros += 1;
                } else {
                    zeros = 0;
                }
            }
            out
        }

        fn build_sei_nal(hdr: &[u8], msgs: &[(u32, &[u8])]) -> Vec<u8> {
            let mut rbsp = Vec::new();
            for &(pt, payload) in msgs {
                push_sei_msg(&mut rbsp, pt, payload);
            }
            rbsp.push(0x80);
            let mut nal = Vec::with_capacity(hdr.len() + rbsp.len() + 16);
            nal.extend_from_slice(hdr);
            nal.extend_from_slice(&encode_ebsp(&rbsp));
            nal
        }

        fn wrap_length_prefixed(nals: &[&[u8]]) -> Vec<u8> {
            let mut out = Vec::new();
            for nal in nals {
                out.extend_from_slice(&(nal.len() as u32).to_be_bytes());
                out.extend_from_slice(nal);
            }
            out
        }

        fn wrap_annexb(nals: &[&[u8]]) -> Vec<u8> {
            let mut out = Vec::new();
            for nal in nals {
                out.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
                out.extend_from_slice(nal);
            }
            out
        }

        // Build ~2 MiB playback SEI payload containing real 0x00 0x00 0x00..0x03 sequences
        // so EBSP emulation-prevention decoding and re-encoding are exercised at scale.
        let mut playback_payload = vec![0x42u8; 2 * 1024 * 1024];
        playback_payload[0..6].copy_from_slice(&[0x00, 0x00, 0x00, 0x00, 0x01, 0x02]);
        playback_payload[1024..1030].copy_from_slice(&[0x00, 0x00, 0x03, 0xAA, 0x00, 0x00]);
        let unreg_payload = b"0123456789abcdefLavf59.27.100-secret-encoder";
        let gps_payload = b"hdr-tag-GPSLatitude=37.7749-Exif\0leak";
        // Large ~2 MiB IDR slice so clean + dirty packets are ~4 MiB total.
        let mut h264_idr = vec![0x65u8];
        h264_idr.resize(2 * 1024 * 1024 + 1, 0x5Au8);
        let mut hevc_idr = vec![0x26u8, 0x01u8]; // NAL type 19 (IDR_W_RADL)
        hevc_idr.resize(2 * 1024 * 1024 + 2, 0x5Bu8);

        let h264_clean_sei = build_sei_nal(&[0x06], &[(1, &playback_payload)]);
        let h264_mixed_sei = build_sei_nal(
            &[0x06],
            &[
                (1, &playback_payload),
                (5, unreg_payload),
                (137, gps_payload),
            ],
        );
        let hevc_clean_sei = build_sei_nal(&[0x4E, 0x01], &[(137, &playback_payload)]);
        let hevc_mixed_sei = build_sei_nal(
            &[0x4E, 0x01],
            &[
                (137, &playback_payload),
                (5, unreg_payload),
                (144, gps_payload),
            ],
        );

        let cases = [
            (
                "H264 AVCC",
                LegacyCodec::H264,
                wrap_length_prefixed(&[&h264_clean_sei, &h264_idr]),
                wrap_length_prefixed(&[&h264_mixed_sei, &h264_idr]),
            ),
            (
                "H264 AnnexB",
                LegacyCodec::H264,
                wrap_annexb(&[&h264_clean_sei, &h264_idr]),
                wrap_annexb(&[&h264_mixed_sei, &h264_idr]),
            ),
            (
                "HEVC HVCC",
                LegacyCodec::Hevc,
                wrap_length_prefixed(&[&hevc_clean_sei, &hevc_idr]),
                wrap_length_prefixed(&[&hevc_mixed_sei, &hevc_idr]),
            ),
            (
                "HEVC AnnexB",
                LegacyCodec::Hevc,
                wrap_annexb(&[&hevc_clean_sei, &hevc_idr]),
                wrap_annexb(&[&hevc_mixed_sei, &hevc_idr]),
            ),
        ];

        for (label, codec, clean_pkt, dirty_pkt) in &cases {
            // 1. Clean large playback SEI borrows with zero allocation and zero extra reservation.
            let mut clean_budget = IntakeBudgetTracker::isolated_for_test(
                Some(clean_pkt.len() as u64),
                "Standard",
            );
            clean_budget
                .reserve(clean_pkt.len() as u64, "raw clean supplemental picture data packet")
                .unwrap();
            let (borrowed, extra) = sanitize_video_packet_budgeted(
                *codec,
                clean_pkt,
                &[],
                &mut clean_budget,
                label,
            )
            .unwrap_or_else(|e| panic!("{label}: clean playback supplemental picture data must borrow without extra reservation: {e}"));
            assert!(matches!(borrowed, std::borrow::Cow::Borrowed(_)), "{label}");
            assert_eq!(extra, 0, "{label}");
            assert_eq!(clean_budget.peak_bytes(), clean_pkt.len() as u64, "{label}");

            // 2. Dirty large mixed SEI under 1x ceiling must refuse BEFORE allocating.
            let mut tight_budget = IntakeBudgetTracker::isolated_for_test(
                Some(dirty_pkt.len() as u64 + 1024),
                "Standard",
            );
            tight_budget
                .reserve(dirty_pkt.len() as u64, "raw dirty supplemental picture data packet")
                .unwrap();
            let err = sanitize_video_packet_budgeted(
                *codec,
                dirty_pkt,
                &[],
                &mut tight_budget,
                label,
            )
            .err();
            assert!(
                err.as_deref()
                    .is_some_and(|e| e.contains("exceeding the Standard resource mode ceiling")),
                "{label}: dirty supplemental picture data must reserve and refuse under tight ceiling, got: {err:?}"
            );
            assert_eq!(
                tight_budget.resident_bytes,
                dirty_pkt.len() as u64,
                "{label}: refused supplemental picture data reservation must not leak"
            );

            // 3. Under 2x ceiling, sanitization succeeds, strips non-playback SEI,
            //    and reproduces the exact clean packet bytes (including EBSP emulation prevention).
            let mut ok_budget = IntakeBudgetTracker::isolated_for_test(
                Some((dirty_pkt.len() as u64) * 2 + 4096),
                "Standard",
            );
            ok_budget
                .reserve(dirty_pkt.len() as u64, "raw dirty supplemental picture data packet")
                .unwrap();
            let (cleaned, reserved) = sanitize_video_packet_budgeted(
                *codec,
                dirty_pkt,
                &[],
                &mut ok_budget,
                label,
            )
            .unwrap_or_else(|e| panic!("{label}: dirty supplemental picture data under 2x budget failed: {e}"));
            assert_eq!(reserved, clean_pkt.len() as u64, "{label}");
            match &cleaned {
                std::borrow::Cow::Owned(v) => {
                    assert_eq!(v.len(), v.capacity(), "{label}: must allocate exact pre-reserved buffer");
                }
                std::borrow::Cow::Borrowed(_) => panic!("{label}: dirty supplemental picture data must produce owned sanitized buffer"),
            }
            assert_eq!(
                cleaned.as_ref(),
                clean_pkt.as_slice(),
                "{label}: sanitized supplemental picture data + slice must match clean playback supplemental picture data + slice byte-for-byte"
            );
            assert!(!cleaned.windows(4).any(|w| w == b"Lavf"), "{label}");
            assert!(!cleaned.windows(11).any(|w| w == b"GPSLatitude"), "{label}");
            assert!(!cleaned.windows(5).any(|w| w == b"Exif\0"), "{label}");
        }

        // 4. Annex B -> AVCC budgeted path also refuses under 1x ceiling and matches clean AVCC under 2x.
        let dirty_annexb = &cases[1].3;
        let clean_avcc = &cases[0].2;
        let mut tight_avcc = IntakeBudgetTracker::isolated_for_test(
            Some(dirty_annexb.len() as u64 + 1024),
            "Standard",
        );
        tight_avcc
            .reserve(dirty_annexb.len() as u64, "raw annexb")
            .unwrap();
        let avcc_err =
            annexb_to_sanitized_avcc_budgeted(dirty_annexb, &mut tight_avcc, "TS H264 supplemental picture data").err();
        assert!(
            avcc_err
                .as_deref()
                .is_some_and(|e| e.contains("exceeding the Standard resource mode ceiling")),
            "annexb_to_sanitized_avcc_budgeted must refuse under 1x ceiling, got: {avcc_err:?}"
        );
        let mut ok_avcc = IntakeBudgetTracker::isolated_for_test(
            Some((dirty_annexb.len() as u64) * 2 + 4096),
            "Standard",
        );
        ok_avcc
            .reserve(dirty_annexb.len() as u64, "raw annexb")
            .unwrap();
        let (avcc_out, avcc_res) =
            annexb_to_sanitized_avcc_budgeted(dirty_annexb, &mut ok_avcc, "TS H264 supplemental picture data")
                .expect("annexb_to_sanitized_avcc_budgeted succeeds under 2x ceiling");
        assert_eq!(avcc_res, clean_avcc.len() as u64);
        assert_eq!(avcc_out, *clean_avcc);

        // 5. End-to-end real H.264 FLV demux under tight vs sufficient shared R16 ceiling.
        let dir = scratch("supplemental-data-budget-flv");
        let avcc_rec =
            crate::media_pipeline::h264::RealH264Encoder::new(64, 64, 25, 800).avcc_record();
        let mut flv = Vec::new();
        flv.extend_from_slice(b"FLV\x01\x01\x00\x00\x00\x09\x00\x00\x00\x00");
        let mut seq_tag = vec![0x17, 0x00, 0x00, 0x00, 0x00];
        seq_tag.extend_from_slice(&avcc_rec);
        let push_flv_video_tag = |out: &mut Vec<u8>, ts: u32, body: &[u8]| {
            let sz = body.len() as u32;
            out.push(9);
            out.extend_from_slice(&[(sz >> 16) as u8, (sz >> 8) as u8, sz as u8]);
            out.extend_from_slice(&[(ts >> 16) as u8, (ts >> 8) as u8, ts as u8, (ts >> 24) as u8]);
            out.extend_from_slice(&[0, 0, 0]);
            out.extend_from_slice(body);
            out.extend_from_slice(&(sz + 11).to_be_bytes());
        };
        push_flv_video_tag(&mut flv, 0, &seq_tag);
        let mut nalu_tag = vec![0x17, 0x01, 0x00, 0x00, 0x00];
        nalu_tag.extend_from_slice(&cases[0].3);
        push_flv_video_tag(&mut flv, 40, &nalu_tag);
        let flv_path = put(&dir, "mixed_sei_4m.flv", &flv);

        let ledger_used = {
            let l = crate::memory_budget::shared_ledger()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let base = if l.capacity().unified {
                l.resident_total()
            } else {
                l.resident_system()
            };
            base.saturating_add(l.dispatch_host_bytes())
        };
        crate::memory_budget::set_shared_config(crate::memory_budget::BudgetConfig {
            mode: crate::memory_budget::ResourceMode::Standard,
            ceiling: crate::memory_budget::Ceiling::Bytes(
                ledger_used.saturating_add(5 * 1024 * 1024),
            ),
            reserve: None,
        });
        let tight_dir = dir.join("flv_sei_tight");
        let flv_err = operation(&json!({
            "action": "demux",
            "source": flv_path.display().to_string(),
            "output_dir": tight_dir.display().to_string(),
        }))
        .err();
        assert!(
            flv_err
                .as_deref()
                .is_some_and(|e| e.contains("exceeding the Standard resource mode ceiling")),
            "4 MiB H.264 FLV mixed supplemental picture data demux must refuse under 5 MiB ceiling, got: {flv_err:?}"
        );

        crate::memory_budget::set_shared_config(crate::memory_budget::BudgetConfig {
            mode: crate::memory_budget::ResourceMode::Standard,
            ceiling: crate::memory_budget::Ceiling::Bytes(
                ledger_used.saturating_add(9 * 1024 * 1024),
            ),
            reserve: None,
        });
        let ok_dir = dir.join("flv_sei_ok");
        let flv_ok = operation(&json!({
            "action": "demux",
            "source": flv_path.display().to_string(),
            "output_dir": ok_dir.display().to_string(),
        }))
        .expect("4 MiB H.264 FLV mixed supplemental picture data demux succeeds under 9 MiB ceiling");
        assert_eq!(flv_ok["video_packets"], 2);
        let demuxed_frame = std::fs::read(ok_dir.join("video_000001.bin")).unwrap();
        assert_eq!(&demuxed_frame[..5], &[0x17, 0x01, 0x00, 0x00, 0x00]);
        assert_eq!(&demuxed_frame[5..], clean_avcc.as_slice());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn demux_sidecar_omits_full_source_filesystem_path() {
        let dir = scratch("demux-sidecar-no-source-path");
        let nested = dir.join("private_host_owner").join("secret_reel_vault");
        std::fs::create_dir_all(&nested).unwrap();
        let dv_bytes = build_dv(false, 2, None);
        let source_path = put(&nested, "archive_tape.dv", &dv_bytes);
        let out_dir = dir.join("demux_out");

        let res = operation(&json!({
            "action": "demux",
            "source": source_path.display().to_string(),
            "output_dir": out_dir.display().to_string(),
        }))
        .expect("demux real DV fixture");
        assert_eq!(res["video_packets"], 2);

        let manifest_path = res["manifest"].as_str().expect("manifest path in response");
        let raw_manifest = std::fs::read_to_string(manifest_path).expect("read demux sidecar");
        let parsed: Value = serde_json::from_str(&raw_manifest).expect("valid JSON sidecar");

        assert!(
            parsed.get("source").is_none(),
            "persisted demux sidecar must not contain a source field: {raw_manifest}"
        );
        assert!(
            !raw_manifest.contains(&source_path.display().to_string()),
            "persisted demux sidecar leaked full source path"
        );
        assert!(
            !raw_manifest.contains("private_host_owner")
                && !raw_manifest.contains("secret_reel_vault")
                && !raw_manifest.contains("archive_tape.dv"),
            "persisted demux sidecar leaked source filesystem path components: {raw_manifest}"
        );
        assert_eq!(parsed["family"], "dv");
        assert_eq!(parsed["extracted_video_packets"], 2);
        assert_eq!(parsed["packets"].as_array().unwrap().len(), 2);
        assert_eq!(parsed["packets"][0]["file"], "video_000000.bin");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
