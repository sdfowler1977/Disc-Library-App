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
    fs::{File, metadata},
    io::{Read, Seek, SeekFrom},
    path::Path,
};

type R<T> = Result<T, String>;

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
}

impl LegacyFamily {
    /// The family as a plain label.
    pub fn name(self) -> &'static str {
        match self {
            Self::Dv => "dv",
            Self::Flv => "flv",
            Self::Avi => "avi",
            Self::BinkFirst | Self::BinkSecond => "bink",
        }
    }
}

/// The picture or sound coding a legacy container states.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LegacyCodec {
    /// Digital video tape coding.
    Dv,
    /// The third generation picture coding of a Flash file.
    H263,
    /// The VP6 picture coding of a Flash file.
    Vp6,
    /// The advanced picture coding of a Flash or an interleaved file.
    H264,
    /// The high efficiency picture coding of a Flash file.
    Hevc,
    /// The motion jpeg coding of an interleaved file.
    Mjpeg,
    /// The Bink coding.
    Bink,
    /// Pulse code modulation sound.
    Pcm,
    /// Layer three sound.
    Mp3,
    /// Advanced audio coding sound.
    Aac,
    /// Audio coding third generation sound.
    Ac3,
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
            Self::H263 => "h263",
            Self::Vp6 => "vp6",
            Self::H264 => "h264",
            Self::Hevc => "hevc",
            Self::Mjpeg => "mjpeg",
            Self::Bink => "bink",
            Self::Pcm => "pcm",
            Self::Mp3 => "mp3",
            Self::Aac => "aac",
            Self::Ac3 => "ac3",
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

/// Read what the own headers of one legacy file state.
pub fn probe(path: &Path) -> R<LegacySurvey> {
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
        LegacyFamily::Dv => probe_dv(&head, size),
        LegacyFamily::Flv => probe_flv(path, size),
        LegacyFamily::Avi => probe_avi(path, size),
        LegacyFamily::BinkFirst | LegacyFamily::BinkSecond => probe_bink(&head, size),
    }?;
    survey.family = family;
    survey.size_bytes = size;
    Ok(survey)
}

/// Locate the frame packets of one legacy file.
pub fn demux(path: &Path) -> R<LegacyDemux> {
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
fn probe_dv(head: &[u8], size: u64) -> R<LegacySurvey> {
    if head.is_empty() {
        return Err("The tape file has no frame header".into());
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
        packets.push(FramePacket {
            frame,
            kind: PacketKind::Video,
            track: None,
            offset: frame * frame_bytes,
            size: frame_bytes,
            keyframe: true,
            timestamp_ms: Some(frame_millis(frame, num, den)),
        });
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

    /// Read the first byte of a tag body, leaving the pass where it was.
    fn read_first_byte(&mut self, tag: &FlvTag) -> R<u8> {
        let mut byte = [0u8; 1];
        self.file
            .seek(SeekFrom::Start(tag.offset))
            .map_err(|e| format!("Cannot read the file: {e}"))?;
        let filled = read_partial(&mut self.file, &mut byte)?;
        if filled < byte.len() {
            return Err("The Flash file ends inside a tag".into());
        }
        self.file
            .seek(SeekFrom::Start(self.position))
            .map_err(|e| format!("Cannot read the file: {e}"))?;
        Ok(byte[0])
    }

    /// Read the body of a tag into a buffer.
    fn read_body(&mut self, tag: &FlvTag, buffer: &mut Vec<u8>) -> R<()> {
        self.file
            .seek(SeekFrom::Start(tag.offset))
            .map_err(|e| format!("Cannot read the file: {e}"))?;
        buffer.clear();
        buffer.resize(tag.size as usize, 0);
        let filled = read_partial(&mut self.file, buffer)?;
        if filled < buffer.len() {
            return Err("The Flash file ends inside a tag".into());
        }
        Ok(())
    }
}

/// Read the metadata record of a script tag.
fn read_flv_metadata(body: &[u8]) -> Option<FlvMetadata> {
    let mut reader = AmfReader::new(body);
    let name = reader.string()?;
    if name != "onMetaData" {
        return None;
    }
    // The value that follows an onMetaData name is an array of properties.
    if reader.u8()? != 0x08 {
        return None;
    }
    let count = reader.u32()?;
    let mut meta = FlvMetadata::default();
    for _ in 0..count.min(1024) {
        let key = reader.string()?;
        match reader.value()? {
            AmfScalar::Number(number) => match key.as_str() {
                "duration" if number >= 0.0 => {
                    meta.duration_ms = Some((number * 1000.0).round() as u64)
                }
                "width" if number > 0.0 => meta.width = Some(number as u32),
                "height" if number > 0.0 => meta.height = Some(number as u32),
                "framerate" | "frame rate" | "frm rate" if (1.0..=240.0).contains(&number) => {
                    meta.fps = Some(((number * 1000.0).round() as u32, 1000))
                }
                _ => {}
            },
            AmfScalar::Text | AmfScalar::Other => {}
        }
    }
    Some(meta)
}

/// The picture size an advanced video coding configuration record states.
fn avc_config_size(body: &[u8]) -> Option<(u32, u32)> {
    // A configuration record follows the five byte tag header of the tag.
    let record = body.get(5..)?;
    if record.len() < 11 || record[0] != 1 {
        return None;
    }
    let sps_count = u32::from(record[6] & 0x1F);
    if sps_count == 0 {
        return None;
    }
    let length = u16::from_be_bytes([record[7], record[8]]) as usize;
    let sps = record.get(9..9 + length)?;
    sps_size(sps)
}

/// The picture size a sequence parameter set states.
fn sps_size(nal: &[u8]) -> Option<(u32, u32)> {
    // A sequence parameter set sits behind its nal header byte.
    let start = if nal.first() == Some(&0x67) && nal.len() > 1 {
        1
    } else {
        0
    };
    let mut reader = BitReader::new(&nal[start..]);
    let profile = reader.bits(8)?;
    let _constraints = reader.bits(8)?;
    let _level = reader.bits(8)?;
    let _sps_id = reader.ue()?;
    if matches!(
        profile,
        100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135
    ) {
        let chroma = reader.ue()?;
        if chroma == 3 {
            if reader.bits(1)? == 1 {
                let _ = reader.ue()?;
            }
        }
        let _ = reader.ue()?;
        let _ = reader.ue()?;
        let _ = reader.bits(1)?;
        if reader.bits(1)? == 1 {
            skip_scaling_lists(&mut reader)?;
        }
    }
    let _ = reader.ue()?;
    let poc_type = reader.ue()?;
    if poc_type == 0 {
        let _ = reader.ue()?;
    } else if poc_type == 1 {
        let _ = reader.bits(1)?;
        let _ = reader.ue()?;
        let _ = reader.ue()?;
        let _ = reader.bits(1)?;
    }
    let _ = reader.ue()?;
    let _ = reader.bits(1)?;
    let width_mbs = reader.ue()?;
    let height_mus = reader.ue()?;
    let frame_mbs_only = reader.bits(1)?;
    if frame_mbs_only == 0 {
        let _ = reader.bits(1)?;
    }
    let _ = reader.bits(1)?;
    let crop_left = reader.ue()?;
    let crop_right = reader.ue()?;
    let crop_top = reader.ue()?;
    let crop_bottom = reader.ue()?;
    let width = (width_mbs + 1) * 16 - crop_left - crop_right;
    let field_multiplier = if frame_mbs_only == 1 { 1 } else { 2 };
    let height = (height_mus + 1) * 16 * field_multiplier - crop_top - crop_bottom;
    if width == 0 || height == 0 {
        return None;
    }
    Some((width, height))
}

/// Walk past the scaling lists of a high profile sequence parameter set.
fn skip_scaling_lists(reader: &mut BitReader) -> Option<()> {
    for count in [16u32, 16, 16, 16, 16, 16, 64, 64] {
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

    /// Read one value and walk past whatever it holds.
    fn value(&mut self) -> Option<AmfScalar> {
        match self.u8()? {
            0x00 => Some(AmfScalar::Number(self.f64()?)),
            0x01 => {
                self.u8()?;
                Some(AmfScalar::Other)
            }
            0x02 => {
                self.string()?;
                Some(AmfScalar::Text)
            }
            0x03 => {
                // An object: properties until the empty key and the end marker.
                loop {
                    let key = self.string()?;
                    if key.is_empty() && self.data.get(self.at) == Some(&0x09) {
                        self.at += 1;
                        break;
                    }
                    self.value()?;
                }
                Some(AmfScalar::Other)
            }
            0x05 | 0x06 => Some(AmfScalar::Other),
            0x08 => {
                let count = self.u32()?;
                for _ in 0..count.min(4096) {
                    let _ = self.string()?;
                    self.value()?;
                }
                Some(AmfScalar::Other)
            }
            0x0A => {
                let count = self.u32()?;
                for _ in 0..count.min(4096) {
                    self.value()?;
                }
                Some(AmfScalar::Other)
            }
            0x0B => {
                self.f64()?;
                self.u16()?;
                Some(AmfScalar::Other)
            }
            0x0C => {
                let length = self.u32()? as usize;
                self.skip(length)?;
                Some(AmfScalar::Other)
            }
            _ => None,
        }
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
    let mut video: Option<LegacyVideo> = None;
    let mut audio: Option<LegacyAudio> = None;
    let mut frames = 0u64;
    let mut last_timestamp = 0u64;
    let mut meta = FlvMetadata::default();
    let mut body = Vec::new();
    while let Some(tag) = walker.next()? {
        last_timestamp = tag.timestamp_ms;
        if tag.size == 0 {
            continue;
        }
        walker.read_body(&tag, &mut body)?;
        match tag.kind {
            9 => {
                let codec_id = body[0] & 0x0F;
                let is_sequence_header = codec_id == 7 && body.get(1) == Some(&0);
                if video.is_none() {
                    let mut track = LegacyVideo {
                        codec: match codec_id {
                            2 => LegacyCodec::H263,
                            4 | 5 => LegacyCodec::Vp6,
                            7 => LegacyCodec::H264,
                            12 => LegacyCodec::Hevc,
                            _ => LegacyCodec::Other,
                        },
                        label: format!("flv{codec_id}"),
                        ..LegacyVideo::default()
                    };
                    if is_sequence_header {
                        if let Some((width, height)) = avc_config_size(&body) {
                            track.width = width;
                            track.height = height;
                        }
                    }
                    video = Some(track);
                }
                if !is_sequence_header {
                    frames += 1;
                }
            }
            8 => {
                if audio.is_none() {
                    let sound = body[0];
                    audio = Some(LegacyAudio {
                        codec: match sound >> 4 {
                            0 | 1 | 7 => LegacyCodec::Pcm,
                            2 => LegacyCodec::Mp3,
                            10 => LegacyCodec::Aac,
                            _ => LegacyCodec::Other,
                        },
                        label: format!("flv-audio{}", sound >> 4),
                        sample_rate: Some(match (sound >> 2) & 0x03 {
                            0 => 5500,
                            1 => 11025,
                            2 => 22050,
                            _ => 44100,
                        }),
                        channels: Some(u32::from((sound & 0x01) + 1)),
                        bits: Some(if (sound >> 1) & 0x01 == 1 { 16 } else { 8 }),
                    });
                }
            }
            18 => {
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
    survey.audio = audio.into_iter().collect();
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
    let mut packets = Vec::new();
    let mut video_frame = 0u64;
    let mut audio_frame = 0u64;
    while let Some(tag) = walker.next()? {
        if tag.size == 0 {
            continue;
        }
        match tag.kind {
            9 => {
                let first = walker.read_first_byte(&tag)?;
                packets.push(FramePacket {
                    frame: video_frame,
                    kind: PacketKind::Video,
                    track: None,
                    offset: tag.offset,
                    size: tag.size,
                    keyframe: first >> 4 == 1,
                    timestamp_ms: Some(tag.timestamp_ms),
                });
                video_frame += 1;
            }
            8 => {
                packets.push(FramePacket {
                    frame: audio_frame,
                    kind: PacketKind::Audio,
                    track: Some(0),
                    offset: tag.offset,
                    size: tag.size,
                    keyframe: true,
                    timestamp_ms: Some(tag.timestamp_ms),
                });
                audio_frame += 1;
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
    /// The label the entry names a stream by.
    ckid: String,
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
    streams: Vec<AviStream>,
    index: Vec<AviIndexEntry>,
    movi_data_start: Option<u64>,
}

/// The coding an interleaved file's codec label names.
fn avi_codec(label: &str) -> LegacyCodec {
    match label {
        "MJPG" | "MJPEG" | "mjpg" => LegacyCodec::Mjpeg,
        "avc1" | "AVC1" | "H264" | "h264" | "x264" => LegacyCodec::H264,
        "dvhd" | "DVS " | "DVSD" => LegacyCodec::Dv,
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

/// Walk one pass of an interleaved file and collect what it states.
fn scan_avi(path: &Path) -> R<AviScan> {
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
    walk_avi(&mut file, 12, size, &mut scan)?;
    Ok(scan)
}

/// Walk the chunks of one list of an interleaved file.
fn walk_avi(file: &mut File, start: u64, end: u64, scan: &mut AviScan) -> R<()> {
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
                    b"hdrl" | b"strl" => walk_avi(file, body + 4, chunk_end, scan)?,
                    b"idx1" => read_avi_index(file, body + 4, chunk_end, scan)?,
                    b"movi" => scan.movi_data_start = Some(body + 4),
                    _ => {}
                }
            }
        } else if kind == b"idx1" {
            read_avi_index(file, body, chunk_end, scan)?;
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
        } else if kind == b"strf" && chunk_end >= body + 18 {
            let mut buffer = [0u8; 40];
            file.seek(SeekFrom::Start(body))
                .map_err(|e| format!("Cannot read the file: {e}"))?;
            let filled = read_partial(file, &mut buffer)?;
            if let Some(stream) = scan.streams.last_mut() {
                if stream.fcc_type == "vids" && filled >= 20 {
                    stream.width = le32(&buffer, 4).unwrap_or(0);
                    stream.height = le32(&buffer, 8).unwrap_or(0);
                    stream.codec_label =
                        String::from_utf8_lossy(&buffer[16..20]).trim_end().to_owned();
                } else if stream.fcc_type == "auds" && filled >= 18 {
                    stream.format_tag = le16(&buffer, 0);
                    stream.channels = le16(&buffer, 2).map(u32::from);
                    stream.sample_rate = le32(&buffer, 4);
                    stream.bits = le16(&buffer, 14).map(u32::from);
                }
            }
        }
        at = body + chunk_size + (chunk_size & 1);
    }
    Ok(())
}

/// Read the entries of an interleaved file index.
fn read_avi_index(file: &mut File, start: u64, end: u64, scan: &mut AviScan) -> R<()> {
    if end < start {
        return Ok(());
    }
    let count = ((end - start) / 16).min(1 << 24);
    let mut buffer = vec![0u8; (count * 16) as usize];
    file.seek(SeekFrom::Start(start))
        .map_err(|e| format!("Cannot read the file: {e}"))?;
    let filled = read_partial(file, &mut buffer)?;
    for entry in buffer[..filled - filled % 16].chunks(16) {
        scan.index.push(AviIndexEntry {
            ckid: String::from_utf8_lossy(&entry[..4]).trim_end().to_owned(),
            keyframe: le32(entry, 4).unwrap_or(0) & 0x10 != 0,
            offset: u64::from(le32(entry, 8).unwrap_or(0)),
            size: u64::from(le32(entry, 12).unwrap_or(0)),
        });
    }
    Ok(())
}

/// Read what an interleaved file states about itself.
fn probe_avi(path: &Path, size: u64) -> R<LegacySurvey> {
    let scan = scan_avi(path)?;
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
    let scan = scan_avi(path)?;
    if scan.index.is_empty() {
        return Err("The interleaved file carries no frame index".into());
    }
    if scan.streams.is_empty() {
        return Err("The interleaved file names no stream its index can belong to".into());
    }
    let mut packets = Vec::with_capacity(scan.index.len());
    let mut video_frame = 0u64;
    let mut audio_frame = 0u64;
    for entry in &scan.index {
        let Some(number) = entry.ckid.as_bytes().get(..2).and_then(hex_pair) else {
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
        packets.push(FramePacket {
            frame,
            kind,
            track: match kind {
                PacketKind::Video => None,
                PacketKind::Audio => Some(0),
            },
            offset: entry.offset,
            size: entry.size,
            keyframe: entry.keyframe,
            timestamp_ms,
        });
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
            packets.push(FramePacket {
                frame,
                kind: PacketKind::Audio,
                track: Some(track),
                offset: at + 4,
                size: audio_size,
                keyframe: true,
                timestamp_ms,
            });
            at += 4 + audio_size;
        }
        if at < end {
            packets.push(FramePacket {
                frame,
                kind: PacketKind::Video,
                track: None,
                offset: at,
                size: end - at,
                keyframe,
                timestamp_ms,
            });
        }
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

/// The command line entry for the legacy survey.
pub fn cli(a: &[String]) -> Option<String> {
    if a.get(1).map(|s| s.as_str()) != Some("--legacy-intake") {
        return None;
    }
    let paths: Vec<String> = a.iter().skip(2).cloned().collect();
    if paths.is_empty() {
        return Some(json!({"error": "Give the file to survey"}).to_string());
    }
    let mut files = Vec::new();
    for path in &paths {
        let mut entry = json!({ "path": path });
        match probe(Path::new(path)) {
            Ok(survey) => {
                if let (Some(target), Some(source)) =
                    (entry.as_object_mut(), report(&survey).as_object())
                {
                    for (key, value) in source {
                        target.insert(key.clone(), value.clone());
                    }
                }
                match demux(Path::new(path)) {
                    Ok(located) => {
                        let keyframes = located
                            .packets
                            .iter()
                            .filter(|p| p.kind == PacketKind::Video && p.keyframe)
                            .count();
                        entry["packets"] = json!(located.packets.len());
                        entry["video_keyframes"] = json!(keyframes);
                    }
                    Err(error) => {
                        entry["packets"] = json!(null);
                        entry["packet_error"] = json!(error);
                    }
                }
            }
            Err(error) => {
                entry["error"] = json!(error);
            }
        }
        files.push(entry);
    }
    Some(json!({ "files": files }).to_string())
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
}

fn legacy_data_home() -> std::path::PathBuf {
    if let Some(dir) = std::env::var_os("DISC_LIBRARY_DATA").filter(|value| !value.is_empty()) {
        return std::path::PathBuf::from(dir);
    }
    #[cfg(target_os = "windows")]
    {
        if let Some(base) = std::env::var_os("LOCALAPPDATA").filter(|value| !value.is_empty()) {
            return std::path::PathBuf::from(base).join("DiscLibrary");
        }
    }
    if let Some(base) = std::env::var_os("XDG_DATA_HOME").filter(|value| !value.is_empty()) {
        return std::path::PathBuf::from(base).join("DiscLibrary");
    }
    if let Some(home) = std::env::var_os("HOME").filter(|value| !value.is_empty()) {
        return std::path::PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("DiscLibrary");
    }
    std::env::temp_dir().join("DiscLibrary")
}

fn runtime_intake_settings() -> R<SettingsRegistry> {
    let path = legacy_data_home().join("studio.json");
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
    ];
    const BOOL_FIELDS: &[&str] = &[
        "preserve_timecode",
        "strict_header_validation",
        "demux_extract_audio",
    ];
    const ALLOWED: &[&str] = &[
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
        "preserve_timecode",
        "strict_header_validation",
        "demux_extract_audio",
        "default_output_container",
        "default_tv_system",
    ];
    let Some(object) = input.as_object() else {
        return Err("legacy_intake requires a JSON object input".into());
    };
    for key in object.keys() {
        if !ALLOWED.contains(&key.as_str()) {
            return Err(format!("Unknown legacy_intake field {key:?}"));
        }
    }
    for field in STRING_FIELDS {
        if let Some(value) = object.get(*field) {
            if !value.is_string() {
                return Err(format!("legacy_intake field {field:?} must be a string"));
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
    Ok(())
}

fn load_intake_settings(input: &Value) -> R<LegacyIntakeSettings> {
    validate_intake_input(input)?;
    let settings = runtime_intake_settings()?;
    let default_raw = settings
        .get_text("legacy_intake.default_output_container")
        .map_err(|e| e.to_string())?;
    let default_output_container =
        LegacyOutputContainer::parse(&default_raw).ok_or("Invalid legacy_intake.default_output_container")?;
    let preserve_timecode = settings
        .get_bool("legacy_intake.preserve_timecode")
        .map_err(|e| e.to_string())?;
    let strict_header_validation = settings
        .get_bool("legacy_intake.strict_header_validation")
        .map_err(|e| e.to_string())?;
    let demux_extract_audio = settings
        .get_bool("legacy_intake.demux_extract_audio")
        .map_err(|e| e.to_string())?;
    let default_tv_system = settings
        .get_text("legacy_intake.default_tv_system")
        .map_err(|e| e.to_string())?;
    let default_tv_system = match default_tv_system.to_ascii_lowercase().as_str() {
        "auto" | "ntsc" | "pal" => default_tv_system.to_ascii_lowercase(),
        _ => return Err("Invalid legacy_intake.default_tv_system".into()),
    };
    let default_output_container = match input
        .get("default_output_container")
        .and_then(Value::as_str)
    {
        Some(raw) => LegacyOutputContainer::parse(raw)
            .ok_or_else(|| format!("Unknown legacy output container {raw:?}"))?,
        None => default_output_container,
    };
    let preserve_timecode = match input.get("preserve_timecode") {
        Some(value) => value.as_bool().unwrap_or(preserve_timecode),
        None => preserve_timecode,
    };
    let strict_header_validation = match input.get("strict_header_validation") {
        Some(value) => value.as_bool().unwrap_or(strict_header_validation),
        None => strict_header_validation,
    };
    let demux_extract_audio = match input.get("demux_extract_audio") {
        Some(value) => value.as_bool().unwrap_or(demux_extract_audio),
        None => demux_extract_audio,
    };
    let requested_tv = input
        .get("tv_system")
        .and_then(Value::as_str)
        .or_else(|| input.get("default_tv_system").and_then(Value::as_str));
    let default_tv_system = match requested_tv {
        Some(raw) => match raw.to_ascii_lowercase().as_str() {
            "auto" | "ntsc" | "pal" => raw.to_ascii_lowercase(),
            _ => return Err(format!("Invalid legacy_intake tv system {raw:?}")),
        },
        None => default_tv_system,
    };
    Ok(LegacyIntakeSettings {
        default_output_container,
        preserve_timecode,
        strict_header_validation,
        demux_extract_audio,
        default_tv_system,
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
    let action = input
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("probe")
        .to_ascii_lowercase();
    let action = match action.as_str() {
        "probe" => "probe",
        "inspect" | "survey" => "inspect",
        "demux" | "extract" => "demux",
        "convert" | "remux" | "transcode" => "convert",
        other => {
            return Err(format!(
                "Unknown legacy_intake action {other:?}; expected probe, inspect, demux, convert, or remux"
            ))
        }
    };
    let source = source_input(input)?;
    let path = Path::new(source);
    let survey = probe(path)?;
    let head = read_head(path, 16384)?;
    validate_source_identity(path, survey.family)?;
    validate_strict_structure(path, survey.family, &head, survey.size_bytes, settings.strict_header_validation)?;
    let located = demux(path)?;
    if located.packets.is_empty() {
        return Err("The legacy file carries no video or audio packets".into());
    }
    validate_packet_ranges(path, located.family, &located.packets, survey.size_bytes)?;
    let tv_system = resolve_tv_system(&head, &survey, &settings);
    match action {
        "probe" | "inspect" => {
            let mut value = report(&survey);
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
        "convert" => convert_operation(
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
            let frame_bytes = dv_blocks_per_frame(pal) * DIF_BLOCK_SIZE as u64;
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
                    if tag.size > 0 {
                        let mut body = Vec::new();
                        walker.read_body(&tag, &mut body)?;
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
                let scan = scan_avi(path)?;
                if scan.index.is_empty() {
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

fn resolved_packet_offsets(
    path: &Path,
    family: LegacyFamily,
    packets: &[FramePacket],
    file_size: u64,
) -> R<Vec<u64>> {
    let movi = if family == LegacyFamily::Avi {
        scan_avi(path).ok().and_then(|scan| scan.movi_data_start)
    } else {
        None
    };
    let mut offsets = Vec::with_capacity(packets.len());
    for packet in packets {
        let absolute_ok = packet
            .offset
            .checked_add(packet.size)
            .is_some_and(|end| end <= file_size);
        let relative = movi.and_then(|start| start.checked_add(packet.offset));
        let relative_ok = relative
            .and_then(|start| start.checked_add(packet.size))
            .is_some_and(|end| end <= file_size);
        let offset = match (movi, relative) {
            (Some(start), Some(candidate))
                if relative_ok && (packet.offset < start || !absolute_ok) =>
            {
                candidate
            }
            _ => packet.offset,
        };
        if offset
            .checked_add(packet.size)
            .map_or(true, |end| end > file_size)
        {
            return Err(format!(
                "Legacy packet at byte {} with {} bytes lies outside the {file_size} byte file (truncated or corrupt container)",
                packet.offset, packet.size
            ));
        }
        offsets.push(offset);
    }
    Ok(offsets)
}

fn validate_packet_ranges(
    path: &Path,
    family: LegacyFamily,
    packets: &[FramePacket],
    file_size: u64,
) -> R<()> {
    let _ = resolved_packet_offsets(path, family, packets, file_size)?;
    Ok(())
}

fn read_packet_bytes(
    file: &mut File,
    packet: &FramePacket,
    offset: u64,
) -> R<Vec<u8>> {
    let length = usize::try_from(packet.size)
        .map_err(|_| "Legacy packet is too large for this machine")?;
    let mut data = vec![0u8; length];
    file.seek(SeekFrom::Start(offset))
        .map_err(|e| format!("Cannot read the file: {e}"))?;
    let filled = read_partial(file, &mut data)?;
    if filled < length {
        return Err("The legacy file ends inside a packet".into());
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
    if !settings.demux_extract_audio {
        return Err(
            "legacy_intake.demux_extract_audio is false; refusing to drop the source audio streams during demux".into(),
        );
    }
    let (output_dir, manifest_name) = resolve_demux_target(input)?;
    std::fs::create_dir_all(&output_dir).map_err(|e| format!("{}: {e}", output_dir.display()))?;
    let offsets = resolved_packet_offsets(path, located.family, &located.packets, survey.size_bytes)?;
    let mut file = File::open(path).map_err(|e| format!("Cannot open the file: {e}"))?;
    let mut entries = Vec::new();
    let mut files = Vec::new();
    let mut video_count = 0u64;
    let mut audio_files: std::collections::BTreeMap<u32, u64> = std::collections::BTreeMap::new();
    let mut extracted_video = 0usize;
    let mut extracted_audio = 0usize;
    for (packet, offset) in located.packets.iter().zip(offsets.iter().copied()) {
        if packet.size == 0 {
            continue;
        }
        let data = read_packet_bytes(&mut file, packet, offset)?;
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
        let destination = output_dir.join(&name);
        std::fs::write(&destination, &data)
            .map_err(|e| format!("{}: {e}", destination.display()))?;
        entries.push(json!({
            "file": name,
            "kind": match packet.kind { PacketKind::Video => "video", PacketKind::Audio => "audio" },
            "track": packet.track,
            "frame": packet.frame,
            "offset": packet.offset,
            "size": packet.size,
            "keyframe": packet.keyframe,
            "timestamp_ms": packet.timestamp_ms,
        }));
        files.push(destination.to_string_lossy().into_owned());
    }
    let manifest_path = output_dir.join(&manifest_name);
    let report = report(survey);
    let mut manifest = json!({
        "source": source,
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
    std::fs::write(&manifest_path, format!("{manifest_text}\n"))
        .map_err(|e| format!("{}: {e}", manifest_path.display()))?;
    Ok(json!({
        "action": "demux",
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
    if let Some(output) = first_input_string(input, &["output", "output_path", "destination"]) {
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
    } else if output_path == source_path {
        let name = format!("{source_stem}_converted.{}", container.extension());
        output_path.set_file_name(name);
    }
    if let Some(parent) = output_path.parent().filter(|parent| !parent.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    Ok((output_path, container))
}

#[derive(Clone, Debug)]
struct OutputSample {
    timestamp_ms: u64,
    duration_ms: u32,
    keyframe: bool,
    data: Vec<u8>,
}

#[derive(Clone, Debug)]
struct VideoTrackInput {
    fourcc: [u8; 4],
    codec: LegacyCodec,
    width: u16,
    height: u16,
    config: Vec<u8>,
    samples: Vec<OutputSample>,
}

#[derive(Clone, Debug)]
struct AudioTrackInput {
    fourcc: [u8; 4],
    codec: LegacyCodec,
    sample_rate: u32,
    channels: u16,
    bits: u16,
    config: Vec<u8>,
    samples: Vec<OutputSample>,
}

fn video_fourcc(codec: LegacyCodec) -> [u8; 4] {
    match codec {
        LegacyCodec::H264 => *b"avc1",
        LegacyCodec::Hevc => *b"hvc1",
        LegacyCodec::H263 => *b"s263",
        LegacyCodec::Vp6 => *b"VP6F",
        LegacyCodec::Mjpeg => *b"jpeg",
        LegacyCodec::Dv => *b"dvc ",
        LegacyCodec::Bink => *b"BINK",
        _ => *b"mp4v",
    }
}

fn audio_fourcc(codec: LegacyCodec) -> [u8; 4] {
    match codec {
        LegacyCodec::Pcm => *b"sowt",
        LegacyCodec::Mp3 => *b"mp4a",
        LegacyCodec::Aac => *b"mp4a",
        LegacyCodec::Ac3 => *b"ac-3",
        LegacyCodec::Other | LegacyCodec::Unknown => *b"mp4a",
        LegacyCodec::Dv | LegacyCodec::H263 | LegacyCodec::Vp6 | LegacyCodec::H264 | LegacyCodec::Hevc | LegacyCodec::Mjpeg | LegacyCodec::Bink => *b"mp4a",
    }
}

fn mkv_video_codec(codec: LegacyCodec) -> &'static [u8] {
    match codec {
        LegacyCodec::H264 => b"V_MPEG4/ISO/AVC",
        LegacyCodec::Hevc => b"V_MPEGH/ISO/HEVC",
        LegacyCodec::H263 => b"V_MPEG4/ISO/ASP",
        LegacyCodec::Vp6 => b"V_VP6",
        LegacyCodec::Mjpeg => b"V_MJPEG",
        LegacyCodec::Dv | LegacyCodec::Bink | LegacyCodec::Other | LegacyCodec::Unknown => {
            b"V_MS/VFW/FOURCC"
        }
        _ => b"V_MS/VFW/FOURCC",
    }
}

fn mkv_audio_codec(codec: LegacyCodec) -> &'static [u8] {
    match codec {
        LegacyCodec::Pcm => b"A_PCM/INT/LIT",
        LegacyCodec::Mp3 => b"A_MPEG/L3",
        LegacyCodec::Aac => b"A_AAC",
        LegacyCodec::Ac3 => b"A_AC3",
        _ => b"A_PCM/INT/LIT",
    }
}

fn default_video_duration_ms(fps_num: u32, fps_den: u32) -> u32 {
    if fps_num == 0 || fps_den == 0 {
        40
    } else {
        ((1000u64 * u64::from(fps_den)) / u64::from(fps_num)).max(1) as u32
    }
}

fn build_tracks(
    path: &Path,
    survey: &LegacySurvey,
    located: &LegacyDemux,
    strict_settings: &LegacyIntakeSettings,
) -> R<(Option<VideoTrackInput>, Vec<AudioTrackInput>)> {
    let offsets = resolved_packet_offsets(path, located.family, &located.packets, survey.size_bytes)?;
    let mut file = File::open(path).map_err(|e| format!("Cannot open the file: {e}"))?;
    let video_survey = survey.video.clone().unwrap_or_default();
    let default_fps = video_survey.fps.unwrap_or((25, 1));
    let default_video_ms = default_video_duration_ms(default_fps.0, default_fps.1);
    let mut video_samples: Vec<OutputSample> = Vec::new();
    let mut video_config: Vec<u8> = Vec::new();
    let mut audio_buckets: std::collections::BTreeMap<u32, Vec<OutputSample>> =
        std::collections::BTreeMap::new();
    let mut audio_configs: std::collections::BTreeMap<u32, Vec<u8>> =
        std::collections::BTreeMap::new();
    let mut video_clock_ms = 0u64;
    let mut audio_clocks: std::collections::BTreeMap<u32, u64> =
        std::collections::BTreeMap::new();
    for (packet, offset) in located.packets.iter().zip(offsets.iter().copied()) {
        if packet.size == 0 {
            continue;
        }
        let raw = read_packet_bytes(&mut file, packet, offset)?;
        match packet.kind {
            PacketKind::Video => {
                let payload = if located.family == LegacyFamily::Flv {
                    if raw.len() >= 5 && matches!(raw[0] & 0x0F, 7 | 12) {
                        if raw[1] == 0 {
                            if video_config.is_empty() && raw.len() > 5 {
                                video_config = raw[5..].to_vec();
                            }
                            continue;
                        }
                        let payload = raw[5..].to_vec();
                        if payload.is_empty() {
                            continue;
                        }
                        payload
                    } else if raw.len() > 1 {
                        raw[1..].to_vec()
                    } else {
                        raw
                    }
                } else {
                    raw
                };
                if payload.is_empty() {
                    continue;
                }
                let timestamp = packet.timestamp_ms.unwrap_or(video_clock_ms);
                video_clock_ms = timestamp.saturating_add(u64::from(default_video_ms));
                video_samples.push(OutputSample {
                    timestamp_ms: timestamp,
                    duration_ms: default_video_ms,
                    keyframe: packet.keyframe,
                    data: payload,
                });
            }
            PacketKind::Audio => {
                let track = packet.track.unwrap_or(0);
                let payload = if located.family == LegacyFamily::Flv {
                    if raw.len() >= 2 && raw[0] >> 4 == 10 {
                        if raw[1] == 0 {
                            let config = audio_configs.entry(track).or_default();
                            if config.is_empty() && raw.len() > 2 {
                                *config = raw[2..].to_vec();
                            }
                            continue;
                        }
                        let payload = raw[2..].to_vec();
                        if payload.is_empty() {
                            continue;
                        }
                        payload
                    } else if raw.len() > 1 {
                        raw[1..].to_vec()
                    } else {
                        raw
                    }
                } else {
                    raw
                };
                if payload.is_empty() {
                    continue;
                }
                let audio_survey = survey
                    .audio
                    .get(track as usize)
                    .or_else(|| survey.audio.first())
                    .cloned()
                    .unwrap_or_default();
                let sample_rate = audio_survey.sample_rate.unwrap_or(48_000).max(1);
                let channels = audio_survey.channels.unwrap_or(1).max(1);
                let bits = audio_survey.bits.unwrap_or(16).max(8);
                let bytes_per_second =
                    u64::from(sample_rate) * u64::from(channels) * u64::from(bits / 8);
                let default_ms = if audio_survey.codec == LegacyCodec::Pcm && bytes_per_second > 0 {
                    ((payload.len() as u64 * 1000) / bytes_per_second).max(1) as u32
                } else {
                    1024 * 1000 / sample_rate.max(1)
                };
                let clock = audio_clocks.entry(track).or_insert(0);
                let timestamp = packet.timestamp_ms.unwrap_or(*clock);
                *clock = timestamp.saturating_add(u64::from(default_ms));
                let entry = audio_buckets.entry(track).or_default();
                entry.push(OutputSample {
                    timestamp_ms: timestamp,
                    duration_ms: default_ms.max(1),
                    keyframe: true,
                    data: payload,
                });
            }
        }
    }
    let _ = strict_settings;
    let audio_tracks = audio_buckets
        .into_iter()
        .map(|(track, samples)| {
            let audio_survey = survey
                .audio
                .get(track as usize)
                .or_else(|| survey.audio.first())
                .cloned()
                .unwrap_or_default();
            let codec = if audio_survey.codec == LegacyCodec::Unknown {
                LegacyCodec::Pcm
            } else {
                audio_survey.codec
            };
            AudioTrackInput {
                fourcc: audio_fourcc(codec),
                codec,
                sample_rate: audio_survey.sample_rate.unwrap_or(48_000).max(1),
                channels: audio_survey.channels.unwrap_or(1).max(1) as u16,
                bits: audio_survey.bits.unwrap_or(16).max(8) as u16,
                config: audio_configs.remove(&track).unwrap_or_default(),
                samples,
            }
        })
        .collect::<Vec<_>>();
    let video_track = if video_samples.is_empty() {
        None
    } else {
        Some(VideoTrackInput {
            fourcc: video_fourcc(video_survey.codec),
            codec: video_survey.codec,
            width: u16::try_from(video_survey.width)
                .ok()
                .filter(|value| *value > 0)
                .unwrap_or(720),
            height: u16::try_from(video_survey.height)
                .ok()
                .filter(|value| *value > 0)
                .unwrap_or(480),
            config: video_config,
            samples: video_samples,
        })
    };
    Ok((video_track, audio_tracks))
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
    let explicit = first_input_string(input, &["container", "output_container", "format", "codec_container"])
        .map(|raw| {
            LegacyOutputContainer::parse(raw)
                .ok_or_else(|| format!("Unknown legacy output container {raw:?}"))
        })
        .transpose()?;
    let (output_path, container) =
        resolve_convert_target(input, path, explicit, settings)?;
    let (video_track, audio_tracks) = build_tracks(path, survey, located, settings)?;
    if video_track.is_none() && audio_tracks.is_empty() {
        return Err("The legacy file carries no packets that can be written".into());
    }
    let timecode = if settings.preserve_timecode {
        survey.timecode
    } else {
        None
    };
    let bytes = match container {
        LegacyOutputContainer::Mp4 => {
            write_iso_bmff(
                CompatibilityBrand::Mp4,
                video_track.as_ref(),
                &audio_tracks,
                timecode.as_ref(),
            )?
        }
        LegacyOutputContainer::HybridMp4 => write_iso_bmff(
            CompatibilityBrand::HybridMp4,
            video_track.as_ref(),
            &audio_tracks,
            timecode.as_ref(),
        )?,
        LegacyOutputContainer::Mov => write_iso_bmff(
            CompatibilityBrand::Mov,
            video_track.as_ref(),
            &audio_tracks,
            timecode.as_ref(),
        )?,
        LegacyOutputContainer::Mkv => write_matroska(
            false,
            video_track.as_ref(),
            &audio_tracks,
            timecode.as_ref(),
        )?,
        LegacyOutputContainer::Webm => write_matroska(
            true,
            video_track.as_ref(),
            &audio_tracks,
            timecode.as_ref(),
        )?,
        LegacyOutputContainer::Wav => {
            let pcm = audio_pcm(survey, &audio_tracks)?;
            write_wav(&pcm)
        }
        LegacyOutputContainer::Flac => {
            let pcm = audio_pcm(survey, &audio_tracks)?;
            write_flac(&pcm)?
        }
    };
    std::fs::write(&output_path, &bytes)
        .map_err(|e| format!("{}: {e}", output_path.display()))?;
    let video_packets = video_track.as_ref().map(|track| track.samples.len()).unwrap_or(0);
    let audio_packets: usize = audio_tracks.iter().map(|track| track.samples.len()).sum();
    Ok(json!({
        "action": "convert",
        "source": source,
        "family": survey.family.name(),
        "container": container.key(),
        "output": output_path.to_string_lossy(),
        "output_bytes": bytes.len(),
        "packets": video_packets + audio_packets,
        "video_packets": video_packets,
        "audio_packets": audio_packets,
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
// ISO BMFF / QuickTime writer (MP4, Hybrid MP4, MOV)
// ---------------------------------------------------------------------------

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

fn iso_timescale() -> u32 {
    1000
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

fn iso_video_entry(fourcc: [u8; 4], width: u16, height: u16, config: &[u8]) -> Vec<u8> {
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
    payload.extend_from_slice(&[0u8; 32]);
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
    let mut entry = Vec::new();
    entry.extend_from_slice(&((8 + payload.len()) as u32).to_be_bytes());
    entry.extend_from_slice(&fourcc);
    entry.extend_from_slice(&payload);
    entry
}

fn iso_audio_entry(fourcc: [u8; 4], channels: u16, sample_rate: u32, bits: u16) -> Vec<u8> {
    let mut payload = Vec::new();
    payload.extend_from_slice(&[0u8; 6]);
    payload.extend_from_slice(&1u16.to_be_bytes());
    payload.extend_from_slice(&[0u8; 8]);
    payload.extend_from_slice(&channels.max(1).to_be_bytes());
    payload.extend_from_slice(&bits.max(8).to_be_bytes());
    payload.extend_from_slice(&0u16.to_be_bytes());
    payload.extend_from_slice(&0u16.to_be_bytes());
    payload.extend_from_slice(&(sample_rate.max(1) << 16).to_be_bytes());
    let mut entry = Vec::new();
    entry.extend_from_slice(&((8 + payload.len()) as u32).to_be_bytes());
    entry.extend_from_slice(&fourcc);
    entry.extend_from_slice(&payload);
    entry
}

struct IsoTrackSpec<'a> {
    is_video: bool,
    fourcc: [u8; 4],
    width: u16,
    height: u16,
    channels: u16,
    sample_rate: u32,
    bits: u16,
    config: &'a [u8],
    samples: &'a [OutputSample],
}

fn iso_trak(spec: &IsoTrackSpec<'_>, chunk_offsets: &[u64], use_quicktime_handler: bool) -> Vec<u8> {
    let timescale = iso_timescale();
    let total_duration: u64 = spec.samples.iter().map(|s| u64::from(s.duration_ms)).sum();
    let mut stts_entries = Vec::new();
    let mut at = 0usize;
    while at < spec.samples.len() {
        let mut end = at + 1;
        while end < spec.samples.len() && spec.samples[end].duration_ms == spec.samples[at].duration_ms {
            end += 1;
        }
        stts_entries.extend_from_slice(&((end - at) as u32).to_be_bytes());
        stts_entries.extend_from_slice(&spec.samples[at].duration_ms.to_be_bytes());
        at = end;
    }
    let mut stts_body = Vec::new();
    stts_body.extend_from_slice(&((stts_entries.len() / 8) as u32).to_be_bytes());
    stts_body.extend_from_slice(&stts_entries);

    let mut stsc_body = Vec::new();
    stsc_body.extend_from_slice(&1u32.to_be_bytes());
    stsc_body.extend_from_slice(&1u32.to_be_bytes());
    stsc_body.extend_from_slice(&1u32.to_be_bytes());
    stsc_body.extend_from_slice(&1u32.to_be_bytes());

    let mut stsz_body = Vec::new();
    stsz_body.extend_from_slice(&0u32.to_be_bytes());
    stsz_body.extend_from_slice(&(spec.samples.len() as u32).to_be_bytes());
    for sample in spec.samples {
        stsz_body.extend_from_slice(&(sample.data.len() as u32).to_be_bytes());
    }

    let mut co64_body = Vec::new();
    co64_body.extend_from_slice(&(chunk_offsets.len() as u32).to_be_bytes());
    for offset in chunk_offsets {
        co64_body.extend_from_slice(&offset.to_be_bytes());
    }

    let entry = if spec.is_video {
        iso_video_entry(spec.fourcc, spec.width, spec.height, spec.config)
    } else {
        iso_audio_entry(spec.fourcc, spec.channels, spec.sample_rate, spec.bits)
    };
    let mut stsd_body = Vec::new();
    stsd_body.extend_from_slice(&1u32.to_be_bytes());
    stsd_body.extend_from_slice(&entry);

    let mut stbl = Vec::new();
    stbl.extend_from_slice(&mp4_full_box(b"stsd", 0, 0, &stsd_body));
    stbl.extend_from_slice(&mp4_full_box(b"stts", 0, 0, &stts_body));
    if spec.is_video && spec.samples.iter().any(|sample| !sample.keyframe) {
        let keys: Vec<u32> = spec
            .samples
            .iter()
            .enumerate()
            .filter_map(|(index, sample)| sample.keyframe.then_some((index + 1) as u32))
            .collect();
        let mut stss_body = Vec::new();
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
        let mut vmhd = Vec::new();
        vmhd.extend_from_slice(&0u16.to_be_bytes());
        vmhd.extend_from_slice(&[0u8; 6]);
        minf.extend_from_slice(&mp4_full_box(b"vmhd", 0, 1, &vmhd));
    } else {
        let mut smhd = Vec::new();
        smhd.extend_from_slice(&[0u8; 4]);
        minf.extend_from_slice(&mp4_full_box(b"smhd", 0, 0, &smhd));
    }
    let mut url = Vec::new();
    url.extend_from_slice(&[0u8; 4]);
    let url_box = mp4_full_box(b"url ", 0, 1, &url);
    let mut dref_body = Vec::new();
    dref_body.extend_from_slice(&1u32.to_be_bytes());
    dref_body.extend_from_slice(&url_box);
    minf.extend_from_slice(&mp4_box(b"dinf", &mp4_full_box(b"dref", 0, 0, &dref_body)));
    minf.extend_from_slice(&mp4_box(b"stbl", &stbl));

    let mut mdhd_body = Vec::new();
    mdhd_body.extend_from_slice(&0u32.to_be_bytes());
    mdhd_body.extend_from_slice(&0u32.to_be_bytes());
    mdhd_body.extend_from_slice(&timescale.to_be_bytes());
    mdhd_body.extend_from_slice(&(total_duration.min(u64::from(u32::MAX)) as u32).to_be_bytes());
    mdhd_body.extend_from_slice(&0u16.to_be_bytes());
    mdhd_body.extend_from_slice(&0u16.to_be_bytes());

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
    hdlr_body.extend_from_slice(if spec.is_video { b"VideoHandler\0" } else { b"SoundHandler\0" });

    let mut mdia = Vec::new();
    mdia.extend_from_slice(&mp4_full_box(b"mdhd", 0, 0, &mdhd_body));
    mdia.extend_from_slice(&mp4_full_box(b"hdlr", 0, 0, &hdlr_body));
    mdia.extend_from_slice(&mp4_box(b"minf", &minf));

    let mut tkhd_body = Vec::new();
    tkhd_body.extend_from_slice(&0u32.to_be_bytes());
    tkhd_body.extend_from_slice(&0u32.to_be_bytes());
    tkhd_body.extend_from_slice(&1u32.to_be_bytes()); // track id fixed per caller patch
    tkhd_body.extend_from_slice(&0u32.to_be_bytes());
    tkhd_body.extend_from_slice(&(total_duration.min(u64::from(u32::MAX)) as u32).to_be_bytes());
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

    let mut trak = Vec::new();
    trak.extend_from_slice(&mp4_full_box(b"tkhd", 0, 3, &tkhd_body));
    trak.extend_from_slice(&mp4_box(b"mdia", &mdia));
    mp4_box(b"trak", &trak)
}

fn iso_trak_numbered(
    spec: &IsoTrackSpec<'_>,
    track_id: u32,
    chunk_offsets: &[u64],
    use_quicktime_handler: bool,
) -> Vec<u8> {
    let mut trak = iso_trak(spec, chunk_offsets, use_quicktime_handler);
    // The track id sits at trak body offset 20 (box header 8 + fullbox 4 +
    // creation 4 + modification 4). Patch it into the encoded header.
    let id_offset = 8 + 8 + 4 + 4 + 4;
    if trak.len() >= id_offset + 4 {
        trak[id_offset..id_offset + 4].copy_from_slice(&track_id.to_be_bytes());
    }
    trak
}

fn write_iso_bmff(
    brand: CompatibilityBrand,
    video: Option<&VideoTrackInput>,
    audios: &[AudioTrackInput],
    timecode: Option<&LegacyTimecode>,
) -> R<Vec<u8>> {
    let mut specs: Vec<IsoTrackSpec<'_>> = Vec::new();
    if let Some(video) = video {
        specs.push(IsoTrackSpec {
            is_video: true,
            fourcc: video.fourcc,
            width: video.width,
            height: video.height,
            channels: 0,
            sample_rate: 0,
            bits: 0,
            config: &video.config,
            samples: &video.samples,
        });
    }
    for audio in audios {
        specs.push(IsoTrackSpec {
            is_video: false,
            fourcc: audio.fourcc,
            width: 0,
            height: 0,
            channels: audio.channels,
            sample_rate: audio.sample_rate,
            bits: audio.bits,
            config: &audio.config,
            samples: &audio.samples,
        });
    }
    if specs.is_empty() {
        return Err("No media samples are available for the container".into());
    }
    let use_quicktime = brand == CompatibilityBrand::Mov;
    let ftyp = iso_ftyp(brand);
    let build_moov = |offsets: &[Vec<u64>]| -> Vec<u8> {
        let total_duration: u64 = specs
            .iter()
            .flat_map(|spec| spec.samples.iter())
            .map(|sample| u64::from(sample.duration_ms))
            .max()
            .unwrap_or(0);
        let mut mvhd_body = Vec::new();
        mvhd_body.extend_from_slice(&0u32.to_be_bytes());
        mvhd_body.extend_from_slice(&0u32.to_be_bytes());
        mvhd_body.extend_from_slice(&iso_timescale().to_be_bytes());
        mvhd_body.extend_from_slice(&(total_duration.min(u64::from(u32::MAX)) as u32).to_be_bytes());
        mvhd_body.extend_from_slice(&0x0001_0000u32.to_be_bytes());
        mvhd_body.extend_from_slice(&0x0100u16.to_be_bytes());
        mvhd_body.extend_from_slice(&[0u8; 2]);
        mvhd_body.extend_from_slice(&[0u8; 8]);
        mvhd_body.extend_from_slice(&identity_matrix());
        mvhd_body.extend_from_slice(&[0u8; 24]);
        mvhd_body.extend_from_slice(&((specs.len() + 1) as u32).to_be_bytes());
        let mut moov_body = Vec::new();
        moov_body.extend_from_slice(&mp4_full_box(b"mvhd", 0, 0, &mvhd_body));
        for (index, spec) in specs.iter().enumerate() {
            moov_body.extend_from_slice(&iso_trak_numbered(
                spec,
                (index + 1) as u32,
                &offsets[index],
                use_quicktime,
            ));
        }
        let mut moov_payload = Vec::new();
        moov_payload.extend_from_slice(&moov_body);
        if let Some(tc) = timecode {
            let metadata = format!("TIMECODE={}", timecode_text(tc));
            moov_payload.extend_from_slice(&mp4_box(b"free", metadata.as_bytes()));
        }
        mp4_box(b"moov", &moov_payload)
    };
    let zero_offsets: Vec<Vec<u64>> = specs
        .iter()
        .map(|spec| vec![0u64; spec.samples.len()])
        .collect();
    let probe_moov = build_moov(&zero_offsets);
    let mut data_start = ftyp.len() + probe_moov.len() + 8;
    let mut actual_offsets: Vec<Vec<u64>> = Vec::new();
    let mut mdat_payload = Vec::new();
    for spec in &specs {
        let mut track_offsets = Vec::new();
        for sample in spec.samples {
            track_offsets.push(data_start as u64);
            mdat_payload.extend_from_slice(&sample.data);
            data_start += sample.data.len();
        }
        actual_offsets.push(track_offsets);
    }
    let moov = build_moov(&actual_offsets);
    let mut out = Vec::new();
    out.extend_from_slice(&ftyp);
    out.extend_from_slice(&moov);
    let mut mdat_header = Vec::new();
    mdat_header.extend_from_slice(&((8 + mdat_payload.len()) as u32).to_be_bytes());
    mdat_header.extend_from_slice(b"mdat");
    out.extend_from_slice(&mdat_header);
    out.extend_from_slice(&mdat_payload);
    Ok(out)
}

// ---------------------------------------------------------------------------
// Matroska / WebM EBML writer
// ---------------------------------------------------------------------------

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

fn write_matroska(
    webm: bool,
    video: Option<&VideoTrackInput>,
    audios: &[AudioTrackInput],
    timecode: Option<&LegacyTimecode>,
) -> R<Vec<u8>> {
    if video.is_none() && audios.is_empty() {
        return Err("No media samples are available for the Matroska container".into());
    }
    let mut header_body = Vec::new();
    ebml_push_uint(&mut header_body, 0x4286, 1);
    ebml_push_uint(&mut header_body, 0x42F7, 1);
    ebml_push_uint(&mut header_body, 0x42F2, 4);
    ebml_push_uint(&mut header_body, 0x42F3, 8);
    ebml_push_bytes(&mut header_body, 0x4282, if webm { b"webm" } else { b"matroska" });
    ebml_push_uint(&mut header_body, 0x4287, 4);
    ebml_push_uint(&mut header_body, 0x4285, 2);
    let header = ebml_elem(0x1A45_DFA3, &header_body);

    let mut tracks_body = Vec::new();
    let mut next_track = 1u64;
    let video_track_number = if let Some(video) = video {
        let number = next_track;
        next_track += 1;
        let mut track = Vec::new();
        ebml_push_uint(&mut track, 0xD7, number);
        ebml_push_uint(&mut track, 0x73C5, number);
        ebml_push_uint(&mut track, 0x83, 1);
        ebml_push_bytes(&mut track, 0x86, mkv_video_codec(video.codec));
        if !video.config.is_empty() {
            ebml_push_bytes(&mut track, 0x63A2, &video.config);
        }
        let mut settings = Vec::new();
        ebml_push_uint(&mut settings, 0xB0, u64::from(video.width));
        ebml_push_uint(&mut settings, 0xBA, u64::from(video.height));
        track.extend_from_slice(&ebml_elem(0xE0, &settings));
        tracks_body.extend_from_slice(&ebml_elem(0xAE, &track));
        Some(number)
    } else {
        None
    };
    let mut audio_numbers = Vec::new();
    for audio in audios {
        let number = next_track;
        next_track += 1;
        let mut track = Vec::new();
        ebml_push_uint(&mut track, 0xD7, number);
        ebml_push_uint(&mut track, 0x73C5, number);
        ebml_push_uint(&mut track, 0x83, 2);
        ebml_push_bytes(&mut track, 0x86, mkv_audio_codec(audio.codec));
        if !audio.config.is_empty() {
            ebml_push_bytes(&mut track, 0x63A2, &audio.config);
        }
        let mut settings = Vec::new();
        ebml_push_float(&mut settings, 0xB5, f64::from(audio.sample_rate.max(1)));
        ebml_push_uint(&mut settings, 0x9F, u64::from(audio.channels.max(1)));
        ebml_push_uint(&mut settings, 0x6264, u64::from(audio.bits.max(8)));
        track.extend_from_slice(&ebml_elem(0xE1, &settings));
        tracks_body.extend_from_slice(&ebml_elem(0xAE, &track));
        audio_numbers.push(number);
    }
    let tracks = ebml_elem(0x1654_AE6B, &tracks_body);

    let mut blocks: Vec<(u64, usize, u64, bool, &[u8])> = Vec::new();
    let mut order = 0usize;
    let mut duration_ms = 0u64;
    if let (Some(video), Some(number)) = (video, video_track_number) {
        for sample in &video.samples {
            duration_ms = duration_ms.max(sample.timestamp_ms + u64::from(sample.duration_ms));
            blocks.push((sample.timestamp_ms, order, number, sample.keyframe, &sample.data));
            order += 1;
        }
    }
    for (index, audio) in audios.iter().enumerate() {
        let Some(number) = audio_numbers.get(index).copied() else {
            continue;
        };
        for sample in &audio.samples {
            duration_ms = duration_ms.max(sample.timestamp_ms + u64::from(sample.duration_ms));
            blocks.push((sample.timestamp_ms, order, number, true, &sample.data));
            order += 1;
        }
    }
    blocks.sort_by_key(|(timestamp, order, _, _, _)| (*timestamp, *order));
    let mut cluster_buf = Vec::new();
    let mut cluster_start = 0u64;
    let mut cluster_open = false;
    let mut clusters = Vec::new();
    for (timestamp, _, track_number, keyframe, payload) in blocks {
        if cluster_open && timestamp.saturating_sub(cluster_start) > 30_000 {
            clusters.extend_from_slice(&ebml_elem(0x1F43_B675, &cluster_buf));
            cluster_buf.clear();
            cluster_open = false;
        }
        if !cluster_open {
            cluster_start = timestamp;
            ebml_push_uint(&mut cluster_buf, 0xE7, timestamp);
            cluster_open = true;
        }
        let relative = timestamp
            .saturating_sub(cluster_start)
            .min(i16::MAX as u64) as i16;
        let mut block = Vec::with_capacity(3 + payload.len());
        block.extend_from_slice(&ebml_track_vint(track_number));
        block.extend_from_slice(&relative.to_be_bytes());
        block.push(if keyframe { 0x80 } else { 0x00 });
        block.extend_from_slice(payload);
        cluster_buf.extend_from_slice(&ebml_elem(0xA3, &block));
    }
    if cluster_open && !cluster_buf.is_empty() {
        clusters.extend_from_slice(&ebml_elem(0x1F43_B675, &cluster_buf));
    }
    let mut segment_body = Vec::new();
    let mut info_body = Vec::new();
    ebml_push_uint(&mut info_body, 0x2AD7_B1, 1_000_000);
    ebml_push_bytes(&mut info_body, 0x4D80, b"");
    ebml_push_bytes(&mut info_body, 0x5741, b"");
    ebml_push_float(&mut info_body, 0x4489, duration_ms.max(1) as f64);
    if let Some(tc) = timecode {
        ebml_push_bytes(&mut info_body, 0x7BA9, format!("TIMECODE={}", timecode_text(tc)).as_bytes());
    }
    segment_body.extend_from_slice(&ebml_elem(0x1549_A966, &info_body));
    segment_body.extend_from_slice(&tracks);
    segment_body.extend_from_slice(&clusters);
    let mut out = Vec::new();
    out.extend_from_slice(&header);
    out.extend_from_slice(&ebml_elem(0x1853_8067, &segment_body));
    Ok(out)
}

// ---------------------------------------------------------------------------
// PCM, WAV and FLAC output writers
// ---------------------------------------------------------------------------

struct PcmSource {
    sample_rate: u32,
    channels: u16,
    bits: u16,
    data: Vec<u8>,
}

fn audio_pcm(survey: &LegacySurvey, audios: &[AudioTrackInput]) -> R<PcmSource> {
    let survey_audio = survey.audio.first().cloned().unwrap_or_default();
    if survey_audio.codec != LegacyCodec::Pcm {
        return Err(format!(
            "WAV/FLAC output requires PCM audio; the source audio codec is {}",
            survey_audio.codec.name()
        ));
    }
    let sample_rate = survey_audio.sample_rate.unwrap_or(48_000).max(1);
    let channels = survey_audio.channels.unwrap_or(1).clamp(1, 8) as u16;
    let bits = survey_audio.bits.unwrap_or(16).clamp(8, 32) as u16;
    let mut data = Vec::new();
    for audio in audios {
        for sample in &audio.samples {
            data.extend_from_slice(&sample.data);
        }
    }
    let block_align = usize::from(channels) * (usize::from(bits) / 8).max(1);
    if block_align > 0 && !data.is_empty() {
        let usable = data.len() - (data.len() % block_align);
        data.truncate(usable);
    }
    if data.is_empty() {
        return Err("The legacy file carries no PCM audio samples for WAV/FLAC output".into());
    }
    Ok(PcmSource {
        sample_rate,
        channels,
        bits,
        data,
    })
}

fn write_wav(pcm: &PcmSource) -> Vec<u8> {
    let channels = pcm.channels.max(1);
    let bits = pcm.bits.max(8);
    let block_align = u32::from(channels) * (u32::from(bits) / 8).max(1);
    let mut data = pcm.data.clone();
    let align = block_align as usize;
    if align > 0 && data.len() % align != 0 {
        data.truncate(data.len() - data.len() % align);
    }
    if data.is_empty() {
        data.extend_from_slice(&[0u8; 2]);
    }
    if data.len() % 2 == 1 {
        data.push(0);
    }
    let byte_rate = pcm.sample_rate.saturating_mul(block_align);
    let data_len = data.len() as u32;
    let mut out = Vec::with_capacity(44 + data.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36u32.saturating_add(data_len)).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&pcm.sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&(block_align as u16).to_le_bytes());
    out.extend_from_slice(&bits.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(&data);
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

fn pcm_to_flac_samples(pcm: &PcmSource) -> R<(Vec<i16>, u16)> {
    let channels = pcm.channels.clamp(1, 2) as usize;
    let source_channels = pcm.channels.max(1) as usize;
    let bits = pcm.bits;
    if !matches!(bits, 8 | 16) {
        return Err(format!(
            "FLAC output supports 8-bit or 16-bit PCM; the source records {bits}-bit samples"
        ));
    }
    let bytes_per_sample = (usize::from(bits) / 8).max(1);
    let frame_bytes = source_channels * bytes_per_sample;
    let frames = if frame_bytes > 0 { pcm.data.len() / frame_bytes } else { 0 };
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
        let count = (total_frames - start).min(block_size);
        let count = count.max(1);
        let padded = count.max(16);
        let frame_channels = channels as usize;
        let mut frame = Vec::new();
        frame.push(0xFF);
        frame.push(0xF8);
        frame.push(0x70);
        let channel_assignment = if frame_channels == 1 { 0u8 } else { 1u8 };
        frame.push((channel_assignment << 4) | (4 << 1));
        frame.extend_from_slice(&flac_utf8_number(frame_index));
        let blocksize_field = if padded >= 16 {
            (padded - 1) as u16
        } else {
            15u16
        };
        frame.extend_from_slice(&blocksize_field.to_be_bytes());
        let crc8 = flac_crc8(&frame);
        frame.push(crc8);
        for channel in 0..frame_channels {
            frame.push(0x02);
            for index in 0..padded {
                let source_index = (start + index).min(total_frames - 1);
                let sample = samples[source_index * frame_channels + channel];
                frame.extend_from_slice(&sample.to_be_bytes());
            }
        }
        while frame.len() % 8 != 0 {
            frame.push(0);
        }
        let crc16 = flac_crc16(&frame);
        frame.extend_from_slice(&crc16.to_be_bytes());
        min_block = min_block.min(padded as u16);
        max_block = max_block.max(padded as u16);
        frames.extend_from_slice(&frame);
        frame_index += 1;
        encoded_frames += padded as u64;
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

    /// A scratch directory for one test.
    fn scratch(tag: &str) -> PathBuf {
        let seq = NEXT_SCRATCH.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "disc-legacy-intake-{}-{seq}-{tag}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("scratch");
        path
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

    /// A baseline sequence parameter set stating a picture size in macroblocks.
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
        writer.bits(1, 1);
        writer.bits(1, 0);
        writer.ue(0);
        writer.ue(0);
        writer.ue(0);
        writer.ue(0);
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
}