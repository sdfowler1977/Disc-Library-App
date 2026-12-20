//! A live recording that survives an interrupted write, splits itself at
//! keyframes, carries the markers the operator sets, and remuxes from a
//! Matroska recording into a fragmented movie without re-encoding a single
//! sample.
//!
//! The recorder writes an ordinary fragmented MP4. It puts a file type box
//! and a movie header at the front of every segment, declaring the tracks
//! but no samples, then appends one movie fragment and one media data box
//! per durable boundary. A fragment is built in memory, written in a single
//! call and synchronized, so at any moment the file on disk ends either at
//! a fragment boundary or part-way through one fragment. Nothing is ever
//! rewritten in place, so a recording that loses power part-way through a
//! fragment still holds every earlier fragment intact.
//!
//! A recording splits itself into segment files when it reaches a length or
//! a duration the caller chose, and it splits only at a keyframe: the
//! moment a segment reaches its limit the recording waits for the next
//! keyframe, closes the segment, and starts the next one with that
//! keyframe. Neither limit is a ceiling. A caller that sets no limit
//! records one segment; a caller that sets a large one records long
//! segments; nothing in the module caps a segment size or duration.
//!
//! Chapter markers are written the moment the operator sets them. A marker
//! is appended to the current segment as a small metadata box carrying the
//! recording clock and the title, written in one call and synchronized, so
//! a marker survives an interruption that happens before the next sample.
//!
//! The Matroska writer streams clusters of simple blocks into a segment
//! element of unknown size, the way a Matroska recorder does, and splits
//! its own files at keyframes under the same policy. It declares a
//! millisecond timestamp scale, the scale Matroska muxers use, and it names
//! every codec from the table of codecs this module writes and reads, so a
//! file it produces carries no setting a player has to guess. The remuxer
//! reads such a file back and writes a finished fragmented-movie-compatible
//! MP4 whose samples are the source blocks byte for byte, whose sample
//! intervals are the source timestamps exactly, and whose only boxes are
//! the boxes a player needs: a file type box, a movie header and one media
//! data box. A Matroska simple block carries no duration, so the remuxer
//! takes the duration of a sample from the interval to the next timestamp
//! of its track, and the last sample of a track takes the duration of the
//! one before it, because a file gives no later timestamp.
//!
//! The Matroska element identifiers below follow the Matroska element
//! registry for the elements this module declares. The identifier table is
//! declared here so the writer and the reader agree:
//!
//! ```text
//! 1A45DFA3 EBML header          18538067 Segment
//!   4282   EBMLVersion            1549A966 Info
//!   42F2   EBMLReadVersion          2AD7B1 TimestampScale
//!   42F3   EBMLMaxIDLength        1654AE6B Tracks
//!   42F7   EBMLMaxSizeLength        AE    TrackEntry
//!   4287   DocType                  D7    TrackNumber
//!   4285   DocTypeVersion           83    TrackType
//!                                 1F43B675 Cluster
//!                                   E7    Timecode
//!                                   A3    SimpleBlock
//!                                 1043A770 Chapters
//!                                   B6    ChapterAtom
//!                                   91    ChapterTimeStart
//!                                   80    ChapterDisplay
//!                                   85    ChapterString
//! ```
//!
//! Everything here is owned Rust. No outside program is started, no crate
//! beyond the standard library is used, the module holds no unsafe code,
//! and no file name, setting or ceiling is hidden inside it: every limit
//! and every name is passed to it by the caller.

use std::fs::{read, File};
use std::io::{ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// The outcome of an operation that can fail.
pub type R<T> = Result<T, String>;

// ---------------------------------------------------------------------------
// The split policy, the tracks and the markers
// ---------------------------------------------------------------------------

/// When and how large a segment file may grow before the recording splits.
///
/// Both limits are optional and neither is a ceiling. A segment splits at
/// the first keyframe that arrives at or after the moment a limit is
/// reached, so a recording with no limit set runs as one segment, a
/// recording with a duration limit splits on duration, and a recording with
/// a byte limit splits on size. A limit of zero is a real limit: the
/// recording splits at every keyframe.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SplitPolicy {
    /// The playing time a segment may reach before the recording looks for
    /// the next keyframe. `None` leaves the duration alone.
    pub max_segment_time: Option<Duration>,
    /// The file size a segment may reach before the recording looks for the
    /// next keyframe. `None` leaves the size alone.
    pub max_segment_bytes: Option<u64>,
}

impl SplitPolicy {
    /// A policy with the two limits the caller chose.
    pub fn new(max_segment_time: Option<Duration>, max_segment_bytes: Option<u64>) -> Self {
        Self {
            max_segment_time,
            max_segment_bytes,
        }
    }

    /// A policy with no limit: the recording runs as one segment.
    pub fn unbounded() -> Self {
        Self::default()
    }
}

/// One track a recording carries.
///
/// The recorder writes a track into the movie header of every segment once,
/// before the first sample, and never changes it afterwards. A crash
/// therefore cannot leave a track half described: either the header is on
/// disk and whole, or the segment holds no fragments at all.
pub struct TrackSpec {
    /// `vide` for a picture track, `soun` for a sound track.
    pub handler: [u8; 4],
    /// The sample entry fourcc, such as `avc1`, `mp4a` or `ac-3`.
    pub codec: [u8; 4],
    /// Media time units per second.
    pub timescale: u32,
    /// Picture width in pixels. Zero for a sound track.
    pub width: u32,
    /// Picture height in pixels. Zero for a sound track.
    pub height: u32,
    /// ISO 639-2 code for the language of the track.
    pub language: [u8; 3],
    /// The sample entry body: the fixed fields the entry format requires,
    /// followed by the configuration box that describes the codec.
    pub sample_entry: Vec<u8>,
}

impl TrackSpec {
    /// A picture track carrying H.264 described by an `avcC` record.
    pub fn picture(
        width: u32,
        height: u32,
        timescale: u32,
        language: [u8; 3],
        avc_config: &[u8],
    ) -> TrackSpec {
        TrackSpec::picture_with(
            *b"avc1",
            *b"avcC",
            width,
            height,
            timescale,
            language,
            avc_config,
        )
    }

    /// A picture track carrying the codec named by `codec`.
    ///
    /// `config_box` names the box that describes the codec inside the
    /// sample entry: `avcC` for H.264, `hvcC` for H.265. Both are visual
    /// sample entries and lay down the same seventy-eight fixed bytes.
    pub fn picture_with(
        codec: [u8; 4],
        config_box: [u8; 4],
        width: u32,
        height: u32,
        timescale: u32,
        language: [u8; 3],
        config: &[u8],
    ) -> TrackSpec {
        let mut entry = Vec::with_capacity(78 + 8 + config.len());
        entry.extend_from_slice(&[0u8; 6]);
        entry.extend_from_slice(&1u16.to_be_bytes());
        entry.extend_from_slice(&[0u8; 16]);
        entry.extend_from_slice(&(width as u16).to_be_bytes());
        entry.extend_from_slice(&(height as u16).to_be_bytes());
        entry.extend_from_slice(&0x0048_0000u32.to_be_bytes());
        entry.extend_from_slice(&0x0048_0000u32.to_be_bytes());
        entry.extend_from_slice(&0u32.to_be_bytes());
        entry.extend_from_slice(&1u16.to_be_bytes());
        entry.extend_from_slice(&[0u8; 32]);
        entry.extend_from_slice(&0x0018u16.to_be_bytes());
        entry.extend_from_slice(&(-1i16).to_be_bytes());
        entry.extend_from_slice(&box_of(&config_box, config));
        TrackSpec {
            handler: *b"vide",
            codec,
            timescale,
            width,
            height,
            language,
            sample_entry: entry,
        }
    }

    /// A sound track carrying the codec named by `codec`.
    ///
    /// `config` is the codec's configuration box, written into the sample
    /// entry unchanged: an `esds` for AAC, a `dac3` for Dolby Digital.
    pub fn sound(
        codec: [u8; 4],
        sample_rate: u32,
        channels: u16,
        language: [u8; 3],
        config: &[u8],
    ) -> TrackSpec {
        let mut entry = Vec::with_capacity(28 + config.len());
        entry.extend_from_slice(&[0u8; 6]);
        entry.extend_from_slice(&1u16.to_be_bytes());
        entry.extend_from_slice(&[0u8; 8]);
        entry.extend_from_slice(&channels.to_be_bytes());
        entry.extend_from_slice(&16u16.to_be_bytes());
        entry.extend_from_slice(&0u16.to_be_bytes());
        entry.extend_from_slice(&0u16.to_be_bytes());
        entry.extend_from_slice(&(sample_rate << 16).to_be_bytes());
        entry.extend_from_slice(config);
        TrackSpec {
            handler: *b"soun",
            codec,
            timescale: sample_rate,
            width: 0,
            height: 0,
            language,
            sample_entry: entry,
        }
    }
}

/// A chapter marker the operator set, at the moment the recording reached.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChapterMarker {
    /// The recording clock when the marker was set, in milliseconds.
    pub timestamp_ms: u64,
    /// The title the operator gave the marker.
    pub title: String,
}

// ---------------------------------------------------------------------------
// Writing boxes
// ---------------------------------------------------------------------------

/// Write a whole run of boxes and make it durable.
fn write_durable(file: &mut File, bytes: &[u8]) -> R<()> {
    file.write_all(bytes)
        .map_err(|e| format!("the write failed: {e}"))?;
    file.sync_data()
        .map_err(|e| format!("the synchronize failed: {e}"))?;
    Ok(())
}

fn box_of(fourcc: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let short_total = 8 + body.len();
    let mut out = Vec::with_capacity(short_total + 8);
    if short_total < u32::MAX as usize {
        out.extend_from_slice(&(short_total as u32).to_be_bytes());
        out.extend_from_slice(fourcc);
        out.extend_from_slice(body);
    } else {
        // The size of the extended form counts its own sixteen header
        // bytes, so it is eight bytes more than the total the short form
        // carries.
        out.extend_from_slice(&1u32.to_be_bytes());
        out.extend_from_slice(fourcc);
        out.extend_from_slice(&((short_total + 8) as u64).to_be_bytes());
        out.extend_from_slice(body);
    }
    out
}

fn full_box(fourcc: &[u8; 4], version: u8, flags: u32, body: &[u8]) -> Vec<u8> {
    let mut inner = Vec::with_capacity(4 + body.len());
    inner.push(version);
    inner.push(((flags >> 16) & 0xFF) as u8);
    inner.push(((flags >> 8) & 0xFF) as u8);
    inner.push((flags & 0xFF) as u8);
    inner.extend_from_slice(body);
    box_of(fourcc, &inner)
}

fn identity_matrix() -> [u8; 36] {
    let mut matrix = [0u8; 36];
    matrix[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    matrix[16..20].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    matrix[32..36].copy_from_slice(&0x4000_0000u32.to_be_bytes());
    matrix
}

/// The file type box.
///
/// `iso6` and `mp41` are the brands that say a file is allowed to hold
/// fragments, so a player can read a recording while it is still being
/// made.
fn build_ftyp() -> Vec<u8> {
    let mut body = Vec::with_capacity(28);
    body.extend_from_slice(b"isom");
    body.extend_from_slice(&0x0000_0200u32.to_be_bytes());
    body.extend_from_slice(b"isom");
    body.extend_from_slice(b"iso6");
    body.extend_from_slice(b"mp41");
    box_of(b"ftyp", &body)
}

/// Pack a three-letter ISO 639-2 code into the fifteen-bit language field.
fn pack_language(code: &[u8; 3]) -> u16 {
    let lower = [
        code[0].to_ascii_lowercase(),
        code[1].to_ascii_lowercase(),
        code[2].to_ascii_lowercase(),
    ];
    let normalized = match &lower {
        b"fre" => *b"fra",
        b"ger" => *b"deu",
        b"dut" => *b"nld",
        b"chi" => *b"zho",
        b"cze" => *b"ces",
        b"gre" => *b"ell",
        b"rum" => *b"ron",
        b"slo" => *b"slk",
        b"per" => *b"fas",
        b"alb" => *b"sqi",
        b"arm" => *b"hye",
        b"baq" => *b"eus",
        b"bur" => *b"mya",
        b"geo" => *b"kat",
        b"ice" => *b"isl",
        b"mac" => *b"mkd",
        b"mao" => *b"mri",
        b"may" => *b"msa",
        b"tib" => *b"bod",
        b"wel" => *b"cym",
        _ => lower,
    };
    let letter = |b: u8| -> u16 {
        if (b'a'..=b'z').contains(&b) {
            u16::from(b - 0x60)
        } else {
            u16::from(b'u' - 0x60)
        }
    };
    ((letter(normalized[0]) & 0x1F) << 10)
        | ((letter(normalized[1]) & 0x1F) << 5)
        | (letter(normalized[2]) & 0x1F)
}

/// Unpack the fifteen-bit language field back into three letters.
fn unpack_language(value: u16) -> [u8; 3] {
    let letter = |v: u16| -> u8 {
        if (1..=26).contains(&v) {
            b'a' + v as u8 - 1
        } else {
            b'u'
        }
    };
    [
        letter((value >> 10) & 0x1F),
        letter((value >> 5) & 0x1F),
        letter(value & 0x1F),
    ]
}

/// What the movie header says about one track, in the shape the writer and
/// the recovery pass need.
#[derive(Clone)]
struct TrackShape {
    handler: [u8; 4],
    codec: [u8; 4],
    timescale: u32,
    width: u32,
    height: u32,
    language: [u8; 3],
    track_id: u32,
    flags: u32,
    /// The sample entry body, configuration boxes included.
    entry: Vec<u8>,
}

fn shape_of(track: &TrackSpec, track_id: u32) -> TrackShape {
    TrackShape {
        handler: track.handler,
        codec: track.codec,
        timescale: track.timescale,
        width: track.width,
        height: track.height,
        language: track.language,
        track_id,
        flags: if track.handler == *b"soun" {
            0x0000_0002
        } else {
            0x0000_0003
        },
        entry: track.sample_entry.clone(),
    }
}

/// The sample tables of one track, in decode order.
#[derive(Clone, Debug, Default)]
struct TrackTables {
    sizes: Vec<u32>,
    durations: Vec<u32>,
    /// One-based sample numbers a decoder can start from. Without a sync
    /// sample box every sample of the track is a sync sample, so a recovered
    /// or verified track always carries its full set here.
    keyframes: Vec<u32>,
    /// Where each sample sits in the file it was read from.
    offsets: Vec<u64>,
}

/// The movie header of a recording in progress, or of a finished file.
///
/// With no tables the header declares the tracks and no samples, which is
/// what a fragment needs: the fragments carry the samples themselves. With
/// tables the header describes a finished recording, and the chunk offsets
/// name where each track's samples sit.
fn build_moov(
    shapes: &[TrackShape],
    tables: Option<&[TrackTables]>,
    chunk_offsets: &[u64],
    use_co64: bool,
) -> Vec<u8> {
    let mut durations_ms = Vec::with_capacity(shapes.len());
    for (index, _) in shapes.iter().enumerate() {
        durations_ms.push(match tables {
            Some(found) => duration_ms(&found[index], shapes[index].timescale),
            None => 0,
        });
    }
    let movie_ms = durations_ms.iter().copied().max().unwrap_or(0);

    let mut body = Vec::new();
    let mut mvhd = Vec::with_capacity(96);
    mvhd.extend_from_slice(&0u32.to_be_bytes());
    mvhd.extend_from_slice(&0u32.to_be_bytes());
    mvhd.extend_from_slice(&1000u32.to_be_bytes());
    mvhd.extend_from_slice(&((movie_ms.min(u64::from(u32::MAX))) as u32).to_be_bytes());
    mvhd.extend_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd.extend_from_slice(&0x0100u16.to_be_bytes());
    mvhd.extend_from_slice(&[0u8; 10]);
    mvhd.extend_from_slice(&identity_matrix());
    mvhd.extend_from_slice(&[0u8; 24]);
    mvhd.extend_from_slice(&((shapes.len() + 1) as u32).to_be_bytes());
    body.extend_from_slice(&full_box(b"mvhd", 0, 0, &mvhd));

    for (index, shape) in shapes.iter().enumerate() {
        body.extend_from_slice(&build_trak(
            shape,
            durations_ms[index],
            tables.map(|found| &found[index]),
            chunk_offsets.get(index).copied().unwrap_or(0),
            use_co64,
        ));
    }

    // A recording declares its tracks as extending, so a fragment can name a
    // track without a sample table to look it up in. A finished file is not
    // fragmented and carries no movie extends box.
    if tables.is_none() {
        let mut mvex = Vec::new();
        for shape in shapes {
            let mut trex = Vec::with_capacity(20);
            trex.extend_from_slice(&shape.track_id.to_be_bytes());
            trex.extend_from_slice(&1u32.to_be_bytes());
            trex.extend_from_slice(&0u32.to_be_bytes());
            trex.extend_from_slice(&0u32.to_be_bytes());
            trex.extend_from_slice(&0u32.to_be_bytes());
            mvex.extend_from_slice(&full_box(b"trex", 0, 0, &trex));
        }
        body.extend_from_slice(&box_of(b"mvex", &mvex));
    }
    box_of(b"moov", &body)
}

/// Playing time of one track in milliseconds.
fn duration_ms(tables: &TrackTables, timescale: u32) -> u64 {
    let media: u64 = tables.durations.iter().map(|d| u64::from(*d)).sum();
    let scale = u64::from(timescale.max(1));
    (media.saturating_mul(1000) + scale / 2) / scale
}

fn build_trak(
    shape: &TrackShape,
    duration_ms_value: u64,
    tables: Option<&TrackTables>,
    chunk_offset: u64,
    use_co64: bool,
) -> Vec<u8> {
    let mut tkhd = Vec::with_capacity(82);
    tkhd.extend_from_slice(&0u32.to_be_bytes());
    tkhd.extend_from_slice(&0u32.to_be_bytes());
    tkhd.extend_from_slice(&shape.track_id.to_be_bytes());
    tkhd.extend_from_slice(&0u32.to_be_bytes());
    tkhd.extend_from_slice(&(duration_ms_value.min(u64::from(u32::MAX)) as u32).to_be_bytes());
    // The twelve zero bytes cover the constant reserved array, the layer
    // and the alternate group; the volume and the second reserved field
    // follow.
    tkhd.extend_from_slice(&[0u8; 12]);
    tkhd.extend_from_slice(&if shape.handler == *b"soun" {
        0x0100u16
    } else {
        0u16
    }
    .to_be_bytes());
    tkhd.extend_from_slice(&0u16.to_be_bytes());
    tkhd.extend_from_slice(&identity_matrix());
    tkhd.extend_from_slice(&(shape.width << 16).to_be_bytes());
    tkhd.extend_from_slice(&(shape.height << 16).to_be_bytes());
    let tkhd = full_box(b"tkhd", 0, shape.flags, &tkhd);

    let media_duration: u64 = match tables {
        Some(found) => found.durations.iter().map(|d| u64::from(*d)).sum(),
        None => 0,
    };
    let mut mdhd = Vec::with_capacity(20);
    mdhd.extend_from_slice(&0u32.to_be_bytes());
    mdhd.extend_from_slice(&0u32.to_be_bytes());
    mdhd.extend_from_slice(&shape.timescale.to_be_bytes());
    mdhd.extend_from_slice(&(media_duration.min(u64::from(u32::MAX)) as u32).to_be_bytes());
    mdhd.extend_from_slice(&pack_language(&shape.language).to_be_bytes());
    mdhd.extend_from_slice(&0u16.to_be_bytes());
    let mdhd = full_box(b"mdhd", 0, 0, &mdhd);

    let mut hdlr = Vec::with_capacity(21);
    hdlr.extend_from_slice(&0u32.to_be_bytes());
    hdlr.extend_from_slice(&shape.handler);
    hdlr.extend_from_slice(&[0u8; 12]);
    hdlr.push(0);
    let hdlr = full_box(b"hdlr", 0, 0, &hdlr);

    let head = if shape.handler == *b"soun" {
        full_box(b"smhd", 0, 0, &[0u8; 4])
    } else {
        full_box(b"vmhd", 0, 1, &[0u8; 8])
    };

    let url = full_box(b"url ", 0, 1, &[]);
    let mut dref = Vec::with_capacity(4 + url.len());
    dref.extend_from_slice(&1u32.to_be_bytes());
    dref.extend_from_slice(&url);
    let dinf = box_of(b"dinf", &full_box(b"dref", 0, 0, &dref));

    let stbl = build_stbl(shape, tables, chunk_offset, use_co64);
    let minf = box_of(b"minf", &{
        let mut body = Vec::new();
        body.extend_from_slice(&head);
        body.extend_from_slice(&dinf);
        body.extend_from_slice(&stbl);
        body
    });
    let mdia = box_of(b"mdia", &{
        let mut body = Vec::new();
        body.extend_from_slice(&mdhd);
        body.extend_from_slice(&hdlr);
        body.extend_from_slice(&minf);
        body
    });
    box_of(b"trak", &{
        let mut body = Vec::new();
        body.extend_from_slice(&tkhd);
        body.extend_from_slice(&mdia);
        body
    })
}

fn build_stbl(shape: &TrackShape, tables: Option<&TrackTables>, chunk_offset: u64, use_co64: bool) -> Vec<u8> {
    let count = tables.map_or(0, |found| found.sizes.len());

    // The sample entry is a box of its own, so it carries its size and
    // format in front of the body the track description holds.
    let entry = box_of(&shape.codec, &shape.entry);
    let mut stsd = Vec::with_capacity(4 + entry.len());
    stsd.extend_from_slice(&1u32.to_be_bytes());
    stsd.extend_from_slice(&entry);
    let stsd = full_box(b"stsd", 0, 0, &stsd);

    // Sample to time: consecutive samples that share a length are one
    // entry. The entry count is written even when no entry exists, because
    // every sample table box carries one.
    let mut stts_entries = Vec::new();
    if let Some(found) = tables {
        let mut at = 0usize;
        while at < found.durations.len() {
            let mut end = at + 1;
            while end < found.durations.len() && found.durations[end] == found.durations[at] {
                end += 1;
            }
            stts_entries.extend_from_slice(&((end - at) as u32).to_be_bytes());
            stts_entries.extend_from_slice(&found.durations[at].to_be_bytes());
            at = end;
        }
    }
    let mut stts = Vec::new();
    stts.extend_from_slice(&((stts_entries.len() / 8) as u32).to_be_bytes());
    stts.extend_from_slice(&stts_entries);
    let stts = full_box(b"stts", 0, 0, &stts);

    // Sync samples. A track whose every sample is a sync sample needs no
    // box, because the absence of the box already says so. A track with no
    // sync sample at all carries an empty box, so the two states stay
    // apart.
    let mut stss = Vec::new();
    let mut have_stss = false;
    if let Some(found) = tables {
        if found.keyframes.len() != found.sizes.len() {
            stss.extend_from_slice(&(found.keyframes.len() as u32).to_be_bytes());
            for sample in &found.keyframes {
                stss.extend_from_slice(&sample.to_be_bytes());
            }
            have_stss = true;
        }
    }
    let stss = full_box(b"stss", 0, 0, &stss);

    // One chunk holds every sample of the track. The entry count is written
    // even when no sample exists, because every sample table box carries
    // one.
    let mut stsc = Vec::new();
    stsc.extend_from_slice(&if count == 0 { 0u32 } else { 1u32 }.to_be_bytes());
    if count != 0 {
        stsc.extend_from_slice(&1u32.to_be_bytes());
        stsc.extend_from_slice(&(count as u32).to_be_bytes());
        stsc.extend_from_slice(&1u32.to_be_bytes());
    }
    let stsc = full_box(b"stsc", 0, 0, &stsc);

    let mut stsz = Vec::new();
    stsz.extend_from_slice(&0u32.to_be_bytes());
    stsz.extend_from_slice(&(count as u32).to_be_bytes());
    if let Some(found) = tables {
        for size in &found.sizes {
            stsz.extend_from_slice(&size.to_be_bytes());
        }
    }
    let stsz = full_box(b"stsz", 0, 0, &stsz);

    let wide = use_co64 || chunk_offset > u64::from(u32::MAX);
    let mut offset_body = Vec::new();
    offset_body.extend_from_slice(&if count == 0 { 0u32 } else { 1u32 }.to_be_bytes());
    if count != 0 {
        if wide {
            offset_body.extend_from_slice(&chunk_offset.to_be_bytes());
        } else {
            offset_body.extend_from_slice(&(chunk_offset as u32).to_be_bytes());
        }
    }
    let offset_box = full_box(if wide { b"co64" } else { b"stco" }, 0, 0, &offset_body);

    let mut body = Vec::new();
    body.extend_from_slice(&stsd);
    body.extend_from_slice(&stts);
    if have_stss {
        body.extend_from_slice(&stss);
    }
    body.extend_from_slice(&stsc);
    body.extend_from_slice(&stsz);
    body.extend_from_slice(&offset_box);
    box_of(b"stbl", &body)
}

/// The field of a sample flag that says a sample is not a sync sample.
///
/// ISO/IEC 14496-12 orders the sample flag fields most significant first:
/// depends-on, leading-known, non-sync, depended-on, redundancy, padding.
/// The non-sync field is the third and is two bits wide, so it occupies
/// bits 27 and 26. A recording sets it for every sample a decoder cannot
/// start from and leaves it clear for the others.
const NOT_A_SYNC_SAMPLE: u32 = 0x0C00_0000;

/// The run header flags this module writes: a data offset for the fragment,
/// and every sample described by duration, size and flags.
const TRUN_FLAGS: u32 = 0x0000_0701;

/// The movie fragment and media data boxes for one durable boundary.
///
/// `data_offsets` gives, for every track, the position of the fragment's
/// first sample of that track measured from the start of the movie
/// fragment, so the value stays inside the thirty-two bits of the run
/// header however far into the recording the fragment sits. Tracks that
/// hold no sample are skipped.
fn build_moof(tracks: &[RecorderTrack], sequence: u32, data_offsets: &[u64]) -> Vec<u8> {
    let mut body = full_box(b"mfhd", 0, 0, &sequence.to_be_bytes());
    for (index, state) in tracks.iter().enumerate() {
        if state.pending.is_empty() {
            continue;
        }
        // The base media time is the time of the fragment's first sample of
        // the track. The track clock is contiguous, so it is the clock
        // minus the durations still waiting to be written.
        let base: u64 = state.clock
            - state
                .pending
                .iter()
                .map(|sample| u64::from(sample.duration))
                .sum::<u64>();
        let offset = data_offsets.get(index).copied().unwrap_or(0);
        // No default fields: every sample of the fragment is described by
        // the run header, so the track header carries only the track it
        // belongs to.
        let tfhd = full_box(b"tfhd", 0, 0, &state.shape.track_id.to_be_bytes());
        let tfdt = full_box(b"tfdt", 1, 0, &base.to_be_bytes());

        let mut trun = Vec::with_capacity(8 + state.pending.len() * 12);
        trun.extend_from_slice(&(state.pending.len() as u32).to_be_bytes());
        trun.extend_from_slice(&(offset as i32).to_be_bytes());
        for sample in &state.pending {
            trun.extend_from_slice(&sample.duration.to_be_bytes());
            trun.extend_from_slice(&sample.size.to_be_bytes());
            trun.extend_from_slice(&if sample.is_key {
                0
            } else {
                NOT_A_SYNC_SAMPLE
            }
            .to_be_bytes());
        }
        let trun = full_box(b"trun", 0, TRUN_FLAGS, &trun);

        let mut traf = Vec::new();
        traf.extend_from_slice(&tfhd);
        traf.extend_from_slice(&tfdt);
        traf.extend_from_slice(&trun);
        body.extend_from_slice(&box_of(b"traf", &traf));
    }
    box_of(b"moof", &body)
}

/// The metadata box that carries one chapter marker into a segment.
///
/// The box holds a handler box that names the payload as chapter data and
/// a chapter list box holding exactly the one marker being injected, so a
/// marker is appended and synchronized on its own and never requires the
/// segment to be rewritten.
fn build_chapter_meta(marker: &ChapterMarker) -> R<Vec<u8>> {
    let timestamp_ms = u32::try_from(marker.timestamp_ms)
        .map_err(|_| "the chapter timestamp does not fit the marker record".to_string())?;
    let mut hdlr = Vec::with_capacity(21);
    hdlr.extend_from_slice(&0u32.to_be_bytes());
    hdlr.extend_from_slice(b"chap");
    hdlr.extend_from_slice(&[0u8; 12]);
    hdlr.push(0);
    let hdlr = full_box(b"hdlr", 0, 0, &hdlr);

    let title = marker.title.as_bytes();
    let title_len =
        u32::try_from(title.len()).map_err(|_| "the chapter title is too long".to_string())?;
    let mut chpl = Vec::with_capacity(12 + title.len());
    chpl.extend_from_slice(&1u32.to_be_bytes());
    chpl.extend_from_slice(&timestamp_ms.to_be_bytes());
    chpl.extend_from_slice(&title_len.to_be_bytes());
    chpl.extend_from_slice(title);
    let chpl = full_box(b"chpl", 0, 0, &chpl);

    let mut body = hdlr;
    body.extend_from_slice(&chpl);
    Ok(box_of(b"meta", &body))
}

// ---------------------------------------------------------------------------
// The recording
// ---------------------------------------------------------------------------

/// One segment file of a finished recording, as the summary reports it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SegmentInfo {
    /// Where the segment was written.
    pub path: PathBuf,
    /// How many bytes the segment holds.
    pub bytes: u64,
    /// How many samples the segment holds across all tracks.
    pub samples: usize,
}

/// What a recording held when it finished.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordingSummary {
    /// One entry per segment file, in the order they were written.
    pub segments: Vec<SegmentInfo>,
    /// Every chapter marker the operator set, in the order they were set.
    pub chapters: Vec<ChapterMarker>,
}

/// One sample waiting for the next fragment.
struct PendingSample {
    /// Where the payload bytes sit in `LiveRecorder::payload`.
    start: usize,
    size: u32,
    duration: u32,
    is_key: bool,
}

/// One track of a recording in progress.
struct RecorderTrack {
    shape: TrackShape,
    /// The end of the last sample made durable or buffered, in media time
    /// units of the track. The clock is contiguous: the next sample must
    /// start exactly here.
    clock: u64,
    pending: Vec<PendingSample>,
}

/// The time of a media timestamp in milliseconds.
fn to_ms(timestamp: u64, timescale: u32) -> u64 {
    timestamp.saturating_mul(1000) / u64::from(timescale.max(1))
}

/// The path of segment number `index` of a named recording: the first
/// segment carries the plain name and every later one carries a part
/// number, so the segments of one recording sort together.
fn segment_path(directory: &Path, name: &str, index: usize) -> PathBuf {
    if index == 0 {
        directory.join(format!("{name}.mp4"))
    } else {
        directory.join(format!("{name}-{}.mp4", index + 1))
    }
}

/// A recording in progress.
///
/// The recorder writes one fragmented movie per segment file. Samples are
/// held in memory until `flush_fragment` makes them durable, and the
/// recording splits itself at a keyframe once a segment reaches the length
/// or duration the split policy chose. Every durable write is one call
/// followed by a synchronize, so the file on disk always ends at a fragment
/// boundary or part-way through one fragment, and recovery reads back
/// everything before the break.
pub struct LiveRecorder {
    directory: PathBuf,
    name: String,
    policy: SplitPolicy,
    tracks: Vec<RecorderTrack>,
    file: File,
    segment_path: PathBuf,
    segment_index: usize,
    /// Bytes written durably into the current segment file.
    segment_bytes: u64,
    /// Samples written into the current segment file.
    segment_samples: usize,
    /// The earliest sample start in the current segment, in milliseconds.
    segment_start_ms: Option<u64>,
    /// The latest sample end in the current segment, in milliseconds.
    segment_end_ms: u64,
    /// Payload bytes of the samples waiting for the next fragment.
    payload: Vec<u8>,
    /// The fragment number inside the current segment file.
    sequence: u32,
    /// Set once the current segment reached a limit; the recording splits
    /// at the next keyframe.
    split_pending: bool,
    /// The recording clock: the latest sample end across every track ever
    /// written, in milliseconds. Chapter markers are stamped with it.
    clock_ms: u64,
    chapters: Vec<ChapterMarker>,
    segments: Vec<SegmentInfo>,
    closed: bool,
}

impl LiveRecorder {
    /// Start a recording in `directory`, writing segment files named from
    /// `name`.
    ///
    /// The first segment is created, its file type box and movie header are
    /// written and synchronized before the first sample is offered, so a
    /// recording that never reaches a fragment still leaves a file whose
    /// header a player can read. The directory must already exist.
    pub fn start(
        directory: &Path,
        name: &str,
        policy: SplitPolicy,
        tracks: &[TrackSpec],
    ) -> R<LiveRecorder> {
        if tracks.is_empty() {
            return Err("a recording needs at least one track".into());
        }
        if name.is_empty()
            || name.contains('/')
            || name.contains('\\')
            || name == "."
            || name == ".."
        {
            return Err("the segment name must be a plain name without a path".into());
        }
        let mut states = Vec::with_capacity(tracks.len());
        for (index, track) in tracks.iter().enumerate() {
            if track.timescale == 0 {
                return Err(format!("track {index} declares a zero timescale"));
            }
            if track.sample_entry.is_empty() {
                return Err(format!("track {index} carries no sample entry"));
            }
            states.push(RecorderTrack {
                shape: shape_of(track, index as u32 + 1),
                clock: 0,
                pending: Vec::new(),
            });
        }
        let path = segment_path(directory, name, 0);
        let file = File::create(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut recorder = LiveRecorder {
            directory: directory.to_path_buf(),
            name: name.to_string(),
            policy,
            tracks: states,
            file,
            segment_path: path,
            segment_index: 0,
            segment_bytes: 0,
            segment_samples: 0,
            segment_start_ms: None,
            segment_end_ms: 0,
            payload: Vec::new(),
            sequence: 1,
            split_pending: false,
            clock_ms: 0,
            chapters: Vec::new(),
            segments: Vec::new(),
            closed: false,
        };
        let shapes: Vec<TrackShape> = recorder.tracks.iter().map(|state| state.shape.clone()).collect();
        let mut header = build_ftyp();
        header.extend_from_slice(&build_moov(&shapes, None, &[], false));
        write_durable(&mut recorder.file, &header)?;
        recorder.segment_bytes = header.len() as u64;
        Ok(recorder)
    }

    /// The segments written so far, the current one last.
    pub fn segment_paths(&self) -> Vec<PathBuf> {
        let mut out: Vec<PathBuf> = self.segments.iter().map(|entry| entry.path.clone()).collect();
        out.push(self.segment_path.clone());
        out
    }

    /// The chapter markers set so far, in the order they were set.
    pub fn chapters(&self) -> &[ChapterMarker] {
        &self.chapters
    }

    /// Whether the current segment has reached the length or duration the
    /// split policy chose, counting the bytes still waiting to be written.
    fn limit_reached(&self) -> bool {
        if let Some(limit) = self.policy.max_segment_bytes {
            let held = self.segment_bytes.saturating_add(self.payload.len() as u64);
            if held >= limit {
                return true;
            }
        }
        if let Some(limit) = self.policy.max_segment_time {
            let limit_ms = u64::try_from(limit.as_millis()).unwrap_or(u64::MAX);
            if let Some(start) = self.segment_start_ms {
                if self.segment_end_ms.saturating_sub(start) >= limit_ms {
                    return true;
                }
            }
        }
        false
    }

    /// Offer one sample to a track.
    ///
    /// The sample's timestamp must be exactly where the track clock is: the
    /// recording clock is contiguous, a sample starts where the one before
    /// it ended. The bytes are copied into the recorder and the sample is
    /// not durable until `flush_fragment` makes it so, or until a split or
    /// `finish` does.
    ///
    /// When the sample is a keyframe and the current segment has reached a
    /// limit, the recording splits before the sample: the current segment
    /// is closed and the new one starts with this keyframe. When a limit is
    /// reached by a sample that is not a keyframe, the recording waits for
    /// the next keyframe and splits there, so a segment never starts
    /// part-way through a group of pictures.
    pub fn add_sample(
        &mut self,
        track: usize,
        data: &[u8],
        timestamp: u64,
        duration: u32,
        is_key: bool,
    ) -> R<()> {
        if self.closed {
            return Err("the recording is finished".into());
        }
        if track >= self.tracks.len() {
            return Err(format!("the recording has no track {track}"));
        }
        if timestamp != self.tracks[track].clock {
            return Err(format!(
                "the sample on track {track} starts at {timestamp} but the track clock is at {}",
                self.tracks[track].clock
            ));
        }
        let size = u32::try_from(data.len())
            .map_err(|_| "a sample larger than 4 GiB does not fit the sample table".to_string())?;
        if self.split_pending && is_key {
            self.roll()?;
        }
        let state = &mut self.tracks[track];
        let start = self.payload.len();
        self.payload.extend_from_slice(data);
        state.pending.push(PendingSample {
            start,
            size,
            duration,
            is_key,
        });
        let end = timestamp.saturating_add(u64::from(duration));
        state.clock = end;
        let start_ms = to_ms(timestamp, state.shape.timescale);
        let end_ms = to_ms(end, state.shape.timescale);
        match self.segment_start_ms {
            None => self.segment_start_ms = Some(start_ms),
            Some(first) => self.segment_start_ms = Some(first.min(start_ms)),
        }
        self.segment_end_ms = self.segment_end_ms.max(end_ms);
        self.clock_ms = self.clock_ms.max(end_ms);
        self.segment_samples += 1;
        if !self.split_pending && self.limit_reached() {
            self.split_pending = true;
        }
        Ok(())
    }

    /// Make the samples offered so far durable as one movie fragment.
    ///
    /// This is a durable boundary of its own: the fragment is written in
    /// one call and then synchronized, so an interruption either leaves the
    /// whole fragment or leaves the file exactly as it was before the call.
    /// A recording with no samples waiting writes nothing.
    pub fn flush_fragment(&mut self) -> R<()> {
        if self.closed {
            return Err("the recording is finished".into());
        }
        if self.tracks.iter().all(|state| state.pending.is_empty()) {
            return Ok(());
        }
        let count = self.tracks.len();
        // The size of the fragment header has to be known before the samples
        // can be placed. Building the header twice is cheap and keeps the
        // offset exact; the offset field is a fixed width, so the second
        // build is the same size as the first.
        let probe = build_moof(&self.tracks, self.sequence, &vec![0u64; count]);
        let header_length = probe.len() as u64;

        let total: u64 = self
            .tracks
            .iter()
            .flat_map(|state| state.pending.iter())
            .map(|sample| u64::from(sample.size))
            .sum();
        // A payload that does not fit the thirty-two bit size field of a
        // media data box takes the extended form, whose header is sixteen
        // bytes.
        let mdat_header_len: u64 = if total + 16 > u64::from(u32::MAX) {
            16
        } else {
            8
        };

        let mut payload = Vec::new();
        let mut offsets = vec![0u64; count];
        for (index, state) in self.tracks.iter().enumerate() {
            // The position of a track's first sample is measured from the
            // start of the fragment, so it stays inside the thirty-two bits
            // of the run header however far into the recording the fragment
            // sits.
            offsets[index] = header_length + mdat_header_len + payload.len() as u64;
            if offsets[index] > i32::MAX as u64 {
                return Err("the fragment is too large for the run header offset field".into());
            }
            for sample in &state.pending {
                let from = sample.start;
                payload.extend_from_slice(&self.payload[from..from + sample.size as usize]);
            }
        }

        let moof = build_moof(&self.tracks, self.sequence, &offsets);
        debug_assert_eq!(moof.len(), probe.len(), "the fragment header changed size");
        let mut fragment =
            Vec::with_capacity(moof.len() + mdat_header_len as usize + payload.len());
        fragment.extend_from_slice(&moof);
        if mdat_header_len == 16 {
            fragment.extend_from_slice(&1u32.to_be_bytes());
            fragment.extend_from_slice(b"mdat");
            fragment.extend_from_slice(&(total + 16).to_be_bytes());
        } else {
            fragment.extend_from_slice(&((total + 8) as u32).to_be_bytes());
            fragment.extend_from_slice(b"mdat");
        }
        fragment.extend_from_slice(&payload);
        write_durable(&mut self.file, &fragment)?;

        self.segment_bytes += fragment.len() as u64;
        for state in &mut self.tracks {
            state.pending.clear();
        }
        self.payload.clear();
        self.sequence = self.sequence.wrapping_add(1);
        Ok(())
    }

    /// Set a chapter marker at the moment the recording reached.
    ///
    /// The marker is stamped with the recording clock and appended to the
    /// current segment as a metadata box, written in one call and
    /// synchronized, so the marker is durable before the next sample is
    /// offered. The marker is also reported by the summary and by recovery
    /// of the segment that holds it.
    pub fn add_chapter(&mut self, title: &str) -> R<ChapterMarker> {
        if self.closed {
            return Err("the recording is finished".into());
        }
        let title = title.trim();
        if title.is_empty() {
            return Err("a chapter marker needs a title".into());
        }
        let marker = ChapterMarker {
            timestamp_ms: self.clock_ms,
            title: title.to_string(),
        };
        let meta = build_chapter_meta(&marker)?;
        write_durable(&mut self.file, &meta)?;
        self.segment_bytes += meta.len() as u64;
        self.chapters.push(marker.clone());
        Ok(marker)
    }

    /// Close the current segment and start the next one.
    fn roll(&mut self) -> R<()> {
        self.flush_fragment()?;
        self.segments.push(SegmentInfo {
            path: self.segment_path.clone(),
            bytes: self.segment_bytes,
            samples: self.segment_samples,
        });
        self.segment_index += 1;
        let path = segment_path(&self.directory, &self.name, self.segment_index);
        let file = File::create(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let shapes: Vec<TrackShape> = self.tracks.iter().map(|state| state.shape.clone()).collect();
        let mut header = build_ftyp();
        header.extend_from_slice(&build_moov(&shapes, None, &[], false));
        let mut file = file;
        write_durable(&mut file, &header)?;
        self.file = file;
        self.segment_path = path;
        self.segment_bytes = header.len() as u64;
        self.segment_samples = 0;
        self.segment_start_ms = None;
        self.segment_end_ms = 0;
        self.sequence = 1;
        self.split_pending = false;
        Ok(())
    }

    /// Flush what is waiting, close the last segment and report what the
    /// recording held.
    pub fn finish(mut self) -> R<RecordingSummary> {
        self.flush_fragment()?;
        self.segments.push(SegmentInfo {
            path: self.segment_path.clone(),
            bytes: self.segment_bytes,
            samples: self.segment_samples,
        });
        self.closed = true;
        drop(self.file);
        Ok(RecordingSummary {
            segments: self.segments,
            chapters: self.chapters,
        })
    }
}

// ---------------------------------------------------------------------------
// Reading boxes
// ---------------------------------------------------------------------------

/// One box found inside a run of bytes.
struct Span {
    /// Where the box starts, including its size field.
    offset: usize,
    /// The whole size of the box, including its header.
    size: usize,
    /// How many header bytes precede the body.
    header: usize,
    fourcc: [u8; 4],
}

/// Walk the boxes of a run of bytes, stopping at the first one that does not
/// fit. A run that was cut short therefore yields the boxes before the cut.
fn spans_of(bytes: &[u8]) -> Vec<Span> {
    let mut out = Vec::new();
    let mut at = 0usize;
    while at + 8 <= bytes.len() {
        let mut header = 8usize;
        let mut size =
            u32::from_be_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]) as usize;
        let fourcc = [bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]];
        if size == 1 {
            if at + 16 > bytes.len() {
                break;
            }
            header = 16;
            size = u64::from_be_bytes([
                bytes[at + 8],
                bytes[at + 9],
                bytes[at + 10],
                bytes[at + 11],
                bytes[at + 12],
                bytes[at + 13],
                bytes[at + 14],
                bytes[at + 15],
            ]) as usize;
        } else if size == 0 {
            size = bytes.len() - at;
        }
        if size < header || at + size > bytes.len() {
            break;
        }
        out.push(Span {
            offset: at,
            size,
            header,
            fourcc,
        });
        at += size;
    }
    out
}

/// The children of a whole box, with the box's own header removed.
///
/// A box that carries its size in the extended form keeps sixteen header
/// bytes; every other box keeps eight.
fn body_of(bytes: &[u8]) -> &[u8] {
    let extended = bytes.len() >= 4 && bytes[..4] == [0, 0, 0, 1];
    let header = if extended { 16 } else { 8 };
    bytes.get(header..).unwrap_or(&[])
}

/// Reads the big-endian integers every box in this file format uses.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Reader<'a> {
        Reader { bytes, at: 0 }
    }

    fn u32(&mut self) -> R<u32> {
        let quad: [u8; 4] = self
            .take(4)?
            .try_into()
            .map_err(|_| "the box ended early")?;
        Ok(u32::from_be_bytes(quad))
    }

    fn i32(&mut self) -> R<i32> {
        Ok(self.u32()? as i32)
    }

    fn u64(&mut self) -> R<u64> {
        let octet: [u8; 8] = self
            .take(8)
            ?.try_into()
            .map_err(|_| "the box ended early")?;
        Ok(u64::from_be_bytes(octet))
    }

    fn take(&mut self, count: usize) -> R<&'a [u8]> {
        let end = self
            .at
            .checked_add(count)
            .ok_or("the box ended early")?
            .min(self.bytes.len());
        if end < self.at + count {
            return Err("the box ended early".into());
        }
        let slice = &self.bytes[self.at..end];
        self.at = end;
        Ok(slice)
    }
}

/// Read `len` bytes from a file at `offset`, returning what is there.
///
/// A short read is not an error: it is what a cut-off recording looks like,
/// and the caller decides what a short read means.
fn read_at(file: &mut File, offset: u64, len: usize) -> R<Vec<u8>> {
    file.seek(SeekFrom::Start(offset))
        .map_err(|e| format!("the seek failed: {e}"))?;
    let mut out = vec![0u8; len];
    let mut filled = 0usize;
    while filled < len {
        match file.read(&mut out[filled..]) {
            Ok(0) => break,
            Ok(count) => filled += count,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("the read failed: {e}")),
        }
    }
    out.truncate(filled);
    Ok(out)
}

// ---------------------------------------------------------------------------
// Recovery
// ---------------------------------------------------------------------------

/// One sample as recovery read it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecoveredSample {
    /// The payload bytes, exactly as they were recorded.
    pub data: Vec<u8>,
    /// The time the sample starts, in media time units of its track.
    pub timestamp: u64,
    /// How long the sample lasts, in media time units of its track.
    pub duration: u32,
    /// Whether a decoder can start from this sample alone.
    pub is_key: bool,
}

/// One track of a recovered recording.
pub struct RecoveredTrack {
    /// `vide` for a picture track, `soun` for a sound track.
    pub handler: [u8; 4],
    /// The sample entry fourcc of the track.
    pub codec: [u8; 4],
    /// Media time units per second.
    pub timescale: u32,
    /// Every sample that survived, in the order they were recorded.
    pub samples: Vec<RecoveredSample>,
}

/// One movie fragment as recovery found it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecoveredFragment {
    /// The fragment number the movie fragment header carries.
    pub sequence: u32,
    /// How many samples of each track survived, in track order.
    pub per_track: Vec<usize>,
    /// Whether the fragment was cut short: some of its samples did not
    /// survive, or its media data was torn or never arrived.
    pub torn: bool,
}

/// What a recovery found in one recording file.
pub struct RecoveredRecording {
    /// One entry per track, in the order the tracks appear in the file.
    pub tracks: Vec<RecoveredTrack>,
    /// One entry per movie fragment found, in the order they appear.
    pub fragments: Vec<RecoveredFragment>,
    /// Every chapter marker the file holds.
    pub chapters: Vec<ChapterMarker>,
    /// Trailing bytes of the file that recovery did not carry forward. Zero
    /// when every byte of the recording survived.
    pub dropped_bytes: u64,
}

/// One movie fragment header as recovery read it.
struct FoundMoof {
    start: u64,
    sequence: u32,
    trafs: Vec<FoundTraf>,
}

/// One track run of a movie fragment.
struct FoundTraf {
    track_id: u32,
    base: u64,
    data_offset: Option<i64>,
    samples: Vec<FoundSample>,
}

/// One sample described by a run header.
struct FoundSample {
    duration: u32,
    size: u32,
    is_key: bool,
}

/// One track as its movie header describes it, with the sample tables that
/// are already there.
struct ParsedTrack {
    shape: TrackShape,
    tables: TrackTables,
}

/// Read the movie fragment header of a fragment.
///
/// The recovery reads the run headers this format writes: a data offset
/// for the fragment and every sample described by duration, size and
/// flags. A run header that leaves out the duration or the size cannot
/// place its samples and is refused.
fn parse_moof(bytes: &[u8], start: u64) -> R<FoundMoof> {
    let mut sequence = 0u32;
    let mut trafs = Vec::new();
    for span in spans_of(bytes) {
        let body = &bytes[span.offset + span.header..span.offset + span.size];
        match &span.fourcc {
            b"mfhd" => {
                let mut reader = Reader::new(&body[4..]);
                sequence = reader.u32()?;
            }
            b"traf" => {
                let mut found = FoundTraf {
                    track_id: 0,
                    base: 0,
                    data_offset: None,
                    samples: Vec::new(),
                };
                for inner in spans_of(body) {
                    let inner_body =
                        &body[inner.offset + inner.header..inner.offset + inner.size];
                    match &inner.fourcc {
                        b"tfhd" => {
                            let flags = u32::from_be_bytes([
                                0,
                                inner_body
                                    .get(1)
                                    .copied()
                                    .unwrap_or(0),
                                inner_body.get(2).copied().unwrap_or(0),
                                inner_body.get(3).copied().unwrap_or(0),
                            ]);
                            if flags != 0 {
                                return Err(
                                    "the track fragment header uses default fields this recovery does not read".into()
                                );
                            }
                            let mut reader = Reader::new(&inner_body[4..]);
                            found.track_id = reader.u32()?;
                        }
                        b"tfdt" => {
                            let mut reader = Reader::new(&inner_body[4..]);
                            found.base = if inner_body.first() == Some(&1) {
                                reader.u64()?
                            } else {
                                u64::from(reader.u32()?)
                            };
                        }
                        b"trun" => {
                            let flags = u32::from_be_bytes([
                                0,
                                inner_body
                                    .get(1)
                                    .copied()
                                    .unwrap_or(0),
                                inner_body.get(2).copied().unwrap_or(0),
                                inner_body.get(3).copied().unwrap_or(0),
                            ]);
                            if flags & 0x0300 != 0x0300 {
                                return Err(
                                    "the run header does not describe sample durations and sizes"
                                        .into(),
                                );
                            }
                            let mut reader = Reader::new(&inner_body[4..]);
                            let count = reader.u32()? as usize;
                            if flags & 0x0001 != 0 {
                                found.data_offset = Some(reader.i32()? as i64);
                            }
                            let mut samples = Vec::with_capacity(count);
                            for _ in 0..count {
                                let duration = if flags & 0x0100 != 0 {
                                    reader.u32()?
                                } else {
                                    0
                                };
                                let size = if flags & 0x0200 != 0 {
                                    reader.u32()?
                                } else {
                                    0
                                };
                                let sample_flags = if flags & 0x0400 != 0 {
                                    reader.u32()?
                                } else {
                                    0
                                };
                                if flags & 0x0800 != 0 {
                                    let _ = reader.i32()?;
                                }
                                samples.push(FoundSample {
                                    duration,
                                    size,
                                    is_key: sample_flags & NOT_A_SYNC_SAMPLE == 0,
                                });
                            }
                            found.samples = samples;
                        }
                        _ => {}
                    }
                }
                trafs.push(found);
            }
            _ => {}
        }
    }
    Ok(FoundMoof { start, sequence, trafs })
}

/// Read the chapter markers out of one metadata box.
fn parse_chapters_meta(bytes: &[u8]) -> Vec<ChapterMarker> {
    let mut is_chapters = false;
    let mut entries = Vec::new();
    for span in spans_of(bytes) {
        let body = &bytes[span.offset + span.header..span.offset + span.size];
        match &span.fourcc {
            b"hdlr" => {
                if body.len() >= 12 && body[8..12] == *b"chap" {
                    is_chapters = true;
                }
            }
            b"chpl" => {
                if body.len() < 8 {
                    continue;
                }
                let count =
                    u32::from_be_bytes([body[4], body[5], body[6], body[7]]) as usize;
                let mut at = 8usize;
                for _ in 0..count {
                    if at + 8 > body.len() {
                        break;
                    }
                    let timestamp = u64::from(u32::from_be_bytes([
                        body[at],
                        body[at + 1],
                        body[at + 2],
                        body[at + 3],
                    ]));
                    let title_len =
                        u32::from_be_bytes([body[at + 4], body[at + 5], body[at + 6], body[at + 7]])
                            as usize;
                    at += 8;
                    if at + title_len > body.len() {
                        break;
                    }
                    let title = String::from_utf8_lossy(&body[at..at + title_len]).into_owned();
                    at += title_len;
                    entries.push(ChapterMarker {
                        timestamp_ms: timestamp,
                        title,
                    });
                }
            }
            _ => {}
        }
    }
    if is_chapters {
        entries
    } else {
        Vec::new()
    }
}

/// Read the track descriptions and any sample tables out of a movie header.
fn parse_moov_recovery(bytes: &[u8]) -> R<Vec<ParsedTrack>> {
    let mut out = Vec::new();
    for span in spans_of(bytes) {
        if span.fourcc != *b"trak" {
            continue;
        }
        let trak = &bytes[span.offset + span.header..span.offset + span.size];
        let mut shape: Option<TrackShape> = None;
        let mut handler = *b"und\0";
        let mut timescale = 0u32;
        let mut language = *b"und";
        let mut tables = TrackTables::default();
        let mut stss: Option<Vec<u32>> = None;
        let mut stsc: Option<Vec<(u32, u32)>> = None;

        for outer in spans_of(trak) {
            let outer_body = &trak[outer.offset + outer.header..outer.offset + outer.size];
            match &outer.fourcc {
                b"tkhd" => {
                    let version = outer_body[0];
                    let flags =
                        u32::from_be_bytes([0, outer_body[1], outer_body[2], outer_body[3]]);
                    let mut reader = Reader::new(&outer_body[4..]);
                    if version == 1 {
                        let _ = reader.u64()?;
                        let _ = reader.u64()?;
                    } else {
                        let _ = reader.u32()?;
                        let _ = reader.u32()?;
                    }
                    let track_id = reader.u32()?;
                    let _ = reader.u32()?;
                    if version == 1 {
                        let _ = reader.u64()?;
                    } else {
                        let _ = reader.u32()?;
                    }
                    let _ = reader.take(8)?;
                    let _ = reader.take(2)?;
                    let _ = reader.take(2)?;
                    let _ = reader.take(2)?;
                    let _ = reader.take(2)?;
                    let _ = reader.take(36)?;
                    let width = reader.u32()? >> 16;
                    let height = reader.u32()? >> 16;
                    shape = Some(TrackShape {
                        handler,
                        codec: *b"\0\0\0\0",
                        timescale,
                        width,
                        height,
                        language,
                        track_id,
                        flags,
                        entry: Vec::new(),
                    });
                }
                b"mdia" => {
                    for inner in spans_of(outer_body) {
                        let inner_body =
                            &outer_body[inner.offset + inner.header..inner.offset + inner.size];
                        match &inner.fourcc {
                            b"mdhd" => {
                                let version = inner_body[0];
                                let mut reader = Reader::new(&inner_body[4..]);
                                if version == 1 {
                                    let _ = reader.u64()?;
                                    let _ = reader.u64()?;
                                } else {
                                    let _ = reader.u32()?;
                                    let _ = reader.u32()?;
                                }
                                timescale = reader.u32()?;
                                if version == 1 {
                                    let _ = reader.u64()?;
                                } else {
                                    let _ = reader.u32()?;
                                }
                                let language_bytes = reader.take(2)?;
                                let packed =
                                    u16::from_be_bytes([language_bytes[0], language_bytes[1]]);
                                language = unpack_language(packed);
                            }
                            b"hdlr" => {
                                let mut reader = Reader::new(&inner_body[4..]);
                                let _ = reader.u32()?;
                                let handler_bytes = reader.take(4)?;
                                handler = [
                                    handler_bytes[0],
                                    handler_bytes[1],
                                    handler_bytes[2],
                                    handler_bytes[3],
                                ];
                            }
                            b"minf" => {
                                for leaf in spans_of(inner_body) {
                                    if leaf.fourcc != *b"stbl" {
                                        continue;
                                    }
                                    let stbl =
                                        &inner_body[leaf.offset + leaf.header
                                            ..leaf.offset + leaf.size];
                                    for found in spans_of(stbl) {
                                        let body = &stbl[found.offset + found.header
                                            ..found.offset + found.size];
                                        match &found.fourcc {
                                            b"stsd" => {
                                                let mut reader = Reader::new(&body[4..]);
                                                let entries = reader.u32()?;
                                                if entries != 1 {
                                                    return Err(
                                                        "a track whose sample table holds more than one entry description".into()
                                                    );
                                                }
                                                let size = reader.u32()?;
                                                if size < 8 {
                                                    return Err(
                                                        "a sample entry smaller than its header".into()
                                                    );
                                                }
                                                let codec_bytes = reader.take(4)?;
                                                let codec = [
                                                    codec_bytes[0],
                                                    codec_bytes[1],
                                                    codec_bytes[2],
                                                    codec_bytes[3],
                                                ];
                                                let entry =
                                                    reader.take(size as usize - 8)?.to_vec();
                                                if let Some(track) = shape.as_mut() {
                                                    track.codec = codec;
                                                    track.entry = entry;
                                                }
                                            }
                                            b"stsz" => {
                                                let mut reader = Reader::new(&body[4..]);
                                                let _ = reader.u32()?;
                                                let count = reader.u32()? as usize;
                                                tables.sizes = Vec::with_capacity(count);
                                                for _ in 0..count {
                                                    tables.sizes.push(reader.u32()?);
                                                }
                                            }
                                            b"stts" => {
                                                let mut reader = Reader::new(&body[4..]);
                                                let entries = reader.u32()? as usize;
                                                for _ in 0..entries {
                                                    let count = reader.u32()?;
                                                    let delta = reader.u32()?;
                                                    for _ in 0..count {
                                                        tables.durations.push(delta);
                                                    }
                                                }
                                            }
                                            b"stss" => {
                                                let mut reader = Reader::new(&body[4..]);
                                                let entries = reader.u32()? as usize;
                                                let mut list = Vec::with_capacity(entries);
                                                for _ in 0..entries {
                                                    list.push(reader.u32()?);
                                                }
                                                stss = Some(list);
                                            }
                                            b"stsc" => {
                                                let mut reader = Reader::new(&body[4..]);
                                                let entries = reader.u32()? as usize;
                                                let mut layout =
                                                    Vec::with_capacity(entries);
                                                for _ in 0..entries {
                                                    let first = reader.u32()?;
                                                    let per = reader.u32()?;
                                                    let _ = reader.u32()?;
                                                    layout.push((first, per));
                                                }
                                                stsc = Some(layout);
                                            }
                                            b"stco" | b"co64" => {
                                                let mut reader = Reader::new(&body[4..]);
                                                let entries = reader.u32()? as usize;
                                                let mut offsets =
                                                    Vec::with_capacity(entries);
                                                for _ in 0..entries {
                                                    if found.fourcc == *b"co64" {
                                                        offsets.push(reader.u64()?);
                                                    } else {
                                                        offsets
                                                            .push(u64::from(reader.u32()?));
                                                    }
                                                }
                                                tables.offsets.clear();
                                                tables.offsets.extend(offsets);
                                            }
                                            _ => {}
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }

        // The chunk layout is turned into the offset of every sample once
        // the whole sample table has been read, so the order the boxes
        // arrived in does not matter.
        if let Some(layout) = stsc.take() {
            let chunks = tables.offsets.len();
            if chunks != 0 {
                let mut per_chunk = vec![0u32; chunks];
                for (entry_index, &(first, per)) in layout.iter().enumerate() {
                    let stop = if entry_index + 1 < layout.len() {
                        layout[entry_index + 1].0
                    } else {
                        chunks as u32 + 1
                    };
                    let mut chunk = first.saturating_sub(1);
                    while (chunk as usize) < chunks && chunk < stop.saturating_sub(1) {
                        per_chunk[chunk as usize] = per;
                        chunk += 1;
                    }
                }
                let sizes = tables.sizes.clone();
                let mut offsets = Vec::with_capacity(sizes.len());
                let mut cursor = 0usize;
                for chunk in 0..chunks {
                    let base = tables.offsets[chunk.min(chunks - 1)];
                    let mut at = base;
                    for _ in 0..per_chunk[chunk] {
                        if cursor >= sizes.len() {
                            break;
                        }
                        offsets.push(at);
                        at += u64::from(sizes[cursor]);
                        cursor += 1;
                    }
                }
                tables.offsets = offsets;
            }
        }

        let mut shape = match shape {
            Some(shape) => shape,
            None => continue,
        };
        if shape.timescale == 0 && timescale != 0 {
            shape.timescale = timescale;
            shape.language = language;
        }
        if shape.handler == *b"und\0" && handler != *b"und\0" {
            shape.handler = handler;
        }
        if shape.entry.is_empty() {
            continue;
        }
        // Without a sync sample box every sample is a sync sample.
        match stss {
            Some(list) => tables.keyframes = list,
            None => {
                tables.keyframes = (1..=tables.sizes.len() as u32).collect();
            }
        }
        out.push(ParsedTrack { shape, tables });
    }
    Ok(out)
}

/// Keep the samples of one fragment whose bytes are wholly present.
///
/// A sample whose whole payload is not on disk before the end of the file
/// is dropped, and so is every sample after it on the same track, because
/// the samples of a track sit one after another. A fragment that loses any
/// sample, or whose media data was torn or never arrived, is reported torn.
fn attach_fragment(
    file: &mut File,
    parsed: &[ParsedTrack],
    sample_lists: &mut [Vec<RecoveredSample>],
    last_end: &mut u64,
    moof: FoundMoof,
    box_position: u64,
    header: usize,
    file_length: u64,
    mdat_torn: bool,
) -> R<RecoveredFragment> {
    let mut per_track = vec![0usize; sample_lists.len()];
    let mut torn = mdat_torn || moof.trafs.is_empty();
    let payload_start = box_position + header as u64;
    for found in moof.trafs {
        let index =
            match parsed.iter().position(|track| track.shape.track_id == found.track_id) {
                Some(index) => index,
                None => continue,
            };
        // The run header names the position of the fragment's first sample
        // measured from the start of the movie fragment. When it does not,
        // the samples sit right after the media data header.
        let mut cursor = match found.data_offset {
            Some(offset) => moof.start.saturating_add(offset.max(0) as u64),
            None => payload_start,
        };
        let mut clock = found.base;
        for sample in &found.samples {
            if cursor + u64::from(sample.size) > file_length {
                torn = true;
                break;
            }
            let data = read_at(file, cursor, sample.size as usize)?;
            sample_lists[index].push(RecoveredSample {
                data,
                timestamp: clock,
                duration: sample.duration,
                is_key: sample.is_key,
            });
            let end = cursor + u64::from(sample.size);
            if end > *last_end {
                *last_end = end;
            }
            clock = clock.saturating_add(u64::from(sample.duration));
            cursor += u64::from(sample.size);
            per_track[index] += 1;
        }
    }
    Ok(RecoveredFragment {
        sequence: moof.sequence,
        per_track,
        torn,
    })
}

/// Read a recording and report everything that survived.
///
/// Fragments that are whole are kept in full, the leading whole samples of
/// a fragment whose media data was cut short are kept, and the torn tail is
/// measured. The file is not rewritten: recovery reads and reports, and the
/// caller decides what to do with what survived.
pub fn recover_recording(path: &Path) -> R<RecoveredRecording> {
    let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let file_length = file
        .metadata()
        .map_err(|e| format!("{}: {e}", path.display()))?
        .len();

    let mut parsed: Vec<ParsedTrack> = Vec::new();
    let mut sample_lists: Vec<Vec<RecoveredSample>> = Vec::new();
    let mut chapters = Vec::new();
    let mut fragments: Vec<RecoveredFragment> = Vec::new();
    let mut last_end = 0u64;
    let mut pending: Option<FoundMoof> = None;
    let mut position = 0u64;

    while position + 8 <= file_length {
        // Sixteen bytes are read so a box that carries its size in the
        // extended form is walked like any other.
        let head = read_at(&mut file, position, 16)?;
        if head.len() < 8 {
            break;
        }
        let marker = u32::from_be_bytes([head[0], head[1], head[2], head[3]]);
        let fourcc = [head[4], head[5], head[6], head[7]];
        let (header, size) = if marker == 1 {
            if head.len() < 16 {
                break;
            }
            (
                16,
                u64::from_be_bytes([
                    head[8], head[9], head[10], head[11], head[12], head[13], head[14], head[15],
                ]),
            )
        } else {
            (8, u64::from(marker))
        };
        if size < header {
            break;
        }
        let cut = position + size > file_length;

        match &fourcc {
            b"moov" => {
                let bytes = read_at(&mut file, position, size as usize)?;
                if bytes.len() < size as usize {
                    // The movie header never completed, so there is no
                    // track description to recover and no fragment can be
                    // placed.
                    parsed.clear();
                    sample_lists.clear();
                } else {
                    parsed = parse_moov_recovery(body_of(&bytes))?;
                    sample_lists = parsed.iter().map(|_| Vec::new()).collect();
                }
            }
            b"meta" => {
                let bytes = read_at(&mut file, position, size as usize)?;
                if bytes.len() >= size as usize {
                    chapters.extend(parse_chapters_meta(body_of(&bytes)));
                }
            }
            b"moof" => {
                let bytes = read_at(&mut file, position, size as usize)?;
                if bytes.len() < size as usize {
                    pending = None;
                } else {
                    pending = Some(parse_moof(body_of(&bytes), position)?);
                }
            }
            b"mdat" => {
                if let Some(moof) = pending.take() {
                    let mdat_torn = position + size > file_length;
                    let found = attach_fragment(
                        &mut file,
                        &parsed,
                        &mut sample_lists,
                        &mut last_end,
                        moof,
                        position,
                        header as usize,
                        file_length,
                        mdat_torn,
                    )?;
                    fragments.push(found);
                }
            }
            _ => {}
        }

        position += size;
        if cut {
            break;
        }
    }

    // A movie fragment whose media data never arrived was torn away whole.
    if let Some(moof) = pending {
        fragments.push(RecoveredFragment {
            sequence: moof.sequence,
            per_track: vec![0; sample_lists.len()],
            torn: true,
        });
    }

    let mut tracks = Vec::with_capacity(parsed.len());
    for (index, track) in parsed.iter().enumerate() {
        let key_flags: Vec<bool> = {
            let mut flags = vec![false; track.tables.sizes.len()];
            for sample in &track.tables.keyframes {
                if *sample >= 1 && (*sample as usize) <= flags.len() {
                    flags[*sample as usize - 1] = true;
                }
            }
            flags
        };
        let mut samples: Vec<RecoveredSample> = Vec::new();
        let mut clock = 0u64;
        for position_index in 0..track.tables.sizes.len() {
            let offset = *track.tables.offsets.get(position_index).unwrap_or(&0);
            let size = track.tables.sizes[position_index];
            if offset + u64::from(size) > file_length {
                // The finished file was cut short as well; the samples
                // before the cut survive.
                break;
            }
            let data = read_at(&mut file, offset, size as usize)?;
            samples.push(RecoveredSample {
                data,
                timestamp: clock,
                duration: track
                    .tables
                    .durations
                    .get(position_index)
                    .copied()
                    .unwrap_or(0),
                is_key: key_flags[position_index],
            });
            clock = clock.saturating_add(
                u64::from(track.tables.durations.get(position_index).copied().unwrap_or(0)),
            );
            last_end = last_end.max(offset + u64::from(size));
        }
        // The samples the fragments carried come after the ones the movie
        // header described, which is the order they were recorded in.
        samples.append(&mut sample_lists[index]);
        tracks.push(RecoveredTrack {
            handler: track.shape.handler,
            codec: track.shape.codec,
            timescale: track.shape.timescale,
            samples,
        });
    }

    Ok(RecoveredRecording {
        tracks,
        fragments,
        chapters,
        dropped_bytes: file_length.saturating_sub(last_end),
    })
}

// ---------------------------------------------------------------------------
// Matroska: element identifiers
// ---------------------------------------------------------------------------

const EBML_HEADER_ID: u32 = 0x1A45_DFA3;
const EBML_VERSION_ID: u32 = 0x4286;
const EBML_READ_VERSION_ID: u32 = 0x42F7;
const EBML_MAX_ID_LENGTH_ID: u32 = 0x42F2;
const EBML_MAX_SIZE_LENGTH_ID: u32 = 0x42F3;
const DOCTYPE_ID: u32 = 0x4282;
const DOCTYPE_VERSION_ID: u32 = 0x4287;
const DOCTYPE_READ_VERSION_ID: u32 = 0x4285;
const SEGMENT_ID: u32 = 0x1853_8067;
const INFO_ID: u32 = 0x1549_A966;
const TIMESTAMP_SCALE_ID: u32 = 0x2AD7_B1;
const TRACKS_ID: u32 = 0x1654_AE6B;
const TRACK_ENTRY_ID: u32 = 0xAE;
const TRACK_NUMBER_ID: u32 = 0xD7;
const TRACK_TYPE_ID: u32 = 0x83;
const CODEC_ID_ID: u32 = 0x86;
const CODEC_PRIVATE_ID: u32 = 0x63A2;
const TRACK_LANGUAGE_ID: u32 = 0x22B5_9C;
const PIXEL_WIDTH_ID: u32 = 0xB0;
const PIXEL_HEIGHT_ID: u32 = 0xBA;
const CLUSTER_ID: u32 = 0x1F43_B675;
const CLUSTER_TIMECODE_ID: u32 = 0xE7;
const BLOCK_GROUP_ID: u32 = 0xA0;
const BLOCK_ID: u32 = 0xA1;
const SIMPLE_BLOCK_ID: u32 = 0xA3;
const CHAPTERS_ID: u32 = 0x1043_A770;
const CHAPTER_ATOM_ID: u32 = 0xB6;
const CHAPTER_TIME_START_ID: u32 = 0x91;
const CHAPTER_DISPLAY_ID: u32 = 0x80;
const CHAPTER_STRING_ID: u32 = 0x85;

/// The timestamp scale the Matroska writer declares: nanoseconds per one
/// timestamp unit, so one unit is one millisecond, the scale Matroska
/// muxers use and every Matroska reader accepts without conversion.
const MKV_TIMESTAMP_SCALE_NS: u64 = 1_000_000;

/// The keyframe bit of a simple block flag byte.
const SIMPLE_BLOCK_KEYFRAME: u8 = 0x80;

/// The lacing bits of a simple block flag byte: two bits that say whether
/// the payload packs several samples into one block.
const SIMPLE_BLOCK_LACING: u8 = 0x06;

// ---------------------------------------------------------------------------
// Matroska: element encoding
// ---------------------------------------------------------------------------

/// The width in bytes an element identifier needs. An identifier carries
/// its own width in its leading bits, so the width is the position of the
/// identifier's most significant set bit, and the identifier bytes are the
/// value written big endian as they are.
fn ebml_id_width(value: u32) -> R<usize> {
    let highest = 31 - value.leading_zeros();
    let width = highest / 8 + 1;
    if width > 4 {
        return Err("the element identifier is longer than this module reads".into());
    }
    Ok(width as usize)
}

fn ebml_id(value: u32) -> R<Vec<u8>> {
    let width = ebml_id_width(value)?;
    let mut out = Vec::with_capacity(width);
    for shift in (0..width).rev() {
        out.push((value >> (shift * 8)) as u8);
    }
    Ok(out)
}

/// The width in bytes an unsigned integer value needs. A value written in
/// `width` bytes carries `7 * width` value bits behind one marker bit, so
/// the width is the smallest one whose value region holds the value.
fn ebml_value_width(value: u64) -> R<usize> {
    for width in 1..=8usize {
        if value < (1u64 << (7 * width)) {
            return Ok(width);
        }
    }
    Err("the value does not fit an EBML integer".into())
}

/// Encode an integer of the variable size kind: a marker bit sits behind
/// the value region, and the width is the smallest one whose value region
/// holds the value. Element sizes, the unknown size of a segment and the
/// track number inside a block all use this kind.
fn ebml_uint(value: u64) -> R<Vec<u8>> {
    let width = ebml_value_width(value)?;
    let raw = value | (1u64 << (7 * width));
    let mut out = Vec::with_capacity(width);
    for shift in (0..width).rev() {
        out.push((raw >> (shift * 8)) as u8);
    }
    Ok(out)
}

/// Encode an unsigned integer as the value bytes an element holds. A value
/// carries no marker bit: the element size itself tells every reader how
/// wide the value is, and the bytes are the value written plain big
/// endian.
fn ebml_value(value: u64) -> Vec<u8> {
    let width = if value == 0 {
        1
    } else {
        (64 - value.leading_zeros() + 7) / 8
    };
    let mut out = Vec::with_capacity(width as usize);
    for shift in (0..width).rev() {
        out.push((value >> (shift * 8)) as u8);
    }
    out
}

/// Encode a signed integer as the value bytes an element holds: the value
/// in two's complement, written plain big endian, widened by one byte when
/// the top bit of the narrowest form would read as a sign.
fn ebml_signed(value: i64) -> R<Vec<u8>> {
    for width in 1..8usize {
        let span = 1i64 << (8 * width - 1);
        if value >= -span && value < span {
            let raw = value as u64 & ((1u64 << (8 * width)) - 1);
            let mut out = Vec::with_capacity(width);
            for shift in (0..width).rev() {
                out.push((raw >> (shift * 8)) as u8);
            }
            return Ok(out);
        }
    }
    let raw = value as u64;
    let mut out = Vec::with_capacity(8);
    for shift in (0..8).rev() {
        out.push((raw >> (shift * 8)) as u8);
    }
    Ok(out)
}

/// One complete element: its identifier, its size, and its content.
fn ebml_element(id: u32, content: &[u8]) -> R<Vec<u8>> {
    let mut out = ebml_id(id)?;
    out.extend_from_slice(&ebml_uint(content.len() as u64)?);
    out.extend_from_slice(content);
    Ok(out)
}

/// One element holding an unsigned integer value.
fn ebml_uint_element(id: u32, value: u64) -> R<Vec<u8>> {
    let value = ebml_value(value);
    ebml_element(id, &value)
}

/// One element holding a string value.
fn ebml_string_element(id: u32, text: &[u8]) -> R<Vec<u8>> {
    ebml_element(id, text)
}

/// The segment element of a streaming recording opens with an unknown
/// size: a recorder cannot know its length, and the all-ones size tells
/// every reader to walk the segment's children until the file ends.
fn segment_open() -> R<Vec<u8>> {
    let mut out = ebml_id(SEGMENT_ID)?;
    out.extend_from_slice(&ebml_uint((1u64 << 56) - 1)?);
    Ok(out)
}

// ---------------------------------------------------------------------------
// Matroska: the codec table
// ---------------------------------------------------------------------------

/// One codec this module names on both sides of a recording: the Matroska
/// codec identifier a sample entry fourcc carries, the fourcc the finished
/// movie uses for it, the configuration box the sample entry carries, and
/// how many fixed header bytes precede that box in the sample entry.
struct MkvCodec {
    codec_id: &'static str,
    sample_entry: [u8; 4],
    config_box: [u8; 4],
    fixed_header: usize,
}

/// The codecs the Matroska writer names and the remuxer reads back. A
/// codec outside this table has no Matroska name and no configuration box
/// layout this module can describe, so the writer refuses it and the
/// remuxer refuses it, and neither carries a guess into a file.
const MKV_CODECS: &[MkvCodec] = &[
    MkvCodec {
        codec_id: "V_MPEG4/ISO/AVC",
        sample_entry: *b"avc1",
        config_box: *b"avcC",
        fixed_header: 78,
    },
    MkvCodec {
        codec_id: "V_MPEGH/ISO/HEVC",
        sample_entry: *b"hvc1",
        config_box: *b"hvcC",
        fixed_header: 78,
    },
    MkvCodec {
        codec_id: "A_AAC",
        sample_entry: *b"mp4a",
        config_box: *b"esds",
        fixed_header: 28,
    },
    MkvCodec {
        codec_id: "A_AC3",
        sample_entry: *b"ac-3",
        config_box: *b"dac3",
        fixed_header: 28,
    },
    MkvCodec {
        codec_id: "A_EAC3",
        sample_entry: *b"ec-3",
        config_box: *b"dec3",
        fixed_header: 28,
    },
    MkvCodec {
        codec_id: "A_OPUS",
        sample_entry: *b"Opus",
        config_box: *b"dOps",
        fixed_header: 28,
    },
    MkvCodec {
        codec_id: "A_FLAC",
        sample_entry: *b"fLaC",
        config_box: *b"dfLa",
        fixed_header: 28,
    },
];

fn codec_for_sample_entry(fourcc: &[u8; 4]) -> R<&'static MkvCodec> {
    MKV_CODECS
        .iter()
        .find(|codec| &codec.sample_entry == fourcc)
        .ok_or_else(|| {
            format!(
                "the Matroska writer has no codec name for the sample entry {}",
                String::from_utf8_lossy(fourcc)
            )
        })
}

fn codec_for_id(id: &[u8]) -> R<&'static MkvCodec> {
    MKV_CODECS
        .iter()
        .find(|codec| codec.codec_id.as_bytes() == id)
        .ok_or_else(|| {
            format!(
                "the remuxer has no codec for the Matroska identifier {}",
                String::from_utf8_lossy(id)
            )
        })
}

/// The codec configuration of a sample entry: the body of the
/// configuration box that follows the fixed header the sample entry
/// constructors lay down. The check on the box's own header is what keeps
/// a hand-built sample entry from being read as configuration.
fn codec_private_of(entry: &[u8], codec: &MkvCodec) -> R<Vec<u8>> {
    let start = codec.fixed_header;
    if entry.len() < start + 8 {
        return Err("the sample entry is shorter than its fixed header".into());
    }
    let fourcc = &entry[start + 4..start + 8];
    if fourcc != &codec.config_box {
        return Err(format!(
            "the {} sample entry does not carry a {} box",
            String::from_utf8_lossy(&codec.sample_entry),
            String::from_utf8_lossy(&codec.config_box)
        ));
    }
    let size =
        u32::from_be_bytes([entry[start], entry[start + 1], entry[start + 2], entry[start + 3]])
            as usize;
    if size < 8 || start + size > entry.len() {
        return Err("the configuration box does not fit the sample entry".into());
    }
    Ok(entry[start + 8..start + size].to_vec())
}

// ---------------------------------------------------------------------------
// Matroska: the recording
// ---------------------------------------------------------------------------

/// One sample waiting for the open cluster.
struct PendingBlock {
    /// Where the payload bytes sit in `MkvRecorder::payload`.
    start: usize,
    size: usize,
    /// The track number the block names.
    track_number: u32,
    /// The time of the block relative to the open cluster's timecode, in
    /// milliseconds. A simple block carries this relative time in sixteen
    /// signed bits, so a block that does not fit starts a new cluster.
    relative_ms: i64,
    is_key: bool,
}

/// One track of a Matroska recording in progress.
struct MkvTrackState {
    shape: TrackShape,
    /// The end of the last sample made durable or buffered, in media time
    /// units of the track. The clock is contiguous: the next sample must
    /// start exactly here.
    clock: u64,
}

/// A Matroska recording in progress.
///
/// The recorder writes one Matroska segment per segment file: an EBML
/// header, a segment of unknown size, the timestamp scale, the track
/// descriptions, and then clusters of simple blocks. Blocks are held in
/// memory until `flush` makes the open cluster durable, or until a split or
/// `finish` does. The recording splits itself at a keyframe once a segment
/// reaches the length or duration the split policy chose, under the same
/// policy and the same keyframe rule as the movie recorder, and a chapter
/// marker is appended and synchronized the moment it is set.
pub struct MkvRecorder {
    directory: PathBuf,
    name: String,
    policy: SplitPolicy,
    tracks: Vec<MkvTrackState>,
    file: File,
    segment_path: PathBuf,
    segment_index: usize,
    /// Bytes written durably into the current segment file.
    segment_bytes: u64,
    /// Blocks written into the current segment file.
    segment_samples: usize,
    /// The earliest sample start in the current segment, in milliseconds.
    segment_start_ms: Option<u64>,
    /// The latest sample end in the current segment, in milliseconds.
    segment_end_ms: u64,
    /// Payload bytes of the blocks waiting for the open cluster.
    payload: Vec<u8>,
    /// The blocks waiting for the open cluster.
    pending: Vec<PendingBlock>,
    /// The timecode of the open cluster, in milliseconds. `None` when no
    /// cluster is open.
    cluster_ms: Option<u64>,
    /// Set once the current segment reached a limit; the recording splits
    /// at the next keyframe.
    split_pending: bool,
    /// The recording clock: the latest sample end across every track ever
    /// written, in milliseconds. Chapter markers are stamped with it.
    clock_ms: u64,
    chapters: Vec<ChapterMarker>,
    segments: Vec<SegmentInfo>,
    closed: bool,
}

/// The path of segment number `index` of a named Matroska recording: the
/// first segment carries the plain name and every later one carries a part
/// number, so the segments of one recording sort together.
fn mkv_segment_path(directory: &Path, name: &str, index: usize) -> PathBuf {
    if index == 0 {
        directory.join(format!("{name}.mkv"))
    } else {
        directory.join(format!("{name}-{}.mkv", index + 1))
    }
}

/// The header of one Matroska segment file: the EBML header, a segment of
/// unknown size, the information element that declares the timestamp
/// scale, and the track descriptions. Every segment file carries a full
/// header, so every segment is a file a Matroska reader can open on its
/// own.
fn mkv_header(shapes: &[TrackShape]) -> R<Vec<u8>> {
    let mut ebml_body = Vec::new();
    ebml_body.extend_from_slice(&ebml_uint_element(EBML_VERSION_ID, 1)?);
    ebml_body.extend_from_slice(&ebml_uint_element(EBML_READ_VERSION_ID, 1)?);
    ebml_body.extend_from_slice(&ebml_uint_element(EBML_MAX_ID_LENGTH_ID, 4)?);
    ebml_body.extend_from_slice(&ebml_uint_element(EBML_MAX_SIZE_LENGTH_ID, 8)?);
    ebml_body.extend_from_slice(&ebml_string_element(DOCTYPE_ID, b"matroska")?);
    ebml_body.extend_from_slice(&ebml_uint_element(DOCTYPE_VERSION_ID, 4)?);
    ebml_body.extend_from_slice(&ebml_uint_element(DOCTYPE_READ_VERSION_ID, 2)?);
    let mut out = ebml_element(EBML_HEADER_ID, &ebml_body)?;
    out.extend_from_slice(&segment_open()?);
    let info = ebml_element(
        INFO_ID,
        &ebml_uint_element(TIMESTAMP_SCALE_ID, MKV_TIMESTAMP_SCALE_NS)?,
    )?;
    out.extend_from_slice(&info);
    let mut tracks_body = Vec::new();
    for (index, shape) in shapes.iter().enumerate() {
        let codec = codec_for_sample_entry(&shape.codec)?;
        let mut entry = Vec::new();
        entry.extend_from_slice(&ebml_uint_element(TRACK_NUMBER_ID, index as u64 + 1)?);
        entry.extend_from_slice(&ebml_uint_element(
            TRACK_TYPE_ID,
            if shape.handler == *b"soun" { 2 } else { 1 },
        )?);
        entry.extend_from_slice(&ebml_string_element(CODEC_ID_ID, codec.codec_id.as_bytes())?);
        let private = codec_private_of(&shape.entry, codec)?;
        entry.extend_from_slice(&ebml_element(CODEC_PRIVATE_ID, &private)?);
        entry.extend_from_slice(&ebml_string_element(TRACK_LANGUAGE_ID, &shape.language)?);
        if shape.handler != *b"soun" {
            entry.extend_from_slice(&ebml_uint_element(PIXEL_WIDTH_ID, u64::from(shape.width))?);
            entry.extend_from_slice(&ebml_uint_element(PIXEL_HEIGHT_ID, u64::from(shape.height))?);
        }
        tracks_body.extend_from_slice(&ebml_element(TRACK_ENTRY_ID, &entry)?);
    }
    out.extend_from_slice(&ebml_element(TRACKS_ID, &tracks_body)?);
    Ok(out)
}

/// One chapter marker as a Matroska Chapters element: a chapter atom
/// carrying the time the marker was set and a display entry carrying its
/// title. The element is appended to the current segment where the marker
/// stands, so a marker never requires the segment to be rewritten.
fn build_mkv_chapters(marker: &ChapterMarker) -> R<Vec<u8>> {
    let mut atom = Vec::new();
    atom.extend_from_slice(&ebml_uint_element(CHAPTER_TIME_START_ID, marker.timestamp_ms)?);
    let display = ebml_element(
        CHAPTER_DISPLAY_ID,
        &ebml_string_element(CHAPTER_STRING_ID, marker.title.as_bytes())?,
    )?;
    atom.extend_from_slice(&display);
    ebml_element(CHAPTERS_ID, &ebml_element(CHAPTER_ATOM_ID, &atom)?)
}

impl MkvRecorder {
    /// Start a Matroska recording in `directory`, writing segment files
    /// named from `name`.
    ///
    /// The first segment is created and its header written and synchronized
    /// before the first sample is offered, so a recording that never
    /// reaches a cluster still leaves a file whose tracks a reader can
    /// read. The directory must already exist.
    pub fn start(
        directory: &Path,
        name: &str,
        policy: SplitPolicy,
        tracks: &[TrackSpec],
    ) -> R<MkvRecorder> {
        if tracks.is_empty() {
            return Err("a recording needs at least one track".into());
        }
        if name.is_empty()
            || name.contains('/')
            || name.contains('\\')
            || name == "."
            || name == ".."
        {
            return Err("the segment name must be a plain name without a path".into());
        }
        let mut states = Vec::with_capacity(tracks.len());
        for (index, track) in tracks.iter().enumerate() {
            if track.timescale == 0 {
                return Err(format!("track {index} declares a zero timescale"));
            }
            if track.sample_entry.is_empty() {
                return Err(format!("track {index} carries no sample entry"));
            }
            if track.handler != *b"vide" && track.handler != *b"soun" {
                return Err(format!("track {index} is neither a picture nor a sound track"));
            }
            let codec = codec_for_sample_entry(&track.codec)?;
            // The configuration box is read now, so a sample entry whose
            // layout the writer cannot describe fails at the start instead
            // of part-way through a recording.
            codec_private_of(&track.sample_entry, codec)?;
            states.push(MkvTrackState {
                shape: shape_of(track, index as u32 + 1),
                clock: 0,
            });
        }
        let path = mkv_segment_path(directory, name, 0);
        let file = File::create(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut recorder = MkvRecorder {
            directory: directory.to_path_buf(),
            name: name.to_string(),
            policy,
            tracks: states,
            file,
            segment_path: path,
            segment_index: 0,
            segment_bytes: 0,
            segment_samples: 0,
            segment_start_ms: None,
            segment_end_ms: 0,
            payload: Vec::new(),
            pending: Vec::new(),
            cluster_ms: None,
            split_pending: false,
            clock_ms: 0,
            chapters: Vec::new(),
            segments: Vec::new(),
            closed: false,
        };
        let shapes: Vec<TrackShape> = recorder.tracks.iter().map(|state| state.shape.clone()).collect();
        let header = mkv_header(&shapes)?;
        write_durable(&mut recorder.file, &header)?;
        recorder.segment_bytes = header.len() as u64;
        Ok(recorder)
    }

    /// The segments written so far, the current one last.
    pub fn segment_paths(&self) -> Vec<PathBuf> {
        let mut out: Vec<PathBuf> = self.segments.iter().map(|entry| entry.path.clone()).collect();
        out.push(self.segment_path.clone());
        out
    }

    /// The chapter markers set so far, in the order they were set.
    pub fn chapters(&self) -> &[ChapterMarker] {
        &self.chapters
    }

    /// Whether the current segment has reached the length or duration the
    /// split policy chose, counting the bytes still waiting to be written.
    fn limit_reached(&self) -> bool {
        if let Some(limit) = self.policy.max_segment_bytes {
            let held = self.segment_bytes.saturating_add(self.payload.len() as u64);
            if held >= limit {
                return true;
            }
        }
        if let Some(limit) = self.policy.max_segment_time {
            let limit_ms = u64::try_from(limit.as_millis()).unwrap_or(u64::MAX);
            if let Some(start) = self.segment_start_ms {
                if self.segment_end_ms.saturating_sub(start) >= limit_ms {
                    return true;
                }
            }
        }
        false
    }

    /// Offer one sample to a track.
    ///
    /// The sample's timestamp must be exactly where the track clock is, as
    /// in the movie recorder. The bytes are copied into the recorder and
    /// the sample is not durable until `flush` makes the open cluster so,
    /// or until a split or `finish` does. A sample whose time does not fit
    /// the relative time of the open cluster starts a new cluster.
    ///
    /// When the sample is a keyframe and the current segment has reached a
    /// limit, the recording splits before the sample, as in the movie
    /// recorder: the current segment is closed and the new one starts with
    /// this keyframe.
    pub fn add_sample(
        &mut self,
        track: usize,
        data: &[u8],
        timestamp: u64,
        duration: u32,
        is_key: bool,
    ) -> R<()> {
        if self.closed {
            return Err("the recording is finished".into());
        }
        if track >= self.tracks.len() {
            return Err(format!("the recording has no track {track}"));
        }
        if timestamp != self.tracks[track].clock {
            return Err(format!(
                "the sample on track {track} starts at {timestamp} but the track clock is at {}",
                self.tracks[track].clock
            ));
        }
        if self.split_pending && is_key {
            self.roll()?;
        }
        let start_ms = to_ms(timestamp, self.tracks[track].shape.timescale);
        // The open cluster takes the time of its first block. A block whose
        // time is too far from the cluster timecode for the sixteen signed
        // bits of a simple block closes the cluster and opens a new one at
        // this block's time.
        let relative_ms = match self.cluster_ms {
            None => {
                self.cluster_ms = Some(start_ms);
                0
            }
            Some(cluster) => {
                let relative =
                    i64::try_from(start_ms).unwrap_or(i64::MAX) - i64::try_from(cluster).unwrap_or(i64::MAX);
                if relative > i16::MAX as i64 || relative < i16::MIN as i64 {
                    self.flush_cluster()?;
                    self.cluster_ms = Some(start_ms);
                    0
                } else {
                    relative
                }
            }
        };
        let start = self.payload.len();
        self.payload.extend_from_slice(data);
        self.pending.push(PendingBlock {
            start,
            size: data.len(),
            track_number: track as u32 + 1,
            relative_ms,
            is_key,
        });
        let state = &mut self.tracks[track];
        let end = timestamp.saturating_add(u64::from(duration));
        state.clock = end;
        let end_ms = to_ms(end, state.shape.timescale);
        match self.segment_start_ms {
            None => self.segment_start_ms = Some(start_ms),
            Some(first) => self.segment_start_ms = Some(first.min(start_ms)),
        }
        self.segment_end_ms = self.segment_end_ms.max(end_ms);
        self.clock_ms = self.clock_ms.max(end_ms);
        self.segment_samples += 1;
        if !self.split_pending && self.limit_reached() {
            self.split_pending = true;
        }
        Ok(())
    }

    /// Make the samples offered so far durable as the open cluster.
    ///
    /// This is a durable boundary of its own: the cluster is written in one
    /// call and then synchronized, so an interruption either leaves the
    /// whole cluster or leaves the file exactly as it was before the call.
    /// A recording with no samples waiting writes nothing.
    pub fn flush(&mut self) -> R<()> {
        if self.closed {
            return Err("the recording is finished".into());
        }
        self.flush_cluster()
    }

    /// Write the open cluster, if one holds blocks, in one call and
    /// synchronize it.
    fn flush_cluster(&mut self) -> R<()> {
        if self.pending.is_empty() {
            self.cluster_ms = None;
            return Ok(());
        }
        let cluster_ms = self.cluster_ms.unwrap_or(0);
        let timecode = ebml_signed(i64::try_from(cluster_ms).unwrap_or(i64::MAX))?;
        let mut content = ebml_element(CLUSTER_TIMECODE_ID, &timecode)?;
        for block in &self.pending {
            let mut body = Vec::with_capacity(4 + block.size);
            body.extend_from_slice(&ebml_uint(u64::from(block.track_number))?);
            body.extend_from_slice(&(block.relative_ms as i16).to_be_bytes());
            body.push(if block.is_key {
                SIMPLE_BLOCK_KEYFRAME
            } else {
                0
            });
            body.extend_from_slice(&self.payload[block.start..block.start + block.size]);
            content.extend_from_slice(&ebml_element(SIMPLE_BLOCK_ID, &body)?);
        }
        let cluster = ebml_element(CLUSTER_ID, &content)?;
        write_durable(&mut self.file, &cluster)?;
        self.segment_bytes += cluster.len() as u64;
        self.pending.clear();
        self.payload.clear();
        self.cluster_ms = None;
        Ok(())
    }

    /// Set a chapter marker at the moment the recording reached.
    ///
    /// The marker is stamped with the recording clock and appended to the
    /// current segment as a Chapters element, written in one call and
    /// synchronized, so the marker is durable before the next sample is
    /// offered. The marker is also reported by the summary and by a read of
    /// the segment that holds it.
    pub fn add_chapter(&mut self, title: &str) -> R<ChapterMarker> {
        if self.closed {
            return Err("the recording is finished".into());
        }
        let title = title.trim();
        if title.is_empty() {
            return Err("a chapter marker needs a title".into());
        }
        let marker = ChapterMarker {
            timestamp_ms: self.clock_ms,
            title: title.to_string(),
        };
        let chapters = build_mkv_chapters(&marker)?;
        write_durable(&mut self.file, &chapters)?;
        self.segment_bytes += chapters.len() as u64;
        self.chapters.push(marker.clone());
        Ok(marker)
    }

    /// Close the current segment and start the next one.
    fn roll(&mut self) -> R<()> {
        self.flush_cluster()?;
        self.segments.push(SegmentInfo {
            path: self.segment_path.clone(),
            bytes: self.segment_bytes,
            samples: self.segment_samples,
        });
        self.segment_index += 1;
        let path = mkv_segment_path(&self.directory, &self.name, self.segment_index);
        let file = File::create(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let shapes: Vec<TrackShape> = self.tracks.iter().map(|state| state.shape.clone()).collect();
        let header = mkv_header(&shapes)?;
        let mut file = file;
        write_durable(&mut file, &header)?;
        self.file = file;
        self.segment_path = path;
        self.segment_bytes = header.len() as u64;
        self.segment_samples = 0;
        self.segment_start_ms = None;
        self.segment_end_ms = 0;
        self.cluster_ms = None;
        self.split_pending = false;
        Ok(())
    }

    /// Flush what is waiting, close the last segment and report what the
    /// recording held.
    pub fn finish(mut self) -> R<RecordingSummary> {
        self.flush_cluster()?;
        self.segments.push(SegmentInfo {
            path: self.segment_path.clone(),
            bytes: self.segment_bytes,
            samples: self.segment_samples,
        });
        self.closed = true;
        drop(self.file);
        Ok(RecordingSummary {
            segments: self.segments,
            chapters: self.chapters,
        })
    }
}

// ---------------------------------------------------------------------------
// Matroska: reading a file back
// ---------------------------------------------------------------------------

/// One block as the reader found it.
pub struct MkvBlock {
    /// The track number the block names.
    pub track_number: u32,
    /// The time the sample starts, in the timestamp units of the file.
    pub timestamp: u64,
    /// Whether a decoder can start from this sample alone.
    pub is_key: bool,
    /// The payload bytes, exactly as they were recorded.
    pub data: Vec<u8>,
}

/// One track description as the file declares it.
pub struct MkvTrack {
    /// The number the blocks of this track carry.
    pub track_number: u32,
    /// One for a picture track, two for a sound track.
    pub track_type: u8,
    /// The Matroska codec identifier of the track.
    pub codec_id: Vec<u8>,
    /// The codec configuration the track carries.
    pub codec_private: Vec<u8>,
    /// Picture width in pixels. Zero for a sound track.
    pub width: u32,
    /// Picture height in pixels. Zero for a sound track.
    pub height: u32,
    /// The language code of the track.
    pub language: [u8; 3],
}

/// What a Matroska file holds.
pub struct MkvRecording {
    /// The timestamp scale of the file, in nanoseconds per one timestamp
    /// unit.
    pub timestamp_scale: u64,
    /// One entry per track description, in the order they appear.
    pub tracks: Vec<MkvTrack>,
    /// Every block that survived, in the order they appear.
    pub samples: Vec<MkvBlock>,
    /// Every chapter the file holds.
    pub chapters: Vec<ChapterMarker>,
    /// Whether the file was cut short: an element did not fit and the
    /// bytes after the cut did not survive.
    pub torn_tail: bool,
}

/// Read the identifier of the element at `at`, with its width.
fn ebml_head(bytes: &[u8], at: usize) -> R<(u32, usize)> {
    let first = *bytes.get(at).ok_or("the element identifier is missing")?;
    if first == 0 {
        return Err("the element identifier is empty".into());
    }
    let width = first.leading_zeros() as usize + 1;
    if width > 4 {
        return Err("the element identifier is longer than this module reads".into());
    }
    if at + width > bytes.len() {
        return Err("the element identifier is truncated".into());
    }
    let mut value = 0u32;
    for offset in 0..width {
        value = (value << 8) | u32::from(bytes[at + offset]);
    }
    Ok((value, width))
}

/// Read the size of the element at `at`, with its width and whether the
/// size is unknown. An all-ones size is the unknown size of a streaming
/// element: its content runs to the end of its parent.
fn ebml_size(bytes: &[u8], at: usize) -> R<(usize, usize, bool)> {
    let first = *bytes.get(at).ok_or("the element size is missing")?;
    if first == 0 {
        return Err("the element size is empty".into());
    }
    let width = first.leading_zeros() as usize + 1;
    if at + width > bytes.len() {
        return Err("the element size is truncated".into());
    }
    let mut raw = 0u64;
    for offset in 0..width {
        raw = (raw << 8) | u64::from(bytes[at + offset]);
    }
    let value = raw & ((1u64 << (7 * width)) - 1);
    let unknown = value == (1u64 << (7 * width)) - 1;
    let size = usize::try_from(value).map_err(|_| "the element size does not fit".to_string())?;
    Ok((size, width, unknown))
}

/// Read the value of an unsigned integer element: the plain big-endian
/// bytes the element holds, with no marker bit to strip.
fn ebml_uint_value(bytes: &[u8]) -> u64 {
    let mut raw = 0u64;
    for &byte in bytes {
        raw = (raw << 8) | u64::from(byte);
    }
    raw
}

/// Read the value of a signed integer element: the plain big-endian bytes
/// the element holds, read in two's complement and sign extended to the
/// full width of the element.
fn ebml_signed_value(bytes: &[u8]) -> i64 {
    if bytes.is_empty() {
        return 0;
    }
    let mut raw = 0u64;
    for &byte in bytes {
        raw = (raw << 8) | u64::from(byte);
    }
    let width = bytes.len();
    if width < 8 && raw >> (8 * width - 1) != 0 {
        ((raw << (64 - 8 * width)) as i64) >> (64 - 8 * width)
    } else {
        raw as i64
    }
}

/// Walk the child elements of a run of bytes.
///
/// An element whose size runs past the end of the run is yielded once with
/// `complete` set to false, carrying the bytes that are there, and the walk
/// stops: a run that was cut short yields everything before the cut.
struct EbmlChildren<'a> {
    bytes: &'a [u8],
    at: usize,
    torn: bool,
}

impl<'a> EbmlChildren<'a> {
    fn new(bytes: &'a [u8]) -> EbmlChildren<'a> {
        EbmlChildren {
            bytes,
            at: 0,
            torn: false,
        }
    }
}

impl<'a> Iterator for EbmlChildren<'a> {
    type Item = (u32, &'a [u8], bool);

    fn next(&mut self) -> Option<(u32, &'a [u8], bool)> {
        if self.torn {
            return None;
        }
        while self.at < self.bytes.len() {
            let (id, id_width) = match ebml_head(self.bytes, self.at) {
                Ok(parsed) => parsed,
                Err(_) => {
                    self.torn = true;
                    return None;
                }
            };
            let (size, size_width, unknown) = match ebml_size(self.bytes, self.at + id_width) {
                Ok(parsed) => parsed,
                Err(_) => {
                    self.torn = true;
                    return None;
                }
            };
            let header = id_width + size_width;
            let available = self.bytes.len() - self.at - header;
            if !unknown && size > available {
                // The element is cut by the end of the run: yield its
                // prefix once and stop.
                self.torn = true;
                return Some((id, &self.bytes[self.at + header..], false));
            }
            let body_len = if unknown { available } else { size };
            let body = &self.bytes[self.at + header..self.at + header + body_len];
            self.at += header + body_len;
            if unknown {
                // An element of unknown size runs to the end of its parent.
                self.torn = true;
            }
            return Some((id, body, true));
        }
        None
    }
}

/// The state a Matroska read accumulates.
#[derive(Default)]
struct MkvReadState {
    timestamp_scale: u64,
    tracks: Vec<MkvTrack>,
    samples: Vec<MkvBlock>,
    chapters: Vec<ChapterMarker>,
    torn_tail: bool,
}

/// Walk one run of Matroska elements, which may be cut short.
fn read_ebml_run(bytes: &[u8], state: &mut MkvReadState) {
    let mut children = EbmlChildren::new(bytes);
    loop {
        let (id, body, complete) = match children.next() {
            Some(element) => element,
            None => break,
        };
        parse_mkv_element(id, body, complete, state);
        if !complete || children.torn {
            break;
        }
    }
    state.torn_tail |= children.torn;
}

/// Carry one element of a Matroska run into the read state.
fn parse_mkv_element(id: u32, body: &[u8], complete: bool, state: &mut MkvReadState) {
    match id {
        INFO_ID => {
            for (child_id, child, _) in EbmlChildren::new(body) {
                if child_id == TIMESTAMP_SCALE_ID {
                    state.timestamp_scale = ebml_uint_value(child);
                }
            }
        }
        TRACKS_ID => {
            for (entry_id, entry, _) in EbmlChildren::new(body) {
                if entry_id == TRACK_ENTRY_ID {
                    state.tracks.push(parse_mkv_track_entry(entry));
                }
            }
        }
        CHAPTERS_ID => {
            for (atom_id, atom, _) in EbmlChildren::new(body) {
                if atom_id == CHAPTER_ATOM_ID {
                    if let Some(marker) = parse_mkv_chapter_atom(atom, state.timestamp_scale) {
                        state.chapters.push(marker);
                    }
                }
            }
        }
        CLUSTER_ID => {
            if !complete {
                state.torn_tail = true;
            }
            let mut timecode = 0i64;
            for (child_id, child, child_complete) in EbmlChildren::new(body) {
                match child_id {
                    CLUSTER_TIMECODE_ID => timecode = ebml_signed_value(child),
                    SIMPLE_BLOCK_ID | BLOCK_ID => {
                        if !child_complete {
                            state.torn_tail = true;
                            break;
                        }
                        if let Some(block) = parse_mkv_block(child, timecode) {
                            state.samples.push(block);
                        }
                    }
                    BLOCK_GROUP_ID => {
                        for (inner_id, inner, inner_complete) in EbmlChildren::new(child) {
                            if (inner_id == BLOCK_ID || inner_id == SIMPLE_BLOCK_ID)
                                && inner_complete
                            {
                                if let Some(block) = parse_mkv_block(inner, timecode) {
                                    state.samples.push(block);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
}

/// Read one track description.
fn parse_mkv_track_entry(body: &[u8]) -> MkvTrack {
    let mut track = MkvTrack {
        track_number: 0,
        track_type: 0,
        codec_id: Vec::new(),
        codec_private: Vec::new(),
        width: 0,
        height: 0,
        language: *b"und",
    };
    for (id, child, _) in EbmlChildren::new(body) {
        match id {
            TRACK_NUMBER_ID => track.track_number = ebml_uint_value(child) as u32,
            TRACK_TYPE_ID => track.track_type = child.first().copied().unwrap_or(0),
            CODEC_ID_ID => track.codec_id = child.to_vec(),
            CODEC_PRIVATE_ID => track.codec_private = child.to_vec(),
            TRACK_LANGUAGE_ID => {
                if child.len() >= 3 {
                    track.language = [child[0], child[1], child[2]];
                }
            }
            PIXEL_WIDTH_ID => track.width = ebml_uint_value(child) as u32,
            PIXEL_HEIGHT_ID => track.height = ebml_uint_value(child) as u32,
            _ => {}
        }
    }
    track
}

/// Read one chapter atom. Chapter times are in the timestamp units of the
/// file and are reported in milliseconds.
fn parse_mkv_chapter_atom(body: &[u8], timestamp_scale: u64) -> Option<ChapterMarker> {
    let mut start: Option<u64> = None;
    let mut title: Option<String> = None;
    for (id, child, _) in EbmlChildren::new(body) {
        match id {
            CHAPTER_TIME_START_ID => start = Some(ebml_uint_value(child)),
            CHAPTER_DISPLAY_ID => {
                for (inner_id, inner, _) in EbmlChildren::new(child) {
                    if inner_id == CHAPTER_STRING_ID {
                        title = Some(String::from_utf8_lossy(inner).into_owned());
                    }
                }
            }
            _ => {}
        }
    }
    let start = start?;
    let title = title?;
    let timestamp_ms = (u128::from(start) * u128::from(timestamp_scale) + 500_000) / 1_000_000;
    Some(ChapterMarker {
        timestamp_ms: u64::try_from(timestamp_ms).unwrap_or(u64::MAX),
        title,
    })
}

/// Read one simple block or block: a track number, a relative time in
/// sixteen signed bits, a flag byte, and the payload.
fn parse_mkv_block(body: &[u8], cluster_timecode: i64) -> Option<MkvBlock> {
    if body.len() < 3 {
        return None;
    }
    let first = body[0];
    if first == 0 {
        return None;
    }
    let track_width = first.leading_zeros() as usize + 1;
    if track_width > 8 || body.len() < track_width + 3 {
        return None;
    }
    let mut raw = 0u64;
    for offset in 0..track_width {
        raw = (raw << 8) | u64::from(body[offset]);
    }
    let track_number = raw & ((1u64 << (7 * track_width)) - 1);
    let relative = i16::from_be_bytes([body[track_width], body[track_width + 1]]) as i64;
    let flags = body[track_width + 2];
    if flags & SIMPLE_BLOCK_LACING != 0 {
        // A laced block packs several samples into one block. This reader
        // carries plain blocks and skips the laced ones.
        return None;
    }
    let data = body[track_width + 3..].to_vec();
    let timestamp = i64::try_from(cluster_timecode)
        .unwrap_or(i64::MAX)
        .saturating_add(relative);
    Some(MkvBlock {
        track_number: track_number as u32,
        timestamp: timestamp.max(0) as u64,
        is_key: flags & SIMPLE_BLOCK_KEYFRAME != 0,
        data,
    })
}

/// Read a Matroska file, carrying forward everything that survived a cut.
///
/// The reader walks the elements of the file and stops at the first one
/// that does not fit: every complete cluster before a cut is carried
/// forward with its blocks whole, and a cluster that was cut carries the
/// blocks that fit. A file that was never cut reports no torn tail.
pub fn read_mkv(path: &Path) -> R<MkvRecording> {
    let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let file_length = file
        .metadata()
        .map_err(|e| format!("{}: {e}", path.display()))?
        .len();
    let mut state = MkvReadState::default();
    let mut saw_segment = false;
    let mut position = 0u64;
    while position < file_length {
        let head = read_at(&mut file, position, 16)?;
        if head.len() < 2 {
            state.torn_tail = true;
            break;
        }
        let (id, id_width) = match ebml_head(&head, 0) {
            Ok(parsed) => parsed,
            Err(_) => {
                state.torn_tail = true;
                break;
            }
        };
        let (size, size_width, unknown) = match ebml_size(&head, id_width) {
            Ok(parsed) => parsed,
            Err(_) => {
                state.torn_tail = true;
                break;
            }
        };
        if head.len() < id_width + size_width {
            state.torn_tail = true;
            break;
        }
        let header = (id_width + size_width) as u64;
        let available = (file_length - position - header) as usize;
        let body_len = if unknown { available } else { size };
        let torn = !unknown && body_len > available;
        let body = read_at(&mut file, position + header, body_len.min(available))?;
        if id == SEGMENT_ID {
            saw_segment = true;
            read_ebml_run(&body, &mut state);
            if torn {
                state.torn_tail = true;
            }
            break;
        }
        // Any other top-level element, the EBML header among them, is
        // skipped by its size.
        position += header + body.len() as u64;
        if torn {
            state.torn_tail = true;
            break;
        }
    }
    if !saw_segment {
        return Err("the file carries no Matroska segment".into());
    }
    Ok(MkvRecording {
        timestamp_scale: state.timestamp_scale,
        tracks: state.tracks,
        samples: state.samples,
        chapters: state.chapters,
        torn_tail: state.torn_tail,
    })
}

// ---------------------------------------------------------------------------
// Matroska: the sound parameters of a track
// ---------------------------------------------------------------------------

/// The length of a descriptor: a big endian integer whose high bit says
/// whether another length byte follows.
fn descriptor_length(bytes: &[u8]) -> R<(usize, usize)> {
    let mut length = 0usize;
    for (offset, byte) in bytes.iter().enumerate() {
        length = (length << 7) | (usize::from(*byte) & 0x7F);
        if byte & 0x80 == 0 {
            return Ok((length, offset + 1));
        }
        if offset + 1 == 4 {
            return Err("the descriptor length does not fit".into());
        }
    }
    Err("the descriptor length is truncated".into())
}

/// The sample rate and the channel count of an AAC track, read from the
/// audio specific configuration its descriptor chain carries.
///
/// The chain is an element stream descriptor holding a decoder
/// configuration descriptor, which holds the decoder specific descriptor
/// whose body is the audio specific configuration.
fn aac_sound_parameters(private: &[u8]) -> R<(u32, u16)> {
    let mut at = 0usize;
    while at + 2 <= private.len() {
        let tag = private[at];
        let (length, width) = descriptor_length(&private[at + 1..])?;
        let body_start = at + 1 + width;
        if body_start + length > private.len() {
            return Err("the audio configuration is truncated".into());
        }
        let body = &private[body_start..body_start + length];
        match tag {
            0x05 => return audio_specific_config(body),
            0x03 => {
                // The element stream descriptor carries its identifiers
                // and flags before the descriptors nested inside it.
                if body.len() < 3 {
                    return Err("the element stream descriptor is too short".into());
                }
                let flags = body[2];
                let mut skip = 3usize;
                if flags & 0x80 != 0 {
                    skip += 2;
                }
                if flags & 0x40 != 0 {
                    skip += 1;
                }
                if flags & 0x04 != 0 {
                    if body.len() < skip + 1 {
                        return Err("the element stream descriptor is too short".into());
                    }
                    skip += 1 + usize::from(body[skip]);
                }
                if body.len() < skip {
                    return Err("the element stream descriptor is too short".into());
                }
                at = body_start + skip;
            }
            0x04 => {
                // The decoder configuration descriptor carries thirteen
                // fixed bytes before the descriptors nested inside it.
                if body.len() < 13 {
                    return Err("the decoder configuration descriptor is too short".into());
                }
                at = body_start + 13;
            }
            _ => {
                // Any other descriptor is stepped past by its length.
                at = body_start + length;
            }
        }
    }
    Err("the audio configuration carries no decoder specific configuration".into())
}

/// The sample rate and the channel count of an audio specific
/// configuration: an object type, a rate index and a channel configuration
/// in its first thirteen bits.
fn audio_specific_config(body: &[u8]) -> R<(u32, u16)> {
    if body.len() < 2 {
        return Err("the audio specific configuration is too short".into());
    }
    let object_type = body[0] >> 3;
    if object_type == 31 {
        return Err(
            "the audio specific configuration is a generic configuration this module does not read"
                .into(),
        );
    }
    let frequency_index = ((u32::from(body[0] & 0x07)) << 1) | u32::from(body[1] >> 7);
    let channels = ((body[1] >> 3) & 0x0F) as u16;
    let sample_rate = match frequency_index {
        0 => 96_000,
        1 => 88_200,
        2 => 64_000,
        3 => 48_000,
        4 => 44_100,
        5 => 32_000,
        6 => 24_000,
        7 => 22_050,
        8 => 16_000,
        9 => 12_000,
        10 => 11_025,
        11 => 8_000,
        12 => 7_350,
        _ => {
            return Err(
                "the audio specific configuration declares a rate index this module does not read"
                    .into(),
            )
        }
    };
    if channels == 0 {
        return Err("the audio specific configuration declares no channel".into());
    }
    Ok((sample_rate, channels))
}

/// The sample rate and the channel count of an Opus track, read from the
/// Opus head its track carries. Opus always decodes at forty eight
/// kilohertz, whatever rate the head reports for the input.
fn opus_sound_parameters(private: &[u8]) -> R<(u32, u16)> {
    if private.len() < 10 || &private[0..8] != b"OpusHead" {
        return Err("the Opus track carries no Opus head".into());
    }
    let channels = u16::from(private[9]);
    if channels == 0 {
        return Err("the Opus head declares no channel".into());
    }
    Ok((48_000, channels))
}

/// The sample rate and the channel count of a sound track, read from the
/// configuration the track carries. A codec whose configuration this module
/// cannot read is refused rather than guessed.
fn mkv_sound_parameters(codec: &MkvCodec, private: &[u8]) -> R<(u32, u16)> {
    match codec.codec_id {
        "A_AAC" => aac_sound_parameters(private),
        "A_OPUS" => opus_sound_parameters(private),
        other => Err(format!(
            "the remuxer reads the sound parameters of an AAC or Opus track, not {other}"
        )),
    }
}

// ---------------------------------------------------------------------------
// The remuxer
// ---------------------------------------------------------------------------

/// The movie ticks one source timestamp spans on a track.
///
/// A Matroska block carries time in the timestamp units of the file; a
/// movie sample table carries time in the time units of the track. The
/// conversion is integer division: a timestamp the track's units cannot
/// express lands on the earlier tick, never on a guessed one.
fn track_ticks(timestamp: u64, timestamp_scale: u64, scale: u32) -> u128 {
    u128::from(timestamp) * u128::from(timestamp_scale) * u128::from(scale) / 1_000_000_000
}

/// Remux a Matroska recording into a finished movie without re-encoding.
///
/// The samples of the source are copied byte for byte into the
/// destination: no sample is decoded and no sample is re-encoded. The
/// destination holds only the boxes a player needs: a file type box, a
/// movie header with the full sample tables, and one media data box. The
/// destination timeline starts at the first sample of the source, because
/// a movie timeline starts at zero; the intervals between the destination
/// samples are the source timestamps exactly. The chapters of the source
/// are reported with the summary; the destination carries none, because a
/// chapter is not a box a player needs. The destination is verified against
/// the source before the summary is reported.
pub fn remux_mkv_to_mp4(source: &Path, destination: &Path) -> R<RecordingSummary> {
    let recording = read_mkv(source)?;
    let timestamp_scale = recording.timestamp_scale;
    if timestamp_scale == 0 {
        return Err("the Matroska file declares no timestamp scale".into());
    }
    if 1_000_000_000 % timestamp_scale != 0 {
        return Err("the timestamp scale of the source does not divide a second evenly".into());
    }
    let timescale = u32::try_from(1_000_000_000 / timestamp_scale)
        .map_err(|_| "the timestamp units of the source are coarser than a second".to_string())?;
    if timescale == 0 {
        return Err("the timestamp units of the source are coarser than a second".into());
    }

    // Group the blocks by the track they name, in the order they appear.
    let mut per_track: Vec<Vec<&MkvBlock>> = vec![Vec::new(); recording.tracks.len()];
    for block in &recording.samples {
        let index = recording
            .tracks
            .iter()
            .position(|track| track.track_number == block.track_number)
            .ok_or_else(|| {
                format!(
                    "a block names track {} which the file does not declare",
                    block.track_number
                )
            })?;
        per_track[index].push(block);
    }

    let mut shapes = Vec::with_capacity(recording.tracks.len());
    let mut tables = Vec::with_capacity(recording.tracks.len());
    for (index, track) in recording.tracks.iter().enumerate() {
        let codec = codec_for_id(&track.codec_id)?;
        let handler = if track.track_type == 2 { *b"soun" } else { *b"vide" };
        let spec = if handler == *b"soun" {
            let (sample_rate, channels) = mkv_sound_parameters(codec, &track.codec_private)?;
            if sample_rate > u32::from(u16::MAX) {
                return Err(format!(
                    "the sample rate {sample_rate} does not fit the sixteen-sixteen rate field of the movie header"
                ));
            }
            // The sample entry constructor takes the configuration as the
            // box it is, and the file carries the box body, so the box is
            // rebuilt around the body the track carries.
            let config = box_of(&codec.config_box, &track.codec_private);
            TrackSpec::sound(
                codec.sample_entry,
                sample_rate,
                channels,
                track.language,
                &config,
            )
        } else {
            TrackSpec::picture_with(
                codec.sample_entry,
                codec.config_box,
                track.width,
                track.height,
                timescale,
                track.language,
                &track.codec_private,
            )
        };
        let shape = shape_of(&spec, index as u32 + 1);
        let blocks = &per_track[index];
        // The ticks of every block of the track, in the time units of the
        // movie track.
        let scale = if handler == *b"soun" {
            shape.timescale
        } else {
            timescale
        };
        let ticks: Vec<u128> = blocks
            .iter()
            .map(|block| track_ticks(block.timestamp, timestamp_scale, scale))
            .collect();
        let mut sizes = Vec::with_capacity(blocks.len());
        let mut durations = Vec::with_capacity(blocks.len());
        let mut keyframes = Vec::new();
        for (sample_index, block) in blocks.iter().enumerate() {
            sizes.push(u32::try_from(block.data.len()).map_err(|_| {
                "a sample larger than 4 GiB does not fit the sample table".to_string()
            })?);
            // A simple block carries no duration: the duration of a sample
            // is the interval to the next timestamp of its track, and the
            // last sample takes the duration of the one before it.
            let duration = if sample_index + 1 < ticks.len() {
                ticks[sample_index + 1].saturating_sub(ticks[sample_index])
            } else if sample_index > 0 {
                ticks[sample_index].saturating_sub(ticks[sample_index - 1])
            } else {
                0
            };
            durations.push(u32::try_from(duration).map_err(|_| {
                "a sample interval does not fit the sample table".to_string()
            })?);
            if block.is_key {
                keyframes.push((sample_index + 1) as u32);
            }
        }
        tables.push(TrackTables {
            sizes,
            durations,
            keyframes,
            offsets: Vec::new(),
        });
        shapes.push(shape);
    }

    let ftyp = build_ftyp();
    let payload: Vec<u8> = per_track
        .iter()
        .flat_map(|blocks| blocks.iter())
        .flat_map(|block| block.data.iter().copied())
        .collect();
    let total = payload.len() as u64;
    // A payload that does not fit the thirty-two bit size field of a media
    // data box takes the extended form, whose header is sixteen bytes.
    let mdat_header: u64 = if total + 16 > u64::from(u32::MAX) { 16 } else { 8 };

    // The chunk offsets name where each track's samples sit, so the movie
    // header has to be built twice: once to learn its length with the
    // narrow and the wide offset forms, and once with the offsets in it.
    // The forms differ in width per track, so the choice is made from the
    // end of the file and both builds of the chosen form are the same size.
    let zero_offsets = vec![0u64; shapes.len()];
    let probe_narrow = build_moov(&shapes, Some(&tables), &zero_offsets, false);
    let probe_wide = build_moov(&shapes, Some(&tables), &zero_offsets, true);
    let last_end =
        ftyp.len() as u64 + probe_narrow.len() as u64 + mdat_header + total;
    let (use_co64, moov_len) = if last_end > u64::from(u32::MAX) {
        (true, probe_wide.len())
    } else {
        (false, probe_narrow.len())
    };
    let mut offsets = Vec::with_capacity(shapes.len());
    let mut cursor = ftyp.len() + moov_len + mdat_header as usize;
    for found in &tables {
        offsets.push(cursor as u64);
        let track_bytes: u64 = found.sizes.iter().map(|size| u64::from(*size)).sum();
        cursor += track_bytes as usize;
    }
    let moov = build_moov(&shapes, Some(&tables), &offsets, use_co64);
    debug_assert_eq!(moov.len(), moov_len, "the movie header changed size");

    let mut file =
        File::create(destination).map_err(|e| format!("{}: {e}", destination.display()))?;
    let mut header = Vec::with_capacity(ftyp.len() + moov.len());
    header.extend_from_slice(&ftyp);
    header.extend_from_slice(&moov);
    write_durable(&mut file, &header)?;

    let mut mdat = Vec::with_capacity(mdat_header as usize + payload.len());
    if mdat_header == 16 {
        mdat.extend_from_slice(&1u32.to_be_bytes());
        mdat.extend_from_slice(b"mdat");
        mdat.extend_from_slice(&(total + 16).to_be_bytes());
    } else {
        mdat.extend_from_slice(&((total + 8) as u32).to_be_bytes());
        mdat.extend_from_slice(b"mdat");
    }
    mdat.extend_from_slice(&payload);
    write_durable(&mut file, &mdat)?;
    drop(file);

    verify_remux(source, destination)?;

    Ok(RecordingSummary {
        segments: vec![SegmentInfo {
            path: destination.to_path_buf(),
            bytes: (header.len() + mdat.len()) as u64,
            samples: per_track.iter().map(|blocks| blocks.len()).sum(),
        }],
        chapters: recording.chapters,
    })
}

/// Verify a remuxed movie against its Matroska source.
///
/// The verification reads both files and proves four things: the
/// destination holds only the boxes a player needs — a file type box, a
/// movie header and one media data box, and nothing else; every sample of
/// every track is present with its bytes exactly as the source carries
/// them; every sample starts at the tick the source timestamp implies, on
/// a timeline that starts at the first sample of the source; and every
/// sample duration is the interval the source timestamps imply.
pub fn verify_remux(source: &Path, destination: &Path) -> R<()> {
    let recording = read_mkv(source)?;
    let bytes = read(destination).map_err(|e| format!("{}: {e}", destination.display()))?;
    let recovered = recover_recording(destination)?;

    // The destination holds only the boxes a player needs.
    let seen: Vec<[u8; 4]> = spans_of(&bytes).into_iter().map(|span| span.fourcc).collect();
    if seen != [*b"ftyp", *b"moov", *b"mdat"] {
        return Err(format!(
            "the destination holds {} boxes; a remuxed movie holds one file type box, one movie header and one media data box",
            seen.len()
        ));
    }

    if recovered.tracks.len() != recording.tracks.len() {
        return Err(format!(
            "the destination describes {} tracks but the source declares {}",
            recovered.tracks.len(),
            recording.tracks.len()
        ));
    }

    for (index, track) in recording.tracks.iter().enumerate() {
        let recovered_track = &recovered.tracks[index];
        let codec = codec_for_id(&track.codec_id)?;
        let handler = if track.track_type == 2 { *b"soun" } else { *b"vide" };
        if recovered_track.handler != handler || recovered_track.codec != codec.sample_entry {
            return Err(format!(
                "track {} of the destination is not the {} track of the source",
                track.track_number,
                String::from_utf8_lossy(&track.codec_id)
            ));
        }
        let scale = recovered_track.timescale;
        if scale == 0 {
            return Err("a track of the destination declares no time units".into());
        }
        let blocks: Vec<&MkvBlock> = recording
            .samples
            .iter()
            .filter(|block| block.track_number == track.track_number)
            .collect();
        if recovered_track.samples.len() != blocks.len() {
            return Err(format!(
                "track {} holds {} samples in the destination but {} in the source",
                track.track_number,
                recovered_track.samples.len(),
                blocks.len()
            ));
        }
        let ticks: Vec<u128> = blocks
            .iter()
            .map(|block| track_ticks(block.timestamp, recording.timestamp_scale, scale))
            .collect();
        for (sample_index, block) in blocks.iter().enumerate() {
            let sample = &recovered_track.samples[sample_index];
            if sample.data != block.data {
                return Err(format!(
                    "the bytes of sample {} on track {} differ from the source",
                    sample_index + 1,
                    track.track_number
                ));
            }
            let expected_start = ticks[sample_index].saturating_sub(ticks[0]);
            if u128::from(sample.timestamp) != expected_start {
                return Err(format!(
                    "the timestamp of sample {} on track {} differs from the source",
                    sample_index + 1,
                    track.track_number
                ));
            }
            if sample.is_key != block.is_key {
                return Err(format!(
                    "the keyframe flag of sample {} on track {} differs from the source",
                    sample_index + 1,
                    track.track_number
                ));
            }
            let expected_duration = if sample_index + 1 < ticks.len() {
                ticks[sample_index + 1].saturating_sub(ticks[sample_index])
            } else if sample_index > 0 {
                ticks[sample_index].saturating_sub(ticks[sample_index - 1])
            } else {
                0
            };
            if u128::from(sample.duration) != expected_duration {
                return Err(format!(
                    "the duration of sample {} on track {} differs from the source",
                    sample_index + 1,
                    track.track_number
                ));
            }
        }
    }
    Ok(())
}