//! A recording that survives an interrupted write, and the recovery that turns
//! whatever survived into a file a player can use.
//!
//! The recorder writes an ordinary fragmented MP4. It puts a file type box and
//! a movie header at the front, declaring the tracks but no samples, then
//! appends one movie fragment and one media data box per durable boundary.
//! A fragment is built in memory, written in a single call and synchronized,
//! so at any moment the file on disk ends either at a fragment boundary or
//! part-way through one fragment. Nothing is ever rewritten in place, so a
//! recording that loses power part-way through a fragment still holds every
//! earlier fragment intact.
//!
//! Recovery reads such a file back, keeps the fragments that are whole, keeps
//! the leading whole samples of a fragment whose media data was cut short,
//! drops the torn tail, and writes a faststart file: the same tracks and
//! samples with a movie header that describes them, placed before the media
//! data so a player can start without reading the whole file. The recovered
//! header carries playback metadata only, and the file is replaced by an
//! atomic rename so a second interruption cannot leave a half-written result.
//!
//! Everything here is owned Rust. No outside program is started, and no byte
//! of the file depends on one.

use std::fs::File;
use std::io::{ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::media_pipeline::metadata;

/// Size of the buffer used to copy surviving samples from one file to the
/// other. Samples are contiguous in the recording, so this is a streaming
/// copy and never holds a whole track in memory.
const COPY_CHUNK: usize = 64 * 1024;

/// The field of a sample flag that says a sample is not a sync sample.
///
/// ISO/IEC 14496-12 orders the sample flag fields most significant first:
/// depends-on, leading-known, non-sync, depended-on, redundancy, padding. The
/// non-sync field is the third and is two bits wide, so it occupies bits 27
/// and 26. A recording sets it for every sample a decoder cannot start from
/// and leaves it clear for the others.
const NOT_A_SYNC_SAMPLE: u32 = 0x0C00_0000;

/// One track a recording carries.
///
/// The recorder writes a track into the movie header once, before the first
/// fragment, and never changes it afterwards. A crash therefore cannot leave
/// a track half described: either the header is on disk and whole, or the
/// recording holds no fragments at all.
pub struct Track {
    /// A playback label for this track.
    pub name: String,
    /// `vide` for a picture track, `soun` for a sound track.
    pub handler: [u8; 4],
    /// The sample entry fourcc, such as `avc1`, `mp4a` or `ac-3`.
    pub codec: [u8; 4],
    /// Media time units per second.
    pub timescale: u32,
    /// Decode ticks before presentation, including retained audio priming.
    pub media_start: u64,
    pub start_delay_ms: u64,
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

impl Track {
    /// A picture track carrying H.264 described by an `avcC` record.
    pub fn picture(
        width: u32,
        height: u32,
        timescale: u32,
        language: [u8; 3],
        avc_config: &[u8],
    ) -> Track {
        Self::picture_with_codec(
            *b"avc1", *b"avcC", width, height, timescale, language, avc_config,
        )
    }

    /// A picture track carrying any ISO BMFF visual sample entry fourcc
    /// (`avc1`, `hvc1`, `av01`, etc.) and its configuration box (`avcC`, `hvcC`, `av1C`).
    pub fn picture_with_codec(
        codec: [u8; 4],
        config_box: [u8; 4],
        width: u32,
        height: u32,
        timescale: u32,
        language: [u8; 3],
        config: &[u8],
    ) -> Track {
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
        if !config.is_empty() {
            entry.extend_from_slice(&box_of(&config_box, config));
        }
        Track {
            name: "Picture".into(),
            handler: *b"vide",
            codec,
            timescale,
            media_start: 0,
            start_delay_ms: 0,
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
    ) -> Track {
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
        Track {
            name: "Sound".into(),
            handler: *b"soun",
            codec,
            timescale: sample_rate,
            media_start: 0,
            start_delay_ms: 0,
            width: 0,
            height: 0,
            language,
            sample_entry: entry,
        }
    }
}

/// One sample offered to the recorder.
pub struct Sample<'a> {
    /// The payload bytes of the sample.
    pub data: &'a [u8],
    /// How long the sample lasts, in media time units of its track.
    pub duration: u32,
    /// Whether a decoder can start from this sample alone.
    pub is_key: bool,
    /// How long after its decode time the sample is presented, in media time
    /// units. Zero for a sample that is presented when it is decoded.
    pub composition_offset: u32,
}

/// What one track of a recording holds.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TrackSummary {
    /// Samples that survived.
    pub samples: usize,
    /// Of those, the ones a decoder can start from.
    pub keyframes: usize,
    /// Total playing time in milliseconds.
    pub duration_ms: u64,
}

/// What a recording holds, as a recovery or an inspection found it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Summary {
    /// One entry per track, in the order the tracks appear in the file.
    pub tracks: Vec<TrackSummary>,
    /// How many fragments the file held. A recording in progress holds one
    /// fragment per durable boundary; a finished file holds none.
    pub fragments: usize,
    /// Trailing bytes of the file that recovery did not carry forward. Zero
    /// when every byte of the recording survived.
    pub dropped_bytes: u64,
    /// How many bytes the file held before recovery. Paired with
    /// `dropped_bytes` this says how much of the recording was torn.
    pub file_bytes: u64,
}

/// A recording in progress.
///
/// Samples are held in memory until `flush_fragment` is called, so the
/// caller chooses where the durable boundaries fall. Recording a screen
/// capture or a disc rip means flushing at each group of pictures, which
/// keeps both the memory in use and the amount of a recording that can be
/// lost to one interruption at one group.
pub struct Recorder {
    path: PathBuf,
    file: File,
    tracks: Vec<TrackState>,
    /// Payload bytes offered since the last fragment was written.
    payload: Vec<u8>,
    sequence: u32,
}

struct TrackState {
    shape: TrackShape,
    /// Media time units consumed by the samples already made durable.
    decoded: u64,
    pending: Vec<PendingSample>,
}

struct PendingSample {
    /// Where the payload bytes sit in `Recorder::payload`.
    start: usize,
    size: u32,
    duration: u32,
    is_key: bool,
    composition_offset: u32,
}

/// What the movie header says about one track, in the shape both the writer
/// and the recovery pass need.
#[derive(Clone)]
struct TrackShape {
    name: String,
    handler: [u8; 4],
    codec: [u8; 4],
    timescale: u32,
    media_start: u64,
    start_delay_ms: u64,
    width: u32,
    height: u32,
    language: [u8; 3],
    track_id: u32,
    flags: u32,
    /// The sample entry body, configuration boxes included.
    entry: Vec<u8>,
}

/// The sample tables of one track, in decode order.
#[derive(Clone)]
struct TrackTables {
    sizes: Vec<u32>,
    durations: Vec<u32>,
    /// One-based sample numbers a decoder can start from.
    keyframes: Vec<u32>,
    composition: Vec<u32>,
    /// Where each sample sits in the file it was read from.
    offsets: Vec<u64>,
}

impl TrackTables {
    fn empty() -> TrackTables {
        TrackTables {
            sizes: Vec::new(),
            durations: Vec::new(),
            keyframes: Vec::new(),
            composition: Vec::new(),
            offsets: Vec::new(),
        }
    }
}

impl Recorder {
    /// Start a recording at `path`, replacing whatever is already there.
    ///
    /// The file type box and the movie header are written and synchronized
    /// before the first sample is offered, so a recording that never reaches
    /// a fragment still leaves a file whose header a player can read.
    pub fn create(path: &Path, tracks: &[Track]) -> Result<Recorder, String> {
        let states = Self::validate_tracks(tracks)?;
        let file = File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::finish_create(path, file, states)
    }

    /// Start a new crash-safe recording backed by an already opened file handle.
    pub fn create_with_file(path: &Path, file: File, tracks: &[Track]) -> Result<Self, String> {
        let states = Self::validate_tracks(tracks)?;
        Self::finish_create(path, file, states)
    }

    fn validate_tracks(tracks: &[Track]) -> Result<Vec<TrackState>, String> {
        if tracks.is_empty() {
            return Err("a recording needs at least one track".into());
        }
        let mut states = Vec::with_capacity(tracks.len());
        for (index, track) in tracks.iter().enumerate() {
            if track.timescale == 0 {
                return Err(format!("track {index} declares a zero timescale"));
            }
            if track.sample_entry.is_empty() {
                return Err(format!("track {index} carries no sample entry"));
            }
            states.push(TrackState {
                shape: shape_of(
                    track,
                    index as u32 + 1,
                    !tracks[..index]
                        .iter()
                        .any(|prior| prior.handler == *b"soun"),
                ),
                decoded: 0,
                pending: Vec::new(),
            });
        }
        Ok(states)
    }

    fn finish_create(path: &Path, file: File, states: Vec<TrackState>) -> Result<Self, String> {
        let mut recorder = Recorder {
            path: path.to_path_buf(),
            file,
            tracks: states,
            payload: Vec::new(),
            sequence: 1,
        };
        let mut header = build_ftyp();
        header.extend_from_slice(&build_moov(&recorder.tracks, None, &[], false));
        write_durable(&mut recorder.file, &header)?;
        Ok(recorder)
    }

    /// How many tracks the recording carries.
    pub fn track_count(&self) -> usize {
        self.tracks.len()
    }

    /// How many samples of one track are waiting for the next fragment.
    pub fn pending_samples(&self, track: usize) -> usize {
        self.tracks
            .get(track)
            .map_or(0, |state| state.pending.len())
    }

    /// How many payload bytes are waiting for the next fragment.
    ///
    /// A caller that wants to bound memory flushes before this grows past the
    /// point it is willing to hold.
    pub fn pending_bytes(&self) -> usize {
        self.payload.len()
    }

    /// Offer one sample to a track.
    ///
    /// The bytes are copied into the recorder and the sample is not durable
    /// until `flush_fragment` is called.
    pub fn add_sample(&mut self, track: usize, sample: &Sample) -> Result<(), String> {
        let state = self
            .tracks
            .get_mut(track)
            .ok_or_else(|| format!("the recording has no track {track}"))?;
        let size = u32::try_from(sample.data.len())
            .map_err(|_| "a sample larger than 4 GiB does not fit the sample table".to_string())?;
        if sample.composition_offset > i32::MAX as u32 {
            return Err("the composition offset does not fit the sample table".into());
        }
        let start = self.payload.len();
        self.payload.extend_from_slice(sample.data);
        state.pending.push(PendingSample {
            start,
            size,
            duration: sample.duration,
            is_key: sample.is_key,
            composition_offset: sample.composition_offset,
        });
        Ok(())
    }

    /// Make the samples offered so far durable as one fragment.
    ///
    /// This is the durable boundary. The fragment is written in one call and
    /// then synchronized, so an interruption either leaves the whole fragment
    /// or leaves the file exactly as it was before the call. A recording with
    /// no samples waiting writes nothing and consumes no sequence number.
    pub fn flush_fragment(&mut self) -> Result<(), String> {
        if self.tracks.iter().all(|state| state.pending.is_empty()) {
            return Ok(());
        }
        let count = self.tracks.len();
        // The size of the fragment header has to be known before the samples
        // can be placed. Building the header twice is cheap and keeps the
        // offset exact; the offset field is a fixed width, so the second build
        // is the same size as the first.
        let probe = build_moof(&self.tracks, self.sequence, &vec![0u64; count]);
        let header_length = probe.len() as u64;

        let total: u64 = self
            .tracks
            .iter()
            .flat_map(|state| state.pending.iter())
            .map(|sample| u64::from(sample.size))
            .sum();
        // A payload that does not fit the thirty-two bit size field of a media
        // data box takes the extended form, whose header is sixteen bytes.
        let mdat_header_len: u64 = if total + 16 > u64::from(u32::MAX) {
            16
        } else {
            8
        };

        let mut payload = Vec::new();
        let mut offsets = vec![0u64; count];
        let mut consumed = vec![0u64; count];
        for (index, state) in self.tracks.iter().enumerate() {
            // The position of a track's first sample is measured from the
            // start of the fragment, so it stays inside the thirty-two bits of
            // the run header however far into the recording the fragment sits.
            offsets[index] = header_length + mdat_header_len + payload.len() as u64;
            for sample in &state.pending {
                let from = sample.start;
                payload.extend_from_slice(&self.payload[from..from + sample.size as usize]);
                consumed[index] += u64::from(sample.duration);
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

        for (index, state) in self.tracks.iter_mut().enumerate() {
            state.decoded += consumed[index];
            state.pending.clear();
        }
        self.payload.clear();
        self.sequence = self.sequence.wrapping_add(1);
        Ok(())
    }

    /// Flush what is waiting, then replace the recording with a finished
    /// faststart file and report what it holds.
    pub fn finish(mut self) -> Result<Summary, String> {
        self.flush_fragment()?;
        let path = self.path.clone();
        drop(self.file);
        recover(&path)
    }

    /// Flush what is waiting and keep the fragmented MP4 (`ftyp` + `moov` +
    /// `moof`/`mdat` sequence) on disk without collapsing fragments.
    pub fn finish_fragmented(mut self) -> Result<Summary, String> {
        self.flush_fragment()?;
        let path = self.path.clone();
        drop(self.file);
        inspect(&path)
    }
}

fn shape_of(track: &Track, track_id: u32, first_sound: bool) -> TrackShape {
    TrackShape {
        name: track.name.clone(),
        handler: track.handler,
        codec: track.codec,
        timescale: track.timescale,
        media_start: track.media_start,
        start_delay_ms: track.start_delay_ms,
        width: track.width,
        height: track.height,
        language: track.language,
        track_id,
        flags: if track.handler == *b"soun" && !first_sound {
            0x000002
        } else {
            0x000003
        },
        entry: track.sample_entry.clone(),
    }
}

/// Write a whole run of boxes and make it durable.
fn write_durable(file: &mut File, bytes: &[u8]) -> Result<(), String> {
    file.write_all(bytes)
        .map_err(|e| format!("the write failed: {e}"))?;
    file.sync_data()
        .map_err(|e| format!("the synchronize failed: {e}"))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Writing boxes
// ---------------------------------------------------------------------------

fn box_of(fourcc: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let total = (8 + body.len()) as u32;
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(&total.to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(body);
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
/// fragments, so a player can read a recording while it is still being made.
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
///
/// Bibliographic codes are normalized to the terminologic codes the movie
/// header calls for, which is what the rest of this product does too.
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

/// The movie header of a recording in progress, or of a recovered file.
///
/// With no tables the header declares the tracks and no samples, which is
/// what a fragment needs: the fragments carry the samples themselves. With
/// tables the header describes a finished recording.
fn build_moov(
    tracks: &[TrackState],
    tables: Option<&[TrackTables]>,
    chunk_offsets: &[u64],
    use_co64: bool,
) -> Vec<u8> {
    let shapes: Vec<&TrackShape> = tracks.iter().map(|state| &state.shape).collect();
    build_moov_of_shapes(&shapes, tables, chunk_offsets, use_co64)
}

fn build_moov_of_shapes(
    shapes: &[&TrackShape],
    tables: Option<&[TrackTables]>,
    chunk_offsets: &[u64],
    use_co64: bool,
) -> Vec<u8> {
    let mut durations_ms = Vec::with_capacity(shapes.len());
    for (index, _) in shapes.iter().enumerate() {
        durations_ms.push(match tables {
            Some(found) => duration_ms(&found[index], shapes[index]),
            None => 0,
        });
    }
    let movie_ms = durations_ms.iter().copied().max().unwrap_or(0);

    let mut body = Vec::new();
    let mut mvhd = Vec::with_capacity(96);
    mvhd.extend_from_slice(&0u32.to_be_bytes());
    mvhd.extend_from_slice(&0u32.to_be_bytes());
    mvhd.extend_from_slice(&1000u32.to_be_bytes());
    mvhd.extend_from_slice(&movie_ms.to_be_bytes());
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
    // track without a sample table to look it up in. A recovered file is not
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
fn duration_ms(tables: &TrackTables, shape: &TrackShape) -> u32 {
    let media: u64 = tables.durations.iter().map(|d| u64::from(*d)).sum();
    let media = media.saturating_sub(shape.media_start);
    let scale = u64::from(shape.timescale.max(1));
    let presented = (media.saturating_mul(1000) + scale / 2) / scale;
    presented
        .saturating_add(shape.start_delay_ms)
        .min(u64::from(u32::MAX)) as u32
}

fn build_trak(
    shape: &TrackShape,
    duration_ms: u32,
    tables: Option<&TrackTables>,
    chunk_offset: u64,
    use_co64: bool,
) -> Vec<u8> {
    let mut tkhd = Vec::with_capacity(82);
    tkhd.extend_from_slice(&0u32.to_be_bytes());
    tkhd.extend_from_slice(&0u32.to_be_bytes());
    tkhd.extend_from_slice(&shape.track_id.to_be_bytes());
    tkhd.extend_from_slice(&0u32.to_be_bytes());
    tkhd.extend_from_slice(&duration_ms.to_be_bytes());
    tkhd.extend_from_slice(&[0u8; 8]);
    tkhd.extend_from_slice(&0u16.to_be_bytes());
    tkhd.extend_from_slice(
        &if shape.handler == *b"soun" {
            1u16
        } else {
            0u16
        }
        .to_be_bytes(),
    );
    tkhd.extend_from_slice(
        &if shape.handler == *b"soun" {
            0x0100u16
        } else {
            0u16
        }
        .to_be_bytes(),
    );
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

    let mut hdlr = Vec::with_capacity(21 + shape.name.len());
    hdlr.extend_from_slice(&0u32.to_be_bytes());
    hdlr.extend_from_slice(&shape.handler);
    hdlr.extend_from_slice(&[0u8; 12]);
    hdlr.extend_from_slice(shape.name.as_bytes());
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
        if shape.media_start > 0
            || (shape.start_delay_ms > 0 && presentation_delay(shape, tables).is_none())
        {
            let mut edit = Vec::new();
            edit.extend_from_slice(&(1 + u32::from(shape.start_delay_ms > 0)).to_be_bytes());
            if shape.start_delay_ms > 0 {
                edit.extend_from_slice(&shape.start_delay_ms.to_be_bytes());
                edit.extend_from_slice(&(-1i64).to_be_bytes());
                edit.extend_from_slice(&0x0001_0000u32.to_be_bytes());
            }
            edit.extend_from_slice(
                &u64::from(duration_ms)
                    .saturating_sub(shape.start_delay_ms)
                    .to_be_bytes(),
            );
            edit.extend_from_slice(&shape.media_start.to_be_bytes());
            edit.extend_from_slice(&0x0001_0000u32.to_be_bytes());
            body.extend_from_slice(&box_of(b"edts", &full_box(b"elst", 1, 0, &edit)));
        }
        body.extend_from_slice(&mdia);
        body
    })
}

/// The fragmented header retains the edit so recovery can rebuild the
/// presentation timestamps once the complete sample tables are available.
fn presentation_delay(shape: &TrackShape, tables: Option<&TrackTables>) -> Option<u32> {
    if shape.handler != *b"vide" || shape.media_start != 0 {
        return None;
    }
    let ticks = shape
        .start_delay_ms
        .checked_mul(u64::from(shape.timescale))?;
    if ticks % 1000 != 0 {
        return None;
    }
    let delay = u32::try_from(ticks / 1000).ok()?;
    tables?
        .composition
        .iter()
        .copied()
        .max()
        .unwrap_or(0)
        .checked_add(delay)?;
    Some(delay)
}

fn build_stbl(
    shape: &TrackShape,
    tables: Option<&TrackTables>,
    chunk_offset: u64,
    use_co64: bool,
) -> Vec<u8> {
    let count = tables.map_or(0, |found| found.sizes.len());

    // The sample entry is a box of its own, so it carries its size and format
    // in front of the body the track description holds.
    let entry = box_of(&shape.codec, &shape.entry);
    let mut stsd = Vec::with_capacity(4 + entry.len());
    stsd.extend_from_slice(&1u32.to_be_bytes());
    stsd.extend_from_slice(&entry);
    let stsd = full_box(b"stsd", 0, 0, &stsd);

    // Sample to time: consecutive samples that share a length are one entry.
    // The entry count is written even when no entry exists, because every
    // sample table box carries one.
    let mut stts = Vec::new();
    let mut entries = Vec::new();
    if let Some(found) = tables {
        let mut at = 0;
        while at < found.durations.len() {
            let mut end = at + 1;
            while end < found.durations.len() && found.durations[end] == found.durations[at] {
                end += 1;
            }
            entries.extend_from_slice(&((end - at) as u32).to_be_bytes());
            entries.extend_from_slice(&found.durations[at].to_be_bytes());
            at = end;
        }
    }
    stts.extend_from_slice(&((entries.len() / 8) as u32).to_be_bytes());
    stts.extend_from_slice(&entries);
    let stts = full_box(b"stts", 0, 0, &stts);

    // Composition offsets, present only when a sample is not presented at the
    // time it is decoded.
    let mut ctts = Vec::new();
    let mut have_ctts = false;
    if let Some(found) = tables {
        let delay = presentation_delay(shape, tables).unwrap_or(0);
        if delay != 0 || found.composition.iter().any(|offset| *offset != 0) {
            let mut entries = Vec::new();
            let mut at = 0;
            while at < found.composition.len() {
                let mut end = at + 1;
                while end < found.composition.len()
                    && found.composition[end] == found.composition[at]
                {
                    end += 1;
                }
                entries.extend_from_slice(&((end - at) as u32).to_be_bytes());
                entries.extend_from_slice(&(found.composition[at] + delay).to_be_bytes());
                at = end;
            }
            ctts.extend_from_slice(&((entries.len() / 8) as u32).to_be_bytes());
            ctts.extend_from_slice(&entries);
            have_ctts = true;
        }
    }
    let ctts = full_box(b"ctts", 0, 0, &ctts);

    // Sync samples. Video tracks carry an explicit sync-sample table so
    // all-intra mezzanine streams (e.g. AVC-Intra) still advertise every IDR;
    // audio tracks where every sample is independent omit the box.
    let mut stss = Vec::new();
    let mut have_stss = false;
    if let Some(found) = tables {
        if !found.keyframes.is_empty()
            && (shape.handler == *b"vide" || found.keyframes.len() != found.sizes.len())
        {
            stss.extend_from_slice(&(found.keyframes.len() as u32).to_be_bytes());
            for sample in &found.keyframes {
                stss.extend_from_slice(&sample.to_be_bytes());
            }
            have_stss = true;
        }
    }
    let stss = full_box(b"stss", 0, 0, &stss);

    // One chunk holds every sample of the track. The entry count is written
    // even when no sample exists, because every sample table box carries one.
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
    if have_ctts {
        body.extend_from_slice(&ctts);
    }
    if have_stss {
        body.extend_from_slice(&stss);
    }
    body.extend_from_slice(&stsc);
    body.extend_from_slice(&stsz);
    body.extend_from_slice(&offset_box);
    box_of(b"stbl", &body)
}

/// The movie fragment and media data boxes for one durable boundary.
///
/// `data_offsets` gives, for every track, the position of the fragment's
/// first sample of that track measured from the start of the fragment, so the
/// value stays inside the thirty-two bits of the run header however far into
/// the recording the fragment sits. Tracks that hold no sample are skipped.
fn build_moof(tracks: &[TrackState], sequence: u32, data_offsets: &[u64]) -> Vec<u8> {
    let mut body = full_box(b"mfhd", 0, 0, &sequence.to_be_bytes());
    for (index, state) in tracks.iter().enumerate() {
        if state.pending.is_empty() {
            continue;
        }
        let offset = data_offsets.get(index).copied().unwrap_or(0);
        // No default fields: every sample of the fragment is described by the
        // run header, so the track header carries only the track it belongs to.
        // `0x020000` is ISO/IEC 14496-12 `default-base-is-moof` (`iso6`), so
        // every track's `trun.data_offset` is measured from the start of this
        // `moof` box rather than chaining after the previous track's run.
        let tfhd = full_box(b"tfhd", 0, 0x020000, &state.shape.track_id.to_be_bytes());
        let tfdt = full_box(b"tfdt", 1, 0, &state.decoded.to_be_bytes());

        // Every sample of the fragment is described here: how long it lasts,
        // how big it is, whether a decoder can start from it, and how far
        // behind its decode time it is presented.
        let mut trun = Vec::with_capacity(8 + state.pending.len() * 16);
        trun.extend_from_slice(&(state.pending.len() as u32).to_be_bytes());
        trun.extend_from_slice(&(offset as i32).to_be_bytes());
        for sample in &state.pending {
            trun.extend_from_slice(&sample.duration.to_be_bytes());
            trun.extend_from_slice(&sample.size.to_be_bytes());
            trun.extend_from_slice(
                &if sample.is_key { 0 } else { NOT_A_SYNC_SAMPLE }.to_be_bytes(),
            );
            trun.extend_from_slice(&(sample.composition_offset as i32).to_be_bytes());
        }
        let trun = full_box(b"trun", 0, 0x0000_0F01, &trun);

        let mut traf = Vec::new();
        traf.extend_from_slice(&tfhd);
        traf.extend_from_slice(&tfdt);
        traf.extend_from_slice(&trun);
        body.extend_from_slice(&box_of(b"traf", &traf));
    }
    box_of(b"moof", &body)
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

    fn u8(&mut self) -> Result<u8, String> {
        let byte = *self.bytes.get(self.at).ok_or("the box ended early")?;
        self.at += 1;
        Ok(byte)
    }

    fn u16(&mut self) -> Result<u16, String> {
        let pair: [u8; 2] = self
            .take(2)?
            .try_into()
            .map_err(|_| "the box ended early")?;
        Ok(u16::from_be_bytes(pair))
    }

    fn u32(&mut self) -> Result<u32, String> {
        let quad: [u8; 4] = self
            .take(4)?
            .try_into()
            .map_err(|_| "the box ended early")?;
        Ok(u32::from_be_bytes(quad))
    }

    fn i32(&mut self) -> Result<i32, String> {
        Ok(self.u32()? as i32)
    }

    fn u64(&mut self) -> Result<u64, String> {
        let octet: [u8; 8] = self
            .take(8)?
            .try_into()
            .map_err(|_| "the box ended early")?;
        Ok(u64::from_be_bytes(octet))
    }

    fn take(&mut self, count: usize) -> Result<&'a [u8], String> {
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
fn read_at(file: &mut File, offset: u64, len: usize) -> Result<Vec<u8>, String> {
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

/// One fragment as it was found in a recording.
struct FoundMoof {
    start: u64,
    tracks: Vec<FoundTraf>,
}

struct FoundTraf {
    track_id: u32,
    samples: Vec<FoundSample>,
    /// Where the first sample of this track sits, measured from the start of
    /// the fragment, when the fragment says so.
    data_offset: Option<i64>,
}

struct FoundSample {
    duration: u32,
    size: u32,
    is_key: bool,
    composition_offset: u32,
}

/// Everything a recovery needs, gathered from a recording.
struct Collected {
    file_length: u64,
    ftyp: Vec<u8>,
    shapes: Vec<TrackShape>,
    tables: Vec<TrackTables>,
    fragments: usize,
    dropped_bytes: u64,
}

/// Read a recording and report what it holds, without changing it.
pub fn inspect(path: &Path) -> Result<Summary, String> {
    let collected = collect(path)?;
    Ok(summarize(&collected))
}

/// Recover a recording in place and report what the recovered file holds.
///
/// Fragments that are whole are kept, the leading whole samples of a fragment
/// whose media data was cut short are kept, and the torn tail is dropped. The
/// result is written to a temporary file beside the recording, synchronized,
/// and moved over the original, so a second interruption leaves either the
/// recording as it was or the recovered file, never a mixture.
///
/// A recording that holds no fragment is left exactly as it is: a finished
/// file is already in the layout a player wants, and a file whose movie header
/// never completed holds nothing to recover.
pub fn recover(path: &Path) -> Result<Summary, String> {
    let collected = collect(path)?;
    if collected.fragments == 0 {
        return Ok(summarize(&collected));
    }
    let temporary = temporary_path(path);
    let result = remux(path, &temporary, &collected);
    match result {
        Ok(summary) => Ok(summary),
        Err(e) => {
            let _ = std::fs::remove_file(&temporary);
            Err(e)
        }
    }
}

/// The product entry for crash recovery: finish the hybrid recordings a
/// crash left behind and report what each one holds.
///
/// The path names either one recording or a directory of them. A directory is
/// scanned one level deep: every regular file directly inside it is inspected,
/// and the files that carry a movie header - the ones this writer produced -
/// are recovered in place. A file that belongs to another writer, or that
/// holds no movie header, is left alone; in a directory scan it is not
/// reported, and named directly it fails the call, because a named file is a
/// request about that file. A recording that already holds no fragment is
/// reported as not recovered: `recover` leaves it exactly as it is.
pub fn operation(input: &Value) -> Result<Value, String> {
    operation_with_reconciler(
        input,
        |_| false,
        |path| {
            let after = inspect(path)?;
            let verified =
                after.fragments == 0 && after.tracks.iter().any(|track| track.samples > 0);
            Ok((verified, false))
        },
    )
}

pub fn operation_with_reconciler(
    input: &Value,
    is_active: impl Fn(&Path) -> bool,
    reconcile: impl Fn(&Path) -> Result<(bool, bool), String>,
) -> Result<Value, String> {
    let map = input
        .as_object()
        .ok_or_else(|| "crash_safe_recover: expected a JSON object".to_owned())?;
    for key in map.keys() {
        if key != "path" {
            return Err(format!("crash_safe_recover: unknown field {key:?}"));
        }
    }
    let requested = match map.get("path") {
        None | Some(Value::Null) => {
            return Err("crash_safe_recover requires a path".to_owned());
        }
        Some(Value::String(path)) => {
            let trimmed = path.trim();
            if trimmed.is_empty() {
                return Err("crash_safe_recover requires a path".to_owned());
            }
            trimmed
        }
        Some(_) => {
            return Err("crash_safe_recover: path must be text".to_owned());
        }
    };
    let path = Path::new(requested);
    let metadata = std::fs::metadata(path)
        .map_err(|e| format!("crash_safe_recover: {}: {e}", path.display()))?;
    let candidates = if metadata.is_dir() {
        let mut files: Vec<PathBuf> = std::fs::read_dir(path)
            .map_err(|e| format!("crash_safe_recover: {}: {e}", path.display()))?
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|candidate| candidate.is_file())
            .collect();
        files.sort();
        files
    } else {
        vec![path.to_path_buf()]
    };
    let single = candidates.len() == 1;
    let mut reports = Vec::new();
    let mut recovered = 0usize;
    for candidate in candidates {
        let found = match inspect(&candidate) {
            Ok(summary) if !summary.tracks.is_empty() => summary,
            Ok(_) => {
                if single {
                    return Err(format!(
                        "crash_safe_recover: {} holds no movie header to recover",
                        candidate.display()
                    ));
                }
                continue;
            }
            Err(e) => {
                if single {
                    return Err(format!("crash_safe_recover: {e}"));
                }
                continue;
            }
        };
        // The receipt reports the recording as recovery found it - the
        // fragments it held, its size before recovery, and the torn tail
        // recovery dropped - together with what the recovered file holds now.
        let fragments = found.fragments;
        let dropped = found.dropped_bytes;
        let file_bytes = found.file_bytes;
        let had_samples = found.tracks.iter().any(|track| track.samples > 0);
        if fragments > 0 && is_active(&candidate) {
            if single {
                return Err(format!(
                    "crash_safe_recover: {}: recording is still active",
                    candidate.display()
                ));
            }
            continue;
        }
        let (summary, did_recover, verified, journal_cleared) = if fragments > 0 && had_samples {
            let summary = recover(&candidate).map_err(|e| format!("crash_safe_recover: {e}"))?;
            let (verified, journal_cleared) =
                reconcile(&candidate).map_err(|e| format!("crash_safe_recover: {e}"))?;
            if verified {
                recovered += 1;
            }
            (summary, verified, verified, journal_cleared)
        } else {
            (found, false, false, false)
        };
        reports.push(json!({
            "path": candidate.to_string_lossy(),
            "recovered": did_recover,
            "verified": verified,
            "journal_cleared": journal_cleared,
            "fragments": fragments,
            "dropped_bytes": dropped,
            "file_bytes": file_bytes,
            "tracks": summary.tracks.iter().map(|track| json!({
                "samples": track.samples,
                "keyframes": track.keyframes,
                "duration_ms": track.duration_ms,
            })).collect::<Vec<_>>(),
        }));
    }
    Ok(json!({
        "path": path.to_string_lossy(),
        "recovered": recovered,
        "files": reports,
    }))
}

fn temporary_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(".recovering");
    PathBuf::from(name)
}

fn summarize(collected: &Collected) -> Summary {
    let mut tracks = Vec::with_capacity(collected.shapes.len());
    for (index, shape) in collected.shapes.iter().enumerate() {
        let tables = &collected.tables[index];
        tracks.push(TrackSummary {
            samples: tables.sizes.len(),
            keyframes: tables.keyframes.len(),
            duration_ms: u64::from(duration_ms(tables, shape)),
        });
    }
    Summary {
        tracks,
        fragments: collected.fragments,
        dropped_bytes: collected.dropped_bytes,
        file_bytes: collected.file_length,
    }
}

/// Write the recovered file and report what it holds.
fn remux(path: &Path, temporary: &Path, collected: &Collected) -> Result<Summary, String> {
    let mut source = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if let Ok(meta) = std::fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            return Err(format!(
                "refusing to recover symbolic link {}",
                path.display()
            ));
        }
    }
    match std::fs::symlink_metadata(temporary) {
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(format!(
                "refusing to write through symbolic link {}",
                temporary.display()
            ));
        }
        Ok(meta) if meta.file_type().is_file() => {
            std::fs::remove_file(temporary).map_err(|e| format!("{}: {e}", temporary.display()))?;
        }
        Ok(_) => {
            return Err(format!(
                "temporary recovery path {} is not a regular file",
                temporary.display()
            ));
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(format!("{}: {e}", temporary.display())),
    }
    let mut temp_opts = std::fs::OpenOptions::new();
    temp_opts.write(true).create_new(true);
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
        temp_opts.custom_flags(0o400000);
        #[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
        temp_opts.custom_flags(0o100000);
        #[cfg(target_os = "macos")]
        temp_opts.custom_flags(0x0100);
    }
    let target = temp_opts
        .open(temporary)
        .map_err(|e| format!("{}: {e}", temporary.display()))?;
    write_flat(&mut source, target, collected)?;
    std::fs::rename(temporary, path).map_err(|e| format!("{}: {e}", path.display()))?;

    // The recovered file holds every sample that survived: it carries no
    // fragment and no torn tail.
    let mut summary = summarize(collected);
    summary.fragments = 0;
    summary.dropped_bytes = 0;
    Ok(summary)
}

/// Flatten an owned fragment stream into a second reserved, empty file.
/// Neither name is reopened, replaced or removed during finalization.
pub(crate) fn flatten_into(mut source: File, target: File) -> Result<(), String> {
    let collected = collect_file(source.try_clone().map_err(|e| e.to_string())?)?;
    if collected.fragments == 0 || collected.dropped_bytes != 0 {
        return Err("Incomplete comparison recording".into());
    }
    write_flat(&mut source, target, &collected)
}

fn write_flat(source: &mut File, mut target: File, collected: &Collected) -> Result<(), String> {
    let ftyp = if collected.ftyp.is_empty() {
        build_ftyp()
    } else {
        collected.ftyp.clone()
    };
    let shapes: Vec<&TrackShape> = collected.shapes.iter().collect();

    // Inside the media data payload the tracks are packed whole, each after
    // the one before it, in the order they are declared. The movie header has
    // to name the position of every track, and that position depends on the
    // length of the header, so the layout is settled before the header is
    // written.
    let mut starts = Vec::with_capacity(collected.tables.len());
    let mut cursor = 0u64;
    for tables in &collected.tables {
        starts.push(cursor);
        cursor += tables
            .sizes
            .iter()
            .map(|size| u64::from(*size))
            .sum::<u64>();
    }
    let payload_length = cursor;

    // A payload that does not fit the thirty-two bit size field of a media
    // data box takes the extended form, and the sample tables widen to match.
    let large_mdat = payload_length + 16 > u64::from(u32::MAX);
    let mdat_header_len = if large_mdat { 16 } else { 8 };
    let use_co64 = payload_length + 1_048_576 > u64::from(u32::MAX);

    // The header is built twice: once to measure its length, then again with
    // the offsets it will carry. The width of the offset tables is settled
    // before the first build, so the two builds come out the same size.
    let zero = vec![0u64; starts.len()];
    let probe = build_moov_of_shapes(&shapes, Some(&collected.tables), &zero, use_co64);
    let payload_offset = ftyp.len() as u64 + probe.len() as u64 + mdat_header_len;
    let absolute: Vec<u64> = starts.iter().map(|start| payload_offset + start).collect();
    let moov = build_moov_of_shapes(&shapes, Some(&collected.tables), &absolute, use_co64);

    let mut header = ftyp;
    header.extend_from_slice(&moov);
    // The recovered header is the part of the file that describes the work,
    // so it is the part the playback-only rule is proved against.
    metadata::verify_clean_metadata(&header)?;

    target
        .write_all(&header)
        .map_err(|e| format!("the write failed: {e}"))?;
    // The samples sit inside a media data box of their own.
    if large_mdat {
        target
            .write_all(&1u32.to_be_bytes())
            .and_then(|_| target.write_all(b"mdat"))
            .and_then(|_| target.write_all(&(payload_length + 16).to_be_bytes()))
            .map_err(|e| format!("the write failed: {e}"))?;
    } else {
        target
            .write_all(&((payload_length + 8) as u32).to_be_bytes())
            .and_then(|_| target.write_all(b"mdat"))
            .map_err(|e| format!("the write failed: {e}"))?;
    }
    for tables in &collected.tables {
        copy_samples(source, &mut target, tables)?;
    }
    target
        .sync_data()
        .map_err(|e| format!("the synchronize failed: {e}"))?;
    Ok(())
}

/// Copy the samples of one track from the recording into the recovered file.
///
/// Samples of a track sit next to each other in the recording, so the copy
/// runs over whole stretches rather than sample by sample.
fn copy_samples(source: &mut File, target: &mut File, tables: &TrackTables) -> Result<(), String> {
    let mut run: Option<(u64, u64)> = None;
    for (index, &offset) in tables.offsets.iter().enumerate() {
        let size = u64::from(tables.sizes[index]);
        let contiguous = matches!(run, Some((start, length)) if start + length == offset);
        if contiguous {
            let (start, length) = run.unwrap();
            run = Some((start, length + size));
        } else {
            if let Some((start, length)) = run {
                copy_range(source, target, start, length)?;
            }
            run = Some((offset, size));
        }
    }
    if let Some((start, length)) = run {
        copy_range(source, target, start, length)?;
    }
    Ok(())
}

fn copy_range(source: &mut File, target: &mut File, start: u64, length: u64) -> Result<(), String> {
    source
        .seek(SeekFrom::Start(start))
        .map_err(|e| format!("the seek failed: {e}"))?;
    let mut left = length;
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(COPY_CHUNK)
        .map_err(|_| "Cannot allocate recording transfer buffer")?;
    buffer.resize(COPY_CHUNK, 0u8);
    while left > 0 {
        let want = (left.min(COPY_CHUNK as u64)) as usize;
        let mut filled = 0usize;
        while filled < want {
            match source.read(&mut buffer[filled..want]) {
                Ok(0) => break,
                Ok(count) => filled += count,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(format!("the read failed: {e}")),
            }
        }
        if filled == 0 {
            return Err("the recording ends before a surviving sample does".into());
        }
        target
            .write_all(&buffer[..filled])
            .map_err(|e| format!("the write failed: {e}"))?;
        left -= filled as u64;
    }
    Ok(())
}

/// Read a recording and gather the samples that survived.
fn collect(path: &Path) -> Result<Collected, String> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    collect_file(file).map_err(|e| format!("{}: {e}", path.display()))
}

fn collect_file(mut file: File) -> Result<Collected, String> {
    let file_length = file.metadata().map_err(|e| e.to_string())?.len();

    let mut ftyp = Vec::new();
    let mut parsed: Vec<ParsedTrack> = Vec::new();
    let mut fragments = 0usize;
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
            b"ftyp" => {
                let bytes = read_at(&mut file, position, size as usize)?;
                ftyp = bytes;
            }
            b"moov" => {
                let bytes = read_at(&mut file, position, size as usize)?;
                if bytes.len() < size as usize {
                    // The movie header never completed, so there is no track
                    // description to recover and no fragment can be placed.
                    parsed.clear();
                } else {
                    parsed = parse_moov(body_of(&bytes))?;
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
                    let payload_start = position + header;
                    let available = file_length.saturating_sub(payload_start);
                    let tables = attach(&parsed, moof, payload_start, available);
                    fragments += 1;
                    merge(&mut parsed, tables);
                }
            }
            _ => {}
        }

        position += size;
        if cut {
            break;
        }
    }

    if parsed.is_empty() {
        return Ok(Collected {
            file_length,
            ftyp,
            shapes: Vec::new(),
            tables: Vec::new(),
            fragments,
            dropped_bytes: file_length,
        });
    }

    // The sample tables gathered from the fragments are joined onto the track
    // descriptions as each fragment is read. A file that holds no fragment
    // already describes its samples in its own sample tables, and those were
    // read into the same place. The last surviving byte is the end of the last
    // sample that is wholly present; everything after it was torn.
    let tables: Vec<TrackTables> = parsed.iter().map(|track| track.tables.clone()).collect();
    let end = tables
        .iter()
        .filter_map(|found| {
            let offset = *found.offsets.last()?;
            let size = *found.sizes.last()?;
            Some(offset + u64::from(size))
        })
        .max()
        .unwrap_or(0);

    Ok(Collected {
        file_length,
        ftyp,
        shapes: parsed.iter().map(|track| track.shape.clone()).collect(),
        tables,
        fragments,
        dropped_bytes: file_length.saturating_sub(end),
    })
}

/// Where one fragment puts its samples, joined onto the track descriptions.
///
/// A sample whose whole payload is not present before the end of the file is
/// left out, which is what makes a torn fragment lose only its tail.
fn attach(
    parsed: &[ParsedTrack],
    moof: FoundMoof,
    payload_start: u64,
    available: u64,
) -> Vec<TrackTables> {
    let mut tables: Vec<TrackTables> = parsed.iter().map(|_| TrackTables::empty()).collect();
    for found in moof.tracks {
        let index = match parsed
            .iter()
            .position(|track| track.shape.track_id == found.track_id)
        {
            Some(index) => index,
            None => continue,
        };
        // The fragment names the position of its first sample measured from
        // the start of the fragment. When it does not, the samples sit right
        // after the media data header.
        let mut cursor = match found.data_offset {
            Some(offset) => moof.start + offset.max(0) as u64,
            None => payload_start,
        };
        for sample in &found.samples {
            if cursor + u64::from(sample.size) > payload_start + available {
                break;
            }
            let target = &mut tables[index];
            target.sizes.push(sample.size);
            target.durations.push(sample.duration);
            if sample.is_key {
                target.keyframes.push(target.sizes.len() as u32);
            }
            target.composition.push(sample.composition_offset);
            target.offsets.push(cursor);
            cursor += u64::from(sample.size);
        }
    }
    tables
}

/// Append one fragment's samples onto the tables gathered so far.
///
/// The keyframe positions in a fragment are numbered from the start of that
/// fragment, so they are shifted by the number of samples already gathered.
fn merge(parsed: &mut [ParsedTrack], fragment: Vec<TrackTables>) {
    for (track, found) in parsed.iter_mut().zip(fragment.into_iter()) {
        let base = track.tables.sizes.len() as u32;
        track.tables.sizes.extend(found.sizes);
        track.tables.durations.extend(found.durations);
        track.tables.composition.extend(found.composition);
        track.tables.offsets.extend(found.offsets);
        track
            .tables
            .keyframes
            .extend(found.keyframes.iter().map(|k| k + base));
    }
}

/// One track as its movie header describes it, with the sample tables that
/// are already there.
struct ParsedTrack {
    shape: TrackShape,
    tables: TrackTables,
}

/// Read the track descriptions and any sample tables out of a movie header.
fn parse_moov(bytes: &[u8]) -> Result<Vec<ParsedTrack>, String> {
    let mut out = Vec::new();
    for span in spans_of(bytes) {
        if span.fourcc != *b"trak" {
            continue;
        }
        let trak = &bytes[span.offset + span.header..span.offset + span.size];
        let mut shape: Option<TrackShape> = None;
        // The handler of a handler box is a four-byte field, so the unknown
        // sentinel carries a trailing zero byte.
        let mut handler = *b"und\0";
        let mut name = String::new();
        let mut timescale = 0u32;
        let mut media_start = 0u64;
        let mut start_delay_ms = 0u64;
        let mut language = *b"und";
        let mut tables = TrackTables::empty();
        let mut stss: Option<Vec<u32>> = None;
        let mut stsc: Option<Vec<(u32, u32)>> = None;

        for outer in spans_of(trak) {
            let outer_body = &trak[outer.offset + outer.header..outer.offset + outer.size];
            match &outer.fourcc {
                b"edts" => {
                    for edit in spans_of(outer_body) {
                        if edit.fourcc != *b"elst" {
                            continue;
                        }
                        let list = &outer_body[edit.offset + edit.header..edit.offset + edit.size];
                        let mut reader = Reader::new(list);
                        let format = reader.u32()? >> 24;
                        let count = reader.u32()?;
                        if !(1..=2).contains(&count) || format > 1 {
                            return Err("Unsupported recording edit list".into());
                        }
                        if count == 2 {
                            start_delay_ms = if format == 1 {
                                reader.u64()?
                            } else {
                                u64::from(reader.u32()?)
                            };
                            let empty = reader.take(if format == 1 { 8 } else { 4 })?;
                            if !empty.iter().all(|&byte| byte == 255)
                                || reader.u32()? != 0x0001_0000
                            {
                                return Err("Unsupported recording start offset".into());
                            }
                        }
                        reader.take(if format == 1 { 8 } else { 4 })?;
                        media_start = if format == 1 {
                            reader.u64()?
                        } else {
                            u64::from(reader.u32()?)
                        };
                        if reader.u32()? != 0x0001_0000 || media_start > i64::MAX as u64 {
                            return Err("Unsupported recording edit time".into());
                        }
                    }
                }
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
                    if outer_body.len() >= 84 {
                        let _ = reader.take(4)?;
                    }
                    let _ = reader.take(36)?;
                    shape = Some(TrackShape {
                        name: String::new(),
                        handler,
                        codec: *b"\0\0\0\0",
                        timescale,
                        media_start,
                        start_delay_ms,
                        width: reader.u32()? >> 16,
                        height: reader.u32()? >> 16,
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
                                language = unpack_language(reader.u16()?);
                            }
                            b"hdlr" => {
                                let mut reader = Reader::new(&inner_body[4..]);
                                let _ = reader.u32()?;
                                handler = [reader.u8()?, reader.u8()?, reader.u8()?, reader.u8()?];
                                name = String::from_utf8_lossy(
                                    inner_body.get(24..).unwrap_or_default(),
                                )
                                .trim_end_matches('\0')
                                .to_owned();
                            }
                            b"minf" => {
                                for leaf in spans_of(inner_body) {
                                    if leaf.fourcc != *b"stbl" {
                                        continue;
                                    }
                                    let stbl = &inner_body
                                        [leaf.offset + leaf.header..leaf.offset + leaf.size];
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
                                                        "a sample entry smaller than its header"
                                                            .into(),
                                                    );
                                                }
                                                let codec = [
                                                    reader.u8()?,
                                                    reader.u8()?,
                                                    reader.u8()?,
                                                    reader.u8()?,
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
                                            b"ctts" => {
                                                let mut reader = Reader::new(&body[4..]);
                                                let entries = reader.u32()? as usize;
                                                for _ in 0..entries {
                                                    let count = reader.u32()?;
                                                    let offset = reader.i32()?;
                                                    for _ in 0..count {
                                                        tables
                                                            .composition
                                                            .push(offset.max(0) as u32);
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
                                            b"stco" | b"co64" => {
                                                let mut reader = Reader::new(&body[4..]);
                                                let entries = reader.u32()? as usize;
                                                let mut offsets = Vec::with_capacity(entries);
                                                for _ in 0..entries {
                                                    if found.fourcc == *b"co64" {
                                                        offsets.push(reader.u64()?);
                                                    } else {
                                                        offsets.push(u64::from(reader.u32()?));
                                                    }
                                                }
                                                tables.offsets.clear();
                                                tables.offsets.extend(offsets);
                                            }
                                            b"stsc" => {
                                                let mut reader = Reader::new(&body[4..]);
                                                let entries = reader.u32()? as usize;
                                                let mut layout = Vec::with_capacity(entries);
                                                for _ in 0..entries {
                                                    let first = reader.u32()?;
                                                    let per = reader.u32()?;
                                                    let _ = reader.u32()?;
                                                    layout.push((first, per));
                                                }
                                                stsc = Some(layout);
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

        // The chunk layout is turned into the offset of every sample once the
        // whole sample table has been read, so the order the boxes arrived in
        // does not matter.
        if let Some(layout) = stsc.take() {
            let chunks = tables.offsets.len();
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

        let mut shape = match shape {
            Some(shape) => shape,
            None => continue,
        };
        shape.media_start = media_start;
        shape.start_delay_ms = start_delay_ms;
        if shape.timescale == 0 && timescale != 0 {
            shape.timescale = timescale;
            shape.language = language;
        }
        if shape.handler == *b"und\0" && handler != *b"und\0" {
            shape.handler = handler;
        }
        shape.name = name;
        if shape.entry.is_empty() {
            continue;
        }
        // Without a sync sample box every sample is a sync sample.
        if tables.sizes.len() != tables.keyframes.len() {
            tables.keyframes.clear();
        }
        match stss {
            Some(list) => {
                tables.keyframes.clear();
                for sample in list {
                    if (sample as usize) >= 1 && (sample as usize) <= tables.sizes.len() {
                        tables.keyframes.push(sample);
                    }
                }
            }
            None => {
                tables.keyframes = (1..=tables.sizes.len() as u32).collect();
            }
        }
        out.push(ParsedTrack { shape, tables });
    }
    Ok(out)
}

/// Read the fragments of a recording.
fn parse_moof(bytes: &[u8], start: u64) -> Result<FoundMoof, String> {
    let mut tracks = Vec::new();
    for span in spans_of(bytes) {
        if span.fourcc != *b"traf" {
            continue;
        }
        let traf = &bytes[span.offset + span.header..span.offset + span.size];
        let mut found = FoundTraf {
            track_id: 0,
            samples: Vec::new(),
            data_offset: None,
        };
        let mut default_duration = 0u32;
        let mut default_size = 0u32;
        let mut default_flags = 0u32;
        for inner in spans_of(traf) {
            let body = &traf[inner.offset + inner.header..inner.offset + inner.size];
            match &inner.fourcc {
                b"tfhd" => {
                    let version = body[0];
                    let flags = u32::from_be_bytes([0, body[1], body[2], body[3]]);
                    let mut reader = Reader::new(&body[4..]);
                    found.track_id = reader.u32()?;
                    if flags & 1 != 0 {
                        let value = if version == 1 {
                            reader.u64()? as i64
                        } else {
                            i64::from(reader.i32()?)
                        };
                        found.data_offset = Some(value);
                    }
                    if flags & 2 != 0 {
                        let _ = reader.u32()?;
                    }
                    if flags & 8 != 0 {
                        default_duration = reader.u32()?;
                    }
                    if flags & 0x10 != 0 {
                        default_size = reader.u32()?;
                    }
                    if flags & 0x20 != 0 {
                        default_flags = reader.u32()?;
                    }
                }
                b"tfdt" => {
                    let version = body[0];
                    let mut reader = Reader::new(&body[4..]);
                    let base = if version == 1 {
                        reader.u64()?
                    } else {
                        u64::from(reader.u32()?)
                    };
                    let _ = base;
                }
                b"trun" => {
                    let version = body[0];
                    let flags = u32::from_be_bytes([0, body[1], body[2], body[3]]);
                    let mut reader = Reader::new(&body[4..]);
                    let count = reader.u32()?;
                    if flags & 1 != 0 {
                        found.data_offset = Some(i64::from(reader.i32()?));
                    }
                    let mut first_flags = default_flags;
                    if flags & 4 != 0 {
                        first_flags = reader.u32()?;
                    }
                    for index in 0..count {
                        let duration = if flags & 0x100 != 0 {
                            reader.u32()?
                        } else {
                            default_duration
                        };
                        let size = if flags & 0x200 != 0 {
                            reader.u32()?
                        } else {
                            default_size
                        };
                        let mut flags_value = if index == 0 {
                            first_flags
                        } else {
                            default_flags
                        };
                        if flags & 0x400 != 0 {
                            flags_value = reader.u32()?;
                        }
                        let composition = if flags & 0x800 != 0 {
                            if version == 1 {
                                reader.u32()?
                            } else {
                                reader.i32()?.max(0) as u32
                            }
                        } else {
                            0
                        };
                        found.samples.push(FoundSample {
                            duration,
                            size,
                            is_key: flags_value & NOT_A_SYNC_SAMPLE == 0,
                            composition_offset: composition,
                        });
                    }
                }
                _ => {}
            }
        }
        tracks.push(found);
    }
    Ok(FoundMoof { start, tracks })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_pipeline::mp4;

    /// A scratch directory for one test, isolated by process id and sequence.
    fn scratch(name: &str) -> PathBuf {
        static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "crash-safe-mp4-{name}-{}-{seq}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch");
        dir
    }

    /// A codec record that says nothing about the machine that made it.
    fn avc_config() -> Vec<u8> {
        let mut sps = vec![0x67, 0x42, 0x00, 0x0A, 0xDA, 0x0A, 0xF3, 0xC0];
        sps.extend_from_slice(&[
            0x27, 0xE1, 0x00, 0x10, 0x6D, 0xC8, 0x30, 0x00, 0x00, 0x07, 0x53, 0x02,
        ]);
        let pps = vec![0x68, 0xCE, 0x3C, 0x80];
        let mut body = Vec::new();
        body.push(0x01);
        body.push(0x42);
        body.push(0x00);
        body.push(0x0A);
        body.push(0xFF);
        body.push(0xE1);
        body.extend_from_slice(&(sps.len() as u16).to_be_bytes());
        body.extend_from_slice(&sps);
        body.push(0x01);
        body.extend_from_slice(&(pps.len() as u16).to_be_bytes());
        body.extend_from_slice(&pps);
        body
    }

    /// A codec record for a sound track, in the shape the rest of the product
    /// writes: an element stream wrapping a decoder config, the audio specific
    /// config and the stream framing config.
    fn esds() -> Vec<u8> {
        let asc = [0x11u8, 0x90];
        let bitrate = 128_000u32;
        let mut body = Vec::new();
        body.push(0x03);
        body.push(25);
        body.extend_from_slice(&1u16.to_be_bytes());
        body.push(0x00);
        body.push(0x04);
        body.push(17);
        body.push(0x40);
        body.push(0x15);
        body.extend_from_slice(&[0x00, 0x06, 0x00]);
        body.extend_from_slice(&bitrate.to_be_bytes());
        body.extend_from_slice(&bitrate.to_be_bytes());
        body.push(0x05);
        body.push(asc.len() as u8);
        body.extend_from_slice(&asc);
        body.push(0x06);
        body.push(0x01);
        body.push(0x02);
        full_box(b"esds", 0, 0, &body)
    }

    /// Bytes that look like media and carry no metadata of their own.
    fn payload(track: usize, index: usize, size: usize) -> Vec<u8> {
        let mut state =
            0x1234_5678u32 ^ ((track as u32 + 1) << 24) ^ (index as u32).wrapping_mul(0x9E37_79B9);
        let mut out = Vec::with_capacity(size);
        for _ in 0..size {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            out.push((state >> 24) as u8);
        }
        out
    }

    fn tracks() -> Vec<Track> {
        vec![
            Track::picture(64, 32, 90_000, *b"und", &avc_config()),
            Track::sound(*b"mp4a", 48_000, 2, *b"und", &esds()),
        ]
    }

    /// Record a two-track file and describe where every byte landed.
    ///
    /// The description is the test's own account of the layout, kept apart
    /// from the recovery code so the recovery is measured against something
    /// it did not produce.
    struct Layout {
        path: PathBuf,
        bytes: Vec<u8>,
        /// File length after the header and after each fragment.
        boundaries: Vec<u64>,
        /// One entry per fragment: the media data offset and, per track, the
        /// size of every sample in that fragment.
        fragments: Vec<FragmentLayout>,
    }

    struct FragmentLayout {
        payload_start: u64,
        sizes: Vec<Vec<u32>>,
    }

    fn record(dir: &Path, name: &str, fragments: usize, per_fragment: usize) -> Layout {
        let path = dir.join(name);
        let mut recorder = Recorder::create(&path, &tracks()).expect("create");
        let mut boundaries = vec![std::fs::metadata(&path).expect("metadata").len()];
        let mut layout = Vec::new();
        let mut per_track = vec![0usize; recorder.track_count()];
        for _ in 0..fragments {
            let mut sizes = Vec::new();
            for track in 0..recorder.track_count() {
                let mut row = Vec::new();
                for _ in 0..per_fragment {
                    let idx = per_track[track];
                    let data = payload(track, idx, 40 + 7 * idx);
                    recorder
                        .add_sample(
                            track,
                            &Sample {
                                data: &data,
                                duration: 1000,
                                is_key: track == 1 || idx == 0,
                                composition_offset: if track == 0 && idx == 1 { 512 } else { 0 },
                            },
                        )
                        .expect("sample");
                    row.push(data.len() as u32);
                    per_track[track] += 1;
                }
                sizes.push(row);
            }
            recorder.flush_fragment().expect("fragment");
            let start = *boundaries.last().expect("boundary");
            let head = std::fs::read(&path).expect("read");
            let moof_length = u32::from_be_bytes([
                head[start as usize],
                head[start as usize + 1],
                head[start as usize + 2],
                head[start as usize + 3],
            ]) as u64;
            boundaries.push(head.len() as u64);
            layout.push(FragmentLayout {
                payload_start: start + moof_length + 8,
                sizes,
            });
        }
        let bytes = std::fs::read(&path).expect("read");
        Layout {
            path,
            bytes,
            boundaries,
            fragments: layout,
        }
    }

    /// How many samples of each track a recording holds when the file on disk
    /// stops at `cut`.
    ///
    /// Within a fragment the samples of one track sit after the samples of the
    /// tracks before it, so each track is measured from its own start. A whole
    /// fragment contributes every sample; a torn one contributes the leading
    /// whole samples of each track that the cut reaches.
    fn expected(layout: &Layout, cut: u64) -> Vec<usize> {
        let mut counts = vec![0usize; layout.fragments[0].sizes.len()];
        for (index, fragment) in layout.fragments.iter().enumerate() {
            let whole = cut >= layout.boundaries[index + 1];
            let mut track_start = fragment.payload_start;
            for (track, row) in fragment.sizes.iter().enumerate() {
                if whole {
                    counts[track] += row.len();
                } else if cut >= track_start {
                    let mut at = track_start;
                    for size in row {
                        if at + u64::from(*size) > cut {
                            break;
                        }
                        counts[track] += 1;
                        at += u64::from(*size);
                    }
                }
                track_start += row.iter().map(|size| u64::from(*size)).sum::<u64>();
            }
        }
        counts
    }

    #[test]
    fn a_finished_recording_is_a_faststart_file_that_plays() {
        let dir = scratch("finished");
        let path = dir.join("finished.mp4");
        let mut recorder = Recorder::create(&path, &tracks()).expect("create");
        let mut expected_payloads: Vec<Vec<Vec<u8>>> = vec![Vec::new(), Vec::new()];
        for index in 0..5usize {
            for track in 0..recorder.track_count() {
                let data = payload(track, index, 40 + 7 * index);
                recorder
                    .add_sample(
                        track,
                        &Sample {
                            data: &data,
                            // A sound track is a sync sample at every frame; a
                            // picture track is a sync sample at its first frame.
                            is_key: track == 1 || index == 0,
                            duration: if track == 0 { 1000 } else { 1024 },
                            composition_offset: if track == 0 && index == 2 { 256 } else { 0 },
                        },
                    )
                    .expect("sample");
                expected_payloads[track].push(data);
            }
            recorder.flush_fragment().expect("fragment");
        }
        let summary = recorder.finish().expect("finish");

        assert_eq!(summary.fragments, 0, "a finished file holds no fragments");
        assert_eq!(summary.dropped_bytes, 0);
        assert_eq!(summary.tracks.len(), 2);
        assert_eq!(summary.tracks[0].samples, 5);
        assert_eq!(summary.tracks[1].samples, 5);
        assert_eq!(summary.tracks[0].keyframes, 1);
        assert_eq!(summary.tracks[1].keyframes, 5);

        let bytes = std::fs::read(&path).expect("read");
        assert_eq!(
            &bytes[4..8],
            b"ftyp",
            "the file does not start with a file type box"
        );
        let moov = bytes
            .windows(4)
            .position(|w| w == b"moov")
            .expect("movie header");
        let mdat = bytes
            .windows(4)
            .position(|w| w == b"mdat")
            .expect("media data");
        assert!(moov < mdat, "the movie header is not before the media data");
        assert!(
            !bytes.windows(4).any(|w| w == b"moof"),
            "a finished file still holds a fragment"
        );

        // The house reader, written for a different muxer, parses the result.
        let found = mp4::read_tracks(&path).expect("read tracks");
        assert_eq!(found.len(), 2);
        let video = found.iter().find(|t| t.is_video()).expect("picture");
        assert_eq!(video.codec, "avc1");
        assert_eq!((video.width, video.height), (64, 32));
        assert_eq!(video.sizes.len(), 5);
        let sound = found.iter().find(|t| !t.is_video()).expect("sound");
        assert_eq!(sound.codec, "mp4a");
        assert_eq!(sound.channels, 2);
        assert_eq!(sound.sample_rate, 48_000);
        assert_eq!(sound.sizes.len(), 5);

        // Every sample arrives byte for byte.
        let mut file = std::fs::File::open(&path).expect("open");
        for (track, table) in found.iter().enumerate() {
            for index in 0..table.sizes.len() {
                let sample = mp4::read_sample(&mut file, table, index).expect("sample");
                assert_eq!(
                    sample, expected_payloads[track][index],
                    "track {track} sample {index} changed"
                );
            }
        }

        // The picture track lists its one sync sample. The sound track, whose
        // every frame is a sync sample, carries no sync box, and the house
        // reader reports an absent sync box as every frame being a sync sample.
        assert_eq!(video.sync_samples, vec![1]);
        assert!(
            sound.sync_samples.is_empty(),
            "a track whose every sample is sync carries no sync box"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_recording_survives_a_crash_at_every_byte() {
        let dir = scratch("crash-sweep");
        let layout = record(&dir, "recording.mp4", 3, 3);
        let file_length = layout.bytes.len() as u64;

        let mut previous: Vec<usize> = vec![0; layout.fragments[0].sizes.len()];
        for cut in 0..=file_length {
            std::fs::write(&layout.path, &layout.bytes[..cut as usize]).expect("truncate");
            let summary = recover(&layout.path).expect("recovery must not fail");
            // A cut before the movie header completes leaves no track
            // description to recover, so the recovery reports no tracks.
            let want = if cut >= layout.boundaries[0] {
                expected(&layout, cut)
            } else {
                Vec::new()
            };
            let got: Vec<usize> = summary.tracks.iter().map(|t| t.samples).collect();
            assert_eq!(
                got, want,
                "the cut at byte {cut} recovered {got:?}, expected {want:?}"
            );
            for (track, count) in got.iter().enumerate() {
                assert!(
                    count >= &previous[track],
                    "the cut at byte {cut} lost samples of track {track}"
                );
                previous[track] = *count;
            }
            assert!(
                summary.dropped_bytes <= file_length,
                "the cut at byte {cut} reports more dropped bytes than the file holds"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_samples_that_survive_a_crash_arrive_unchanged() {
        let dir = scratch("crash-payload");
        let layout = record(&dir, "recording.mp4", 3, 3);
        let file_length = layout.bytes.len() as u64;

        // Cuts that land inside a fragment header, inside a media data box and
        // exactly on a sample boundary.
        let mut cuts: Vec<u64> = vec![0, 1, 8];
        for fragment in &layout.fragments {
            cuts.push(fragment.payload_start.saturating_sub(4));
            cuts.push(fragment.payload_start.saturating_sub(1));
            let mut at = fragment.payload_start;
            for row in &fragment.sizes {
                for size in row {
                    cuts.push(at + u64::from(*size) - 1);
                    at += u64::from(*size);
                }
            }
        }
        cuts.push(file_length);
        cuts.sort_unstable();
        cuts.dedup();

        let mut kept = [0usize; 2];
        for cut in cuts {
            std::fs::write(&layout.path, &layout.bytes[..cut as usize]).expect("truncate");
            let summary = recover(&layout.path).expect("recovery must not fail");
            // A cut before the movie header completes leaves no track
            // description to recover, so the recovery reports no tracks.
            let want = if cut >= layout.boundaries[0] {
                expected(&layout, cut)
            } else {
                Vec::new()
            };
            let got: Vec<usize> = summary.tracks.iter().map(|t| t.samples).collect();
            assert_eq!(got, want, "the cut at byte {cut} recovered the wrong count");

            // A cut that leaves no sample leaves nothing to compare. Cuts only
            // ever add samples, so each track checks only what it has not yet
            // checked, and the bytes must be the bytes that were recorded.
            if want.len() < 2 || want[0] + want[1] == 0 {
                continue;
            }
            let found = mp4::read_tracks(&layout.path).expect("read tracks");
            assert_eq!(found.len(), 2, "the cut at byte {cut} lost a track");
            let picture = found.iter().find(|t| t.is_video()).expect("picture");
            let sound = found.iter().find(|t| !t.is_video()).expect("sound");
            for (track, table) in [picture, sound].into_iter().enumerate() {
                assert_eq!(table.sizes.len(), want[track], "the cut at byte {cut}");
                for index in kept[track]..want[track] {
                    let sample = mp4::read_sample(
                        &mut std::fs::File::open(&layout.path).expect("open"),
                        table,
                        index,
                    )
                    .expect("sample");
                    assert_eq!(
                        sample,
                        payload(track, index, 40 + 7 * index),
                        "the cut at byte {cut} changed track {track} sample {index}"
                    );
                }
                kept[track] = want[track];
            }
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_recording_that_never_reached_a_fragment_holds_nothing() {
        let dir = scratch("no-fragment");
        let path = dir.join("recording.mp4");
        let recorder = Recorder::create(&path, &tracks()).expect("create");
        let header_length = std::fs::metadata(&path).expect("metadata").len();
        drop(recorder);

        // A recording that never reached a fragment still declares its tracks;
        // it holds no samples, and recovery leaves the file exactly as it is.
        let summary = recover(&path).expect("recovery must not fail");
        assert_eq!(summary.fragments, 0);
        assert_eq!(summary.tracks.len(), 2);
        assert!(summary.tracks.iter().all(|t| t.samples == 0));
        assert_eq!(summary.dropped_bytes, header_length);
        assert_eq!(
            std::fs::metadata(&path).expect("metadata").len(),
            header_length,
            "a recording with nothing to recover was rewritten"
        );

        // A header cut in half holds no track description at all.
        std::fs::write(
            &path,
            &std::fs::read(&path).expect("read")[..header_length as usize / 2],
        )
        .expect("truncate");
        let summary = recover(&path).expect("recovery must not fail");
        assert_eq!(summary.fragments, 0);
        assert_eq!(summary.tracks.len(), 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_empty_fragment_costs_nothing() {
        let dir = scratch("empty-fragment");
        let path = dir.join("recording.mp4");
        let mut recorder = Recorder::create(&path, &tracks()).expect("create");
        let header_length = std::fs::metadata(&path).expect("metadata").len();
        recorder.flush_fragment().expect("empty fragment");
        assert_eq!(
            std::fs::metadata(&path).expect("metadata").len(),
            header_length,
            "an empty fragment wrote bytes"
        );
        assert_eq!(recorder.pending_bytes(), 0);

        let summary = recorder.finish().expect("finish");
        assert_eq!(summary.fragments, 0);
        assert_eq!(summary.tracks[0].samples, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_finished_file_is_left_alone_and_reported_truthfully() {
        let dir = scratch("idempotent");
        let path = dir.join("recording.mp4");
        let mut recorder = Recorder::create(&path, &tracks()).expect("create");
        for index in 0..4usize {
            for track in 0..recorder.track_count() {
                let data = payload(track, index, 32);
                recorder
                    .add_sample(
                        track,
                        &Sample {
                            data: &data,
                            duration: 1000,
                            is_key: index == 0,
                            composition_offset: 0,
                        },
                    )
                    .expect("sample");
            }
            recorder.flush_fragment().expect("fragment");
        }
        let first = recorder.finish().expect("finish");
        let bytes = std::fs::read(&path).expect("read");

        let inspected = inspect(&path).expect("inspect");
        assert_eq!(inspected.tracks, first.tracks);
        assert_eq!(inspected.fragments, 0);
        assert_eq!(inspected.dropped_bytes, 0);

        let again = recover(&path).expect("recover");
        assert_eq!(again.tracks, first.tracks);
        assert_eq!(
            std::fs::read(&path).expect("read"),
            bytes,
            "recovering a finished file changed it"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_operation_finishes_an_interrupted_recording_and_reports_it() {
        let dir = scratch("operation-single");
        let path = dir.join("recording.mp4");
        let mut recorder = Recorder::create(&path, &tracks()).expect("create");
        for index in 0..6usize {
            for track in 0..recorder.track_count() {
                let data = payload(track, index, 32);
                recorder
                    .add_sample(
                        track,
                        &Sample {
                            data: &data,
                            duration: 1000,
                            is_key: index == 0,
                            composition_offset: 0,
                        },
                    )
                    .expect("sample");
            }
            if index == 2 {
                recorder.flush_fragment().expect("fragment");
            }
        }
        // The recorder is dropped without finishing, and the tail of the last
        // fragment is cut short: exactly what an interruption leaves behind.
        drop(recorder);
        let length = std::fs::metadata(&path).expect("metadata").len();
        let file = std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .expect("open");
        file.set_len(length - 16).expect("truncate");
        drop(file);

        let input = json!({"path": path.to_string_lossy()});
        let result = operation(&input).expect("operation");
        assert_eq!(result["recovered"], 1);
        let files = result["files"].as_array().expect("files");
        assert_eq!(files.len(), 1);
        assert_eq!(files[0]["recovered"], true);
        assert_eq!(files[0]["fragments"], 1);
        assert_eq!(files[0]["dropped_bytes"], 16);
        assert_eq!(files[0]["tracks"][0]["samples"], 3);
        assert_eq!(files[0]["tracks"][1]["samples"], 2);

        let after = inspect(&path).expect("inspect");
        assert_eq!(after.fragments, 0);
        assert_eq!(after.tracks[0].samples, 3);
        assert_eq!(after.tracks[1].samples, 2);

        // A second run finds nothing left to recover and leaves the file be.
        let bytes = std::fs::read(&path).expect("read");
        let again = operation(&input).expect("operation again");
        assert_eq!(again["recovered"], 0);
        assert_eq!(again["files"][0]["recovered"], false);
        assert_eq!(std::fs::read(&path).expect("read"), bytes);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_operation_scans_a_directory_and_leaves_other_files_alone() {
        let dir = scratch("operation-dir");
        let interrupted = dir.join("a-interrupted.mp4");
        let mut recorder = Recorder::create(&interrupted, &tracks()).expect("create");
        for index in 0..3usize {
            for track in 0..recorder.track_count() {
                let data = payload(track, index, 32);
                recorder
                    .add_sample(
                        track,
                        &Sample {
                            data: &data,
                            duration: 1000,
                            is_key: index == 0,
                            composition_offset: 0,
                        },
                    )
                    .expect("sample");
            }
            recorder.flush_fragment().expect("fragment");
        }
        drop(recorder);

        let finished = dir.join("b-finished.mp4");
        let mut recorder = Recorder::create(&finished, &tracks()).expect("create");
        for index in 0..2usize {
            for track in 0..recorder.track_count() {
                let data = payload(track, index, 32);
                recorder
                    .add_sample(
                        track,
                        &Sample {
                            data: &data,
                            duration: 1000,
                            is_key: index == 0,
                            composition_offset: 0,
                        },
                    )
                    .expect("sample");
            }
            recorder.flush_fragment().expect("fragment");
        }
        recorder.finish().expect("finish");

        std::fs::write(dir.join("c-notes.txt"), b"not a recording").expect("write");

        let input = json!({"path": dir.to_string_lossy()});
        let result = operation(&input).expect("operation");
        assert_eq!(result["recovered"], 1);
        let files = result["files"].as_array().expect("files");
        assert_eq!(files.len(), 2, "the plain text file is not a recording");
        assert_eq!(files[0]["path"], interrupted.to_string_lossy().to_string());
        assert_eq!(files[0]["recovered"], true);
        assert_eq!(files[1]["path"], finished.to_string_lossy().to_string());
        assert_eq!(files[1]["recovered"], false);

        let after = inspect(&interrupted).expect("inspect");
        assert_eq!(after.fragments, 0);
        assert_eq!(after.tracks[0].samples, 3);
        assert_eq!(after.tracks[1].samples, 3);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_operation_requires_a_path_and_refuses_a_file_that_is_not_a_recording() {
        let dir = scratch("operation-errors");
        assert!(operation(&json!({})).is_err());
        assert!(operation(&json!({"path": "  "})).is_err());

        let notes = dir.join("notes.txt");
        std::fs::write(&notes, b"plain text").expect("write");
        let error = operation(&json!({"path": notes.to_string_lossy()}))
            .expect_err("a named file without a movie header fails");
        assert!(error.contains("no movie header"), "{error}");

        let missing = dir.join("missing.mp4");
        assert!(operation(&json!({"path": missing.to_string_lossy()})).is_err());

        // Unknown fields and non-string path types are rejected cleanly.
        let unknown = operation(&json!({"path": notes.to_string_lossy(), "bogus": 1}))
            .expect_err("unknown fields must fail");
        assert!(unknown.contains("unknown field"), "{unknown}");
        let unknown_only =
            operation(&json!({"bogus": 1})).expect_err("unknown field without path must fail");
        assert!(unknown_only.contains("unknown field"), "{unknown_only}");
        assert!(operation(&json!({"path": 42})).is_err());
        assert!(operation(&json!("not-an-object")).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_recovered_header_carries_only_playback_metadata() {
        let dir = scratch("clean");
        let path = dir.join("recording.mp4");
        let mut recorder = Recorder::create(&path, &tracks()).expect("create");
        for index in 0..3usize {
            for track in 0..recorder.track_count() {
                let data = payload(track, index, 48);
                recorder
                    .add_sample(
                        track,
                        &Sample {
                            data: &data,
                            duration: 1000,
                            is_key: index == 0,
                            composition_offset: 0,
                        },
                    )
                    .expect("sample");
            }
            recorder.flush_fragment().expect("fragment");
        }
        recorder.finish().expect("finish");

        let bytes = std::fs::read(&path).expect("read");
        let end = bytes
            .windows(4)
            .position(|w| w == b"mdat")
            .expect("media data")
            - 4;
        let header = &bytes[..end + 4];
        metadata::verify_clean_metadata(header).expect("clean metadata");
        for needle in metadata::FORBIDDEN_STRINGS {
            assert!(
                !header.windows(needle.len()).any(|w| w == *needle),
                "{needle:?} found in the recovered header"
            );
        }
        for tag in metadata::FORBIDDEN_MP4_BOXES {
            assert!(
                !header.windows(4).any(|w| w == tag.as_slice()),
                "{tag:?} found in the recovered header"
            );
        }

        let at = header
            .windows(4)
            .position(|w| w == b"mvhd")
            .expect("movie header");
        assert_eq!(
            u32::from_be_bytes([
                header[at + 8],
                header[at + 9],
                header[at + 10],
                header[at + 11]
            ]),
            0,
            "creation time"
        );
        assert_eq!(
            u32::from_be_bytes([
                header[at + 12],
                header[at + 13],
                header[at + 14],
                header[at + 15]
            ]),
            0,
            "modification time"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_track_can_be_given_a_language() {
        let packed = pack_language(b"fra");
        assert_eq!(unpack_language(packed), *b"fra");
        assert_eq!(pack_language(b"fre"), pack_language(b"fra"));
        assert_eq!(unpack_language(pack_language(b"und")), *b"und");
    }

    #[test]
    fn a_box_that_does_not_fit_is_not_walked_into() {
        let mut bytes = box_of(b"moof", b"0000");
        bytes.extend_from_slice(b"trailing");
        let spans = spans_of(&bytes);
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].fourcc, *b"moof");

        // A run cut in the middle of its second box yields the first.
        let mut pair = box_of(b"moof", b"0000");
        pair.extend_from_slice(&box_of(b"mdat", b"1111"));
        let cut = pair.len() - 3;
        let spans = spans_of(&pair[..cut]);
        assert_eq!(spans.len(), 1);
    }

    #[test]
    fn the_recording_code_holds_no_way_to_start_a_program() {
        // The bytes of this file are read at compile time, so the check cannot
        // be missed by code added later. The test module is allowed to start a
        // child process; the recording code above it is not.
        let source = include_str!("crash_safe_mp4.rs");
        let split = source.find("#[cfg(test)]").expect("the test module marker");
        let product = &source[..split];
        assert!(
            product.len() > source.len() / 2,
            "the split left too little behind"
        );
        for needle in ["Command", "std::process", "process::Command", "CommandExt"] {
            assert!(
                !product.contains(needle),
                "the recording code can start a program: {needle}"
            );
        }
    }
}
