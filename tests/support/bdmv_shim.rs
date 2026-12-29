//! Reading of Blu-ray BDMV structures.
//!
//! A Blu-ray title is described by three kinds of file that live side by side
//! in a `BDMV` folder:
//!
//! - a movie playlist (`.mpls`) naming the clips of a title, the chapter
//!   marks inside it, the elementary streams of every clip and the angles a
//!   clip was recorded with;
//! - a clip information file (`.clpi`) describing the timing, the elementary
//!   streams and the entry point index of one clip;
//! - the transport stream (`.m2ts`) carrying the video, audio and
//!   presentation graphic streams of that clip.
//!
//! Everything is parsed from bytes held in memory, so the same code serves a
//! mounted disc, an image file and a folder of copied streams.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

/// The size of one Blu-ray transport stream unit: a four byte arrival header
/// followed by one transport packet.
pub const TRANSPORT_UNIT_SIZE: usize = 192;

/// The size of one transport packet inside a transport stream unit.
pub const TRANSPORT_PACKET_SIZE: usize = 188;

/// The size of the arrival header that precedes every transport packet.
pub const TRANSPORT_HEADER_SIZE: usize = TRANSPORT_UNIT_SIZE - TRANSPORT_PACKET_SIZE;

/// The clock that playlist and clip information times are counted in.
pub const CLIP_TIME_BASE: u64 = 45_000;

/// The signature that opens a transport stream file.
pub const TRANSPORT_SIGNATURE: &[u8; 4] = b"M2TS";

/// A big-endian bit cursor over a byte slice.
struct Bits<'a> {
    data: &'a [u8],
    bit: usize,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8]) -> Self {
        Bits { data, bit: 0 }
    }

    fn byte_pos(&self) -> usize {
        self.bit / 8
    }

    fn bits_left(&self) -> usize {
        self.data.len() * 8 - self.bit
    }

    fn seek_byte(&mut self, byte: usize) -> Result<(), String> {
        if byte > self.data.len() {
            return Err(format!("offset {byte} is past the end of the data"));
        }
        self.bit = byte * 8;
        Ok(())
    }

    fn skip(&mut self, count: usize) -> Result<(), String> {
        let end = self.bit.checked_add(count).ok_or("bit offset overflow")?;
        if end > self.data.len() * 8 {
            return Err(format!(
                "cannot skip {count} bits at byte {}, only {} bits left",
                self.byte_pos(),
                self.bits_left()
            ));
        }
        self.bit = end;
        Ok(())
    }

    fn read_bits(&mut self, count: usize) -> Result<u64, String> {
        if count > 64 {
            return Err(format!("cannot read {count} bits in one step"));
        }
        if self.bits_left() < count {
            return Err(format!(
                "need {count} bits at byte {}, only {} bits left",
                self.byte_pos(),
                self.bits_left()
            ));
        }
        let mut value = 0u64;
        for _ in 0..count {
            let byte = self.bit >> 3;
            let bit = (self.data[byte] >> (7 - (self.bit & 7))) & 1;
            value = (value << 1) | u64::from(bit);
            self.bit += 1;
        }
        Ok(value)
    }

    fn read_flag(&mut self) -> Result<bool, String> {
        Ok(self.read_bits(1)? != 0)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.read_bits(8)? as u8)
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        Ok(self.read_bits(16)? as u16)
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        Ok(self.read_bits(32)? as u32)
    }

    fn read_bytes(&mut self, count: usize) -> Result<&'a [u8], String> {
        if self.bit % 8 != 0 {
            return Err(format!(
                "byte read at bit offset {} is not aligned to a byte",
                self.bit
            ));
        }
        let end = self
            .byte_pos()
            .checked_add(count)
            .ok_or("byte offset overflow")?;
        if end > self.data.len() {
            return Err(format!(
                "need {count} bytes at byte {}, only {} bytes left",
                self.byte_pos(),
                self.data.len() - self.byte_pos()
            ));
        }
        let slice = &self.data[self.byte_pos()..end];
        self.bit = end * 8;
        Ok(slice)
    }

    fn read_text(&mut self, count: usize) -> Result<String, String> {
        let bytes = self.read_bytes(count)?;
        Ok(bytes.iter().map(|&byte| byte as char).collect())
    }
}

/// The folder of a Blu-ray disc, with the subfolders its files live in.
#[derive(Debug, Clone)]
pub struct BdmvRoot {
    path: PathBuf,
    playlist_dir: PathBuf,
    clip_info_dir: PathBuf,
    stream_dir: PathBuf,
}

impl BdmvRoot {
    /// Find the `BDMV` folder for a path.
    ///
    /// The path may be the `BDMV` folder itself, the folder that holds it, or
    /// the root of a disc image that holds it.
    pub fn discover(path: &Path) -> Result<BdmvRoot, String> {
        if holds_disc_folders(path) {
            return BdmvRoot::at(path);
        }
        let nested = path.join("BDMV");
        if holds_disc_folders(&nested) {
            return BdmvRoot::at(&nested);
        }
        Err(format!(
            "no BDMV folder with a PLAYLIST, CLIPINF, or STREAM folder was found at {}",
            path.display()
        ))
    }

    /// Open a `BDMV` folder that is already known.
    pub fn at(path: &Path) -> Result<BdmvRoot, String> {
        if !holds_disc_folders(path) {
            return Err(format!(
                "{} holds no PLAYLIST, CLIPINF, or STREAM folder",
                path.display()
            ));
        }
        Ok(BdmvRoot {
            path: path.to_path_buf(),
            playlist_dir: path.join("PLAYLIST"),
            clip_info_dir: path.join("CLIPINF"),
            stream_dir: path.join("STREAM"),
        })
    }

    /// The path of the `BDMV` folder.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The folder holding the movie playlists.
    pub fn playlist_dir(&self) -> &Path {
        &self.playlist_dir
    }

    /// The folder holding the clip information files.
    pub fn clip_info_dir(&self) -> &Path {
        &self.clip_info_dir
    }

    /// The folder holding the transport streams.
    pub fn stream_dir(&self) -> &Path {
        &self.stream_dir
    }

    /// The movie playlists of the disc, in name order.
    pub fn playlists(&self) -> Result<Vec<PathBuf>, String> {
        listed(&self.playlist_dir, "mpls")
    }

    /// The clip information files of the disc, in name order.
    pub fn clip_infos(&self) -> Result<Vec<PathBuf>, String> {
        listed(&self.clip_info_dir, "clpi")
    }

    /// The transport streams of the disc, in name order.
    pub fn streams(&self) -> Result<Vec<PathBuf>, String> {
        if !self.stream_dir.is_dir() {
            return Ok(Vec::new());
        }
        listed(&self.stream_dir, "m2ts")
    }

    /// The title index of the disc, when the disc carries one.
    pub fn index(&self) -> Result<Option<TitleIndex>, String> {
        let path = self.path.join("index.bdmv");
        if !path.is_file() {
            return Ok(None);
        }
        let bytes =
            fs::read(&path).map_err(|err| format!("cannot read {}: {err}", path.display()))?;
        parse_title_index(&bytes).map(Some)
    }
}

/// Whether a folder holds the folders a disc is made of.
///
/// A disc carries its playlists, its clip information, and its transport
/// streams in separate folders. A disc that is missing one of them still
/// plays what it carries, so any one of them marks the folder as a disc.
fn holds_disc_folders(path: &Path) -> bool {
    path.join("PLAYLIST").is_dir() || path.join("CLIPINF").is_dir() || path.join("STREAM").is_dir()
}

/// The files of one folder that carry the given extension.
fn listed(dir: &Path, extension: &str) -> Result<Vec<PathBuf>, String> {
    let entries =
        fs::read_dir(dir).map_err(|err| format!("cannot list {}: {err}", dir.display()))?;
    let mut found = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|err| format!("cannot list {}: {err}", dir.display()))?;
        let path = entry.path();
        let matches = path
            .extension()
            .map(|value| value.eq_ignore_ascii_case(extension))
            .unwrap_or(false);
        if matches && path.is_file() {
            found.push(path);
        }
    }
    found.sort();
    Ok(found)
}

/// The kind of object that names a playlist.
const INDEX_OBJECT_PLAYLIST: u8 = 1;

/// The kind of object that carries a name.
const INDEX_OBJECT_NAMED: u8 = 2;

/// One object of a title index.
///
/// An object either names a playlist the disc can play or carries the name
/// the disc gives to one of its menus. The two forms share one shape on the
/// disc, so one structure carries both.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TitleObject {
    /// The kind of object: one for an object that names a playlist, two for an
    /// object that carries a name.
    pub object_type: u8,
    /// The kind of playback the object describes: zero for a movie and one
    /// for an interactive title, or the same pair numbered from two for an
    /// object that carries a name.
    pub playback_type: u8,
    /// The playlist the object names, when it names one.
    pub playlist_ref: u16,
    /// The name the object carries, when it carries one.
    pub name: String,
}

impl TitleObject {
    /// True when the object names a playlist rather than carrying a name.
    pub fn names_playlist(&self) -> bool {
        self.object_type == INDEX_OBJECT_PLAYLIST
    }

    /// True when the object carries a name rather than naming a playlist.
    pub fn carries_name(&self) -> bool {
        self.object_type == INDEX_OBJECT_NAMED
    }
}

/// The title index of a disc.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TitleIndex {
    /// The version the index was written with.
    pub version: String,
    /// The object the disc plays first, when the disc names a playlist for it.
    pub first_play: Option<TitleObject>,
    /// The menu the disc offers, when the disc gives it a name.
    pub top_menu: Option<TitleObject>,
    /// The objects the disc names as its movie titles, in the order of the disc.
    pub titles: Vec<TitleObject>,
}

/// Read the title index of a disc.
pub fn parse_title_index(bytes: &[u8]) -> Result<TitleIndex, String> {
    if bytes.len() < 40 {
        return Err("a title index needs at least forty bytes".into());
    }
    if &bytes[0..4] != b"INDX" {
        return Err(format!(
            "not a title index: {:?}",
            String::from_utf8_lossy(&bytes[0..4])
        ));
    }
    let version = String::from_utf8_lossy(&bytes[4..8]).into_owned();
    let index_start = u32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    if index_start >= bytes.len() {
        return Err(format!(
            "title index starts at {index_start}, past the end of the data"
        ));
    }
    let mut bits = Bits::new(bytes);
    bits.seek_byte(index_start)?;
    let _length = bits.read_u32()?;
    let root = read_index_object(&mut bits)?;
    let menu = read_index_object(&mut bits)?;
    let title_count = bits.read_u16()?;
    let mut titles = Vec::with_capacity(title_count as usize);
    for _ in 0..title_count {
        let object = read_index_object(&mut bits)?;
        if object.names_playlist() {
            titles.push(object);
        }
    }
    Ok(TitleIndex {
        version,
        first_play: root.names_playlist().then_some(root),
        top_menu: menu.carries_name().then_some(menu),
        titles,
    })
}

/// Read one object of a title index.
///
/// Every object occupies the same space on the disc: the kind of the object
/// and the playback the disc records for it come first, and a playlist
/// reference or a name follows. A kind the format does not define is read as
/// a named object, because the space it takes is the one a name takes.
fn read_index_object(bits: &mut Bits<'_>) -> Result<TitleObject, String> {
    let object_type = bits.read_bits(2)? as u8;
    bits.skip(30)?;
    let playback_type = bits.read_bits(2)? as u8;
    bits.skip(14)?;
    if object_type == INDEX_OBJECT_PLAYLIST {
        let playlist_ref = bits.read_u16()?;
        bits.skip(32)?;
        return Ok(TitleObject {
            object_type,
            playback_type,
            playlist_ref,
            name: String::new(),
        });
    }
    let name = bits.read_text(5)?;
    bits.skip(8)?;
    Ok(TitleObject {
        object_type,
        playback_type,
        playlist_ref: 0,
        name,
    })
}

/// The kind of elementary stream a playlist entry belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamGroup {
    /// The main picture stream.
    Video,
    /// A main sound stream.
    Audio,
    /// A presentation graphic stream, the picture based subtitles.
    PresentationGraphic,
    /// An interactive graphic stream, the menus.
    InteractiveGraphic,
    /// A sound stream that plays alongside the main sound.
    SecondaryAudio,
    /// A picture stream that plays alongside the main picture.
    SecondaryVideo,
    /// An enhancement picture layer.
    PictureInPicture,
    /// An enhancement layer that carries extra picture information.
    EnhancementLayer,
}

/// One elementary stream of a clip, as a playlist records it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamEntry {
    /// The group the stream belongs to.
    pub group: StreamGroup,
    /// The kind of stream entry: a plain stream, a stream of a sub path or a
    /// stream inside the multiplexed path.
    pub stream_type: u8,
    /// The packet identifier the stream is carried on.
    pub pid: Option<u16>,
    /// The sub path the stream belongs to, for a stream outside the main path.
    pub sub_path_id: Option<u8>,
    /// The clip of the sub path the stream belongs to.
    pub sub_clip_id: Option<u8>,
    /// The coding the stream uses.
    pub coding_type: Option<u8>,
    /// The picture format of a video stream.
    pub format: Option<u8>,
    /// The frame rate of a video stream or the sample rate of an audio stream.
    pub rate: Option<u8>,
    /// The language of an audio or subtitle stream.
    pub language: Option<String>,
    /// The dynamic range a video stream was recorded with.
    pub dynamic_range_type: Option<u8>,
    /// The colour space a video stream was recorded with.
    pub color_space: Option<u8>,
}

/// One angle a clip was recorded with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlayAngle {
    /// The clip the angle is recorded in.
    pub clip_id: String,
    /// The container the angle is stored in.
    pub codec_id: String,
    /// The time code sequence the angle starts in.
    pub stc_id: u8,
}

/// One clip of a title.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlayItem {
    /// The clip the item plays.
    pub clip_id: String,
    /// The container the clip is stored in.
    pub codec_id: String,
    /// The time code sequence the item starts in.
    pub stc_id: u8,
    /// The angles of the clip, the first one being the default angle.
    pub angles: Vec<PlayAngle>,
    /// The first clock tick of the item.
    pub in_time: u32,
    /// The clock tick the item ends at.
    pub out_time: u32,
    /// The still mode of the item: zero for a moving picture, one for a still
    /// with a running time and two for a still without one.
    pub still_mode: u8,
    /// The running time of a still.
    pub still_time: u16,
    /// The condition that joins the item to the item before it.
    pub connection_condition: u8,
    /// Whether the item can be started at any point.
    pub random_access_flag: bool,
    /// The elementary streams carried by the clip.
    pub streams: Vec<StreamEntry>,
}

/// One chapter mark of a title.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlayListMark {
    /// The kind of mark: one for an entry point and two for a link point.
    pub mark_type: u8,
    /// The play item the mark belongs to.
    pub play_item_ref: u16,
    /// The clock tick of the mark inside its play item.
    pub time: u32,
    /// The packet identifier the mark enters on.
    pub entry_es_pid: u16,
    /// The length of the mark.
    pub duration: u32,
}

/// One clip of a sub path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubPlayItem {
    /// The clip the item plays.
    pub clip_id: String,
    /// The container the clip is stored in.
    pub codec_id: String,
    /// The time code sequence the item starts in.
    pub stc_id: u8,
    /// The angles of the clip.
    pub angles: Vec<PlayAngle>,
    /// The condition that joins the item to the item before it.
    pub connection_condition: u8,
    /// Whether the item spans more than one clip.
    pub multi_clip: bool,
    /// The first clock tick of the item.
    pub in_time: u32,
    /// The clock tick the item ends at.
    pub out_time: u32,
    /// The play item of the main path the item is synchronised with.
    pub sync_play_item_id: u16,
    /// The clock tick of the synchronisation point.
    pub sync_pts: u32,
}

/// A path beside the main path of a title, such as a menu or a subtitle track.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubPath {
    /// The kind of path.
    pub kind: u8,
    /// Whether the path repeats.
    pub repeat: bool,
    /// The clips of the path.
    pub play_items: Vec<SubPlayItem>,
}

/// A movie playlist, the description of one title.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoviePlaylist {
    /// The version the playlist was written with.
    pub version: String,
    /// The kind of playback the playlist describes: one for a movie and two
    /// for an interactive title.
    pub playback_type: u8,
    /// The number of times the playlist was played.
    pub playback_count: u16,
    /// Whether the playlist can be started at any point.
    pub random_access_flag: bool,
    /// The clips of the title.
    pub play_items: Vec<PlayItem>,
    /// The chapter marks of the title.
    pub marks: Vec<PlayListMark>,
    /// The paths beside the main path.
    pub sub_paths: Vec<SubPath>,
}

impl MoviePlaylist {
    /// The length of the title in seconds.
    pub fn duration_seconds(&self) -> u64 {
        let ticks: u64 = self
            .play_items
            .iter()
            .map(|item| u64::from(item.out_time.saturating_sub(item.in_time)))
            .sum();
        ticks / CLIP_TIME_BASE
    }

    /// The clips the title is made of, in playing order.
    pub fn clip_ids(&self) -> Vec<&str> {
        self.play_items
            .iter()
            .map(|item| item.clip_id.as_str())
            .collect()
    }

    /// The chapter marks of the title, ordered by the play item they belong to
    /// and by their place inside it.
    pub fn chapter_marks(&self) -> Vec<&PlayListMark> {
        let mut marks: Vec<&PlayListMark> = self.marks.iter().collect();
        marks.sort_by_key(|mark| (mark.play_item_ref, mark.time));
        marks
    }

    /// The length of the title in milliseconds.
    pub fn duration_ms(&self) -> u64 {
        let ticks: u64 = self
            .play_items
            .iter()
            .map(|item| u64::from(item.out_time.saturating_sub(item.in_time)))
            .sum();
        ticks * 1000 / CLIP_TIME_BASE
    }

    /// The chapter marks of the title as places in milliseconds from its start.
    ///
    /// A mark names a place inside the play item it belongs to, so the place
    /// of the item it sits in is added to it.
    pub fn chapter_positions_ms(&self) -> Vec<u64> {
        let mut starts = Vec::with_capacity(self.play_items.len());
        let mut elapsed = 0u64;
        for item in &self.play_items {
            starts.push(elapsed);
            elapsed += u64::from(item.out_time.saturating_sub(item.in_time));
        }
        self.chapter_marks()
            .iter()
            .filter(|mark| mark.mark_type == 1)
            .filter_map(|mark| {
                let item = self.play_items.get(mark.play_item_ref as usize)?;
                let start = *starts.get(mark.play_item_ref as usize)?;
                let inside = u64::from(mark.time.saturating_sub(item.in_time));
                Some((start + inside) * 1000 / CLIP_TIME_BASE)
            })
            .collect()
    }

    /// Whether the picture of the title is widescreen.
    ///
    /// The picture format of the main picture stream names the shape of the
    /// frame. A title whose format is not known is read as widescreen, the
    /// shape most discs carry.
    pub fn is_widescreen(&self) -> bool {
        let format = self
            .play_items
            .iter()
            .flat_map(|item| item.streams.iter())
            .find(|entry| entry.group == StreamGroup::Video)
            .and_then(|entry| entry.format);
        match format {
            // The picture formats that carry a square frame are the ones
            // recorded for television; every other format is widescreen.
            Some(1) | Some(2) | Some(3) | Some(7) => false,
            _ => true,
        }
    }
}

/// Read a movie playlist.
pub fn parse_playlist(bytes: &[u8]) -> Result<MoviePlaylist, String> {
    if bytes.len() < 40 {
        return Err("a playlist needs at least forty bytes".into());
    }
    if &bytes[0..4] != b"MPLS" {
        return Err(format!(
            "not a playlist: {:?}",
            String::from_utf8_lossy(&bytes[0..4])
        ));
    }
    let version = String::from_utf8_lossy(&bytes[4..8]).into_owned();
    let list_pos = u32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    let mark_pos = u32::from_be_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;

    let mut bits = Bits::new(bytes);
    bits.seek_byte(40)?;
    let _app_length = bits.read_u32()?;
    bits.skip(8)?;
    let playback_type = bits.read_u8()?;
    let playback_count = if playback_type == 2 || playback_type == 3 {
        bits.read_u16()?
    } else {
        bits.skip(16)?;
        0
    };
    bits.skip(64)?;
    let random_access_flag = bits.read_flag()?;
    bits.skip(15)?;

    if list_pos >= bytes.len() {
        return Err(format!(
            "playlist starts at {list_pos}, past the end of the data"
        ));
    }
    bits.seek_byte(list_pos)?;
    let _list_length = bits.read_u32()?;
    bits.skip(16)?;
    let item_count = bits.read_u16()?;
    let sub_path_count = bits.read_u16()?;
    let mut play_items = Vec::with_capacity(item_count as usize);
    for _ in 0..item_count {
        play_items.push(read_play_item(&mut bits)?);
    }
    let mut sub_paths = Vec::with_capacity(sub_path_count as usize);
    for _ in 0..sub_path_count {
        sub_paths.push(read_sub_path(&mut bits)?);
    }

    let mut marks = Vec::new();
    if mark_pos != 0 && mark_pos < bytes.len() {
        bits.seek_byte(mark_pos)?;
        let _mark_length = bits.read_u32()?;
        let mark_count = bits.read_u16()?;
        marks.reserve(mark_count as usize);
        for _ in 0..mark_count {
            marks.push(read_play_list_mark(&mut bits)?);
        }
    }

    Ok(MoviePlaylist {
        version,
        playback_type,
        playback_count,
        random_access_flag,
        play_items,
        marks,
        sub_paths,
    })
}

/// Read one clip of a playlist.
fn read_play_item(bits: &mut Bits<'_>) -> Result<PlayItem, String> {
    let length = bits.read_u16()? as usize;
    let start = bits.byte_pos();
    if length < 18 {
        return Err(format!("play item at byte {start} claims {length} bytes"));
    }
    if bits.bits_left() / 8 < length {
        return Err(format!(
            "play item at byte {start} runs past the end of the data"
        ));
    }
    let clip_id = bits.read_text(5)?;
    let codec_id = bits.read_text(4)?;
    bits.skip(11)?;
    let multi_angle = bits.read_flag()?;
    let connection_condition = bits.read_bits(4)? as u8;
    let stc_id = bits.read_u8()?;
    let in_time = bits.read_u32()?;
    let out_time = bits.read_u32()?;
    bits.skip(64)?;
    let random_access_flag = bits.read_flag()?;
    bits.skip(7)?;
    let still_mode = bits.read_u8()?;
    let still_time = if still_mode == 1 {
        bits.read_u16()?
    } else {
        bits.skip(16)?;
        0
    };

    let mut angles = Vec::new();
    if multi_angle {
        let angle_count = bits.read_u8()?;
        bits.skip(6)?;
        bits.skip(1)?;
        bits.skip(1)?;
        angles.push(PlayAngle {
            clip_id: clip_id.clone(),
            codec_id: codec_id.clone(),
            stc_id,
        });
        for _ in 1..angle_count.max(1) {
            let angle_clip = bits.read_text(5)?;
            let angle_codec = bits.read_text(4)?;
            let angle_stc = bits.read_u8()?;
            angles.push(PlayAngle {
                clip_id: angle_clip,
                codec_id: angle_codec,
                stc_id: angle_stc,
            });
        }
    } else {
        angles.push(PlayAngle {
            clip_id: clip_id.clone(),
            codec_id: codec_id.clone(),
            stc_id,
        });
    }

    let streams = read_stream_table(bits)?;

    bits.seek_byte(start + length)?;

    Ok(PlayItem {
        clip_id,
        codec_id,
        stc_id,
        angles,
        in_time,
        out_time,
        still_mode,
        still_time,
        connection_condition,
        random_access_flag,
        streams,
    })
}

/// Read the elementary stream table of a clip.
fn read_stream_table(bits: &mut Bits<'_>) -> Result<Vec<StreamEntry>, String> {
    let length = bits.read_u16()? as usize;
    let start = bits.byte_pos();
    bits.skip(16)?;
    let video = bits.read_u8()?;
    let audio = bits.read_u8()?;
    let presentation = bits.read_u8()?;
    let interactive = bits.read_u8()?;
    let secondary_audio = bits.read_u8()?;
    let secondary_video = bits.read_u8()?;
    let picture_in_picture = bits.read_u8()?;
    let enhancement = bits.read_u8()?;
    bits.skip(32)?;

    let mut streams = Vec::new();
    for _ in 0..video {
        streams.push(read_stream_entry(bits, StreamGroup::Video)?);
    }
    for _ in 0..audio {
        streams.push(read_stream_entry(bits, StreamGroup::Audio)?);
    }
    for _ in 0..presentation {
        streams.push(read_stream_entry(bits, StreamGroup::PresentationGraphic)?);
    }
    for _ in 0..picture_in_picture {
        streams.push(read_stream_entry(bits, StreamGroup::PictureInPicture)?);
    }
    for _ in 0..interactive {
        streams.push(read_stream_entry(bits, StreamGroup::InteractiveGraphic)?);
    }
    for _ in 0..secondary_audio {
        streams.push(read_stream_entry(bits, StreamGroup::SecondaryAudio)?);
        read_secondary_audio_attributes(bits)?;
    }
    for _ in 0..secondary_video {
        streams.push(read_stream_entry(bits, StreamGroup::SecondaryVideo)?);
        read_secondary_video_attributes(bits)?;
    }
    for _ in 0..enhancement {
        streams.push(read_stream_entry(bits, StreamGroup::EnhancementLayer)?);
    }

    bits.seek_byte(start + length)?;
    Ok(streams)
}

/// Read the extra attributes that follow one secondary audio stream entry.
///
/// The entry names the sound streams of the main track it is paired with.
fn read_secondary_audio_attributes(bits: &mut Bits<'_>) -> Result<(), String> {
    let count = bits.read_u8()? as usize;
    bits.skip(8)?;
    for _ in 0..count {
        bits.skip(8)?;
    }
    if count % 2 == 1 {
        bits.skip(8)?;
    }
    Ok(())
}

/// Read the extra attributes that follow one secondary video stream entry.
///
/// The entry names the sound streams and the picture in picture streams it
/// is paired with.
fn read_secondary_video_attributes(bits: &mut Bits<'_>) -> Result<(), String> {
    for _ in 0..2 {
        let count = bits.read_u8()? as usize;
        bits.skip(8)?;
        for _ in 0..count {
            bits.skip(8)?;
        }
        if count % 2 == 1 {
            bits.skip(8)?;
        }
    }
    Ok(())
}

/// Read one entry of an elementary stream table.
fn read_stream_entry(bits: &mut Bits<'_>, group: StreamGroup) -> Result<StreamEntry, String> {
    let mut entry = StreamEntry {
        group,
        stream_type: 0,
        pid: None,
        sub_path_id: None,
        sub_clip_id: None,
        coding_type: None,
        format: None,
        rate: None,
        language: None,
        dynamic_range_type: None,
        color_space: None,
    };
    let length = bits.read_u8()? as usize;
    let start = bits.byte_pos();
    entry.stream_type = bits.read_u8()?;
    match entry.stream_type {
        1 => entry.pid = Some(bits.read_u16()?),
        2 => {
            entry.sub_path_id = Some(bits.read_u8()?);
            entry.sub_clip_id = Some(bits.read_u8()?);
            entry.pid = Some(bits.read_u16()?);
        }
        3 | 4 => {
            entry.sub_path_id = Some(bits.read_u8()?);
            entry.pid = Some(bits.read_u16()?);
        }
        _ => {}
    }
    bits.seek_byte(start + length)?;

    let length = bits.read_u8()? as usize;
    let start = bits.byte_pos();
    let coding_type = bits.read_u8()?;
    entry.coding_type = Some(coding_type);
    match coding_type {
        0x01 | 0x02 | 0xea | 0x1b | 0x20 | 0x24 => {
            entry.format = Some(bits.read_bits(4)? as u8);
            entry.rate = Some(bits.read_bits(4)? as u8);
            if coding_type == 0x24 {
                entry.dynamic_range_type = Some(bits.read_bits(4)? as u8);
                entry.color_space = Some(bits.read_bits(4)? as u8);
            }
        }
        0x03 | 0x04 | 0x80 | 0x81 | 0x82 | 0x83 | 0x84 | 0x85 | 0x86 | 0xa1 | 0xa2 => {
            entry.format = Some(bits.read_bits(4)? as u8);
            entry.rate = Some(bits.read_bits(4)? as u8);
            entry.language = Some(bits.read_text(3)?);
        }
        0x90 | 0x91 | 0xa0 => {
            entry.language = Some(bits.read_text(3)?);
        }
        0x92 => {
            bits.skip(8)?;
            entry.language = Some(bits.read_text(3)?);
        }
        _ => {}
    }
    bits.seek_byte(start + length)?;
    Ok(entry)
}

/// Read one chapter mark of a playlist.
fn read_play_list_mark(bits: &mut Bits<'_>) -> Result<PlayListMark, String> {
    bits.skip(8)?;
    let mark_type = bits.read_u8()?;
    let play_item_ref = bits.read_u16()?;
    let time = bits.read_u32()?;
    let entry_es_pid = bits.read_u16()?;
    let duration = bits.read_u32()?;
    Ok(PlayListMark {
        mark_type,
        play_item_ref,
        time,
        entry_es_pid,
        duration,
    })
}

/// Read one path beside the main path of a title.
fn read_sub_path(bits: &mut Bits<'_>) -> Result<SubPath, String> {
    let length = bits.read_u32()? as usize;
    let start = bits.byte_pos();
    bits.skip(8)?;
    let kind = bits.read_u8()?;
    bits.skip(15)?;
    let repeat = bits.read_flag()?;
    bits.skip(8)?;
    let item_count = bits.read_u8()?;
    let mut play_items = Vec::with_capacity(item_count as usize);
    for _ in 0..item_count {
        play_items.push(read_sub_play_item(bits)?);
    }
    bits.seek_byte(start + length)?;
    Ok(SubPath {
        kind,
        repeat,
        play_items,
    })
}

/// Read one clip of a path beside the main path.
fn read_sub_play_item(bits: &mut Bits<'_>) -> Result<SubPlayItem, String> {
    let length = bits.read_u16()? as usize;
    let start = bits.byte_pos();
    if length < 24 {
        return Err(format!(
            "sub play item at byte {start} claims {length} bytes"
        ));
    }
    if bits.bits_left() / 8 < length {
        return Err(format!(
            "sub play item at byte {start} runs past the end of the data"
        ));
    }
    let clip_id = bits.read_text(5)?;
    let codec_id = bits.read_text(4)?;
    bits.skip(27)?;
    let connection_condition = bits.read_bits(4)? as u8;
    let multi_clip = bits.read_flag()?;
    let stc_id = bits.read_u8()?;
    let in_time = bits.read_u32()?;
    let out_time = bits.read_u32()?;
    let sync_play_item_id = bits.read_u16()?;
    let sync_pts = bits.read_u32()?;
    let clip_count = if multi_clip {
        let count = bits.read_u8()?;
        count.max(1)
    } else {
        1
    };
    let mut angles = vec![PlayAngle {
        clip_id: clip_id.clone(),
        codec_id: codec_id.clone(),
        stc_id,
    }];
    for _ in 1..clip_count {
        let angle_clip = bits.read_text(5)?;
        let angle_codec = bits.read_text(4)?;
        let angle_stc = bits.read_u8()?;
        angles.push(PlayAngle {
            clip_id: angle_clip,
            codec_id: angle_codec,
            stc_id: angle_stc,
        });
    }
    bits.seek_byte(start + length)?;
    Ok(SubPlayItem {
        clip_id,
        codec_id,
        stc_id,
        angles,
        connection_condition,
        multi_clip,
        in_time,
        out_time,
        sync_play_item_id,
        sync_pts,
    })
}

/// The timing of one clip, as the clip information file records it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StcSequence {
    /// The packet identifier the clock reference is carried on.
    pub pcr_pid: u16,
    /// The source packet the sequence starts at.
    pub spn_start: u32,
    /// The clock tick the sequence starts at.
    pub presentation_start: u32,
    /// The clock tick the sequence ends at.
    pub presentation_end: u32,
}

/// One address time code sequence of a clip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AtcSequence {
    /// The source packet the sequence starts at.
    pub spn_start: u32,
    /// The index of the first time code sequence inside the address sequence.
    pub offset_stc_id: u8,
    /// The time code sequences of the address sequence.
    pub stc_sequences: Vec<StcSequence>,
}

/// The timing of a clip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SequenceInfo {
    /// The address time code sequences of the clip.
    pub atc_sequences: Vec<AtcSequence>,
}

/// One elementary stream of a clip, as the clip information file records it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProgramStream {
    /// The packet identifier the stream is carried on.
    pub pid: u16,
    /// The coding the stream uses.
    pub coding_type: u8,
    /// The picture format of a video stream.
    pub format: Option<u8>,
    /// The frame rate of a video stream or the sample rate of an audio stream.
    pub rate: Option<u8>,
    /// The language of an audio or subtitle stream.
    pub language: Option<String>,
    /// The dynamic range a video stream was recorded with.
    pub dynamic_range_type: Option<u8>,
    /// The colour space a video stream was recorded with.
    pub color_space: Option<u8>,
}

/// One program of a clip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProgramInfo {
    /// The source packet the program starts at.
    pub spn_start: u32,
    /// The packet identifier the program map is carried on.
    pub program_map_pid: u16,
    /// The elementary streams of the program.
    pub streams: Vec<ProgramStream>,
}

/// One mark inside a clip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClipMark {
    /// The kind of mark: one for an entry point and two for a link point.
    pub mark_type: u8,
    /// The entry point map the mark refers to.
    pub ref_to_ep_map: u16,
    /// The clock tick of the mark.
    pub mark_time: u32,
    /// The packet identifier the mark enters on.
    pub entry_es_pid: u16,
    /// The length of the mark.
    pub duration: u32,
}

/// One coarse entry point of a stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoarseEntry {
    /// The index of the fine entry point the coarse entry refers to.
    pub fine_index: u32,
    /// The clock tick of the entry point.
    pub pts: u32,
    /// The source packet the entry point is at.
    pub source_packet: u32,
}

/// One fine entry point of a stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FineEntry {
    /// Whether the entry point is where an angle changes.
    pub angle_change_point: bool,
    /// The offset of the entry point inside its source packet.
    pub end_position_offset: u8,
    /// The clock tick of the entry point.
    pub pts: u32,
    /// The source packet the entry point is at.
    pub source_packet: u32,
}

/// The entry point index of one stream of a clip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EpMap {
    /// The packet identifier the stream is carried on.
    pub pid: u16,
    /// The kind of stream the map describes.
    pub stream_type: u8,
    /// The coarse entry points of the stream.
    pub coarse: Vec<CoarseEntry>,
    /// The fine entry points of the stream.
    pub fine: Vec<FineEntry>,
}

/// The entry point index of a clip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClipIndex {
    /// The kind of index.
    pub kind: u8,
    /// The entry point maps of the clip, one per stream.
    pub maps: Vec<EpMap>,
}

/// The information file of one clip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClipInfo {
    /// The version the file was written with.
    pub version: String,
    /// The kind of stream the clip carries.
    pub clip_stream_type: u8,
    /// The kind of application the clip was written for.
    pub application_type: u8,
    /// The number of source packets the clip holds.
    pub source_packets: u32,
    /// The timing of the clip.
    pub sequence: SequenceInfo,
    /// The programs of the clip.
    pub programs: Vec<ProgramInfo>,
    /// The marks inside the clip.
    pub marks: Vec<ClipMark>,
    /// The entry point index of the clip.
    pub index: Option<ClipIndex>,
}

impl ClipInfo {
    /// The length of the clip in seconds.
    ///
    /// The timing of the clip names the place its first and its last picture
    /// are shown at.
    pub fn duration_seconds(&self) -> u64 {
        let start = self
            .sequence
            .atc_sequences
            .iter()
            .flat_map(|atc| atc.stc_sequences.iter())
            .map(|stc| stc.presentation_start)
            .min();
        let end = self
            .sequence
            .atc_sequences
            .iter()
            .flat_map(|atc| atc.stc_sequences.iter())
            .map(|stc| stc.presentation_end)
            .max();
        match (start, end) {
            (Some(first), Some(last)) if last > first => u64::from(last - first) / CLIP_TIME_BASE,
            _ => 0,
        }
    }

    /// The packet identifiers of the clip that carry a picture stream.
    pub fn video_pids(&self) -> Vec<u16> {
        self.pids_of_kind(StreamKind::Video)
    }

    /// The packet identifiers of the clip that carry a sound stream.
    pub fn audio_pids(&self) -> Vec<u16> {
        self.pids_of_kind(StreamKind::Audio)
    }

    /// The packet identifiers of the clip that carry a subtitle stream.
    pub fn subtitle_pids(&self) -> Vec<u16> {
        self.pids_of_kind(StreamKind::Subtitles)
    }

    /// The packet identifiers of the clip that carry a stream of one kind.
    pub fn pids_of_kind(&self, kind: StreamKind) -> Vec<u16> {
        let mut pids = Vec::new();
        for program in &self.programs {
            for stream in &program.streams {
                if classify_coding_type(stream.coding_type) == kind {
                    pids.push(stream.pid);
                }
            }
        }
        pids
    }
}

/// Read a clip information file.
pub fn parse_clip_info(bytes: &[u8]) -> Result<ClipInfo, String> {
    if bytes.len() < 40 {
        return Err("a clip information file needs at least forty bytes".into());
    }
    if &bytes[0..4] != b"HDMV" {
        return Err(format!(
            "not a clip information file: {:?}",
            String::from_utf8_lossy(&bytes[0..4])
        ));
    }
    let version = String::from_utf8_lossy(&bytes[4..8]).into_owned();
    let sequence_pos = u32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    let program_pos = u32::from_be_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    let index_pos = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as usize;
    let mark_pos = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]) as usize;

    let mut bits = Bits::new(bytes);
    bits.seek_byte(40)?;
    let _clip_length = bits.read_u32()?;
    bits.skip(16)?;
    let clip_stream_type = bits.read_u8()?;
    let application_type = bits.read_u8()?;
    bits.skip(31)?;
    let atc_delta = bits.read_flag()?;
    let _ts_recording_rate = bits.read_u32()?;
    let source_packets = bits.read_u32()?;
    bits.skip(128 * 8)?;
    let type_length = bits.read_u16()? as usize;
    let type_start = bits.byte_pos();
    if type_length > 0 {
        bits.seek_byte(type_start + type_length)?;
    }
    if atc_delta {
        bits.skip(8)?;
        let count = bits.read_u8()?;
        for _ in 0..count {
            bits.skip(32)?;
            bits.skip(5 * 8)?;
            bits.skip(4 * 8)?;
            bits.skip(8)?;
        }
    }
    if application_type == 6 {
        bits.skip(8)?;
        let count = bits.read_u8()?;
        for _ in 0..count {
            bits.skip(5 * 8)?;
            bits.skip(8)?;
        }
    }

    let sequence = read_sequence_info(&mut bits, sequence_pos)?;
    let programs = read_program_info(&mut bits, program_pos)?;
    let marks = read_clip_marks(&mut bits, mark_pos)?;
    let index = read_clip_index(&mut bits, index_pos)?;

    Ok(ClipInfo {
        version,
        clip_stream_type,
        application_type,
        source_packets,
        sequence,
        programs,
        marks,
        index,
    })
}

/// Read the timing of a clip.
fn read_sequence_info(bits: &mut Bits<'_>, position: usize) -> Result<SequenceInfo, String> {
    if position == 0 || position >= bits.data.len() {
        return Ok(SequenceInfo {
            atc_sequences: Vec::new(),
        });
    }
    bits.seek_byte(position)?;
    let _length = bits.read_u32()?;
    bits.skip(8)?;
    let atc_count = bits.read_u8()?;
    let mut atc_sequences = Vec::with_capacity(atc_count as usize);
    for _ in 0..atc_count {
        let spn_start = bits.read_u32()?;
        let stc_count = bits.read_u8()?;
        let offset_stc_id = bits.read_u8()?;
        let mut stc_sequences = Vec::with_capacity(stc_count as usize);
        for _ in 0..stc_count {
            let pcr_pid = bits.read_u16()?;
            let spn = bits.read_u32()?;
            let presentation_start = bits.read_u32()?;
            let presentation_end = bits.read_u32()?;
            stc_sequences.push(StcSequence {
                pcr_pid,
                spn_start: spn,
                presentation_start,
                presentation_end,
            });
        }
        atc_sequences.push(AtcSequence {
            spn_start,
            offset_stc_id,
            stc_sequences,
        });
    }
    Ok(SequenceInfo { atc_sequences })
}

/// Read the programs of a clip.
fn read_program_info(bits: &mut Bits<'_>, position: usize) -> Result<Vec<ProgramInfo>, String> {
    if position == 0 || position >= bits.data.len() {
        return Ok(Vec::new());
    }
    bits.seek_byte(position)?;
    let _length = bits.read_u32()?;
    bits.skip(8)?;
    let program_count = bits.read_u8()?;
    let mut programs = Vec::with_capacity(program_count as usize);
    for _ in 0..program_count {
        let spn_start = bits.read_u32()?;
        let program_map_pid = bits.read_u16()?;
        let stream_count = bits.read_u8()?;
        let _group_count = bits.read_u8()?;
        let mut streams = Vec::with_capacity(stream_count as usize);
        for _ in 0..stream_count {
            streams.push(read_program_stream(bits)?);
        }
        programs.push(ProgramInfo {
            spn_start,
            program_map_pid,
            streams,
        });
    }
    Ok(programs)
}

/// Read one elementary stream of a program.
fn read_program_stream(bits: &mut Bits<'_>) -> Result<ProgramStream, String> {
    let pid = bits.read_u16()?;
    let length = bits.read_u8()? as usize;
    let start = bits.byte_pos();
    let coding_type = bits.read_u8()?;
    let mut stream = ProgramStream {
        pid,
        coding_type,
        format: None,
        rate: None,
        language: None,
        dynamic_range_type: None,
        color_space: None,
    };
    match coding_type {
        0x01 | 0x02 | 0xea | 0x1b | 0x20 | 0x24 => {
            stream.format = Some(bits.read_bits(4)? as u8);
            stream.rate = Some(bits.read_bits(4)? as u8);
            bits.skip(4)?;
            bits.skip(2)?;
            bits.skip(1)?;
            if coding_type == 0x24 {
                bits.skip(1)?;
                stream.dynamic_range_type = Some(bits.read_bits(4)? as u8);
                stream.color_space = Some(bits.read_bits(4)? as u8);
                bits.skip(1)?;
                bits.skip(7)?;
            } else {
                bits.skip(17)?;
            }
        }
        0x03 | 0x04 | 0x80 | 0x81 | 0x82 | 0x83 | 0x84 | 0x85 | 0x86 | 0xa1 | 0xa2 => {
            stream.format = Some(bits.read_bits(4)? as u8);
            stream.rate = Some(bits.read_bits(4)? as u8);
            stream.language = Some(bits.read_text(3)?);
        }
        0x90 | 0x91 | 0xa0 => {
            stream.language = Some(bits.read_text(3)?);
            bits.skip(8)?;
        }
        0x92 => {
            bits.skip(8)?;
            stream.language = Some(bits.read_text(3)?);
        }
        _ => {}
    }
    bits.seek_byte(start + length)?;
    Ok(stream)
}

/// Read the marks inside a clip.
fn read_clip_marks(bits: &mut Bits<'_>, position: usize) -> Result<Vec<ClipMark>, String> {
    if position == 0 || position >= bits.data.len() {
        return Ok(Vec::new());
    }
    bits.seek_byte(position)?;
    let _length = bits.read_u32()?;
    bits.skip(8)?;
    let count = bits.read_u16()?;
    let mut marks = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let length = bits.read_u8()?;
        if length != 14 {
            return Err(format!("clip mark claims {length} bytes"));
        }
        let mark_type = bits.read_u8()?;
        let ref_to_ep_map = bits.read_u16()?;
        let mark_time = bits.read_u32()?;
        let entry_es_pid = bits.read_u16()?;
        let duration = bits.read_u32()?;
        marks.push(ClipMark {
            mark_type,
            ref_to_ep_map,
            mark_time,
            entry_es_pid,
            duration,
        });
    }
    Ok(marks)
}

/// Read the entry point index of a clip.
fn read_clip_index(bits: &mut Bits<'_>, position: usize) -> Result<Option<ClipIndex>, String> {
    if position == 0 || position >= bits.data.len() {
        return Ok(None);
    }
    bits.seek_byte(position)?;
    let length = bits.read_u32()? as usize;
    if length == 0 {
        return Ok(None);
    }
    let end = position + 4 + length;
    if end > bits.data.len() {
        return Ok(None);
    }
    bits.skip(12)?;
    let kind = bits.read_bits(4)? as u8;
    let map_base = bits.byte_pos();
    if map_base + 2 > end {
        return Ok(Some(ClipIndex {
            kind,
            maps: Vec::new(),
        }));
    }
    bits.skip(8)?;
    let map_count = bits.read_u8()?;
    let mut maps = Vec::with_capacity(map_count as usize);
    for _ in 0..map_count {
        let pid = bits.read_u16()?;
        bits.skip(10)?;
        let stream_type = bits.read_bits(4)? as u8;
        let coarse_count = bits.read_u16()? as usize;
        let fine_count = bits.read_bits(18)? as usize;
        let map_start = bits.read_u32()? as usize + map_base;
        let (coarse, fine) = read_ep_map(bits, map_start, coarse_count, fine_count)?;
        maps.push(EpMap {
            pid,
            stream_type,
            coarse,
            fine,
        });
    }
    Ok(Some(ClipIndex { kind, maps }))
}

/// Read the entry points of one stream of a clip.
fn read_ep_map(
    bits: &mut Bits<'_>,
    position: usize,
    coarse_count: usize,
    fine_count: usize,
) -> Result<(Vec<CoarseEntry>, Vec<FineEntry>), String> {
    bits.seek_byte(position)?;
    let fine_start = bits.read_u32()? as usize;
    let mut coarse = Vec::with_capacity(coarse_count);
    for _ in 0..coarse_count {
        let fine_index = bits.read_bits(18)? as u32;
        let pts = bits.read_bits(14)? as u32;
        let source_packet = bits.read_u32()?;
        coarse.push(CoarseEntry {
            fine_index,
            pts,
            source_packet,
        });
    }
    bits.seek_byte(position + fine_start)?;
    let mut fine = Vec::with_capacity(fine_count);
    for _ in 0..fine_count {
        let angle_change_point = bits.read_flag()?;
        let end_position_offset = bits.read_bits(3)? as u8;
        let pts = bits.read_bits(11)? as u32;
        let source_packet = bits.read_bits(17)? as u32;
        fine.push(FineEntry {
            angle_change_point,
            end_position_offset,
            pts,
            source_packet,
        });
    }
    Ok((coarse, fine))
}

/// The kind of elementary stream carried on a packet identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamKind {
    /// A picture stream.
    Video,
    /// A sound stream.
    Audio,
    /// A subtitle stream.
    Subtitles,
    /// A stream of private data that carries no known coding.
    Data,
    /// A stream whose kind is not known.
    Unknown,
}

/// The kind of stream a transport stream type names.
pub fn classify_stream_type(stream_type: u8, registration: Option<&str>) -> StreamKind {
    if let Some(name) = registration {
        if name == "PGS" {
            return StreamKind::Subtitles;
        }
    }
    match stream_type {
        0x01 | 0x02 | 0x10 | 0x1b | 0x24 => StreamKind::Video,
        0x03 | 0x04 | 0x0f | 0x11 | 0x80 | 0x81 | 0x82 | 0x83 | 0x84 | 0x85 | 0x87 | 0x88
        | 0x89 | 0x8a | 0xa1 | 0xa2 => StreamKind::Audio,
        0x06 | 0x86 => StreamKind::Data,
        _ => StreamKind::Unknown,
    }
}

/// The kind of stream a clip information coding type names.
pub fn classify_coding_type(coding_type: u8) -> StreamKind {
    match coding_type {
        0x01 | 0x02 | 0x1b | 0x20 | 0x24 | 0xea => StreamKind::Video,
        0x03 | 0x04 | 0x80 | 0x81 | 0x82 | 0x83 | 0x84 | 0x85 | 0x86 | 0xa1 | 0xa2 => {
            StreamKind::Audio
        }
        0x90 | 0x91 | 0x92 | 0xa0 => StreamKind::Subtitles,
        _ => StreamKind::Unknown,
    }
}

/// The header of a transport packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransportHeader {
    /// The packet identifier.
    pub pid: u16,
    /// Whether the packet arrived with an uncorrectable error.
    pub transport_error: bool,
    /// Whether the payload starts a new unit.
    pub payload_unit_start: bool,
    /// Whether the packet carries a higher priority.
    pub priority: bool,
    /// The scrambling applied to the payload.
    pub scrambling: u8,
    /// Which parts of the packet carry data.
    pub adaptation_control: u8,
    /// The counter that shows what the packet continues.
    pub continuity_counter: u8,
}

impl TransportHeader {
    /// Read the header of a transport packet.
    pub fn parse(bytes: &[u8]) -> Result<TransportHeader, String> {
        if bytes.len() < 4 {
            return Err("a transport packet needs at least four bytes".into());
        }
        if bytes[0] != 0x47 {
            return Err(format!(
                "transport packet does not start with a sync byte: 0x{:02x}",
                bytes[0]
            ));
        }
        Ok(TransportHeader {
            pid: (u16::from(bytes[1] & 0x1f) << 8) | u16::from(bytes[2]),
            transport_error: bytes[1] & 0x80 != 0,
            payload_unit_start: bytes[1] & 0x40 != 0,
            priority: bytes[1] & 0x20 != 0,
            scrambling: (bytes[3] >> 6) & 0x03,
            adaptation_control: (bytes[3] >> 4) & 0x03,
            continuity_counter: bytes[3] & 0x0f,
        })
    }

    /// Whether the packet carries a payload.
    pub fn has_payload(&self) -> bool {
        self.adaptation_control & 0x01 != 0
    }

    /// Whether the packet carries an adaptation field.
    pub fn has_adaptation(&self) -> bool {
        self.adaptation_control & 0x02 != 0
    }
}

/// The clock reference carried in an adaptation field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProgramClockReference {
    /// The clock value in units of the 27 megahertz system clock.
    pub base: u64,
    /// The extension of the clock value in units of the 300 megahertz clock.
    pub extension: u16,
}

/// The adaptation field of a transport packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdaptationField {
    /// The length of the field.
    pub length: u8,
    /// Whether the continuity counter was broken.
    pub discontinuity: bool,
    /// Whether the payload starts a new unit.
    pub random_access: bool,
    /// Whether the packet carries a higher priority.
    pub elementary_stream_priority: bool,
    /// The clock reference the packet carries.
    pub program_clock_reference: Option<ProgramClockReference>,
    /// Whether the field carries private data.
    pub private_data: bool,
}

/// Read the adaptation field of a transport packet.
pub fn parse_adaptation_field(bytes: &[u8]) -> Result<AdaptationField, String> {
    if bytes.is_empty() {
        return Err("an adaptation field needs a length byte".into());
    }
    let length = bytes[0] as usize;
    if bytes.len() < length + 1 {
        return Err(format!(
            "adaptation field claims {length} bytes, only {} are present",
            bytes.len() - 1
        ));
    }
    let body = &bytes[1..length + 1];
    let mut field = AdaptationField {
        length: length as u8,
        discontinuity: false,
        random_access: false,
        elementary_stream_priority: false,
        program_clock_reference: None,
        private_data: false,
    };
    if body.is_empty() {
        return Ok(field);
    }
    field.discontinuity = body[0] & 0x80 != 0;
    field.random_access = body[0] & 0x40 != 0;
    field.elementary_stream_priority = body[0] & 0x20 != 0;
    let mut position = 1usize;
    if body[0] & 0x10 != 0 {
        if body.len() < position + 6 {
            return Err("adaptation field is too short for a clock reference".into());
        }
        let base = (u64::from(body[position]) << 25)
            | (u64::from(body[position + 1]) << 17)
            | (u64::from(body[position + 2]) << 9)
            | (u64::from(body[position + 3]) << 1)
            | (u64::from(body[position + 4]) >> 7);
        // The extension is nine bits: the low seven bits of the fifth byte,
        // then the top and the low bit of the sixth byte.
        let extension = (u16::from(body[position + 4] & 0x7f) << 2)
            | (u16::from(body[position + 5] & 0x80) >> 6)
            | u16::from(body[position + 5] & 0x01);
        field.program_clock_reference = Some(ProgramClockReference { base, extension });
        position += 6;
    }
    if position < body.len() && body[position] & 0x20 != 0 {
        field.private_data = true;
    }
    Ok(field)
}

/// One packetized elementary stream unit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PesPacket {
    /// The packet identifier the unit was carried on.
    pub pid: u16,
    /// The kind of elementary stream the unit carries.
    pub stream_id: u8,
    /// The clock tick the unit is shown at.
    pub presentation_time: Option<u64>,
    /// The clock tick the unit is decoded at.
    pub decode_time: Option<u64>,
    /// The elementary stream data of the unit.
    pub payload: Vec<u8>,
}

/// Read the timestamp of a packetized elementary stream header.
fn read_timestamp(bytes: &[u8]) -> Option<u64> {
    if bytes.len() < 5 {
        return None;
    }
    Some(
        (u64::from(bytes[0] & 0x0e) << 29)
            | (u64::from(bytes[1]) << 22)
            | (u64::from(bytes[2] & 0xfe) << 14)
            | (u64::from(bytes[3]) << 7)
            | (u64::from(bytes[4] & 0xfe) >> 1),
    )
}

/// Read one packetized elementary stream unit from the bytes of a payload.
pub fn parse_pes(pid: u16, bytes: &[u8]) -> Option<PesPacket> {
    if bytes.len() < 9 || bytes[0] != 0x00 || bytes[1] != 0x00 || bytes[2] != 0x01 {
        return None;
    }
    let stream_id = bytes[3];
    let packet_length = u16::from_be_bytes([bytes[4], bytes[5]]) as usize;
    let flags = bytes[7];
    let header_data_length = bytes[8] as usize;
    let header_length = 9usize.checked_add(header_data_length)?;
    if bytes.len() < header_length {
        return None;
    }
    let mut presentation_time = None;
    let mut decode_time = None;
    if flags & 0x80 != 0 {
        presentation_time = read_timestamp(&bytes[9..14]);
        if flags & 0x40 != 0 && bytes.len() >= 19 {
            decode_time = read_timestamp(&bytes[14..19]);
        }
    }
    // The length field counts the bytes that follow it, so a unit that says
    // how long it is ends there and the padding of the transport packet that
    // carried it is left out.
    let end = if packet_length == 0 {
        bytes.len()
    } else {
        (6 + packet_length).min(bytes.len())
    };
    if end < header_length {
        return None;
    }
    Some(PesPacket {
        pid,
        stream_id,
        presentation_time,
        decode_time,
        payload: bytes[header_length..end].to_vec(),
    })
}

/// One elementary stream found in a transport stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ElementaryStream {
    /// The packet identifier the stream is carried on.
    pub pid: u16,
    /// The kind of stream.
    pub kind: StreamKind,
    /// The transport stream type the program map gave for the stream.
    pub stream_type: u8,
    /// The number of packets the stream was carried in.
    pub packets: u64,
    /// The number of elementary stream bytes the stream carried.
    pub payload_bytes: u64,
    /// The units of the stream.
    pub units: Vec<PesPacket>,
}

/// The parts of a transport stream that are still being assembled.
#[derive(Default)]
struct Assembler {
    bytes: Vec<u8>,
}

/// A demultiplexer for the transport stream of a Blu-ray clip.
///
/// The demultiplexer reads the program map that the stream carries, or the
/// clip information file that describes the clip, and tells the picture, sound
/// and subtitle streams apart.
#[derive(Default)]
pub struct TransportStreamDemuxer {
    programs: BTreeMap<u16, u16>,
    program_map_pids: BTreeSet<u16>,
    streams: BTreeMap<u16, ElementaryStream>,
    assemblers: BTreeMap<u16, Assembler>,
    sections: BTreeMap<u16, Vec<u8>>,
    units_read: u64,
    packets_read: u64,
}

impl TransportStreamDemuxer {
    /// Create a demultiplexer with nothing known about the stream.
    pub fn new() -> TransportStreamDemuxer {
        TransportStreamDemuxer::default()
    }

    /// Tell the demultiplexer which streams a clip carries.
    ///
    /// The clip information file of a Blu-ray clip is the authority on what
    /// its packet identifiers carry.
    pub fn apply_clip_info(&mut self, clip: &ClipInfo) {
        for program in &clip.programs {
            for stream in &program.streams {
                let kind = classify_coding_type(stream.coding_type);
                let entry = self
                    .streams
                    .entry(stream.pid)
                    .or_insert_with(|| ElementaryStream {
                        pid: stream.pid,
                        kind,
                        stream_type: stream.coding_type,
                        packets: 0,
                        payload_bytes: 0,
                        units: Vec::new(),
                    });
                if entry.kind == StreamKind::Unknown {
                    entry.kind = kind;
                }
            }
        }
    }

    /// The number of transport stream units the demultiplexer has read.
    pub fn units_read(&self) -> u64 {
        self.units_read
    }

    /// The number of transport packets the demultiplexer has read.
    pub fn packets_read(&self) -> u64 {
        self.packets_read
    }

    /// The elementary streams the demultiplexer found.
    pub fn streams(&self) -> impl Iterator<Item = &ElementaryStream> {
        self.streams.values()
    }

    /// The elementary stream carried on a packet identifier.
    pub fn stream(&self, pid: u16) -> Option<&ElementaryStream> {
        self.streams.get(&pid)
    }

    /// The number of streams of one kind the demultiplexer found.
    pub fn count_of_kind(&self, kind: StreamKind) -> usize {
        self.streams
            .values()
            .filter(|stream| stream.kind == kind)
            .count()
    }

    /// Read transport stream units from a byte slice.
    ///
    /// The slice may hold a whole number of transport stream units, with the
    /// four byte arrival header of each unit in front of its packet. The
    /// first unit of a file carries the stream signature in that header, so
    /// a slice that opens with the signature is read from the unit behind it.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        let mut offset = 0usize;
        if bytes.starts_with(TRANSPORT_SIGNATURE) {
            offset += TRANSPORT_SIGNATURE.len();
        }
        while offset + TRANSPORT_UNIT_SIZE <= bytes.len() {
            self.push_unit(&bytes[offset..offset + TRANSPORT_UNIT_SIZE])?;
            offset += TRANSPORT_UNIT_SIZE;
        }
        Ok(())
    }

    /// Read one transport stream unit.
    pub fn push_unit(&mut self, unit: &[u8]) -> Result<(), String> {
        if unit.len() < TRANSPORT_UNIT_SIZE {
            return Err(format!(
                "a transport stream unit needs {TRANSPORT_UNIT_SIZE} bytes, got {}",
                unit.len()
            ));
        }
        self.units_read += 1;
        self.push_packet(&unit[TRANSPORT_HEADER_SIZE..])
    }

    /// Read one transport packet.
    pub fn push_packet(&mut self, packet: &[u8]) -> Result<(), String> {
        if packet.len() < TRANSPORT_PACKET_SIZE {
            return Err(format!(
                "a transport packet needs {TRANSPORT_PACKET_SIZE} bytes, got {}",
                packet.len()
            ));
        }
        let header = TransportHeader::parse(packet)?;
        self.packets_read += 1;

        let mut offset = 4usize;
        if header.has_adaptation() {
            let field = parse_adaptation_field(&packet[offset..])?;
            offset += 1 + field.length as usize;
        }
        if !header.has_payload() {
            return Ok(());
        }
        let payload = &packet[offset..];
        if payload.is_empty() {
            return Ok(());
        }
        if header.pid == 0x0000 {
            for section in self.take_sections(header.pid, header.payload_unit_start, payload) {
                self.read_program_association(&section);
            }
            return Ok(());
        }
        if self.program_map_pids.contains(&header.pid) {
            for section in self.take_sections(header.pid, header.payload_unit_start, payload) {
                self.read_program_map(&section);
            }
            return Ok(());
        }
        self.read_elementary(header.pid, header.payload_unit_start, payload);
        Ok(())
    }

    /// Take the table sections a payload carries.
    ///
    /// A section may be spread over several packets, so the bytes of a
    /// packet identifier are gathered until a whole section is present.
    fn take_sections(&mut self, pid: u16, start: bool, payload: &[u8]) -> Vec<Vec<u8>> {
        let buffer = self.sections.entry(pid).or_default();
        if start {
            let pointer = payload.first().copied().unwrap_or(0) as usize;
            let begin = (1 + pointer).min(payload.len());
            buffer.clear();
            buffer.extend_from_slice(&payload[begin..]);
        } else {
            buffer.extend_from_slice(payload);
        }
        let mut found = Vec::new();
        loop {
            if buffer.len() < 3 {
                break;
            }
            let length = ((u16::from(buffer[1] & 0x0f) << 8) | u16::from(buffer[2])) as usize + 3;
            if length < 8 || buffer.len() < length {
                break;
            }
            found.push(buffer[..length].to_vec());
            buffer.drain(..length);
        }
        found
    }

    /// Finish the stream and return the units that were still being assembled.
    pub fn finish(&mut self) -> Vec<PesPacket> {
        let pids: Vec<u16> = self.assemblers.keys().copied().collect();
        let mut finished = Vec::new();
        for pid in pids {
            if let Some(unit) = self.take_unit(pid) {
                finished.push(unit);
            }
        }
        finished
    }

    /// Take the unit that is being assembled for a packet identifier.
    fn take_unit(&mut self, pid: u16) -> Option<PesPacket> {
        let assembler = self.assemblers.get_mut(&pid)?;
        let bytes = std::mem::take(&mut assembler.bytes);
        if bytes.is_empty() {
            return None;
        }
        let unit = parse_pes(pid, &bytes)?;
        let stream = self.streams.get_mut(&pid)?;
        stream.units.push(unit.clone());
        Some(unit)
    }

    /// Read one section of the program association table.
    fn read_program_association(&mut self, section: &[u8]) {
        if section.len() < 8 || section[0] != 0x00 {
            return;
        }
        // The table holds a version byte, a section number and a last section
        // number before the program entries.
        let Some(entries) = section.get(8..section.len().saturating_sub(4)) else {
            return;
        };
        let mut at = 0usize;
        while at + 4 <= entries.len() {
            let program_number = u16::from_be_bytes([entries[at], entries[at + 1]]);
            let pid = (u16::from(entries[at + 2] & 0x1f) << 8) | u16::from(entries[at + 3]);
            at += 4;
            if program_number == 0 {
                continue;
            }
            self.programs.insert(program_number, pid);
            self.program_map_pids.insert(pid);
        }
    }

    /// Read one section of a program map.
    fn read_program_map(&mut self, section: &[u8]) {
        if section.len() < 12 || section[0] != 0x02 {
            return;
        }
        let Some(entries) = section.get(8..section.len().saturating_sub(4)) else {
            return;
        };
        if entries.len() < 4 {
            return;
        }
        let program_info_length =
            (u16::from(entries[2] & 0x0f) << 8 | u16::from(entries[3])) as usize;
        let mut at = 4usize + program_info_length;
        while at + 5 <= entries.len() {
            let stream_type = entries[at];
            let pid = (u16::from(entries[at + 1] & 0x1f) << 8) | u16::from(entries[at + 2]);
            let info_length =
                (u16::from(entries[at + 3] & 0x0f) << 8 | u16::from(entries[at + 4])) as usize;
            at += 5;
            let end = (at + info_length).min(entries.len());
            let registration = read_registration(&entries[at..end]);
            at = end;
            let kind = classify_stream_type(stream_type, registration.as_deref());
            let entry = self.streams.entry(pid).or_insert_with(|| ElementaryStream {
                pid,
                kind,
                stream_type,
                packets: 0,
                payload_bytes: 0,
                units: Vec::new(),
            });
            if entry.kind == StreamKind::Unknown {
                entry.kind = kind;
            }
            if entry.stream_type == 0 {
                entry.stream_type = stream_type;
            }
        }
    }

    /// Read the payload of one elementary stream.
    fn read_elementary(&mut self, pid: u16, start: bool, payload: &[u8]) {
        if start {
            self.take_unit(pid);
        }
        let assembler = self.assemblers.entry(pid).or_default();
        assembler.bytes.extend_from_slice(payload);
        let stream = self.streams.entry(pid).or_insert_with(|| ElementaryStream {
            pid,
            kind: StreamKind::Unknown,
            stream_type: 0,
            packets: 0,
            payload_bytes: 0,
            units: Vec::new(),
        });
        stream.packets += 1;
        stream.payload_bytes += payload.len() as u64;
    }
}

/// Read the registration name of a descriptor list, when it holds one.
fn read_registration(descriptors: &[u8]) -> Option<String> {
    let mut at = 0usize;
    while at + 2 <= descriptors.len() {
        let tag = descriptors[at];
        let length = descriptors[at + 1] as usize;
        if at + 2 + length > descriptors.len() {
            return None;
        }
        if tag == 0x05 && length >= 4 {
            let name = &descriptors[at + 2..at + 6];
            return Some(
                name.iter()
                    .map(|&byte| byte as char)
                    .collect::<String>()
                    .trim_end_matches(|character: char| {
                        character == '\0' || character.is_whitespace()
                    })
                    .to_string(),
            );
        }
        at += 2 + length;
    }
    None
}

/// The summary of one clip of a title, as the product shows it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClipSummary {
    /// The clip the summary describes.
    pub clip_id: String,
    /// The length of the clip in seconds.
    pub duration_seconds: u64,
    /// The number of angles the clip was recorded with.
    pub angles: usize,
    /// The number of picture streams the clip carries.
    pub video_streams: usize,
    /// The number of sound streams the clip carries.
    pub audio_streams: usize,
    /// The number of subtitle streams the clip carries.
    pub subtitle_streams: usize,
}

/// Read the summary of every clip a title names.
///
/// The clip information file of a clip is read when the disc carries one, so
/// the summary reports the streams the clip really carries.
pub fn summarize_clips(
    playlist: &MoviePlaylist,
    clip_infos: &BTreeMap<String, ClipInfo>,
) -> Vec<ClipSummary> {
    playlist
        .play_items
        .iter()
        .map(|item| {
            let mut summary = ClipSummary {
                clip_id: item.clip_id.clone(),
                duration_seconds: u64::from(item.out_time.saturating_sub(item.in_time))
                    / CLIP_TIME_BASE,
                angles: item.angles.len(),
                video_streams: 0,
                audio_streams: 0,
                subtitle_streams: 0,
            };
            if let Some(clip) = clip_infos.get(&item.clip_id) {
                summary.video_streams = clip.video_pids().len();
                summary.audio_streams = clip.audio_pids().len();
                summary.subtitle_streams = clip.subtitle_pids().len();
            }
            summary
        })
        .collect()
}

#[cfg(test)]
// The module's own test file, named by an explicit path. A bare
// file-form test declaration here would resolve next to this shim
// instead, so the path points at the real file in the source tree.
#[path = "../../src/bdmv_reader/tests.rs"]
pub(crate) mod tests;
