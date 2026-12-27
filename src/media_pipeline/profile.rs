//! What a source file holds, read from its own headers.
//!
//! The picture size, the codecs, the number of sound tracks and subtitles,
//! the length, the dynamic range and the way the colours are described are
//! read from the container and the elementary stream headers. Nothing is
//! asked of an external program, so a source can be described on a machine
//! that has no media tools installed at all.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use super::source::{self, SourceKind};

type R<T> = Result<T, String>;

/// The way the colours of a picture are described.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Colour {
    /// The transfer function, such as `bt709` or `smpte2084`.
    pub transfer: Option<String>,
    /// The primaries, such as `bt709` or `bt2020`.
    pub primaries: Option<String>,
    /// The matrix, such as `bt709` or `bt2020nc`.
    pub space: Option<String>,
    /// The range, either `tv` or `pc`.
    pub range: Option<String>,
}

impl Colour {
    /// True when the picture is high dynamic range.
    pub fn hdr(&self) -> bool {
        matches!(
            self.transfer.as_deref(),
            Some("smpte2084") | Some("arib-std-b67")
        ) || matches!(self.primaries.as_deref(), Some("bt2020"))
            || matches!(self.space.as_deref(), Some("bt2020nc"))
    }
}

/// Everything the library needs to know about a source before it keeps it.
#[derive(Debug, Clone, PartialEq)]
pub struct Profile {
    /// The coded picture size in pixels.
    pub width: u32,
    /// The coded picture height in pixels.
    pub height: u32,
    /// The name of the video codec.
    pub video: String,
    /// The name of the audio codec.
    pub audio: String,
    /// How many sound tracks the file holds.
    pub audio_tracks: u64,
    /// How many subtitle tracks the file holds.
    pub subtitles: u64,
    /// How long the file runs, in seconds.
    pub duration: Option<f64>,
    /// The way the colours are described.
    pub colour: Colour,
    /// The name of the picture format, such as `yuv420p`.
    pub format: String,
    /// The frame rate, as a numerator and a denominator.
    pub frame_rate: Option<(u32, u32)>,
    /// The pixel aspect ratio, as a numerator and a denominator.
    pub pixel_aspect: Option<(u32, u32)>,
    /// True when the picture is interlaced.
    pub interlaced: bool,
}

/// Read what a source holds.
pub fn profile(path: &Path) -> R<Profile> {
    match source::detect(path)? {
        SourceKind::Mp4 => profile_mp4(path),
        SourceKind::Matroska => {
            let d = super::containers::probe_matroska_detail(path)?;
            let format = match d.bits_per_channel {
                10 => "yuv420p10le",
                12 => "yuv420p12le",
                _ => "yuv420p",
            };
            Ok(Profile {
                width: d.info.size.0,
                height: d.info.size.1,
                video: source::codec_name(d.info.video).into(),
                audio: source::codec_name(d.info.audio).into(),
                audio_tracks: d.audio_tracks,
                subtitles: d.subtitles,
                duration: d.duration_secs,
                colour: d.colour,
                format: format.into(),
                frame_rate: Some(d.info.fps),
                pixel_aspect: Some(d.info.par),
                interlaced: false,
            })
        }
        SourceKind::Mxf => profile_mxf(path),
        SourceKind::Avi => profile_container(path, super::containers::probe_avi(path)?),
        SourceKind::Asf => profile_container(path, super::containers::probe_asf(path)?),
        SourceKind::ProgramStream | SourceKind::Mpeg2Elementary => {
            profile_elementary(path)
        }
        SourceKind::TransportStream => {
            let (info, audio_count, sub_count) = source::probe_transport_detail(path)?;
            let duration = if info.ticks > 0 {
                Some(info.ticks as f64 / 10_000_000.0)
            } else {
                None
            };
            let mut profile = profile_container(path, info)?;
            profile.audio_tracks = audio_count;
            profile.subtitles = sub_count;
            profile.duration = duration;
            Ok(profile)
        }
        SourceKind::Ac3Elementary => Ok(Profile {
            width: 0,
            height: 0,
            video: String::new(),
            audio: "ac3".into(),
            audio_tracks: 1,
            subtitles: 0,
            duration: None,
            colour: Colour::default(),
            format: "fltp".into(),
            frame_rate: None,
            pixel_aspect: None,
            interlaced: false,
        }),
        SourceKind::Legacy(kind) => {
            let info = match kind {
                super::legacy::Legacy::Bink1 | super::legacy::Legacy::Bink2 => {
                    super::legacy::probe_bink(path)?
                }
                super::legacy::Legacy::Smacker => super::legacy::probe_smacker(path)?,
                super::legacy::Legacy::Flv => super::legacy::probe_flv(path)?,
                super::legacy::Legacy::Dv => super::legacy::probe_dv(path)?,
            };
            Ok(Profile {
                width: info.size.0,
                height: info.size.1,
                video: source::codec_name(info.video).into(),
                audio: source::codec_name(info.audio).into(),
                audio_tracks: u64::from(info.audio != 0),
                subtitles: 0,
                duration: None,
                colour: Colour::default(),
                format: "yuv420p".into(),
                frame_rate: Some(info.fps),
                pixel_aspect: Some(info.par),
                interlaced: false,
            })
        }
    }
}

/// Read what an MXF OP1a source holds.
fn profile_mxf(path: &Path) -> R<Profile> {
    let reader = super::mxf::MxfReader::open(path)?;
    let meta = reader.metadata();
    let duration = {
        let secs = reader.duration_seconds();
        if secs > 0.0 { Some(secs) } else { None }
    };
    let (width, height, video, colour, format, interlaced) = if let Some(v) = &meta.video {
        let video_name = v
            .codec
            .map(|c| c.key().to_owned())
            .unwrap_or_default();
        let colour = match v.color_space {
            super::mxf::MxfColorSpace::Bt709 => Colour {
                transfer: Some("bt709".into()),
                primaries: Some("bt709".into()),
                space: Some("bt709".into()),
                range: Some("tv".into()),
            },
            super::mxf::MxfColorSpace::Bt601 => Colour {
                transfer: Some("smpte170m".into()),
                primaries: Some("smpte170m".into()),
                space: Some("smpte170m".into()),
                range: Some("tv".into()),
            },
            super::mxf::MxfColorSpace::PqBt2020 => Colour {
                transfer: Some("smpte2084".into()),
                primaries: Some("bt2020".into()),
                space: Some("bt2020nc".into()),
                range: Some("tv".into()),
            },
            super::mxf::MxfColorSpace::HlgBt2020 => Colour {
                transfer: Some("arib-std-b67".into()),
                primaries: Some("bt2020".into()),
                space: Some("bt2020nc".into()),
                range: Some("tv".into()),
            },
            super::mxf::MxfColorSpace::Bt2020Sdr => Colour {
                transfer: Some("bt2020-10".into()),
                primaries: Some("bt2020".into()),
                space: Some("bt2020nc".into()),
                range: Some("tv".into()),
            },
        };
        let is_422 = v.horiz_subsampling == 2 && v.vert_subsampling == 1;
        let fmt = match (is_422, v.component_depth) {
            (true, 10) => "yuv422p10le",
            (true, 12) => "yuv422p12le",
            (true, _) => "yuv422p",
            (false, 10) => "yuv420p10le",
            (false, 12) => "yuv420p12le",
            (false, _) => "yuv420p",
        };
        (v.width, v.height, video_name, colour, fmt.to_owned(), v.interlaced)
    } else {
        (0, 0, String::new(), Colour::default(), "s24le".to_owned(), false)
    };
    let audio = meta
        .audio_tracks
        .first()
        .map(|a| a.codec.key().to_owned())
        .unwrap_or_default();
    Ok(Profile {
        width,
        height,
        video,
        audio,
        audio_tracks: meta.audio_tracks.len() as u64,
        subtitles: 0,
        duration,
        colour,
        format,
        frame_rate: Some(reader.edit_rate().to_u32_pair()),
        pixel_aspect: Some((1, 1)),
        interlaced,
    })
}

/// Read what a container holds, using the probe for the parts it already knows.
fn profile_container(path: &Path, info: source::Info) -> R<Profile> {
    let colour = match source::detect(path)? {
        SourceKind::Matroska => super::containers::matroska_colour(path)?,
        _ => Colour::default(),
    };
    Ok(Profile {
        width: info.size.0,
        height: info.size.1,
        video: source::codec_name(info.video).into(),
        audio: source::codec_name(info.audio).into(),
        audio_tracks: u64::from(info.audio != 0),
        subtitles: 0,
        duration: None,
        colour,
        format: "yuv420p".into(),
        frame_rate: Some(info.fps),
        pixel_aspect: Some(info.par),
        interlaced: false,
    })
}

/// Read what an MPEG-2 source holds.
fn profile_elementary(path: &Path) -> R<Profile> {
    let info = source::probe(path)?;
    let window = read_head(path, 256 * 1024)?;
    let interlaced = sequence_is_interlaced(&window);
    Ok(Profile {
        width: info.size.0,
        height: info.size.1,
        video: source::codec_name(info.video).into(),
        audio: source::codec_name(info.audio).into(),
        audio_tracks: u64::from(info.audio != 0),
        subtitles: 0,
        duration: None,
        colour: Colour::default(),
        format: "yuv420p".into(),
        frame_rate: Some(info.fps),
        pixel_aspect: Some(info.par),
        interlaced,
    })
}

/// Read the first bytes of a file.
fn read_head(path: &Path, count: usize) -> R<Vec<u8>> {
    let mut file = File::open(path).map_err(|e| format!("Cannot open the source: {e}"))?;
    let mut buffer = vec![0u8; count];
    let mut filled = 0usize;
    while filled < count {
        let read = file
            .read(&mut buffer[filled..])
            .map_err(|e| format!("Cannot read the source: {e}"))?;
        if read == 0 {
            break;
        }
        filled += read;
    }
    buffer.truncate(filled);
    Ok(buffer)
}

/// True when an MPEG-2 sequence says its pictures are interlaced.
///
/// The sequence extension carries the flag, and it is only there when the
/// stream is a second generation one. A first generation stream has no
/// extension, so it is taken to be progressive.
fn sequence_is_interlaced(window: &[u8]) -> bool {
    let Some(at) = window
        .windows(4)
        .position(|w| w == [0x00, 0x00, 0x01, 0xB5])
    else {
        return false;
    };
    window.get(at + 5).is_some_and(|byte| byte & 1 == 0)
}

/// A box inside a file.
struct Box {
    code: [u8; 4],
    start: u64,
    end: u64,
}

/// The boxes between two places in a file.
fn boxes(file: &mut File, start: u64, end: u64) -> R<Vec<Box>> {
    let mut out = Vec::new();
    let mut pos = start;
    while pos + 8 <= end {
        file.seek(SeekFrom::Start(pos))
            .map_err(|e| format!("Cannot read the source: {e}"))?;
        let mut header = [0u8; 16];
        if file.read(&mut header[..8]).map_err(|e| e.to_string())? < 8 {
            break;
        }
        let size = u32::from_be_bytes([header[0], header[1], header[2], header[3]]) as u64;
        let mut code = [0u8; 4];
        code.copy_from_slice(&header[4..8]);
        let (body, head) = if size == 1 {
            if file.read(&mut header[8..16]).map_err(|e| e.to_string())? < 8 {
                break;
            }
            (
                u64::from_be_bytes(header[8..16].try_into().unwrap_or([0; 8])),
                16,
            )
        } else if size == 0 {
            (end - pos, 8)
        } else {
            (size, 8)
        };
        if body < head {
            break;
        }
        let stop = pos + body;
        if stop > end {
            break;
        }
        out.push(Box {
            code,
            start: pos + head,
            end: stop,
        });
        pos = stop;
    }
    Ok(out)
}

/// The first child box with the given code.
fn child(file: &mut File, parent: &Box, code: &[u8; 4]) -> R<Option<Box>> {
    Ok(boxes(file, parent.start, parent.end)?
        .into_iter()
        .find(|b| &b.code == code))
}

/// Read a box payload.
fn payload(file: &mut File, item: &Box) -> R<Vec<u8>> {
    file.seek(SeekFrom::Start(item.start))
        .map_err(|e| format!("Cannot read the source: {e}"))?;
    let mut buffer = vec![0u8; (item.end - item.start) as usize];
    file.read_exact(&mut buffer)
        .map_err(|e| format!("Cannot read the source: {e}"))?;
    Ok(buffer)
}

/// Read what an MP4 file holds.
fn profile_mp4(path: &Path) -> R<Profile> {
    let tracks = super::mp4::read_tracks(path)?;
    let mut file = File::open(path).map_err(|e| format!("Cannot open the source: {e}"))?;
    let length = file
        .metadata()
        .map_err(|e| format!("Cannot read the source: {e}"))?
        .len();
    let top = boxes(&mut file, 0, length)?;
    let moov = top
        .iter()
        .find(|b| &b.code == b"moov")
        .ok_or("Not an MP4 file")?;
    let duration = match child(&mut file, moov, b"mvhd")? {
        Some(mvhd) => movie_duration(&mut file, &mvhd)?,
        None => None,
    };
    let mut profile = Profile {
        width: 0,
        height: 0,
        video: String::new(),
        audio: String::new(),
        audio_tracks: 0,
        subtitles: 0,
        duration,
        colour: Colour::default(),
        format: String::new(),
        frame_rate: None,
        pixel_aspect: None,
        interlaced: false,
    };
    for track in &tracks {
        match &track.handler {
            b"soun" => {
                profile.audio_tracks += 1;
                if profile.audio.is_empty() {
                    profile.audio = audio_name(&track.codec);
                }
            }
            b"subt" | b"text" | b"sbtl" | b"clcp" => profile.subtitles += 1,
            b"vide" => {
                if profile.width != 0 {
                    continue;
                }
                profile.width = track.width;
                profile.height = track.height;
                profile.video = video_name(track.codec.as_bytes());
                profile.format = picture_format(&track.codec, &track.avcc_record);
                profile.interlaced = read_sequence_interlaced(&track.avcc_record).unwrap_or(false);
                profile.frame_rate = Some((
                    track.timescale / track.sample_delta.max(1),
                    1,
                ));
                if let Some((colour, aspect)) = video_colour(&mut file, moov)? {
                    profile.colour = colour;
                    profile.pixel_aspect = aspect;
                }
            }
            _ => (),
        }
    }
    Ok(profile)
}

/// The colour description and the pixel aspect ratio of the picture track.
fn video_colour(file: &mut File, moov: &Box) -> R<Option<(Colour, Option<(u32, u32)>)>> {
    for trak in boxes(file, moov.start, moov.end)?
        .into_iter()
        .filter(|b| &b.code == b"trak")
    {
        let Some(mdia) = child(file, &trak, b"mdia")? else {
            continue;
        };
        let Some(handler) = handler(file, &mdia)? else {
            continue;
        };
        if &handler != b"vide" {
            continue;
        }
        let Some(minf) = child(file, &mdia, b"minf")? else {
            continue;
        };
        let Some(stbl) = child(file, &minf, b"stbl")? else {
            continue;
        };
        let Some(stsd) = child(file, &stbl, b"stsd")? else {
            continue;
        };
        let entries = boxes(file, stsd.start + 8, stsd.end)?;
        let Some(first) = entries.first() else {
            continue;
        };
        let mut colour = Colour::default();
        let mut aspect = None;
        let child_start = first.start.saturating_add(78);
        if child_start < first.end {
            for inner in boxes(file, child_start, first.end)? {
                match &inner.code {
                    b"colr" => colour = read_colour(&payload(file, &inner)?),
                    b"pasp" => {
                        let body = payload(file, &inner)?;
                        if body.len() >= 8 {
                            let h = u32::from_be_bytes(body[0..4].try_into().unwrap_or([0; 4]));
                            let v = u32::from_be_bytes(body[4..8].try_into().unwrap_or([0; 4]));
                            if h > 0 && v > 0 {
                                aspect = Some((h, v));
                            }
                        }
                    }
                    _ => (),
                }
            }
        }
        return Ok(Some((colour, aspect)));
    }
    Ok(None)
}

/// The kind of track a track holds.
fn handler(file: &mut File, mdia: &Box) -> R<Option<[u8; 4]>> {
    let Some(hdlr) = child(file, mdia, b"hdlr")? else {
        return Ok(None);
    };
    let body = payload(file, &hdlr)?;
    if body.len() < 12 {
        return Ok(None);
    }
    let mut code = [0u8; 4];
    code.copy_from_slice(&body[8..12]);
    Ok(Some(code))
}

/// The length of a movie, in seconds.
fn movie_duration(file: &mut File, mvhd: &Box) -> R<Option<f64>> {
    let body = payload(file, mvhd)?;
    if body.len() < 4 {
        return Ok(None);
    }
    let version = body[0];
    let (timescale, duration) = if version == 1 {
        if body.len() < 32 {
            return Ok(None);
        }
        (
            u32::from_be_bytes(body[20..24].try_into().unwrap_or([0; 4])),
            u64::from_be_bytes(body[24..32].try_into().unwrap_or([0; 8])),
        )
    } else {
        if body.len() < 20 {
            return Ok(None);
        }
        (
            u32::from_be_bytes(body[12..16].try_into().unwrap_or([0; 4])),
            u64::from(u32::from_be_bytes(body[16..20].try_into().unwrap_or([0; 4]))),
        )
    };
    if timescale == 0 {
        return Ok(None);
    }
    Ok(Some(duration as f64 / f64::from(timescale)))
}

/// The name of a video codec, from the code its container uses.
fn video_name(codec: &[u8]) -> String {
    match codec {
        b"avc1" | b"avc3" => "h264".into(),
        b"hvc1" | b"hev1" => "hevc".into(),
        b"vp09" | b"vp08" => "vp9".into(),
        b"mp4v" => "mpeg4".into(),
        b"mjpg" | b"jpeg" => "mjpeg".into(),
        b"av01" => "av1".into(),
        _ => String::new(),
    }
}

/// The name of an audio codec, from the code its container uses.
fn audio_name(codec: &str) -> String {
    match codec {
        "mp4a" => "aac".into(),
        "ac-3" => "ac3".into(),
        "ec-3" => "eac3".into(),
        "Opus" => "opus".into(),
        "fLaC" => "flac".into(),
        _ => String::new(),
    }
}

/// Read the colour description of a track.
fn read_colour(body: &[u8]) -> Colour {
    if body.len() < 4 {
        return Colour::default();
    }
    let kind = &body[0..4];
    if kind == b"nclx" && body.len() >= 11 {
        let primaries = u16::from_be_bytes([body[4], body[5]]);
        let transfer = u16::from_be_bytes([body[6], body[7]]);
        let matrix = u16::from_be_bytes([body[8], body[9]]);
        let full = body[10] & 0x80 != 0;
        Colour {
            transfer: transfer_name(transfer),
            primaries: primaries_name(primaries),
            space: matrix_name(matrix),
            range: Some(if full { "pc".into() } else { "tv".into() }),
        }
    } else if kind == b"nclc" && body.len() >= 10 {
        let primaries = u16::from_be_bytes([body[4], body[5]]);
        let transfer = u16::from_be_bytes([body[6], body[7]]);
        let matrix = u16::from_be_bytes([body[8], body[9]]);
        Colour {
            transfer: transfer_name(transfer),
            primaries: primaries_name(primaries),
            space: matrix_name(matrix),
            range: None,
        }
    } else {
        Colour::default()
    }
}

/// The name of a transfer function.
fn transfer_name(code: u16) -> Option<String> {
    Some(
        match code {
            1 => "bt709",
            4 => "bt470m",
            5 => "bt470bg",
            6 => "smpte170m",
            7 => "smpte240m",
            8 => "linear",
            13 => "iec61966-2-4",
            16 => "smpte2084",
            18 => "arib-std-b67",
            _ => return None,
        }
        .into(),
    )
}

/// The name of a set of primaries.
fn primaries_name(code: u16) -> Option<String> {
    Some(
        match code {
            1 => "bt709",
            4 => "film",
            5 => "bt470bg",
            6 => "smpte170m",
            9 => "bt2020",
            _ => return None,
        }
        .into(),
    )
}

/// The name of a matrix.
fn matrix_name(code: u16) -> Option<String> {
    Some(
        match code {
            0 => "gbr",
            1 => "bt709",
            5 => "bt470bg",
            6 => "smpte170m",
            9 => "bt2020nc",
            _ => return None,
        }
        .into(),
    )
}

/// The picture format of a video track.
fn picture_format(codec: &str, avcc: &[u8]) -> String {
    if codec != "avc1" && codec != "avc3" {
        return "yuv420p".into();
    }
    match read_sequence_depth(avcc) {
        Ok(depth) if depth > 8 => format!("yuv420p{depth}le"),
        _ => "yuv420p".into(),
    }
}

/// The number of bits a picture holds, from the sequence header.
fn read_sequence_depth(avcc: &[u8]) -> R<u32> {
    if avcc.len() < 8 {
        return Err("The sequence header is missing".into());
    }
    let length = u16::from_be_bytes([avcc[6], avcc[7]]) as usize;
    if 8 + length > avcc.len() {
        return Err("The sequence header is truncated".into());
    }
    let sps = &avcc[8..8 + length];
    let rbsp = remove_stops(sps);
    let mut reader = Bits::new(&rbsp);
    let profile = reader.byte()?;
    reader.byte()?;
    reader.byte()?;
    reader.ue()?;
    if matches!(
        profile,
        100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128
    ) {
        let chroma = reader.ue()?;
        if chroma == 3 {
            reader.bit()?;
        }
        let depth = reader.ue()?;
        return Ok(depth + 8);
    }
    Ok(8)
}

/// True when the sequence header says the pictures are interlaced.
fn read_sequence_interlaced(avcc: &[u8]) -> R<bool> {
    if avcc.len() < 8 {
        return Err("The sequence header is missing".into());
    }
    let length = u16::from_be_bytes([avcc[6], avcc[7]]) as usize;
    if 8 + length > avcc.len() {
        return Err("The sequence header is truncated".into());
    }
    let rbsp = remove_stops(&avcc[8..8 + length]);
    let mut reader = Bits::new(&rbsp);
    let profile = reader.byte()?;
    reader.byte()?;
    reader.byte()?;
    reader.ue()?;
    if matches!(
        profile,
        100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128
    ) {
        let chroma = reader.ue()?;
        if chroma == 3 {
            reader.bit()?;
        }
        reader.ue()?;
        reader.ue()?;
        reader.bit()?;
        let scaling = reader.bit()?;
        if scaling {
            return Ok(false);
        }
    }
    reader.ue()?;
    let order = reader.ue()?;
    if order == 0 {
        reader.ue()?;
    } else if order == 1 {
        reader.bit()?;
        reader.se()?;
        reader.se()?;
        let count = reader.ue()?;
        for _ in 0..count {
            reader.se()?;
        }
    }
    reader.ue()?;
    reader.bit()?;
    reader.ue()?;
    reader.ue()?;
    Ok(!reader.bit()?)
}

/// Remove the stop bits from a sequence header.
fn remove_stops(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    let mut zeros = 0u32;
    for byte in data {
        if zeros >= 2 && *byte == 3 {
            zeros = 0;
            continue;
        }
        if *byte == 0 {
            zeros += 1;
        } else {
            zeros = 0;
        }
        out.push(*byte);
    }
    out
}

/// A reader that walks the bits of a byte sequence.
struct Bits<'a> {
    data: &'a [u8],
    position: usize,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, position: 0 }
    }
    fn bit(&mut self) -> R<bool> {
        let byte = self.byte()?;
        Ok(byte & 0x80 != 0)
    }
    fn byte(&mut self) -> R<u8> {
        let byte = *self
            .data
            .get(self.position)
            .ok_or_else(|| "The sequence header ended early".to_string())?;
        self.position += 1;
        Ok(byte)
    }
    fn bits(&mut self, count: u32) -> R<u32> {
        let mut value = 0u32;
        for _ in 0..count {
            value = (value << 1) | u32::from(self.bit()?);
        }
        Ok(value)
    }
    fn ue(&mut self) -> R<u32> {
        let mut zeros = 0u32;
        while !self.bit()? {
            zeros += 1;
            if zeros > 32 {
                return Err("The sequence header holds a bad number".into());
            }
        }
        if zeros == 0 {
            return Ok(0);
        }
        let rest = self.bits(zeros)?;
        Ok((1u32 << zeros) - 1 + rest)
    }
    fn se(&mut self) -> R<i32> {
        let value = self.ue()?;
        Ok(if value % 2 == 0 {
            -(value as i32 / 2)
        } else {
            (value as i32 + 1) / 2
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_pipeline::mp4::{AudioTrackSpec, Mp4Writer};
    use crate::media_pipeline::types::MediaTags;

    fn scratch(tag: &str) -> std::path::PathBuf {
        crate::media_pipeline::scratch_dir("disc-profile", tag)
    }

    #[test]
    fn a_movie_file_is_described_from_its_own_headers() {
        let dir = scratch("movie");
        let path = dir.join("movie.mp4");
        let mut writer =
            Mp4Writer::create(&path, 64, 48, 25, &MediaTags::default(), &[]).expect("writer");
        writer.set_video_config(vec![
            1, 66, 0xC0, 42, 0xFF, 0xE1, 0, 4, 0x67, 0x42, 0xC0, 0x1F, 1, 0, 0, 0xF0,
        ]);
        writer.add_audio(AudioTrackSpec::aac("Stereo", *b"eng", 48_000, 2, [0x11, 0x90]));
        writer.finish().expect("finish");

        let profile = profile(&path).expect("profile");
        assert_eq!(profile.width, 64);
        assert_eq!(profile.height, 48);
        assert_eq!(profile.video, "h264");
        assert_eq!(profile.audio, "aac");
        assert_eq!(profile.audio_tracks, 1);
        assert_eq!(profile.subtitles, 0);
        assert_eq!(profile.format, "yuv420p");
        assert!(!profile.interlaced);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_colour_box_is_read() {
        let colour = read_colour(&[b'n', b'c', b'l', b'x', 0, 9, 0, 16, 0, 9, 0]);
        assert_eq!(colour.transfer.as_deref(), Some("smpte2084"));
        assert_eq!(colour.primaries.as_deref(), Some("bt2020"));
        assert_eq!(colour.space.as_deref(), Some("bt2020nc"));
        assert_eq!(colour.range.as_deref(), Some("tv"));
        assert!(colour.hdr());
    }
}
