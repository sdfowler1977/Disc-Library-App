// ---------------------------------------------------------------------------
// MP3 (ID3v2.2 / v2.3 / v2.4, APEv2/Lyrics3 trailers, ID3v1 / ID3v1.1)
// ---------------------------------------------------------------------------

const ID3_ORDER: [&str; 9] = [
    "title",
    "artist",
    "album",
    "date",
    "genre",
    "track",
    "language",
    "copyright",
    "comment",
];

/// Standard 192-entry ID3v1 / Winamp genre table (indices 0..=191; 255 = unset).
const ID3V1_GENRES: [&str; 192] = [
    "Blues",
    "Classic Rock",
    "Country",
    "Dance",
    "Disco",
    "Funk",
    "Grunge",
    "Hip-Hop",
    "Jazz",
    "Metal",
    "New Age",
    "Oldies",
    "Other",
    "Pop",
    "R&B",
    "Rap",
    "Reggae",
    "Rock",
    "Techno",
    "Industrial",
    "Alternative",
    "Ska",
    "Death Metal",
    "Pranks",
    "Soundtrack",
    "Euro-Techno",
    "Ambient",
    "Trip-Hop",
    "Vocal",
    "Jazz+Funk",
    "Fusion",
    "Trance",
    "Classical",
    "Instrumental",
    "Acid",
    "House",
    "Game",
    "Sound Clip",
    "Gospel",
    "Noise",
    "AlternRock",
    "Bass",
    "Soul",
    "Punk",
    "Space",
    "Meditative",
    "Instrumental Pop",
    "Instrumental Rock",
    "Ethnic",
    "Gothic",
    "Darkwave",
    "Techno-Industrial",
    "Electronic",
    "Pop-Folk",
    "Eurodance",
    "Dream",
    "Southern Rock",
    "Comedy",
    "Cult",
    "Gangsta",
    "Top 40",
    "Christian Rap",
    "Pop/Funk",
    "Jungle",
    "Native American",
    "Cabaret",
    "New Wave",
    "Psychedelic",
    "Rave",
    "Showtunes",
    "Trailer",
    "Lo-Fi",
    "Tribal",
    "Acid Punk",
    "Acid Jazz",
    "Polka",
    "Retro",
    "Musical",
    "Rock & Roll",
    "Hard Rock",
    "Folk",
    "Folk-Rock",
    "National Folk",
    "Swing",
    "Fast Fusion",
    "Bebob",
    "Latin",
    "Revival",
    "Celtic",
    "Bluegrass",
    "Avantgarde",
    "Gothic Rock",
    "Progressive Rock",
    "Psychedelic Rock",
    "Symphonic Rock",
    "Slow Rock",
    "Big Band",
    "Chorus",
    "Easy Listening",
    "Acoustic",
    "Humour",
    "Speech",
    "Chanson",
    "Opera",
    "Chamber Music",
    "Sonata",
    "Symphony",
    "Booty Bass",
    "Primus",
    "Porn Groove",
    "Satire",
    "Slow Jam",
    "Club",
    "Tango",
    "Samba",
    "Folklore",
    "Ballad",
    "Power Ballad",
    "Rhythmic Soul",
    "Freestyle",
    "Duet",
    "Punk Rock",
    "Drum Solo",
    "A capella",
    "Euro-House",
    "Dance Hall",
    "Goa",
    "Drum & Bass",
    "Club-House",
    "Hardcore",
    "Terror",
    "Indie",
    "BritPop",
    "Negerpunk",
    "Polsk Punk",
    "Beat",
    "Christian Gangsta Rap",
    "Heavy Metal",
    "Black Metal",
    "Crossover",
    "Contemporary Christian",
    "Christian Rock",
    "Merengue",
    "Salsa",
    "Thrash Metal",
    "Anime",
    "Jpop",
    "Synthpop",
    "Abstract",
    "Art Rock",
    "Baroque",
    "Bhangra",
    "Big Beat",
    "Breakbeat",
    "Chillout",
    "Downtempo",
    "Dub",
    "EBM",
    "Eclectic",
    "Electro",
    "Electroclash",
    "Emo",
    "Experimental",
    "Garage",
    "Global",
    "IDM",
    "Illbient",
    "Industro-Goth",
    "Jam Band",
    "Krautrock",
    "Leftfield",
    "Lounge",
    "Math Rock",
    "New Romantic",
    "Nu-Breakz",
    "Post-Punk",
    "Post-Rock",
    "Psytrance",
    "Shoegaze",
    "Space Rock",
    "Trop Rock",
    "World Music",
    "Neoclassical",
    "Audiobook",
    "Audio Theatre",
    "Neue Deutsche Welle",
    "Podcast",
    "Indie Rock",
    "G-Funk",
    "Dubstep",
    "Garage Rock",
    "Psybient",
];

fn id3_atom(tag: &str) -> &'static str {
    match tag {
        "title" => "TIT2",
        "artist" => "TPE1",
        "album" => "TALB",
        "date" => "TDRC",
        "genre" => "TCON",
        "track" => "TRCK",
        "language" => "TLAN",
        "copyright" => "TCOP",
        "comment" => "COMM",
        _ => "",
    }
}

fn id3_tag(id: &str, version: u8) -> Option<&'static str> {
    if version == 2 {
        return Some(match id {
            "TT2" => "title",
            "TP1" => "artist",
            "TAL" => "album",
            "TYE" => "date",
            "TCO" | "CON" => "genre",
            "TRK" => "track",
            "TLA" => "language",
            "TCR" => "copyright",
            "COM" => "comment",
            _ => return None,
        });
    }
    Some(match id {
        "TIT2" | "TT2" => "title",
        "TPE1" | "TP1" => "artist",
        "TALB" | "TAL" => "album",
        "TDRC" | "TYER" | "TYE" => "date",
        "TCON" | "TCO" => "genre",
        "TRCK" | "TRK" => "track",
        "TLAN" | "TLA" => "language",
        "TCOP" | "TCR" => "copyright",
        "COMM" | "COM" => "comment",
        _ => return None,
    })
}

fn id3_v22_atom(tag: &str) -> &'static str {
    match tag {
        "title" => "TT2",
        "artist" => "TP1",
        "album" => "TAL",
        "date" => "TYE",
        "genre" => "TCO",
        "track" => "TRK",
        "language" => "TLA",
        "copyright" => "TCR",
        "comment" => "COM",
        _ => "",
    }
}

fn v22_to_v24(id: &str) -> Option<&'static str> {
    Some(match id {
        "TT2" => "TIT2",
        "TP1" => "TPE1",
        "TAL" => "TALB",
        "TYE" => "TDRC",
        "TCO" | "CON" => "TCON",
        "TRK" => "TRCK",
        "TLA" => "TLAN",
        "TCR" => "TCOP",
        "COM" => "COMM",
        "TXX" => "TXXX",
        "TT1" => "TIT1",
        "TT3" => "TIT3",
        "TP2" => "TPE2",
        "TP3" => "TPE3",
        "TP4" => "TPE4",
        "TCM" => "TCOM",
        "TXT" => "TEXT",
        "TPA" => "TPOS",
        "TBP" => "TBPM",
        "TPB" => "TPUB",
        "TEN" => "TENC",
        "TSS" => "TSSE",
        "TKE" => "TKEY",
        "TLE" => "TLEN",
        "TMT" => "TMED",
        "TDY" => "TDLY",
        "TFT" => "TFLT",
        "TRC" => "TSRC",
        "TOA" => "TOPE",
        "TOF" => "TOFN",
        "TOL" => "TOLY",
        "TOR" => "TDOR",
        "TOT" => "TOAL",
        "IPL" => "TIPL",
        "TDA" => "TDAT",
        "TIM" => "TIME",
        "TRD" => "TRDA",
        "TSI" => "TSIZ",
        "ULT" => "USLT",
        "SLT" => "SYLT",
        "GEO" => "GEOB",
        "UFI" => "UFID",
        "MCI" => "MCDI",
        "MLL" => "MLLT",
        "ETC" => "ETCO",
        "STC" => "SYTC",
        "CNT" => "PCNT",
        "POP" => "POPM",
        "BUF" => "RBUF",
        "CRA" => "AENC",
        "REV" => "RVRB",
        "WAF" => "WOAF",
        "WAR" => "WOAR",
        "WAS" => "WOAS",
        "WCM" => "WCOM",
        "WCP" => "WCOP",
        "WPB" => "WPUB",
        "WXX" => "WXXX",
        "TCP" => "TCMP",
        "TST" => "TSOT",
        "TSP" => "TSOP",
        "TSA" => "TSOA",
        "TS2" => "TSO2",
        "TSC" => "TSOC",
        "PCS" => "PCST",
        "TDS" => "TDES",
        "TID" => "TGID",
        "WFD" => "WFED",
        "TKD" => "TKWD",
        "MVN" => "MVNM",
        "MVI" => "MVIN",
        "GP1" => "GRP1",
        _ => return None,
    })
}

/// Convert an ID3v2.2 `PIC` payload (`[enc][3B fmt][pic_type][desc+term][data]`)
/// into an ID3v2.4 `APIC` payload (`[enc][mime\0][pic_type][desc+term][data]`).
fn convert_v22_pic_to_apic(payload: &[u8]) -> Option<Vec<u8>> {
    if payload.len() < 5 {
        return None;
    }
    let enc = payload[0];
    let fmt_str = std::str::from_utf8(&payload[1..4]).ok()?;
    let trimmed = fmt_str.trim_matches(|ch: char| ch == '\0' || ch.is_ascii_whitespace());
    let mime = match trimmed.to_ascii_uppercase().as_str() {
        "JPG" | "JPE" | "JPEG" => "image/jpeg".to_owned(),
        "PNG" => "image/png".to_owned(),
        "GIF" => "image/gif".to_owned(),
        "BMP" => "image/bmp".to_owned(),
        "TIF" | "TIFF" => "image/tiff".to_owned(),
        "-->" => "-->".to_owned(),
        "" => String::new(),
        other if other.bytes().all(|b| b.is_ascii_graphic()) => {
            format!("image/{}", other.to_ascii_lowercase())
        }
        _ => return None,
    };
    let mut apic = Vec::with_capacity(1 + mime.len() + 1 + (payload.len() - 4));
    apic.push(enc);
    apic.extend_from_slice(mime.as_bytes());
    apic.push(0);
    apic.extend_from_slice(&payload[4..]);
    Some(apic)
}

fn convert_v22_frame_to_v24(frame: &Id3Frame) -> Option<(String, Vec<u8>)> {
    if frame.id == "PIC" {
        let payload = convert_v22_pic_to_apic(&frame.payload)?;
        return Some(("APIC".to_owned(), payload));
    }
    v22_to_v24(&frame.id).map(|id| (id.to_owned(), frame.payload.clone()))
}

fn synchsafe_size(bytes: &[u8]) -> usize {
    ((bytes[0] as usize & 0x7F) << 21)
        | ((bytes[1] as usize & 0x7F) << 14)
        | ((bytes[2] as usize & 0x7F) << 7)
        | (bytes[3] as usize & 0x7F)
}

fn write_synchsafe(mut len: usize) -> [u8; 4] {
    let mut out = [0u8; 4];
    out[3] = (len & 0x7F) as u8;
    len >>= 7;
    out[2] = (len & 0x7F) as u8;
    len >>= 7;
    out[1] = (len & 0x7F) as u8;
    len >>= 7;
    out[0] = (len & 0x7F) as u8;
    out
}

fn deunsync(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    let mut index = 0;
    while index < data.len() {
        out.push(data[index]);
        if data[index] == 0xFF && index + 1 < data.len() && data[index + 1] == 0x00 {
            index += 2;
        } else {
            index += 1;
        }
    }
    out
}

struct Id3Frame {
    id: String,
    flags: [u8; 2],
    payload: Vec<u8>,
}

struct Mp3Image {
    version: u8,
    tag_end: u64,
    audio_end: u64,
    trailer_end: u64,
    frames: Vec<Id3Frame>,
    id3v1: Option<[u8; 128]>,
}

/// The bit rates an MPEG audio frame header may name, in kilobits per second.
fn mpeg_bitrates(version: u8, layer: u8) -> [u32; 16] {
    match (version, layer) {
        (3, 3) => [
            0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448, 0,
        ],
        (3, 2) => [
            0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 0,
        ],
        (3, _) => [
            0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0,
        ],
        (_, 3) => [
            0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256, 0,
        ],
        _ => [
            0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0,
        ],
    }
}

/// The sample rates an MPEG audio frame header may name, in hertz.
fn mpeg_sample_rates(version: u8) -> [u32; 3] {
    match version {
        3 => [44100, 48000, 32000],
        2 => [22050, 24000, 16000],
        _ => [11025, 12000, 8000],
    }
}

struct MpegFrame {
    version: u8,
    layer: u8,
    sample_rate: u32,
    length: usize,
}

fn mpeg_frame_header_bytes(header: &[u8; 4]) -> R<MpegFrame> {
    if header[0] != 0xFF || header[1] & 0xE0 != 0xE0 {
        return Err("the frame header carries no frame sync".into());
    }
    let version = (header[1] >> 3) & 0x03;
    if version == 1 {
        return Err("the frame header names a reserved version".into());
    }
    let layer = (header[1] >> 1) & 0x03;
    if layer == 0 {
        return Err("the frame header names a reserved layer".into());
    }
    let bitrate_index = (header[2] >> 4) & 0x0F;
    if bitrate_index == 0 || bitrate_index == 15 {
        return Err("the frame header names a free or invalid bit rate".into());
    }
    let rate_index = (header[2] >> 2) & 0x03;
    if rate_index == 3 {
        return Err("the frame header names a reserved sample rate".into());
    }
    let bitrate = mpeg_bitrates(version, layer)[bitrate_index as usize];
    let sample_rate = mpeg_sample_rates(version)[rate_index as usize];
    let padding = u32::from((header[2] >> 1) & 0x01);
    // Layer I uses 4-byte slots (`(12 * bitrate / sample_rate + padding) * 4`),
    // while Layers II and III use 1-byte slots.
    let length = match layer {
        3 => (12 * bitrate * 1000 / sample_rate + padding) * 4,
        2 => 144 * bitrate * 1000 / sample_rate + padding,
        _ => {
            if version == 3 {
                144 * bitrate * 1000 / sample_rate + padding
            } else {
                72 * bitrate * 1000 / sample_rate + padding
            }
        }
    };
    Ok(MpegFrame {
        version,
        layer,
        sample_rate,
        length: length as usize,
    })
}

/// Detect standard APEv1/APEv2 and Lyrics3v1/Lyrics3v2 trailers immediately
/// preceding `end` (which sits right before ID3v1 or EOF), returning the offset
/// where the MPEG audio stream ends.
fn find_mp3_audio_end(file: &mut File, tag_end: u64, end: u64) -> R<u64> {
    let mut cur = end;
    for _ in 0..4 {
        // APEv1 / APEv2 footer (32 bytes ending at `cur`).
        if cur >= tag_end + 32 {
            let footer = read_at_exact::<32>(file, cur - 32)?;
            if &footer[0..8] == b"APETAGEX" {
                let version = u32::from_le_bytes([footer[8], footer[9], footer[10], footer[11]]);
                let tag_size =
                    u32::from_le_bytes([footer[12], footer[13], footer[14], footer[15]]) as u64;
                let flags = u32::from_le_bytes([footer[20], footer[21], footer[22], footer[23]]);
                let has_header = (flags & 0x8000_0000) != 0;
                let total = tag_size.saturating_add(if has_header { 32 } else { 0 });
                if (version == 1000 || version == 2000) && tag_size >= 32 && cur >= tag_end + total
                {
                    let start = cur - total;
                    let valid_header = if has_header {
                        read_at_exact::<8>(file, start).is_ok_and(|hdr| &hdr == b"APETAGEX")
                    } else {
                        true
                    };
                    if valid_header {
                        cur = start;
                        continue;
                    }
                }
            }
        }
        // Lyrics3v2 (`LYRICSBEGIN ... <6-digit size> LYRICS200`).
        if cur >= tag_end + 15 {
            let tail = read_at_exact::<15>(file, cur - 15)?;
            if &tail[6..15] == b"LYRICS200" {
                if let Ok(size_str) = std::str::from_utf8(&tail[0..6]) {
                    if let Ok(body_size) = size_str.parse::<u64>() {
                        let total = body_size.saturating_add(15);
                        if body_size >= 11 && cur >= tag_end + total {
                            let start = cur - total;
                            if read_at_exact::<11>(file, start)
                                .is_ok_and(|hdr| &hdr == b"LYRICSBEGIN")
                            {
                                cur = start;
                                continue;
                            }
                        }
                    }
                }
            }
        }
        // Lyrics3v1 (`LYRICSBEGIN ... LYRICSEND`, max 5100 bytes).
        if cur >= tag_end + 20 {
            let tail = read_at_exact::<9>(file, cur - 9)?;
            if &tail == b"LYRICSEND" {
                let window_len = (cur - tag_end).min(5120) as usize;
                let window_start = cur - window_len as u64;
                let mut window = vec![0u8; window_len];
                file.seek(SeekFrom::Start(window_start))
                    .map_err(|e| format!("Failed to seek Lyrics3 trailer: {e}"))?;
                file.read_exact(&mut window)
                    .map_err(|e| format!("Failed to read Lyrics3 trailer: {e}"))?;
                if let Some(rel) = window.windows(11).rposition(|w| w == b"LYRICSBEGIN") {
                    cur = window_start + rel as u64;
                    continue;
                }
            }
        }
        break;
    }
    Ok(cur)
}

/// Confirm that the audio behind an ID3 tag is a run of valid MPEG frames
/// using bounded streaming I/O (never buffering the entire MP3 in RAM).
fn validate_mpeg_audio_file(
    file: &mut File,
    file_len: u64,
    file_name: &str,
    budget: &IoBudget,
) -> R<()> {
    let image = parse_mp3_file(file, file_len, budget)
        .map_err(|error| format!("The {file_name} file carries no MPEG audio: {error}"))?;
    let mut pos = image.tag_end;
    let audio_end = image.audio_end;
    if pos >= audio_end {
        return Err(format!(
            "The {file_name} file carries no MPEG audio behind its tag"
        ));
    }
    let window_cap = budget
        .chunk_bytes
        .min(64 * 1024)
        .min((audio_end - pos) as usize)
        .max(4);
    let _window = Reservation::new(window_cap as u64, "MPEG validation")?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(window_cap)
        .map_err(|_| format!("Failed to allocate {window_cap} bytes for MPEG validation"))?;
    buf.resize(window_cap, 0);
    let mut buf_start = 0u64;
    let mut buf_len = 0usize;

    let mut read_header_at = |offset: u64| -> R<[u8; 4]> {
        if offset + 4 > audio_end {
            return Err("the frame header is truncated".into());
        }
        if offset < buf_start || offset + 4 > buf_start + buf_len as u64 {
            let want = ((audio_end - offset).min(buf.len() as u64)) as usize;
            file.seek(SeekFrom::Start(offset))
                .map_err(|e| format!("failed to seek MPEG frame: {e}"))?;
            file.read_exact(&mut buf[..want])
                .map_err(|e| format!("failed to read MPEG frame: {e}"))?;
            buf_start = offset;
            buf_len = want;
        }
        let rel = (offset - buf_start) as usize;
        Ok([buf[rel], buf[rel + 1], buf[rel + 2], buf[rel + 3]])
    };

    let first_hdr = read_header_at(pos)
        .map_err(|error| format!("The {file_name} file carries no MPEG audio: {error}"))?;
    let first = mpeg_frame_header_bytes(&first_hdr)
        .map_err(|error| format!("The {file_name} file carries no MPEG audio: {error}"))?;
    while pos < audio_end {
        check_cancelled()?;
        let hdr = read_header_at(pos)
            .map_err(|error| format!("The {file_name} file carries no MPEG audio: {error}"))?;
        let frame = mpeg_frame_header_bytes(&hdr)
            .map_err(|error| format!("The {file_name} file carries no MPEG audio: {error}"))?;
        if frame.version != first.version
            || frame.layer != first.layer
            || frame.sample_rate != first.sample_rate
        {
            return Err(format!(
                "The {file_name} file carries an MPEG frame that does not follow the first one"
            ));
        }
        if pos + frame.length as u64 > audio_end {
            return Err(format!(
                "The {file_name} file ends inside an MPEG audio frame"
            ));
        }
        pos += frame.length as u64;
    }
    Ok(())
}

fn parse_mp3_file(file: &mut File, file_len: u64, budget: &IoBudget) -> R<Mp3Image> {
    let mut frames = Vec::new();
    let mut tag_end = 0u64;
    let prefix = read_prefix(file, file_len, 10)?;
    let version = if prefix.len() >= 3 && &prefix[0..3] == b"ID3" {
        if prefix.len() < 10 {
            return Err("The ID3 header is truncated".into());
        }
        let version = prefix[3];
        if !(2..=4).contains(&version) {
            return Err(format!("Unsupported ID3v2 version {version}"));
        }
        let flags = prefix[5];
        let unsync = flags & 0x80 != 0;
        let footer = version >= 4 && flags & 0x10 != 0;
        let plain = u32::from_be_bytes([prefix[6], prefix[7], prefix[8], prefix[9]]) as u64;
        let sync = synchsafe_size(&prefix[6..10]) as u64;
        let size = if version >= 4 || prefix[6..10].iter().all(|byte| byte & 0x80 == 0) {
            sync
        } else {
            plain
        };
        let region_end = 10u64
            .checked_add(size)
            .and_then(|v| v.checked_add(if footer { 10 } else { 0 }))
            .ok_or_else(|| "The ID3 tag size overflows".to_owned())?;
        if region_end > file_len {
            return Err("The ID3 tag does not fit the file".into());
        }
        let mut region = budget.read_exact_at(file, 10, size, "ID3v2 tag")?;
        if unsync {
            region = deunsync(&region);
        }
        let mut start = 0;
        if flags & 0x40 != 0 {
            if version == 2 || region.len() < 4 {
                return Err("The ID3 extended header is invalid".into());
            }
            let esize = if version >= 4 {
                synchsafe_size(&region[0..4])
            } else {
                u32::from_be_bytes([region[0], region[1], region[2], region[3]]) as usize
            };
            // v2.4 includes its size field; v2.3 excludes it.
            start = if version == 4 {
                esize
            } else {
                4usize
                    .checked_add(esize)
                    .ok_or("The ID3 extended header overflows")?
            };
            if start < (if version == 4 { 6 } else { 10 }) || start > region.len() {
                return Err("The ID3 extended header exceeds the tag".into());
            }
        }
        frames = parse_id3_frames(&region[start..], version)?;
        tag_end = region_end;
        version
    } else {
        0
    };
    let id3v1 = if file_len >= tag_end + 128 {
        let tail = read_at_exact::<128>(file, file_len - 128)?;
        if &tail[0..3] == b"TAG" {
            Some(tail)
        } else {
            None
        }
    } else {
        None
    };
    let trailer_end = if id3v1.is_some() {
        file_len - 128
    } else {
        file_len
    };
    let audio_end = find_mp3_audio_end(file, tag_end, trailer_end)?;
    Ok(Mp3Image {
        version,
        tag_end,
        audio_end,
        trailer_end,
        frames,
        id3v1,
    })
}

fn parse_id3_frames(region: &[u8], version: u8) -> R<Vec<Id3Frame>> {
    let header = if version == 2 { 6 } else { 10 };
    let id_len = if version == 2 { 3 } else { 4 };
    let mut out = Vec::new();
    let mut pos = 0;
    while pos + header <= region.len() {
        check_cancelled()?;
        let id_bytes = &region[pos..pos + id_len];
        if id_bytes[0] == 0 {
            break;
        }
        if !id_bytes
            .iter()
            .all(|byte| byte.is_ascii_uppercase() || byte.is_ascii_digit())
        {
            return Err("An ID3 frame identifier is invalid".into());
        }
        let size = if version == 2 {
            ((region[pos + 3] as usize) << 16)
                | ((region[pos + 4] as usize) << 8)
                | region[pos + 5] as usize
        } else if version == 4 {
            synchsafe_size(&region[pos + 4..pos + 8])
        } else {
            let plain = u32::from_be_bytes([
                region[pos + 4],
                region[pos + 5],
                region[pos + 6],
                region[pos + 7],
            ]) as usize;
            if pos + header + plain <= region.len() {
                plain
            } else {
                synchsafe_size(&region[pos + 4..pos + 8])
            }
        };
        if size > region.len() - pos - header {
            return Err("An ID3 frame does not fit the tag".into());
        }
        let flags = if version == 2 {
            [0, 0]
        } else {
            [region[pos + 8], region[pos + 9]]
        };
        let mut payload = Vec::new();
        payload
            .try_reserve_exact(size)
            .map_err(|_| "Failed to allocate an ID3 frame")?;
        payload.extend_from_slice(&region[pos + header..pos + header + size]);
        reserve_entry(&mut out, "ID3 frames")?;
        out.push(Id3Frame {
            id: String::from_utf8_lossy(id_bytes).into_owned(),
            flags,
            payload,
        });
        pos += header + size;
    }
    if region[pos..].iter().any(|byte| *byte != 0) {
        return Err("The ID3 tag contains unaccounted frame bytes".into());
    }
    Ok(out)
}

fn decode_latin1(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| char::from(*byte)).collect()
}

fn decode_utf16_le(bytes: &[u8]) -> String {
    let mut out = String::new();
    let mut index = 0;
    while index + 1 < bytes.len() {
        let unit = u16::from_le_bytes([bytes[index], bytes[index + 1]]);
        if (0xD800..0xDC00).contains(&unit) && index + 3 < bytes.len() {
            let low = u16::from_le_bytes([bytes[index + 2], bytes[index + 3]]);
            if (0xDC00..0xE000).contains(&low) {
                let combined = 0x10000 | ((unit as u32 - 0xD800) << 10) | (low as u32 - 0xDC00);
                if let Some(ch) = char::from_u32(combined) {
                    out.push(ch);
                    index += 4;
                    continue;
                }
            }
        }
        if let Some(ch) = char::from_u32(unit as u32) {
            out.push(ch);
        }
        index += 2;
    }
    out
}

fn decode_utf16_be(bytes: &[u8]) -> String {
    let mut out = String::new();
    let mut index = 0;
    while index + 1 < bytes.len() {
        let unit = u16::from_be_bytes([bytes[index], bytes[index + 1]]);
        if (0xD800..0xDC00).contains(&unit) && index + 3 < bytes.len() {
            let low = u16::from_be_bytes([bytes[index + 2], bytes[index + 3]]);
            if (0xDC00..0xE000).contains(&low) {
                let combined = 0x10000 | ((unit as u32 - 0xD800) << 10) | (low as u32 - 0xDC00);
                if let Some(ch) = char::from_u32(combined) {
                    out.push(ch);
                    index += 4;
                    continue;
                }
            }
        }
        if let Some(ch) = char::from_u32(unit as u32) {
            out.push(ch);
        }
        index += 2;
    }
    out
}

fn decode_utf16(bytes: &[u8]) -> String {
    if bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xFE {
        decode_utf16_le(&bytes[2..])
    } else if bytes.len() >= 2 && bytes[0] == 0xFE && bytes[1] == 0xFF {
        decode_utf16_be(&bytes[2..])
    } else {
        decode_utf16_le(bytes)
    }
}

fn decode_id3_text(enc: u8, bytes: &[u8], _version: u8) -> String {
    let decoded = match enc {
        0 => decode_latin1(bytes),
        1 => decode_utf16(bytes),
        2 => decode_utf16_be(bytes),
        3 => match String::from_utf8(bytes.to_vec()) {
            Ok(text) => text,
            Err(_) => decode_latin1(bytes),
        },
        _ => decode_latin1(bytes),
    };
    decoded.trim_end_matches('\0').to_owned()
}

fn decode_comm(payload: &[u8], version: u8) -> String {
    // ID3v2.2 COM, v2.3 COMM, and v2.4 COMM all share the same payload layout:
    // [text_encoding: u8][language: 3 bytes][short_desc + terminator][text].
    if payload.len() < 5 {
        return String::new();
    }
    let enc = payload[0];
    let rest = &payload[4..];
    let term_len = if enc == 1 || enc == 2 { 2 } else { 1 };
    let mut desc_end = None;
    let mut index = 0;
    while index + term_len <= rest.len() {
        if rest[index..index + term_len].iter().all(|byte| *byte == 0) {
            desc_end = Some(index + term_len);
            break;
        }
        index += term_len;
    }
    let text = match desc_end {
        Some(end) => &rest[end..],
        None => rest,
    };
    decode_id3_text(enc, text, version)
}

fn decode_txxx(payload: &[u8], version: u8) -> Option<(String, String)> {
    if payload.len() < 2 {
        return None;
    }
    let enc = payload[0];
    let rest = &payload[1..];
    let term_len = if enc == 1 || enc == 2 { 2 } else { 1 };
    let mut index = 0;
    while index + term_len <= rest.len() {
        if rest[index..index + term_len].iter().all(|byte| *byte == 0) {
            let desc = decode_id3_text(enc, &rest[..index], version);
            let value = decode_id3_text(enc, &rest[index + term_len..], version);
            return Some((desc, value));
        }
        index += term_len;
    }
    None
}

fn is_txxx_frame(id: &str, version: u8) -> bool {
    id == "TXXX" || (version == 2 && id == "TXX")
}

fn is_txxx_comment(frame: &Id3Frame, version: u8) -> bool {
    if !is_txxx_frame(&frame.id, version) {
        return false;
    }
    decode_txxx(&frame.payload, version)
        .is_some_and(|(desc, _)| desc.trim().eq_ignore_ascii_case("comment"))
}

fn id3_frame_tag(frame: &Id3Frame, version: u8) -> Option<&'static str> {
    if let Some(tag) = id3_tag(&frame.id, version) {
        return Some(tag);
    }
    if is_txxx_comment(frame, version) {
        return Some("comment");
    }
    None
}

fn decode_id3_frame_text(frame: &Id3Frame, tag: &str, version: u8) -> Option<String> {
    if is_txxx_frame(&frame.id, version) {
        let (_, text) = decode_txxx(&frame.payload, version)?;
        return if text.trim().is_empty() {
            None
        } else {
            Some(text)
        };
    }
    decode_frame_text(tag, &frame.payload, version)
}

fn decode_frame_text(tag: &str, payload: &[u8], version: u8) -> Option<String> {
    if payload.is_empty() {
        return None;
    }
    if tag == "comment" {
        let text = decode_comm(payload, version);
        return if text.trim().is_empty() {
            None
        } else {
            Some(text)
        };
    }
    // ID3v2.2, v2.3, and v2.4 text information frames all lead with a 1-byte
    // text encoding indicator (0 = ISO-8859-1, 1 = UTF-16/UCS-2 with BOM,
    // 2 = UTF-16BE, 3 = UTF-8).
    let text = decode_id3_text(payload[0], &payload[1..], version);
    if text.trim().is_empty() {
        None
    } else {
        Some(text)
    }
}

fn decode_id3v1_field(slice: &[u8]) -> Option<String> {
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    let text = decode_latin1(&slice[..end]);
    let trimmed = text.trim_end();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

fn read_id3v1_tags(v1: &[u8; 128]) -> TagMap {
    let mut tags = TagMap::new();
    if &v1[0..3] != b"TAG" {
        return tags;
    }
    if let Some(title) = decode_id3v1_field(&v1[3..33]) {
        tags.insert("title".to_owned(), title);
    }
    if let Some(artist) = decode_id3v1_field(&v1[33..63]) {
        tags.insert("artist".to_owned(), artist);
    }
    if let Some(album) = decode_id3v1_field(&v1[63..93]) {
        tags.insert("album".to_owned(), album);
    }
    if let Some(year) = decode_id3v1_field(&v1[93..97]) {
        tags.insert("date".to_owned(), year);
    }
    let has_v11_track = v1[125] == 0 && v1[126] != 0;
    let comment_slice = if has_v11_track {
        &v1[97..125]
    } else {
        &v1[97..127]
    };
    if let Some(comment) = decode_id3v1_field(comment_slice) {
        tags.insert("comment".to_owned(), comment);
    }
    if has_v11_track {
        tags.insert("track".to_owned(), v1[126].to_string());
    }
    let genre_idx = v1[127] as usize;
    let all_fields_blank = v1[3..127].iter().all(|&b| b == 0);
    if genre_idx < ID3V1_GENRES.len() && !(all_fields_blank && genre_idx == 0) {
        tags.insert("genre".to_owned(), ID3V1_GENRES[genre_idx].to_owned());
    }
    tags
}

fn encode_latin1_fixed(value: &str, max_len: usize) -> Option<Vec<u8>> {
    let mut bytes = Vec::with_capacity(value.len());
    for ch in value.chars() {
        let code = ch as u32;
        if code == 0 || code > 0xFF {
            return None;
        }
        bytes.push(code as u8);
    }
    if bytes.len() > max_len {
        return None;
    }
    Some(bytes)
}

/// Build an updated 128-byte ID3v1.1 block matching `tags` whenever every
/// ID3v1-applicable tag fits faithfully without truncation or contradiction.
/// Returns `None` when no ID3v1 fields remain or when a tag cannot be stored
/// faithfully in ID3v1 (leaving ID3v2.4 as the single authoritative tag block).
fn build_consistent_id3v1(tags: &TagMap) -> Option<[u8; 128]> {
    let mut out = [0u8; 128];
    out[0..3].copy_from_slice(b"TAG");
    out[127] = 0xFF;
    let mut any = false;

    if let Some(title) = tags.get("title") {
        let bytes = encode_latin1_fixed(title, 30)?;
        out[3..3 + bytes.len()].copy_from_slice(&bytes);
        any = true;
    }
    if let Some(artist) = tags.get("artist") {
        let bytes = encode_latin1_fixed(artist, 30)?;
        out[33..33 + bytes.len()].copy_from_slice(&bytes);
        any = true;
    }
    if let Some(album) = tags.get("album") {
        let bytes = encode_latin1_fixed(album, 30)?;
        out[63..63 + bytes.len()].copy_from_slice(&bytes);
        any = true;
    }
    if let Some(date) = tags.get("date") {
        let bytes = encode_latin1_fixed(date, 4)?;
        out[93..93 + bytes.len()].copy_from_slice(&bytes);
        any = true;
    }
    let track_num = match tags.get("track") {
        Some(track) => {
            let n = tag_number(track).parse::<u32>().ok()?;
            if !(1..=255).contains(&n) {
                return None;
            }
            any = true;
            Some(n as u8)
        }
        None => None,
    };
    if let Some(comment) = tags.get("comment") {
        let limit = if track_num.is_some() { 28 } else { 30 };
        let bytes = encode_latin1_fixed(comment, limit)?;
        out[97..97 + bytes.len()].copy_from_slice(&bytes);
        any = true;
    }
    if let Some(track) = track_num {
        out[125] = 0;
        out[126] = track;
    }
    if let Some(genre) = tags.get("genre") {
        let idx = ID3V1_GENRES
            .iter()
            .position(|entry| entry.eq_ignore_ascii_case(genre))?;
        out[127] = idx as u8;
        any = true;
    }
    if any {
        Some(out)
    } else {
        None
    }
}

fn read_mp3_tags_file(file: &mut File, file_len: u64, budget: &IoBudget) -> R<TagMap> {
    let image = parse_mp3_file(file, file_len, budget)?;
    let mut tags = TagMap::new();
    for frame in &image.frames {
        let Some(tag) = id3_frame_tag(frame, image.version) else {
            continue;
        };
        if tags.contains_key(tag) {
            continue;
        }
        if let Some(value) = decode_id3_frame_text(frame, tag, image.version) {
            tags.insert(tag.to_owned(), value);
        }
    }
    if let Some(v1) = &image.id3v1 {
        for (tag, value) in read_id3v1_tags(v1) {
            tags.entry(tag).or_insert(value);
        }
    }
    Ok(tags)
}

/// The text an ID3 frame stores: the language frame carries the language of
/// the comment and a track frame retains its count and total.
fn id3_frame_value(tag: &str, value: &str, language: &str) -> String {
    if tag == "language" {
        return language.to_owned();
    }
    value.to_owned()
}

fn build_frame(tag: &str, value: &str, language: &str) -> Vec<u8> {
    let id = id3_atom(tag);
    let mut payload = Vec::with_capacity(4 + value.len());
    // The text of an ID3v2.4 frame is written as UTF-8.
    payload.push(3u8);
    if tag == "comment" {
        payload.extend_from_slice(language.as_bytes());
        payload.push(0);
        payload.extend_from_slice(value.as_bytes());
    } else {
        payload.extend_from_slice(value.as_bytes());
    }
    let mut out = Vec::with_capacity(10 + payload.len());
    out.extend_from_slice(id.as_bytes());
    out.extend_from_slice(&write_synchsafe(payload.len()));
    out.extend_from_slice(&[0, 0]);
    out.extend_from_slice(&payload);
    out
}

fn rebuild_frame(id: &str, flags: &[u8; 2], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(10 + payload.len());
    out.extend_from_slice(id.as_bytes());
    out.extend_from_slice(&write_synchsafe(payload.len()));
    out.extend_from_slice(flags);
    out.extend_from_slice(payload);
    out
}

fn rebuild_v23_frame(id: &str, flags: &[u8; 2], payload: &[u8]) -> R<Vec<u8>> {
    let len = u32::try_from(payload.len()).map_err(|_| "An ID3v2.3 frame is too large")?;
    let mut out = Vec::new();
    out.try_reserve_exact(10 + payload.len())
        .map_err(|_| "Failed to allocate an ID3 frame")?;
    out.extend_from_slice(id.as_bytes());
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(flags);
    out.extend_from_slice(payload);
    Ok(out)
}

fn build_v23_frame(tag: &str, value: &str, language: &str) -> R<Vec<u8>> {
    let (enc, text) = encode_id3_v22_text(value);
    let mut payload = Vec::new();
    payload
        .try_reserve_exact(text.len() + 8)
        .map_err(|_| "Failed to allocate an ID3 frame")?;
    payload.push(enc);
    if tag == "comment" {
        payload.extend_from_slice(language.as_bytes());
        payload.extend_from_slice(if enc == 1 {
            &[0xff, 0xfe, 0, 0][..]
        } else {
            &[0][..]
        });
    }
    payload.extend_from_slice(&text);
    rebuild_v23_frame(
        if tag == "date" { "TYER" } else { id3_atom(tag) },
        &[0, 0],
        &payload,
    )
}

fn id3_identity_frame(frame: &Id3Frame, version: u8) -> bool {
    if matches!(
        frame.id.as_str(),
        "TENC"
            | "TEN"
            | "TSSE"
            | "TSS"
            | "WOAR"
            | "WAR"
            | "WXXX"
            | "WXX"
            | "UFID"
            | "UFI"
            | "PRIV"
            | "POPM"
            | "POP"
    ) {
        return true;
    }
    if is_txxx_frame(&frame.id, version) {
        return decode_txxx(&frame.payload, version)
            .is_some_and(|(description, _)| identity_field(&description));
    }
    false
}

fn encode_id3_v22_text(value: &str) -> (u8, Vec<u8>) {
    if value.chars().all(|ch| (ch as u32) <= 0xFF) {
        (0u8, value.chars().map(|ch| ch as u8).collect())
    } else {
        let mut bytes = Vec::with_capacity(2 + value.len() * 2);
        bytes.extend_from_slice(&[0xFF, 0xFE]);
        for unit in value.encode_utf16() {
            bytes.extend_from_slice(&unit.to_le_bytes());
        }
        (1u8, bytes)
    }
}

fn rebuild_v22_frame(id: &str, payload: &[u8]) -> R<Vec<u8>> {
    if payload.len() > 0x00FF_FFFF {
        return Err(format!(
            "The ID3v2.2 {id} frame ({} bytes) exceeds the 16 MiB ID3v2.2 frame size limit",
            payload.len()
        ));
    }
    let len = payload.len();
    let mut out = Vec::with_capacity(6 + len);
    out.extend_from_slice(id.as_bytes());
    out.push(((len >> 16) & 0xFF) as u8);
    out.push(((len >> 8) & 0xFF) as u8);
    out.push((len & 0xFF) as u8);
    out.extend_from_slice(payload);
    Ok(out)
}

fn build_v22_frame(tag: &str, value: &str, language: &str) -> R<Vec<u8>> {
    let id = id3_v22_atom(tag);
    let (enc, text_bytes) = encode_id3_v22_text(value);
    let mut payload = Vec::with_capacity(6 + text_bytes.len());
    payload.push(enc);
    if tag == "comment" {
        payload.extend_from_slice(language.as_bytes());
        if enc == 1 {
            payload.extend_from_slice(&[0, 0]);
        } else {
            payload.push(0);
        }
    }
    payload.extend_from_slice(&text_bytes);
    rebuild_v22_frame(id, &payload)
}

fn scrub_ape_trailer(trailer: &[u8]) -> R<Vec<u8>> {
    let mut output = Vec::new();
    output
        .try_reserve_exact(trailer.len())
        .map_err(|_| "Failed to allocate MPEG trailer")?;
    output.extend_from_slice(trailer);
    let mut signatures = Vec::new();
    for (at, bytes) in trailer.windows(8).enumerate() {
        if bytes == b"APETAGEX" {
            reserve_entry(&mut signatures, "APE signatures")?;
            signatures.push(at);
        }
    }
    if signatures.is_empty() {
        return Ok(output);
    }
    // APE headers precede the items; the footer is the signature after them.
    // Other signature positions cannot safely be interpreted as item data.
    let footer_at = *signatures.last().ok_or("Missing APE footer")?;
    if footer_at + 32 > trailer.len() {
        return Err("The APE footer is truncated".into());
    }
    let footer = &trailer[footer_at..footer_at + 32];
    let version = u32::from_le_bytes(footer[8..12].try_into().unwrap());
    let size = u32::from_le_bytes(footer[12..16].try_into().unwrap()) as usize;
    let count = u32::from_le_bytes(footer[16..20].try_into().unwrap()) as usize;
    let flags = u32::from_le_bytes(footer[20..24].try_into().unwrap());
    if !matches!(version, 1000 | 2000) || size < 32 || size > footer_at + 32 || count > size / 9 {
        return Err("The APE footer has invalid dimensions".into());
    }
    let items_at = footer_at + 32 - size;
    let has_header = flags & 0x8000_0000 != 0;
    let start = if has_header {
        items_at
            .checked_sub(32)
            .ok_or("The APE header is missing")?
    } else {
        items_at
    };
    if has_header && (&trailer[start..start + 8] != b"APETAGEX" || signatures.len() != 2) {
        return Err("The APE header is invalid".into());
    }
    if !has_header && signatures.len() != 1 {
        return Err("The APE trailer has ambiguous headers".into());
    }
    let mut kept = Vec::new();
    kept.try_reserve_exact(footer_at - items_at)
        .map_err(|_| "Failed to allocate APE items")?;
    let mut pos = items_at;
    let mut kept_count = 0u32;
    for _ in 0..count {
        check_cancelled()?;
        if pos + 8 > footer_at {
            return Err("An APE item header is truncated".into());
        }
        let item_start = pos;
        let value_len = u32::from_le_bytes(trailer[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 8;
        let key_end = trailer[pos..footer_at]
            .iter()
            .position(|byte| *byte == 0)
            .map(|relative| pos + relative)
            .ok_or("An APE item key is unterminated")?;
        let key = std::str::from_utf8(&trailer[pos..key_end])
            .map_err(|_| "An APE item key is invalid")?;
        pos = key_end + 1;
        let item_end = pos
            .checked_add(value_len)
            .ok_or("An APE item size overflows")?;
        if item_end > footer_at {
            return Err("An APE item exceeds its tag".into());
        }
        pos = item_end;
        if !identity_field(key) {
            kept.extend_from_slice(&trailer[item_start..item_end]);
            kept_count += 1;
        }
    }
    if pos != footer_at {
        return Err("The APE tag has unaccounted bytes".into());
    }
    if kept_count as usize == count {
        return Ok(output);
    }
    let new_size = u32::try_from(kept.len() + 32).map_err(|_| "The APE tag is too large")?;
    let mut rebuilt = Vec::new();
    rebuilt
        .try_reserve_exact(trailer.len())
        .map_err(|_| "Failed to allocate MPEG trailer")?;
    rebuilt.extend_from_slice(&trailer[..start]);
    if has_header {
        let mut header = trailer[start..items_at].to_vec();
        header[12..16].copy_from_slice(&new_size.to_le_bytes());
        header[16..20].copy_from_slice(&kept_count.to_le_bytes());
        rebuilt.extend_from_slice(&header);
    }
    rebuilt.extend_from_slice(&kept);
    let mut footer = footer.to_vec();
    footer[12..16].copy_from_slice(&new_size.to_le_bytes());
    footer[16..20].copy_from_slice(&kept_count.to_le_bytes());
    rebuilt.extend_from_slice(&footer);
    rebuilt.extend_from_slice(&trailer[footer_at + 32..]);
    Ok(rebuilt)
}

fn write_mp3_stream(
    src: &mut File,
    file_len: u64,
    dst: &mut File,
    changes: &TagChanges,
    language_default: &str,
    budget: &IoBudget,
) -> R<u64> {
    let image = parse_mp3_file(src, file_len, budget)?;
    let v1_existing = image
        .id3v1
        .as_ref()
        .map(read_id3v1_tags)
        .unwrap_or_default();
    let mut existing_tlan: Option<String> = None;
    let mut existing_comm_lang: Option<String> = None;
    for frame in &image.frames {
        match id3_tag(&frame.id, image.version) {
            Some("language") if existing_tlan.is_none() && frame.payload.len() >= 2 => {
                let raw = decode_id3_text(frame.payload[0], &frame.payload[1..], image.version);
                if let Ok(norm) = normalize_language(&raw) {
                    existing_tlan = Some(norm);
                }
            }
            Some("comment") if existing_comm_lang.is_none() && frame.payload.len() >= 4 => {
                let raw = String::from_utf8_lossy(&frame.payload[1..4]);
                if let Ok(norm) = normalize_language(&raw) {
                    existing_comm_lang = Some(norm);
                }
            }
            _ => {}
        }
    }
    let existing_language = existing_tlan.or(existing_comm_lang);
    let language = match changes.get("language") {
        Some(TagChange::Set(value)) => normalize_language(value)?,
        _ => existing_language.unwrap_or_else(|| language_default.to_owned()),
    };

    // Upgrade ID3v2.2 to ID3v2.4 whenever every preserved frame maps losslessly
    // (including PIC -> APIC MIME conversion and all standard v2.2 frames). If
    // any preserved v2.2 frame cannot be mapped losslessly, keep ID3v2.2 framing
    // so zero metadata or artwork bytes are ever silently dropped.
    let keep_v22 = image.version == 2
        && image
            .frames
            .iter()
            .filter(|frame| !id3_identity_frame(frame, 2))
            .any(|frame| match id3_frame_tag(frame, 2) {
                Some(tag) => {
                    changes.get(tag).is_none() && convert_v22_frame_to_v24(frame).is_none()
                }
                None => convert_v22_frame_to_v24(frame).is_none(),
            });

    let mut out_frames: Vec<Vec<u8>> = Vec::new();
    let mut emitted: Vec<&str> = Vec::new();
    let mut final_tags = TagMap::new();
    for frame in &image.frames {
        check_cancelled()?;
        if id3_identity_frame(frame, image.version) {
            continue;
        }
        match id3_frame_tag(frame, image.version) {
            Some(tag) => match changes.get(tag) {
                Some(TagChange::Set(value)) => {
                    if !emitted.contains(&tag) {
                        let frame_value = id3_frame_value(tag, value, &language);
                        let built = if keep_v22 {
                            build_v22_frame(tag, &frame_value, &language)?
                        } else if image.version == 3 {
                            build_v23_frame(tag, &frame_value, &language)?
                        } else {
                            build_frame(tag, &frame_value, &language)
                        };
                        reserve_entry(&mut out_frames, "ID3 output frames")?;
                        out_frames.push(built);
                        final_tags.insert(tag.to_owned(), frame_value);
                        reserve_entry(&mut emitted, "ID3 output frames")?;
                        emitted.push(tag);
                    }
                }
                Some(TagChange::Remove) => {}
                None => {
                    if let Some(val) = decode_id3_frame_text(frame, tag, image.version) {
                        final_tags.entry(tag.to_owned()).or_insert(val);
                    }
                    if !emitted.contains(&tag) {
                        reserve_entry(&mut emitted, "ID3 output frames")?;
                        emitted.push(tag);
                    }
                    if keep_v22 {
                        reserve_entry(&mut out_frames, "ID3 output frames")?;
                        out_frames.push(rebuild_v22_frame(&frame.id, &frame.payload)?);
                    } else if image.version == 2 {
                        let (id, payload) = convert_v22_frame_to_v24(frame)
                            .unwrap_or_else(|| (frame.id.clone(), frame.payload.clone()));
                        reserve_entry(&mut out_frames, "ID3 output frames")?;
                        out_frames.push(rebuild_frame(&id, &[0, 0], &payload));
                    } else {
                        reserve_entry(&mut out_frames, "ID3 output frames")?;
                        out_frames.push(if image.version == 3 {
                            rebuild_v23_frame(&frame.id, &frame.flags, &frame.payload)?
                        } else {
                            rebuild_frame(&frame.id, &frame.flags, &frame.payload)
                        });
                    }
                }
            },
            None => {
                if keep_v22 {
                    reserve_entry(&mut out_frames, "ID3 output frames")?;
                    out_frames.push(rebuild_v22_frame(&frame.id, &frame.payload)?);
                } else if image.version == 2 {
                    if let Some((id, payload)) = convert_v22_frame_to_v24(frame) {
                        reserve_entry(&mut out_frames, "ID3 output frames")?;
                        out_frames.push(rebuild_frame(&id, &[0, 0], &payload));
                    }
                } else {
                    reserve_entry(&mut out_frames, "ID3 output frames")?;
                    out_frames.push(if image.version == 3 {
                        rebuild_v23_frame(&frame.id, &frame.flags, &frame.payload)?
                    } else {
                        rebuild_frame(&frame.id, &frame.flags, &frame.payload)
                    });
                }
            }
        }
    }
    for tag in ID3_ORDER {
        if let Some(TagChange::Set(value)) = changes.get(tag) {
            if !emitted.contains(&tag) {
                let frame_value = id3_frame_value(tag, value, &language);
                let built = if keep_v22 {
                    build_v22_frame(tag, &frame_value, &language)?
                } else if image.version == 3 {
                    build_v23_frame(tag, &frame_value, &language)?
                } else {
                    build_frame(tag, &frame_value, &language)
                };
                reserve_entry(&mut out_frames, "ID3 output frames")?;
                out_frames.push(built);
                final_tags.insert(tag.to_owned(), frame_value);
                reserve_entry(&mut emitted, "ID3 output frames")?;
                emitted.push(tag);
            }
        } else if !matches!(changes.get(tag), Some(TagChange::Remove)) && !emitted.contains(&tag) {
            // Migrate untouched ID3v1 tags into ID3v2 so they survive
            // consistently even if the ID3v1 block is updated or dropped.
            if let Some(v1_val) = v1_existing.get(tag) {
                let frame_value = id3_frame_value(tag, v1_val, &language);
                let built = if keep_v22 {
                    build_v22_frame(tag, &frame_value, &language)?
                } else if image.version == 3 {
                    build_v23_frame(tag, &frame_value, &language)?
                } else {
                    build_frame(tag, &frame_value, &language)
                };
                reserve_entry(&mut out_frames, "ID3 output frames")?;
                out_frames.push(built);
                final_tags.insert(tag.to_owned(), frame_value);
                reserve_entry(&mut emitted, "ID3 output frames")?;
                emitted.push(tag);
            }
        }
    }
    let body_len: usize = out_frames
        .iter()
        .try_fold(0usize, |sum, frame| sum.checked_add(frame.len()))
        .ok_or("The ID3v2 tag size overflows")?;
    if body_len > 0x0FFF_FFFF {
        return Err(format!(
            "The ID3v2 tag ({body_len} bytes) exceeds the 256 MiB ID3v2 size limit"
        ));
    }
    let mut header = [0u8; 10];
    header[0..3].copy_from_slice(b"ID3");
    header[3] = if keep_v22 {
        2
    } else if image.version == 3 {
        3
    } else {
        4
    };
    header[4] = 0;
    header[5] = 0;
    header[6..10].copy_from_slice(&write_synchsafe(body_len));
    dst.write_all(&header)
        .map_err(|e| format!("Failed to write ID3v2 header: {e}"))?;
    let mut written = 10u64;
    for frame in &out_frames {
        dst.write_all(frame)
            .map_err(|e| format!("Failed to write ID3v2 frame: {e}"))?;
        written += frame.len() as u64;
    }
    // Keep encoded audio byte-for-byte. Sanitize only identified APE fields;
    // all other trailer bytes retain their original order and payload.
    if image.audio_end > image.tag_end {
        written += budget.copy_range(src, dst, image.tag_end, image.audio_end - image.tag_end)?;
    }
    if image.trailer_end > image.audio_end {
        let trailer = budget.read_exact_at(
            src,
            image.audio_end,
            image.trailer_end - image.audio_end,
            "MPEG trailer",
        )?;
        let trailer = scrub_ape_trailer(&trailer)?;
        dst.write_all(&trailer)
            .map_err(|e| format!("Failed to write MPEG trailer: {e}"))?;
        written += trailer.len() as u64;
    }
    // Update ID3v1 consistently if the source had one and every ID3v1 tag fits
    // faithfully; otherwise omit ID3v1 so stale or truncated values never linger.
    if image.id3v1.is_some() {
        if let Some(updated_v1) = build_consistent_id3v1(&final_tags) {
            dst.write_all(&updated_v1)
                .map_err(|e| format!("Failed to write ID3v1 trailer: {e}"))?;
            written += 128;
        }
    }
    Ok(written)
}

fn strip_mp3_stream(src: &mut File, file_len: u64, dst: &mut File, budget: &IoBudget) -> R<u64> {
    let image = parse_mp3_file(src, file_len, budget)?;
    if image.tag_end == 0 && image.audio_end == file_len {
        return budget.copy_range(src, dst, 0, file_len);
    }
    if image.audio_end > image.tag_end {
        budget.copy_range(src, dst, image.tag_end, image.audio_end - image.tag_end)
    } else {
        Ok(0)
    }
}
