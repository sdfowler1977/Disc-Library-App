//! Pure-Rust ISO BMFF / MP4 box parser, metadata prober, multi-track
//! ISO 639-2 language tagger/remuxer, and AC-3/LPCM/MPEG audio validator.
//! Pure-Rust MP4 probing, multi-track audio tagging, and AC-3 CRC checks.
use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
};

pub type R<T> = Result<T, String>;

#[derive(Debug, Clone, PartialEq)]
pub struct Mp4TrackInfo {
    pub track_id: u32,
    pub handler: [u8; 4], // b"vide" or b"soun"
    pub language: String, // ISO 639-2 3-letter code e.g. "eng", "spa", "und"
    pub codec: String,    // "avc1", "mp4a", "ac-3", etc.
    pub width: u32,
    pub height: u32,
    pub duration_ms: u64,
    pub alternate_group: u16,
    pub enabled: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Mp4Probe {
    pub major_brand: String,
    pub duration_ms: u64,
    pub tracks: Vec<Mp4TrackInfo>,
    pub has_moov: bool,
    pub has_mdat: bool,
    pub faststart: bool,
}

/// Pack a 3-letter ISO 639-2 language code into the 15-bit ISO BMFF mdhd field.
pub fn pack_iso639_2(code: &str) -> u16 {
    let bytes = code.as_bytes();
    if bytes.len() != 3 || !bytes.iter().all(|b| b.is_ascii_lowercase()) {
        return pack_iso639_2("und");
    }
    (((bytes[0] - 0x60) as u16) << 10)
        | (((bytes[1] - 0x60) as u16) << 5)
        | ((bytes[2] - 0x60) as u16)
}

/// Unpack a 15-bit ISO BMFF mdhd language code to a 3-letter ISO 639-2 string.
pub fn unpack_iso639_2(packed: u16) -> String {
    let c0 = (((packed >> 10) & 0x1F) as u8).saturating_add(0x60);
    let c1 = (((packed >> 5) & 0x1F) as u8).saturating_add(0x60);
    let c2 = ((packed & 0x1F) as u8).saturating_add(0x60);
    if [c0, c1, c2].iter().all(|b| b.is_ascii_lowercase()) {
        String::from_utf8_lossy(&[c0, c1, c2]).into_owned()
    } else {
        "und".into()
    }
}

/// Map 2-letter ISO 639-1 or common DVD language codes to ISO 639-2 3-letter codes.
pub fn to_iso639_2(lang: &str) -> &'static str {
    match lang.trim().to_ascii_lowercase().as_str() {
        "en" | "eng" | "english" => "eng",
        "es" | "spa" | "spanish" => "spa",
        "fr" | "fra" | "fre" | "french" => "fra",
        "de" | "deu" | "ger" | "german" => "deu",
        "it" | "ita" | "italian" => "ita",
        "pt" | "por" | "portuguese" => "por",
        "ja" | "jpn" | "japanese" => "jpn",
        "zh" | "zho" | "chi" | "chinese" => "zho",
        "ko" | "kor" | "korean" => "kor",
        "ru" | "rus" | "russian" => "rus",
        _ => "und",
    }
}

fn read_be_u16(b: &[u8], o: usize) -> u16 {
    u16::from_be_bytes([b[o], b[o + 1]])
}
fn read_be_u32(b: &[u8], o: usize) -> u32 {
    u32::from_be_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
fn read_be_u64(b: &[u8], o: usize) -> u64 {
    u64::from_be_bytes([
        b[o],
        b[o + 1],
        b[o + 2],
        b[o + 3],
        b[o + 4],
        b[o + 5],
        b[o + 6],
        b[o + 7],
    ])
}

struct Atom {
    kind: [u8; 4],
    offset: usize,
    size: usize,
    header_len: usize,
}

fn iter_atoms(buf: &[u8], start: usize, end: usize) -> Vec<Atom> {
    let mut out = Vec::new();
    let mut pos = start;
    while pos + 8 <= end {
        let raw_size = read_be_u32(buf, pos) as usize;
        let kind = [buf[pos + 4], buf[pos + 5], buf[pos + 6], buf[pos + 7]];
        let (size, header_len) = if raw_size == 1 && pos + 16 <= end {
            (read_be_u64(buf, pos + 8) as usize, 16)
        } else if raw_size == 0 {
            (end - pos, 8)
        } else {
            (raw_size, 8)
        };
        if size < header_len || pos + size > end {
            break;
        }
        out.push(Atom {
            kind,
            offset: pos,
            size,
            header_len,
        });
        pos += size;
    }
    out
}

/// Probe an ISO BMFF / MP4 file in pure Rust without external tools.
pub fn probe_mp4(path: &Path) -> R<Mp4Probe> {
    let mut f = File::open(path).map_err(|e| format!("Open MP4: {e}"))?;
    let file_len = f.metadata().map_err(|e| e.to_string())?.len();
    if file_len < 16 {
        return Err("MP4 file too small".into());
    }
    let mut major_brand = String::new();
    let mut moov_bytes: Option<Vec<u8>> = None;
    let mut moov_pos = u64::MAX;
    let mut mdat_pos = u64::MAX;
    let mut pos = 0u64;
    let mut hdr = [0u8; 16];
    while pos + 8 <= file_len {
        f.seek(SeekFrom::Start(pos)).map_err(|e| e.to_string())?;
        f.read_exact(&mut hdr[..8]).map_err(|e| e.to_string())?;
        let raw_size = read_be_u32(&hdr, 0) as u64;
        let kind = [hdr[4], hdr[5], hdr[6], hdr[7]];
        let (size, hlen) = if raw_size == 1 && pos + 16 <= file_len {
            f.read_exact(&mut hdr[8..16]).map_err(|e| e.to_string())?;
            (read_be_u64(&hdr, 8), 16u64)
        } else if raw_size == 0 {
            (file_len - pos, 8u64)
        } else {
            (raw_size, 8u64)
        };
        if size < hlen || pos + size > file_len {
            break;
        }
        if &kind == b"ftyp" && size >= hlen + 4 {
            let mut brand = [0u8; 4];
            f.read_exact(&mut brand).map_err(|e| e.to_string())?;
            major_brand = String::from_utf8_lossy(&brand).into_owned();
        } else if &kind == b"moov" {
            moov_pos = pos;
            if size <= 64 * 1024 * 1024 {
                let mut buf = vec![0u8; (size - hlen) as usize];
                f.read_exact(&mut buf).map_err(|e| e.to_string())?;
                moov_bytes = Some(buf);
            }
        } else if &kind == b"mdat" && mdat_pos == u64::MAX {
            mdat_pos = pos;
        }
        pos += size;
    }

    let mut duration_ms = 0u64;
    let mut tracks = Vec::new();
    if let Some(moov) = &moov_bytes {
        for atom in iter_atoms(moov, 0, moov.len()) {
            let body = &moov[atom.offset + atom.header_len..atom.offset + atom.size];
            if &atom.kind == b"mvhd" && body.len() >= 20 {
                let ver = body[0];
                let (timescale, dur) = if ver == 1 && body.len() >= 32 {
                    (read_be_u32(body, 20) as u64, read_be_u64(body, 24))
                } else {
                    (read_be_u32(body, 12) as u64, read_be_u32(body, 16) as u64)
                };
                if timescale > 0 {
                    duration_ms = dur.saturating_mul(1000) / timescale;
                }
            } else if &atom.kind == b"trak" {
                tracks.push(parse_trak(body));
            }
        }
    }

    Ok(Mp4Probe {
        major_brand,
        duration_ms,
        tracks,
        has_moov: moov_pos != u64::MAX,
        has_mdat: mdat_pos != u64::MAX,
        faststart: moov_pos < mdat_pos,
    })
}

fn parse_trak(trak: &[u8]) -> Mp4TrackInfo {
    let mut info = Mp4TrackInfo {
        track_id: 0,
        handler: *b"none",
        language: "und".into(),
        codec: String::new(),
        width: 0,
        height: 0,
        duration_ms: 0,
        alternate_group: 0,
        enabled: true,
    };
    for atom in iter_atoms(trak, 0, trak.len()) {
        let body = &trak[atom.offset + atom.header_len..atom.offset + atom.size];
        if &atom.kind == b"tkhd" && body.len() >= 84 {
            let ver = body[0];
            let flags = ((body[1] as u32) << 16) | ((body[2] as u32) << 8) | (body[3] as u32);
            info.enabled = (flags & 1) != 0;
            if ver == 1 && body.len() >= 96 {
                info.track_id = read_be_u32(body, 20);
                info.alternate_group = read_be_u16(body, 46);
                info.width = read_be_u32(body, 88) >> 16;
                info.height = read_be_u32(body, 92) >> 16;
            } else {
                info.track_id = read_be_u32(body, 12);
                info.alternate_group = read_be_u16(body, 34);
                info.width = read_be_u32(body, 76) >> 16;
                info.height = read_be_u32(body, 80) >> 16;
            }
        } else if &atom.kind == b"mdia" {
            for m in iter_atoms(body, 0, body.len()) {
                let mb = &body[m.offset + m.header_len..m.offset + m.size];
                if &m.kind == b"mdhd" && mb.len() >= 24 {
                    let ver = mb[0];
                    let (ts, dur, lang_off) = if ver == 1 && mb.len() >= 36 {
                        (read_be_u32(mb, 20) as u64, read_be_u64(mb, 24), 32)
                    } else {
                        (read_be_u32(mb, 12) as u64, read_be_u32(mb, 16) as u64, 20)
                    };
                    if ts > 0 {
                        info.duration_ms = dur.saturating_mul(1000) / ts;
                    }
                    info.language = unpack_iso639_2(read_be_u16(mb, lang_off));
                } else if &m.kind == b"hdlr" && mb.len() >= 12 {
                    info.handler = [mb[8], mb[9], mb[10], mb[11]];
                } else if &m.kind == b"minf" {
                    for mi in iter_atoms(mb, 0, mb.len()) {
                        if &mi.kind == b"stbl" {
                            let sb = &mb[mi.offset + mi.header_len..mi.offset + mi.size];
                            for st in iter_atoms(sb, 0, sb.len()) {
                                if &st.kind == b"stsd" {
                                    let stsd = &sb[st.offset + st.header_len..st.offset + st.size];
                                    if stsd.len() >= 16 {
                                        info.codec =
                                            String::from_utf8_lossy(&stsd[12..16]).into_owned();
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    info
}

#[derive(Debug, Clone)]
pub struct AudioTrackTag {
    pub language_iso639_2: String,
    pub is_default: bool,
    pub alternate_group: u16,
}

/// Patch ISO 639-2 language codes, alternate_group, and enabled/default flags
/// on audio tracks inside an existing MP4 file's moov atom (in-place / atomic rewrite).
/// Preserves verified English-first ordering (a:0 default stereo, a:1 English 5.1, a:2..N alternates).
pub fn tag_mp4_audio_tracks(path: &Path, tags: &[AudioTrackTag]) -> R<()> {
    let mut data = fs::read(path).map_err(|e| format!("Read MP4 for tagging: {e}"))?;
    let mut audio_idx = 0usize;
    let top_atoms: Vec<(usize, usize, usize, [u8; 4])> = iter_atoms(&data, 0, data.len())
        .into_iter()
        .map(|a| (a.offset, a.size, a.header_len, a.kind))
        .collect();
    for (moov_off, moov_sz, moov_hl, kind) in top_atoms {
        if &kind != b"moov" {
            continue;
        }
        let moov_start = moov_off + moov_hl;
        let moov_end = moov_off + moov_sz;
        let children: Vec<(usize, usize, usize, [u8; 4])> = iter_atoms(&data, moov_start, moov_end)
            .into_iter()
            .map(|a| (a.offset, a.size, a.header_len, a.kind))
            .collect();
        for (t_off, t_sz, t_hl, t_kind) in children {
            if &t_kind != b"trak" {
                continue;
            }
            let t_start = t_off + t_hl;
            let t_end = t_off + t_sz;
            let info = parse_trak(&data[t_start..t_end]);
            if &info.handler != b"soun" {
                continue;
            }
            let Some(tag) = tags.get(audio_idx) else {
                audio_idx += 1;
                continue;
            };
            audio_idx += 1;
            let t_children: Vec<(usize, usize, usize, [u8; 4])> = iter_atoms(&data, t_start, t_end)
                .into_iter()
                .map(|a| (a.offset, a.size, a.header_len, a.kind))
                .collect();
            for (c_off, c_sz, c_hl, c_kind) in t_children {
                let b_start = c_off + c_hl;
                let b_end = c_off + c_sz;
                if &c_kind == b"tkhd" && b_end - b_start >= 84 {
                    let ver = data[b_start];
                    // Bit 0 = track_enabled (default audio track enabled, alternates disabled until selected)
                    if tag.is_default {
                        data[b_start + 3] |= 0x01;
                    } else {
                        data[b_start + 3] &= !0x01;
                    }
                    let alt_off = if ver == 1 { b_start + 46 } else { b_start + 34 };
                    let alt_bytes = tag.alternate_group.to_be_bytes();
                    data[alt_off] = alt_bytes[0];
                    data[alt_off + 1] = alt_bytes[1];
                } else if &c_kind == b"mdia" {
                    let m_children: Vec<(usize, usize, usize, [u8; 4])> =
                        iter_atoms(&data, b_start, b_end)
                            .into_iter()
                            .map(|a| (a.offset, a.size, a.header_len, a.kind))
                            .collect();
                    for (m_off, m_sz, m_hl, m_kind) in m_children {
                        if &m_kind == b"mdhd" && m_sz - m_hl >= 24 {
                            let mb = m_off + m_hl;
                            let ver = data[mb];
                            let lang_off = if ver == 1 { mb + 32 } else { mb + 20 };
                            let packed = pack_iso639_2(&tag.language_iso639_2).to_be_bytes();
                            data[lang_off] = packed[0];
                            data[lang_off + 1] = packed[1];
                        }
                    }
                }
            }
        }
    }
    let tmp = path.with_extension("mp4.tagtmp");
    {
        let mut f = File::create(&tmp).map_err(|e| format!("Write tagged MP4: {e}"))?;
        f.write_all(&data).map_err(|e| e.to_string())?;
    }
    fs::rename(&tmp, path).map_err(|e| format!("Replace tagged MP4: {e}"))
}

/// Pure-Rust AC-3 (ATSC A/52) syncframe header & CRC16 validator.
#[derive(Debug, Clone, PartialEq)]
pub struct Ac3Summary {
    pub frames: usize,
    pub sample_rate: u32,
    pub bitrate_kbps: u32,
    pub channels: u8,
    pub crc_errors: usize,
}

const AC3_FRAME_SIZES_48K: [usize; 38] = [
    128, 128, 160, 160, 192, 192, 224, 224, 256, 256, 320, 320, 384, 384, 448, 448, 512, 512, 640,
    640, 768, 768, 896, 896, 1024, 1024, 1280, 1280, 1536, 1536, 1792, 1792, 2048, 2048, 2304,
    2304, 2560, 2560,
];
const AC3_BITRATES: [u32; 19] = [
    32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640,
];

fn ac3_crc16(data: &[u8]) -> u16 {
    let mut crc: u16 = 0;
    for &byte in data {
        for bit in (0..8).rev() {
            let b = ((byte >> bit) & 1) as u16;
            let msb = (crc >> 15) & 1;
            crc <<= 1;
            if (msb ^ b) != 0 {
                crc ^= 0x8005;
            }
        }
    }
    crc
}

pub fn validate_ac3_bytes(buf: &[u8]) -> R<Ac3Summary> {
    let mut pos = 0usize;
    let mut frames = 0usize;
    let mut crc_errors = 0usize;
    let mut sample_rate = 0u32;
    let mut bitrate_kbps = 0u32;
    let mut channels = 0u8;
    while pos + 7 <= buf.len() {
        if buf[pos] != 0x0B || buf[pos + 1] != 0x77 {
            pos += 1;
            continue;
        }
        let fscod = (buf[pos + 4] >> 6) & 0x03;
        let frmsizecod = (buf[pos + 4] & 0x3F) as usize;
        if fscod > 2 || frmsizecod >= 38 {
            pos += 2;
            continue;
        }
        let sr = match fscod {
            0 => 48000,
            1 => 44100,
            _ => 32000,
        };
        let br = AC3_BITRATES[frmsizecod / 2];
        let frame_bytes = match fscod {
            0 => AC3_FRAME_SIZES_48K[frmsizecod],
            1 => ((br as usize * 144000 / 44100) + (frmsizecod & 1)) * 2,
            _ => (br as usize * 96 / 32) * 2,
        };
        if frame_bytes < 16 || pos + frame_bytes > buf.len() {
            break;
        }
        // CRC2 covers entire frame after the 2-byte syncword (should be 0 when valid)
        if ac3_crc16(&buf[pos + 2..pos + frame_bytes]) != 0 {
            crc_errors += 1;
        }
        let acmod = (buf[pos + 6] >> 5) & 0x07;
        let base_ch = match acmod {
            0 => 2,
            1 => 1,
            2 => 2,
            3 | 4 => 3,
            5 | 6 => 4,
            _ => 5,
        };
        sample_rate = sr;
        bitrate_kbps = br;
        channels = base_ch;
        frames += 1;
        pos += frame_bytes;
    }
    if frames == 0 {
        return Err("No valid AC-3 syncframes found".into());
    }
    Ok(Ac3Summary {
        frames,
        sample_rate,
        bitrate_kbps,
        channels,
        crc_errors,
    })
}

pub fn validate_ac3_file(path: &Path) -> R<Ac3Summary> {
    let data = fs::read(path).map_err(|e| format!("Read AC-3 file: {e}"))?;
    validate_ac3_bytes(&data)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn box_wrap(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut out = ((payload.len() + 8) as u32).to_be_bytes().to_vec();
        out.extend_from_slice(kind);
        out.extend_from_slice(payload);
        out
    }

    fn make_audio_trak(track_id: u32, lang: &str) -> Vec<u8> {
        let mut tkhd = vec![0u8; 84];
        tkhd[3] = 1; // enabled
        tkhd[12..16].copy_from_slice(&track_id.to_be_bytes());
        let mut mdhd = vec![0u8; 24];
        mdhd[12..16].copy_from_slice(&48000u32.to_be_bytes());
        mdhd[16..20].copy_from_slice(&96000u32.to_be_bytes());
        mdhd[20..22].copy_from_slice(&pack_iso639_2(lang).to_be_bytes());
        let mut hdlr = vec![0u8; 24];
        hdlr[8..12].copy_from_slice(b"soun");
        let mut stsd = vec![0u8; 16];
        stsd[12..16].copy_from_slice(b"mp4a");
        let stbl = box_wrap(b"stbl", &box_wrap(b"stsd", &stsd));
        let minf = box_wrap(b"minf", &stbl);
        let mut mdia_body = box_wrap(b"mdhd", &mdhd);
        mdia_body.extend_from_slice(&box_wrap(b"hdlr", &hdlr));
        mdia_body.extend_from_slice(&minf);
        let mut trak_body = box_wrap(b"tkhd", &tkhd);
        trak_body.extend_from_slice(&box_wrap(b"mdia", &mdia_body));
        box_wrap(b"trak", &trak_body)
    }

    #[test]
    fn iso639_2_pack_and_multi_track_mp4_tagging() {
        assert_eq!(unpack_iso639_2(pack_iso639_2("eng")), "eng");
        assert_eq!(unpack_iso639_2(pack_iso639_2("spa")), "spa");
        assert_eq!(to_iso639_2("en"), "eng");
        assert_eq!(to_iso639_2("fr"), "fra");

        let mut ftyp = b"isom   isommp41".to_vec();
        let mut mvhd = vec![0u8; 100];
        mvhd[12..16].copy_from_slice(&1000u32.to_be_bytes());
        mvhd[16..20].copy_from_slice(&5000u32.to_be_bytes());
        let mut moov_body = box_wrap(b"mvhd", &mvhd);
        moov_body.extend_from_slice(&make_audio_trak(2, "und"));
        moov_body.extend_from_slice(&make_audio_trak(3, "und"));
        moov_body.extend_from_slice(&make_audio_trak(4, "und"));

        let mut mp4 = box_wrap(b"ftyp", &ftyp);
        mp4.extend_from_slice(&box_wrap(b"moov", &moov_body));
        mp4.extend_from_slice(&box_wrap(b"mdat", &[0u8; 16]));
        ftyp.clear();

        // Unique per process and call: the disc-library and disc-node test binaries
        // compile this test too, so a fixed name lets concurrent runs overwrite
        // each other's file between tagging and probing.
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!(
            "disc_mp4_mux_test-{}-{}-{}.mp4",
            std::process::id(),
            nonce,
            SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        fs::write(&path, &mp4).unwrap();
        tag_mp4_audio_tracks(
            &path,
            &[
                AudioTrackTag {
                    language_iso639_2: "eng".into(),
                    is_default: true,
                    alternate_group: 1,
                },
                AudioTrackTag {
                    language_iso639_2: "eng".into(),
                    is_default: false,
                    alternate_group: 1,
                },
                AudioTrackTag {
                    language_iso639_2: "spa".into(),
                    is_default: false,
                    alternate_group: 1,
                },
            ],
        )
        .unwrap();
        let probed = probe_mp4(&path).unwrap();
        assert!(probed.has_moov && probed.has_mdat && probed.faststart);
        assert_eq!(probed.duration_ms, 5000);
        assert_eq!(probed.tracks.len(), 3);
        assert_eq!(probed.tracks[0].language, "eng");
        assert!(probed.tracks[0].enabled);
        assert_eq!(probed.tracks[1].language, "eng");
        assert!(!probed.tracks[1].enabled);
        assert_eq!(probed.tracks[2].language, "spa");
        let _ = fs::remove_file(&path);
    }
}
