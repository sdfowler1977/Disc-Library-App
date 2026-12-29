//! Pure-Rust DVD Subpicture (VobSub / SPU) catalog parsing and MPEG-2 PS
//! extraction for lossless selectable MP4 (`subp` / `mp4s`) subtitle tracks.
//!
//! Reads the VTS subpicture attribute table, PGC subpicture stream control
//! mapping, and PGC 16-color YUV CLUT palette directly from `VTS_xx_0.IFO`,
//! extracts complete reassembled SPU packets (`0x20..=0x3F`) with exact PTS
//! and display-stop (`STP_DSP`) durations from `feature.mpg`, and orders tracks
//! by the user's `disc.preferred_languages` setting (default `"eng"`).

use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::Path;

pub(crate) type R<T> = Result<T, String>;

/// Default high-contrast YUV CLUT palette (white text, black outline, gray AA)
/// used only if a disc's PGC CLUT is completely zeroed.
pub(crate) const FALLBACK_CLUT_YUV: [u8; 64] = [
    0x00, 0x10, 0x80, 0x80, // 0: black
    0x00, 0xEB, 0x80, 0x80, // 1: white
    0x00, 0x80, 0x80, 0x80, // 2: mid gray
    0x00, 0xC0, 0x80, 0x80, // 3: light gray
    0x00, 0xEB, 0x80, 0x80, // 4: white
    0x00, 0x10, 0x80, 0x80, // 5: black
    0x00, 0x80, 0x80, 0x80, // 6: gray
    0x00, 0xD2, 0x92, 0x10, // 7: yellow
    0x00, 0x10, 0x80, 0x80, 0x00, 0xEB, 0x80, 0x80, 0x00, 0x80, 0x80, 0x80, 0x00, 0xC0, 0x80, 0x80,
    0x00, 0x10, 0x80, 0x80, 0x00, 0xEB, 0x80, 0x80, 0x00, 0x80, 0x80, 0x80, 0x00, 0xC0, 0x80, 0x80,
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct IfoSubtitleTrack {
    pub index: usize,
    pub substream_id: u8,
    pub language: [u8; 3],
    pub label: String,
    pub forced: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct IfoSubtitleCatalog {
    pub tracks: Vec<IfoSubtitleTrack>,
    pub palette_yuv: [u8; 64],
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TimedSubtitleSample {
    pub pts_ms: u64,
    pub duration_ms: u64,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone)]
pub(crate) struct ExtractedSubtitleTrack {
    pub substream_id: u8,
    pub language: [u8; 3],
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub palette_yuv: [u8; 64],
    pub default_enabled: bool,
    pub samples: Vec<TimedSubtitleSample>,
}

fn be16(b: &[u8], o: usize) -> Option<u16> {
    Some(u16::from_be_bytes([*b.get(o)?, *b.get(o + 1)?]))
}

fn be32(b: &[u8], o: usize) -> Option<u32> {
    Some(u32::from_be_bytes([
        *b.get(o)?,
        *b.get(o + 1)?,
        *b.get(o + 2)?,
        *b.get(o + 3)?,
    ]))
}

pub(crate) fn lang2_to_iso639_2(b: [u8; 2]) -> [u8; 3] {
    let lo = [b[0].to_ascii_lowercase(), b[1].to_ascii_lowercase()];
    match &lo {
        b"en" => *b"eng",
        b"es" => *b"spa",
        b"fr" => *b"fra",
        b"de" => *b"deu",
        b"it" => *b"ita",
        b"pt" => *b"por",
        b"ja" => *b"jpn",
        b"zh" => *b"zho",
        b"ko" => *b"kor",
        b"ru" => *b"rus",
        b"nl" => *b"nld",
        b"pl" => *b"pol",
        b"sv" => *b"swe",
        b"no" | b"nb" | b"nn" => *b"nor",
        b"da" => *b"dan",
        b"fi" => *b"fin",
        b"cs" => *b"ces",
        b"hu" => *b"hun",
        b"el" => *b"ell",
        b"he" | b"iw" => *b"heb",
        b"ar" => *b"ara",
        b"hi" => *b"hin",
        b"th" => *b"tha",
        b"vi" => *b"vie",
        b"tr" => *b"tur",
        _ => *b"und",
    }
}

pub(crate) fn iso639_2_label(code: [u8; 3], code_ext: u8) -> String {
    let base = match &code {
        b"eng" => "English",
        b"spa" => "Spanish",
        b"fra" => "French",
        b"deu" => "German",
        b"ita" => "Italian",
        b"por" => "Portuguese",
        b"jpn" => "Japanese",
        b"zho" => "Chinese",
        b"kor" => "Korean",
        b"rus" => "Russian",
        b"nld" => "Dutch",
        b"pol" => "Polish",
        b"swe" => "Swedish",
        b"nor" => "Norwegian",
        b"dan" => "Danish",
        b"fin" => "Finnish",
        b"ces" => "Czech",
        b"hun" => "Hungarian",
        b"ell" => "Greek",
        b"heb" => "Hebrew",
        b"ara" => "Arabic",
        b"hin" => "Hindi",
        b"tha" => "Thai",
        b"vie" => "Vietnamese",
        b"tur" => "Turkish",
        _ => "Subtitles",
    };
    match code_ext {
        5..=7 => format!("{base} (CC)"),
        9 => format!("{base} (Forced)"),
        13..=15 => format!("{base} (Commentary)"),
        _ => base.to_string(),
    }
}

/// Normalize a 2-letter or 3-letter language tag into ISO-639-2 `[u8; 3]`.
pub(crate) fn normalize_iso639_2(tag: &str) -> Option<[u8; 3]> {
    let clean = tag.trim().to_ascii_lowercase();
    let bytes = clean.as_bytes();
    if bytes.len() == 2 && bytes.iter().all(|b| b.is_ascii_alphabetic()) {
        return Some(lang2_to_iso639_2([bytes[0], bytes[1]]));
    }
    if bytes.len() == 3 && bytes.iter().all(|b| b.is_ascii_alphabetic()) {
        let code = [bytes[0], bytes[1], bytes[2]];
        return Some(match &code {
            b"fre" => *b"fra",
            b"ger" => *b"deu",
            b"dut" => *b"nld",
            b"chi" => *b"zho",
            b"cze" => *b"ces",
            b"gre" => *b"ell",
            _ => code,
        });
    }
    None
}

/// Parse VTS subpicture attributes, PGC stream control mapping, and 16-color
/// YUV CLUT palette from `VTS_xx_0.IFO`.
pub(crate) fn parse_vts_subtitles(
    ifo: &[u8],
    pgc_num: usize,
    wide: bool,
    pal: bool,
) -> IfoSubtitleCatalog {
    let height = if pal { 576 } else { 480 };
    let mut catalog = IfoSubtitleCatalog {
        tracks: Vec::new(),
        palette_yuv: FALLBACK_CLUT_YUV,
        width: 720,
        height,
    };
    let n_sub = be16(ifo, 0x254).unwrap_or(0).min(32) as usize;
    if n_sub == 0 {
        return catalog;
    }

    // Locate PGC header for stream control table (0x1C..0x9C) & CLUT (0xA4..0xE4).
    let pgc_off = (|| -> Option<usize> {
        let pgci_sector = be32(ifo, 0xCC)? as usize;
        let pgci_off = pgci_sector.checked_mul(2048)?;
        let pgc_count = be16(ifo, pgci_off)? as usize;
        if pgc_num == 0 || pgc_num > pgc_count {
            return None;
        }
        let entry_off = pgci_off + 8 + (pgc_num - 1) * 8;
        let rel = be32(ifo, entry_off + 4)? as usize;
        let off = pgci_off + rel;
        (off + 0xEC <= ifo.len()).then_some(off)
    })();

    if let Some(off) = pgc_off {
        let clut = &ifo[off + 0xA4..off + 0xE4];
        if clut.iter().any(|&b| b != 0) {
            catalog.palette_yuv.copy_from_slice(clut);
        }
    }

    let mut seen_substreams: Vec<u8> = Vec::new();
    for i in 0..n_sub {
        let attr_off = 0x256 + i * 6;
        if attr_off + 6 > ifo.len() {
            break;
        }
        let lang_code = lang2_to_iso639_2([ifo[attr_off + 2], ifo[attr_off + 3]]);
        let code_ext = ifo[attr_off + 5];
        let substream_id = if let Some(off) = pgc_off {
            let ctl = be32(ifo, off + 0x1C + i * 4).unwrap_or(0);
            if ctl & 0x8000_0000 == 0 {
                continue;
            }
            let stream_num = if wide {
                ((ctl >> 16) & 0x1F) as u8
            } else {
                ((ctl >> 24) & 0x1F) as u8
            };
            0x20 + stream_num
        } else {
            0x20 + (i as u8)
        };
        if seen_substreams.contains(&substream_id) {
            continue;
        }
        seen_substreams.push(substream_id);
        catalog.tracks.push(IfoSubtitleTrack {
            index: i,
            substream_id,
            language: lang_code,
            label: iso639_2_label(lang_code, code_ext),
            forced: code_ext == 9,
        });
    }
    catalog
}

/// Attach parsed VTS subtitle metadata and CLUT palette onto `selection.json`
/// so `planner::verify` and `chapter_rescue` retain them even after the disc
/// is ejected.
pub(crate) fn save_catalog_on_selection(root: &Path, idx: &mut Value) {
    let set = idx["set"].as_u64().unwrap_or(1) as u8;
    let pgc_num = idx["pgc"].as_u64().unwrap_or(1) as usize;
    let wide = idx["wide"] == true;
    let pal = idx["pal"] == true;
    let ifo_path = root.join(format!("VIDEO_TS/VTS_{set:02}_0.IFO"));
    let Ok(ifo) = fs::read(&ifo_path) else {
        return;
    };
    let catalog = parse_vts_subtitles(&ifo, pgc_num, wide, pal);
    if catalog.tracks.is_empty() {
        return;
    }
    let tracks_json: Vec<Value> = catalog
        .tracks
        .iter()
        .map(|t| {
            json!({
                "index": t.index,
                "substream_id": t.substream_id,
                "lang": std::str::from_utf8(&t.language).unwrap_or("und"),
                "label": t.label,
                "forced": t.forced,
            })
        })
        .collect();
    let mut clut_hex = String::with_capacity(128);
    for b in &catalog.palette_yuv {
        clut_hex.push_str(&format!("{b:02x}"));
    }
    idx["subtitles"] = Value::Array(tracks_json);
    idx["subtitle_clut_hex"] = json!(clut_hex);
    idx["subtitle_width"] = json!(catalog.width);
    idx["subtitle_height"] = json!(catalog.height);
}

/// Restore `IfoSubtitleCatalog` from `selection.json`.
pub(crate) fn load_catalog_from_selection(idx: &Value) -> Option<IfoSubtitleCatalog> {
    let arr = idx["subtitles"].as_array()?;
    if arr.is_empty() {
        return None;
    }
    let mut palette_yuv = FALLBACK_CLUT_YUV;
    if let Some(hex) = idx["subtitle_clut_hex"].as_str().filter(|s| s.len() == 128) {
        let mut parsed = [0u8; 64];
        let mut ok = true;
        for i in 0..64 {
            match u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16) {
                Ok(v) => parsed[i] = v,
                Err(_) => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            palette_yuv = parsed;
        }
    }
    let mut tracks = Vec::new();
    for item in arr {
        let sub_id = item["substream_id"].as_u64()? as u8;
        let lang_str = item["lang"].as_str().unwrap_or("und");
        let language = normalize_iso639_2(lang_str).unwrap_or(*b"und");
        let label = item["label"]
            .as_str()
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| iso639_2_label(language, 0));
        tracks.push(IfoSubtitleTrack {
            index: item["index"].as_u64().unwrap_or(tracks.len() as u64) as usize,
            substream_id: sub_id,
            language,
            label,
            forced: item["forced"] == true,
        });
    }
    if tracks.is_empty() {
        return None;
    }
    let pal = idx["pal"] == true;
    Some(IfoSubtitleCatalog {
        tracks,
        palette_yuv,
        width: idx["subtitle_width"].as_u64().unwrap_or(720) as u32,
        height: idx["subtitle_height"]
            .as_u64()
            .unwrap_or(if pal { 576 } else { 480 }) as u32,
    })
}

/// Parse display start delay and duration (in milliseconds) from a complete
/// DVD SPU packet's display control sequence table (DCSQT).
pub(crate) fn parse_spu_timing_ms(spu: &[u8]) -> (u64, u64) {
    if spu.len() < 8 {
        return (0, 4000);
    }
    let ctrl_start = u16::from_be_bytes([spu[2], spu[3]]) as usize;
    if ctrl_start < 4 || ctrl_start + 4 > spu.len() {
        return (0, 4000);
    }
    let mut pos = ctrl_start;
    let mut start_ticks: Option<u64> = None;
    let mut stop_ticks: Option<u64> = None;
    for _ in 0..32 {
        if pos + 4 > spu.len() {
            break;
        }
        let date = u16::from_be_bytes([spu[pos], spu[pos + 1]]) as u64;
        let next = u16::from_be_bytes([spu[pos + 2], spu[pos + 3]]) as usize;
        let mut cmd_pos = pos + 4;
        while cmd_pos < spu.len() {
            let cmd = spu[cmd_pos];
            cmd_pos += 1;
            match cmd {
                0x00 | 0x01 => {
                    // FSTA_DSP / STA_DSP: display start
                    start_ticks.get_or_insert(date);
                }
                0x02 => {
                    // STP_DSP: display stop
                    stop_ticks = Some(date);
                }
                0x03 | 0x04 => cmd_pos += 2, // SET_COLOR / SET_CONTR
                0x05 => cmd_pos += 6,        // SET_DAREA
                0x06 => cmd_pos += 4,        // SET_DSPXA
                0x07 => {
                    // CHG_COLCON: variable length
                    if cmd_pos + 2 > spu.len() {
                        break;
                    }
                    let ext_len = u16::from_be_bytes([spu[cmd_pos], spu[cmd_pos + 1]]) as usize;
                    cmd_pos += ext_len.max(2);
                }
                0xFF => break, // CMD_END
                _ => break,
            }
        }
        if next <= pos || next >= spu.len() {
            break;
        }
        pos = next;
    }
    // Each DVD SPU date tick is 1024 / 90_000 seconds (~11.378 ms).
    let to_ms = |ticks: u64| (ticks * 1024 + 45) / 90;
    let start_ms = to_ms(start_ticks.unwrap_or(0));
    let dur_ms = match stop_ticks {
        Some(stop) if stop > start_ticks.unwrap_or(0) => {
            to_ms(stop - start_ticks.unwrap_or(0)).clamp(200, 30_000)
        }
        _ => 4000,
    };
    (start_ms, dur_ms)
}

fn decode_pes_pts_90k(pes: &[u8]) -> Option<u64> {
    if pes.len() < 14 {
        return None;
    }
    let flags = pes[7];
    if (flags & 0x80) == 0 {
        return None;
    }
    let b = &pes[9..14];
    Some(
        ((u64::from(b[0] >> 1) & 0x07) << 30)
            | (u64::from(b[1]) << 22)
            | ((u64::from(b[2] >> 1) & 0x7F) << 15)
            | (u64::from(b[3]) << 7)
            | (u64::from(b[4] >> 1) & 0x7F),
    )
}

/// Extract all timed DVD VobSub subtitle tracks (`0x20..=0x3F`) from a staged
/// MPEG-2 Program Stream (`feature.mpg`) in a single fast streaming pass.
///
/// Tracks are sorted by the user's `preferred_langs` (default `["en"]`). If
/// `primary_audio_lang` differs from the top preferred language (e.g. Spanish
/// main audio on *Pan's Labyrinth* when default language is English), the
/// matching preferred-language subtitle track is marked `default_enabled = true`
/// so players enable/offer it first; otherwise all subtitle tracks default off
/// while remaining selectable in the player's Subtitles menu.
pub(crate) fn extract_subtitles_from_mpg(
    mpg_path: &Path,
    catalog: &IfoSubtitleCatalog,
    preferred_langs: &[String],
    primary_audio_lang: [u8; 3],
) -> R<Vec<ExtractedSubtitleTrack>> {
    if catalog.tracks.is_empty() || !mpg_path.is_file() {
        return Ok(Vec::new());
    }
    let file = File::open(mpg_path)
        .map_err(|e| format!("Cannot open {} for subtitles: {e}", mpg_path.display()))?;
    let mut reader = BufReader::with_capacity(4 * 1024 * 1024, file);
    let mut sector = [0u8; 2048];

    let mut origin_pts: Option<u64> = None;
    // Per-substream reassembly buffer: (initial_pts_90k, expected_spu_len, bytes)
    let mut assembling: BTreeMap<u8, (u64, usize, Vec<u8>)> = BTreeMap::new();
    let mut raw_samples: BTreeMap<u8, Vec<(u64, Vec<u8>)>> = BTreeMap::new();

    loop {
        match reader.read_exact(&mut sector) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(format!("Subtitle scan failed: {e}")),
        }
        if sector[0..4] != [0x00, 0x00, 0x01, 0xBA] {
            continue;
        }
        let mut pos = 14 + (sector[13] & 0x07) as usize;
        if pos + 6 <= sector.len() && sector[pos..pos + 4] == [0x00, 0x00, 0x01, 0xBB] {
            pos += 6 + u16::from_be_bytes([sector[pos + 4], sector[pos + 5]]) as usize;
        }
        while pos + 9 <= sector.len() && sector[pos..pos + 3] == [0x00, 0x00, 0x01] {
            let sid = sector[pos + 3];
            let pes_len = u16::from_be_bytes([sector[pos + 4], sector[pos + 5]]) as usize;
            let pes_end = if pes_len == 0 {
                sector.len()
            } else {
                (pos + 6 + pes_len).min(sector.len())
            };
            let pes = &sector[pos..pes_end];
            if origin_pts.is_none() && (sid == 0xE0 || sid == 0xBD) {
                if let Some(pts) = decode_pes_pts_90k(pes) {
                    origin_pts = Some(pts);
                }
            }
            if sid == 0xBD && pes.len() >= 10 {
                let hdr_len = pes[8] as usize;
                let sub_off = 9 + hdr_len;
                if sub_off < pes.len() {
                    let sub_id = pes[sub_off];
                    if (0x20..=0x3F).contains(&sub_id)
                        && catalog.tracks.iter().any(|t| t.substream_id == sub_id)
                    {
                        let payload = &pes[sub_off + 1..];
                        let pts = decode_pes_pts_90k(pes);
                        if !payload.is_empty() {
                            if let Some(p) = pts {
                                // Start of a new SPU packet (flush stale incomplete buffer if any).
                                if payload.len() >= 4 {
                                    let spu_size =
                                        u16::from_be_bytes([payload[0], payload[1]]) as usize;
                                    let ctrl_off =
                                        u16::from_be_bytes([payload[2], payload[3]]) as usize;
                                    if spu_size >= 8 && spu_size <= 65_535 && ctrl_off < spu_size {
                                        let mut buf = Vec::with_capacity(spu_size);
                                        let take = payload.len().min(spu_size);
                                        buf.extend_from_slice(&payload[..take]);
                                        if buf.len() >= spu_size {
                                            raw_samples.entry(sub_id).or_default().push((p, buf));
                                            assembling.remove(&sub_id);
                                        } else {
                                            assembling.insert(sub_id, (p, spu_size, buf));
                                        }
                                    }
                                }
                            } else if let Some((p, spu_size, mut buf)) = assembling.remove(&sub_id)
                            {
                                let need = spu_size.saturating_sub(buf.len());
                                let take = payload.len().min(need);
                                buf.extend_from_slice(&payload[..take]);
                                if buf.len() >= spu_size {
                                    raw_samples.entry(sub_id).or_default().push((p, buf));
                                } else {
                                    assembling.insert(sub_id, (p, spu_size, buf));
                                }
                            }
                        }
                    }
                }
            }
            if pes_end <= pos {
                break;
            }
            pos = pes_end;
        }
    }

    let base_pts = origin_pts.unwrap_or(0);
    let pref_codes: Vec<[u8; 3]> = preferred_langs
        .iter()
        .filter_map(|s| normalize_iso639_2(s))
        .collect();
    let top_pref = pref_codes.first().copied().unwrap_or(*b"eng");
    let foreign_audio = primary_audio_lang != top_pref && primary_audio_lang != *b"und";

    let mut tracks: Vec<ExtractedSubtitleTrack> = Vec::new();
    for meta in &catalog.tracks {
        let Some(entries) = raw_samples.remove(&meta.substream_id) else {
            continue;
        };
        if entries.is_empty() {
            continue;
        }
        let mut timed: Vec<TimedSubtitleSample> = Vec::with_capacity(entries.len());
        for (pts_90k, spu) in entries {
            let rel_ms = pts_90k.saturating_sub(base_pts) / 90;
            let (start_delay, dur_ms) = parse_spu_timing_ms(&spu);
            timed.push(TimedSubtitleSample {
                pts_ms: rel_ms.saturating_add(start_delay),
                duration_ms: dur_ms,
                data: spu,
            });
        }
        timed.sort_by_key(|s| s.pts_ms);
        // Clamp any overlapping cue durations so MP4 stts stays strictly monotonic.
        for i in 0..timed.len().saturating_sub(1) {
            let gap = timed[i + 1].pts_ms.saturating_sub(timed[i].pts_ms);
            if gap > 0 && timed[i].duration_ms > gap {
                timed[i].duration_ms = gap;
            }
        }
        tracks.push(ExtractedSubtitleTrack {
            substream_id: meta.substream_id,
            language: meta.language,
            name: meta.label.clone(),
            width: catalog.width,
            height: catalog.height,
            palette_yuv: catalog.palette_yuv,
            default_enabled: false,
            samples: timed,
        });
    }

    // Order by user's preferred language priority (default English first).
    tracks.sort_by_key(|t| {
        let rank = pref_codes
            .iter()
            .position(|&c| c == t.language)
            .unwrap_or(pref_codes.len() + 1);
        let is_commentary = t.name.contains("Commentary");
        (rank, is_commentary, t.substream_id)
    });

    // When primary audio isn't in the user's preferred language (e.g. Pan's
    // Labyrinth Spanish audio with English preferred), enable the first
    // preferred-language main subtitle track by default so it's ready right away.
    if foreign_audio {
        if let Some(first_pref) = tracks
            .iter_mut()
            .find(|t| t.language == top_pref && !t.name.contains("Commentary"))
        {
            first_pref.default_enabled = true;
        }
    }
    Ok(tracks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_pipeline::{
        h264::{H264EncoderConfig, RealH264Encoder},
        mp4::{self, Mp4Writer, SubtitleTrackSpec},
        MediaTags,
    };

    #[test]
    fn parse_spu_timing_extracts_start_and_stop_durations() {
        // Minimal valid SPU packet with 2 DCSQ blocks: STA_DSP at t=0, STP_DSP at t=264 (~3004 ms).
        let mut spu = vec![0u8; 24];
        spu[0..2].copy_from_slice(&(24u16).to_be_bytes());
        spu[2..4].copy_from_slice(&(4u16).to_be_bytes());
        // DCSQ 0 at offset 4: date=0, next=10, cmd=STA_DSP(0x01), CMD_END(0xFF)
        spu[4..6].copy_from_slice(&0u16.to_be_bytes());
        spu[6..8].copy_from_slice(&10u16.to_be_bytes());
        spu[8] = 0x01;
        spu[9] = 0xFF;
        // DCSQ 1 at offset 10: date=264, next=10, cmd=STP_DSP(0x02), CMD_END(0xFF)
        spu[10..12].copy_from_slice(&264u16.to_be_bytes());
        spu[12..14].copy_from_slice(&10u16.to_be_bytes());
        spu[14] = 0x02;
        spu[15] = 0xFF;

        let (start_ms, dur_ms) = parse_spu_timing_ms(&spu);
        assert_eq!(start_ms, 0);
        assert!(dur_ms.abs_diff(3004) <= 5, "unexpected duration {dur_ms}ms");
    }

    #[test]
    fn vobsub_mp4s_subtitle_tracks_roundtrip_and_auto_enable_on_foreign_audio() {
        let dir = crate::media_pipeline::scratch_dir("dvd-subtitles", "mp4s");
        let mpg = dir.join("feature.mpg");
        let out = dir.join("movie.mp4");

        // Build a synthetic MPEG-2 PS with video PTS=90000 (1s) and two subtitle streams:
        // 0x20 (English) at t=2s (rel 1s) and 0x21 (Spanish) at t=3s (rel 2s).
        let make_pack_with_pts =
            |sid: u8, pts_90k: u64, sub_id: Option<u8>, payload: &[u8]| -> [u8; 2048] {
                let mut p = [0u8; 2048];
                p[0..4].copy_from_slice(&[0x00, 0x00, 0x01, 0xBA]);
                p[13] = 0; // stuffing = 0
                let pos = 14;
                p[pos..pos + 3].copy_from_slice(&[0x00, 0x00, 0x01]);
                p[pos + 3] = sid;
                let extra = usize::from(sub_id.is_some());
                let pes_len = (3 + 5 + extra + payload.len()) as u16;
                p[pos + 4..pos + 6].copy_from_slice(&pes_len.to_be_bytes());
                p[pos + 6] = 0x80;
                p[pos + 7] = 0x80; // PTS present
                p[pos + 8] = 5;
                let pts_bytes = crate::subtitles_chapters::encode_pts(pts_90k);
                p[pos + 9..pos + 14].copy_from_slice(&pts_bytes);
                let mut off = pos + 14;
                if let Some(sub) = sub_id {
                    p[off] = sub;
                    off += 1;
                }
                p[off..off + payload.len()].copy_from_slice(payload);
                p
            };

        let mut spu = vec![0u8; 20];
        spu[0..2].copy_from_slice(&(20u16).to_be_bytes());
        spu[2..4].copy_from_slice(&(4u16).to_be_bytes());
        spu[4..6].copy_from_slice(&0u16.to_be_bytes());
        spu[6..8].copy_from_slice(&10u16.to_be_bytes());
        spu[8] = 0x01;
        spu[9] = 0xFF;
        spu[10..12].copy_from_slice(&176u16.to_be_bytes()); // ~2002 ms
        spu[12..14].copy_from_slice(&10u16.to_be_bytes());
        spu[14] = 0x02;
        spu[15] = 0xFF;

        let mut raw = Vec::new();
        raw.extend_from_slice(&make_pack_with_pts(0xE0, 90_000, None, &[0u8; 16]));
        raw.extend_from_slice(&make_pack_with_pts(0xBD, 180_000, Some(0x20), &spu));
        raw.extend_from_slice(&make_pack_with_pts(0xBD, 270_000, Some(0x21), &spu));
        fs::write(&mpg, &raw).unwrap();

        let catalog = IfoSubtitleCatalog {
            tracks: vec![
                IfoSubtitleTrack {
                    index: 0,
                    substream_id: 0x20,
                    language: *b"eng",
                    label: "English".into(),
                    forced: false,
                },
                IfoSubtitleTrack {
                    index: 1,
                    substream_id: 0x21,
                    language: *b"spa",
                    label: "Spanish".into(),
                    forced: false,
                },
            ],
            palette_yuv: FALLBACK_CLUT_YUV,
            width: 720,
            height: 480,
        };

        // Pan's Labyrinth scenario: Spanish primary audio, English preferred -> English sub first & enabled!
        let extracted = extract_subtitles_from_mpg(&mpg, &catalog, &["eng".to_string()], *b"spa")
            .expect("extract");
        assert_eq!(extracted.len(), 2);
        assert_eq!(extracted[0].language, *b"eng");
        assert!(extracted[0].default_enabled);
        assert_eq!(extracted[1].language, *b"spa");
        assert!(!extracted[1].default_enabled);
        assert_eq!(extracted[0].samples.len(), 1);
        assert_eq!(extracted[0].samples[0].pts_ms, 1000);

        // Mux video + both mp4s VobSub subtitle tracks into an MP4 and read back.
        let mut enc = RealH264Encoder::with_config(H264EncoderConfig::new(64, 64, 24, 500));
        let topo = crate::media_pipeline::active_topology(crate::overrides::accelerators_enabled());
        let mut writer = Mp4Writer::create(&out, 64, 64, 24, &MediaTags::default(), &[]).unwrap();
        writer.set_video_config(enc.avcc_record());
        let y = vec![64u8; 64 * 64];
        let u = vec![128u8; 32 * 32];
        let v = vec![128u8; 32 * 32];
        for i in 0..4u64 {
            let (s, _) = enc.encode_yuv420p(&topo, &y, &u, &v, i * 41_666, i == 0);
            writer
                .write_video_sample(&s.avcc_sample, s.keyframe)
                .unwrap();
        }
        for sub in &extracted {
            let idx = writer.add_subtitle(SubtitleTrackSpec {
                name: sub.name.clone(),
                language_iso639_2: sub.language,
                width: sub.width,
                height: sub.height,
                palette_yuv: sub.palette_yuv,
                enabled: sub.default_enabled,
            });
            for cue in &sub.samples {
                writer
                    .write_subtitle_sample(idx, cue.pts_ms, cue.duration_ms, &cue.data)
                    .unwrap();
            }
        }
        writer.finish().unwrap();

        let tracks = mp4::read_tracks(&out).expect("read_tracks");
        assert_eq!(tracks.len(), 3);
        assert!(tracks[0].is_video());
        assert!(tracks[1].is_subtitle());
        assert_eq!(tracks[1].codec, "mp4s");
        assert_eq!(tracks[1].language, *b"eng");
        assert!(tracks[1].enabled);
        assert_eq!(tracks[1].alternate_group, 2);
        assert!(tracks[2].is_subtitle());
        assert_eq!(tracks[2].language, *b"spa");
        assert!(!tracks[2].enabled);
        let _ = fs::remove_dir_all(&dir);
    }
}
