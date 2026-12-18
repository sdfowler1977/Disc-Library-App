//! Pure-Rust DVD / VIDEO_TS / ISO reader: IFO (PGC/cell/chapter/audio-track) parsing,
//! ISO9660/UDF directory inspection, and MPEG-2 Program Stream (PS/PES) demuxing.
//! Pure-Rust reader for unencrypted discs, VIDEO_TS folders, and ISOs.
//! Does NOT implement CSS/DRM circumvention; explicitly detects and reports CSS-scrambled sectors.
use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
};

pub type R<T> = Result<T, String>;

#[derive(Debug, Clone, PartialEq)]
pub struct IfoAudioTrack {
    pub index: usize,
    pub codec: String,    // "ac3", "mpeg", "lpcm", "dts"
    pub language: String, // ISO 639-1 2-letter code from IFO e.g. "en", "es", "fr"
    pub channels: u8,
    pub stream_id: u8,    // AC-3 substream 0x80..0x87, LPCM 0xA0..0xA7, MPEG 0xC0..0xC7
}

#[derive(Debug, Clone, PartialEq)]
pub struct IfoCell {
    pub vob_id: u16,
    pub cell_id: u8,
    pub first_sector: u32,
    pub last_sector: u32,
    pub duration_ms: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct IfoPgc {
    pub title_set: u8,
    pub pgc_number: usize,
    pub duration_ms: u64,
    pub cells: Vec<IfoCell>,
    pub audio_tracks: Vec<IfoAudioTrack>,
}

fn be16(b: &[u8], o: usize) -> R<u16> {
    if o + 2 > b.len() {
        return Err("Unexpected EOF in IFO".into());
    }
    Ok(u16::from_be_bytes([b[o], b[o + 1]]))
}

fn be32(b: &[u8], o: usize) -> R<u32> {
    if o + 4 > b.len() {
        return Err("Unexpected EOF in IFO".into());
    }
    Ok(u32::from_be_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]))
}

fn bcd(v: u8) -> u64 {
    ((v >> 4) as u64) * 10 + ((v & 0x0F) as u64)
}

/// Decode 4-byte DVD BCD playback time into milliseconds.
pub fn decode_dvd_time_ms(bytes: &[u8]) -> u64 {
    if bytes.len() < 4 {
        return 0;
    }
    let h = bcd(bytes[0]);
    let m = bcd(bytes[1]);
    let s = bcd(bytes[2]);
    let fps_code = (bytes[3] >> 6) & 0x03;
    let frames = bcd(bytes[3] & 0x3F);
    let fps = if fps_code == 1 { 25 } else { 30 };
    (h * 3600 + m * 60 + s) * 1000 + (frames * 1000 / fps)
}

fn resolved_to_ifo_track(r: crate::disc_optical::ifo::ResolvedAudioTrack) -> IfoAudioTrack {
    let codec = match r.track.coding {
        crate::disc_optical::ifo::AudioCoding::Ac3 => "ac3",
        crate::disc_optical::ifo::AudioCoding::Mpeg1
        | crate::disc_optical::ifo::AudioCoding::Mpeg2Ext => "mpeg",
        crate::disc_optical::ifo::AudioCoding::Lpcm => "lpcm",
        crate::disc_optical::ifo::AudioCoding::Dts => "dts",
        crate::disc_optical::ifo::AudioCoding::Unknown(_) => "other",
    }
    .to_string();
    IfoAudioTrack {
        index: r.track.index as usize,
        codec,
        language: r.track.language,
        channels: r.track.channels,
        stream_id: r.substream_id,
    }
}

/// Parse audio tracks from a VTS_xx_0.IFO buffer using the owned disc-optical IFO parser
/// and PGC 1 audio stream control table.
#[allow(dead_code)]
pub fn parse_vts_audio_tracks(ifo: &[u8]) -> R<Vec<IfoAudioTrack>> {
    let resolved = crate::disc_optical::ifo::parse_vts_audio_map(ifo)?;
    Ok(resolved.into_iter().map(resolved_to_ifo_track).collect())
}

/// Select the default audio track from a VTS_xx_0.IFO buffer (e.g. "en" for English main).
#[allow(dead_code)]
pub fn select_default_vts_audio(
    ifo: &[u8],
    preferred_lang: &str,
) -> R<Option<crate::disc_optical::ifo::ResolvedAudioTrack>> {
    let resolved = crate::disc_optical::ifo::parse_vts_audio_map(ifo)?;
    Ok(crate::disc_optical::ifo::select_default_audio_track(&resolved, preferred_lang).cloned())
}

/// Parse a PGC (1-based) from VTS_xx_0.IFO to obtain cell sector spans and audio tracks.
pub fn parse_vts_pgc(ifo: &[u8], title_set: u8, pgc_num: usize) -> R<IfoPgc> {
    let audio_tracks = crate::disc_optical::ifo::parse_vts_audio_map_for_pgc(ifo, pgc_num)?
        .into_iter()
        .map(resolved_to_ifo_track)
        .collect();
    let pgci_sector = be32(ifo, 0xCC)? as usize;
    let pgci_off = pgci_sector * 2048;
    if pgci_off + 8 > ifo.len() {
        return Err("VTS_PGCI out of bounds".into());
    }
    let pgc_count = be16(ifo, pgci_off)? as usize;
    if pgc_num == 0 || pgc_num > pgc_count {
        return Err(format!("PGC {pgc_num} out of range (1..={pgc_count})"));
    }
    let entry_off = pgci_off + 8 + (pgc_num - 1) * 8;
    let pgc_rel = be32(ifo, entry_off + 4)? as usize;
    let pgc_off = pgci_off + pgc_rel;
    if pgc_off + 0xEC > ifo.len() {
        return Err("PGC table out of bounds".into());
    }
    let cell_count = ifo[pgc_off + 3] as usize;
    let duration_ms = decode_dvd_time_ms(&ifo[pgc_off + 4..pgc_off + 8]);
    let cell_pb_off = pgc_off + be16(ifo, pgc_off + 0xE8)? as usize;
    let cell_pos_off = pgc_off + be16(ifo, pgc_off + 0xEA)? as usize;
    let mut cells = Vec::with_capacity(cell_count);
    for c in 0..cell_count {
        let pb = cell_pb_off + c * 24;
        let ps = cell_pos_off + c * 4;
        if pb + 24 > ifo.len() || ps + 4 > ifo.len() {
            break;
        }
        let cell_dur = decode_dvd_time_ms(&ifo[pb + 4..pb + 8]);
        let first_sector = be32(ifo, pb + 8)?;
        let last_sector = be32(ifo, pb + 20)?;
        let vob_id = be16(ifo, ps)?;
        let cell_id = ifo[ps + 3];
        cells.push(IfoCell {
            vob_id,
            cell_id,
            first_sector,
            last_sector,
            duration_ms: cell_dur,
        });
    }
    Ok(IfoPgc {
        title_set,
        pgc_number: pgc_num,
        duration_ms,
        cells,
        audio_tracks,
    })
}

/// Detect whether an MPEG-2 PS/VOB sector contains CSS-scrambled PES packets.
/// Checks MPEG-2 PES scrambling control bits (byte 6, bits 5..4: 00 = unscrambled, non-zero = scrambled).
pub fn sector_is_css_scrambled(sector: &[u8]) -> bool {
    if sector.len() < 32 {
        return false;
    }
    // Pack header starts at 0x000001BA (14 bytes + stuffing_length in byte 13 & 7)
    if sector[0..4] != [0x00, 0x00, 0x01, 0xBA] {
        return false;
    }
    let pack_stuffing = (sector[13] & 0x07) as usize;
    let mut pos = 14 + pack_stuffing;
    // Skip optional system header (0x000001BB)
    if pos + 6 <= sector.len() && sector[pos..pos + 4] == [0x00, 0x00, 0x01, 0xBB] {
        let sys_len = u16::from_be_bytes([sector[pos + 4], sector[pos + 5]]) as usize;
        pos += 6 + sys_len;
    }
    if pos + 9 <= sector.len() && sector[pos..pos + 3] == [0x00, 0x00, 0x01] {
        let stream_id = sector[pos + 3];
        // Video (0xE0..0xEF), Audio (0xC0..0xDF), Private Stream 1 (0xBD)
        let is_media = (0xE0..=0xEF).contains(&stream_id)
            || (0xC0..=0xDF).contains(&stream_id)
            || stream_id == 0xBD;
        if is_media && (sector[pos + 6] & 0xC0) == 0x80 {
            let scrambling_control = (sector[pos + 6] >> 4) & 0x03;
            return scrambling_control != 0;
        }
    }
    false
}

/// Extract an unencrypted DVD title from VIDEO_TS VOB files into a clean MPEG-2 PS file.
/// Explicitly rejects CSS-scrambled commercial discs with a clear diagnostic (no DRM circumvention).
pub fn extract_unencrypted_vts_title(
    root: &Path,
    title_set: u8,
    pgc: &IfoPgc,
    out_mpg: &Path,
    mut on_progress: impl FnMut(u64, u64) -> R<()>,
) -> R<u64> {
    let vts_dir = if root.join("VIDEO_TS").is_dir() {
        root.join("VIDEO_TS")
    } else {
        root.to_path_buf()
    };
    let mut vob_files: Vec<(File, u64)> = Vec::new();
    for n in 1..=9 {
        let p = vts_dir.join(format!("VTS_{title_set:02}_{n}.VOB"));
        if p.is_file() {
            let f = File::open(&p).map_err(|e| format!("Open {}: {e}", p.display()))?;
            let len = f.metadata().map_err(|e| e.to_string())?.len();
            vob_files.push((f, len / 2048));
        }
    }
    if vob_files.is_empty() {
        return Err(format!("No VTS_{title_set:02}_*.VOB files found in {}", vts_dir.display()));
    }
    let total_sectors: u64 = pgc
        .cells
        .iter()
        .map(|c| c.last_sector.saturating_sub(c.first_sector) as u64 + 1)
        .sum();
    let mut out = File::create(out_mpg).map_err(|e| format!("Create {}: {e}", out_mpg.display()))?;
    let mut sector_buf = [0u8; 2048];
    let mut written_sectors = 0u64;

    for cell in &pgc.cells {
        for sec in cell.first_sector..=cell.last_sector {
            let mut rem = sec as u64;
            let mut read_ok = false;
            for (f, count) in &mut vob_files {
                if rem < *count {
                    f.seek(SeekFrom::Start(rem * 2048))
                        .map_err(|e| format!("Seek VOB sector {sec}: {e}"))?;
                    f.read_exact(&mut sector_buf)
                        .map_err(|e| format!("Read VOB sector {sec}: {e}"))?;
                    read_ok = true;
                    break;
                }
                rem -= *count;
            }
            if !read_ok {
                return Err(format!("VOB sector {sec} beyond available VOB files"));
            }
            if sector_is_css_scrambled(&sector_buf) {
                let _ = fs::remove_file(out_mpg);
                return Err(
                    "This DVD is CSS-encrypted (PES scrambling bits set). Pure-Rust native DVD reading supports unencrypted discs, VIDEO_TS folders, and ISOs only."
                        .into(),
                );
            }
            out.write_all(&sector_buf)
                .map_err(|e| format!("Write feature.mpg: {e}"))?;
            written_sectors += 1;
            if written_sectors % 512 == 0 {
                on_progress(written_sectors, total_sectors.max(1))?;
            }
        }
    }
    on_progress(written_sectors, total_sectors.max(1))?;
    Ok(written_sectors * 2048)
}

/// Inspect an ISO9660/UDF image header (sector 16 = 32768 bytes) to extract volume label and verify DVD/ISO format.
#[allow(dead_code)] pub fn probe_iso_volume(iso_path: &Path) -> R<String> {
    let mut f = File::open(iso_path).map_err(|e| format!("Open ISO: {e}"))?;
    f.seek(SeekFrom::Start(16 * 2048))
        .map_err(|e| format!("Seek ISO PVD: {e}"))?;
    let mut pvd = [0u8; 2048];
    f.read_exact(&mut pvd)
        .map_err(|e| format!("Read ISO PVD: {e}"))?;
    if pvd[0] == 1 && &pvd[1..6] == b"CD001" {
        let vol = String::from_utf8_lossy(&pvd[40..72]).trim().to_string();
        return Ok(vol);
    }
    // Check UDF BEA01/NSR02/NSR03 descriptor at sector 16..18
    if &pvd[1..6] == b"BEA01" || &pvd[1..6] == b"NSR02" || &pvd[1..6] == b"NSR03" {
        return Ok("UDF_VOLUME".into());
    }
    Err("Not a recognized ISO9660 or UDF disc image".into())
}

/// Scan MPEG-2 PS file for elementary stream IDs (video + AC-3/LPCM/MPEG audio) and verify unscrambled.
#[allow(dead_code)] pub fn scan_mpeg2_ps_streams(path: &Path) -> R<(bool, Vec<u8>, bool)> {
    let mut f = File::open(path).map_err(|e| format!("Open MPEG-2 PS: {e}"))?;
    let mut buf = vec![0u8; (2 * 1024 * 1024).min(f.metadata().map_err(|e| e.to_string())?.len() as usize)];
    f.read_exact(&mut buf).map_err(|e| e.to_string())?;
    let mut has_video = false;
    let mut audio_ids = Vec::new();
    let mut scrambled = false;
    for chunk in buf.chunks_exact(2048) {
        if sector_is_css_scrambled(chunk) {
            scrambled = true;
        }
        if chunk[0..4] != [0x00, 0x00, 0x01, 0xBA] {
            continue;
        }
        let mut pos = 14 + (chunk[13] & 0x07) as usize;
        if pos + 6 <= chunk.len() && chunk[pos..pos + 4] == [0x00, 0x00, 0x01, 0xBB] {
            pos += 6 + u16::from_be_bytes([chunk[pos + 4], chunk[pos + 5]]) as usize;
        }
        if pos + 9 <= chunk.len() && chunk[pos..pos + 3] == [0x00, 0x00, 0x01] {
            let sid = chunk[pos + 3];
            if (0xE0..=0xEF).contains(&sid) {
                has_video = true;
            } else if (0xC0..=0xDF).contains(&sid) {
                if !audio_ids.contains(&sid) {
                    audio_ids.push(sid);
                }
            } else if sid == 0xBD {
                let hdr_len = chunk[pos + 8] as usize;
                let sub_pos = pos + 9 + hdr_len;
                if sub_pos < chunk.len() {
                    let sub_id = chunk[sub_pos];
                    if ((0x80..=0x8F).contains(&sub_id) || (0xA0..=0xA7).contains(&sub_id))
                        && !audio_ids.contains(&sub_id)
                    {
                        audio_ids.push(sub_id);
                    }
                }
            }
        }
    }
    Ok((has_video, audio_ids, scrambled))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ifo_audio_and_css_scrambling_detection() {
        let mut ifo = vec![0u8; 4096];
        ifo[0..12].copy_from_slice(b"DVDVIDEO-VTS");
        // 2 audio tracks
        ifo[0x202..0x204].copy_from_slice(&2u16.to_be_bytes());
        // Track 0: AC-3 (0), lang type 1, 6ch (5+1), "en"
        ifo[0x204] = 0b000_00_1_00;
        ifo[0x205] = 5;
        ifo[0x206..0x208].copy_from_slice(b"en");
        // Track 1: AC-3 (0), lang type 1, 2ch (1+1), "es"
        ifo[0x20C] = 0b000_00_1_00;
        ifo[0x20D] = 1;
        ifo[0x20E..0x210].copy_from_slice(b"es");

        let tracks = parse_vts_audio_tracks(&ifo).unwrap();
        assert_eq!(tracks.len(), 2);
        assert_eq!(tracks[0].language, "en");
        assert_eq!(tracks[0].channels, 6);
        assert_eq!(tracks[0].stream_id, 0x80);
        assert_eq!(tracks[1].language, "es");
        assert_eq!(tracks[1].channels, 2);
        assert_eq!(tracks[1].stream_id, 0x81);

        // Unscrambled MPEG-2 PS video sector
        let mut clear = [0u8; 2048];
        clear[0..4].copy_from_slice(&[0x00, 0x00, 0x01, 0xBA]);
        clear[14..18].copy_from_slice(&[0x00, 0x00, 0x01, 0xE0]);
        clear[20] = 0x80; // MPEG-2 PES, scrambling = 00
        assert!(!sector_is_css_scrambled(&clear));

        // CSS-scrambled MPEG-2 PS video sector (scrambling bits = 11 -> 0xB0)
        let mut css = clear;
        css[20] = 0xB0;
        assert!(sector_is_css_scrambled(&css));
    }

    #[test]
    fn owned_ifo_pgc_audio_map_and_english_main_default() {
        let vts = crate::disc_optical::ifo::VtsSpec {
            vts_number: 2,
            angles: 1,
            aspect: crate::disc_optical::ifo::AspectRatio::Ratio16x9,
            audio_tracks: vec![
                crate::disc_optical::ifo::AudioTrack {
                    index: 0,
                    coding: crate::disc_optical::ifo::AudioCoding::Ac3,
                    channels: 6,
                    language: "en".into(),
                    role: crate::disc_optical::ifo::AudioRole::Normal,
                },
                crate::disc_optical::ifo::AudioTrack {
                    index: 1,
                    coding: crate::disc_optical::ifo::AudioCoding::Ac3,
                    channels: 6,
                    language: "en".into(),
                    role: crate::disc_optical::ifo::AudioRole::VisuallyImpaired,
                },
                crate::disc_optical::ifo::AudioTrack {
                    index: 2,
                    coding: crate::disc_optical::ifo::AudioCoding::Ac3,
                    channels: 6,
                    language: "es".into(),
                    role: crate::disc_optical::ifo::AudioRole::Normal,
                },
                crate::disc_optical::ifo::AudioTrack {
                    index: 3,
                    coding: crate::disc_optical::ifo::AudioCoding::Ac3,
                    channels: 6,
                    language: "fr".into(),
                    role: crate::disc_optical::ifo::AudioRole::Normal,
                },
            ],
            pgcs: vec![crate::disc_optical::ifo::PgcSpec {
                chapters: 1,
                cells: vec![crate::disc_optical::ifo::CellSpec {
                    first_sector: 0,
                    last_sector: 100,
                    duration_secs: 10,
                    vob_id: 1,
                    cell_id: 1,
                }],
                vm_commands: vec![],
            }],
        };
        let ifo = crate::disc_optical::ifo::build_vts_ifo(&vts);
        let picked = select_default_vts_audio(&ifo, "en").unwrap().unwrap();
        assert_eq!(picked.track.language, "en");
        assert_eq!(picked.track.channels, 6);
        assert_eq!(picked.track.role, crate::disc_optical::ifo::AudioRole::Normal);
        assert_eq!(picked.substream_id, 0x80);
    }
}
