use std::fs;
use std::path::Path;

pub const SECTOR_SIZE: usize = 2048;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AspectRatio {
    Ratio4x3,
    Ratio16x9,
}

impl AspectRatio {
    pub fn label(self) -> &'static str {
        match self {
            AspectRatio::Ratio4x3 => "4:3",
            AspectRatio::Ratio16x9 => "16:9",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioCoding {
    Ac3,
    Mpeg1,
    Mpeg2Ext,
    Lpcm,
    Dts,
    Unknown(u8),
}

impl AudioCoding {
    pub fn label(self) -> &'static str {
        match self {
            AudioCoding::Ac3 => "AC-3",
            AudioCoding::Mpeg1 => "MPEG-1",
            AudioCoding::Mpeg2Ext => "MPEG-2",
            AudioCoding::Lpcm => "LPCM",
            AudioCoding::Dts => "DTS",
            AudioCoding::Unknown(_) => "Unknown",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioRole {
    Unspecified,
    Normal,
    VisuallyImpaired,
    DirectorsComments,
    AltDirectorsComments,
}

impl AudioRole {
    pub fn code(self) -> u8 {
        match self {
            AudioRole::Unspecified => 0,
            AudioRole::Normal => 1,
            AudioRole::VisuallyImpaired => 2,
            AudioRole::DirectorsComments => 3,
            AudioRole::AltDirectorsComments => 4,
        }
    }

    pub fn from_code(c: u8) -> Self {
        match c {
            1 => AudioRole::Normal,
            2 => AudioRole::VisuallyImpaired,
            3 => AudioRole::DirectorsComments,
            4 => AudioRole::AltDirectorsComments,
            _ => AudioRole::Unspecified,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            AudioRole::Unspecified => "unspecified",
            AudioRole::Normal => "main",
            AudioRole::VisuallyImpaired => "visually-impaired",
            AudioRole::DirectorsComments => "commentary",
            AudioRole::AltDirectorsComments => "alt-commentary",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioTrack {
    pub index: u8,
    pub coding: AudioCoding,
    pub channels: u8,
    pub language: String,
    pub role: AudioRole,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CellSpec {
    pub vob_id: u16,
    pub cell_id: u8,
    pub first_sector: u32,
    pub last_sector: u32,
    pub duration_secs: u16,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PgcSpec {
    pub chapters: u16,
    pub cells: Vec<CellSpec>,
    pub vm_commands: Vec<[u8; 8]>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VtsSpec {
    pub vts_number: u8,
    pub aspect: AspectRatio,
    pub angles: u8,
    pub audio_tracks: Vec<AudioTrack>,
    pub pgcs: Vec<PgcSpec>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TitleSummary {
    pub title_number: u16,
    pub vts_number: u8,
    pub vts_title_number: u8,
    pub chapters: u16,
    pub angles: u8,
    pub aspect: AspectRatio,
    pub audio_tracks: Vec<AudioTrack>,
    pub cell_count: u8,
    pub vm_command_count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DvdSummary {
    pub titles: Vec<TitleSummary>,
    pub menu_vm_commands: Vec<[u8; 8]>,
}

fn to_bcd(v: u8) -> u8 {
    ((v / 10) << 4) | (v % 10)
}

fn encode_dvd_time(total_secs: u32) -> [u8; 4] {
    let h = ((total_secs / 3600) % 99) as u8;
    let m = ((total_secs / 60) % 60) as u8;
    let s = (total_secs % 60) as u8;
    // Top 2 bits of byte 3 = 0b11 (30 fps NTSC)
    [to_bcd(h), to_bcd(m), to_bcd(s), 0xC0]
}

fn read_u16_be(buf: &[u8], off: usize) -> Result<u16, String> {
    if off + 2 > buf.len() {
        return Err(format!("IFO read_u16 out of bounds at 0x{off:X}"));
    }
    Ok(u16::from_be_bytes([buf[off], buf[off + 1]]))
}

fn read_u32_be(buf: &[u8], off: usize) -> Result<u32, String> {
    if off + 4 > buf.len() {
        return Err(format!("IFO read_u32 out of bounds at 0x{off:X}"));
    }
    Ok(u32::from_be_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
    ]))
}

/// Writes a spec-compliant VIDEO_TS.IFO (DVDVIDEO-VMG) with TT_SRPT and VMGM menu VM commands.
pub fn build_vmg_ifo(vts_list: &[VtsSpec], menu_vm_commands: &[[u8; 8]]) -> Vec<u8> {
    // Sector 0: VMGI_MAT (2048 bytes)
    // Sector 1: TT_SRPT (2048 bytes)
    // Sector 2: VMGM_PGCI_UT (2048 bytes) carrying menu VM commands
    let mut buf = vec![0u8; 3 * SECTOR_SIZE];
    buf[0..12].copy_from_slice(b"DVDVIDEO-VMG");
    buf[0x0C..0x10].copy_from_slice(&2u32.to_be_bytes()); // last sector of VMG
    buf[0x1C..0x20].copy_from_slice(&2u32.to_be_bytes()); // last sector of VMGI
    buf[0x20..0x22].copy_from_slice(&0x0011u16.to_be_bytes()); // spec 1.1
    buf[0x26..0x28].copy_from_slice(&1u16.to_be_bytes()); // volume count
    buf[0x28..0x2A].copy_from_slice(&1u16.to_be_bytes()); // volume number
    buf[0x2A] = 1; // side ID
    buf[0x3E..0x40].copy_from_slice(&(vts_list.len() as u16).to_be_bytes()); // VTS count
    buf[0xC4..0xC8].copy_from_slice(&1u32.to_be_bytes()); // sector pointer to TT_SRPT
    buf[0xC8..0xCC].copy_from_slice(&2u32.to_be_bytes()); // sector pointer to VMGM_PGCI_UT

    // Sector 1: TT_SRPT
    let tt_base = SECTOR_SIZE;
    let mut entries: Vec<(u8, u8, u16, u8)> = Vec::new();
    for vts in vts_list {
        for (pgc_idx, pgc) in vts.pgcs.iter().enumerate() {
            entries.push((vts.vts_number, (pgc_idx + 1) as u8, pgc.chapters, vts.angles));
        }
    }
    let nr_titles = entries.len() as u16;
    let tt_end = (8 + entries.len() * 12 - 1) as u32;
    buf[tt_base..tt_base + 2].copy_from_slice(&nr_titles.to_be_bytes());
    buf[tt_base + 4..tt_base + 8].copy_from_slice(&tt_end.to_be_bytes());
    for (idx, &(vts_num, vts_ttn, chapters, angles)) in entries.iter().enumerate() {
        let e = tt_base + 8 + idx * 12;
        buf[e] = 0x3C; // playback type: sequential
        buf[e + 1] = angles.max(1);
        buf[e + 2..e + 4].copy_from_slice(&chapters.to_be_bytes());
        buf[e + 6] = vts_num;
        buf[e + 7] = vts_ttn;
    }

    // Sector 2: VMGM_PGCI_UT with 1 LU ("en") and 1 menu PGC holding menu_vm_commands
    let ut_base = 2 * SECTOR_SIZE;
    buf[ut_base..ut_base + 2].copy_from_slice(&1u16.to_be_bytes()); // nr_of_lus = 1
    let cmd_bytes = menu_vm_commands.len() * 8;
    let ut_end = (16 + 16 + 0xEC + 8 + cmd_bytes - 1) as u32;
    buf[ut_base + 4..ut_base + 8].copy_from_slice(&ut_end.to_be_bytes());
    // LU entry at +8 (8 bytes): lang "en", offset to LU table = 16
    buf[ut_base + 8..ut_base + 10].copy_from_slice(b"en");
    buf[ut_base + 12..ut_base + 16].copy_from_slice(&16u32.to_be_bytes());
    // LU table at +16: nr_of_srp = 1, end_byte, SRP at +24 pointing to PGC at +32 (offset 16 from LU)
    let lu_base = ut_base + 16;
    buf[lu_base..lu_base + 2].copy_from_slice(&1u16.to_be_bytes());
    buf[lu_base + 4..lu_base + 8].copy_from_slice(&((16 + 0xEC + 8 + cmd_bytes - 1) as u32).to_be_bytes());
    buf[lu_base + 8] = 0x82; // entry PGC, title menu
    buf[lu_base + 12..lu_base + 16].copy_from_slice(&16u32.to_be_bytes());
    // Menu PGC at lu_base + 16
    let pgc_base = lu_base + 16;
    buf[pgc_base + 0xE4..pgc_base + 0xE6].copy_from_slice(&0xECu16.to_be_bytes()); // command_tbl_offset
    let cmd_base = pgc_base + 0xEC;
    buf[cmd_base..cmd_base + 2].copy_from_slice(&(menu_vm_commands.len() as u16).to_be_bytes()); // nr_of_pre
    buf[cmd_base + 2..cmd_base + 4].copy_from_slice(&0u16.to_be_bytes()); // nr_of_post
    buf[cmd_base + 4..cmd_base + 6].copy_from_slice(&0u16.to_be_bytes()); // nr_of_cell
    buf[cmd_base + 6..cmd_base + 8].copy_from_slice(&((8 + cmd_bytes - 1) as u16).to_be_bytes());
    for (i, cmd) in menu_vm_commands.iter().enumerate() {
        let p = cmd_base + 8 + i * 8;
        buf[p..p + 8].copy_from_slice(cmd);
    }

    buf
}

/// Writes a spec-compliant VTS_XX_0.IFO (DVDVIDEO-VTS) with VTSI_MAT, VTS_PTT_SRPT, and VTS_PGCIT.
pub fn build_vts_ifo(vts: &VtsSpec) -> Vec<u8> {
    // Sector 0: VTSI_MAT
    // Sector 1: VTS_PTT_SRPT
    // Sector 2..: VTS_PGCIT
    let pgcit_bytes = build_vts_pgcit(vts);
    let pgcit_sectors = pgcit_bytes.len().div_ceil(SECTOR_SIZE).max(1);
    let total_sectors = 2 + pgcit_sectors;
    let mut buf = vec![0u8; total_sectors * SECTOR_SIZE];

    buf[0..12].copy_from_slice(b"DVDVIDEO-VTS");
    buf[0x0C..0x10].copy_from_slice(&((total_sectors - 1) as u32).to_be_bytes());
    buf[0x1C..0x20].copy_from_slice(&((total_sectors - 1) as u32).to_be_bytes());
    buf[0x20..0x22].copy_from_slice(&0x0011u16.to_be_bytes());
    buf[0xC8..0xCC].copy_from_slice(&1u32.to_be_bytes()); // VTS_PTT_SRPT sector
    buf[0xCC..0xD0].copy_from_slice(&2u32.to_be_bytes()); // VTS_PGCIT sector

    // VTS video attributes at 0x200 (2 bytes):
    // bits 15..14 = 01 (MPEG-2), bits 13..12 = 00 (NTSC), bits 11..10 = aspect (00 = 4:3, 11 = 16:9)
    let aspect_bits: u16 = match vts.aspect {
        AspectRatio::Ratio4x3 => 0b00 << 10,
        AspectRatio::Ratio16x9 => 0b11 << 10,
    };
    let video_attr: u16 = (0b01 << 14) | aspect_bits;
    buf[0x200..0x202].copy_from_slice(&video_attr.to_be_bytes());

    // VTS audio stream count at 0x202 (u16), VTS_AST_ATR at 0x204 (8 bytes each, up to 8 tracks)
    let audio_count = vts.audio_tracks.len().min(8) as u16;
    buf[0x202..0x204].copy_from_slice(&audio_count.to_be_bytes());
    for (i, tr) in vts.audio_tracks.iter().take(8).enumerate() {
        let a = 0x204 + i * 8;
        let coding_bits: u8 = match tr.coding {
            AudioCoding::Ac3 => 0,
            AudioCoding::Mpeg1 => 2,
            AudioCoding::Mpeg2Ext => 3,
            AudioCoding::Lpcm => 4,
            AudioCoding::Dts => 6,
            AudioCoding::Unknown(c) => c & 0x07,
        };
        // Byte 0: coding (bits 7..5) | lang_type = 01 (bits 3..2)
        buf[a] = (coding_bits << 5) | (0b01 << 2);
        // Byte 1: channels - 1 (bits 2..0)
        buf[a + 1] = tr.channels.saturating_sub(1) & 0x07;
        // Bytes 2..4: ISO 639-1 language code
        let lang_bytes = tr.language.as_bytes();
        buf[a + 2] = *lang_bytes.first().unwrap_or(&b'e');
        buf[a + 3] = *lang_bytes.get(1).unwrap_or(&b'n');
        // Byte 5: code extension (role)
        buf[a + 5] = tr.role.code();
    }

    // Sector 1: VTS_PTT_SRPT
    let ptt_base = SECTOR_SIZE;
    let nr_pgcs = vts.pgcs.len() as u16;
    buf[ptt_base..ptt_base + 2].copy_from_slice(&nr_pgcs.to_be_bytes());
    let mut data_off = 8 + (vts.pgcs.len() * 4);
    for (i, pgc) in vts.pgcs.iter().enumerate() {
        let ptr_pos = ptt_base + 8 + i * 4;
        buf[ptr_pos..ptr_pos + 4].copy_from_slice(&(data_off as u32).to_be_bytes());
        for ch in 1..=pgc.chapters {
            let entry_pos = ptt_base + data_off;
            buf[entry_pos..entry_pos + 2].copy_from_slice(&((i + 1) as u16).to_be_bytes()); // pgcn
            buf[entry_pos + 2..entry_pos + 4].copy_from_slice(&ch.to_be_bytes()); // pgn
            data_off += 4;
        }
    }
    buf[ptt_base + 4..ptt_base + 8].copy_from_slice(&((data_off - 1) as u32).to_be_bytes());

    // Sector 2..: VTS_PGCIT
    buf[2 * SECTOR_SIZE..2 * SECTOR_SIZE + pgcit_bytes.len()].copy_from_slice(&pgcit_bytes);
    buf
}

fn build_vts_pgcit(vts: &VtsSpec) -> Vec<u8> {
    let nr = vts.pgcs.len();
    let header_len = 8 + nr * 8;
    let mut out = vec![0u8; header_len];
    out[0..2].copy_from_slice(&(nr as u16).to_be_bytes());

    for (i, pgc) in vts.pgcs.iter().enumerate() {
        let pgc_off = out.len();
        let srp = 8 + i * 8;
        out[srp] = 0x80 | ((i + 1) as u8 & 0x7F); // entry PGC for title i+1
        out[srp + 4..srp + 8].copy_from_slice(&(pgc_off as u32).to_be_bytes());

        // Fixed PGC header is 0xEC bytes
        let mut pgc_buf = vec![0u8; 0xEC];
        pgc_buf[2] = pgc.chapters as u8; // nr_of_programs
        pgc_buf[3] = pgc.cells.len() as u8; // nr_of_cells
        let total_secs: u32 = pgc.cells.iter().map(|c| u32::from(c.duration_secs)).sum();
        pgc_buf[4..8].copy_from_slice(&encode_dvd_time(total_secs));

        // Program map: the cell that starts each program, one byte per
        // program and padded to an even boundary. The chapter-map readers
        // resolve programs and chapter markers through it.
        let pgm_off = pgc_buf.len() as u16;
        pgc_buf[0xE6..0xE8].copy_from_slice(&pgm_off.to_be_bytes());
        for program in 0..pgc.chapters {
            pgc_buf.push(((program + 1) as usize).min(pgc.cells.len()).max(1) as u8);
        }
        if pgc_buf.len() % 2 != 0 {
            pgc_buf.push(0);
        }

        // Command table
        if !pgc.vm_commands.is_empty() {
            let cmd_off = pgc_buf.len() as u16;
            pgc_buf[0xE4..0xE6].copy_from_slice(&cmd_off.to_be_bytes());
            let cmd_bytes = pgc.vm_commands.len() * 8;
            pgc_buf.extend_from_slice(&(pgc.vm_commands.len() as u16).to_be_bytes());
            pgc_buf.extend_from_slice(&0u16.to_be_bytes());
            pgc_buf.extend_from_slice(&0u16.to_be_bytes());
            pgc_buf.extend_from_slice(&((8 + cmd_bytes - 1) as u16).to_be_bytes());
            for cmd in &pgc.vm_commands {
                pgc_buf.extend_from_slice(cmd);
            }
        }

        // Cell playback info table (24 bytes per cell)
        let c_pb_off = pgc_buf.len() as u16;
        pgc_buf[0xE8..0xEA].copy_from_slice(&c_pb_off.to_be_bytes());
        for cell in &pgc.cells {
            let mut c = [0u8; 24];
            c[4..8].copy_from_slice(&encode_dvd_time(u32::from(cell.duration_secs)));
            c[8..12].copy_from_slice(&cell.first_sector.to_be_bytes());
            c[20..24].copy_from_slice(&cell.last_sector.to_be_bytes());
            pgc_buf.extend_from_slice(&c);
        }

        // Cell position info table (4 bytes per cell)
        let c_pos_off = pgc_buf.len() as u16;
        pgc_buf[0xEA..0xEC].copy_from_slice(&c_pos_off.to_be_bytes());
        for cell in &pgc.cells {
            pgc_buf.extend_from_slice(&cell.vob_id.to_be_bytes());
            pgc_buf.push(0);
            pgc_buf.push(cell.cell_id);
        }

        out.extend_from_slice(&pgc_buf);
    }

    let end_byte = (out.len() - 1) as u32;
    out[4..8].copy_from_slice(&end_byte.to_be_bytes());
    out
}

fn parse_vts_ifo(bytes: &[u8]) -> Result<(AspectRatio, Vec<AudioTrack>, Vec<(u8, usize)>), String> {
    if bytes.len() < SECTOR_SIZE || &bytes[0..12] != b"DVDVIDEO-VTS" {
        return Err("invalid VTS IFO magic".to_string());
    }
    let video_attr = read_u16_be(bytes, 0x200)?;
    let aspect = match (video_attr >> 10) & 0x03 {
        0b11 => AspectRatio::Ratio16x9,
        _ => AspectRatio::Ratio4x3,
    };

    let audio_count = (read_u16_be(bytes, 0x202)? as usize).min(8);
    let mut audio_tracks = Vec::with_capacity(audio_count);
    for i in 0..audio_count {
        let a = 0x204 + i * 8;
        let b0 = bytes[a];
        let b1 = bytes[a + 1];
        let coding = match (b0 >> 5) & 0x07 {
            0 => AudioCoding::Ac3,
            2 => AudioCoding::Mpeg1,
            3 => AudioCoding::Mpeg2Ext,
            4 => AudioCoding::Lpcm,
            6 => AudioCoding::Dts,
            other => AudioCoding::Unknown(other),
        };
        let channels = (b1 & 0x07) + 1;
        let language = if bytes[a + 2].is_ascii_alphabetic() && bytes[a + 3].is_ascii_alphabetic() {
            String::from_utf8_lossy(&bytes[a + 2..a + 4]).to_ascii_lowercase()
        } else {
            "und".to_string()
        };
        let role = AudioRole::from_code(bytes[a + 5]);
        audio_tracks.push(AudioTrack {
            index: i as u8,
            coding,
            channels,
            language,
            role,
        });
    }

    let pgcit_sector = read_u32_be(bytes, 0xCC)? as usize;
    let mut pgc_stats = Vec::new();
    if pgcit_sector > 0 {
        let pgcit_base = pgcit_sector * SECTOR_SIZE;
        if pgcit_base + 8 <= bytes.len() {
            let nr_pgcs = read_u16_be(bytes, pgcit_base)? as usize;
            pgc_stats.reserve(nr_pgcs);
            for i in 0..nr_pgcs {
                let srp = pgcit_base + 8 + i * 8;
                if srp + 8 > bytes.len() {
                    break;
                }
                let pgc_rel = read_u32_be(bytes, srp + 4)? as usize;
                let pgc_pos = pgcit_base + pgc_rel;
                if pgc_pos + 0xE6 > bytes.len() {
                    break;
                }
                let cell_count = bytes[pgc_pos + 3];
                let cmd_off = read_u16_be(bytes, pgc_pos + 0xE4)? as usize;
                let cmd_count = if cmd_off > 0 && pgc_pos + cmd_off + 6 <= bytes.len() {
                    let pre = read_u16_be(bytes, pgc_pos + cmd_off)? as usize;
                    let post = read_u16_be(bytes, pgc_pos + cmd_off + 2)? as usize;
                    let cell = read_u16_be(bytes, pgc_pos + cmd_off + 4)? as usize;
                    pre + post + cell
                } else {
                    0
                };
                pgc_stats.push((cell_count, cmd_count));
            }
        }
    }

    Ok((aspect, audio_tracks, pgc_stats))
}

/// Owned DVD-Video IFO reader over an arbitrary byte loader (directory, ISO/UDF image, or drive).
pub fn read_dvd_structure_with<F>(mut load_ifo: F) -> Result<DvdSummary, String>
where
    F: FnMut(&str) -> Result<Vec<u8>, String>,
{
    let vmg = load_ifo("VIDEO_TS.IFO")?;
    if vmg.len() < SECTOR_SIZE || &vmg[0..12] != b"DVDVIDEO-VMG" {
        return Err("invalid VIDEO_TS.IFO magic".to_string());
    }

    // Parse VMGM menu VM commands if present
    let mut menu_vm_commands = Vec::new();
    let ut_sector = read_u32_be(&vmg, 0xC8)? as usize;
    if ut_sector > 0 && ut_sector * SECTOR_SIZE + 24 <= vmg.len() {
        let ut_base = ut_sector * SECTOR_SIZE;
        let nr_lus = read_u16_be(&vmg, ut_base)?;
        if nr_lus > 0 {
            let lu_rel = read_u32_be(&vmg, ut_base + 12)? as usize;
            let lu_base = ut_base + lu_rel;
            let nr_srp = read_u16_be(&vmg, lu_base)?;
            if nr_srp > 0 {
                let pgc_rel = read_u32_be(&vmg, lu_base + 12)? as usize;
                let pgc_pos = lu_base + pgc_rel;
                let cmd_off = read_u16_be(&vmg, pgc_pos + 0xE4)? as usize;
                if cmd_off > 0 {
                    let pre = read_u16_be(&vmg, pgc_pos + cmd_off)? as usize;
                    for i in 0..pre {
                        let p = pgc_pos + cmd_off + 8 + i * 8;
                        if p + 8 <= vmg.len() {
                            let mut cmd = [0u8; 8];
                            cmd.copy_from_slice(&vmg[p..p + 8]);
                            menu_vm_commands.push(cmd);
                        }
                    }
                }
            }
        }
    }

    // Parse TT_SRPT
    let tt_sector = read_u32_be(&vmg, 0xC4)? as usize;
    let tt_base = tt_sector * SECTOR_SIZE;
    let nr_titles = read_u16_be(&vmg, tt_base)? as usize;

    let mut vts_cache: std::collections::BTreeMap<u8, (AspectRatio, Vec<AudioTrack>, Vec<(u8, usize)>)> =
        std::collections::BTreeMap::new();
    let mut titles = Vec::with_capacity(nr_titles);

    for i in 0..nr_titles {
        let e = tt_base + 8 + i * 12;
        let angles = vmg[e + 1];
        let chapters = read_u16_be(&vmg, e + 2)?;
        let vts_number = vmg[e + 6];
        let vts_title_number = vmg[e + 7];

        if !vts_cache.contains_key(&vts_number) {
            let vts_name = format!("VTS_{vts_number:02}_0.IFO");
            let vts_bytes = load_ifo(&vts_name)?;
            let parsed = parse_vts_ifo(&vts_bytes)?;
            vts_cache.insert(vts_number, parsed);
        }

        let (aspect, audio_tracks, pgc_stats) = &vts_cache[&vts_number];
        let pgc_idx = usize::from(vts_title_number.saturating_sub(1));
        let (cell_count, vm_command_count) = pgc_stats.get(pgc_idx).copied().unwrap_or((0, 0));

        titles.push(TitleSummary {
            title_number: (i + 1) as u16,
            vts_number,
            vts_title_number,
            chapters,
            angles,
            aspect: *aspect,
            audio_tracks: audio_tracks.clone(),
            cell_count,
            vm_command_count,
        });
    }

    Ok(DvdSummary {
        titles,
        menu_vm_commands,
    })
}

/// Owned DVD-Video IFO reader: opens VIDEO_TS/VIDEO_TS.IFO and each referenced VTS_XX_0.IFO.
pub fn read_dvd_structure(root: &Path) -> Result<DvdSummary, String> {
    let video_ts = if root.join("VIDEO_TS").is_dir() {
        root.join("VIDEO_TS")
    } else {
        root.to_path_buf()
    };
    read_dvd_structure_with(|name| {
        let path = video_ts.join(name);
        fs::read(&path).map_err(|e| format!("failed to read {}: {e}", path.display()))
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChapterStart {
    pub number: u32,
    pub start_ms: Option<u64>,
    pub name: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TitleChapters {
    pub title_number: u16,
    pub duration_ms: u64,
    pub chapters: Vec<ChapterStart>,
}

fn from_bcd(v: u8) -> u64 {
    u64::from(v >> 4) * 10 + u64::from(v & 0x0F)
}

fn decode_dvd_bcd_ticks(bytes: &[u8], pal: bool) -> u64 {
    if bytes.len() < 4 {
        return 0;
    }
    let secs = from_bcd(bytes[0]) * 3600 + from_bcd(bytes[1]) * 60 + from_bcd(bytes[2]);
    let rate = if pal { 25 } else { 30 };
    secs * rate + from_bcd(bytes[3] & 0x3F)
}

fn dvd_ticks_to_ms(ticks: u64, pal: bool) -> u64 {
    if pal {
        ticks * 40
    } else {
        (ticks * 1001 + 15) / 30
    }
}

/// Follow angle 1 through a PGC cell playback table, skipping alternate interleaved angle cells.
fn angle_one_cell_path(vts: &[u8], cell_pb_off: usize, cell_count: usize) -> Vec<usize> {
    let mut path = Vec::with_capacity(cell_count);
    let mut idx = 0usize;
    while idx < cell_count {
        let pos = cell_pb_off + idx * 24;
        if pos + 24 > vts.len() {
            break;
        }
        let flag = vts[pos] & 0xF0;
        path.push(idx + 1);
        if flag == 0x50 {
            let mut next = idx + 1;
            while next < cell_count {
                let npos = cell_pb_off + next * 24;
                if npos + 24 > vts.len() {
                    break;
                }
                let nflag = vts[npos] & 0xF0;
                if nflag == 0x90 {
                    next += 1;
                } else if nflag == 0xD0 {
                    next += 1;
                    break;
                } else {
                    break;
                }
            }
            idx = next;
        } else {
            idx += 1;
        }
    }
    path
}

/// Extract per-cell start timestamps (1-based cell -> start ms) and total duration for one PGC.
fn pgc_cell_starts_ms(
    vts: &[u8],
    pgc_num: usize,
) -> Option<(u64, Vec<u8>, std::collections::BTreeMap<usize, u64>)> {
    let pgcit_sector = read_u32_be(vts, 0xCC).ok()? as usize;
    if pgcit_sector == 0 || pgc_num == 0 {
        return None;
    }
    let pgcit_base = pgcit_sector * SECTOR_SIZE;
    if pgcit_base + 8 > vts.len() {
        return None;
    }
    let nr_pgcs = read_u16_be(vts, pgcit_base).ok()? as usize;
    if pgc_num > nr_pgcs {
        return None;
    }
    let srp = pgcit_base + 8 + (pgc_num - 1) * 8;
    let pgc_rel = read_u32_be(vts, srp + 4).ok()? as usize;
    let pgc_off = pgcit_base + pgc_rel;
    if pgc_off + 0xEC > vts.len() {
        return None;
    }
    let prog_count = vts[pgc_off + 2] as usize;
    let cell_count = vts[pgc_off + 3] as usize;
    let pal = (vts[pgc_off + 7] >> 6) == 1;
    let header_ticks = decode_dvd_bcd_ticks(&vts[pgc_off + 4..pgc_off + 8], pal);
    let header_ms = dvd_ticks_to_ms(header_ticks, pal);

    let prog_map_rel = read_u16_be(vts, pgc_off + 0xE6).ok()? as usize;
    let mut prog_map = Vec::new();
    if prog_map_rel > 0 && pgc_off + prog_map_rel + prog_count <= vts.len() {
        prog_map.extend_from_slice(&vts[pgc_off + prog_map_rel..pgc_off + prog_map_rel + prog_count]);
    }

    let cell_pb_rel = read_u16_be(vts, pgc_off + 0xE8).ok()? as usize;
    let mut cell_starts = std::collections::BTreeMap::new();
    let mut ticks = 0u64;
    if cell_pb_rel > 0 && cell_count > 0 {
        let cell_pb_off = pgc_off + cell_pb_rel;
        for cell_num in angle_one_cell_path(vts, cell_pb_off, cell_count) {
            cell_starts.insert(cell_num, dvd_ticks_to_ms(ticks, pal));
            let pos = cell_pb_off + (cell_num - 1) * 24;
            if pos + 8 <= vts.len() {
                ticks += decode_dvd_bcd_ticks(&vts[pos + 4..pos + 8], pal);
            }
        }
    }
    let duration_ms = if ticks > 0 {
        dvd_ticks_to_ms(ticks, pal)
    } else {
        header_ms
    };
    Some((duration_ms, prog_map, cell_starts))
}

/// The disc and title names stated by the VMG text data manager.
///
/// The entries are a bounded walk of the first English language unit (or the
/// first language unit when English is absent). Private authoring-tool entries
/// are ignored; a missing or malformed table yields `None`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DvdTextNames {
    pub disc: Option<String>,
    pub titles: Vec<Option<String>>,
}

const TXTDT_POINTER: usize = 0xD4;
const TXTDT_LANGUAGE_POINTERS: usize = 0x14;
const TXTDT_LANGUAGE_UNIT_HEADER: usize = 204;
const TXTDT_MAX_NAME: usize = 160;

/// One tab- or NUL-terminated name from the text data. ISO 646 and ISO 8859-1
/// map byte-for-byte; other charsets are accepted only when plain ASCII.
fn txtdt_name(data: &[u8], at: usize, charset: u8) -> Option<String> {
    let tail = data.get(at..)?;
    let window = &tail[..tail.len().min(TXTDT_MAX_NAME + 1)];
    let raw = &window[..window
        .iter()
        .position(|&b| b == b'\t' || b == 0)
        .unwrap_or(window.len())];
    if raw.is_empty() || raw.len() > TXTDT_MAX_NAME {
        return None;
    }
    let latin1 = matches!(charset, 0x01 | 0x11);
    if !latin1 && !raw.is_ascii() {
        return None;
    }
    let name: String = raw.iter().map(|&b| char::from(b)).collect();
    let name = name.trim();
    if name.is_empty() || name.chars().any(char::is_control) {
        return None;
    }
    Some(name.to_owned())
}

/// Reads the disc and title names from DVD-Text (VMG_TXTDT_MG in
/// VIDEO_TS.IFO, falling back to its BUP copy). Only documented disc and
/// title entries are returned, in title order. A missing, malformed, or
/// text-free table yields `None`.
pub fn read_dvd_text_names(root: &Path) -> Option<DvdTextNames> {
    let video_ts = if root.join("VIDEO_TS").is_dir() {
        root.join("VIDEO_TS")
    } else if root.join("VIDEO_TS.IFO").is_file() {
        root.to_path_buf()
    } else {
        return None;
    };
    let vmg = fs::read(video_ts.join("VIDEO_TS.IFO"))
        .or_else(|_| fs::read(video_ts.join("VIDEO_TS.BUP")))
        .ok()?;
    let sector = read_u32_be(&vmg, TXTDT_POINTER).ok()? as usize;
    if sector == 0 {
        return None;
    }
    let start = sector.checked_mul(SECTOR_SIZE)?;
    let last = read_u32_be(&vmg, start.checked_add(0x10)?).ok()? as usize;
    let end = start.checked_add(last)?.checked_add(1)?.min(vmg.len());
    if end <= start.checked_add(TXTDT_LANGUAGE_POINTERS)? {
        return None;
    }
    let data = &vmg[start..end];
    let nr_lus = read_u16_be(data, 0x0E).ok()? as usize;
    if nr_lus == 0 {
        return None;
    }
    let mut language_unit = None;
    for index in 0..nr_lus.min(100) {
        let pointer = TXTDT_LANGUAGE_POINTERS + index * 8;
        if pointer + 8 > data.len() {
            break;
        }
        let lang = &data[pointer..pointer + 2];
        let charset = data[pointer + 3];
        let Ok(offset) = read_u32_be(data, pointer + 4) else {
            continue;
        };
        let candidate = (charset, offset as usize);
        if lang.eq_ignore_ascii_case(b"en") {
            language_unit = Some(candidate);
            break;
        }
        if language_unit.is_none() {
            language_unit = Some(candidate);
        }
    }
    let (charset, lu) = language_unit?;
    let base = lu.checked_add(TXTDT_LANGUAGE_UNIT_HEADER)?;
    if base.checked_add(4)? > data.len() {
        return None;
    }
    let entries = usize::from(read_u16_be(data, base).ok()?) / 2;
    let mut names = DvdTextNames::default();
    for index in 0..entries.min(512) {
        let item = base.checked_add(4)?.checked_add(index.checked_mul(8)?)?;
        if item + 8 > data.len() {
            break;
        }
        let kind = data[item];
        let Ok(offset) = read_u16_be(data, item + 6) else {
            break;
        };
        let text = base
            .checked_add(usize::from(offset))
            .and_then(|at| txtdt_name(data, at, charset));
        match kind {
            0x01 if names.disc.is_none() => names.disc = text,
            0x02 => names.titles.push(text),
            _ => {}
        }
    }
    Some(names)
}
/// Read chapter names from DVD-Text (TXTDT_MGI in VIDEO_TS.IFO) for one title,
/// when the disc carries part-of-title text items (ID 0x38).
fn dvd_text_chapter_names(vmg: &[u8], target_title: u16) -> Vec<Option<String>> {
    let Ok(sector) = read_u32_be(vmg, 0xD4) else {
        return Vec::new();
    };
    let base = (sector as usize).saturating_mul(SECTOR_SIZE);
    if sector == 0 || base + 20 > vmg.len() {
        return Vec::new();
    }
    let Ok(nr_lus) = read_u16_be(vmg, base + 14) else {
        return Vec::new();
    };
    if nr_lus == 0 {
        return Vec::new();
    }
    let Ok(lu_rel) = read_u32_be(vmg, base + 24) else {
        return Vec::new();
    };
    let lu_off = base + lu_rel as usize;
    if lu_off + 8 > vmg.len() {
        return Vec::new();
    }
    let Ok(end_byte) = read_u32_be(vmg, lu_off) else {
        return Vec::new();
    };
    let lu_end = (lu_off + end_byte as usize + 1).min(vmg.len());
    // IT_TXT_SRP table begins after the 4-byte end_byte field; offsets are relative to lu_off.
    // Find the first IT_TXT payload offset (minimum non-zero pointer) to bound the SRP table.
    let mut ptrs = Vec::new();
    let mut pos = lu_off + 4;
    let mut first_data = lu_end;
    while pos + 2 <= first_data {
        let Ok(ptr) = read_u16_be(vmg, pos) else {
            break;
        };
        if ptr != 0 {
            let abs = lu_off + ptr as usize;
            if abs > pos && abs < first_data {
                first_data = abs;
            }
            ptrs.push(abs);
        }
        pos += 2;
    }
    let mut names: Vec<Option<String>> = Vec::new();
    let mut in_title: u16 = 0;
    for start in ptrs {
        if start >= lu_end {
            continue;
        }
        let mut cursor = start;
        while cursor < lu_end {
            let id = vmg[cursor];
            if id == 0 {
                break;
            }
            if id == 0x09 {
                cursor += 1;
                continue;
            }
            if id < 0x20 || id == 0xF0 {
                cursor += 1;
                continue;
            }
            let text_start = cursor + 1;
            let mut text_end = text_start;
            while text_end < lu_end && vmg[text_end] != 0x09 && vmg[text_end] != 0 {
                text_end += 1;
            }
            let text = String::from_utf8_lossy(&vmg[text_start..text_end])
                .trim()
                .to_owned();
            if id == 0x30 {
                in_title = in_title.saturating_add(1);
            } else if id == 0x38 && in_title == target_title {
                names.push((!text.is_empty()).then_some(text));
            }
            cursor = if text_end < lu_end && vmg[text_end] == 0x09 {
                text_end + 1
            } else {
                break;
            };
        }
    }
    names
}

/// Read the real chapter timestamps (and DVD-Text names where present) from in-memory VMG and VTS IFO bytes.
pub fn read_dvd_title_chapters_from_bytes(
    vmg: &[u8],
    vts: &[u8],
    title: &TitleSummary,
) -> Result<TitleChapters, String> {
    let text_names = dvd_text_chapter_names(vmg, title.title_number);
    if vts.len() < SECTOR_SIZE || &vts[0..12] != b"DVDVIDEO-VTS" {
        return Err("invalid VTS IFO magic".to_string());
    }

    let ptt_sector = read_u32_be(vts, 0xC8)? as usize;
    let ptt_base = ptt_sector * SECTOR_SIZE;
    let ttn = usize::from(title.vts_title_number.max(1));
    let mut ptt_entries: Vec<(usize, usize)> = Vec::new();
    if ptt_sector > 0 && ptt_base + 8 + ttn * 4 <= vts.len() {
        let link_rel = read_u32_be(vts, ptt_base + 8 + (ttn - 1) * 4)? as usize;
        let link = ptt_base + link_rel;
        for idx in 0..usize::from(title.chapters) {
            let off = link + idx * 4;
            if off + 4 > vts.len() {
                break;
            }
            let pgcn = read_u16_be(vts, off)? as usize;
            let pgn = read_u16_be(vts, off + 2)? as usize;
            ptt_entries.push((pgcn, pgn));
        }
    }

    let mut pgc_cache: std::collections::BTreeMap<
        usize,
        (u64, Vec<u8>, std::collections::BTreeMap<usize, u64>),
    > = std::collections::BTreeMap::new();
    let mut pgc_order: Vec<usize> = Vec::new();
    for &(pgcn, _) in &ptt_entries {
        if pgcn > 0 && !pgc_cache.contains_key(&pgcn) {
            if let Some(info) = pgc_cell_starts_ms(vts, pgcn) {
                pgc_order.push(pgcn);
                pgc_cache.insert(pgcn, info);
            }
        }
    }
    if pgc_order.is_empty() {
        if let Some(info) = pgc_cell_starts_ms(vts, ttn) {
            pgc_order.push(ttn);
            pgc_cache.insert(ttn, info);
        }
    }

    let mut pgc_base_ms: std::collections::BTreeMap<usize, u64> = std::collections::BTreeMap::new();
    let mut total_ms = 0u64;
    for pgcn in &pgc_order {
        pgc_base_ms.insert(*pgcn, total_ms);
        if let Some((dur, _, _)) = pgc_cache.get(pgcn) {
            total_ms = total_ms.saturating_add(*dur);
        }
    }

    let count = usize::from(title.chapters);
    let mut chapters = Vec::with_capacity(count);
    for idx in 0..count {
        let start_ms = if let Some(&(pgcn, pgn)) = ptt_entries.get(idx) {
            pgc_cache.get(&pgcn).and_then(|(_, prog_map, cell_starts)| {
                let base = pgc_base_ms.get(&pgcn).copied().unwrap_or(0);
                if pgn > 0 && pgn <= prog_map.len() {
                    let start_cell = usize::from(prog_map[pgn - 1]);
                    cell_starts.get(&start_cell).map(|ms| base.saturating_add(*ms))
                } else if prog_map.is_empty() && cell_starts.len() >= count {
                    cell_starts.get(&(idx + 1)).map(|ms| base.saturating_add(*ms))
                } else {
                    None
                }
            })
        } else {
            None
        };
        let name = text_names.get(idx).and_then(|n| n.clone());
        chapters.push(ChapterStart {
            number: (idx + 1) as u32,
            start_ms,
            name,
        });
    }

    Ok(TitleChapters {
        title_number: title.title_number,
        duration_ms: total_ms,
        chapters,
    })
}

/// Read the real chapter timestamps (and DVD-Text names where present) for one title of a DVD.
pub fn read_dvd_title_chapters(root: &Path, title: &TitleSummary) -> Result<TitleChapters, String> {
    let video_ts = if root.join("VIDEO_TS").is_dir() {
        root.join("VIDEO_TS")
    } else {
        root.to_path_buf()
    };
    let vmg = fs::read(video_ts.join("VIDEO_TS.IFO")).unwrap_or_default();
    let vts_path = video_ts.join(format!("VTS_{:02}_0.IFO", title.vts_number));
    let vts = fs::read(&vts_path)
        .map_err(|e| format!("failed to read {}: {e}", vts_path.display()))?;
    read_dvd_title_chapters_from_bytes(&vmg, &vts, title)
}

/// Select the disc's feature title and read its chapters. Uses `preferred_title`
/// when the disc index identified a clear feature title, and otherwise picks
/// the longest title (breaking ties by chapter count, cell count, then lowest
/// title number) rather than blindly taking title 1.
pub fn read_dvd_feature_chapters(
    root: &Path,
    summary: &DvdSummary,
    preferred_title: Option<u16>,
) -> Result<Option<TitleChapters>, String> {
    if summary.titles.is_empty() {
        return Ok(None);
    }
    if let Some(wanted) = preferred_title {
        if let Some(title) = summary.titles.iter().find(|t| t.title_number == wanted) {
            return Ok(Some(read_dvd_title_chapters(root, title)?));
        }
    }
    let mut best: Option<((u64, usize, u8, std::cmp::Reverse<u16>), TitleChapters)> = None;
    for title in &summary.titles {
        if let Ok(tc) = read_dvd_title_chapters(root, title) {
            let key = (
                tc.duration_ms,
                tc.chapters.len(),
                title.cell_count,
                std::cmp::Reverse(title.title_number),
            );
            if best.as_ref().is_none_or(|(best_key, _)| key > *best_key) {
                best = Some((key, tc));
            }
        }
    }
    Ok(best.map(|(_, tc)| tc))
}

/// An IFO audio track resolved against the PGC audio stream control table
/// so the physical DVD private_stream_1 substream ID (e.g. 0x80..0x87 for AC-3,
/// 0x88..0x8F for DTS, 0xA0..0xA7 for LPCM) is known explicitly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedAudioTrack {
    pub track: AudioTrack,
    pub available: bool,
    pub substream_id: u8,
}

fn substream_base(coding: AudioCoding) -> u8 {
    match coding {
        AudioCoding::Ac3 => 0x80,
        AudioCoding::Dts => 0x88,
        AudioCoding::Lpcm => 0xA0,
        AudioCoding::Mpeg1 | AudioCoding::Mpeg2Ext => 0xC0,
        AudioCoding::Unknown(_) => 0x80,
    }
}

fn normalize_lang2(lang: &str) -> String {
    let l = lang.trim().to_ascii_lowercase();
    match l.as_str() {
        "eng" => "en".to_string(),
        "fra" | "fre" => "fr".to_string(),
        "spa" => "es".to_string(),
        "deu" | "ger" => "de".to_string(),
        "ita" => "it".to_string(),
        "jpn" => "ja".to_string(),
        _ => l.chars().take(2).collect(),
    }
}

/// Parses a VTS_XX_0.IFO buffer and resolves every audio stream's language, coding,
/// channels, role, availability, and physical substream ID from PGC 1's audio stream control table.
/// Returns the number of PGCs in VTS_PGCI after validating the VTS_XX_0.IFO header.
pub fn vts_pgc_count(bytes: &[u8]) -> Result<usize, String> {
    if bytes.len() < SECTOR_SIZE || &bytes[0..12] != b"DVDVIDEO-VTS" {
        return Err("invalid VTS IFO magic".to_string());
    }
    let pgcit_sector = read_u32_be(bytes, 0xCC)? as usize;
    if pgcit_sector == 0 {
        return Ok(0);
    }
    let pgcit_base = pgcit_sector * SECTOR_SIZE;
    if pgcit_base + 8 > bytes.len() {
        return Err("VTS_PGCI out of bounds".to_string());
    }
    Ok(read_u16_be(bytes, pgcit_base)? as usize)
}

/// Parses a VTS_XX_0.IFO buffer and resolves every audio stream's language, coding,
/// channels, role, availability, and physical substream ID from the given 1-based PGC's
/// audio stream control table.
pub fn parse_vts_audio_map_for_pgc(
    bytes: &[u8],
    pgc_num: usize,
) -> Result<Vec<ResolvedAudioTrack>, String> {
    let (_aspect, audio_tracks, _pgc_stats) = parse_vts_ifo(bytes)?;
    let pgcit_sector = read_u32_be(bytes, 0xCC)? as usize;
    let pgc_pos = if pgcit_sector > 0 && pgc_num > 0 {
        let pgcit_base = pgcit_sector * SECTOR_SIZE;
        if pgcit_base + 8 <= bytes.len() {
            let nr_pgcs = read_u16_be(bytes, pgcit_base)? as usize;
            if pgc_num <= nr_pgcs {
                let srp = pgcit_base + 8 + (pgc_num - 1) * 8;
                if srp + 8 <= bytes.len() {
                    let pgc_rel = read_u32_be(bytes, srp + 4)? as usize;
                    Some(pgcit_base + pgc_rel)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    let mut out = Vec::with_capacity(audio_tracks.len());
    for tr in audio_tracks {
        let base = substream_base(tr.coding);
        let (available, substream_id) = if let Some(pgc) = pgc_pos {
            let off = pgc + 0x0C + usize::from(tr.index) * 2;
            if off + 2 <= bytes.len() {
                let ctrl = read_u16_be(bytes, off)?;
                let avail = (ctrl & 0x8000) != 0;
                let phys = ((ctrl >> 8) & 0x07) as u8;
                (avail, base.wrapping_add(phys))
            } else {
                (true, base.wrapping_add(tr.index))
            }
        } else {
            (true, base.wrapping_add(tr.index))
        };
        out.push(ResolvedAudioTrack {
            track: tr,
            available,
            substream_id,
        });
    }
    Ok(out)
}

/// Parses a VTS_XX_0.IFO buffer and resolves every audio stream's language, coding,
/// channels, role, availability, and physical substream ID from PGC 1's audio stream control table.
pub fn parse_vts_audio_map(bytes: &[u8]) -> Result<Vec<ResolvedAudioTrack>, String> {
    parse_vts_audio_map_for_pgc(bytes, 1)
}

/// Read the DVD `VTS_AST_ATR` sample rate (48_000 or 96_000 Hz) and quantization
/// bit depth (16, 20, or 24 bits) for a 0-based audio track index.
pub fn parse_vts_audio_format(bytes: &[u8], track_index: u8) -> Option<(u32, u16)> {
    if bytes.len() < SECTOR_SIZE || &bytes[0..12] != b"DVDVIDEO-VTS" {
        return None;
    }
    let audio_count = read_u16_be(bytes, 0x202).ok()?.min(8) as u8;
    if track_index >= audio_count {
        return None;
    }
    let a = 0x204 + usize::from(track_index) * 8;
    let b1 = *bytes.get(a + 1)?;
    let quant_code = (b1 >> 6) & 0x03;
    let rate_code = (b1 >> 4) & 0x03;
    let bit_depth = match quant_code {
        0 => 16,
        1 => 20,
        2 => 24,
        _ => 16,
    };
    let sample_rate = match rate_code {
        1 => 96_000,
        _ => 48_000,
    };
    Some((sample_rate, bit_depth))
}

/// Selects the default audio stream for a title:
/// 1. Available track matching `preferred_lang` (e.g. "en") with Normal or Unspecified role
///    (never VisuallyImpaired or DirectorsComments when a main track exists), preferring
///    highest channel count (e.g. 5.1 over 2.0) then lowest track index.
/// 2. Any available track matching `preferred_lang`.
/// 3. First available Normal/Unspecified track.
/// 4. First track overall.
pub fn select_default_audio_track<'a>(
    tracks: &'a [ResolvedAudioTrack],
    preferred_lang: &str,
) -> Option<&'a ResolvedAudioTrack> {
    if tracks.is_empty() {
        return None;
    }
    let want = normalize_lang2(preferred_lang);
    let is_main_role = |r: AudioRole| matches!(r, AudioRole::Normal | AudioRole::Unspecified);
    let lang_eq = |t: &AudioTrack| normalize_lang2(&t.language) == want;

    let best_in = |iter: Vec<&'a ResolvedAudioTrack>| -> Option<&'a ResolvedAudioTrack> {
        iter.into_iter().max_by(|a, b| {
            a.track
                .channels
                .cmp(&b.track.channels)
                .then_with(|| b.track.index.cmp(&a.track.index))
        })
    };

    let avail: Vec<&ResolvedAudioTrack> = tracks.iter().filter(|t| t.available).collect();
    let pool = if avail.is_empty() {
        tracks.iter().collect::<Vec<_>>()
    } else {
        avail
    };

    let pref_main: Vec<_> = pool
        .iter()
        .copied()
        .filter(|t| lang_eq(&t.track) && is_main_role(t.track.role))
        .collect();
    if let Some(pick) = best_in(pref_main) {
        return Some(pick);
    }

    // Prefer a main-feature soundtrack in the film's original language (e.g.
    // Spanish 5.1 on Pan's Labyrinth) over English Director's Commentary or
    // Audio Description.
    let any_main: Vec<_> = pool
        .iter()
        .copied()
        .filter(|t| is_main_role(t.track.role))
        .collect();
    if let Some(pick) = best_in(any_main) {
        return Some(pick);
    }

    let pref_any: Vec<_> = pool.iter().copied().filter(|t| lang_eq(&t.track)).collect();
    if let Some(pick) = best_in(pref_any) {
        return Some(pick);
    }

    pool.into_iter().next()
}

#[cfg(test)]
mod audio_select_tests {
    use super::*;

    fn mk(idx: u8, lang: &str, ch: u8, role: AudioRole, sub: u8) -> ResolvedAudioTrack {
        ResolvedAudioTrack {
            track: AudioTrack {
                index: idx,
                coding: AudioCoding::Ac3,
                channels: ch,
                language: lang.to_string(),
                role,
            },
            available: true,
            substream_id: sub,
        }
    }

    #[test]
    fn book_of_life_layout_picks_english_main_0x80_not_french_or_vi() {
        let tracks = vec![
            mk(0, "en", 6, AudioRole::Unspecified, 0x80),
            mk(1, "en", 6, AudioRole::VisuallyImpaired, 0x81),
            mk(2, "es", 2, AudioRole::Unspecified, 0x82),
            mk(3, "fr", 2, AudioRole::Unspecified, 0x83),
        ];
        let picked = select_default_audio_track(&tracks, "en").expect("pick");
        assert_eq!(picked.track.index, 0);
        assert_eq!(picked.track.language, "en");
        assert_eq!(picked.substream_id, 0x80);
    }

    #[test]
    fn french_first_disc_still_picks_english_main_not_first_stream() {
        let tracks = vec![
            mk(0, "fr", 6, AudioRole::Normal, 0x80),
            mk(1, "es", 2, AudioRole::Normal, 0x81),
            mk(2, "en", 6, AudioRole::VisuallyImpaired, 0x82),
            mk(3, "en", 6, AudioRole::Normal, 0x83),
        ];
        let picked = select_default_audio_track(&tracks, "en").expect("pick");
        assert_eq!(picked.track.index, 3);
        assert_eq!(picked.track.language, "en");
        assert_eq!(picked.substream_id, 0x83);
    }

    #[test]
    fn foreign_film_picks_native_51_main_over_english_commentary() {
        // Exact Pan's Labyrinth track table: Spanish 5.1 main, Spanish 2.0 main,
        // English 2.0 Director's Commentary.
        let tracks = vec![
            mk(1, "es", 6, AudioRole::Normal, 0x81),
            mk(2, "es", 2, AudioRole::Normal, 0x82),
            mk(3, "en", 2, AudioRole::DirectorsComments, 0x83),
        ];
        let picked = select_default_audio_track(&tracks, "en").expect("pick");
        assert_eq!(picked.track.index, 1);
        assert_eq!(picked.track.language, "es");
        assert_eq!(picked.substream_id, 0x81);
    }

    #[test]
    fn parses_pgc_audio_stream_control_remapped_substream() {
        let mut ifo = build_vts_ifo(&VtsSpec {
            vts_number: 2,
            aspect: AspectRatio::Ratio16x9,
            angles: 1,
            audio_tracks: vec![
                AudioTrack {
                    index: 0,
                    coding: AudioCoding::Ac3,
                    channels: 6,
                    language: "fr".to_string(),
                    role: AudioRole::Normal,
                },
                AudioTrack {
                    index: 1,
                    coding: AudioCoding::Ac3,
                    channels: 6,
                    language: "en".to_string(),
                    role: AudioRole::Normal,
                },
            ],
            pgcs: vec![PgcSpec {
                chapters: 1,
                cells: vec![CellSpec {
                    vob_id: 1,
                    cell_id: 1,
                    first_sector: 0,
                    last_sector: 100,
                    duration_secs: 60,
                }],
                vm_commands: vec![],
            }],
        });
        // Set PGC 1 audio stream control table: stream 0 -> 0x8000 (0x80), stream 1 -> 0x8200 (0x82)
        let pgcit_base = (read_u32_be(&ifo, 0xCC).unwrap() as usize) * SECTOR_SIZE;
        let pgc_rel = read_u32_be(&ifo, pgcit_base + 12).unwrap() as usize;
        let pgc = pgcit_base + pgc_rel;
        ifo[pgc + 0x0C..pgc + 0x0E].copy_from_slice(&0x8000u16.to_be_bytes());
        ifo[pgc + 0x0E..pgc + 0x10].copy_from_slice(&0x8200u16.to_be_bytes());

        let resolved = parse_vts_audio_map(&ifo).expect("parse audio map");
        assert_eq!(resolved.len(), 2);
        assert_eq!(resolved[0].substream_id, 0x80);
        assert_eq!(resolved[1].substream_id, 0x82);
        let picked = select_default_audio_track(&resolved, "en").expect("pick");
        assert_eq!(picked.track.language, "en");
        assert_eq!(picked.substream_id, 0x82);
    }
}

#[cfg(test)]
mod dvd_text_tests {
    use super::*;

    fn write_vmg(root: &Path, items: &[(u8, &str)], pointer: bool) {
        let video_ts = root.join("VIDEO_TS");
        fs::create_dir_all(&video_ts).unwrap();
        let mut vmg = vec![0u8; 3 * SECTOR_SIZE];
        vmg[..12].copy_from_slice(b"DVDVIDEO-VMG");
        if pointer {
            let lu = 0x1Cusize;
            let base = lu + TXTDT_LANGUAGE_UNIT_HEADER;
            let mut data = vec![0u8; base + 4 + items.len() * 8];
            data[0x0E..0x10].copy_from_slice(&1u16.to_be_bytes());
            data[TXTDT_LANGUAGE_POINTERS..TXTDT_LANGUAGE_POINTERS + 2]
                .copy_from_slice(b"en");
            data[TXTDT_LANGUAGE_POINTERS + 3] = 0x01;
            data[TXTDT_LANGUAGE_POINTERS + 4..TXTDT_LANGUAGE_POINTERS + 8]
                .copy_from_slice(&(lu as u32).to_be_bytes());
            data[base..base + 2]
                .copy_from_slice(&((items.len() as u16) * 2).to_be_bytes());
            for (index, (kind, text)) in items.iter().enumerate() {
                let item = base + 4 + index * 8;
                let offset = (data.len() - base) as u16;
                data[item] = *kind;
                data[item + 6..item + 8].copy_from_slice(&offset.to_be_bytes());
                data.extend_from_slice(text.as_bytes());
                data.push(b'\t');
            }
            let last = (data.len() - 1) as u32;
            data[0x10..0x14].copy_from_slice(&last.to_be_bytes());
            vmg[0xD4..0xD8].copy_from_slice(&3u32.to_be_bytes());
            vmg.extend_from_slice(&data);
        }
        fs::write(video_ts.join("VIDEO_TS.IFO"), vmg).unwrap();
    }

    fn temp_root(name: &str) -> std::path::PathBuf {
        let root = std::env::temp_dir().join(format!(
            "disclib-dvd-text-{name}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        root
    }

    #[test]
    fn reads_disc_and_title_names_and_ignores_private_entries() {
        let root = temp_root("named");
        write_vmg(
            &root,
            &[
                (0x01, "Men In Black II"),
                (0xF0, "authoring tag"),
                (0x39, "private tag"),
                (0x02, "Men In Black II"),
                (0x04, "Chapter One"),
                (0x02, "Second Feature"),
            ],
            true,
        );
        let names = read_dvd_text_names(&root).expect("text names");
        assert_eq!(names.disc.as_deref(), Some("Men In Black II"));
        assert_eq!(
            names.titles,
            vec![
                Some("Men In Black II".to_owned()),
                Some("Second Feature".to_owned())
            ]
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn absent_text_data_reads_as_none() {
        let root = temp_root("absent");
        write_vmg(&root, &[], false);
        assert!(read_dvd_text_names(&root).is_none());
        fs::remove_dir_all(root).unwrap();
    }
}
