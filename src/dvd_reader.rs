//! Owned pure-Rust DVD / VIDEO_TS / ISO reader: IFO (PGC/cell/chapter/audio-track) parsing,
//! ISO9660/UDF directory inspection, CSS authentication & descrambling (key method + known-plaintext
//! title key recovery fallback), sector retry/skip/splice, and MPEG-2 Program Stream (PS/PES)
//! extraction without external player executables.

use std::{
    fs::{self, File},
    io::{self, BufWriter, Read, Seek, SeekFrom, Write},
    path::Path,
    thread,
    time::Duration,
};

pub type R<T> = Result<T, String>;

const SECTOR_SIZE: usize = 2048;
/// 1 MB optical read chunks keep modern 16x DVD drives streaming continuously
/// without spin-down stalls between I/O commands.
const BULK_SECTORS: usize = 512;

#[derive(Debug, Clone, PartialEq)]
pub struct IfoAudioTrack {
    pub index: usize,
    pub codec: String,    // "ac3", "mpeg", "lpcm", "dts"
    pub language: String, // ISO 639-1 2-letter code from IFO e.g. "en", "es", "fr"
    pub channels: u8,
    pub stream_id: u8, // AC-3 substream 0x80..0x87, LPCM 0xA0..0xA7, MPEG 0xC0..0xC7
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
    pub program_cells: Vec<usize>, // 1-based starting cell index per program/chapter
    pub audio_tracks: Vec<IfoAudioTrack>,
}

#[derive(Debug, Clone)]
pub struct ExtractOptions {
    pub start_chapter: Option<usize>,
    pub end_chapter: Option<usize>,
    pub seek_ms: Option<u64>,
    pub max_duration_ms: Option<u64>,
    pub keep_all_audio: bool,
    /// Preserve all DVD subpicture/subtitle substreams (`0x20..=0x3F`) in the
    /// extracted MPEG-2 PS so selectable subtitle tracks can be muxed into MP4.
    pub keep_all_subpictures: bool,
    pub selected_audio_substream: Option<u8>,
    /// Selected DVD subpicture substream (0x20..=0x3f); none keeps subtitles off.
    pub selected_subpicture_substream: Option<u8>,
    pub angle_cells: Option<Vec<usize>>,
    pub max_sector_retries: usize,
    pub max_consecutive_skips: usize,
    /// When true (chapter-rescue probing), bail early if the opening of a
    /// requested segment hits consecutive physical CRC errors without reading
    /// meaningful data, preventing 10-minute USB stalls inside dead zones.
    pub fast_dead_zone_bail: bool,
}

impl Default for ExtractOptions {
    fn default() -> Self {
        Self {
            start_chapter: None,
            end_chapter: None,
            seek_ms: None,
            max_duration_ms: None,
            keep_all_audio: true,
            keep_all_subpictures: false,
            selected_audio_substream: None,
            selected_subpicture_substream: None,
            angle_cells: None,
            max_sector_retries: 3,
            max_consecutive_skips: 256,
            fast_dead_zone_bail: false,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExtractStats {
    pub bytes_written: u64,
    pub sectors_written: u64,
    /// One-based PGC cell numbers in the order the reader extracted them.
    pub cells_read: Vec<u32>,
    pub descrambled_sectors: u64,
    pub retried_sectors: u64,
    pub skipped_sectors: u64,
    pub rescued_sectors: u64,
    pub scrambled_remaining: u64,
    pub audio_substreams_seen: Vec<u8>,
    /// "none" (no scrambled sectors), "drive-auth" or "known-plaintext".
    pub key_method: String,
    pub drive_status: String,
    pub auth_error: Option<String>,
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

/// Parse a PGC (1-based) from VTS_xx_0.IFO to obtain cell sector spans, program map, and audio tracks.
pub fn parse_vts_pgc(ifo: &[u8], title_set: u8, pgc_num: usize) -> R<IfoPgc> {
    let audio_tracks = crate::disc_optical::ifo::parse_vts_audio_map_for_pgc(ifo, pgc_num)?
        .into_iter()
        .map(resolved_to_ifo_track)
        .collect();
    let pgci_sector = be32(ifo, 0xCC)? as usize;
    let pgci_off = pgci_sector * SECTOR_SIZE;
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
    let prog_count = ifo[pgc_off + 2] as usize;
    let cell_count = ifo[pgc_off + 3] as usize;
    let duration_ms = decode_dvd_time_ms(&ifo[pgc_off + 4..pgc_off + 8]);
    let prog_map_rel = be16(ifo, pgc_off + 0xE6)? as usize;
    let mut program_cells = Vec::with_capacity(prog_count);
    if prog_map_rel > 0 && pgc_off + prog_map_rel + prog_count <= ifo.len() {
        for p in 0..prog_count {
            program_cells.push(ifo[pgc_off + prog_map_rel + p] as usize);
        }
    }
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
        program_cells,
        audio_tracks,
    })
}

/// Detect whether an MPEG-2 PS/VOB sector contains CSS-scrambled PES packets.
/// Checks MPEG-2 PES scrambling control bits (byte 6, bits 5..4: 00 = unscrambled, non-zero = scrambled).
pub fn sector_is_css_scrambled(sector: &[u8]) -> bool {
    if let Some(pos) = crate::css::pes_header_offset(sector) {
        let scrambling_control = (sector[pos + 6] >> 4) & 0x03;
        return scrambling_control != 0;
    }
    false
}

/// Classify a 2048-byte DVD pack's media stream for filtering.
/// Returns `(keep_pack, optional_audio_substream_id)`.
fn filter_pack_stream(sector: &[u8], opts: &ExtractOptions) -> (bool, Option<u8>) {
    if sector.len() < 32 || sector[0..4] != [0x00, 0x00, 0x01, 0xBA] {
        return (true, None);
    }
    let mut pos = 14 + (sector[13] & 0x07) as usize;
    if pos + 6 <= sector.len() && sector[pos..pos + 4] == [0x00, 0x00, 0x01, 0xBB] {
        pos += 6 + u16::from_be_bytes([sector[pos + 4], sector[pos + 5]]) as usize;
    }
    if pos + 9 > sector.len() || sector[pos..pos + 3] != [0x00, 0x00, 0x01] {
        return (true, None);
    }
    let sid = sector[pos + 3];
    if (0xC0..=0xDF).contains(&sid) {
        if !opts.keep_all_audio {
            if let Some(want) = opts.selected_audio_substream {
                if sid != want {
                    return (false, None);
                }
            }
        }
        return (true, Some(sid));
    }
    if sid == 0xBD {
        let hdr_len = sector[pos + 8] as usize;
        let sub_pos = pos + 9 + hdr_len;
        if sub_pos < sector.len() {
            let sub_id = sector[sub_pos];
            if (0x20..=0x3F).contains(&sub_id) {
                let keep =
                    opts.keep_all_subpictures || opts.selected_subpicture_substream == Some(sub_id);
                return (keep, None);
            }
            if (0x80..=0x8F).contains(&sub_id) || (0xA0..=0xA7).contains(&sub_id) {
                if !opts.keep_all_audio {
                    if let Some(want) = opts.selected_audio_substream {
                        if sub_id != want {
                            return (false, None);
                        }
                    }
                }
                return (true, Some(sub_id));
            }
        }
    }
    (true, None)
}

/// Abstract sector source for VOB extraction (physical optical drive, VOB files, or test fixture).
pub trait SectorSource {
    /// Read `count` consecutive VOB logical sectors starting at `logical_sector` into `buf`.
    fn read_sectors(
        &mut self,
        logical_sector: u64,
        count: usize,
        buf: &mut [u8],
    ) -> io::Result<usize>;
    /// Optionally provide a CSS title key via drive authentication for the VOB containing `logical_sector`.
    fn drive_title_key(&mut self, _logical_sector: u64) -> Option<[u8; 5]> {
        None
    }
    /// Describe how the drive device was opened and any CSS authentication error.
    fn drive_status(&self) -> (String, Option<String>) {
        ("not a drive source".into(), None)
    }
}

struct VobExtentEntry {
    file: File,
    sector_count: u64,
    physical_extents: Vec<(u64, u64)>, // (lba, sectors) on physical optical disc
    cached_title_key: Option<Option<[u8; 5]>>,
}

struct VobFileSource {
    vobs: Vec<VobExtentEntry>,
    drive_io: Option<disc_os_ffi::dvd_css_io::DvdDriveIo>,
    drive_status: String,
    disc_key: Option<[u8; 5]>,
    disc_key_attempted: bool,
    auth_error: Option<String>,
    raw_read_error_logged: bool,
}

impl VobFileSource {
    fn open(root: &Path, title_set: u8) -> R<Self> {
        let vts_dir = if root.join("VIDEO_TS").is_dir() {
            root.join("VIDEO_TS")
        } else {
            root.to_path_buf()
        };
        let (drive_io, drive_status) = match disc_os_ffi::dvd_css_io::DvdDriveIo::open(root) {
            Ok(io) => (Some(io), "opened".to_string()),
            Err(e) => {
                eprintln!("DVD drive device open failed for {}: {e}", root.display());
                (None, format!("unavailable: {e}"))
            }
        };
        let mut vobs = Vec::new();
        for n in 1..=9 {
            let p = vts_dir.join(format!("VTS_{title_set:02}_{n}.VOB"));
            if p.is_file() {
                let f = File::open(&p).map_err(|e| format!("Open {}: {e}", p.display()))?;
                let len = f.metadata().map_err(|e| e.to_string())?.len();
                let physical_extents = if drive_io.is_some() {
                    match disc_os_ffi::dvd_css_io::file_extents(&p) {
                        Ok(extents) => extents,
                        Err(e) => {
                            eprintln!("DVD extent lookup failed for {}: {e}", p.display());
                            Vec::new()
                        }
                    }
                } else {
                    Vec::new()
                };
                vobs.push(VobExtentEntry {
                    file: f,
                    sector_count: len / SECTOR_SIZE as u64,
                    physical_extents,
                    cached_title_key: None,
                });
            }
        }
        if vobs.is_empty() {
            return Err(format!(
                "No VTS_{title_set:02}_*.VOB files found in {}",
                vts_dir.display()
            ));
        }
        Ok(Self {
            vobs,
            drive_io,
            drive_status,
            disc_key: None,
            disc_key_attempted: false,
            auth_error: None,
            raw_read_error_logged: false,
        })
    }

    fn locate(&self, logical_sector: u64) -> Option<(usize, u64)> {
        let mut rem = logical_sector;
        for (idx, v) in self.vobs.iter().enumerate() {
            if rem < v.sector_count {
                return Some((idx, rem));
            }
            rem -= v.sector_count;
        }
        None
    }

    fn physical_lba(extents: &[(u64, u64)], file_sector: u64) -> Option<(u64, u64)> {
        let mut rem = file_sector;
        for &(lba, len) in extents {
            if rem < len {
                return Some((lba + rem, len - rem));
            }
            rem -= len;
        }
        None
    }
}

impl SectorSource for VobFileSource {
    fn read_sectors(
        &mut self,
        logical_sector: u64,
        count: usize,
        buf: &mut [u8],
    ) -> io::Result<usize> {
        let Some((vob_idx, file_sec)) = self.locate(logical_sector) else {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("VOB sector {logical_sector} beyond available VOB files"),
            ));
        };
        // Pre-authenticate the optical drive for this VOB before reading raw sectors:
        // Windows refuses ReadFile on CSS-encrypted sectors until CSS authentication succeeds.
        if self.drive_io.is_some() && self.vobs[vob_idx].cached_title_key.is_none() {
            let _ = self.drive_title_key(logical_sector);
        }

        let vob = &mut self.vobs[vob_idx];
        let avail_in_vob = (vob.sector_count - file_sec) as usize;
        let to_read = count.min(avail_in_vob).min(buf.len() / SECTOR_SIZE);
        if to_read == 0 {
            return Ok(0);
        }

        // Prefer raw physical LBA reads when we have an authenticated optical volume handle + extents.
        if let Some(ref io_dev) = self.drive_io {
            if let Some((lba, contig)) = Self::physical_lba(&vob.physical_extents, file_sec) {
                let raw_count = to_read.min(contig as usize);
                match io_dev.read_raw_sectors(lba, &mut buf[..raw_count * SECTOR_SIZE]) {
                    Ok(n) if n >= SECTOR_SIZE => return Ok(n / SECTOR_SIZE),
                    Ok(_) => {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            format!("DVD raw sector read returned short data at LBA {lba}"),
                        ));
                    }
                    Err(e) => {
                        if !self.raw_read_error_logged {
                            self.raw_read_error_logged = true;
                            eprintln!(
                                "DVD raw sector read failed at LBA {lba} ({raw_count} sectors): {e}"
                            );
                        }
                        // Never fall through into Windows UDF file ReadFile on an optical CRC/media
                        // error: that triggers multi-minute USB CDROM retries and locks up slim drives.
                        return Err(e);
                    }
                }
            }
        }

        // Standard file read (works for unencrypted discs, VIDEO_TS folders, ISOs, and OS-cached drives).
        vob.file
            .seek(SeekFrom::Start(file_sec * SECTOR_SIZE as u64))?;
        let bytes_needed = to_read * SECTOR_SIZE;
        vob.file.read_exact(&mut buf[..bytes_needed])?;
        Ok(to_read)
    }

    fn drive_title_key(&mut self, logical_sector: u64) -> Option<[u8; 5]> {
        let (vob_idx, _) = self.locate(logical_sector)?;
        if let Some(cached) = self.vobs[vob_idx].cached_title_key {
            return cached;
        }
        // All VOBs in one DVD Video Title Set (VTS_xx_1..9.VOB) share a single
        // CSS title key. Reuse any already-authenticated VOB key immediately.
        if let Some(tk) = self.vobs.iter().find_map(|v| v.cached_title_key.flatten()) {
            self.vobs[vob_idx].cached_title_key = Some(Some(tk));
            return Some(tk);
        }
        let io_dev = self.drive_io.as_ref()?;
        if !self.disc_key_attempted {
            self.disc_key_attempted = true;
            match crate::css::authenticate_disc_key(io_dev) {
                Ok(dk) => self.disc_key = Some(dk),
                Err(e) => {
                    eprintln!("DVD CSS disc key authentication failed: {e}");
                    self.auth_error = Some(e);
                }
            }
        }
        let dk = self.disc_key?;
        // Prefer VTS_xx_1.VOB (index 0, Layer 0) first because outer Layer-1
        // VOBs are far more likely to have a scratched first LBA; fall back
        // through the requested VOB and any remaining VOBs in the VTS.
        let mut order = Vec::with_capacity(self.vobs.len());
        order.push(0);
        if vob_idx != 0 {
            order.push(vob_idx);
        }
        for i in 1..self.vobs.len() {
            if i != vob_idx {
                order.push(i);
            }
        }
        let mut found = None;
        for idx in order {
            let Some(start_lba) = self.vobs[idx].physical_extents.first().map(|e| e.0) else {
                continue;
            };
            match crate::css::authenticate_title_key(io_dev, &dk, start_lba) {
                Ok(tk) => {
                    found = Some(tk);
                    break;
                }
                Err(e) => {
                    eprintln!("DVD CSS title key read failed at LBA {start_lba}: {e}");
                    self.auth_error = Some(e);
                }
            }
        }
        if let Some(tk) = found {
            for v in &mut self.vobs {
                v.cached_title_key = Some(Some(tk));
            }
        } else {
            self.vobs[vob_idx].cached_title_key = Some(None);
        }
        found
    }

    fn drive_status(&self) -> (String, Option<String>) {
        (self.drive_status.clone(), self.auth_error.clone())
    }
}

/// Select the ordered list of `(cell_index, first_sector, last_sector)` spans
/// to extract based on angle path, chapter range, and seek/duration options.
/// When `seek_ms` falls mid-cell, advances `first_sector` proportionally so
/// recovery seeks jump past mid-cell scratches instead of re-reading them.
fn select_cells(pgc: &IfoPgc, opts: &ExtractOptions) -> Vec<(usize, u32, u32)> {
    let base_indices: Vec<usize> = if let Some(ref angle_cells) = opts.angle_cells {
        angle_cells
            .iter()
            .copied()
            .filter(|&i| i < pgc.cells.len())
            .collect()
    } else {
        (0..pgc.cells.len()).collect()
    };

    let (min_cell, max_cell) = match (opts.start_chapter, opts.end_chapter) {
        (Some(sc), Some(ec)) if !pgc.program_cells.is_empty() && sc >= 1 && ec >= sc => {
            let start_idx = pgc
                .program_cells
                .get(sc - 1)
                .copied()
                .unwrap_or(1)
                .saturating_sub(1);
            let end_idx = pgc
                .program_cells
                .get(ec)
                .copied()
                .map(|next_cell| next_cell.saturating_sub(2))
                .unwrap_or_else(|| pgc.cells.len().saturating_sub(1));
            (start_idx, end_idx)
        }
        _ => (0, pgc.cells.len().saturating_sub(1)),
    };

    let mut chosen = Vec::new();
    let mut elapsed_ms = 0u64;
    let seek_ms = opts.seek_ms.unwrap_or(0);
    let mut kept_ms = 0u64;

    for idx in base_indices {
        if idx < min_cell || idx > max_cell {
            continue;
        }
        let cell = &pgc.cells[idx];
        let cell_start_ms = elapsed_ms;
        let cell_end_ms = elapsed_ms.saturating_add(cell.duration_ms);
        elapsed_ms = cell_end_ms;
        if seek_ms > 0 && cell_end_ms <= seek_ms {
            continue;
        }
        let mut first = cell.first_sector;
        let last = cell.last_sector;
        let mut eff_dur = cell.duration_ms;
        if seek_ms > cell_start_ms && cell.duration_ms > 0 && last > first {
            let into_ms = seek_ms - cell_start_ms;
            let span = u64::from(last - first);
            let offset = (span.saturating_mul(into_ms) / cell.duration_ms).min(span);
            first = first.saturating_add(offset as u32);
            eff_dur = cell.duration_ms.saturating_sub(into_ms);
        }
        chosen.push((idx, first, last));
        kept_ms = kept_ms.saturating_add(eff_dur);
        if let Some(max_ms) = opts.max_duration_ms {
            if kept_ms >= max_ms {
                break;
            }
        }
    }
    chosen
}

/// Known-plaintext fallback scan across the title: read up to `PLAINTEXT_SCAN_SECTORS`
/// sectors from `from_sector` onward (across cell boundaries), collect scrambled packs,
/// and try recovery on each one, accepting only a key that verifies on other packs.
fn scan_plaintext_title_key(
    source: &mut dyn SectorSource,
    cells: &[(usize, u32, u32)],
    from_sector: u64,
) -> R<Option<[u8; 5]>> {
    const PLAINTEXT_SCAN_SECTORS: u64 = 16384;
    const BATCH: usize = 64;
    let mut samples: Vec<[u8; SECTOR_SIZE]> = Vec::new();
    let mut buf = vec![0u8; BATCH * SECTOR_SIZE];
    let mut scanned = 0u64;
    let mut consecutive_errors = 0usize;
    let mut started = false;
    'cells: for &(_, first_sector, last_sector) in cells {
        let mut sec = (first_sector as u64).max(if started { 0 } else { from_sector });
        if sec > last_sector as u64 {
            continue;
        }
        started = true;
        while sec <= last_sector as u64 && scanned < PLAINTEXT_SCAN_SECTORS {
            let want = ((last_sector as u64 - sec + 1) as usize).min(BATCH);
            let n = match source.read_sectors(sec, want, &mut buf[..want * SECTOR_SIZE]) {
                Ok(n) if n > 0 => {
                    consecutive_errors = 0;
                    n
                }
                _ => match source.read_sectors(sec, 1, &mut buf[..SECTOR_SIZE]) {
                    Ok(1) => {
                        consecutive_errors = 0;
                        1
                    }
                    _ => {
                        consecutive_errors += 1;
                        if consecutive_errors >= 3 {
                            break 'cells;
                        }
                        sec += 1;
                        scanned += 1;
                        continue;
                    }
                },
            };
            for i in 0..n {
                let mut s = [0u8; SECTOR_SIZE];
                s.copy_from_slice(&buf[i * SECTOR_SIZE..(i + 1) * SECTOR_SIZE]);
                if sector_is_css_scrambled(&s) {
                    samples.push(s);
                }
            }
            sec += n as u64;
            scanned += n as u64;
            if samples.len() >= 512 {
                break 'cells;
            }
        }
        if scanned >= PLAINTEXT_SCAN_SECTORS {
            break;
        }
    }
    for (i, sector) in samples.iter().enumerate() {
        if let Some(tk) = crate::css::recover_title_key_from_sectors(std::slice::from_ref(sector)) {
            let mut others: Vec<[u8; SECTOR_SIZE]> = samples
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, s)| *s)
                .take(8)
                .collect();
            if others.is_empty() {
                others.push(*sector);
            }
            if crate::css::title_key_verifies(&tk, &others) {
                return Ok(Some(tk));
            }
        }
    }
    Ok(None)
}

/// Core pure-Rust VOB extractor operating over any `SectorSource`.
/// Handles bulk reads, single-sector retry, skip/splice on bad sectors, CSS auth + known-plaintext
/// fallback descrambling, selected audio/subpicture filtering, and guarantees 0 scrambled packs in output.
pub fn extract_from_source(
    source: &mut dyn SectorSource,
    pgc: &IfoPgc,
    out_mpg: &Path,
    opts: &ExtractOptions,
    mut on_progress: impl FnMut(u64, u64) -> R<()>,
) -> R<ExtractStats> {
    let cells = select_cells(pgc, opts);
    if cells.is_empty() {
        return Err("No DVD cells matched the selected range".into());
    }
    let total_sectors: u64 = cells
        .iter()
        .map(|&(_, first, last)| last.saturating_sub(first) as u64 + 1)
        .sum();
    let file = File::create(out_mpg).map_err(|e| format!("Create {}: {e}", out_mpg.display()))?;
    let mut out = BufWriter::with_capacity(4 * 1024 * 1024, file);

    let mut stats = ExtractStats {
        key_method: "none".into(),
        cells_read: cells.iter().map(|&(idx, _, _)| (idx + 1) as u32).collect(),
        ..Default::default()
    };
    let mut active_title_key: Option<[u8; 5]> = None;
    let mut consecutive_skips = 0usize;
    let mut single_buf = [0u8; SECTOR_SIZE];
    let mut processed_sectors = 0u64;

    // Double-buffered pipelined extraction: the reader thread continuously
    // saturates a 16x optical drive with 1 MB reads into recycled buffers while
    // a dedicated writer thread performs CSS descrambling, stream filtering,
    // and 4 MB buffered writes to `feature.mpg` concurrently.
    struct WriteChunk {
        buf: Vec<u8>,
        len: usize,
        title_key: Option<[u8; 5]>,
        flush_after: bool,
    }
    struct WriterStats {
        descrambled_sectors: u64,
        scrambled_remaining: u64,
        sectors_written: u64,
        bytes_written: u64,
        audio_substreams_seen: Vec<u8>,
    }

    let (chunk_tx, chunk_rx) = std::sync::mpsc::sync_channel::<WriteChunk>(4);
    let (recycle_tx, recycle_rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(4);
    for _ in 0..4 {
        let _ = recycle_tx.send(vec![0u8; BULK_SECTORS * SECTOR_SIZE]);
    }
    let reader_recycle_tx = recycle_tx.clone();
    let writer_opts = opts.clone();

    let writer_result: R<WriterStats> = thread::scope(|scope| {
        let writer_handle = scope.spawn(move || -> R<WriterStats> {
            let mut ws = WriterStats {
                descrambled_sectors: 0,
                scrambled_remaining: 0,
                sectors_written: 0,
                bytes_written: 0,
                audio_substreams_seen: Vec::new(),
            };
            while let Ok(mut chunk) = chunk_rx.recv() {
                for sector in chunk.buf[..chunk.len].chunks_exact_mut(SECTOR_SIZE) {
                    if sector_is_css_scrambled(sector) {
                        let Some(tk) = chunk.title_key else {
                            return Err(
                                "DVD sector is CSS-scrambled and title key could not be obtained from drive or plaintext recovery"
                                    .into(),
                            );
                        };
                        let sector_array: &mut [u8; SECTOR_SIZE] = sector.try_into().unwrap();
                        if crate::css::descramble_sector(&tk, sector_array) {
                            ws.descrambled_sectors += 1;
                        }
                        if sector_is_css_scrambled(sector) {
                            ws.scrambled_remaining += 1;
                            return Err(
                                "CSS descramble invariant violated: scrambled pack remained".into(),
                            );
                        }
                    }

                    let (keep, audio_sub) = filter_pack_stream(sector, &writer_opts);
                    if !keep {
                        continue;
                    }
                    if let Some(sub) = audio_sub {
                        if !ws.audio_substreams_seen.contains(&sub) {
                            ws.audio_substreams_seen.push(sub);
                        }
                    }
                    out.write_all(sector)
                        .map_err(|e| format!("Write feature.mpg: {e}"))?;
                    ws.sectors_written += 1;
                    ws.bytes_written += SECTOR_SIZE as u64;
                }
                if chunk.flush_after {
                    out.flush().map_err(|e| format!("Flush feature.mpg: {e}"))?;
                }
                if chunk.buf.capacity() >= BULK_SECTORS * SECTOR_SIZE {
                    let _ = recycle_tx.try_send(chunk.buf);
                }
            }
            out.flush().map_err(|e| format!("Flush feature.mpg: {e}"))?;
            Ok(ws)
        });

        let mut reader_err: Option<String> = None;
        let mut initial_probe_errors: usize = 0;
        let mut window_errors: usize = 0;
        let mut window_clean_sectors: usize = 0;
        // When probing a recovery jump (fast_dead_zone_bail), start with a
        // 1-sector probe so landing inside a wide dead zone avoids 4 wasted
        // multi-second bulk bisections, then jump straight to full bulk speed
        // on the first clean sector read.
        let mut current_bulk: usize = if opts.fast_dead_zone_bail {
            1
        } else {
            BULK_SECTORS
        };
        let mut max_bulk_cap: usize = BULK_SECTORS;
        let mut clean_since_error: usize = 0;
        let mut unflushed_sectors: usize = 0;
        let mut pending_bad: Vec<u64> = Vec::new();
        'cells: for &(_, first_sector, last_sector) in &cells {
            let mut sec = first_sector as u64;
            let last = last_sector as u64;
            pending_bad.clear();
            while sec <= last {
                let remaining = (last - sec + 1) as usize;
                let chunk_want = remaining.min(current_bulk);
                let mut bulk_buf = recycle_rx
                    .recv()
                    .unwrap_or_else(|_| vec![0u8; BULK_SECTORS * SECTOR_SIZE]);
                if bulk_buf.len() < BULK_SECTORS * SECTOR_SIZE {
                    bulk_buf.resize(BULK_SECTORS * SECTOR_SIZE, 0);
                }
                let bulk_res =
                    source.read_sectors(sec, chunk_want, &mut bulk_buf[..chunk_want * SECTOR_SIZE]);
                let count = match bulk_res {
                    Ok(n) if n > 0 => {
                        consecutive_skips = 0;
                        clean_since_error = clean_since_error.saturating_add(n);
                        window_clean_sectors = window_clean_sectors.saturating_add(n);
                        if window_clean_sectors >= 512 {
                            window_errors = 0;
                            window_clean_sectors = 0;
                        }
                        if opts.fast_dead_zone_bail && current_bulk < max_bulk_cap {
                            // Graduated ramp (1 -> 16 -> 512) so an isolated
                            // readable sector inside a dead scratch zone does
                            // not trigger 4x bulk bisections, while clean
                            // chapters hit full 1 MB speed within 18 sectors.
                            if current_bulk == 1 && clean_since_error >= 2 {
                                current_bulk = 16.min(max_bulk_cap);
                            } else if current_bulk >= 16 && clean_since_error >= 18 {
                                current_bulk = max_bulk_cap;
                                clean_since_error = 0;
                            }
                        } else if current_bulk < max_bulk_cap && clean_since_error >= 256 {
                            current_bulk = (current_bulk * 2).min(max_bulk_cap);
                            clean_since_error = 0;
                        }
                        n
                    }
                    Err(e) if chunk_want > 1 => {
                        // Some USB bridges reject >128 KB transfers with InvalidInput/87/122;
                        // remember that cap permanently for this read.
                        if chunk_want > 64
                            && (e.kind() == io::ErrorKind::InvalidInput
                                || matches!(e.raw_os_error(), Some(87 | 122)))
                        {
                            max_bulk_cap = 64;
                            current_bulk = 64;
                        } else {
                            // Exponential bisection (512 -> 128 -> 32 -> 8 -> 1) isolates a
                            // scratched sector in ~4 probes instead of hammering it 400x with
                            // repeated 1 MB reads.
                            if processed_sectors < 2048 {
                                initial_probe_errors += 1;
                            }
                            window_errors += 1;
                            current_bulk = (chunk_want / 4).max(1);
                        }
                        clean_since_error = 0;
                        let _ = reader_recycle_tx.send(bulk_buf);
                        continue;
                    }
                    _ => {
                        clean_since_error = 0;
                        // Single-sector read failed. Once inside a multi-sector
                        // physical scratch, avoid redundant retries because the
                        // optical drive's own firmware already retried ~10s per
                        // call; ramp skip stride exponentially (1 -> 2 -> 4 ->
                        // 8 -> 16 -> 32) so layer-break/scratch zones cross in
                        // ~30-45s instead of stalling the USB drive for minutes.
                        let retries = if consecutive_skips == 0
                            && !(opts.fast_dead_zone_bail && processed_sectors <= 64)
                        {
                            opts.max_sector_retries
                        } else {
                            0
                        };
                        let mut got = false;
                        for attempt in 1..=retries {
                            stats.retried_sectors += 1;
                            thread::sleep(Duration::from_millis(20 * attempt as u64));
                            if let Ok(n) = source.read_sectors(sec, 1, &mut single_buf) {
                                if n == 1 {
                                    got = true;
                                    break;
                                }
                            }
                        }
                        if !got {
                            let _ = reader_recycle_tx.send(bulk_buf);
                            if processed_sectors < 2048 {
                                initial_probe_errors += 1;
                            }
                            window_errors += 1;
                            let skip_step = if opts.fast_dead_zone_bail
                                && processed_sectors <= 32
                                && consecutive_skips == 0
                            {
                                // Probe 16 sectors (32 KB) ahead so a single-sector speck at a
                                // chapter boundary still recovers, while a wide dead zone bails
                                // on the second probe (~2 drive calls instead of 10).
                                16usize
                            } else {
                                match consecutive_skips {
                                    0 => 1usize,
                                    1..=2 => 2,
                                    3..=6 => 4,
                                    7..=14 => 8,
                                    15..=30 => 16,
                                    _ => 32,
                                }
                            }
                            .min(remaining);
                            // Only queue reverse-approach optical re-reads for
                            // short scratches (<=4 sectors) outside initial
                            // dead-zone probes; never re-read a 16-sector probe
                            // skip one-by-one on a slim USB drive.
                            if skip_step <= 4
                                && !(opts.fast_dead_zone_bail && processed_sectors <= 64)
                                && pending_bad.len() + skip_step <= 16
                            {
                                for offset in 0..skip_step as u64 {
                                    pending_bad.push(sec + offset);
                                }
                            } else {
                                pending_bad.clear();
                            }
                            stats.skipped_sectors += skip_step as u64;
                            consecutive_skips += skip_step;
                            let dead_zone_hit = opts.fast_dead_zone_bail
                                && ((processed_sectors <= 64 && consecutive_skips >= 17)
                                    || (processed_sectors < 2048
                                        && (initial_probe_errors >= 4
                                            || stats.skipped_sectors >= 64)));
                            let patchy_crawl_hit = opts.fast_dead_zone_bail && window_errors >= 12;
                            if dead_zone_hit
                                || patchy_crawl_hit
                                || consecutive_skips > opts.max_consecutive_skips
                            {
                                reader_err = Some(format!(
                                    "Too many consecutive unreadable DVD sectors ({consecutive_skips}, {initial_probe_errors} probe errors) at sector {sec}"
                                ));
                                break 'cells;
                            }
                            sec += skip_step as u64;
                            processed_sectors += skip_step as u64;
                            continue;
                        }
                        consecutive_skips = 0;
                        bulk_buf[..SECTOR_SIZE].copy_from_slice(&single_buf);
                        1
                    }
                };
                // ddrescue-style reverse-approach optical re-read: right after
                // re-locking onto a clean sector past a short scratch (<=16
                // sectors), sweep the skipped sectors in reverse LBA order once
                // and emit any rescued sectors in exact ascending order BEFORE
                // the post-scratch chunk so MPEG-2 pack order stays intact.
                if !pending_bad.is_empty() {
                    let mut rescued: Vec<(u64, [u8; SECTOR_SIZE])> = Vec::new();
                    for &bad_sec in pending_bad.iter().rev() {
                        stats.retried_sectors += 1;
                        if let Ok(1) = source.read_sectors(bad_sec, 1, &mut single_buf) {
                            rescued.push((bad_sec, single_buf));
                        }
                    }
                    pending_bad.clear();
                    if !rescued.is_empty() {
                        rescued.sort_by_key(|(s, _)| *s);
                        let n_rescued = rescued.len();
                        let mut rescue_buf = Vec::with_capacity(n_rescued * SECTOR_SIZE);
                        for (_, data) in &rescued {
                            rescue_buf.extend_from_slice(data);
                        }
                        stats.rescued_sectors += n_rescued as u64;
                        stats.skipped_sectors =
                            stats.skipped_sectors.saturating_sub(n_rescued as u64);
                        if chunk_tx
                            .send(WriteChunk {
                                buf: rescue_buf,
                                len: n_rescued * SECTOR_SIZE,
                                title_key: active_title_key,
                                flush_after: true,
                            })
                            .is_err()
                        {
                            let _ = reader_recycle_tx.send(bulk_buf);
                            break 'cells;
                        }
                    }
                }
                let step = count as u64;
                let chunk_len = count * SECTOR_SIZE;
                let batch = &bulk_buf[..chunk_len];

                // If any sector in this chunk is CSS-scrambled and we don't have a title key yet,
                // acquire via drive authentication first, then fall back to known-plaintext recovery.
                if active_title_key.is_none()
                    && batch
                        .chunks_exact(SECTOR_SIZE)
                        .any(|s| sector_is_css_scrambled(s))
                {
                    let sample: Vec<[u8; SECTOR_SIZE]> = batch
                        .chunks_exact(SECTOR_SIZE)
                        .map(|s| s.try_into().unwrap())
                        .collect();
                    if let Some(tk) = source.drive_title_key(sec) {
                        if crate::css::title_key_verifies(&tk, &sample)
                            || sample
                                .iter()
                                .filter(|s| sector_is_css_scrambled(&s[..]))
                                .count()
                                < 2
                        {
                            active_title_key = Some(tk);
                            stats.key_method = "drive-auth".into();
                        } else {
                            eprintln!("DVD CSS drive title key did not verify against scrambled sectors; trying plaintext recovery");
                        }
                    }
                    if active_title_key.is_none() {
                        if let Some(tk) = crate::css::recover_title_key_from_sectors(&sample) {
                            if crate::css::title_key_verifies(&tk, &sample) {
                                active_title_key = Some(tk);
                                stats.key_method = "known-plaintext".into();
                            }
                        }
                    }
                    if active_title_key.is_none() {
                        // Scan further scrambled packs across the remaining title cells.
                        match scan_plaintext_title_key(source, &cells, sec) {
                            Ok(Some(tk)) => {
                                active_title_key = Some(tk);
                                stats.key_method = "known-plaintext".into();
                            }
                            Ok(None) => {}
                            Err(e) => {
                                reader_err = Some(e);
                                break 'cells;
                            }
                        }
                    }
                }

                unflushed_sectors += count;
                let flush_after = current_bulk < max_bulk_cap || unflushed_sectors >= 1024;
                if flush_after {
                    unflushed_sectors = 0;
                }
                if chunk_tx
                    .send(WriteChunk {
                        buf: bulk_buf,
                        len: chunk_len,
                        title_key: active_title_key,
                        flush_after,
                    })
                    .is_err()
                {
                    break 'cells;
                }

                sec += step;
                processed_sectors += step;
                if processed_sectors % 512 < step {
                    if let Err(e) = on_progress(processed_sectors, total_sectors.max(1)) {
                        reader_err = Some(e);
                        break 'cells;
                    }
                }
            }
        }
        drop(chunk_tx);
        let ws = writer_handle
            .join()
            .map_err(|_| "DVD extraction writer thread stopped unexpectedly".to_string())?;
        if let Some(err) = reader_err {
            return Err(err);
        }
        ws
    });

    let ws = match writer_result {
        Ok(ws) => ws,
        Err(err) => {
            let _ = fs::remove_file(out_mpg);
            return Err(err);
        }
    };
    stats.descrambled_sectors = ws.descrambled_sectors;
    stats.scrambled_remaining = ws.scrambled_remaining;
    stats.sectors_written = ws.sectors_written;
    stats.bytes_written = ws.bytes_written;
    stats.audio_substreams_seen = ws.audio_substreams_seen;

    let (drive_status, auth_error) = source.drive_status();
    stats.drive_status = drive_status;
    stats.auth_error = auth_error;
    on_progress(total_sectors.max(1), total_sectors.max(1))?;
    Ok(stats)
}

/// Extract a DVD title (encrypted or unencrypted) from a drive, VIDEO_TS folder, or ISO into
/// a clean, descrambled MPEG-2 PS file (`feature.mpg`) in pure Rust.
pub fn extract_vts_title(
    root: &Path,
    title_set: u8,
    pgc: &IfoPgc,
    out_mpg: &Path,
    opts: &ExtractOptions,
    on_progress: impl FnMut(u64, u64) -> R<()>,
) -> R<ExtractStats> {
    let mut source = VobFileSource::open(root, title_set)?;
    extract_from_source(&mut source, pgc, out_mpg, opts, on_progress)
}

/// Inspect an ISO9660/UDF image header (sector 16 = 32768 bytes) to extract volume label and verify DVD/ISO format.
#[allow(dead_code)]
pub fn probe_iso_volume(iso_path: &Path) -> R<String> {
    let mut f = File::open(iso_path).map_err(|e| format!("Open ISO: {e}"))?;
    f.seek(SeekFrom::Start(16 * SECTOR_SIZE as u64))
        .map_err(|e| format!("Seek ISO PVD: {e}"))?;
    let mut pvd = [0u8; SECTOR_SIZE];
    f.read_exact(&mut pvd)
        .map_err(|e| format!("Read ISO PVD: {e}"))?;
    if pvd[0] == 1 && &pvd[1..6] == b"CD001" {
        let vol = String::from_utf8_lossy(&pvd[40..72]).trim().to_string();
        return Ok(vol);
    }
    if &pvd[1..6] == b"BEA01" || &pvd[1..6] == b"NSR02" || &pvd[1..6] == b"NSR03" {
        return Ok("UDF_VOLUME".into());
    }
    Err("Not a recognized ISO9660 or UDF disc image".into())
}

/// Scan MPEG-2 PS file for elementary stream IDs (video + AC-3/LPCM/MPEG audio) and verify unscrambled.
#[allow(dead_code)]
pub fn scan_mpeg2_ps_streams(path: &Path) -> R<(bool, Vec<u8>, bool)> {
    let mut f = File::open(path).map_err(|e| format!("Open MPEG-2 PS: {e}"))?;
    let mut buf =
        vec![0u8; (2 * 1024 * 1024).min(f.metadata().map_err(|e| e.to_string())?.len() as usize)];
    f.read_exact(&mut buf).map_err(|e| e.to_string())?;
    let mut has_video = false;
    let mut audio_ids = Vec::new();
    let mut scrambled = false;
    for chunk in buf.chunks_exact(SECTOR_SIZE) {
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
    use std::collections::HashMap;

    struct MockVobSource {
        sectors: Vec<[u8; SECTOR_SIZE]>,
        drive_key: Option<[u8; 5]>,
        /// Map of sector index -> remaining failures before succeeding (usize::MAX = permanent bad sector)
        failures: HashMap<u64, usize>,
    }

    impl SectorSource for MockVobSource {
        fn read_sectors(
            &mut self,
            logical_sector: u64,
            count: usize,
            buf: &mut [u8],
        ) -> io::Result<usize> {
            for offset in 0..count {
                let s = logical_sector + offset as u64;
                if let Some(rem) = self.failures.get_mut(&s) {
                    if *rem > 0 {
                        if *rem != usize::MAX {
                            *rem -= 1;
                        }
                        return Err(io::Error::new(
                            io::ErrorKind::Other,
                            format!("simulated read error at {s}"),
                        ));
                    }
                }
            }
            let start = logical_sector as usize;
            if start >= self.sectors.len() {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "eof"));
            }
            let avail = (self.sectors.len() - start).min(count);
            for i in 0..avail {
                buf[i * SECTOR_SIZE..(i + 1) * SECTOR_SIZE]
                    .copy_from_slice(&self.sectors[start + i]);
            }
            Ok(avail)
        }

        fn drive_title_key(&mut self, _logical_sector: u64) -> Option<[u8; 5]> {
            self.drive_key
        }
    }

    fn make_pack(stream_id: u8, substream: Option<u8>, with_padding: bool) -> [u8; SECTOR_SIZE] {
        let mut s = [0u8; SECTOR_SIZE];
        s[0..4].copy_from_slice(&[0x00, 0x00, 0x01, 0xBA]);
        s[4] = 0x44;
        s[14..18].copy_from_slice(&[0x00, 0x00, 0x01, stream_id]);
        let pad_pos = if with_padding { 0x100 } else { SECTOR_SIZE };
        let pes_len = (pad_pos - 20) as u16;
        s[18..20].copy_from_slice(&pes_len.to_be_bytes());
        s[20] = 0x80;
        s[21] = 0x00;
        s[22] = 0x00;
        if let Some(sub) = substream {
            s[23] = sub;
        }
        s[0x54..0x59].copy_from_slice(&[0x21, 0x43, 0x65, 0x87, 0xA9]);
        for b in &mut s[0x80..pad_pos] {
            *b = 0x42;
        }
        if with_padding {
            let rem = (SECTOR_SIZE - pad_pos - 6) as u16;
            s[pad_pos..pad_pos + 4].copy_from_slice(&[0x00, 0x00, 0x01, 0xBE]);
            s[pad_pos + 4..pad_pos + 6].copy_from_slice(&rem.to_be_bytes());
            for b in &mut s[pad_pos + 6..SECTOR_SIZE] {
                *b = 0xFF;
            }
        }
        s
    }

    fn dummy_pgc(last_sector: u32) -> IfoPgc {
        IfoPgc {
            title_set: 1,
            pgc_number: 1,
            duration_ms: 10_000,
            cells: vec![IfoCell {
                vob_id: 1,
                cell_id: 1,
                first_sector: 0,
                last_sector,
                duration_ms: 10_000,
            }],
            program_cells: vec![1],
            audio_tracks: vec![],
        }
    }

    #[test]
    fn css_vob_extraction_descrambles_to_zero_scrambled_packs_and_handles_retry_skip_splice() {
        let title_key = [0x9A, 0x1F, 0x55, 0xC8, 0x33];
        let mut sectors = Vec::new();
        for i in 0..10 {
            let mut p = if i == 3 {
                make_pack(0xBD, Some(0x80), false) // AC-3 track 0 (keep)
            } else if i == 4 {
                make_pack(0xBD, Some(0x81), false) // AC-3 track 1 (filter out)
            } else if i == 5 {
                make_pack(0xBD, Some(0x20), false) // SPU subtitle (off by default)
            } else {
                make_pack(0xE0, None, i == 0) // video (sector 0 has padding for known-plaintext fallback)
            };
            crate::css::scramble_sector(&title_key, &mut p);
            sectors.push(p);
        }

        // Test 1: No drive key -> forces automatic known-plaintext title key recovery!
        // Sector 2 has 2 transient failures (recovered by retry); sector 7 is permanently bad (skipped & spliced).
        let mut failures = HashMap::new();
        failures.insert(2, 2);
        failures.insert(7, usize::MAX);

        let mut source = MockVobSource {
            sectors,
            drive_key: None,
            failures,
        };
        let pgc = dummy_pgc(9);
        let out_path =
            std::env::temp_dir().join(format!("disc-lib-css-test-{}.mpg", std::process::id()));
        let opts = ExtractOptions {
            keep_all_audio: false,
            selected_audio_substream: Some(0x80),
            max_sector_retries: 3,
            max_consecutive_skips: 16,
            ..Default::default()
        };

        let stats = extract_from_source(&mut source, &pgc, &out_path, &opts, |_, _| Ok(()))
            .expect("CSS extraction with retry/skip/splice must succeed");

        assert_eq!(stats.scrambled_remaining, 0);
        assert_eq!(stats.skipped_sectors, 1); // sector 7 skipped
        assert!(stats.retried_sectors >= 1); // sector 2 retried and recovered
        assert_eq!(stats.descrambled_sectors, 9); // 10 total - 1 skipped
        assert_eq!(stats.sectors_written, 7); // 9 readable - 1 filtered audio (0x81) - 1 stripped SPU (0x20)
        assert_eq!(stats.audio_substreams_seen, vec![0x80]);

        let (has_video, audio_ids, scrambled) = scan_mpeg2_ps_streams(&out_path).unwrap();
        let _ = fs::remove_file(&out_path);
        assert!(has_video);
        assert_eq!(audio_ids, vec![0x80]);
        assert!(
            !scrambled,
            "Output feature.mpg must contain 0 scrambled packs"
        );
    }

    #[test]
    fn ifo_audio_and_css_scrambling_detection() {
        let mut ifo = vec![0u8; 4096];
        ifo[0..12].copy_from_slice(b"DVDVIDEO-VTS");
        ifo[0x202..0x204].copy_from_slice(&2u16.to_be_bytes());
        ifo[0x204] = 0b000_00_1_00;
        ifo[0x205] = 5;
        ifo[0x206..0x208].copy_from_slice(b"en");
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

        let mut clear = [0u8; SECTOR_SIZE];
        clear[0..4].copy_from_slice(&[0x00, 0x00, 0x01, 0xBA]);
        clear[14..18].copy_from_slice(&[0x00, 0x00, 0x01, 0xE0]);
        clear[20] = 0x80;
        assert!(!sector_is_css_scrambled(&clear));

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
        assert_eq!(
            picked.track.role,
            crate::disc_optical::ifo::AudioRole::Normal
        );
        assert_eq!(picked.substream_id, 0x80);
    }

    #[test]
    fn bad_sector_bisection_avoids_repeated_bulk_crc_hammering() {
        // Simulate a 1024-sector title with a single scratched sector at index 400.
        // Without bisection, 512-sector bulk reads would hit sector 400 ~400 times.
        struct CountingSource {
            sectors: Vec<[u8; SECTOR_SIZE]>,
            bad_sector: u64,
            failed_reads: usize,
        }
        impl SectorSource for CountingSource {
            fn read_sectors(
                &mut self,
                logical_sector: u64,
                count: usize,
                buf: &mut [u8],
            ) -> io::Result<usize> {
                let end = logical_sector + count as u64;
                if self.bad_sector >= logical_sector && self.bad_sector < end {
                    self.failed_reads += 1;
                    return Err(io::Error::from_raw_os_error(23));
                }
                let avail = (self.sectors.len() as u64).saturating_sub(logical_sector) as usize;
                let n = count.min(avail);
                for i in 0..n {
                    buf[i * SECTOR_SIZE..(i + 1) * SECTOR_SIZE]
                        .copy_from_slice(&self.sectors[logical_sector as usize + i]);
                }
                Ok(n)
            }
        }
        let sectors: Vec<[u8; SECTOR_SIZE]> =
            (0..1024).map(|_| make_pack(0xE0, None, false)).collect();
        let mut src = CountingSource {
            sectors,
            bad_sector: 400,
            failed_reads: 0,
        };
        let pgc = dummy_pgc(1023);
        let out_path =
            std::env::temp_dir().join(format!("disc-lib-bisect-test-{}.mpg", std::process::id()));
        let opts = ExtractOptions {
            max_sector_retries: 2,
            max_consecutive_skips: 16,
            ..Default::default()
        };
        let stats = extract_from_source(&mut src, &pgc, &out_path, &opts, |_, _| Ok(()))
            .expect("bisection extraction must succeed");
        let _ = fs::remove_file(&out_path);
        assert_eq!(stats.skipped_sectors, 1);
        assert_eq!(stats.sectors_written, 1023);
        // 4 bulk bisection failures (512, 128, 32, 8) + 1 initial single-sector fail + 2 retries = 7 total!
        assert!(
            src.failed_reads <= 12,
            "bisection should isolate scratched sector in <=12 failed reads, got {}",
            src.failed_reads
        );
    }

    #[test]
    fn reverse_approach_rescues_sectors_and_preserves_order() {
        // Simulate an optical tracking servo slip on sectors 20..=22 that fails
        // on forward approach and succeeds once the drive reads past sector 22.
        struct ReverseRecoverableSource {
            sectors: Vec<[u8; SECTOR_SIZE]>,
            unlocked: bool,
        }
        impl SectorSource for ReverseRecoverableSource {
            fn read_sectors(
                &mut self,
                logical_sector: u64,
                count: usize,
                buf: &mut [u8],
            ) -> io::Result<usize> {
                let end = logical_sector + count as u64;
                if !self.unlocked && logical_sector <= 22 && end > 20 {
                    return Err(io::Error::from_raw_os_error(23));
                }
                if logical_sector >= 23 {
                    self.unlocked = true;
                }
                let avail = (self.sectors.len() as u64).saturating_sub(logical_sector) as usize;
                let n = count.min(avail);
                for i in 0..n {
                    buf[i * SECTOR_SIZE..(i + 1) * SECTOR_SIZE]
                        .copy_from_slice(&self.sectors[logical_sector as usize + i]);
                }
                Ok(n)
            }
        }
        let sectors: Vec<[u8; SECTOR_SIZE]> = (0..40u32)
            .map(|i| {
                let mut p = make_pack(0xE0, None, false);
                p[100..104].copy_from_slice(&i.to_be_bytes());
                p
            })
            .collect();
        let mut src = ReverseRecoverableSource {
            sectors,
            unlocked: false,
        };
        let pgc = dummy_pgc(39);
        let out_path = std::env::temp_dir().join(format!(
            "disc-lib-reverse-rescue-{}.mpg",
            std::process::id()
        ));
        let opts = ExtractOptions {
            max_sector_retries: 1,
            max_consecutive_skips: 16,
            ..Default::default()
        };
        let stats = extract_from_source(&mut src, &pgc, &out_path, &opts, |_, _| Ok(()))
            .expect("reverse rescue extraction must succeed");
        let bytes = fs::read(&out_path).unwrap();
        let _ = fs::remove_file(&out_path);
        assert_eq!(stats.rescued_sectors, 3);
        assert_eq!(stats.skipped_sectors, 0);
        assert_eq!(stats.sectors_written, 40);
        // Every single sector 0..40 must appear in exact ascending order!
        for i in 0..40u32 {
            let off = i as usize * SECTOR_SIZE + 100;
            let got = u32::from_be_bytes(bytes[off..off + 4].try_into().unwrap());
            assert_eq!(got, i, "sector order broken at index {i}");
        }
    }

    #[test]
    fn fast_dead_zone_bail_exits_in_two_probes_and_ramps_clean_chapters() {
        struct DeadSource {
            failed_calls: usize,
        }
        impl SectorSource for DeadSource {
            fn read_sectors(&mut self, _: u64, _: usize, _: &mut [u8]) -> io::Result<usize> {
                self.failed_calls += 1;
                Err(io::Error::from_raw_os_error(23))
            }
        }
        let mut dead = DeadSource { failed_calls: 0 };
        let pgc = dummy_pgc(1023);
        let out_path =
            std::env::temp_dir().join(format!("disc-lib-fast-bail-{}.mpg", std::process::id()));
        let opts = ExtractOptions {
            max_sector_retries: 2,
            max_consecutive_skips: 64,
            fast_dead_zone_bail: true,
            ..Default::default()
        };
        let err = extract_from_source(&mut dead, &pgc, &out_path, &opts, |_, _| Ok(()))
            .expect_err("dead zone must bail immediately");
        let _ = fs::remove_file(&out_path);
        assert!(
            err.contains("Too many consecutive unreadable DVD sectors"),
            "{err}"
        );
        assert_eq!(
            dead.failed_calls, 2,
            "fast dead-zone bail must exit in exactly 2 probes, got {}",
            dead.failed_calls
        );

        // Verify a clean chapter immediately ramps from 1-sector probe to full bulk speed.
        struct BulkTrackingSource {
            sectors: Vec<[u8; SECTOR_SIZE]>,
            max_count_seen: usize,
        }
        impl SectorSource for BulkTrackingSource {
            fn read_sectors(
                &mut self,
                sec: u64,
                count: usize,
                buf: &mut [u8],
            ) -> io::Result<usize> {
                self.max_count_seen = self.max_count_seen.max(count);
                let avail = (self.sectors.len() as u64).saturating_sub(sec) as usize;
                let n = count.min(avail);
                for i in 0..n {
                    buf[i * SECTOR_SIZE..(i + 1) * SECTOR_SIZE]
                        .copy_from_slice(&self.sectors[sec as usize + i]);
                }
                Ok(n)
            }
        }
        let mut clean = BulkTrackingSource {
            sectors: (0..1024).map(|_| make_pack(0xE0, None, false)).collect(),
            max_count_seen: 0,
        };
        let stats = extract_from_source(&mut clean, &pgc, &out_path, &opts, |_, _| Ok(()))
            .expect("clean chapter must read");
        let _ = fs::remove_file(&out_path);
        assert_eq!(stats.sectors_written, 1024);
        assert_eq!(clean.max_count_seen, BULK_SECTORS);

        // Verify an isolated lone readable sector inside a dead scratch zone
        // (like Chapter 14/17) still bails in <=3 failed probes without bulk
        // bisections or 16-sector reverse-sweep hammering!
        struct IsolatedSpeckInDeadZone {
            good_sec: u64,
            failed_calls: usize,
            max_failed_count: usize,
        }
        impl SectorSource for IsolatedSpeckInDeadZone {
            fn read_sectors(
                &mut self,
                sec: u64,
                count: usize,
                buf: &mut [u8],
            ) -> io::Result<usize> {
                if sec == self.good_sec && count == 1 {
                    buf[..SECTOR_SIZE].copy_from_slice(&make_pack(0xE0, None, false));
                    return Ok(1);
                }
                self.failed_calls += 1;
                self.max_failed_count = self.max_failed_count.max(count);
                Err(io::Error::from_raw_os_error(23))
            }
        }
        for good_sec in [0u64, 16u64] {
            let mut speck = IsolatedSpeckInDeadZone {
                good_sec,
                failed_calls: 0,
                max_failed_count: 0,
            };
            let err = extract_from_source(&mut speck, &pgc, &out_path, &opts, |_, _| Ok(()))
                .expect_err("dead zone with isolated readable sector must bail");
            let _ = fs::remove_file(&out_path);
            assert!(
                err.contains("Too many consecutive unreadable DVD sectors"),
                "{err}"
            );
            assert!(
                speck.failed_calls <= 3,
                "isolated speck at {good_sec} must bail in <=3 failed calls (no 16x reverse sweep!), got {}",
                speck.failed_calls
            );
            assert_eq!(
                speck.max_failed_count, 1,
                "isolated speck at {good_sec} must not trigger 512-sector bulk bisections, got {}",
                speck.max_failed_count
            );
        }

        // Verify a patchy dying-sector ring (where 2 out of every 3 sectors read
        // cleanly and reset consecutive_skips, like VTS_03_5.VOB Chapter 19)
        // bails cleanly after 4 CRC errors instead of crawling for days.
        struct PatchyBandSource {
            failed_calls: usize,
        }
        impl SectorSource for PatchyBandSource {
            fn read_sectors(
                &mut self,
                sec: u64,
                count: usize,
                buf: &mut [u8],
            ) -> io::Result<usize> {
                let end = sec + count as u64;
                if (sec..end).any(|s| s > 0 && s % 3 == 0) {
                    self.failed_calls += 1;
                    return Err(io::Error::from_raw_os_error(23));
                }
                for i in 0..count {
                    buf[i * SECTOR_SIZE..(i + 1) * SECTOR_SIZE]
                        .copy_from_slice(&make_pack(0xE0, None, false));
                }
                Ok(count)
            }
        }
        let mut patchy = PatchyBandSource { failed_calls: 0 };
        let err = extract_from_source(&mut patchy, &pgc, &out_path, &opts, |_, _| Ok(()))
            .expect_err("patchy dying-sector band must bail instead of crawling");
        let _ = fs::remove_file(&out_path);
        assert!(
            err.contains("Too many consecutive unreadable DVD sectors"),
            "{err}"
        );
        assert!(
            patchy.failed_calls <= 8,
            "patchy band must bail quickly, got {} failed calls",
            patchy.failed_calls
        );
    }
}
