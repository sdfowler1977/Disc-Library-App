//! Pure-Rust Matroska v4 (`.mkv`) EBML writer and streaming lossless Blu-ray
//! `.m2ts` -> `.mkv` and `.mp4` -> `.mkv` remuxer.
//!
//! Preserves original video (H.264/AVC, HEVC/H.265, MPEG-2, VC-1) with HDR/10-bit
//! EBML `Colour` metadata (`0x55B0`), all audio tracks (AC-3, E-AC-3, DTS/DTS-HD,
//! TrueHD, AAC, LPCM, MPEG audio), and all Blu-ray HDMV PGS subtitle tracks
//! (`S_HDMV/PGS`) bit-for-bit in streaming chunks with zero external binaries.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use super::mp4;
use super::profile::Colour;

type R<T> = Result<T, String>;

// ---------------------------------------------------------------------------
// EBML Variable-Length Integer (VINT) & Element Encoding
// ---------------------------------------------------------------------------

fn write_ebml_id(out: &mut Vec<u8>, id: u32) {
    if id <= 0xFF {
        out.push(id as u8);
    } else if id <= 0xFFFF {
        out.extend_from_slice(&(id as u16).to_be_bytes());
    } else if id <= 0xFF_FFFF {
        out.extend_from_slice(&id.to_be_bytes()[1..4]);
    } else {
        out.extend_from_slice(&id.to_be_bytes());
    }
}

fn write_ebml_vint_size(out: &mut Vec<u8>, size: u64) {
    if size < 0x7F {
        out.push((size as u8) | 0x80);
    } else if size < 0x3FFF {
        let v = (size as u16) | 0x4000;
        out.extend_from_slice(&v.to_be_bytes());
    } else if size < 0x1F_FFFF {
        let v = (size as u32) | 0x20_0000;
        out.extend_from_slice(&v.to_be_bytes()[1..4]);
    } else if size < 0x0FFF_FFFF {
        let v = (size as u32) | 0x1000_0000;
        out.extend_from_slice(&v.to_be_bytes());
    } else {
        let v = size | 0x0100_0000_0000_0000;
        out.extend_from_slice(&v.to_be_bytes());
    }
}

fn write_vint_track_num(out: &mut Vec<u8>, track_num: u64) {
    write_ebml_vint_size(out, track_num);
}

fn elem_bytes(id: u32, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() + 12);
    write_ebml_id(&mut out, id);
    write_ebml_vint_size(&mut out, payload.len() as u64);
    out.extend_from_slice(payload);
    out
}

fn elem_uint(id: u32, val: u64) -> Vec<u8> {
    let bytes = val.to_be_bytes();
    let first = bytes.iter().position(|&b| b != 0).unwrap_or(7);
    elem_bytes(id, &bytes[first..])
}

fn elem_f64(id: u32, val: f64) -> Vec<u8> {
    elem_bytes(id, &val.to_be_bytes())
}

fn elem_str(id: u32, val: &str) -> Vec<u8> {
    elem_bytes(id, val.as_bytes())
}

fn colour_transfer_code(name: Option<&str>) -> Option<u64> {
    match name? {
        "bt709" => Some(1),
        "bt470m" => Some(4),
        "bt470bg" => Some(5),
        "smpte170m" => Some(6),
        "smpte240m" => Some(7),
        "linear" => Some(8),
        "iec61966-2-4" => Some(13),
        "smpte2084" => Some(16),
        "arib-std-b67" => Some(18),
        _ => None,
    }
}

fn colour_primaries_code(name: Option<&str>) -> Option<u64> {
    match name? {
        "bt709" => Some(1),
        "bt470m" => Some(4),
        "bt470bg" => Some(5),
        "smpte170m" => Some(6),
        "smpte240m" => Some(7),
        "film" => Some(8),
        "bt2020" => Some(9),
        "smpte431" => Some(11),
        "smpte432" => Some(12),
        _ => None,
    }
}

fn colour_matrix_code(name: Option<&str>) -> Option<u64> {
    match name? {
        "bt709" => Some(1),
        "bt470bg" => Some(5),
        "smpte170m" => Some(6),
        "smpte240m" => Some(7),
        "bt2020nc" => Some(9),
        "bt2020c" => Some(10),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Matroska Writer API
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub enum MkvTrackKind {
    Video {
        width: u32,
        height: u32,
        default_duration_ns: u64,
        colour: Colour,
        bits_per_channel: u8,
    },
    Audio {
        sample_rate: u32,
        channels: u16,
    },
    Subtitle,
}

#[derive(Debug, Clone)]
pub struct MkvTrackSpec {
    pub track_number: u64,
    pub codec_id: String,
    pub codec_private: Vec<u8>,
    pub language: [u8; 3],
    pub name: String,
    pub default_track: bool,
    pub kind: MkvTrackKind,
}

pub struct MkvWriter {
    writer: BufWriter<File>,
    segment_data_start: u64,
    segment_size_pos: u64,
    duration_pos: u64,
    tracks_written: bool,
    current_cluster_ts: Option<u64>,
    cluster_buf: Vec<u8>,
    max_ts_ms: u64,
}

impl MkvWriter {
    pub fn create(output: &Path, title: &str, tracks: &[MkvTrackSpec]) -> R<Self> {
        let file = File::create(output)
            .map_err(|e| format!("Cannot create Matroska file {}: {e}", output.display()))?;
        let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, file);

        // 1. EBML Header (0x1A45DFA3)
        let mut ebml_body = Vec::new();
        ebml_body.extend_from_slice(&elem_uint(0x4286, 1)); // EBMLVersion
        ebml_body.extend_from_slice(&elem_uint(0x42F7, 1)); // EBMLReadVersion
        ebml_body.extend_from_slice(&elem_uint(0x42F2, 4)); // EBMLMaxIDLength
        ebml_body.extend_from_slice(&elem_uint(0x42F3, 8)); // EBMLMaxSizeLength
        ebml_body.extend_from_slice(&elem_str(0x4282, "matroska")); // DocType
        ebml_body.extend_from_slice(&elem_uint(0x4287, 4)); // DocTypeVersion
        ebml_body.extend_from_slice(&elem_uint(0x4285, 2)); // DocTypeReadVersion
        let ebml_elem = elem_bytes(0x1A45_DFA3, &ebml_body);
        writer
            .write_all(&ebml_elem)
            .map_err(|e| format!("Write EBML header: {e}"))?;

        // 2. Segment (0x18538067) with 8-byte patchable size placeholder
        writer
            .write_all(&0x1853_8067u32.to_be_bytes())
            .map_err(|e| format!("Write Segment ID: {e}"))?;
        let segment_size_pos = ebml_elem.len() as u64 + 4;
        writer
            .write_all(&[0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF])
            .map_err(|e| format!("Write Segment size: {e}"))?;
        let segment_data_start = segment_size_pos + 8;

        // 3. Info (0x1549A966) with fixed 8-byte Duration f64 placeholder
        let mut info_body = Vec::new();
        info_body.extend_from_slice(&elem_uint(0x2AD7B1, 1_000_000)); // TimestampScale = 1ms
        info_body.extend_from_slice(&elem_str(0x4D80, "Disc Library"));
        info_body.extend_from_slice(&elem_str(0x5741, "Disc Library Pure-Rust MKV Muxer"));
        if !title.is_empty() {
            info_body.extend_from_slice(&elem_str(0x7BA9, title));
        }
        // Duration element (0x4489, size 0x88 = 8 bytes f64)
        let dur_rel_offset = info_body.len() + 3; // 2-byte ID (0x4489) + 1-byte size (0x88)
        info_body.extend_from_slice(&elem_f64(0x4489, 0.0));
        let info_elem = elem_bytes(0x1549_A966, &info_body);
        let info_header_len = info_elem.len() - info_body.len();
        let duration_pos = segment_data_start + info_header_len as u64 + dur_rel_offset as u64;
        writer
            .write_all(&info_elem)
            .map_err(|e| format!("Write MKV Info: {e}"))?;

        // 4. Tracks (0x1654AE6B)
        let mut tracks_body = Vec::new();
        for tr in tracks {
            let mut entry = Vec::new();
            entry.extend_from_slice(&elem_uint(0xD7, tr.track_number)); // TrackNumber
            entry.extend_from_slice(&elem_uint(0x73C5, tr.track_number)); // TrackUID
            let track_type = match tr.kind {
                MkvTrackKind::Video { .. } => 1u64,
                MkvTrackKind::Audio { .. } => 2u64,
                MkvTrackKind::Subtitle => 17u64,
            };
            entry.extend_from_slice(&elem_uint(0x83, track_type)); // TrackType
            entry.extend_from_slice(&elem_uint(0x88, u64::from(tr.default_track))); // FlagDefault
            entry.extend_from_slice(&elem_uint(0x9C, 0)); // FlagLacing = 0
            let lang = std::str::from_utf8(&tr.language).unwrap_or("und");
            entry.extend_from_slice(&elem_str(0x22B59C, lang)); // Language
            if !tr.name.is_empty() {
                entry.extend_from_slice(&elem_str(0x536E, &tr.name)); // Name
            }
            entry.extend_from_slice(&elem_str(0x86, &tr.codec_id)); // CodecID
            if !tr.codec_private.is_empty() {
                entry.extend_from_slice(&elem_bytes(0x63A2, &tr.codec_private));
            }
            match &tr.kind {
                MkvTrackKind::Video {
                    width,
                    height,
                    default_duration_ns,
                    colour,
                    bits_per_channel,
                } => {
                    if *default_duration_ns > 0 {
                        entry.extend_from_slice(&elem_uint(0x23E383, *default_duration_ns));
                    }
                    let mut vbody = Vec::new();
                    vbody.extend_from_slice(&elem_uint(0xB0, u64::from(*width)));
                    vbody.extend_from_slice(&elem_uint(0xBA, u64::from(*height)));
                    let mut cbody = Vec::new();
                    if let Some(m) = colour_matrix_code(colour.space.as_deref()) {
                        cbody.extend_from_slice(&elem_uint(0x55B1, m));
                    }
                    if *bits_per_channel > 8 {
                        cbody.extend_from_slice(&elem_uint(0x55B2, u64::from(*bits_per_channel)));
                    }
                    if let Some(ref rng) = colour.range {
                        cbody.extend_from_slice(&elem_uint(0x55B9, if rng == "pc" { 2 } else { 1 }));
                    }
                    if let Some(t) = colour_transfer_code(colour.transfer.as_deref()) {
                        cbody.extend_from_slice(&elem_uint(0x55BA, t));
                    }
                    if let Some(p) = colour_primaries_code(colour.primaries.as_deref()) {
                        cbody.extend_from_slice(&elem_uint(0x55BB, p));
                    }
                    if !cbody.is_empty() {
                        vbody.extend_from_slice(&elem_bytes(0x55B0, &cbody));
                    }
                    entry.extend_from_slice(&elem_bytes(0xE0, &vbody));
                }
                MkvTrackKind::Audio {
                    sample_rate,
                    channels,
                } => {
                    let mut abody = Vec::new();
                    abody.extend_from_slice(&elem_f64(0xB5, f64::from((*sample_rate).max(1))));
                    abody.extend_from_slice(&elem_uint(0x9F, u64::from((*channels).max(1))));
                    entry.extend_from_slice(&elem_bytes(0xE1, &abody));
                }
                MkvTrackKind::Subtitle => {}
            }
            tracks_body.extend_from_slice(&elem_bytes(0xAE, &entry));
        }
        let tracks_elem = elem_bytes(0x1654_AE6B, &tracks_body);
        writer
            .write_all(&tracks_elem)
            .map_err(|e| format!("Write MKV Tracks: {e}"))?;

        Ok(Self {
            writer,
            segment_data_start,
            segment_size_pos,
            duration_pos,
            tracks_written: true,
            current_cluster_ts: None,
            cluster_buf: Vec::with_capacity(512 * 1024),
            max_ts_ms: 0,
        })
    }

    fn flush_cluster(&mut self) -> R<()> {
        if let Some(cluster_ts) = self.current_cluster_ts.take() {
            if !self.cluster_buf.is_empty() {
                let ts_elem = elem_uint(0xE7, cluster_ts);
                let total_len = ts_elem.len() + self.cluster_buf.len();
                let mut hdr = Vec::with_capacity(12);
                write_ebml_id(&mut hdr, 0x1F43_B675); // Cluster
                write_ebml_vint_size(&mut hdr, total_len as u64);
                self.writer
                    .write_all(&hdr)
                    .map_err(|e| format!("Write MKV Cluster header: {e}"))?;
                self.writer
                    .write_all(&ts_elem)
                    .map_err(|e| format!("Write MKV Cluster timestamp: {e}"))?;
                self.writer
                    .write_all(&self.cluster_buf)
                    .map_err(|e| format!("Write MKV Cluster data: {e}"))?;
                self.cluster_buf.clear();
            }
        }
        Ok(())
    }

    pub fn write_block(
        &mut self,
        track_number: u64,
        pts_ms: u64,
        keyframe: bool,
        payload: &[u8],
    ) -> R<()> {
        if !self.tracks_written || payload.is_empty() {
            return Ok(());
        }
        let start_new = match self.current_cluster_ts {
            None => true,
            Some(ct) => {
                pts_ms < ct
                    || pts_ms.saturating_sub(ct) >= 2000
                    || (keyframe && track_number == 1 && pts_ms.saturating_sub(ct) >= 1000)
                    || self.cluster_buf.len() >= 4 * 1024 * 1024
            }
        };
        if start_new {
            self.flush_cluster()?;
            self.current_cluster_ts = Some(pts_ms);
        }
        let cluster_ts = self.current_cluster_ts.unwrap();
        let rel = (pts_ms as i64 - cluster_ts as i64).clamp(i16::MIN as i64, i16::MAX as i64) as i16;
        let mut block = Vec::with_capacity(payload.len() + 8);
        write_vint_track_num(&mut block, track_number);
        block.extend_from_slice(&rel.to_be_bytes());
        block.push(if keyframe { 0x80 } else { 0x00 });
        block.extend_from_slice(payload);
        let elem = elem_bytes(0xA3, &block); // SimpleBlock
        self.cluster_buf.extend_from_slice(&elem);
        if pts_ms > self.max_ts_ms {
            self.max_ts_ms = pts_ms;
        }
        Ok(())
    }

    pub fn finish(mut self, total_duration_ms: Option<u64>) -> R<()> {
        self.flush_cluster()?;
        self.writer
            .flush()
            .map_err(|e| format!("Flush MKV writer: {e}"))?;
        let mut file = self
            .writer
            .into_inner()
            .map_err(|e| format!("Finalize MKV writer: {e}"))?;
        let file_end = file
            .seek(SeekFrom::End(0))
            .map_err(|e| format!("Seek MKV end: {e}"))?;
        let seg_size = file_end.saturating_sub(self.segment_data_start);
        // Patch 8-byte Segment size VINT
        file.seek(SeekFrom::Start(self.segment_size_pos))
            .map_err(|e| format!("Seek MKV Segment size: {e}"))?;
        let vint_seg = seg_size | 0x0100_0000_0000_0000;
        file.write_all(&vint_seg.to_be_bytes())
            .map_err(|e| format!("Patch MKV Segment size: {e}"))?;
        // Patch Duration f64 (ms)
        let dur_ms = total_duration_ms.unwrap_or(self.max_ts_ms.max(40)) as f64;
        file.seek(SeekFrom::Start(self.duration_pos))
            .map_err(|e| format!("Seek MKV Duration: {e}"))?;
        file.write_all(&dur_ms.to_be_bytes())
            .map_err(|e| format!("Patch MKV Duration: {e}"))?;
        file.flush().map_err(|e| format!("Flush MKV patch: {e}"))?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Annex-B H.264 / HEVC Helpers for Streaming Blu-ray .m2ts -> .mkv
// ---------------------------------------------------------------------------

fn split_annexb_nals(bytes: &[u8]) -> Vec<&[u8]> {
    let mut nals = Vec::new();
    let mut i = 0usize;
    let mut start = None;
    while i + 3 <= bytes.len() {
        let sc_len = if i + 4 <= bytes.len() && bytes[i..i + 4] == [0, 0, 0, 1] {
            4
        } else if bytes[i..i + 3] == [0, 0, 1] {
            3
        } else {
            i += 1;
            continue;
        };
        if let Some(s) = start {
            if i > s {
                nals.push(&bytes[s..i]);
            }
        }
        i += sc_len;
        start = Some(i);
    }
    if let Some(s) = start {
        if bytes.len() > s {
            nals.push(&bytes[s..]);
        }
    }
    nals
}

fn annexb_to_length_prefixed(bytes: &[u8], is_hevc: bool) -> (Vec<u8>, bool, Option<Vec<u8>>, Option<Vec<u8>>, Option<Vec<u8>>) {
    let mut out = Vec::with_capacity(bytes.len() + 32);
    let mut is_key = false;
    let mut sps: Option<Vec<u8>> = None;
    let mut pps: Option<Vec<u8>> = None;
    let mut vps: Option<Vec<u8>> = None;
    for nal in split_annexb_nals(bytes) {
        if nal.is_empty() {
            continue;
        }
        if is_hevc {
            let nt = (nal[0] >> 1) & 0x3F;
            match nt {
                32 => vps = Some(nal.to_vec()),
                33 => sps = Some(nal.to_vec()),
                34 => pps = Some(nal.to_vec()),
                16..=21 => is_key = true, // BLA/IDR/CRA
                _ => {}
            }
        } else {
            let nt = nal[0] & 0x1F;
            match nt {
                7 => sps = Some(nal.to_vec()),
                8 => pps = Some(nal.to_vec()),
                5 => is_key = true, // IDR
                _ => {}
            }
        }
        out.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        out.extend_from_slice(nal);
    }
    (out, is_key, vps, sps, pps)
}

fn build_avcc_record(sps: &[u8], pps: &[u8]) -> Vec<u8> {
    if sps.len() < 4 {
        return Vec::new();
    }
    let mut avcc = Vec::with_capacity(11 + sps.len() + pps.len());
    avcc.push(1);
    avcc.push(sps[1]);
    avcc.push(sps[2]);
    avcc.push(sps[3]);
    avcc.push(0xFF); // 4-byte NALU lengths
    avcc.push(0xE1); // 1 SPS
    avcc.extend_from_slice(&(sps.len() as u16).to_be_bytes());
    avcc.extend_from_slice(sps);
    avcc.push(1); // 1 PPS
    avcc.extend_from_slice(&(pps.len() as u16).to_be_bytes());
    avcc.extend_from_slice(pps);
    avcc
}

fn parse_pes_pts_and_payload(pes: &[u8]) -> Option<(Option<u64>, &[u8])> {
    if pes.len() < 9 || pes[..3] != [0, 0, 1] {
        return None;
    }
    let flags2 = pes[7];
    let hdr_len = pes[8] as usize;
    let payload_start = 9 + hdr_len;
    if payload_start > pes.len() {
        return None;
    }
    let pts = if (flags2 & 0x80) != 0 && hdr_len >= 5 && pes.len() >= 14 {
        let p = &pes[9..14];
        let v = ((u64::from(p[0] & 0x0E)) << 29)
            | (u64::from(p[1]) << 22)
            | ((u64::from(p[2] & 0xFE)) << 14)
            | (u64::from(p[3]) << 7)
            | (u64::from(p[4]) >> 1);
        Some(v)
    } else {
        None
    };
    let pes_len = u16::from_be_bytes([pes[4], pes[5]]) as usize;
    let end = if pes_len == 0 {
        pes.len()
    } else {
        (6 + pes_len).min(pes.len())
    };
    if end < payload_start {
        return None;
    }
    Some((pts, &pes[payload_start..end]))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TsStreamKind {
    Mpeg2,
    H264,
    Hevc,
    Vc1,
    Ac3,
    Eac3,
    TrueHd,
    Dts,
    Aac,
    Lpcm,
    MpegAudio,
    Pgs,
}

impl TsStreamKind {
    fn is_video(self) -> bool {
        matches!(self, Self::Mpeg2 | Self::H264 | Self::Hevc | Self::Vc1)
    }
    fn is_subtitle(self) -> bool {
        matches!(self, Self::Pgs)
    }
    fn mkv_codec_id(self) -> &'static str {
        match self {
            Self::Mpeg2 => "V_MPEG2",
            Self::H264 => "V_MPEG4/ISO/AVC",
            Self::Hevc => "V_MPEGH/ISO/HEVC",
            Self::Vc1 => "V_MS/VFW/FOURCC",
            Self::Ac3 => "A_AC3",
            Self::Eac3 => "A_EAC3",
            Self::TrueHd => "A_TRUEHD",
            Self::Dts => "A_DTS",
            Self::Aac => "A_AAC",
            Self::Lpcm => "A_PCM/INT/LIT",
            Self::MpegAudio => "A_MPEG/L2",
            Self::Pgs => "S_HDMV/PGS",
        }
    }
}

struct TsTrackMeta {
    pid: u16,
    kind: TsStreamKind,
    language: [u8; 3],
    track_number: u64,
}

fn parse_pmt_streams(table: &[u8]) -> Vec<(u16, TsStreamKind, [u8; 3])> {
    let mut out = Vec::new();
    if table.len() < 16 || table[0] != 2 || (table[5] & 1) == 0 {
        return out;
    }
    let info_len = (usize::from(table[10] & 0x0F) << 8) | usize::from(table[11]);
    let mut pos = 12 + info_len;
    while pos + 5 <= table.len().saturating_sub(4) {
        let stype = table[pos];
        let pid = (u16::from(table[pos + 1] & 0x1F) << 8) | u16::from(table[pos + 2]);
        let dlen = (usize::from(table[pos + 3] & 0x0F) << 8) | usize::from(table[pos + 4]);
        let end = pos + 5 + dlen;
        if end > table.len().saturating_sub(4) {
            break;
        }
        let mut kind = match stype {
            0x01 | 0x02 => Some(TsStreamKind::Mpeg2),
            0x1B => Some(TsStreamKind::H264),
            0x24 => Some(TsStreamKind::Hevc),
            0xEA => Some(TsStreamKind::Vc1),
            0x03 | 0x04 => Some(TsStreamKind::MpegAudio),
            0x0F | 0x11 => Some(TsStreamKind::Aac),
            0x80 => Some(TsStreamKind::Lpcm),
            0x81 => Some(TsStreamKind::Ac3),
            0x82 | 0x85 | 0x86 => Some(TsStreamKind::Dts),
            0x83 => Some(TsStreamKind::TrueHd),
            0x84 | 0x87 => Some(TsStreamKind::Eac3),
            0x90 => Some(TsStreamKind::Pgs),
            _ => None,
        };
        let mut lang = *b"und";
        let mut d = pos + 5;
        while d + 2 <= end {
            let next = d + 2 + usize::from(table[d + 1]);
            if next > end {
                break;
            }
            if table[d] == 0x0A && next >= d + 5 {
                lang.copy_from_slice(&table[d + 2..d + 5]);
            }
            if stype == 0x06 && matches!(table[d], 0x6A | 0x81) {
                kind = Some(TsStreamKind::Ac3);
            }
            d = next;
        }
        if let Some(k) = kind {
            out.push((pid, k, lang));
        }
        pos = end;
    }
    out
}

/// Streams a Blu-ray `.m2ts` or MPEG-TS file directly into a lossless Matroska
/// (`.mkv`) file, preserving video, all audio tracks, HDR/10-bit colour metadata,
/// and all Blu-ray HDMV PGS subtitle tracks (`S_HDMV/PGS`) without re-encoding.
pub fn remux_transport_to_mkv(
    source: &Path,
    output: &Path,
    title: &str,
    colour: &Colour,
    width_hint: u32,
    height_hint: u32,
    fps_hint: (u32, u32),
    bits_per_channel: u8,
    mut progress: impl FnMut(f32) -> R<()>,
) -> R<(u64, u64)> {
    let total_bytes = std::fs::metadata(source)
        .map_err(|e| format!("Stat {}: {e}", source.display()))?
        .len();
    let mut head_file = File::open(source).map_err(|e| format!("Open {}: {e}", source.display()))?;
    let probe_len = (total_bytes as usize).min(8 * 1024 * 1024);
    let mut probe_buf = vec![0u8; probe_len];
    head_file
        .read_exact(&mut probe_buf)
        .map_err(|e| format!("Read transport header: {e}"))?;
    drop(head_file);

    let (pkt_size, pkt_prefix) = super::transport::packet_layout(&probe_buf)
        .ok_or("Invalid MPEG transport packet sync")?;

    // Pass 1 (bounded 8 MB head): discover PAT, PMT, stream PIDs, H.264/HEVC CodecPrivate, and first PTS.
    let mut pmt_pid: Option<u16> = None;
    let mut discovered: BTreeMap<u16, (TsStreamKind, [u8; 3])> = BTreeMap::new();
    let mut head_pes: BTreeMap<u16, Vec<u8>> = BTreeMap::new();
    let mut first_pts_90k: Option<u64> = None;
    let mut avcc_sps: Option<Vec<u8>> = None;
    let mut avcc_pps: Option<Vec<u8>> = None;
    let mut detected_w = width_hint;
    let mut detected_h = height_hint;

    for pkt in probe_buf.chunks_exact(pkt_size) {
        let p = &pkt[pkt_prefix..pkt_prefix + 188];
        if p[0] != 0x47 || (p[1] & 0x80) != 0 {
            continue;
        }
        let pid = (u16::from(p[1] & 0x1F) << 8) | u16::from(p[2]);
        let start = (p[1] & 0x40) != 0;
        let ctrl = (p[3] >> 4) & 3;
        if (ctrl & 1) == 0 {
            continue;
        }
        let off = if (ctrl & 2) != 0 {
            5 + usize::from(p[4])
        } else {
            4
        };
        let Some(payload) = p.get(off..) else {
            continue;
        };
        if pid == 0 && start && payload.len() >= 13 {
            let ptr = usize::from(payload[0]);
            if let Some(sec) = payload.get(1 + ptr..) {
                if sec.len() >= 12 && sec[0] == 0 {
                    let slen = ((usize::from(sec[1] & 0x0F) << 8) | usize::from(sec[2])) + 3;
                    let end = slen.min(sec.len()).saturating_sub(4);
                    for entry in sec[8..end].chunks_exact(4) {
                        if u16::from_be_bytes([entry[0], entry[1]]) != 0 {
                            pmt_pid = Some((u16::from(entry[2] & 0x1F) << 8) | u16::from(entry[3]));
                            break;
                        }
                    }
                }
            }
        } else if Some(pid) == pmt_pid && start && payload.len() >= 17 {
            let ptr = usize::from(payload[0]);
            if let Some(sec) = payload.get(1 + ptr..) {
                let slen = ((usize::from(sec[1] & 0x0F) << 8) | usize::from(sec[2])) + 3;
                if slen <= sec.len() {
                    for (spid, kind, lang) in parse_pmt_streams(&sec[..slen]) {
                        discovered.entry(spid).or_insert((kind, lang));
                    }
                }
            }
        } else if let Some(&(kind, _)) = discovered.get(&pid) {
            if start {
                if let Some(prev) = head_pes.remove(&pid) {
                    if let Some((pts, body)) = parse_pes_pts_and_payload(&prev) {
                        if let Some(t) = pts {
                            first_pts_90k = Some(first_pts_90k.map_or(t, |cur| cur.min(t)));
                        }
                        if kind == TsStreamKind::H264 && (avcc_sps.is_none() || avcc_pps.is_none()) {
                            let (_, _, _, sps, pps) = annexb_to_length_prefixed(body, false);
                            if let Some(s) = sps {
                                avcc_sps = Some(s);
                            }
                            if let Some(pp) = pps {
                                avcc_pps = Some(pp);
                            }
                        }
                    }
                }
                head_pes.insert(pid, payload.to_vec());
            } else if let Some(cur) = head_pes.get_mut(&pid) {
                cur.extend_from_slice(payload);
            }
        }
    }
    for (pid, prev) in head_pes {
        if let Some(&(kind, _)) = discovered.get(&pid) {
            if let Some((pts, body)) = parse_pes_pts_and_payload(&prev) {
                if let Some(t) = pts {
                    first_pts_90k = Some(first_pts_90k.map_or(t, |cur| cur.min(t)));
                }
                if kind == TsStreamKind::H264 && (avcc_sps.is_none() || avcc_pps.is_none()) {
                    let (_, _, _, sps, pps) = annexb_to_length_prefixed(body, false);
                    if let Some(s) = sps {
                        avcc_sps = Some(s);
                    }
                    if let Some(pp) = pps {
                        avcc_pps = Some(pp);
                    }
                }
            }
        }
    }

    if discovered.is_empty() {
        return Err("Transport stream has no discoverable tracks for MKV remux".into());
    }

    let avcc_private = match (avcc_sps.as_deref(), avcc_pps.as_deref()) {
        (Some(s), Some(p)) => {
            let rec = build_avcc_record(s, p);
            if (detected_w == 0 || detected_h == 0) && !rec.is_empty() {
                if let Ok(dec) = super::h264::BaselineH264Decoder::from_avcc(&rec) {
                    detected_w = dec.width() as u32;
                    detected_h = dec.height() as u32;
                }
            }
            rec
        }
        _ => Vec::new(),
    };

    // Order tracks: video first (track 1), then audio, then PGS subtitles.
    let mut ordered: Vec<(u16, TsStreamKind, [u8; 3])> = discovered
        .into_iter()
        .map(|(pid, (k, l))| (pid, k, l))
        .collect();
    ordered.sort_by_key(|(pid, k, _)| {
        let rank = if k.is_video() {
            0
        } else if !k.is_subtitle() {
            1
        } else {
            2
        };
        (rank, *pid)
    });

    let mut metas = Vec::new();
    let mut specs = Vec::new();
    let mut first_audio_marked = false;
    let default_dur_ns = if fps_hint.0 > 0 && fps_hint.1 > 0 {
        (1_000_000_000u64 * u64::from(fps_hint.1)) / u64::from(fps_hint.0)
    } else {
        41_708_333 // 23.976 fps
    };
    for (i, (pid, kind, lang)) in ordered.into_iter().enumerate() {
        let track_number = (i + 1) as u64;
        metas.push(TsTrackMeta {
            pid,
            kind,
            language: lang,
            track_number,
        });
        let (mkv_kind, default_track, codec_private, name) = if kind.is_video() {
            (
                MkvTrackKind::Video {
                    width: detected_w.max(16),
                    height: detected_h.max(16),
                    default_duration_ns: default_dur_ns,
                    colour: colour.clone(),
                    bits_per_channel,
                },
                true,
                if kind == TsStreamKind::H264 {
                    avcc_private.clone()
                } else {
                    Vec::new()
                },
                "Original Video".to_owned(),
            )
        } else if kind.is_subtitle() {
            (
                MkvTrackKind::Subtitle,
                false,
                Vec::new(),
                "Blu-ray PGS".to_owned(),
            )
        } else {
            let def = !first_audio_marked;
            first_audio_marked = true;
            (
                MkvTrackKind::Audio {
                    sample_rate: 48_000,
                    channels: if matches!(kind, TsStreamKind::Ac3 | TsStreamKind::Dts | TsStreamKind::TrueHd | TsStreamKind::Eac3) {
                        6
                    } else {
                        2
                    },
                },
                def,
                Vec::new(),
                format!("Original {}", kind.mkv_codec_id().trim_start_matches("A_")),
            )
        };
        specs.push(MkvTrackSpec {
            track_number,
            codec_id: kind.mkv_codec_id().to_owned(),
            codec_private,
            language: lang,
            name,
            default_track,
            kind: mkv_kind,
        });
    }

    let pid_map: BTreeMap<u16, (u64, TsStreamKind)> = metas
        .iter()
        .map(|m| (m.pid, (m.track_number, m.kind)))
        .collect();
    let mut mkv = MkvWriter::create(output, title, &specs)?;

    // Pass 2 (streaming 4 MB chunks): copy every video, audio, and PGS Display Set cleanly.
    let mut reader = BufReader::with_capacity(4 * 1024 * 1024, File::open(source).map_err(|e| e.to_string())?);
    let mut chunk = vec![0u8; pkt_size * 20_000]; // ~3.84 MB exact packet multiple
    let mut pending: BTreeMap<u16, Vec<u8>> = BTreeMap::new();
    let mut pgs_assemblers: BTreeMap<u16, crate::pgs_subtitles::PgsAssembler> = BTreeMap::new();
    let mut last_pts_ms: BTreeMap<u16, u64> = BTreeMap::new();
    let mut video_frames = 0u64;
    let mut bytes_read = 0u64;
    let origin_90k = first_pts_90k.unwrap_or(0);

    let flush_pes = |pid: u16,
                         pes: &[u8],
                         mkv: &mut MkvWriter,
                         pgs_assemblers: &mut BTreeMap<u16, crate::pgs_subtitles::PgsAssembler>,
                         last_pts_ms: &mut BTreeMap<u16, u64>,
                         video_frames: &mut u64|
     -> R<()> {
        let Some(&(track_num, kind)) = pid_map.get(&pid) else {
            return Ok(());
        };
        let Some((pts_opt, payload)) = parse_pes_pts_and_payload(pes) else {
            return Ok(());
        };
        let pts_ms = match pts_opt {
            Some(p) => p.saturating_sub(origin_90k) / 90,
            None => *last_pts_ms.get(&pid).unwrap_or(&0),
        };
        last_pts_ms.insert(pid, pts_ms);
        if payload.is_empty() {
            return Ok(());
        }
        match kind {
            TsStreamKind::H264 | TsStreamKind::Hevc => {
                let (lp, is_key, _, _, _) =
                    annexb_to_length_prefixed(payload, kind == TsStreamKind::Hevc);
                if !lp.is_empty() {
                    mkv.write_block(track_num, pts_ms, is_key, &lp)?;
                    *video_frames += 1;
                }
            }
            TsStreamKind::Mpeg2 | TsStreamKind::Vc1 => {
                let is_key = payload.windows(4).any(|w| w == [0, 0, 1, 0xB3]);
                mkv.write_block(track_num, pts_ms, is_key, payload)?;
                *video_frames += 1;
            }
            TsStreamKind::Pgs => {
                let asm = pgs_assemblers.entry(pid).or_default();
                let before = asm.sets.len();
                asm.push_pes_payload(pts_ms, payload);
                for ds in &asm.sets[before..] {
                    mkv.write_block(track_num, ds.pts_ms, true, &ds.raw_segments)?;
                }
            }
            _ => {
                mkv.write_block(track_num, pts_ms, true, payload)?;
            }
        }
        Ok(())
    };

    loop {
        let mut filled = 0usize;
        while filled < chunk.len() {
            let n = reader
                .read(&mut chunk[filled..])
                .map_err(|e| format!("Read transport stream: {e}"))?;
            if n == 0 {
                break;
            }
            filled += n;
        }
        if filled < pkt_size {
            break;
        }
        let aligned = (filled / pkt_size) * pkt_size;
        for pkt in chunk[..aligned].chunks_exact(pkt_size) {
            let p = &pkt[pkt_prefix..pkt_prefix + 188];
            if p[0] != 0x47 || (p[1] & 0x80) != 0 {
                continue;
            }
            let pid = (u16::from(p[1] & 0x1F) << 8) | u16::from(p[2]);
            if !pid_map.contains_key(&pid) {
                continue;
            }
            let start = (p[1] & 0x40) != 0;
            let ctrl = (p[3] >> 4) & 3;
            if (ctrl & 1) == 0 {
                continue;
            }
            let off = if (ctrl & 2) != 0 {
                5 + usize::from(p[4])
            } else {
                4
            };
            let Some(payload) = p.get(off..) else {
                continue;
            };
            if start {
                if let Some(prev) = pending.remove(&pid) {
                    flush_pes(
                        pid,
                        &prev,
                        &mut mkv,
                        &mut pgs_assemblers,
                        &mut last_pts_ms,
                        &mut video_frames,
                    )?;
                }
                pending.insert(pid, payload.to_vec());
            } else if let Some(cur) = pending.get_mut(&pid) {
                cur.extend_from_slice(payload);
            }
        }
        bytes_read += aligned as u64;
        if total_bytes > 0 {
            progress((bytes_read as f32 / total_bytes as f32).clamp(0.0, 0.99))?;
        }
    }
    for (pid, prev) in pending {
        flush_pes(
            pid,
            &prev,
            &mut mkv,
            &mut pgs_assemblers,
            &mut last_pts_ms,
            &mut video_frames,
        )?;
    }

    let dur_ms = mkv.max_ts_ms.saturating_add(default_dur_ns / 1_000_000);
    mkv.finish(Some(dur_ms))?;
    progress(1.0)?;
    Ok((video_frames, dur_ms))
}

/// Losslessly remuxes an MP4 file into a Matroska (`.mkv`) file without re-encoding.
pub fn remux_mp4_to_mkv(
    source: &Path,
    output: &Path,
    title: &str,
    colour: &Colour,
    mut progress: impl FnMut(f32) -> R<()>,
) -> R<(u64, u64)> {
    let tracks = mp4::read_tracks(source)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("MP4 source has no video track")?;
    let default_dur_ns = if video.timescale > 0 && video.sample_delta > 0 {
        (1_000_000_000u64 * u64::from(video.sample_delta)) / u64::from(video.timescale)
    } else {
        41_708_333
    };
    let mut specs = Vec::new();
    let mut track_map = Vec::new();
    for (idx, tr) in tracks.iter().enumerate() {
        let track_number = (specs.len() + 1) as u64;
        if tr.is_video() {
            specs.push(MkvTrackSpec {
                track_number,
                codec_id: "V_MPEG4/ISO/AVC".into(),
                codec_private: tr.avcc_record.clone(),
                language: *b"und",
                name: "Video".into(),
                default_track: true,
                kind: MkvTrackKind::Video {
                    width: tr.width,
                    height: tr.height,
                    default_duration_ns: default_dur_ns,
                    colour: colour.clone(),
                    bits_per_channel: 8,
                },
            });
            track_map.push((idx, track_number));
        } else if tr.is_audio() {
            let (codec_id, private) = if tr.is_ac3 {
                ("A_AC3".into(), Vec::new())
            } else {
                ("A_AAC".into(), tr.audio_specific_config.to_vec())
            };
            specs.push(MkvTrackSpec {
                track_number,
                codec_id,
                codec_private: private,
                language: *b"und",
                name: "Audio".into(),
                default_track: track_number == 2,
                kind: MkvTrackKind::Audio {
                    sample_rate: tr.sample_rate.max(1),
                    channels: tr.channels.max(1),
                },
            });
            track_map.push((idx, track_number));
        }
    }
    let mut mkv = MkvWriter::create(output, title, &specs)?;
    let mut file = File::open(source).map_err(|e| format!("Open MP4: {e}"))?;
    let total_samples: usize = track_map
        .iter()
        .map(|&(idx, _)| tracks[idx].sizes.len())
        .sum();
    let mut done = 0usize;
    // Collect (pts_ms, track_idx, mkv_track_num, sample_idx, keyframe) and interleave in PTS order.
    let mut events: Vec<(u64, usize, u64, usize, bool)> = Vec::with_capacity(total_samples);
    for &(idx, tnum) in &track_map {
        let tr = &tracks[idx];
        let ts_scale = u64::from(tr.timescale.max(1));
        let delta = u64::from(tr.sample_delta.max(1));
        for s in 0..tr.sizes.len() {
            let pts_ms = (s as u64 * delta * 1000) / ts_scale;
            let key = !tr.is_video()
                || tr.sync_samples.is_empty()
                || tr.sync_samples.contains(&((s + 1) as u32));
            events.push((pts_ms, idx, tnum, s, key));
        }
    }
    events.sort_by_key(|e| (e.0, e.2));
    for (pts_ms, idx, tnum, s, key) in events {
        let bytes = mp4::read_sample(&mut file, &tracks[idx], s)?;
        mkv.write_block(tnum, pts_ms, key, &bytes)?;
        done += 1;
        if done % 512 == 0 && total_samples > 0 {
            progress(done as f32 / total_samples as f32)?;
        }
    }
    let frames = video.sizes.len() as u64;
    let dur_ms = mkv.max_ts_ms.saturating_add(default_dur_ns / 1_000_000);
    mkv.finish(Some(dur_ms))?;
    progress(1.0)?;
    Ok((frames, dur_ms))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_pipeline::containers;
    use crate::media_pipeline::profile;

    #[test]
    fn mkv_writer_preserves_4k_hdr_10bit_audio_and_bluray_pgs_subtitles() {
        let dir = crate::media_pipeline::scratch_dir("mkv-writer", "uhd-pgs");
        let path = dir.join("sample.mkv");
        let colour = Colour {
            transfer: Some("smpte2084".into()),
            primaries: Some("bt2020".into()),
            space: Some("bt2020nc".into()),
            range: Some("tv".into()),
        };
        let specs = vec![
            MkvTrackSpec {
                track_number: 1,
                codec_id: "V_MPEGH/ISO/HEVC".into(),
                codec_private: vec![1, 2, 3, 4],
                language: *b"und",
                name: "4K HDR".into(),
                default_track: true,
                kind: MkvTrackKind::Video {
                    width: 3840,
                    height: 2160,
                    default_duration_ns: 41_708_333,
                    colour: colour.clone(),
                    bits_per_channel: 10,
                },
            },
            MkvTrackSpec {
                track_number: 2,
                codec_id: "A_TRUEHD".into(),
                codec_private: Vec::new(),
                language: *b"eng",
                name: "English TrueHD".into(),
                default_track: true,
                kind: MkvTrackKind::Audio {
                    sample_rate: 48_000,
                    channels: 8,
                },
            },
            MkvTrackSpec {
                track_number: 3,
                codec_id: "S_HDMV/PGS".into(),
                codec_private: Vec::new(),
                language: *b"eng",
                name: "English PGS".into(),
                default_track: false,
                kind: MkvTrackKind::Subtitle,
            },
        ];
        let mut mkv = MkvWriter::create(&path, "Test UHD Blu-ray", &specs).expect("create mkv");
        for i in 0..5u64 {
            mkv.write_block(1, i * 42, i == 0, &[0, 0, 0, 4, 0x26, 0x01, 0xAA, 0xBB])
                .expect("video block");
            mkv.write_block(2, i * 42, true, &[0x0B, 0x77, 0x11, 0x22])
                .expect("audio block");
        }
        // Write a Blu-ray PGS Display Set block (PCS + END)
        mkv.write_block(3, 84, true, &[0x16, 0x00, 0x0B, 0x0F, 0x00, 0x08, 0x70, 0, 0, 0, 0x80, 0, 0, 0, 0x80, 0x00, 0x00])
            .expect("pgs block");
        mkv.finish(Some(210)).expect("finish mkv");

        let prof = profile::profile(&path).expect("profile mkv");
        assert_eq!(prof.width, 3840);
        assert_eq!(prof.height, 2160);
        assert_eq!(prof.video, "hevc");
        assert_eq!(prof.audio_tracks, 1);
        assert_eq!(prof.subtitles, 1);
        assert!(prof.colour.hdr());
        assert_eq!(prof.format, "yuv420p10le");
        assert_eq!(containers::count_matroska_video_frames(&path).unwrap(), 5);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn remux_transport_to_mkv_preserves_video_audio_and_bluray_pgs_end_to_end() {
        let dir = crate::media_pipeline::scratch_dir("mkv-ts", "bdmv-pgs");
        let ts_path = dir.join("00001.m2ts");
        let mkv_path = dir.join("movie.mkv");

        let make_bdav = |pid: u16, start: bool, cc: u8, payload: &[u8]| -> [u8; 192] {
            let mut pkt = [0xFFu8; 192];
            pkt[0..4].copy_from_slice(&0u32.to_be_bytes());
            pkt[4] = 0x47;
            pkt[5] = ((pid >> 8) as u8 & 0x1F) | if start { 0x40 } else { 0 };
            pkt[6] = pid as u8;
            let pad = 184usize.saturating_sub(payload.len());
            if pad == 0 {
                pkt[7] = 0x10 | (cc & 0x0F);
                pkt[8..8 + payload.len()].copy_from_slice(payload);
            } else {
                pkt[7] = 0x30 | (cc & 0x0F);
                pkt[8] = (pad - 1) as u8;
                if pad > 1 {
                    pkt[9] = 0;
                }
                let off = 8 + pad;
                pkt[off..off + payload.len()].copy_from_slice(payload);
            }
            pkt
        };
        let make_pes = |stream_id: u8, pts_90k: u64, body: &[u8]| -> Vec<u8> {
            let mut pes = Vec::with_capacity(14 + body.len());
            pes.extend_from_slice(&[0, 0, 1, stream_id, 0, 0, 0x80, 0x80, 5]);
            pes.push(0x21 | (((pts_90k >> 30) as u8 & 0x07) << 1));
            pes.push((pts_90k >> 22) as u8);
            pes.push(0x01 | (((pts_90k >> 15) as u8 & 0x7F) << 1));
            pes.push((pts_90k >> 7) as u8);
            pes.push(0x01 | (((pts_90k as u8) & 0x7F) << 1));
            pes.extend_from_slice(body);
            pes
        };

        // PAT (PID 0 -> PMT PID 0x0100)
        let mut pat = vec![0u8]; // pointer field
        pat.extend_from_slice(&[0x00, 0xB0, 0x0D, 0x00, 0x01, 0xC1, 0x00, 0x00, 0x00, 0x01, 0xE1, 0x00, 0, 0, 0, 0]);
        // PMT (PID 0x0100 -> H.264 0x1011, AC-3 0x1100 eng, Blu-ray PGS 0x1200 eng)
        let mut pmt = vec![0u8];
        let mut sec = vec![0x02, 0xB0, 0x00, 0x00, 0x01, 0xC1, 0x00, 0x00, 0xF0, 0x11, 0xF0, 0x00];
        // Video 0x1B on PID 0x1011
        sec.extend_from_slice(&[0x1B, 0xF0, 0x11, 0xF0, 0x00]);
        // Audio 0x81 (AC-3) on PID 0x1100 with ISO-639-2 descriptor 'eng'
        sec.extend_from_slice(&[0x81, 0xF1, 0x00, 0xF0, 0x06, 0x0A, 0x04, b'e', b'n', b'g', 0x00]);
        // Subtitle 0x90 (HDMV PGS) on PID 0x1200 with ISO-639-2 descriptor 'eng'
        sec.extend_from_slice(&[0x90, 0xF2, 0x00, 0xF0, 0x06, 0x0A, 0x04, b'e', b'n', b'g', 0x00]);
        sec.extend_from_slice(&[0, 0, 0, 0]); // CRC placeholder
        let sec_len = (sec.len() - 3) as u16;
        sec[1] = 0xB0 | ((sec_len >> 8) as u8 & 0x0F);
        sec[2] = sec_len as u8;
        pmt.extend_from_slice(&sec);

        let mut ts = Vec::new();
        ts.extend_from_slice(&make_bdav(0, true, 0, &pat));
        ts.extend_from_slice(&make_bdav(0x0100, true, 0, &pmt));
        // Minimal Annex-B H.264 SPS + PPS + IDR frames + AC-3 + PGS Display Set
        let annexb_key = [
            0, 0, 0, 1, 0x67, 0x42, 0xC0, 0x1E, 0xD9, 0x00, 0xA0, 0x47,
            0, 0, 0, 1, 0x68, 0xCE, 0x3C, 0x80,
            0, 0, 0, 1, 0x65, 0x88, 0x84, 0x00,
        ];
        for i in 0..4u64 {
            let pts = 90_000 + i * 3750;
            let vpes = make_pes(0xE0, pts, &annexb_key);
            ts.extend_from_slice(&make_bdav(0x1011, true, i as u8, &vpes));
            let apes = make_pes(0xBD, pts, &[0x0B, 0x77, 0x00, 0x00, 0x10, 0x00]);
            ts.extend_from_slice(&make_bdav(0x1100, true, i as u8, &apes));
        }
        let pgs_ds = [0x16, 0x00, 0x0B, 0x07, 0x80, 0x04, 0x38, 0, 0, 0, 0x80, 0, 0, 0, 0x80, 0x00, 0x00];
        let spes = make_pes(0xBD, 93_750, &pgs_ds);
        ts.extend_from_slice(&make_bdav(0x1200, true, 0, &spes));
        std::fs::write(&ts_path, &ts).unwrap();

        let (frames, _dur) = remux_transport_to_mkv(
            &ts_path,
            &mkv_path,
            "Blu-ray PGS Test",
            &Colour::default(),
            1920,
            1080,
            (24000, 1001),
            8,
            |_| Ok(()),
        )
        .expect("remux .m2ts with PGS to lossless .mkv");
        assert_eq!(frames, 4);

        let prof = profile::profile(&mkv_path).expect("profile remuxed mkv");
        assert_eq!(prof.width, 1920);
        assert_eq!(prof.height, 1080);
        assert_eq!(prof.video, "h264");
        assert_eq!(prof.audio, "ac3");
        assert_eq!(prof.audio_tracks, 1);
        assert_eq!(prof.subtitles, 1);
        assert_eq!(crate::media_pipeline::analysis::count_pictures(&mkv_path).unwrap(), 4);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
