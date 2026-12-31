//! Pure-Rust Matroska v4 (`.mkv`) EBML writer and streaming lossless Blu-ray
//! `.m2ts` -> `.mkv` and `.mp4` -> `.mkv` remuxer.
//!
//! Preserves original video (H.264/AVC, HEVC/H.265, MPEG-2, VC-1) with HDR/10-bit
//! EBML `Colour` metadata (`0x55B0`), all audio tracks (AC-3, E-AC-3, DTS/DTS-HD,
//! TrueHD, AAC, LPCM, MPEG audio), and all Blu-ray HDMV PGS subtitle tracks
//! (`S_HDMV/PGS`) bit-for-bit in streaming chunks with zero external binaries.
//!
//! The module also hosts the playback-only Matroska muxer (`write_mkv`) and the
//! MKV video extractor (`extract_mkv_video`) that the audio pipeline uses for
//! stem output and waveform analysis.

use std::collections::BTreeMap;
use std::fs;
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

/// Build the Tags element of a Matroska file.
///
/// The tags belong to the file as a whole, so the element carries one tag
/// whose target is every track. Each name and value is written as a simple
/// tag.
fn build_tags_element(tags: &[(String, String)]) -> Vec<u8> {
    let mut tag_body = Vec::new();
    let mut targets = Vec::new();
    targets.extend_from_slice(&elem_uint(0x68CA, 50)); // TargetTypeValue
    targets.extend_from_slice(&elem_str(0x63CA, "ALL")); // TargetType
    tag_body.extend_from_slice(&elem_bytes(0x63C0, &targets));
    for (name, value) in tags {
        let mut simple = Vec::new();
        simple.extend_from_slice(&elem_str(0x45A3, name)); // TagName
        simple.extend_from_slice(&elem_str(0x4487, value)); // TagString
        tag_body.extend_from_slice(&elem_bytes(0x67C8, &simple));
    }
    let mut tag = Vec::new();
    tag.extend_from_slice(&tag_body);
    elem_bytes(0x1254_C367, &elem_bytes(0x7373, &tag))
}

/// One attached file carried inside a Matroska `Attachments` (`0x1941A469`)
/// element, such as embedded cover artwork (`cover.jpg` / `cover.png`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MkvAttachment {
    pub file_name: String,
    pub mime_type: String,
    pub description: Option<String>,
    pub data: Vec<u8>,
}

/// Build the `Attachments` (`0x1941A469`) element carrying one or more
/// `AttachedFile` (`0x61A7`) entries.
fn build_attachments_element(attachments: &[MkvAttachment]) -> Vec<u8> {
    let mut body = Vec::new();
    for (index, att) in attachments.iter().enumerate() {
        if att.data.is_empty() {
            continue;
        }
        let mut entry = Vec::with_capacity(att.data.len() + 96);
        if let Some(desc) = att
            .description
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            entry.extend_from_slice(&elem_str(0x467E, desc)); // FileDescription
        }
        entry.extend_from_slice(&elem_str(0x466E, &att.file_name)); // FileName
        entry.extend_from_slice(&elem_str(0x4660, &att.mime_type)); // FileMimeType
        entry.extend_from_slice(&elem_bytes(0x465C, &att.data)); // FileData
        entry.extend_from_slice(&elem_uint(0x46AE, (index + 1) as u64)); // FileUID
        body.extend_from_slice(&elem_bytes(0x61A7, &entry)); // AttachedFile
    }
    if body.is_empty() {
        return Vec::new();
    }
    elem_bytes(0x1941_A469, &body)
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
    /// Audio track with explicit Matroska `BitDepth` (`0x6264`, RFC 9559).
    AudioPcm {
        sample_rate: u32,
        channels: u16,
        bit_depth: u16,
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
    direct_blocks: bool,
    max_ts_ms: u64,
}

const BUFFER_SIZE: usize = 4 * 1024 * 1024;
// File buffer and cluster capacity, including growth on the last block.
pub const WRITER_BUFFER_BYTES: u64 = (3 * BUFFER_SIZE) as u64;

impl MkvWriter {
    /// Keep the original track numbers, video headers (including color and
    /// display geometry), subtitle settings, language and selection flags.
    /// Only the requested tracks get a new PCM sample description.
    pub fn for_soundtracks(source: &Path, output: File, depths: &BTreeMap<u64, u16>) -> R<Self> {
        fn children(mut body: &[u8]) -> R<Vec<(u32, &[u8])>> {
            let mut out = Vec::new();
            while !body.is_empty() {
                let (id, pos) = read_vint_id_slice(body, 0).ok_or("Invalid track field")?;
                let (size, start) = read_vint_size_slice(body, pos).ok_or("Invalid track size")?;
                let len = usize::try_from(size.ok_or("Unknown track size")?)
                    .map_err(|_| "Track size overflow")?;
                let end = start.checked_add(len).ok_or("Track size overflow")?;
                out.push((id, body.get(start..end).ok_or("Truncated track entry")?));
                body = &body[end..];
            }
            Ok(out)
        }
        let mut tracks = Vec::new();
        let meta = metadata_with_tracks(source, |raw| {
            for (id, entry) in children(raw)? {
                if id != 0xAE {
                    continue;
                }
                let fields = children(entry)?;
                let number = fields
                    .iter()
                    .find(|f| f.0 == 0xD7)
                    .map(|f| read_ebml_uint_slice(f.1))
                    .ok_or("Missing track number")?;
                let Some(&bits) = depths.get(&number) else {
                    tracks.extend(elem_bytes(id, entry));
                    continue;
                };
                let mut edited = elem_str(0x86, "A_PCM/FLOAT/IEEE");
                for (field, data) in fields {
                    match field {
                        // Codec ID, private data, delay, preroll, packet duration,
                        // codec name and checksum no longer describe this stream.
                        0x86 | 0x63A2 | 0x56AA | 0x56BB | 0x23E383 | 0x258688 | 0xBF => {}
                        0x6D80 => return Err("Encoded track contents require decoding".into()),
                        0xE1 => {
                            let mut audio = elem_uint(0x6264, u64::from(bits));
                            for (key, value) in children(data)? {
                                if !matches!(key, 0x6264 | 0xBF) {
                                    audio.extend(elem_bytes(key, value));
                                }
                            }
                            edited.extend(elem_bytes(field, &audio));
                        }
                        _ => edited.extend(elem_bytes(field, data)),
                    }
                }
                tracks.extend(elem_bytes(id, &edited));
            }
            Ok(())
        })?;
        if tracks.is_empty() {
            return Err("Missing Matroska track entries".into());
        }
        Self::with_file(
            output,
            "",
            &[],
            &[],
            &meta.attachments,
            false,
            "matroska",
            tracks,
        )
    }

    /// Start a Matroska file that carries no tags.
    pub fn create(output: &Path, title: &str, tracks: &[MkvTrackSpec]) -> R<Self> {
        Self::create_with_tags(output, title, tracks, &[])
    }

    /// Start a Matroska file that carries the given tags.
    ///
    /// Every tag is a name and a value, such as `TITLE` and the name of the
    /// work. The tags belong to the file as a whole rather than to one
    /// track.
    pub fn create_with_tags(
        output: &Path,
        title: &str,
        tracks: &[MkvTrackSpec],
        tags: &[(String, String)],
    ) -> R<Self> {
        Self::create_with_tags_and_attachments(output, title, tracks, tags, &[])
    }

    /// Start a Matroska file that carries the given tags and binary
    /// attachments (such as cover art in `Attachments` `0x1941A469`).
    pub fn create_with_tags_and_attachments(
        output: &Path,
        title: &str,
        tracks: &[MkvTrackSpec],
        tags: &[(String, String)],
        attachments: &[MkvAttachment],
    ) -> R<Self> {
        let file = File::create(output)
            .map_err(|e| format!("Cannot create Matroska file {}: {e}", output.display()))?;
        Self::with_file(
            file,
            title,
            tracks,
            tags,
            attachments,
            false,
            "matroska",
            Vec::new(),
        )
    }

    /// Start a WebM file (`DocType = "webm"`).
    pub fn create_webm(output: &Path, title: &str, tracks: &[MkvTrackSpec]) -> R<Self> {
        let file = File::create(output)
            .map_err(|e| format!("Cannot create WebM file {}: {e}", output.display()))?;
        Self::with_file(file, title, tracks, &[], &[], false, "webm", Vec::new())
    }

    /// A seekable output owned by the caller. Emit each block directly in
    /// its own sized cluster instead of buffering copies of media payloads.
    pub fn streaming(file: File, title: &str, tracks: &[MkvTrackSpec]) -> R<Self> {
        Self::with_file(file, title, tracks, &[], &[], true, "matroska", Vec::new())
    }

    fn with_file(
        file: File,
        title: &str,
        tracks: &[MkvTrackSpec],
        tags: &[(String, String)],
        attachments: &[MkvAttachment],
        direct_blocks: bool,
        doc_type: &str,
        mut tracks_body: Vec<u8>,
    ) -> R<Self> {
        let mut writer = if direct_blocks {
            BufWriter::new(file)
        } else {
            let chunk =
                super::compute::ConversionSchedule::current().map_or(BUFFER_SIZE, |s| s.io_bytes);
            BufWriter::with_capacity(chunk, file)
        };

        // 1. EBML Header (0x1A45DFA3)
        let mut ebml_body = Vec::new();
        ebml_body.extend_from_slice(&elem_uint(0x4286, 1)); // EBMLVersion
        ebml_body.extend_from_slice(&elem_uint(0x42F7, 1)); // EBMLReadVersion
        ebml_body.extend_from_slice(&elem_uint(0x42F2, 4)); // EBMLMaxIDLength
        ebml_body.extend_from_slice(&elem_uint(0x42F3, 8)); // EBMLMaxSizeLength
        ebml_body.extend_from_slice(&elem_str(0x4282, doc_type)); // DocType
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
        // Omit MuxingApp (0x4D80) and WritingApp (0x5741) to enforce zero provenance trail.
        let mut info_body = Vec::new();
        info_body.extend_from_slice(&elem_uint(0x2AD7B1, 1_000_000)); // TimestampScale = 1ms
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
        for tr in tracks {
            let mut entry = Vec::new();
            entry.extend_from_slice(&elem_uint(0xD7, tr.track_number)); // TrackNumber
            entry.extend_from_slice(&elem_uint(0x73C5, tr.track_number)); // TrackUID
            let track_type = match tr.kind {
                MkvTrackKind::Video { .. } => 1u64,
                MkvTrackKind::Audio { .. } | MkvTrackKind::AudioPcm { .. } => 2u64,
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
                    if tr.codec_id == "V_FFV1"
                        && super::ffv1::Ffv1Config::parse_configuration_record(
                            &tr.codec_private,
                            *width as usize,
                            *height as usize,
                        )
                        .is_ok_and(|cfg| cfg.alpha_plane)
                    {
                        vbody.extend_from_slice(&elem_uint(0x53C0, 1)); // AlphaMode = 1
                    }
                    let mut cbody = Vec::new();
                    if let Some(m) = colour_matrix_code(colour.space.as_deref()) {
                        cbody.extend_from_slice(&elem_uint(0x55B1, m));
                    }
                    if *bits_per_channel > 8 {
                        cbody.extend_from_slice(&elem_uint(0x55B2, u64::from(*bits_per_channel)));
                    }
                    if let Some(ref rng) = colour.range {
                        cbody
                            .extend_from_slice(&elem_uint(0x55B9, if rng == "pc" { 2 } else { 1 }));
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
                    if tr.codec_id == "A_PCM/FLOAT/IEEE" {
                        abody.extend_from_slice(&elem_uint(0x6264, 32));
                    }
                    entry.extend_from_slice(&elem_bytes(0xE1, &abody));
                }
                MkvTrackKind::AudioPcm {
                    sample_rate,
                    channels,
                    bit_depth,
                } => {
                    let mut abody = Vec::new();
                    // RFC 9559 §5.1.4.1.30.1 / §5.1.4.1.30.3: SamplingFrequency > 0, Channels != 0.
                    abody.extend_from_slice(&elem_f64(0xB5, f64::from((*sample_rate).max(1))));
                    abody.extend_from_slice(&elem_uint(0x9F, u64::from((*channels).max(1))));
                    if *bit_depth > 0 {
                        abody.extend_from_slice(&elem_uint(0x6264, u64::from(*bit_depth)));
                    }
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

        // 5. Tags (0x1254C367)
        if !tags.is_empty() {
            let tags_elem = build_tags_element(tags);
            writer
                .write_all(&tags_elem)
                .map_err(|e| format!("Write MKV Tags: {e}"))?;
        }

        // 6. Attachments (0x1941A469) — placed ahead of Clusters so cover art
        // and other attachments are readable without scanning media clusters.
        if !attachments.is_empty() {
            let att_elem = build_attachments_element(attachments);
            if !att_elem.is_empty() {
                writer
                    .write_all(&att_elem)
                    .map_err(|e| format!("Write MKV Attachments: {e}"))?;
            }
        }

        Ok(Self {
            writer,
            segment_data_start,
            segment_size_pos,
            duration_pos,
            tracks_written: true,
            current_cluster_ts: None,
            cluster_buf: if direct_blocks {
                Vec::new()
            } else {
                Vec::with_capacity(512 * 1024)
            },
            direct_blocks,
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
        self.write_timed_block(track_number, pts_ms, keyframe, payload, None)
    }

    pub fn write_block_with_duration(
        &mut self,
        track_number: u64,
        pts_ms: u64,
        duration_ms: Option<u64>,
        keyframe: bool,
        payload: &[u8],
    ) -> R<()> {
        self.write_timed_block(track_number, pts_ms, keyframe, payload, duration_ms)
    }

    /// Subtitle cues need explicit durations so a player can clear the last
    /// line even when no subsequent subtitle block follows it.
    pub fn write_subtitle(
        &mut self,
        track_number: u64,
        pts_ms: u64,
        duration_ms: u64,
        payload: &[u8],
    ) -> R<()> {
        self.write_timed_block(
            track_number,
            pts_ms,
            true,
            payload,
            Some(duration_ms.max(1)),
        )
    }

    fn write_timed_block(
        &mut self,
        track_number: u64,
        pts_ms: u64,
        keyframe: bool,
        payload: &[u8],
        duration: Option<u64>,
    ) -> R<()> {
        if !self.tracks_written || payload.is_empty() {
            return Ok(());
        }
        if self.direct_blocks {
            let timestamp = elem_uint(0xE7, pts_ms);
            let mut block = Vec::with_capacity(11);
            write_vint_track_num(&mut block, track_number);
            block.extend_from_slice(&[0, 0, if keyframe { 0x80 } else { 0 }]);
            let size = block.len() as u64 + payload.len() as u64;
            let mut simple = vec![0xA3];
            write_ebml_vint_size(&mut simple, size);
            let mut cluster = Vec::with_capacity(12);
            write_ebml_id(&mut cluster, 0x1F43_B675);
            write_ebml_vint_size(&mut cluster, size + (simple.len() + timestamp.len()) as u64);
            for bytes in [&cluster[..], &timestamp, &simple, &block, payload] {
                self.writer
                    .write_all(bytes)
                    .map_err(|e| format!("Write Matroska block: {e}"))?;
            }
            self.max_ts_ms = self.max_ts_ms.max(pts_ms);
            return Ok(());
        }
        let start_new = match self.current_cluster_ts {
            None => true,
            Some(ct) => {
                pts_ms < ct
                    || pts_ms.saturating_sub(ct) >= 2000
                    || (keyframe && track_number == 1 && pts_ms.saturating_sub(ct) >= 1000)
                    || self.cluster_buf.len() >= BUFFER_SIZE
            }
        };
        if start_new {
            self.flush_cluster()?;
            self.current_cluster_ts = Some(pts_ms);
        }
        let cluster_ts = self.current_cluster_ts.unwrap();
        let rel =
            (pts_ms as i64 - cluster_ts as i64).clamp(i16::MIN as i64, i16::MAX as i64) as i16;
        let mut block = Vec::with_capacity(payload.len() + 8);
        write_vint_track_num(&mut block, track_number);
        block.extend_from_slice(&rel.to_be_bytes());
        if let Some(dur) = duration {
            block.push(0x00);
            block.extend_from_slice(payload);
            let mut grp = Vec::with_capacity(block.len() + 24);
            grp.extend_from_slice(&elem_bytes(0xA1, &block)); // Block
            grp.extend_from_slice(&elem_uint(0x9B, dur)); // BlockDuration
            let elem = elem_bytes(0xA0, &grp); // BlockGroup
            self.cluster_buf.extend_from_slice(&elem);
            let end_ms = pts_ms.saturating_add(dur);
            if end_ms > self.max_ts_ms {
                self.max_ts_ms = end_ms;
            }
        } else {
            block.push(if keyframe { 0x80 } else { 0x00 });
            block.extend_from_slice(payload);
            let elem = elem_bytes(0xA3, &block); // SimpleBlock
            self.cluster_buf.extend_from_slice(&elem);
            if pts_ms > self.max_ts_ms {
                self.max_ts_ms = pts_ms;
            }
        }
        Ok(())
    }

    /// Flush buffered cluster and output writer bytes to disk during streaming capture.
    pub fn flush(&mut self) -> R<()> {
        if !self.direct_blocks {
            self.flush_cluster()?;
        }
        self.writer
            .flush()
            .map_err(|e| format!("Flush Matroska stream: {e}"))
    }

    pub fn finish(self, total_duration_ms: Option<u64>) -> R<()> {
        self.finish_with_chapters(total_duration_ms, &[])
    }

    pub fn finish_with_chapters(
        mut self,
        total_duration_ms: Option<u64>,
        chapters: &[super::types::MarkerSpan],
    ) -> R<()> {
        self.flush_cluster()?;
        let chapter_list: Vec<&super::types::MarkerSpan> = chapters
            .iter()
            .filter(|c| c.kind == super::types::MarkerKind::Chapter)
            .collect();
        if !chapter_list.is_empty() {
            let mut edition_body = Vec::new();
            edition_body.extend_from_slice(&elem_uint(0x45BC, 1)); // EditionUID
            edition_body.extend_from_slice(&elem_uint(0x45DB, 1)); // EditionFlagDefault
            for (idx, ch) in chapter_list.iter().enumerate() {
                let mut atom = Vec::new();
                atom.extend_from_slice(&elem_uint(0x73C4, (idx + 1) as u64)); // ChapterUID
                atom.extend_from_slice(&elem_uint(0x91, ch.start_ms.saturating_mul(1_000_000))); // ChapterTimeStart (ns)
                if ch.end_ms > ch.start_ms {
                    atom.extend_from_slice(&elem_uint(0x92, ch.end_ms.saturating_mul(1_000_000)));
                    // ChapterTimeEnd (ns)
                }
                let mut disp = Vec::new();
                let name = if ch.label.trim().is_empty() {
                    format!("Chapter {}", idx + 1)
                } else {
                    ch.label.clone()
                };
                disp.extend_from_slice(&elem_str(0x85, &name)); // ChapString
                disp.extend_from_slice(&elem_str(0x437C, "und")); // ChapLanguage
                atom.extend_from_slice(&elem_bytes(0x80, &disp)); // ChapterDisplay
                edition_body.extend_from_slice(&elem_bytes(0xB6, &atom)); // ChapterAtom
            }
            let edition = elem_bytes(0x45B9, &edition_body); // EditionEntry
            let chapters_elem = elem_bytes(0x1043_A770, &edition); // Chapters
            self.writer
                .write_all(&chapters_elem)
                .map_err(|e| format!("Write MKV Chapters: {e}"))?;
        }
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

fn annexb_to_length_prefixed(
    bytes: &[u8],
    is_hevc: bool,
) -> (
    Vec<u8>,
    bool,
    Option<Vec<u8>>,
    Option<Vec<u8>>,
    Option<Vec<u8>>,
) {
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
    progress: impl FnMut(f32) -> R<()>,
) -> R<(u64, u64)> {
    remux_transport_to_mkv_with_chapters(
        source,
        output,
        title,
        colour,
        width_hint,
        height_hint,
        fps_hint,
        bits_per_channel,
        &[],
        progress,
    )
}

/// Streams a Blu-ray `.m2ts` or MPEG-TS file directly into a lossless Matroska
/// (`.mkv`) file with optional Blu-ray MPLS chapter markers (`Chapters 0x1043A770`).
#[allow(clippy::too_many_arguments)]
pub fn remux_transport_to_mkv_with_chapters(
    source: &Path,
    output: &Path,
    title: &str,
    colour: &Colour,
    width_hint: u32,
    height_hint: u32,
    fps_hint: (u32, u32),
    bits_per_channel: u8,
    chapters: &[super::types::MarkerSpan],
    mut progress: impl FnMut(f32) -> R<()>,
) -> R<(u64, u64)> {
    let total_bytes = std::fs::metadata(source)
        .map_err(|e| format!("Stat {}: {e}", source.display()))?
        .len();
    let mut head_file =
        File::open(source).map_err(|e| format!("Open {}: {e}", source.display()))?;
    let probe_len = (total_bytes as usize).min(8 * 1024 * 1024);
    let mut probe_buf = vec![0u8; probe_len];
    head_file
        .read_exact(&mut probe_buf)
        .map_err(|e| format!("Read transport header: {e}"))?;
    drop(head_file);

    let (pkt_size, pkt_prefix) =
        super::transport::packet_layout(&probe_buf).ok_or("Invalid MPEG transport packet sync")?;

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
                        if kind == TsStreamKind::H264 && (avcc_sps.is_none() || avcc_pps.is_none())
                        {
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
                    channels: if matches!(
                        kind,
                        TsStreamKind::Ac3
                            | TsStreamKind::Dts
                            | TsStreamKind::TrueHd
                            | TsStreamKind::Eac3
                    ) {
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
    let schedule = super::compute::ConversionSchedule::current();
    let chunk = schedule.as_ref().map_or(4 * 1024 * 1024, |s| s.io_bytes);
    let mut reader =
        BufReader::with_capacity(chunk, File::open(source).map_err(|e| e.to_string())?);
    let packets = schedule
        .as_ref()
        .map_or(20_000, |s| (s.io_bytes / pkt_size).max(1));
    let mut chunk = vec![0u8; pkt_size * packets];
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
    mkv.finish_with_chapters(Some(dur_ms), chapters)?;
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
            let codec_id = match tr.codec.trim() {
                "avc1" | "avc3" => "V_MPEG4/ISO/AVC",
                "hvc1" | "hev1" => "V_MPEGH/ISO/HEVC",
                "av01" => "V_AV1",
                "vp09" => "V_VP9",
                "vp08" => "V_VP8",
                "mp4v" => "V_MPEG4/ISO/ASP",
                "mpg2" => "V_MPEG2",
                other => return Err(format!("Unsupported Matroska video sample type {other:?}")),
            };
            specs.push(MkvTrackSpec {
                track_number,
                codec_id: codec_id.into(),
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
            let language = if tr.language.iter().all(|b| b.is_ascii_alphabetic()) {
                tr.language
            } else {
                *b"und"
            };
            let name = if tr.name.is_empty() {
                "Audio".into()
            } else {
                tr.name.clone()
            };
            specs.push(MkvTrackSpec {
                track_number,
                codec_id,
                codec_private: private,
                language,
                name,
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
    let total_samples: usize = track_map
        .iter()
        .map(|&(idx, _)| tracks[idx].sizes.len())
        .sum();
    let mut done = 0usize;
    // Interleave by decode time. B pictures carry their presentation timestamps
    // on the blocks but must still follow the pictures they depend on.
    let mut events = Vec::with_capacity(total_samples);
    for &(idx, tnum) in &track_map {
        let tr = &tracks[idx];
        let ts_scale = u64::from(tr.timescale.max(1));
        let mut timeline = tr.presentation_timeline()?;
        timeline
            .samples
            .sort_unstable_by_key(|sample| sample.decode_index);
        let mut decode_ticks = 0u64;
        let to_ms = |ticks: u64| -> R<u64> {
            u64::try_from(
                u128::from(ticks.saturating_sub(tr.media_start)) * 1000 / u128::from(ts_scale),
            )
            .map_err(|_| "Matroska timestamp overflow")?
            .checked_add(tr.start_delay_ms)
            .ok_or_else(|| "Matroska start delay overflow".into())
        };
        for sample in timeline.samples {
            let s = sample.decode_index;
            let dts_ms = to_ms(decode_ticks)?;
            let delta = tr
                .sample_durations
                .get(s)
                .copied()
                .unwrap_or(tr.sample_delta);
            decode_ticks = decode_ticks
                .checked_add(u64::from(delta))
                .ok_or("Decode time overflow")?;
            if sample.pts.saturating_add(sample.duration) <= tr.media_start {
                continue;
            }
            let pts_ms = to_ms(sample.pts)?;
            let key = !tr.is_video()
                || tr.sync_samples.is_empty()
                || tr.sync_samples.binary_search(&((s + 1) as u32)).is_ok();
            events.push((dts_ms, idx, tnum, s, key, pts_ms));
        }
    }
    events.sort_by_key(|e| (e.0, e.2));
    let sample_stream = events
        .into_iter()
        .map(|(_, idx, tnum, s, key, pts_ms)| (&tracks[idx], s, (pts_ms, tnum, key)));
    mp4::visit_samples(source, sample_stream, |(pts_ms, tnum, key), bytes| {
        mkv.write_block(tnum, pts_ms, key, &bytes)?;
        done += 1;
        if done % 512 == 0 && total_samples > 0 {
            progress(done as f32 / total_samples as f32)?;
        }
        Ok(())
    })?;
    let frames = video.sizes.len() as u64;
    let dur_ms = mkv.max_ts_ms.saturating_add(default_dur_ns / 1_000_000);
    let chapters = mp4::read_chapters(source).unwrap_or_default();
    mkv.finish_with_chapters(Some(dur_ms), &chapters)?;
    progress(1.0)?;
    Ok((frames, dur_ms))
}

// ---------------------------------------------------------------------------
// Pure-Rust Matroska (.mkv) Demuxer & Lossless .mkv/.m2ts -> .mp4 Remuxers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct MkvDemuxTrack {
    pub track_number: u64,
    pub track_type: u64, // 1=video, 2=audio, 17=subtitle
    pub codec_id: String,
    pub codec_private: Vec<u8>,
    pub language: [u8; 3],
    pub name: String,
    /// Matroska FlagDefault, whose specification default is enabled.
    pub default_track: bool,
    pub default_duration_ns: u64,
    pub width: u32,
    pub height: u32,
    pub sample_rate: u32,
    pub channels: u16,
    /// Matroska `BitDepth` (`0x6264`, RFC 9559 §5.1.4.1.30.5), kept at full
    /// RFC 8794 §7.2 `u64` width so oversized values cannot narrow and wrap.
    pub bit_depth: u64,
}

#[derive(Debug, Clone)]
pub struct MkvBlock {
    pub track_number: u64,
    pub pts_ms: u64,
    pub duration_ms: Option<u64>,
    pub keyframe: bool,
    pub data: Vec<u8>,
}

pub struct MkvDemuxResult {
    pub title: Option<String>,
    pub tracks: Vec<MkvDemuxTrack>,
    pub blocks: Vec<MkvBlock>,
    pub chapters: Vec<super::types::MarkerSpan>,
    pub tags: Vec<(String, String)>,
    pub attachments: Vec<MkvAttachment>,
    pub duration_ms: u64,
}

/// Header-only metadata parsed from a Matroska file without reading cluster
/// media payloads into memory.
#[derive(Debug, Clone, Default)]
pub struct MkvMetadata {
    pub title: Option<String>,
    pub timestamp_scale: u64,
    pub duration_ms: u64,
    pub tracks: Vec<MkvDemuxTrack>,
    pub chapters: Vec<super::types::MarkerSpan>,
    pub tags: Vec<(String, String)>,
    pub attachments: Vec<MkvAttachment>,
}

/// One decoded block yielded by [`stream_mkv_blocks`], carrying unlaced frames
/// backed by a reusable caller-independent scratch buffer.
pub struct MkvStreamBlock<'a> {
    pub track_number: u64,
    pub pts_ms: u64,
    pub duration_ms: Option<u64>,
    pub keyframe: bool,
    pub frames: Vec<&'a [u8]>,
}

fn read_vint_id_slice(buf: &[u8], pos: usize) -> Option<(u32, usize)> {
    let first = *buf.get(pos)?;
    if first == 0 {
        return None;
    }
    let len = first.leading_zeros() as usize + 1;
    if len > 4 || pos + len > buf.len() {
        return None;
    }
    let mut id = 0u32;
    for &b in &buf[pos..pos + len] {
        id = (id << 8) | u32::from(b);
    }
    Some((id, pos + len))
}

fn read_vint_size_slice(buf: &[u8], pos: usize) -> Option<(Option<u64>, usize)> {
    let first = *buf.get(pos)?;
    if first == 0 {
        return None;
    }
    let len = first.leading_zeros() as usize + 1;
    if len > 8 || pos + len > buf.len() {
        return None;
    }
    let mask = if len == 8 {
        0u8
    } else {
        (1u8 << (8 - len)) - 1
    };
    let mut val = u64::from(first & mask);
    let mut all_ones = (first & mask) == mask;
    for &b in &buf[pos + 1..pos + len] {
        val = (val << 8) | u64::from(b);
        if b != 0xFF {
            all_ones = false;
        }
    }
    Some((if all_ones { None } else { Some(val) }, pos + len))
}

fn read_ebml_uint_slice(bytes: &[u8]) -> u64 {
    let mut v = 0u64;
    for &b in bytes.iter().take(8) {
        v = (v << 8) | u64::from(b);
    }
    v
}

fn read_ebml_f64_slice(bytes: &[u8]) -> f64 {
    match bytes.len() {
        8 => f64::from_be_bytes(bytes.try_into().unwrap_or([0; 8])),
        4 => f64::from(f32::from_be_bytes(bytes.try_into().unwrap_or([0; 4]))),
        _ => 0.0,
    }
}

fn read_ebml_uint_strict(bytes: &[u8], element_name: &str) -> R<u64> {
    // RFC 8794 §7.2: EBML Unsigned Integer Elements declare a length from 0 to 8 octets.
    if bytes.len() > 8 {
        return Err(format!(
            "Matroska {element_name} element length {} exceeds RFC 8794 8-octet uinteger limit",
            bytes.len()
        ));
    }
    Ok(read_ebml_uint_slice(bytes))
}

fn parse_mkv_track_entries(tracks_payload: &[u8]) -> R<Vec<MkvDemuxTrack>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while let Some((id, after_id)) = read_vint_id_slice(tracks_payload, pos) {
        let Some((sz, data_start)) = read_vint_size_slice(tracks_payload, after_id) else {
            break;
        };
        let end = sz
            .map(|s| {
                data_start
                    .saturating_add(s as usize)
                    .min(tracks_payload.len())
            })
            .unwrap_or(tracks_payload.len());
        if id == 0xAE {
            let entry = &tracks_payload[data_start..end];
            let mut tr = MkvDemuxTrack {
                track_number: 0,
                track_type: 0,
                codec_id: String::new(),
                codec_private: Vec::new(),
                language: *b"und",
                name: String::new(),
                default_track: true,
                default_duration_ns: 0,
                width: 0,
                height: 0,
                sample_rate: 48_000,
                channels: 2,
                bit_depth: 16,
            };
            let mut ep = 0usize;
            while let Some((eid, after_eid)) = read_vint_id_slice(entry, ep) {
                let Some((esz, edata)) = read_vint_size_slice(entry, after_eid) else {
                    break;
                };
                let eend = esz
                    .map(|s| edata.saturating_add(s as usize).min(entry.len()))
                    .unwrap_or(entry.len());
                let body = &entry[edata..eend];
                match eid {
                    0xD7 => tr.track_number = read_ebml_uint_slice(body),
                    0x83 => tr.track_type = read_ebml_uint_slice(body),
                    0x86 => tr.codec_id = String::from_utf8_lossy(body).into_owned(),
                    0x63A2 => tr.codec_private = body.to_vec(),
                    0x22B59C if body.len() >= 3 => {
                        tr.language = [body[0], body[1], body[2]];
                    }
                    0x536E => tr.name = String::from_utf8_lossy(body).into_owned(),
                    0x88 => tr.default_track = read_ebml_uint_slice(body) != 0,
                    0x23E383 => tr.default_duration_ns = read_ebml_uint_slice(body),
                    0xE0 => {
                        let mut vp = 0usize;
                        while let Some((vid, av)) = read_vint_id_slice(body, vp) {
                            let Some((vs, vd)) = read_vint_size_slice(body, av) else {
                                break;
                            };
                            let ve = vs
                                .map(|s| vd.saturating_add(s as usize).min(body.len()))
                                .unwrap_or(body.len());
                            match vid {
                                0xB0 => {
                                    let w = read_ebml_uint_strict(&body[vd..ve], "PixelWidth")?;
                                    tr.width = u32::try_from(w).map_err(|_| {
                                        format!("Matroska PixelWidth {w} exceeds u32 range")
                                    })?;
                                }
                                0xBA => {
                                    let h = read_ebml_uint_strict(&body[vd..ve], "PixelHeight")?;
                                    tr.height = u32::try_from(h).map_err(|_| {
                                        format!("Matroska PixelHeight {h} exceeds u32 range")
                                    })?;
                                }
                                _ => {}
                            }
                            vp = ve;
                        }
                    }
                    0xE1 => {
                        let mut ap = 0usize;
                        while let Some((aid, aa)) = read_vint_id_slice(body, ap) {
                            let Some((asz, ad)) = read_vint_size_slice(body, aa) else {
                                break;
                            };
                            let ae = asz
                                .map(|s| ad.saturating_add(s as usize).min(body.len()))
                                .unwrap_or(body.len());
                            match aid {
                                0xB5 => {
                                    tr.sample_rate =
                                        read_ebml_f64_slice(&body[ad..ae]).round() as u32
                                }
                                0x9F => {
                                    let ch = read_ebml_uint_strict(&body[ad..ae], "Channels")?;
                                    tr.channels = u16::try_from(ch).map_err(|_| {
                                        format!("Matroska Channels {ch} exceeds u16 range")
                                    })?;
                                }
                                0x6264 => {
                                    tr.bit_depth =
                                        read_ebml_uint_strict(&body[ad..ae], "BitDepth")?;
                                }
                                _ => {}
                            }
                            ap = ae;
                        }
                    }
                    _ => {}
                }
                ep = eend;
            }
            if tr.track_number > 0 {
                out.push(tr);
            }
        }
        pos = end;
    }
    Ok(out)
}

#[allow(dead_code)]
fn decode_mkv_block_header(
    block_bytes: &[u8],
    cluster_ts_ms: u64,
    timestamp_scale: u64,
) -> Option<MkvBlock> {
    let (Some(track_number), after_track) = read_vint_size_slice(block_bytes, 0)? else {
        return None;
    };
    if after_track + 3 > block_bytes.len() {
        return None;
    }
    let rel_ts = i16::from_be_bytes([block_bytes[after_track], block_bytes[after_track + 1]]);
    let flags = block_bytes[after_track + 2];
    let keyframe = (flags & 0x80) != 0;
    let lacing = (flags >> 1) & 3;
    let payload_start = after_track + 3;
    let data = if lacing == 0 {
        block_bytes[payload_start..].to_vec()
    } else {
        // Basic Xiph / fixed / EBML lacing support: concatenate unlaced frames.
        let count = (*block_bytes.get(payload_start)? as usize) + 1;
        let mut p = payload_start + 1;
        match lacing {
            2 => block_bytes[p..].to_vec(), // fixed-size lacing
            1 => {
                let mut sizes = Vec::with_capacity(count);
                for _ in 0..count - 1 {
                    let mut s = 0usize;
                    while let Some(&b) = block_bytes.get(p) {
                        p += 1;
                        s += usize::from(b);
                        if b < 255 {
                            break;
                        }
                    }
                    sizes.push(s);
                }
                block_bytes.get(p..).unwrap_or(&[]).to_vec()
            }
            _ => {
                // EBML lacing: skip size deltas and return concatenated frames.
                if let Some((Some(_first), next)) = read_vint_size_slice(block_bytes, p) {
                    p = next;
                    for _ in 1..count - 1 {
                        if let Some((_, next2)) = read_vint_size_slice(block_bytes, p) {
                            p = next2;
                        }
                    }
                }
                block_bytes.get(p..).unwrap_or(&[]).to_vec()
            }
        }
    };
    let scaled_rel = (rel_ts as i64 * timestamp_scale as i64) / 1_000_000;
    let pts_ms = (cluster_ts_ms as i64 + scaled_rel).max(0) as u64;
    Some(MkvBlock {
        track_number,
        pts_ms,
        duration_ms: None,
        keyframe,
        data,
    })
}

fn parse_mkv_chapters(data: &[u8]) -> Vec<super::types::MarkerSpan> {
    let mut chapters = Vec::new();
    let mut pos = 0usize;
    while let Some((id, after_id)) = read_vint_id_slice(data, pos) {
        let Some((sz, start)) = read_vint_size_slice(data, after_id) else {
            break;
        };
        let end = sz
            .map(|s| start.saturating_add(s as usize).min(data.len()))
            .unwrap_or(data.len());
        if id == 0x45B9 {
            // EditionEntry
            let ed = &data[start..end];
            let mut ep = 0usize;
            while let Some((eid, aed)) = read_vint_id_slice(ed, ep) {
                let Some((esz, estart)) = read_vint_size_slice(ed, aed) else {
                    break;
                };
                let eend = esz
                    .map(|s| estart.saturating_add(s as usize).min(ed.len()))
                    .unwrap_or(ed.len());
                if eid == 0xB6 {
                    // ChapterAtom
                    let atom = &ed[estart..eend];
                    let mut ap = 0usize;
                    let mut start_ms = 0u64;
                    let mut end_ms = 0u64;
                    let mut label = String::new();
                    while let Some((aid, aa)) = read_vint_id_slice(atom, ap) {
                        let Some((asz, astart)) = read_vint_size_slice(atom, aa) else {
                            break;
                        };
                        let aend = asz
                            .map(|s| astart.saturating_add(s as usize).min(atom.len()))
                            .unwrap_or(atom.len());
                        match aid {
                            0x91 => {
                                start_ms = read_ebml_uint_slice(&atom[astart..aend]) / 1_000_000
                            }
                            0x92 => end_ms = read_ebml_uint_slice(&atom[astart..aend]) / 1_000_000,
                            0x80 => {
                                let disp = &atom[astart..aend];
                                let mut dp = 0usize;
                                while let Some((did, ad)) = read_vint_id_slice(disp, dp) {
                                    let Some((dsz, dstart)) = read_vint_size_slice(disp, ad) else {
                                        break;
                                    };
                                    let dend = dsz
                                        .map(|s| dstart.saturating_add(s as usize).min(disp.len()))
                                        .unwrap_or(disp.len());
                                    if did == 0x85 && label.is_empty() {
                                        label = String::from_utf8_lossy(&disp[dstart..dend])
                                            .trim()
                                            .to_owned();
                                    }
                                    dp = dend;
                                }
                            }
                            _ => {}
                        }
                        ap = aend;
                    }
                    let idx = chapters.len() + 1;
                    chapters.push(super::types::MarkerSpan {
                        start_ms,
                        end_ms,
                        kind: super::types::MarkerKind::Chapter,
                        label: if label.is_empty() {
                            format!("Chapter {idx}")
                        } else {
                            label
                        },
                    });
                }
                ep = eend;
            }
            if !chapters.is_empty() {
                break;
            }
        }
        pos = end;
    }
    for i in 0..chapters.len().saturating_sub(1) {
        if chapters[i].end_ms <= chapters[i].start_ms {
            chapters[i].end_ms = chapters[i + 1].start_ms;
        }
    }
    chapters
}

fn parse_mkv_tags(data: &[u8]) -> Vec<(String, String)> {
    let mut tags = Vec::new();
    walk_ebml(data, |id, body| {
        if id == 0x7373 {
            // Tag
            walk_ebml(body, |tid, tbody| {
                if tid == 0x67C8 {
                    // SimpleTag
                    let mut name = String::new();
                    let mut value = String::new();
                    walk_ebml(tbody, |sid, sbody| match sid {
                        0x45A3 => {
                            name = String::from_utf8_lossy(sbody)
                                .trim_end_matches('\0')
                                .to_owned();
                        }
                        0x4487 => {
                            value = String::from_utf8_lossy(sbody)
                                .trim_end_matches('\0')
                                .to_owned();
                        }
                        _ => {}
                    });
                    if !name.is_empty() && !value.is_empty() {
                        tags.push((name, value));
                    }
                }
            });
        }
    });
    tags
}

/// Read EBML VINT element ID directly from a seekable reader without loading the file.
fn read_vint_id_from<RImpl: std::io::Read>(
    r: &mut RImpl,
    pos: &mut u64,
    limit: u64,
) -> Option<u32> {
    if *pos >= limit {
        return None;
    }
    let mut first = [0u8; 1];
    if r.read_exact(&mut first).is_err() || first[0] == 0 {
        return None;
    }
    let len = first[0].leading_zeros() as usize + 1;
    if len > 4 || *pos + (len as u64) > limit {
        return None;
    }
    let mut id = u32::from(first[0]);
    if len > 1 {
        let mut rest = [0u8; 3];
        if r.read_exact(&mut rest[..len - 1]).is_err() {
            return None;
        }
        for &b in &rest[..len - 1] {
            id = (id << 8) | u32::from(b);
        }
    }
    *pos += len as u64;
    Some(id)
}

/// Read EBML VINT element size directly from a seekable reader (`None` = unknown size).
fn read_vint_size_from<RImpl: std::io::Read>(
    r: &mut RImpl,
    pos: &mut u64,
    limit: u64,
) -> Option<Option<u64>> {
    if *pos >= limit {
        return None;
    }
    let mut first = [0u8; 1];
    if r.read_exact(&mut first).is_err() || first[0] == 0 {
        return None;
    }
    let len = first[0].leading_zeros() as usize + 1;
    if len > 8 || *pos + (len as u64) > limit {
        return None;
    }
    let mask = if len == 8 {
        0u8
    } else {
        (1u8 << (8 - len)) - 1
    };
    let mut val = u64::from(first[0] & mask);
    let mut all_ones = (first[0] & mask) == mask;
    if len > 1 {
        let mut rest = [0u8; 7];
        if r.read_exact(&mut rest[..len - 1]).is_err() {
            return None;
        }
        for &b in &rest[..len - 1] {
            val = (val << 8) | u64::from(b);
            if b != 0xFF {
                all_ones = false;
            }
        }
    }
    *pos += len as u64;
    Some(if all_ones { None } else { Some(val) })
}

/// Stream tracks, chapters, and cluster blocks directly from a Matroska file
/// on disk without reading the whole container into memory.
pub fn stream_mkv_file(
    path: &Path,
    mut on_block: impl FnMut(&[MkvDemuxTrack], MkvBlock) -> R<()>,
) -> R<(u64, Vec<MkvDemuxTrack>, Vec<super::types::MarkerSpan>)> {
    use std::io::{BufReader, Read, Seek, SeekFrom};
    let file = File::open(path).map_err(|e| format!("Open Matroska {}: {e}", path.display()))?;
    let file_len = file.metadata().map_err(|e| e.to_string())?.len();
    let mut r = BufReader::with_capacity(64 * 1024, file);
    let mut pos = 0u64;
    let mut timestamp_scale = 1_000_000u64;
    let mut duration_raw = 0f64;
    let mut tracks = Vec::new();
    let mut chapters = Vec::new();

    while let Some(id) = read_vint_id_from(&mut r, &mut pos, file_len) {
        let Some(sz) = read_vint_size_from(&mut r, &mut pos, file_len) else {
            break;
        };
        let end = sz
            .map(|s| pos.saturating_add(s).min(file_len))
            .unwrap_or(file_len);
        if id != 0x1853_8067 {
            pos = end;
            r.seek(SeekFrom::Start(pos)).map_err(|e| e.to_string())?;
            continue;
        }
        while pos < end {
            let Some(cid) = read_vint_id_from(&mut r, &mut pos, end) else {
                break;
            };
            let Some(csz) = read_vint_size_from(&mut r, &mut pos, end) else {
                break;
            };
            let cend = csz.map(|s| pos.saturating_add(s).min(end)).unwrap_or(end);
            match cid {
                0x1549_A966 | 0x1654_AE6B | 0x1043_A770 => {
                    let len = usize::try_from(cend.saturating_sub(pos))
                        .map_err(|_| "Matroska metadata section exceeds addressable memory")?;
                    let mut buf = vec![0u8; len];
                    r.read_exact(&mut buf).map_err(|e| e.to_string())?;
                    pos = cend;
                    match cid {
                        0x1549_A966 => {
                            let mut ip = 0usize;
                            while let Some((iid, ai)) = read_vint_id_slice(&buf, ip) {
                                let Some((isz, idata)) = read_vint_size_slice(&buf, ai) else {
                                    break;
                                };
                                let iend = isz
                                    .map(|s| idata.saturating_add(s as usize).min(buf.len()))
                                    .unwrap_or(buf.len());
                                match iid {
                                    0x2AD7_B1 => {
                                        timestamp_scale =
                                            read_ebml_uint_slice(&buf[idata..iend]).max(1);
                                    }
                                    0x4489 => {
                                        duration_raw = read_ebml_f64_slice(&buf[idata..iend]);
                                    }
                                    _ => {}
                                }
                                ip = iend;
                            }
                        }
                        0x1654_AE6B => {
                            tracks = parse_mkv_track_entries(&buf)?;
                        }
                        0x1043_A770 => {
                            chapters = parse_mkv_chapters(&buf);
                        }
                        _ => {}
                    }
                }
                0x1F43_B675 => {
                    // Cluster: stream block by block without buffering the cluster.
                    let mut cluster_ts_ms = 0u64;
                    let cluster_end = cend;
                    while pos < cluster_end {
                        let elem_start = pos;
                        let Some(bid) = read_vint_id_from(&mut r, &mut pos, cluster_end) else {
                            break;
                        };
                        // If Cluster had unknown size, stop on the next top-level Segment child.
                        if csz.is_none()
                            && matches!(
                                bid,
                                0x1F43_B675
                                    | 0x1C53_BB6B
                                    | 0x1043_A770
                                    | 0x1254_C367
                                    | 0x1549_A966
                                    | 0x1654_AE6B
                                    | 0x114D_9B74
                                    | 0x1853_8067
                            )
                        {
                            pos = elem_start;
                            r.seek(SeekFrom::Start(pos)).map_err(|e| e.to_string())?;
                            break;
                        }
                        let Some(bsz) = read_vint_size_from(&mut r, &mut pos, cluster_end) else {
                            break;
                        };
                        let bend = bsz
                            .map(|s| pos.saturating_add(s).min(cluster_end))
                            .unwrap_or(cluster_end);
                        match bid {
                            0xE7 => {
                                let len = (bend.saturating_sub(pos) as usize).min(8);
                                let mut buf = [0u8; 8];
                                r.read_exact(&mut buf[..len]).map_err(|e| e.to_string())?;
                                pos = bend;
                                if bend > pos {
                                    r.seek(SeekFrom::Start(bend)).map_err(|e| e.to_string())?;
                                }
                                let raw_ts = read_ebml_uint_slice(&buf[..len]);
                                cluster_ts_ms =
                                    (raw_ts.saturating_mul(timestamp_scale)) / 1_000_000;
                            }
                            0xA3 | 0xA1 => {
                                let len = usize::try_from(bend.saturating_sub(pos))
                                    .map_err(|_| "Matroska block exceeds addressable memory")?;
                                let mut buf = vec![0u8; len];
                                r.read_exact(&mut buf).map_err(|e| e.to_string())?;
                                pos = bend;
                                if let Some(blk) =
                                    decode_mkv_block_header(&buf, cluster_ts_ms, timestamp_scale)
                                {
                                    on_block(&tracks, blk)?;
                                }
                            }
                            0xA0 => {
                                let len =
                                    usize::try_from(bend.saturating_sub(pos)).map_err(|_| {
                                        "Matroska block group exceeds addressable memory"
                                    })?;
                                let mut grp = vec![0u8; len];
                                r.read_exact(&mut grp).map_err(|e| e.to_string())?;
                                pos = bend;
                                let mut gp = 0usize;
                                let mut blk_opt: Option<MkvBlock> = None;
                                let mut blk_dur_ms: Option<u64> = None;
                                while let Some((gid, ag)) = read_vint_id_slice(&grp, gp) {
                                    let Some((gsz, gdata)) = read_vint_size_slice(&grp, ag) else {
                                        break;
                                    };
                                    let gend = gsz
                                        .map(|s| gdata.saturating_add(s as usize).min(grp.len()))
                                        .unwrap_or(grp.len());
                                    if gid == 0xA1 {
                                        blk_opt = decode_mkv_block_header(
                                            &grp[gdata..gend],
                                            cluster_ts_ms,
                                            timestamp_scale,
                                        );
                                    } else if gid == 0x9B {
                                        let raw_d = read_ebml_uint_slice(&grp[gdata..gend]);
                                        blk_dur_ms = Some(
                                            (raw_d.saturating_mul(timestamp_scale)) / 1_000_000,
                                        );
                                    }
                                    gp = gend;
                                }
                                if let Some(mut blk) = blk_opt {
                                    blk.duration_ms = blk_dur_ms;
                                    on_block(&tracks, blk)?;
                                }
                            }
                            _ => {
                                pos = bend;
                                r.seek(SeekFrom::Start(pos)).map_err(|e| e.to_string())?;
                            }
                        }
                    }
                    if csz.is_some() && pos != cend {
                        pos = cend;
                        r.seek(SeekFrom::Start(pos)).map_err(|e| e.to_string())?;
                    }
                }
                _ => {
                    pos = cend;
                    r.seek(SeekFrom::Start(pos)).map_err(|e| e.to_string())?;
                }
            }
        }
        break;
    }

    let duration_ms = ((duration_raw * timestamp_scale as f64) / 1_000_000.0).round() as u64;
    Ok((duration_ms, tracks, chapters))
}

fn parse_mkv_attachments(data: &[u8]) -> Vec<MkvAttachment> {
    let mut out = Vec::new();
    walk_ebml(data, |id, body| {
        if id == 0x61A7 {
            // AttachedFile
            let mut file_name = String::new();
            let mut mime_type = String::new();
            let mut description = None;
            let mut file_data = Vec::new();
            walk_ebml(body, |aid, abody| match aid {
                0x466E => {
                    file_name = String::from_utf8_lossy(abody)
                        .trim_end_matches('\0')
                        .to_owned();
                }
                0x4660 => {
                    mime_type = String::from_utf8_lossy(abody)
                        .trim_end_matches('\0')
                        .to_owned();
                }
                0x467E => {
                    let text = String::from_utf8_lossy(abody)
                        .trim_end_matches('\0')
                        .trim()
                        .to_owned();
                    if !text.is_empty() {
                        description = Some(text);
                    }
                }
                0x465C => file_data = abody.to_vec(),
                _ => {}
            });
            if !file_data.is_empty() {
                out.push(MkvAttachment {
                    file_name,
                    mime_type,
                    description,
                    data: file_data,
                });
            }
        }
    });
    out
}

fn parse_mkv_info(info: &[u8], meta: &mut MkvMetadata, duration_raw: &mut f64) {
    let mut ip = 0usize;
    while let Some((iid, ai)) = read_vint_id_slice(info, ip) {
        let Some((isz, idata)) = read_vint_size_slice(info, ai) else {
            break;
        };
        let iend = isz
            .map(|s| idata.saturating_add(s as usize).min(info.len()))
            .unwrap_or(info.len());
        match iid {
            0x2AD7_B1 => {
                meta.timestamp_scale = read_ebml_uint_slice(&info[idata..iend]).max(1);
            }
            0x4489 => *duration_raw = read_ebml_f64_slice(&info[idata..iend]),
            0x7BA9 => {
                let text = String::from_utf8_lossy(&info[idata..iend])
                    .trim_end_matches('\0')
                    .trim()
                    .to_owned();
                if !text.is_empty() {
                    meta.title = Some(text);
                }
            }
            _ => {}
        }
        ip = iend;
    }
}

/// Read an EBML element ID from the current position of a seekable file.
fn read_file_ebml_id(file: &mut File, limit: u64) -> R<Option<(u32, u64)>> {
    let pos = file
        .stream_position()
        .map_err(|e| format!("Seek MKV: {e}"))?;
    if pos >= limit {
        return Ok(None);
    }
    let mut first = [0u8; 1];
    loop {
        let cur = file
            .stream_position()
            .map_err(|e| format!("Seek MKV: {e}"))?;
        if cur >= limit {
            return Ok(None);
        }
        let n = file
            .read(&mut first)
            .map_err(|e| format!("Read MKV ID: {e}"))?;
        if n == 0 {
            return Ok(None);
        }
        if first[0] != 0 {
            break;
        }
    }
    let len = first[0].leading_zeros() as usize + 1;
    if len > 4 {
        return Ok(None);
    }
    let mut buf = [0u8; 4];
    buf[0] = first[0];
    if len > 1 {
        let cur = file
            .stream_position()
            .map_err(|e| format!("Seek MKV: {e}"))?;
        if cur + (len as u64 - 1) > limit {
            return Ok(None);
        }
        file.read_exact(&mut buf[1..len])
            .map_err(|e| format!("Read MKV ID tail: {e}"))?;
    }
    let mut id = 0u32;
    for &b in &buf[..len] {
        id = (id << 8) | u32::from(b);
    }
    let after = file
        .stream_position()
        .map_err(|e| format!("Seek MKV: {e}"))?;
    Ok(Some((id, after)))
}

/// Read an EBML VINT size from the current position of a seekable file.
fn read_file_ebml_size(file: &mut File, limit: u64) -> R<Option<(Option<u64>, u64)>> {
    let pos = file
        .stream_position()
        .map_err(|e| format!("Seek MKV: {e}"))?;
    if pos >= limit {
        return Ok(None);
    }
    let mut first = [0u8; 1];
    if file
        .read(&mut first)
        .map_err(|e| format!("Read MKV size: {e}"))?
        == 0
    {
        return Ok(None);
    }
    if first[0] == 0 {
        return Ok(None);
    }
    let len = first[0].leading_zeros() as usize + 1;
    if len > 8 || pos + len as u64 > limit {
        return Ok(None);
    }
    let mut buf = [0u8; 8];
    buf[0] = first[0];
    if len > 1 {
        file.read_exact(&mut buf[1..len])
            .map_err(|e| format!("Read MKV size tail: {e}"))?;
    }
    let mask = if len == 8 {
        0u8
    } else {
        (1u8 << (8 - len)) - 1
    };
    let mut val = u64::from(buf[0] & mask);
    let mut all_ones = (buf[0] & mask) == mask;
    for &b in &buf[1..len] {
        val = (val << 8) | u64::from(b);
        if b != 0xFF {
            all_ones = false;
        }
    }
    let after = file
        .stream_position()
        .map_err(|e| format!("Seek MKV: {e}"))?;
    Ok(Some((if all_ones { None } else { Some(val) }, after)))
}

fn read_file_exact_into(
    file: &mut File,
    len: usize,
    buf: &mut Vec<u8>,
    lease: &mut disc_library::memory_budget::BudgetLease,
) -> R<()> {
    buf.clear();
    if len > buf.capacity() {
        // The same scratch allocation is reused across clusters. Charge the
        // peak once, before accepting an element length from the container.
        lease
            .resize("mkv_element", len as u64, false)
            .map_err(|e| format!("Matroska memory budget ceiling: {e}"))?;
        buf.try_reserve_exact(len)
            .map_err(|_| format!("Cannot allocate {len} bytes for Matroska element"))?;
        lease.resize("mkv_element", buf.capacity() as u64, false)?;
    }
    buf.resize(len, 0);
    file.read_exact(buf)
        .map_err(|e| format!("Read Matroska element ({len} bytes): {e}"))?;
    Ok(())
}

/// Normalize NAL length prefixes inside a Matroska H.264/HEVC video frame to
/// 4-byte big-endian lengths (compatible with `BaselineH264Decoder` and MP4).
pub fn normalize_video_nal_lengths(frame: &[u8], nal_len_size: usize) -> Vec<u8> {
    normalize_nal_length_size(frame, nal_len_size)
}

/// Read top-level Matroska metadata (`Info`, `Tracks`, `Chapters`, `Tags`,
/// `Attachments`) by streaming the EBML structure and seeking over all
/// `Cluster` media payloads without reading them into memory.
pub fn read_mkv_metadata(path: &Path) -> R<MkvMetadata> {
    metadata_with_tracks(path, |_| Ok(()))
}

fn metadata_with_tracks(path: &Path, mut visit: impl FnMut(&[u8]) -> R<()>) -> R<MkvMetadata> {
    let mut file =
        File::open(path).map_err(|e| format!("Open Matroska {}: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("Stat Matroska {}: {e}", path.display()))?
        .len();
    let mut meta = MkvMetadata {
        timestamp_scale: 1_000_000,
        ..MkvMetadata::default()
    };
    let mut duration_raw = 0f64;
    let mut buf = Vec::new();
    let mut scratch_lease = disc_library::memory_budget::BudgetLease::empty();

    while let Some((id, _)) = read_file_ebml_id(&mut file, file_len)? {
        let Some((sz, data_start)) = read_file_ebml_size(&mut file, file_len)? else {
            break;
        };
        let end = sz
            .map(|s| data_start.saturating_add(s).min(file_len))
            .unwrap_or(file_len);
        if id != 0x1853_8067 {
            file.seek(SeekFrom::Start(end))
                .map_err(|e| format!("Seek MKV top-level: {e}"))?;
            continue;
        }
        while file
            .stream_position()
            .map_err(|e| format!("Seek MKV: {e}"))?
            < end
        {
            let Some((cid, _)) = read_file_ebml_id(&mut file, end)? else {
                break;
            };
            let Some((csz, cdata)) = read_file_ebml_size(&mut file, end)? else {
                break;
            };
            let cend = match csz {
                Some(s) => cdata.saturating_add(s).min(end),
                None => {
                    // Unknown-size Cluster or master element: stop header scan once media begins.
                    if cid == 0x1F43_B675 {
                        break;
                    }
                    end
                }
            };
            let len = (cend.saturating_sub(cdata)) as usize;
            match cid {
                0x1549_A966 => {
                    read_file_exact_into(&mut file, len, &mut buf, &mut scratch_lease)?;
                    parse_mkv_info(&buf, &mut meta, &mut duration_raw);
                }
                0x1654_AE6B => {
                    read_file_exact_into(&mut file, len, &mut buf, &mut scratch_lease)?;
                    meta.tracks = parse_mkv_track_entries(&buf)?;
                    visit(&buf)?;
                }
                0x1043_A770 => {
                    read_file_exact_into(&mut file, len, &mut buf, &mut scratch_lease)?;
                    meta.chapters = parse_mkv_chapters(&buf);
                }
                0x1254_C367 => {
                    read_file_exact_into(&mut file, len, &mut buf, &mut scratch_lease)?;
                    meta.tags.extend(parse_mkv_tags(&buf));
                }
                0x1941_A469 => {
                    read_file_exact_into(&mut file, len, &mut buf, &mut scratch_lease)?;
                    meta.attachments.extend(parse_mkv_attachments(&buf));
                }
                _ => {
                    // Seek directly past Clusters, Cues, Void, SeekHead, etc.
                    file.seek(SeekFrom::Start(cend))
                        .map_err(|e| format!("Seek MKV child: {e}"))?;
                }
            }
        }
        break;
    }

    if duration_raw > 0.0 {
        meta.duration_ms =
            (duration_raw * meta.timestamp_scale as f64 / 1_000_000.0).round() as u64;
    }
    Ok(meta)
}

/// Stream every timed block from a Matroska file one block at a time without
/// reading the entire file or cluster buffers into memory.
///
/// `on_block` returns `Ok(true)` to continue streaming or `Ok(false)` to stop
/// early. Returns the parsed [`MkvMetadata`] accumulated from the segment.
pub fn stream_mkv_blocks(
    path: &Path,
    mut on_block: impl FnMut(&MkvMetadata, &MkvStreamBlock<'_>) -> R<bool>,
) -> R<MkvMetadata> {
    let mut file =
        File::open(path).map_err(|e| format!("Open Matroska {}: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("Stat Matroska {}: {e}", path.display()))?
        .len();
    let mut meta = MkvMetadata {
        timestamp_scale: 1_000_000,
        ..MkvMetadata::default()
    };
    let mut duration_raw = 0f64;
    let mut max_pts_ms = 0u64;
    let mut scratch = Vec::new();
    let mut scratch_lease = disc_library::memory_budget::BudgetLease::empty();
    let mut stopped = false;

    while !stopped {
        let Some((id, _)) = read_file_ebml_id(&mut file, file_len)? else {
            break;
        };
        let Some((sz, data_start)) = read_file_ebml_size(&mut file, file_len)? else {
            break;
        };
        let end = sz
            .map(|s| data_start.saturating_add(s).min(file_len))
            .unwrap_or(file_len);
        if id != 0x1853_8067 {
            file.seek(SeekFrom::Start(end))
                .map_err(|e| format!("Seek MKV top-level: {e}"))?;
            continue;
        }
        while !stopped
            && file
                .stream_position()
                .map_err(|e| format!("Seek MKV: {e}"))?
                < end
        {
            let elem_start = file
                .stream_position()
                .map_err(|e| format!("Seek MKV: {e}"))?;
            let Some((cid, _)) = read_file_ebml_id(&mut file, end)? else {
                break;
            };
            let Some((csz, cdata)) = read_file_ebml_size(&mut file, end)? else {
                break;
            };
            let cend = csz.map(|s| cdata.saturating_add(s).min(end)).unwrap_or(end);
            match cid {
                0x1549_A966 => {
                    let len = (cend.saturating_sub(cdata)) as usize;
                    read_file_exact_into(&mut file, len, &mut scratch, &mut scratch_lease)?;
                    parse_mkv_info(&scratch, &mut meta, &mut duration_raw);
                }
                0x1654_AE6B => {
                    let len = (cend.saturating_sub(cdata)) as usize;
                    read_file_exact_into(&mut file, len, &mut scratch, &mut scratch_lease)?;
                    meta.tracks = parse_mkv_track_entries(&scratch)?;
                }
                0x1043_A770 => {
                    let len = (cend.saturating_sub(cdata)) as usize;
                    read_file_exact_into(&mut file, len, &mut scratch, &mut scratch_lease)?;
                    meta.chapters = parse_mkv_chapters(&scratch);
                }
                0x1254_C367 => {
                    let len = (cend.saturating_sub(cdata)) as usize;
                    read_file_exact_into(&mut file, len, &mut scratch, &mut scratch_lease)?;
                    meta.tags.extend(parse_mkv_tags(&scratch));
                }
                0x1941_A469 => {
                    let len = (cend.saturating_sub(cdata)) as usize;
                    read_file_exact_into(&mut file, len, &mut scratch, &mut scratch_lease)?;
                    meta.attachments.extend(parse_mkv_attachments(&scratch));
                }
                0x1F43_B675 => {
                    let unknown_cluster = csz.is_none();
                    let cluster_limit = cend;
                    let mut cluster_ts_ms = 0u64;
                    while !stopped
                        && file
                            .stream_position()
                            .map_err(|e| format!("Seek MKV: {e}"))?
                            < cluster_limit
                    {
                        let child_pos = file
                            .stream_position()
                            .map_err(|e| format!("Seek MKV: {e}"))?;
                        let Some((bid, _)) = read_file_ebml_id(&mut file, cluster_limit)? else {
                            break;
                        };
                        if unknown_cluster && terminates_unknown_cluster(bid) {
                            file.seek(SeekFrom::Start(child_pos))
                                .map_err(|e| format!("Rewind MKV unknown cluster: {e}"))?;
                            break;
                        }
                        let Some((bsz, bdata)) = read_file_ebml_size(&mut file, cluster_limit)?
                        else {
                            break;
                        };
                        let Some(bsz_val) = bsz else {
                            break;
                        };
                        let bend = bdata.saturating_add(bsz_val).min(cluster_limit);
                        let blen = (bend.saturating_sub(bdata)) as usize;
                        match bid {
                            0xE7 => {
                                read_file_exact_into(
                                    &mut file,
                                    blen,
                                    &mut scratch,
                                    &mut scratch_lease,
                                )?;
                                let raw_ts = read_ebml_uint_slice(&scratch);
                                cluster_ts_ms =
                                    raw_ts.saturating_mul(meta.timestamp_scale) / 1_000_000;
                            }
                            0xA3 => {
                                read_file_exact_into(
                                    &mut file,
                                    blen,
                                    &mut scratch,
                                    &mut scratch_lease,
                                )?;
                                if let Some((tn, rel, flags, frames)) = parse_block_frames(&scratch)
                                {
                                    let scaled_rel =
                                        (rel as i64 * meta.timestamp_scale as i64) / 1_000_000;
                                    let pts_ms = (cluster_ts_ms as i64 + scaled_rel).max(0) as u64;
                                    max_pts_ms = max_pts_ms.max(pts_ms);
                                    let blk = MkvStreamBlock {
                                        track_number: tn,
                                        pts_ms,
                                        duration_ms: None,
                                        keyframe: (flags & 0x80) != 0,
                                        frames,
                                    };
                                    if !on_block(&meta, &blk)? {
                                        stopped = true;
                                    }
                                }
                            }
                            0xA0 => {
                                read_file_exact_into(
                                    &mut file,
                                    blen,
                                    &mut scratch,
                                    &mut scratch_lease,
                                )?;
                                let mut block_slice: Option<&[u8]> = None;
                                let mut dur_ms: Option<u64> = None;
                                let mut has_ref = false;
                                walk_ebml(&scratch, |gid, gbody| match gid {
                                    0xA1 => block_slice = Some(gbody),
                                    0x9B => {
                                        let raw_d = read_ebml_uint_slice(gbody);
                                        dur_ms = Some(
                                            raw_d.saturating_mul(meta.timestamp_scale) / 1_000_000,
                                        );
                                    }
                                    0xFB => has_ref = true,
                                    _ => {}
                                });
                                if let Some(raw_blk) = block_slice {
                                    if let Some((tn, rel, _flags, frames)) =
                                        parse_block_frames(raw_blk)
                                    {
                                        let scaled_rel =
                                            (rel as i64 * meta.timestamp_scale as i64) / 1_000_000;
                                        let pts_ms =
                                            (cluster_ts_ms as i64 + scaled_rel).max(0) as u64;
                                        max_pts_ms = max_pts_ms.max(pts_ms);
                                        let blk = MkvStreamBlock {
                                            track_number: tn,
                                            pts_ms,
                                            duration_ms: dur_ms,
                                            keyframe: !has_ref,
                                            frames,
                                        };
                                        if !on_block(&meta, &blk)? {
                                            stopped = true;
                                        }
                                    }
                                }
                            }
                            _ => {
                                file.seek(SeekFrom::Start(bend))
                                    .map_err(|e| format!("Seek MKV cluster child: {e}"))?;
                            }
                        }
                    }
                    if !unknown_cluster && !stopped {
                        file.seek(SeekFrom::Start(cluster_limit))
                            .map_err(|e| format!("Seek MKV cluster end: {e}"))?;
                    }
                }
                _ => {
                    if cend <= elem_start {
                        break;
                    }
                    file.seek(SeekFrom::Start(cend))
                        .map_err(|e| format!("Seek MKV child: {e}"))?;
                }
            }
        }
        break;
    }

    meta.duration_ms = if duration_raw > 0.0 {
        (duration_raw * meta.timestamp_scale as f64 / 1_000_000.0).round() as u64
    } else {
        max_pts_ms
    };
    Ok(meta)
}

/// Demuxes tracks, timed blocks, chapters, tags, and attachments from a Matroska (`.mkv`) file in pure Rust.
pub fn read_mkv_media(path: &Path) -> R<MkvDemuxResult> {
    let mut blocks = Vec::new();
    let meta = stream_mkv_blocks(path, |_meta, blk| {
        for frame in &blk.frames {
            blocks.push(MkvBlock {
                track_number: blk.track_number,
                pts_ms: blk.pts_ms,
                duration_ms: blk.duration_ms,
                keyframe: blk.keyframe,
                data: frame.to_vec(),
            });
        }
        Ok(true)
    })?;
    Ok(MkvDemuxResult {
        title: meta.title,
        tracks: meta.tracks,
        blocks,
        chapters: meta.chapters,
        tags: meta.tags,
        attachments: meta.attachments,
        duration_ms: meta.duration_ms,
    })
}

/// File-offset reference to one Matroska block so long recordings can stream
/// block payloads on demand without reading the entire container into RAM.
#[derive(Clone, Debug)]
pub struct MkvBlockSpan {
    pub track_number: u64,
    pub pts_ms: u64,
    pub duration_ms: Option<u64>,
    pub keyframe: bool,
    pub block_offset: u64,
    pub block_len: usize,
    pub payload_offset: u64,
    pub payload_len: usize,
    pub laced: bool,
}

/// Streamed Matroska header, track descriptors, chapters, and block byte spans,
/// retaining R16 [`crate::memory_budget::BudgetLease`] reservations for all
/// indexed allocations until dropped.
#[derive(Clone, Debug)]
pub struct MkvStreamIndex {
    pub tracks: Vec<MkvDemuxTrack>,
    pub blocks: Vec<MkvBlockSpan>,
    pub chapters: Vec<super::types::MarkerSpan>,
    pub duration_ms: u64,
    _leases: std::sync::Arc<Vec<crate::memory_budget::BudgetLease>>,
}

/// Streamed Matroska header metadata without collecting cluster block spans into
/// memory. Retains R16 [`crate::memory_budget::BudgetLease`] reservations for
/// parsed tracks and chapters until dropped.
#[derive(Debug)]
pub struct MkvStreamHeader {
    pub tracks: Vec<MkvDemuxTrack>,
    pub chapters: Vec<super::types::MarkerSpan>,
    pub timestamp_scale: u64,
    pub duration_ms: Option<u64>,
    pub segment_start: u64,
    pub segment_end: u64,
    pub segment_unknown: bool,
    _leases: Vec<crate::memory_budget::BudgetLease>,
}

/// O(1)-memory streaming cursor over Matroska blocks inside one Segment.
#[derive(Clone, Debug)]
pub struct MkvBlockCursor {
    segment_end: u64,
    segment_unknown: bool,
    timestamp_scale: u64,
    seg_pos: u64,
    in_cluster: bool,
    cluster_pos: u64,
    cluster_end: u64,
    cluster_unknown: bool,
    cluster_ts_ms: u64,
}

impl MkvBlockCursor {
    /// Start a forward block cursor at the beginning of the streamed Segment.
    pub fn new(header: &MkvStreamHeader) -> Self {
        Self {
            segment_end: header.segment_end,
            segment_unknown: header.segment_unknown,
            timestamp_scale: header.timestamp_scale,
            seg_pos: header.segment_start,
            in_cluster: false,
            cluster_pos: 0,
            cluster_end: 0,
            cluster_unknown: false,
            cluster_ts_ms: 0,
        }
    }

    /// Advance to the next Matroska block, optionally skipping tracks whose
    /// `track_number` differs from `track_filter` without reading their payloads.
    pub fn next_block<T: Read + Seek>(
        &mut self,
        reader: &mut T,
        track_filter: Option<u64>,
    ) -> R<Option<MkvBlockSpan>> {
        loop {
            if !self.in_cluster {
                if self.seg_pos >= self.segment_end {
                    return Ok(None);
                }
                let elem_start = self.seg_pos;
                reader
                    .seek(SeekFrom::Start(elem_start))
                    .map_err(|e| format!("Seek Matroska child: {e}"))?;
                let Some(cid) = stream_vint_id_reader(reader, &mut self.seg_pos, self.segment_end)?
                else {
                    self.seg_pos = self.segment_end;
                    return Ok(None);
                };
                if self.segment_unknown && cid == 0x1A45_DFA3 {
                    self.seg_pos = self.segment_end;
                    return Ok(None);
                }
                let Some(csz) =
                    stream_vint_size_reader(reader, &mut self.seg_pos, self.segment_end)?
                else {
                    self.seg_pos = self.segment_end;
                    return Ok(None);
                };
                let cdata = self.seg_pos;
                let cend = csz
                    .map(|s| cdata.saturating_add(s).min(self.segment_end))
                    .unwrap_or(self.segment_end);
                if cid == 0x1F43_B675 {
                    self.in_cluster = true;
                    self.cluster_pos = cdata;
                    self.cluster_end = cend;
                    self.cluster_unknown = csz.is_none();
                    self.cluster_ts_ms = 0;
                    self.seg_pos = cend;
                } else {
                    if cend <= elem_start {
                        self.seg_pos = self.segment_end;
                        return Ok(None);
                    }
                    self.seg_pos = cend;
                }
                continue;
            }

            if self.cluster_pos >= self.cluster_end {
                self.in_cluster = false;
                continue;
            }
            let child_start = self.cluster_pos;
            reader
                .seek(SeekFrom::Start(child_start))
                .map_err(|e| format!("Seek Matroska cluster child: {e}"))?;
            let Some(bid) = stream_vint_id_reader(reader, &mut self.cluster_pos, self.cluster_end)?
            else {
                self.in_cluster = false;
                continue;
            };
            if self.cluster_unknown && terminates_unknown_cluster(bid) {
                self.in_cluster = false;
                self.seg_pos = child_start;
                continue;
            }
            let Some(bsz) =
                stream_vint_size_reader(reader, &mut self.cluster_pos, self.cluster_end)?
            else {
                self.in_cluster = false;
                continue;
            };
            let bdata = self.cluster_pos;
            let bend = bsz
                .map(|s| bdata.saturating_add(s).min(self.cluster_end))
                .unwrap_or(self.cluster_end);
            if bend <= child_start {
                self.in_cluster = false;
                continue;
            }
            self.cluster_pos = bend;
            match bid {
                0xE7 => {
                    let raw_ts = read_ebml_uint_reader(reader, bdata, bend, "Cluster Timestamp")?;
                    self.cluster_ts_ms = raw_ts.saturating_mul(self.timestamp_scale) / 1_000_000;
                }
                0xA3 | 0xA1 => {
                    if let Some(span) = index_mkv_block_header(
                        reader,
                        bdata,
                        bend,
                        self.cluster_ts_ms,
                        self.timestamp_scale,
                    )? {
                        if track_filter.is_none_or(|target| span.track_number == target) {
                            return Ok(Some(span));
                        }
                    }
                }
                0xA0 => {
                    let mut gp = bdata;
                    let mut span_opt: Option<MkvBlockSpan> = None;
                    let mut dur_ms: Option<u64> = None;
                    let mut has_ref = false;
                    while gp < bend {
                        let gstart = gp;
                        reader
                            .seek(SeekFrom::Start(gstart))
                            .map_err(|e| format!("Seek Matroska block group: {e}"))?;
                        let Some(gid) = stream_vint_id_reader(reader, &mut gp, bend)? else {
                            break;
                        };
                        let Some(gsz) = stream_vint_size_reader(reader, &mut gp, bend)? else {
                            break;
                        };
                        let gdata = gp;
                        let gend = gsz
                            .map(|s| gdata.saturating_add(s).min(bend))
                            .unwrap_or(bend);
                        if gend <= gstart {
                            break;
                        }
                        match gid {
                            0xA1 => {
                                span_opt = index_mkv_block_header(
                                    reader,
                                    gdata,
                                    gend,
                                    self.cluster_ts_ms,
                                    self.timestamp_scale,
                                )?;
                            }
                            0x9B => {
                                let raw_d =
                                    read_ebml_uint_reader(reader, gdata, gend, "BlockDuration")?;
                                dur_ms =
                                    Some(raw_d.saturating_mul(self.timestamp_scale) / 1_000_000);
                            }
                            0xFB => {
                                has_ref = true;
                            }
                            _ => {}
                        }
                        gp = gend;
                    }
                    if let Some(mut span) = span_opt {
                        span.duration_ms = dur_ms;
                        span.keyframe = !has_ref;
                        if track_filter.is_none_or(|target| span.track_number == target) {
                            return Ok(Some(span));
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

fn stream_vint_id_reader<T: Read>(reader: &mut T, pos: &mut u64, limit: u64) -> R<Option<u32>> {
    if *pos >= limit {
        return Ok(None);
    }
    let mut first = [0u8; 1];
    if reader.read_exact(&mut first).is_err() {
        return Ok(None);
    }
    *pos += 1;
    let lead = first[0];
    if lead == 0 {
        return Ok(None);
    }
    // RFC 8794 §5: EBML Element IDs are 1..=4 octets.
    let len = lead.leading_zeros() as usize + 1;
    if len > 4 || *pos + (len as u64 - 1) > limit {
        return Ok(None);
    }
    let mut val = u32::from(lead);
    if len > 1 {
        let mut rest = [0u8; 3];
        reader
            .read_exact(&mut rest[..len - 1])
            .map_err(|e| format!("Read Matroska element id: {e}"))?;
        *pos += (len - 1) as u64;
        for &b in &rest[..len - 1] {
            val = (val << 8) | u32::from(b);
        }
    }
    Ok(Some(val))
}

fn stream_vint_size_reader<T: Read>(
    reader: &mut T,
    pos: &mut u64,
    limit: u64,
) -> R<Option<Option<u64>>> {
    if *pos >= limit {
        return Ok(None);
    }
    let mut first = [0u8; 1];
    if reader.read_exact(&mut first).is_err() {
        return Ok(None);
    }
    *pos += 1;
    let lead = first[0];
    if lead == 0 {
        return Ok(None);
    }
    // RFC 8794 §4: EBML Variable-Size Integer Data Sizes are 1..=8 octets.
    let len = lead.leading_zeros() as usize + 1;
    if len > 8 || *pos + (len as u64 - 1) > limit {
        return Ok(None);
    }
    let mask = if len == 8 { 0 } else { (1u8 << (8 - len)) - 1 };
    let mut val = u64::from(lead & mask);
    let mut all_ones = (lead & mask) == mask;
    if len > 1 {
        let mut rest = [0u8; 7];
        reader
            .read_exact(&mut rest[..len - 1])
            .map_err(|e| format!("Read Matroska element size: {e}"))?;
        *pos += (len - 1) as u64;
        for &b in &rest[..len - 1] {
            val = (val << 8) | u64::from(b);
            if b != 0xFF {
                all_ones = false;
            }
        }
    }
    Ok(Some(if all_ones { None } else { Some(val) }))
}

fn read_ebml_uint_reader<T: Read + Seek>(
    reader: &mut T,
    start: u64,
    end: u64,
    element_name: &str,
) -> R<u64> {
    let raw_len = end.saturating_sub(start);
    // RFC 8794 §7.2: EBML Unsigned Integer Elements declare a length from 0 to 8 octets.
    if raw_len > 8 {
        return Err(format!(
            "Matroska {element_name} element length {raw_len} exceeds RFC 8794 8-octet uinteger limit"
        ));
    }
    let len = raw_len as usize;
    if len == 0 {
        return Ok(0);
    }
    reader
        .seek(SeekFrom::Start(start))
        .map_err(|e| format!("Seek Matroska {element_name}: {e}"))?;
    let mut buf = [0u8; 8];
    reader
        .read_exact(&mut buf[..len])
        .map_err(|e| format!("Read Matroska {element_name}: {e}"))?;
    Ok(read_ebml_uint_slice(&buf[..len]))
}

fn read_ebml_f64_reader<T: Read + Seek>(reader: &mut T, start: u64, end: u64) -> R<f64> {
    let raw_len = end.saturating_sub(start);
    // RFC 8794 §7.3: EBML Float Elements are 0, 4 (IEEE 754 binary32), or 8 (binary64) octets.
    if raw_len != 4 && raw_len != 8 {
        return Ok(0.0);
    }
    let len = raw_len as usize;
    reader
        .seek(SeekFrom::Start(start))
        .map_err(|e| format!("Seek Matroska float: {e}"))?;
    let mut buf = [0u8; 8];
    reader
        .read_exact(&mut buf[..len])
        .map_err(|e| format!("Read Matroska float: {e}"))?;
    Ok(read_ebml_f64_slice(&buf[..len]))
}

fn read_reader_bytes_accounted<T: Read + Seek>(
    reader: &mut T,
    start: u64,
    end: u64,
    scope: &'static str,
    what: &str,
    yolo: bool,
) -> R<(Vec<u8>, crate::memory_budget::BudgetLease)> {
    let len = usize::try_from(end.saturating_sub(start))
        .map_err(|_| format!("Matroska {what} exceeds host memory"))?;
    if len == 0 {
        return Ok((Vec::new(), crate::memory_budget::BudgetLease::empty()));
    }
    let mut acc =
        crate::memory_budget::AccountedVec::<u8>::try_with_exact_capacity(len, scope, what, yolo)?;
    acc.resize_filled(len, 0, what)?;
    reader
        .seek(SeekFrom::Start(start))
        .map_err(|e| format!("Seek Matroska {what}: {e}"))?;
    reader
        .read_exact(acc.as_mut_slice())
        .map_err(|e| format!("Read Matroska {what}: {e}"))?;
    Ok(acc.into_parts())
}

fn read_reader_utf8_accounted<T: Read + Seek>(
    reader: &mut T,
    start: u64,
    end: u64,
    scope: &'static str,
    what: &str,
    yolo: bool,
) -> R<(String, crate::memory_budget::BudgetLease)> {
    let (raw, raw_lease) = read_reader_bytes_accounted(reader, start, end, scope, what, yolo)?;
    match String::from_utf8(raw) {
        Ok(text) => Ok((text, raw_lease)),
        Err(err) => {
            let bytes = err.into_bytes();
            let lossy = String::from_utf8_lossy(&bytes);
            let mut accounted = crate::memory_budget::AccountedVec::<u8>::try_with_exact_capacity(
                lossy.len(),
                scope,
                what,
                yolo,
            )?;
            accounted.extend_from_slice(lossy.as_bytes())?;
            drop(bytes);
            drop(raw_lease);
            let (vec, lease) = accounted.into_parts();
            let text =
                String::from_utf8(vec).map_err(|e| format!("Decode Matroska {what} UTF-8: {e}"))?;
            Ok((text, lease))
        }
    }
}

fn stream_mkv_info<T: Read + Seek>(
    reader: &mut T,
    start: u64,
    end: u64,
    timestamp_scale: &mut u64,
    duration_raw: &mut f64,
) -> R<()> {
    let mut pos = start;
    while pos < end {
        let elem_start = pos;
        reader
            .seek(SeekFrom::Start(elem_start))
            .map_err(|e| format!("Seek Matroska Info child: {e}"))?;
        let Some(iid) = stream_vint_id_reader(reader, &mut pos, end)? else {
            break;
        };
        let Some(isz) = stream_vint_size_reader(reader, &mut pos, end)? else {
            break;
        };
        let idata = pos;
        let iend = isz.map(|s| idata.saturating_add(s).min(end)).unwrap_or(end);
        if iend <= elem_start {
            break;
        }
        match iid {
            0x2AD7_B1 => {
                *timestamp_scale =
                    read_ebml_uint_reader(reader, idata, iend, "TimestampScale")?.max(1);
            }
            0x4489 => {
                *duration_raw = read_ebml_f64_reader(reader, idata, iend)?;
            }
            _ => {}
        }
        pos = iend;
    }
    Ok(())
}

fn stream_mkv_tracks<T: Read + Seek>(
    reader: &mut T,
    start: u64,
    end: u64,
    yolo: bool,
) -> R<(Vec<MkvDemuxTrack>, Vec<crate::memory_budget::BudgetLease>)> {
    let mut tracks =
        crate::memory_budget::AccountedVec::<MkvDemuxTrack>::new("mkv_stream:tracks", yolo);
    let mut leases = Vec::new();
    let mut pos = start;
    while pos < end {
        let elem_start = pos;
        reader
            .seek(SeekFrom::Start(elem_start))
            .map_err(|e| format!("Seek Matroska Tracks child: {e}"))?;
        let Some(id) = stream_vint_id_reader(reader, &mut pos, end)? else {
            break;
        };
        let Some(sz) = stream_vint_size_reader(reader, &mut pos, end)? else {
            break;
        };
        let data_start = pos;
        let data_end = sz
            .map(|s| data_start.saturating_add(s).min(end))
            .unwrap_or(end);
        if data_end <= elem_start {
            break;
        }
        if id == 0xAE {
            let mut tr = MkvDemuxTrack {
                track_number: 0,
                track_type: 0,
                codec_id: String::new(),
                codec_private: Vec::new(),
                language: *b"und",
                name: String::new(),
                default_track: true,
                default_duration_ns: 0,
                width: 0,
                height: 0,
                sample_rate: 48_000,
                channels: 2,
                bit_depth: 16,
            };
            let mut entry_leases = Vec::new();
            let mut ep = data_start;
            while ep < data_end {
                let e_start = ep;
                reader
                    .seek(SeekFrom::Start(e_start))
                    .map_err(|e| format!("Seek Matroska TrackEntry child: {e}"))?;
                let Some(eid) = stream_vint_id_reader(reader, &mut ep, data_end)? else {
                    break;
                };
                let Some(esz) = stream_vint_size_reader(reader, &mut ep, data_end)? else {
                    break;
                };
                let edata = ep;
                let eend = esz
                    .map(|s| edata.saturating_add(s).min(data_end))
                    .unwrap_or(data_end);
                if eend <= e_start {
                    break;
                }
                match eid {
                    0xD7 => {
                        tr.track_number =
                            read_ebml_uint_reader(reader, edata, eend, "TrackNumber")?;
                    }
                    0x83 => {
                        tr.track_type = read_ebml_uint_reader(reader, edata, eend, "TrackType")?;
                    }
                    0x86 => {
                        let (text, lease) = read_reader_utf8_accounted(
                            reader,
                            edata,
                            eend,
                            "mkv_stream:codec_id",
                            "CodecID",
                            yolo,
                        )?;
                        tr.codec_id = text;
                        if lease.reserved_bytes() > 0 {
                            entry_leases.push(lease);
                        }
                    }
                    0x63A2 => {
                        let (bytes, lease) = read_reader_bytes_accounted(
                            reader,
                            edata,
                            eend,
                            "mkv_stream:codec_private",
                            "CodecPrivate",
                            yolo,
                        )?;
                        tr.codec_private = bytes;
                        if lease.reserved_bytes() > 0 {
                            entry_leases.push(lease);
                        }
                    }
                    0x22B59C if eend.saturating_sub(edata) >= 3 => {
                        reader
                            .seek(SeekFrom::Start(edata))
                            .map_err(|e| format!("Seek Matroska Language: {e}"))?;
                        let mut lang = [0u8; 3];
                        reader
                            .read_exact(&mut lang)
                            .map_err(|e| format!("Read Matroska Language: {e}"))?;
                        tr.language = lang;
                    }
                    0x536E => {
                        let (text, lease) = read_reader_utf8_accounted(
                            reader,
                            edata,
                            eend,
                            "mkv_stream:track_name",
                            "TrackName",
                            yolo,
                        )?;
                        tr.name = text;
                        if lease.reserved_bytes() > 0 {
                            entry_leases.push(lease);
                        }
                    }
                    0x88 => {
                        tr.default_track =
                            read_ebml_uint_reader(reader, edata, eend, "FlagDefault")? != 0;
                    }
                    0x23E383 => {
                        tr.default_duration_ns =
                            read_ebml_uint_reader(reader, edata, eend, "DefaultDuration")?;
                    }
                    0xE0 => {
                        let mut vp = edata;
                        while vp < eend {
                            let v_start = vp;
                            reader
                                .seek(SeekFrom::Start(v_start))
                                .map_err(|e| format!("Seek Matroska Video child: {e}"))?;
                            let Some(vid) = stream_vint_id_reader(reader, &mut vp, eend)? else {
                                break;
                            };
                            let Some(vs) = stream_vint_size_reader(reader, &mut vp, eend)? else {
                                break;
                            };
                            let vd = vp;
                            let ve = vs.map(|s| vd.saturating_add(s).min(eend)).unwrap_or(eend);
                            if ve <= v_start {
                                break;
                            }
                            match vid {
                                0xB0 => {
                                    let w = read_ebml_uint_reader(reader, vd, ve, "PixelWidth")?;
                                    tr.width = u32::try_from(w).map_err(|_| {
                                        format!("Matroska PixelWidth {w} exceeds u32 range")
                                    })?;
                                }
                                0xBA => {
                                    let h = read_ebml_uint_reader(reader, vd, ve, "PixelHeight")?;
                                    tr.height = u32::try_from(h).map_err(|_| {
                                        format!("Matroska PixelHeight {h} exceeds u32 range")
                                    })?;
                                }
                                _ => {}
                            }
                            vp = ve;
                        }
                    }
                    0xE1 => {
                        let mut ap = edata;
                        while ap < eend {
                            let a_start = ap;
                            reader
                                .seek(SeekFrom::Start(a_start))
                                .map_err(|e| format!("Seek Matroska Audio child: {e}"))?;
                            let Some(aid) = stream_vint_id_reader(reader, &mut ap, eend)? else {
                                break;
                            };
                            let Some(asz) = stream_vint_size_reader(reader, &mut ap, eend)? else {
                                break;
                            };
                            let ad = ap;
                            let ae = asz.map(|s| ad.saturating_add(s).min(eend)).unwrap_or(eend);
                            if ae <= a_start {
                                break;
                            }
                            match aid {
                                0xB5 => {
                                    tr.sample_rate =
                                        read_ebml_f64_reader(reader, ad, ae)?.round() as u32;
                                }
                                0x9F => {
                                    let ch = read_ebml_uint_reader(reader, ad, ae, "Channels")?;
                                    tr.channels = u16::try_from(ch).map_err(|_| {
                                        format!("Matroska Channels {ch} exceeds u16 range")
                                    })?;
                                }
                                0x6264 => {
                                    tr.bit_depth =
                                        read_ebml_uint_reader(reader, ad, ae, "BitDepth")?;
                                }
                                _ => {}
                            }
                            ap = ae;
                        }
                    }
                    _ => {}
                }
                ep = eend;
            }
            if tr.track_number > 0 {
                tracks.push(tr)?;
                leases.extend(entry_leases);
            }
        }
        pos = data_end;
    }
    let (tracks_vec, tracks_lease) = tracks.into_parts();
    if tracks_lease.reserved_bytes() > 0 {
        leases.push(tracks_lease);
    }
    Ok((tracks_vec, leases))
}

fn stream_mkv_chapters<T: Read + Seek>(
    reader: &mut T,
    start: u64,
    end: u64,
    yolo: bool,
) -> R<(
    Vec<super::types::MarkerSpan>,
    Vec<crate::memory_budget::BudgetLease>,
)> {
    let mut chapters = crate::memory_budget::AccountedVec::<super::types::MarkerSpan>::new(
        "mkv_stream:chapters",
        yolo,
    );
    let mut label_bytes = 0u64;
    let mut label_lease = crate::memory_budget::BudgetLease::empty();
    let mut pos = start;
    while pos < end {
        let elem_start = pos;
        reader
            .seek(SeekFrom::Start(elem_start))
            .map_err(|e| format!("Seek Matroska Chapters child: {e}"))?;
        let Some(id) = stream_vint_id_reader(reader, &mut pos, end)? else {
            break;
        };
        let Some(sz) = stream_vint_size_reader(reader, &mut pos, end)? else {
            break;
        };
        let ed_start = pos;
        let ed_end = sz
            .map(|s| ed_start.saturating_add(s).min(end))
            .unwrap_or(end);
        if ed_end <= elem_start {
            break;
        }
        if id == 0x45B9 {
            let mut ep = ed_start;
            while ep < ed_end {
                let e_start = ep;
                reader
                    .seek(SeekFrom::Start(e_start))
                    .map_err(|e| format!("Seek Matroska EditionEntry child: {e}"))?;
                let Some(eid) = stream_vint_id_reader(reader, &mut ep, ed_end)? else {
                    break;
                };
                let Some(esz) = stream_vint_size_reader(reader, &mut ep, ed_end)? else {
                    break;
                };
                let atom_start = ep;
                let atom_end = esz
                    .map(|s| atom_start.saturating_add(s).min(ed_end))
                    .unwrap_or(ed_end);
                if atom_end <= e_start {
                    break;
                }
                if eid == 0xB6 {
                    let mut ap = atom_start;
                    let mut start_ms = 0u64;
                    let mut end_ms = 0u64;
                    let mut label = String::new();
                    while ap < atom_end {
                        let a_start = ap;
                        reader
                            .seek(SeekFrom::Start(a_start))
                            .map_err(|e| format!("Seek Matroska ChapterAtom child: {e}"))?;
                        let Some(aid) = stream_vint_id_reader(reader, &mut ap, atom_end)? else {
                            break;
                        };
                        let Some(asz) = stream_vint_size_reader(reader, &mut ap, atom_end)? else {
                            break;
                        };
                        let ad = ap;
                        let ae = asz
                            .map(|s| ad.saturating_add(s).min(atom_end))
                            .unwrap_or(atom_end);
                        if ae <= a_start {
                            break;
                        }
                        match aid {
                            0x91 => {
                                start_ms =
                                    read_ebml_uint_reader(reader, ad, ae, "ChapterTimeStart")?
                                        / 1_000_000;
                            }
                            0x92 => {
                                end_ms = read_ebml_uint_reader(reader, ad, ae, "ChapterTimeEnd")?
                                    / 1_000_000;
                            }
                            0x80 => {
                                let mut dp = ad;
                                while dp < ae {
                                    let d_start = dp;
                                    reader.seek(SeekFrom::Start(d_start)).map_err(|e| {
                                        format!("Seek Matroska ChapterDisplay: {e}")
                                    })?;
                                    let Some(did) = stream_vint_id_reader(reader, &mut dp, ae)?
                                    else {
                                        break;
                                    };
                                    let Some(dsz) = stream_vint_size_reader(reader, &mut dp, ae)?
                                    else {
                                        break;
                                    };
                                    let dd = dp;
                                    let de =
                                        dsz.map(|s| dd.saturating_add(s).min(ae)).unwrap_or(ae);
                                    if de <= d_start {
                                        break;
                                    }
                                    if did == 0x85 && label.is_empty() {
                                        let (raw_label, _tmp_lease) = read_reader_utf8_accounted(
                                            reader,
                                            dd,
                                            de,
                                            "mkv_stream:chapter_label",
                                            "ChapString",
                                            yolo,
                                        )?;
                                        let trimmed = raw_label.trim();
                                        let mut out_label = String::new();
                                        out_label
                                            .try_reserve_exact(trimmed.len())
                                            .map_err(|e| format!("Allocate chapter label: {e}"))?;
                                        out_label.push_str(trimmed);
                                        label = out_label;
                                    }
                                    dp = de;
                                }
                            }
                            _ => {}
                        }
                        ap = ae;
                    }
                    let idx = chapters.len() + 1;
                    let final_label = if label.is_empty() {
                        format!("Chapter {idx}")
                    } else {
                        label
                    };
                    label_bytes = label_bytes.saturating_add(final_label.capacity() as u64);
                    label_lease.resize("mkv_stream:chapter_labels", label_bytes, yolo)?;
                    chapters.push(super::types::MarkerSpan {
                        start_ms,
                        end_ms,
                        kind: super::types::MarkerKind::Chapter,
                        label: final_label,
                    })?;
                }
                ep = atom_end;
            }
            if !chapters.is_empty() {
                break;
            }
        }
        pos = ed_end;
    }
    let (mut chapters_vec, chapters_lease) = chapters.into_parts();
    for i in 0..chapters_vec.len().saturating_sub(1) {
        if chapters_vec[i].end_ms <= chapters_vec[i].start_ms {
            chapters_vec[i].end_ms = chapters_vec[i + 1].start_ms;
        }
    }
    let mut leases = Vec::new();
    if chapters_lease.reserved_bytes() > 0 {
        leases.push(chapters_lease);
    }
    if label_lease.reserved_bytes() > 0 {
        leases.push(label_lease);
    }
    Ok((chapters_vec, leases))
}

fn index_mkv_block_header<T: Read + Seek>(
    reader: &mut T,
    block_start: u64,
    block_end: u64,
    cluster_ts_ms: u64,
    timestamp_scale: u64,
) -> R<Option<MkvBlockSpan>> {
    // RFC 9559 §10.1 / §10.2 Block / SimpleBlock header: 1..=8 byte EBML VINT
    // track number (RFC 8794 §4) + 2-byte int16 timestamp + 1-byte flags = 4..=11 bytes.
    const MKV_BLOCK_HEADER_MIN_BYTES: usize = 4;
    const MKV_BLOCK_HEADER_MAX_BYTES: usize = 11;
    let block_len = usize::try_from(block_end.saturating_sub(block_start))
        .map_err(|_| "Matroska block exceeds addressable size".to_string())?;
    if block_len < MKV_BLOCK_HEADER_MIN_BYTES {
        return Ok(None);
    }
    let header_read = block_len.min(MKV_BLOCK_HEADER_MAX_BYTES);
    let mut hdr = [0u8; MKV_BLOCK_HEADER_MAX_BYTES];
    reader
        .seek(SeekFrom::Start(block_start))
        .map_err(|e| format!("Seek Matroska block: {e}"))?;
    reader
        .read_exact(&mut hdr[..header_read])
        .map_err(|e| format!("Read Matroska block header: {e}"))?;
    let Some((Some(track_number), after_track)) = read_vint_size_slice(&hdr[..header_read], 0)
    else {
        return Ok(None);
    };
    if after_track + 3 > header_read {
        return Ok(None);
    }
    let rel_ts = i16::from_be_bytes([hdr[after_track], hdr[after_track + 1]]);
    let flags = hdr[after_track + 2];
    let keyframe = (flags & 0x80) != 0;
    let lacing = (flags >> 1) & 3;
    let payload_rel = after_track + 3;
    let pts_ms = if rel_ts >= 0 {
        cluster_ts_ms.saturating_add((rel_ts as u64).saturating_mul(timestamp_scale) / 1_000_000)
    } else {
        cluster_ts_ms.saturating_sub(
            (rel_ts.unsigned_abs() as u64).saturating_mul(timestamp_scale) / 1_000_000,
        )
    };
    Ok(Some(MkvBlockSpan {
        track_number,
        pts_ms,
        duration_ms: None,
        keyframe,
        block_offset: block_start,
        block_len,
        payload_offset: block_start + payload_rel as u64,
        payload_len: block_len.saturating_sub(payload_rel),
        laced: lacing != 0,
    }))
}

/// Read one Matroska block into the reusable accounted buffer `raw` and invoke
/// `on_frame(frame_index, frame_count, frame_bytes)` for each unlaced frame
/// without cloning frame payloads.
pub fn for_each_mkv_block_frame(
    file: &mut File,
    span: &MkvBlockSpan,
    raw: &mut crate::memory_budget::AccountedVec<u8>,
    mut on_frame: impl FnMut(u64, u64, &[u8]) -> R<()>,
) -> R<()> {
    if !span.laced {
        raw.resize_filled(span.payload_len, 0, "Matroska block payload")?;
        file.seek(SeekFrom::Start(span.payload_offset))
            .map_err(|e| format!("Seek Matroska block payload: {e}"))?;
        file.read_exact(raw.as_mut_slice())
            .map_err(|e| format!("Read Matroska block payload: {e}"))?;
        return on_frame(0, 1, raw.as_slice());
    }
    raw.resize_filled(span.block_len, 0, "laced Matroska block")?;
    file.seek(SeekFrom::Start(span.block_offset))
        .map_err(|e| format!("Seek laced Matroska block: {e}"))?;
    file.read_exact(raw.as_mut_slice())
        .map_err(|e| format!("Read laced Matroska block: {e}"))?;
    let (track_number, _, _, frames) =
        parse_block_frames(raw.as_slice()).ok_or("Invalid laced Matroska block")?;
    if track_number != span.track_number {
        return Err("Matroska block track changed after indexing".into());
    }
    let count = u64::try_from(frames.len()).map_err(|_| "Matroska lace count overflow")?;
    for (index, frame) in frames.into_iter().enumerate() {
        let index = u64::try_from(index).map_err(|_| "Matroska lace index overflow")?;
        on_frame(index, count, frame)?;
    }
    Ok(())
}

/// Read the decoded payload bytes for one indexed Matroska block from an open file.
pub fn read_mkv_block_span(file: &mut File, span: &MkvBlockSpan, out: &mut Vec<u8>) -> R<()> {
    let yolo = crate::memory_budget::effective_config().mode.is_yolo();
    out.clear();
    if !span.laced {
        let _lease = crate::memory_budget::BudgetLease::reserve(
            "mkv_stream:block_payload",
            span.payload_len as u64,
            yolo,
        )?;
        file.seek(SeekFrom::Start(span.payload_offset))
            .map_err(|e| format!("Seek Matroska block payload: {e}"))?;
        out.try_reserve_exact(span.payload_len)
            .map_err(|e| format!("Allocate Matroska block payload: {e}"))?;
        out.resize(span.payload_len, 0);
        file.read_exact(out)
            .map_err(|e| format!("Read Matroska block payload: {e}"))?;
        return Ok(());
    }
    let mut raw = crate::memory_budget::AccountedVec::<u8>::try_with_exact_capacity(
        span.block_len,
        "mkv_stream:laced_block",
        "laced Matroska block",
        yolo,
    )?;
    raw.resize_filled(span.block_len, 0, "laced Matroska block")?;
    file.seek(SeekFrom::Start(span.block_offset))
        .map_err(|e| format!("Seek laced Matroska block: {e}"))?;
    file.read_exact(raw.as_mut_slice())
        .map_err(|e| format!("Read laced Matroska block: {e}"))?;
    let (track_number, _, _, frames) =
        parse_block_frames(raw.as_slice()).ok_or("Invalid laced Matroska block")?;
    if track_number != span.track_number {
        return Err("Matroska block track changed after indexing".into());
    }
    let total_len: usize = frames
        .iter()
        .try_fold(0usize, |acc, frame| acc.checked_add(frame.len()))
        .ok_or("Laced Matroska block payload length overflow")?;
    let _out_lease = crate::memory_budget::BudgetLease::reserve(
        "mkv_stream:block_payload",
        total_len as u64,
        yolo,
    )?;
    out.try_reserve_exact(total_len)
        .map_err(|e| format!("Allocate laced Matroska payload: {e}"))?;
    for frame in frames {
        out.extend_from_slice(frame);
    }
    Ok(())
}

/// Read one indexed Matroska block as its individual laced frames while
/// accounting for temporary block and output frame allocations under R16.
pub fn read_mkv_block_span_frames(
    file: &mut File,
    span: &MkvBlockSpan,
    out: &mut Vec<Vec<u8>>,
) -> R<()> {
    let yolo = crate::memory_budget::effective_config().mode.is_yolo();
    out.clear();
    if !span.laced {
        let mut frame = Vec::new();
        read_mkv_block_span(file, span, &mut frame)?;
        out.push(frame);
        return Ok(());
    }
    let mut raw = crate::memory_budget::AccountedVec::<u8>::try_with_exact_capacity(
        span.block_len,
        "mkv_stream:laced_block",
        "laced Matroska block",
        yolo,
    )?;
    raw.resize_filled(span.block_len, 0, "laced Matroska block")?;
    file.seek(SeekFrom::Start(span.block_offset))
        .map_err(|e| format!("Seek laced Matroska block: {e}"))?;
    file.read_exact(raw.as_mut_slice())
        .map_err(|e| format!("Read laced Matroska block: {e}"))?;
    let (track_number, _, _, frames) =
        parse_block_frames(raw.as_slice()).ok_or("Invalid laced Matroska block")?;
    if track_number != span.track_number {
        return Err("Matroska block track changed after indexing".into());
    }
    let frame_bytes: usize = frames
        .iter()
        .try_fold(0usize, |acc, frame| acc.checked_add(frame.len()))
        .ok_or("Laced Matroska frames length overflow")?;
    let vec_table_bytes = frames
        .len()
        .checked_mul(std::mem::size_of::<Vec<u8>>())
        .ok_or("Laced Matroska frame table overflow")?;
    let out_bytes = frame_bytes
        .checked_add(vec_table_bytes)
        .ok_or("Laced Matroska frame allocation overflow")?;
    let _out_lease = crate::memory_budget::BudgetLease::reserve(
        "mkv_stream:laced_frames",
        out_bytes as u64,
        yolo,
    )?;
    out.try_reserve(frames.len())
        .map_err(|e| format!("Allocate laced Matroska frames: {e}"))?;
    for frame in frames {
        let mut copy = Vec::new();
        copy.try_reserve_exact(frame.len())
            .map_err(|e| format!("Allocate laced Matroska frame: {e}"))?;
        copy.extend_from_slice(frame);
        out.push(copy);
    }
    Ok(())
}

/// Stream Matroska Segment Info, Tracks, and Chapters directly from disk
/// without collecting cluster block spans into memory or imposing a fixed
/// metadata-size cap.
pub fn read_mkv_stream_header(path: &Path, yolo: bool) -> R<MkvStreamHeader> {
    let file = File::open(path).map_err(|e| format!("Open Matroska {}: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("Stat Matroska {}: {e}", path.display()))?
        .len();
    let mut reader = BufReader::new(file);
    let mut timestamp_scale = 1_000_000u64;
    let mut duration_raw = 0f64;
    let mut tracks = Vec::new();
    let mut chapters = Vec::new();
    let mut track_leases = Vec::new();
    let mut chapter_leases = Vec::new();
    let mut segment_start = 0u64;
    let mut segment_end = 0u64;
    let mut segment_unknown = false;

    let mut pos = 0u64;
    while pos < file_len {
        let top_start = pos;
        reader
            .seek(SeekFrom::Start(top_start))
            .map_err(|e| format!("Seek Matroska segment: {e}"))?;
        let Some(id) = stream_vint_id_reader(&mut reader, &mut pos, file_len)? else {
            break;
        };
        let Some(sz) = stream_vint_size_reader(&mut reader, &mut pos, file_len)? else {
            break;
        };
        let data_start = pos;
        let end = sz
            .map(|s| data_start.saturating_add(s).min(file_len))
            .unwrap_or(file_len);
        if id != 0x1853_8067 {
            if end <= top_start {
                break;
            }
            pos = end;
            continue;
        }
        segment_start = data_start;
        segment_end = end;
        segment_unknown = sz.is_none();
        let mut child = data_start;
        while child < segment_end {
            let elem_start = child;
            reader
                .seek(SeekFrom::Start(elem_start))
                .map_err(|e| format!("Seek Matroska child: {e}"))?;
            let Some(cid) = stream_vint_id_reader(&mut reader, &mut child, segment_end)? else {
                break;
            };
            if segment_unknown && cid == 0x1A45_DFA3 {
                segment_end = elem_start;
                break;
            }
            let Some(csz) = stream_vint_size_reader(&mut reader, &mut child, segment_end)? else {
                break;
            };
            let cdata = child;
            let cend = csz
                .map(|s| cdata.saturating_add(s).min(segment_end))
                .unwrap_or(segment_end);
            if cend <= elem_start {
                break;
            }
            match cid {
                0x1549_A966 => {
                    stream_mkv_info(
                        &mut reader,
                        cdata,
                        cend,
                        &mut timestamp_scale,
                        &mut duration_raw,
                    )?;
                    child = cend;
                }
                0x1654_AE6B => {
                    let (parsed_tracks, parsed_leases) =
                        stream_mkv_tracks(&mut reader, cdata, cend, yolo)?;
                    tracks = parsed_tracks;
                    track_leases = parsed_leases;
                    child = cend;
                }
                0x1043_A770 => {
                    let (parsed_chapters, parsed_leases) =
                        stream_mkv_chapters(&mut reader, cdata, cend, yolo)?;
                    chapters = parsed_chapters;
                    chapter_leases = parsed_leases;
                    child = cend;
                }
                0x1F43_B675 if csz.is_none() => {
                    let mut cp = cdata;
                    while cp < segment_end {
                        let c_elem = cp;
                        reader
                            .seek(SeekFrom::Start(c_elem))
                            .map_err(|e| format!("Seek Matroska cluster child: {e}"))?;
                        let Some(bid) = stream_vint_id_reader(&mut reader, &mut cp, segment_end)?
                        else {
                            cp = segment_end;
                            break;
                        };
                        if terminates_unknown_cluster(bid) {
                            cp = c_elem;
                            break;
                        }
                        let Some(bsz) = stream_vint_size_reader(&mut reader, &mut cp, segment_end)?
                        else {
                            cp = segment_end;
                            break;
                        };
                        let Some(bval) = bsz else {
                            cp = segment_end;
                            break;
                        };
                        let bend = cp.saturating_add(bval).min(segment_end);
                        if bend <= c_elem {
                            cp = segment_end;
                            break;
                        }
                        cp = bend;
                    }
                    child = cp;
                }
                _ => {
                    child = cend;
                }
            }
        }
        break;
    }

    let duration_ms = if duration_raw > 0.0 {
        Some((duration_raw * timestamp_scale as f64 / 1_000_000.0).round() as u64)
    } else {
        None
    };
    let mut leases = track_leases;
    leases.extend(chapter_leases);
    Ok(MkvStreamHeader {
        tracks,
        chapters,
        timestamp_scale,
        duration_ms,
        segment_start,
        segment_end,
        segment_unknown,
        _leases: leases,
    })
}

/// Stream-index tracks, chapters, and block byte offsets from a Matroska (`.mkv`)
/// file without reading media payloads into RAM, accounting for all retained
/// metadata and block spans under the active R16 memory budget.
pub fn index_mkv_media(path: &Path) -> R<MkvStreamIndex> {
    let yolo = crate::memory_budget::effective_config().mode.is_yolo();
    let header = read_mkv_stream_header(path, yolo)?;
    let mut cursor = MkvBlockCursor::new(&header);
    let file = File::open(path).map_err(|e| format!("Open Matroska {}: {e}", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut blocks_acc =
        crate::memory_budget::AccountedVec::<MkvBlockSpan>::new("mkv_stream:blocks", yolo);
    let mut max_pts_ms = 0u64;
    while let Some(span) = cursor.next_block(&mut reader, None)? {
        max_pts_ms = max_pts_ms.max(span.pts_ms);
        blocks_acc.push(span)?;
    }
    let (blocks, blocks_lease) = blocks_acc.into_parts();
    let duration_ms = header.duration_ms.unwrap_or(max_pts_ms);
    let mut leases = header._leases;
    if blocks_lease.reserved_bytes() > 0 {
        leases.push(blocks_lease);
    }
    Ok(MkvStreamIndex {
        tracks: header.tracks,
        blocks,
        chapters: header.chapters,
        duration_ms,
        _leases: std::sync::Arc::new(leases),
    })
}

fn psi_sections(buffer: &mut Vec<u8>, data: &[u8], result: &mut Vec<Vec<u8>>) -> R<()> {
    buffer.extend_from_slice(data);
    let mut pos = 0usize;
    while pos < buffer.len() {
        if buffer[pos] == 0xFF {
            pos = buffer.len();
            break;
        }
        let section = &buffer[pos..];
        if section.len() < 3 {
            break;
        }
        let length = (usize::from(section[1] & 0x0F) << 8) | usize::from(section[2]);
        if !(4..=1021).contains(&length) {
            return Err("Invalid program table section length".into());
        }
        let total = 3 + length;
        if section.len() < total {
            break;
        }
        result.push(section[..total].to_vec());
        pos += total;
    }
    buffer.drain(..pos);
    Ok(())
}

fn psi_table_packet(
    pid: u16,
    start: bool,
    payload: &[u8],
    buffers: &mut BTreeMap<u16, Vec<u8>>,
) -> R<Vec<Vec<u8>>> {
    let buffer = buffers.entry(pid).or_default();
    let mut result = Vec::new();
    if start {
        let pointer = usize::from(*payload.first().ok_or("Missing program table pointer")?);
        let body = payload
            .get(1 + pointer..)
            .ok_or("Invalid program table pointer")?;
        if !buffer.is_empty() {
            psi_sections(buffer, &payload[1..1 + pointer], &mut result)?;
            if !buffer.is_empty() {
                return Err("Incomplete program table section".into());
            }
        }
        psi_sections(buffer, body, &mut result)?;
    } else if !buffer.is_empty() {
        psi_sections(buffer, payload, &mut result)?;
    }
    Ok(result)
}

fn parse_pmt_streams_checked(table: &[u8]) -> R<Vec<(u16, TsStreamKind, [u8; 3])>> {
    let mut out = Vec::new();
    if table.len() < 16 || table[0] != 2 || (table[5] & 1) == 0 {
        return Ok(out);
    }
    let info_len = (usize::from(table[10] & 0x0F) << 8) | usize::from(table[11]);
    let section_end = table.len() - 4;
    let mut pos = 12 + info_len;
    if pos > section_end {
        return Err("Invalid transport program info length".into());
    }
    while pos + 5 <= section_end {
        let stype = table[pos];
        let pid = (u16::from(table[pos + 1] & 0x1F) << 8) | u16::from(table[pos + 2]);
        let dlen = (usize::from(table[pos + 3] & 0x0F) << 8) | usize::from(table[pos + 4]);
        let end = pos + 5 + dlen;
        if end > section_end {
            return Err("Invalid transport descriptor length".into());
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
                return Err("Invalid transport descriptor".into());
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
    Ok(out)
}

fn parse_pes_pts(pes: &[u8]) -> Option<u64> {
    if pes.len() < 14 || pes[..3] != [0, 0, 1] {
        return None;
    }
    let flags2 = pes[7];
    let hdr_len = pes[8] as usize;
    if (flags2 & 0x80) != 0 && hdr_len >= 5 {
        let p = &pes[9..14];
        let v = ((u64::from(p[0] & 0x0E)) << 29)
            | (u64::from(p[1]) << 22)
            | ((u64::from(p[2] & 0xFE)) << 14)
            | (u64::from(p[3]) << 7)
            | (u64::from(p[4]) >> 1);
        Some(v)
    } else {
        None
    }
}

fn parse_pes_pts_and_payload_strict(pes: &[u8]) -> R<(Option<u64>, &[u8])> {
    if pes.len() < 9 || pes[..3] != [0, 0, 1] {
        return Err("Invalid transport subtitle PES header".into());
    }
    let flags2 = pes[7];
    let hdr_len = usize::from(pes[8]);
    let payload_start = 9 + hdr_len;
    let pes_len = usize::from(u16::from_be_bytes([pes[4], pes[5]]));
    let end = if pes_len == 0 { pes.len() } else { 6 + pes_len };
    if end > pes.len() || payload_start > end {
        return Err("Truncated transport subtitle PES packet".into());
    }
    let pts = if (flags2 & 0x80) != 0 {
        if hdr_len < 5 || payload_start < 14 {
            return Err("Truncated transport subtitle PES PTS".into());
        }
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
    Ok((pts, &pes[payload_start..end]))
}

/// Extract all HDMV PGS (`0x90`, `S_HDMV/PGS`) subtitle streams and their
/// Display Sets (aligned to the stream's earliest PTS) from an MPEG-TS / `.m2ts`
/// transport stream.
pub fn read_transport_subtitles(path: &Path) -> R<Vec<(MkvDemuxTrack, Vec<MkvBlock>)>> {
    let total_bytes = std::fs::metadata(path)
        .map_err(|e| format!("Stat {}: {e}", path.display()))?
        .len();
    if total_bytes < 188 * 3 {
        return Err("Invalid MPEG transport packet sync".into());
    }
    let mut head_file = File::open(path).map_err(|e| format!("Open {}: {e}", path.display()))?;
    let head_len = (total_bytes as usize).min(192 * 3);
    let mut head_buf = vec![0u8; head_len];
    head_file
        .read_exact(&mut head_buf)
        .map_err(|e| format!("Read transport header: {e}"))?;
    drop(head_file);

    let (pkt_size, pkt_prefix) =
        super::transport::packet_layout(&head_buf).ok_or("Invalid MPEG transport packet sync")?;
    if total_bytes % (pkt_size as u64) != 0 {
        return Err("Incomplete transport packet".into());
    }

    // Pass 1: stream the entire transport file (no 8 MiB prefix cap) and
    // reassemble multi-packet PSI PAT/PMT sections with continuation support.
    let mut pmt_pids: std::collections::BTreeSet<u16> = std::collections::BTreeSet::new();
    let mut psi_buffers: BTreeMap<u16, Vec<u8>> = BTreeMap::new();
    let mut discovered: BTreeMap<u16, (TsStreamKind, [u8; 3])> = BTreeMap::new();
    let mut pes_heads: BTreeMap<u16, Vec<u8>> = BTreeMap::new();
    let mut first_pts_by_pid: BTreeMap<u16, u64> = BTreeMap::new();

    let mut scan_reader = BufReader::with_capacity(
        4 * 1024 * 1024,
        File::open(path).map_err(|e| format!("Open {}: {e}", path.display()))?,
    );
    let mut chunk = vec![0u8; pkt_size * 20_000];
    loop {
        let mut filled = 0usize;
        while filled < chunk.len() {
            let n = scan_reader
                .read(&mut chunk[filled..])
                .map_err(|e| format!("Read transport stream: {e}"))?;
            if n == 0 {
                break;
            }
            filled += n;
        }
        if filled == 0 {
            break;
        }
        if filled % pkt_size != 0 {
            return Err("Incomplete transport packet".into());
        }
        for pkt in chunk[..filled].chunks_exact(pkt_size) {
            let p = &pkt[pkt_prefix..pkt_prefix + 188];
            if p[0] != 0x47 {
                return Err("Lost transport packet sync".into());
            }
            if (p[1] & 0x80) != 0 {
                return Err("Transport packet has a transmission error".into());
            }
            let pid = (u16::from(p[1] & 0x1F) << 8) | u16::from(p[2]);
            let start = (p[1] & 0x40) != 0;
            let ctrl = (p[3] >> 4) & 3;
            if ctrl == 0 {
                return Err("Invalid transport adaptation control".into());
            }
            if (ctrl & 2) != 0 && p[4] != 0 && (p[5] & 0x80) != 0 {
                psi_buffers.remove(&pid);
                pes_heads.remove(&pid);
            }
            if (ctrl & 1) == 0 {
                continue;
            }
            let off = if (ctrl & 2) != 0 {
                5 + usize::from(p[4])
            } else {
                4
            };
            let payload = p.get(off..).ok_or("Invalid transport adaptation length")?;
            if payload.is_empty() || pid == 0x1FFF {
                continue;
            }
            if pid == 0 {
                for sec in psi_table_packet(pid, start, payload, &mut psi_buffers)? {
                    if sec[0] == 0 && sec.len() >= 12 && (sec[5] & 1) != 0 {
                        for entry in sec[8..sec.len() - 4].chunks_exact(4) {
                            if u16::from_be_bytes([entry[0], entry[1]]) != 0 {
                                let pmt = (u16::from(entry[2] & 0x1F) << 8) | u16::from(entry[3]);
                                pmt_pids.insert(pmt);
                            }
                        }
                    }
                }
            } else if pmt_pids.contains(&pid) {
                for sec in psi_table_packet(pid, start, payload, &mut psi_buffers)? {
                    for (spid, kind, lang) in parse_pmt_streams_checked(&sec)? {
                        discovered.entry(spid).or_insert((kind, lang));
                    }
                }
            } else if start {
                if let Some(prev) = pes_heads.remove(&pid) {
                    if let Some(t) = parse_pes_pts(&prev) {
                        first_pts_by_pid
                            .entry(pid)
                            .and_modify(|cur| *cur = (*cur).min(t))
                            .or_insert(t);
                    }
                }
                let take = payload.len().min(32);
                pes_heads.insert(pid, payload[..take].to_vec());
            } else if let Some(buf) = pes_heads.get_mut(&pid) {
                if buf.len() < 32 {
                    let take = (32 - buf.len()).min(payload.len());
                    buf.extend_from_slice(&payload[..take]);
                }
            }
        }
    }
    for (pid, prev) in pes_heads {
        if let Some(t) = parse_pes_pts(&prev) {
            first_pts_by_pid
                .entry(pid)
                .and_modify(|cur| *cur = (*cur).min(t))
                .or_insert(t);
        }
    }
    if discovered.is_empty()
        && psi_buffers
            .iter()
            .any(|(pid, buf)| (*pid == 0 || pmt_pids.contains(pid)) && !buf.is_empty())
    {
        return Err("Incomplete program table section".into());
    }

    let first_pts_90k = discovered
        .keys()
        .filter_map(|pid| first_pts_by_pid.get(pid).copied())
        .min();

    let sub_pids: BTreeMap<u16, [u8; 3]> = discovered
        .iter()
        .filter(|(_, (kind, _))| kind.is_subtitle())
        .map(|(&pid, &(_, lang))| (pid, lang))
        .collect();
    if sub_pids.is_empty() {
        return Ok(Vec::new());
    }

    let origin_90k = first_pts_90k.unwrap_or(0);
    let mut reader = BufReader::with_capacity(
        4 * 1024 * 1024,
        File::open(path).map_err(|e| format!("Open {}: {e}", path.display()))?,
    );
    let mut pending: BTreeMap<u16, Vec<u8>> = BTreeMap::new();
    let mut continuity: BTreeMap<u16, u8> = BTreeMap::new();
    let mut assemblers: BTreeMap<u16, crate::pgs_subtitles::PgsAssembler> = BTreeMap::new();
    let mut last_pts_ms: BTreeMap<u16, u64> = BTreeMap::new();

    let flush_sub = |pid: u16,
                     pes: &[u8],
                     assemblers: &mut BTreeMap<u16, crate::pgs_subtitles::PgsAssembler>,
                     last_pts_ms: &mut BTreeMap<u16, u64>|
     -> R<()> {
        let (pts_opt, payload) = parse_pes_pts_and_payload_strict(pes)?;
        let pts_ms = match pts_opt {
            Some(p) => p.saturating_sub(origin_90k) / 90,
            None => *last_pts_ms.get(&pid).unwrap_or(&0),
        };
        last_pts_ms.insert(pid, pts_ms);
        if !payload.is_empty() {
            assemblers
                .entry(pid)
                .or_default()
                .push_pes_payload_checked(pts_ms, payload)?;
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
        if filled == 0 {
            break;
        }
        if filled % pkt_size != 0 {
            return Err("Incomplete transport packet".into());
        }
        for pkt in chunk[..filled].chunks_exact(pkt_size) {
            let p = &pkt[pkt_prefix..pkt_prefix + 188];
            let pid = (u16::from(p[1] & 0x1F) << 8) | u16::from(p[2]);
            if !sub_pids.contains_key(&pid) {
                continue;
            }
            let start = (p[1] & 0x40) != 0;
            let ctrl = (p[3] >> 4) & 3;
            if (ctrl & 2) != 0 && p[4] != 0 && (p[5] & 0x80) != 0 {
                continuity.remove(&pid);
                pending.remove(&pid);
            }
            if (ctrl & 1) == 0 {
                continue;
            }
            let off = if (ctrl & 2) != 0 {
                5 + usize::from(p[4])
            } else {
                4
            };
            let payload = p.get(off..).ok_or("Invalid transport adaptation length")?;
            if payload.is_empty() {
                continue;
            }
            let counter = p[3] & 0x0F;
            if let Some(old) = continuity.insert(pid, counter) {
                if counter != (old + 1) & 0x0F {
                    return Err(format!("Transport packet loss on subtitle stream {pid}"));
                }
            }
            if start {
                if let Some(prev) = pending.remove(&pid) {
                    flush_sub(pid, &prev, &mut assemblers, &mut last_pts_ms)?;
                }
                pending.insert(pid, payload.to_vec());
            } else if let Some(buf) = pending.get_mut(&pid) {
                buf.extend_from_slice(payload);
            }
        }
    }
    for (pid, prev) in pending {
        flush_sub(pid, &prev, &mut assemblers, &mut last_pts_ms)?;
    }

    let mut out = Vec::new();
    for (idx, (&pid, &language)) in sub_pids.iter().enumerate() {
        let track_number = idx as u64 + 1;
        let sets = match assemblers.remove(&pid) {
            Some(a) => a.finish_checked()?,
            None => Vec::new(),
        };
        if sets.is_empty() {
            continue;
        }
        let blocks = sets
            .into_iter()
            .map(|ds| MkvBlock {
                track_number,
                pts_ms: ds.pts_ms,
                duration_ms: None,
                keyframe: true,
                data: ds.raw_segments,
            })
            .collect();
        out.push((
            MkvDemuxTrack {
                track_number,
                track_type: 17,
                codec_id: "S_HDMV/PGS".into(),
                codec_private: Vec::new(),
                language,
                name: "Blu-ray PGS".into(),
                default_track: true,
                default_duration_ns: 0,
                width: 0,
                height: 0,
                sample_rate: 0,
                channels: 0,
                bit_depth: 0,
            },
            blocks,
        ));
    }
    Ok(out)
}

/// Losslessly remuxes a Matroska (`.mkv`) file holding H.264 video + AC-3/AAC
/// audio into an `.mp4` (or `.mov`) container, automatically converting any
/// Blu-ray `S_HDMV/PGS` subtitle tracks into selectable DVD VobSub (`mp4s`) tracks.
pub fn remux_mkv_to_mp4(
    source: &Path,
    output: &Path,
    tags: &super::MediaTags,
    mut progress: impl FnMut(f32) -> R<()>,
) -> R<String> {
    let demuxed = read_mkv_media(source)?;
    let video = demuxed
        .tracks
        .iter()
        .find(|t| t.track_type == 1 && t.codec_id.starts_with("V_MPEG4/ISO/AVC"))
        .ok_or("Lossless MKV -> MP4 remux requires an H.264 (AVC) video track")?;
    let fps = if video.default_duration_ns > 0 {
        ((1_000_000_000u64 + video.default_duration_ns / 2) / video.default_duration_ns)
            .clamp(1, 120) as u32
    } else {
        24
    };
    let mut writer = mp4::Mp4Writer::create(
        output,
        video.width.max(16),
        video.height.max(16),
        fps,
        &super::metadata::playback_tags(tags),
        &demuxed.chapters,
    )?;
    if !video.codec_private.is_empty() {
        writer.set_video_config(video.codec_private.clone());
    }

    let mut audio_map: BTreeMap<u64, (usize, bool)> = BTreeMap::new();
    for tr in demuxed.tracks.iter().filter(|t| t.track_type == 2) {
        if tr.codec_id == "A_AC3" {
            let idx = writer.add_audio(mp4::AudioTrackSpec::ac3(
                if tr.name.is_empty() {
                    "Dolby Digital"
                } else {
                    &tr.name
                },
                tr.language,
                tr.sample_rate.max(1),
                tr.channels.max(1),
            ));
            audio_map.insert(tr.track_number, (idx, true));
        } else if tr.codec_id.starts_with("A_AAC") {
            let asc = if tr.codec_private.len() >= 2 {
                [tr.codec_private[0], tr.codec_private[1]]
            } else {
                [0x11, 0x90]
            };
            let idx = writer.add_audio(mp4::AudioTrackSpec::aac(
                if tr.name.is_empty() { "AAC" } else { &tr.name },
                tr.language,
                tr.sample_rate.max(1),
                tr.channels.max(1),
                asc,
            ));
            audio_map.insert(tr.track_number, (idx, false));
        }
    }

    let mut pgs_tracks: BTreeMap<u64, Vec<crate::pgs_subtitles::PgsDisplaySet>> = BTreeMap::new();
    for tr in demuxed
        .tracks
        .iter()
        .filter(|t| t.track_type == 17 && t.codec_id == "S_HDMV/PGS")
    {
        pgs_tracks.insert(tr.track_number, Vec::new());
    }

    let total = demuxed.blocks.len().max(1);
    let mut pictures = 0u64;
    let mut sounds = 0u64;
    for (i, blk) in demuxed.blocks.into_iter().enumerate() {
        if blk.track_number == video.track_number {
            writer.write_video_sample(&blk.data, blk.keyframe)?;
            pictures += 1;
        } else if let Some(&(aidx, is_ac3)) = audio_map.get(&blk.track_number) {
            if is_ac3 {
                let split = super::ac3::split_syncframes(&blk.data);
                if split.frames.is_empty() {
                    writer.set_audio_frame_samples(aidx, 1536);
                    writer.write_audio_sample(aidx, &blk.data)?;
                    sounds += 1;
                } else {
                    for f in &split.frames {
                        writer.set_audio_frame_samples(aidx, 1536);
                        writer.write_audio_sample(aidx, f)?;
                        sounds += 1;
                    }
                }
            } else {
                writer.set_audio_frame_samples(aidx, 1024);
                writer.write_audio_sample(aidx, &blk.data)?;
                sounds += 1;
            }
        } else if let Some(sets) = pgs_tracks.get_mut(&blk.track_number) {
            sets.push(crate::pgs_subtitles::PgsDisplaySet {
                pts_ms: blk.pts_ms,
                raw_segments: blk.data,
            });
        }
        if i % 256 == 0 {
            progress(i as f32 / total as f32)?;
        }
    }

    // Convert any embedded Blu-ray PGS subtitles to selectable VobSub (mp4s) tracks!
    for tr in demuxed
        .tracks
        .iter()
        .filter(|t| t.track_type == 17 && t.codec_id == "S_HDMV/PGS")
    {
        if let Some(sets) = pgs_tracks.get(&tr.track_number) {
            let sub = crate::pgs_subtitles::pgs_track_to_vobsub(
                if tr.name.is_empty() {
                    "Blu-ray PGS".into()
                } else {
                    tr.name.clone()
                },
                tr.language,
                false,
                sets,
            );
            if !sub.samples.is_empty() {
                let sidx = writer.add_subtitle(mp4::SubtitleTrackSpec {
                    name: sub.name,
                    language_iso639_2: sub.language,
                    width: sub.width,
                    height: sub.height,
                    palette_yuv: sub.palette_yuv,
                    enabled: sub.enabled,
                });
                for cue in &sub.samples {
                    writer.write_subtitle_sample(sidx, cue.pts_ms, cue.duration_ms, &cue.data)?;
                }
            }
        }
    }

    if pictures == 0 {
        return Err("MKV source contained no H.264 video frames".into());
    }
    writer.finish()?;
    progress(1.0)?;
    Ok(format!(
        "{} × {}  ·  {pictures} pictures, {sounds} audio frames  ·  lossless MKV -> MP4",
        video.width, video.height
    ))
}

/// Losslessly remuxes a Blu-ray `.m2ts` / `.ts` file (H.264 + AC-3/AAC + PGS)
/// into an `.mp4` container (converting PGS subtitles to VobSub `mp4s`).
pub fn remux_transport_to_mp4(
    source: &Path,
    output: &Path,
    tags: &super::MediaTags,
    mut progress: impl FnMut(f32) -> R<()>,
) -> R<String> {
    let tmp_mkv = output.with_extension("remux-stage.mkv");
    let info = super::source::probe(source)?;
    let res = (|| -> R<String> {
        remux_transport_to_mkv(
            source,
            &tmp_mkv,
            &tags.title,
            &Colour::default(),
            info.size.0,
            info.size.1,
            info.fps,
            8,
            |f| progress(f * 0.5),
        )?;
        remux_mkv_to_mp4(&tmp_mkv, output, tags, |f| progress(0.5 + f * 0.5))
    })();
    let _ = std::fs::remove_file(&tmp_mkv);
    res
}

/// One video stream to mux into Matroska (compressed AVCC/HVCC samples in decode order).
#[derive(Debug, Clone)]
pub struct MkvVideoTrack {
    pub codec_id: String, // "V_MPEG4/ISO/AVC" or "V_MPEGH/ISO/HEVC"
    pub codec_private: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub fps: (u32, u32),
    pub packets: Vec<MkvPacket>,
}

/// One audio stream to mux into Matroska.
#[derive(Debug, Clone)]
pub struct MkvAudioTrack {
    pub codec_id: String,
    pub codec_private: Vec<u8>,
    pub sample_rate: u32,
    pub channels: usize,
    pub bit_depth: u32,
    pub language: [u8; 3],
    pub name: String,
    pub default_track: bool,
    pub codec_delay_ns: u64,
    pub packets: Vec<MkvPacket>,
}

/// One timestamped access unit in milliseconds (stored in decode order;
/// `timestamp_ms` is the presentation timestamp).
#[derive(Debug, Clone)]
pub struct MkvPacket {
    pub timestamp_ms: u64,
    pub duration_ms: u64,
    pub keyframe: bool,
    pub data: Vec<u8>,
}

fn encode_vint_size(val: u64) -> Vec<u8> {
    if val < (1 << 7) - 1 {
        vec![(val as u8) | 0x80]
    } else if val < (1 << 14) - 1 {
        let v = (val as u16) | 0x4000;
        v.to_be_bytes().to_vec()
    } else if val < (1 << 21) - 1 {
        let v = (val as u32) | 0x0020_0000;
        v.to_be_bytes()[1..].to_vec()
    } else if val < (1 << 28) - 1 {
        let v = (val as u32) | 0x1000_0000;
        v.to_be_bytes().to_vec()
    } else {
        let v = val | 0x0100_0000_0000_0000;
        v.to_be_bytes().to_vec()
    }
}

fn ebml_id_bytes(id: u32) -> Vec<u8> {
    if id <= 0xFF {
        vec![id as u8]
    } else if id <= 0xFFFF {
        (id as u16).to_be_bytes().to_vec()
    } else if id <= 0xFF_FFFF {
        id.to_be_bytes()[1..].to_vec()
    } else {
        id.to_be_bytes().to_vec()
    }
}

fn elem(id: u32, payload: &[u8]) -> Vec<u8> {
    let id_b = ebml_id_bytes(id);
    let sz_b = encode_vint_size(payload.len() as u64);
    let mut out = Vec::with_capacity(id_b.len() + sz_b.len() + payload.len());
    out.extend_from_slice(&id_b);
    out.extend_from_slice(&sz_b);
    out.extend_from_slice(payload);
    out
}

fn build_simple_block(track_num: u64, rel_ts: i16, keyframe: bool, data: &[u8]) -> Vec<u8> {
    let tn = encode_vint_size(track_num);
    let mut payload = Vec::with_capacity(tn.len() + 3 + data.len());
    payload.extend_from_slice(&tn);
    payload.extend_from_slice(&rel_ts.to_be_bytes());
    payload.push(if keyframe { 0x80 } else { 0x00 });
    payload.extend_from_slice(data);
    elem(0xA3, &payload)
}

/// Build an Xiph-laced `CodecPrivate` blob for Matroska `A_VORBIS` from the
/// 3 Vorbis header packets (`\x01vorbis`, `\x03vorbis`, `\x05vorbis`).
#[cfg(test)]
pub fn xiph_lace_vorbis_headers(headers: &[Vec<u8>]) -> Result<Vec<u8>, String> {
    if headers.len() != 3 {
        return Err("Matroska A_VORBIS requires exactly 3 header packets".into());
    }
    let mut out = Vec::new();
    out.push(2); // 3 packets -> 2 lace lengths follow
    for hdr in &headers[..2] {
        let mut rem = hdr.len();
        while rem >= 255 {
            out.push(255);
            rem -= 255;
        }
        out.push(rem as u8);
    }
    for hdr in headers {
        out.extend_from_slice(hdr);
    }
    Ok(out)
}

/// Unpack an Xiph-laced `CodecPrivate` blob for Matroska `A_VORBIS` back into
/// its 3 Vorbis header packets.
pub fn unlace_vorbis_headers(private: &[u8]) -> Result<[Vec<u8>; 3], String> {
    if private.len() < 4 || private[0] != 2 {
        return Err("Invalid Matroska A_VORBIS CodecPrivate header count".into());
    }
    let mut pos = 1usize;
    let mut lens = [0usize; 2];
    for slot in &mut lens {
        let mut total = 0usize;
        loop {
            let b = *private
                .get(pos)
                .ok_or("Truncated Matroska A_VORBIS lacing table")?;
            pos += 1;
            total += usize::from(b);
            if b < 255 {
                break;
            }
        }
        *slot = total;
    }
    let end0 = pos.checked_add(lens[0]).ok_or("Vorbis header 0 overflow")?;
    let end1 = end0
        .checked_add(lens[1])
        .ok_or("Vorbis header 1 overflow")?;
    if end1 >= private.len() {
        return Err("Truncated Matroska A_VORBIS header packets".into());
    }
    Ok([
        private[pos..end0].to_vec(),
        private[end0..end1].to_vec(),
        private[end1..].to_vec(),
    ])
}

/// Strip non-playback unregistered user-data SEI NAL units from a 4-byte-length
/// HVCC sample so third-party encoder strings (`x265`, etc.) never leak into
/// output files while playback SEI (HDR10 mastering display / content light
/// level, buffering, timing) is preserved.
pub fn strip_hevc_non_playback_sei(sample: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(sample.len());
    let mut pos = 0usize;
    while pos + 4 <= sample.len() {
        let len = u32::from_be_bytes([
            sample[pos],
            sample[pos + 1],
            sample[pos + 2],
            sample[pos + 3],
        ]) as usize;
        if len == 0 || pos + 4 + len > sample.len() {
            return sample.to_vec();
        }
        let nal = &sample[pos + 4..pos + 4 + len];
        let nal_type = (nal[0] >> 1) & 0x3F;
        let drop_sei = if (nal_type == 39 || nal_type == 40) && nal.len() > 2 {
            hevc_sei_has_unregistered_user_data(&nal[2..])
        } else {
            false
        };
        if !drop_sei {
            out.extend_from_slice(&sample[pos..pos + 4 + len]);
        }
        pos += 4 + len;
    }
    if out.is_empty() {
        sample.to_vec()
    } else {
        out
    }
}

fn hevc_sei_has_unregistered_user_data(rbsp_src: &[u8]) -> bool {
    // Undo emulation prevention 0x00 0x00 0x03 -> 0x00 0x00.
    let mut rbsp = Vec::with_capacity(rbsp_src.len());
    let mut i = 0usize;
    while i < rbsp_src.len() {
        if i + 2 < rbsp_src.len()
            && rbsp_src[i] == 0
            && rbsp_src[i + 1] == 0
            && rbsp_src[i + 2] == 3
        {
            rbsp.push(0);
            rbsp.push(0);
            i += 3;
        } else {
            rbsp.push(rbsp_src[i]);
            i += 1;
        }
    }
    let mut pos = 0usize;
    while pos < rbsp.len() && rbsp[pos] != 0x80 {
        let mut payload_type = 0u32;
        while pos < rbsp.len() && rbsp[pos] == 0xFF {
            payload_type += 255;
            pos += 1;
        }
        let Some(&last_t) = rbsp.get(pos) else {
            break;
        };
        payload_type += u32::from(last_t);
        pos += 1;
        if payload_type == 5 {
            return true;
        }
        let mut payload_size = 0usize;
        while pos < rbsp.len() && rbsp[pos] == 0xFF {
            payload_size += 255;
            pos += 1;
        }
        let Some(&last_s) = rbsp.get(pos) else {
            break;
        };
        payload_size += usize::from(last_s);
        pos += 1;
        pos = pos.saturating_add(payload_size);
    }
    false
}

/// Normalize an length-prefixed NAL sample from `nal_len_size` (1, 2, 3, or 4)
/// to canonical 4-byte big-endian NAL length prefixes.
fn normalize_nal_length_size(sample: &[u8], nal_len_size: usize) -> Vec<u8> {
    if nal_len_size == 4 || !(1..=3).contains(&nal_len_size) {
        return sample.to_vec();
    }
    let mut out = Vec::with_capacity(sample.len() + 16);
    let mut pos = 0usize;
    while pos + nal_len_size <= sample.len() {
        let mut len = 0usize;
        for &b in &sample[pos..pos + nal_len_size] {
            len = (len << 8) | usize::from(b);
        }
        pos += nal_len_size;
        if len == 0 || pos + len > sample.len() {
            return sample.to_vec();
        }
        out.extend_from_slice(&(len as u32).to_be_bytes());
        out.extend_from_slice(&sample[pos..pos + len]);
        pos += len;
    }
    if pos == sample.len() && !out.is_empty() {
        out
    } else {
        sample.to_vec()
    }
}

/// Mux an optional video stream and one or more audio streams into clean,
/// playback-only Matroska bytes verified against the metadata policy.
pub fn encode_mkv_bytes(
    video: Option<&MkvVideoTrack>,
    audio: &[MkvAudioTrack],
) -> Result<Vec<u8>, String> {
    if video.is_none() && audio.is_empty() {
        return Err("Cannot write Matroska with no video or audio tracks".into());
    }

    // 1. EBML Header
    let mut ebml_body = Vec::new();
    ebml_body.extend_from_slice(&elem_uint(0x4286, 1)); // EBMLVersion
    ebml_body.extend_from_slice(&elem_uint(0x42F7, 1)); // EBMLReadVersion
    ebml_body.extend_from_slice(&elem_uint(0x42F2, 4)); // EBMLMaxIDLength
    ebml_body.extend_from_slice(&elem_uint(0x42F3, 8)); // EBMLMaxSizeLength
    ebml_body.extend_from_slice(&elem(0x4282, b"matroska")); // DocType
    ebml_body.extend_from_slice(&elem_uint(0x4287, 4)); // DocTypeVersion
    ebml_body.extend_from_slice(&elem_uint(0x4285, 2)); // DocTypeReadVersion
    let ebml_hdr = elem(0x1A45_DFA3, &ebml_body);

    // 2. Rebase timestamps to epoch origin 0 across all tracks (preserving A/V
    //    sync offsets) and compute total segment duration in ms
    //    (TimestampScale = 1_000_000 ns = 1 ms).
    let mut origin_ms: Option<u64> = None;
    if let Some(v) = video {
        for pkt in &v.packets {
            origin_ms = Some(origin_ms.map_or(pkt.timestamp_ms, |m| m.min(pkt.timestamp_ms)));
        }
    }
    for a in audio {
        for pkt in &a.packets {
            origin_ms = Some(origin_ms.map_or(pkt.timestamp_ms, |m| m.min(pkt.timestamp_ms)));
        }
    }
    let origin_ms = origin_ms.unwrap_or(0);

    let mut total_dur_ms = 0u64;
    if let Some(v) = video {
        for (idx, pkt) in v.packets.iter().enumerate() {
            let rebased_ts = pkt.timestamp_ms.saturating_sub(origin_ms);
            let pkt_dur = if pkt.duration_ms > 0 {
                pkt.duration_ms
            } else if let Some(next) = v.packets.get(idx + 1) {
                next.timestamp_ms.saturating_sub(pkt.timestamp_ms).max(1)
            } else {
                1
            };
            total_dur_ms = total_dur_ms.max(rebased_ts.saturating_add(pkt_dur));
        }
    }
    for a in audio {
        for (idx, pkt) in a.packets.iter().enumerate() {
            let rebased_ts = pkt.timestamp_ms.saturating_sub(origin_ms);
            let pkt_dur = if pkt.duration_ms > 0 {
                pkt.duration_ms
            } else if let Some(next) = a.packets.get(idx + 1) {
                next.timestamp_ms.saturating_sub(pkt.timestamp_ms).max(1)
            } else {
                1
            };
            total_dur_ms = total_dur_ms.max(rebased_ts.saturating_add(pkt_dur));
        }
    }
    let total_dur_ms = total_dur_ms.max(1);

    // 3. Segment Info (playback timing only; zero provenance elements)
    let mut info_body = Vec::new();
    info_body.extend_from_slice(&elem_uint(0x2AD7_B1, 1_000_000)); // TimestampScale = 1 ms
    info_body.extend_from_slice(&elem_f64(0x4489, total_dur_ms as f64)); // Duration
    let info_elem = elem(0x1549_A966, &info_body);

    // 4. Tracks
    let mut tracks_body = Vec::new();
    let mut next_track_num = 1u64;
    let video_track_num = if let Some(v) = video {
        let num = next_track_num;
        next_track_num += 1;
        let mut te = Vec::new();
        te.extend_from_slice(&elem_uint(0xD7, num)); // TrackNumber
        te.extend_from_slice(&elem_uint(0x73C5, num)); // TrackUID
        te.extend_from_slice(&elem_uint(0x83, 1)); // TrackType = video
        te.extend_from_slice(&elem_uint(0xB9, 1)); // FlagEnabled
        te.extend_from_slice(&elem_uint(0x88, 1)); // FlagDefault
        te.extend_from_slice(&elem_uint(0x9C, 0)); // FlagLacing = 0
        if v.fps.0 > 0 && v.fps.1 > 0 {
            let default_dur_ns =
                (1_000_000_000u64.saturating_mul(u64::from(v.fps.1))) / u64::from(v.fps.0);
            if default_dur_ns > 0 {
                te.extend_from_slice(&elem_uint(0x23E3_83, default_dur_ns));
            }
        }
        te.extend_from_slice(&elem(0x86, v.codec_id.as_bytes())); // CodecID
        if !v.codec_private.is_empty() {
            te.extend_from_slice(&elem(0x63A2, &v.codec_private)); // CodecPrivate
        }
        let mut vid = Vec::new();
        vid.extend_from_slice(&elem_uint(0xB0, u64::from(v.width.max(1)))); // PixelWidth
        vid.extend_from_slice(&elem_uint(0xBA, u64::from(v.height.max(1)))); // PixelHeight
        te.extend_from_slice(&elem(0xE0, &vid));
        tracks_body.extend_from_slice(&elem(0xAE, &te));
        Some(num)
    } else {
        None
    };

    let mut audio_track_nums = Vec::with_capacity(audio.len());
    for a in audio {
        let num = next_track_num;
        next_track_num += 1;
        audio_track_nums.push(num);

        let mut te = Vec::new();
        te.extend_from_slice(&elem_uint(0xD7, num)); // TrackNumber
        te.extend_from_slice(&elem_uint(0x73C5, num)); // TrackUID
        te.extend_from_slice(&elem_uint(0x83, 2)); // TrackType = audio
        te.extend_from_slice(&elem_uint(0xB9, 1)); // FlagEnabled
        te.extend_from_slice(&elem_uint(0x88, u64::from(a.default_track))); // FlagDefault
        te.extend_from_slice(&elem_uint(0x9C, 0)); // FlagLacing = 0
        te.extend_from_slice(&elem(0x22B5_9C, &a.language)); // Language
        if !a.name.is_empty() && !super::metadata::looks_like_provenance(&a.name) {
            te.extend_from_slice(&elem(0x536E, a.name.as_bytes())); // Name
        }
        te.extend_from_slice(&elem(0x86, a.codec_id.as_bytes())); // CodecID
        if !a.codec_private.is_empty() {
            te.extend_from_slice(&elem(0x63A2, &a.codec_private)); // CodecPrivate
        }
        if a.codec_delay_ns > 0 {
            te.extend_from_slice(&elem_uint(0x56AA, a.codec_delay_ns)); // CodecDelay
        }
        let mut aud = Vec::new();
        aud.extend_from_slice(&elem_f64(0xB5, f64::from(a.sample_rate.max(1)))); // SamplingFrequency
        aud.extend_from_slice(&elem_uint(0x9F, a.channels.max(1) as u64)); // Channels
        if a.bit_depth > 0 {
            aud.extend_from_slice(&elem_uint(0x6264, u64::from(a.bit_depth))); // BitDepth
        }
        te.extend_from_slice(&elem(0xE1, &aud));
        tracks_body.extend_from_slice(&elem(0xAE, &te));
    }
    let tracks_elem = elem(0x1654_AE6B, &tracks_body);

    // 5. Gather packets while strictly preserving per-track decode order (never
    // reordering B-frames out of decode sequence) and sanitizing any passthrough
    // non-playback SEI NAL units.
    struct TaggedPacket {
        track_num: u64,
        is_video: bool,
        mux_order_ms: u64,
        seq: usize,
        pts_ms: u64,
        explicit_duration_ms: Option<u64>,
        keyframe: bool,
        data: Vec<u8>,
    }
    let mut timeline: Vec<TaggedPacket> = Vec::new();
    let mut seq = 0usize;
    if let (Some(v), Some(vnum)) = (video, video_track_num) {
        let is_avc = v.codec_id == "V_MPEG4/ISO/AVC";
        let is_hevc = v.codec_id == "V_MPEGH/ISO/HEVC";
        let default_dur_ms = if v.fps.0 > 0 && v.fps.1 > 0 {
            Some(((1_000u64 * u64::from(v.fps.1)) + u64::from(v.fps.0) / 2) / u64::from(v.fps.0))
        } else {
            None
        };
        let last_idx = v.packets.len().saturating_sub(1);
        // Monotonic decode clock for interleaving with audio so video packet
        // order is strictly preserved even when PTS carries B-frame reordering.
        let mut dts_ms = v
            .packets
            .iter()
            .map(|p| p.timestamp_ms.saturating_sub(origin_ms))
            .min()
            .unwrap_or(0);
        for (pkt_idx, pkt) in v.packets.iter().enumerate() {
            let rebased_pts = pkt.timestamp_ms.saturating_sub(origin_ms);
            let pkt_dur = if pkt.duration_ms > 0 {
                pkt.duration_ms
            } else if let Some(next) = v.packets.get(pkt_idx + 1) {
                next.timestamp_ms.saturating_sub(pkt.timestamp_ms).max(1)
            } else {
                1
            };
            let cleaned = if is_avc {
                super::h264::strip_non_playback_sei(&pkt.data)
            } else if is_hevc {
                strip_hevc_non_playback_sei(&pkt.data)
            } else {
                pkt.data.clone()
            };
            // Preserve explicit BlockDuration on the final video frame when its
            // duration differs from the track's DefaultDuration so VFR tails do
            // not depend on guessing from the overall segment end.
            let explicit_duration_ms = if pkt_idx == last_idx
                && pkt.duration_ms > 0
                && default_dur_ms.is_none_or(|d| d != pkt.duration_ms)
            {
                Some(pkt.duration_ms)
            } else {
                None
            };
            timeline.push(TaggedPacket {
                track_num: vnum,
                is_video: true,
                mux_order_ms: dts_ms,
                seq,
                pts_ms: rebased_pts,
                explicit_duration_ms,
                keyframe: pkt.keyframe,
                data: cleaned,
            });
            seq += 1;
            dts_ms = dts_ms.saturating_add(pkt_dur);
        }
    }
    for (a, &anum) in audio.iter().zip(audio_track_nums.iter()) {
        let mut prev_ms = 0u64;
        for pkt in &a.packets {
            let rebased_pts = pkt.timestamp_ms.saturating_sub(origin_ms);
            let order_ms = rebased_pts.max(prev_ms);
            prev_ms = order_ms;
            timeline.push(TaggedPacket {
                track_num: anum,
                is_video: false,
                mux_order_ms: order_ms,
                seq,
                pts_ms: rebased_pts,
                explicit_duration_ms: None,
                keyframe: pkt.keyframe,
                data: pkt.data.clone(),
            });
            seq += 1;
        }
    }
    timeline.sort_by_key(|tp| (tp.mux_order_ms, tp.track_num, tp.seq));

    let mut clusters_bytes = Vec::new();
    let mut cluster_body = Vec::new();
    let mut cluster_base: Option<u64> = None;

    for tp in timeline {
        let ts = tp.pts_ms;
        let need_new = match cluster_base {
            None => true,
            Some(base) => {
                let delta = ts as i128 - base as i128;
                !(-30_000..=30_000).contains(&delta)
                    || (tp.is_video && tp.keyframe && ts > base && !cluster_body.is_empty())
            }
        };
        if need_new {
            if !cluster_body.is_empty() {
                clusters_bytes.extend_from_slice(&elem(0x1F43_B675, &cluster_body));
                cluster_body.clear();
            }
            cluster_base = Some(ts);
            cluster_body.extend_from_slice(&elem_uint(0xE7, ts)); // Cluster Timestamp
        }
        let base = cluster_base.unwrap_or(0);
        let delta = (ts as i128 - base as i128).clamp(i128::from(i16::MIN), i128::from(i16::MAX));
        if let Some(dur_ms) = tp.explicit_duration_ms {
            let mut block_payload = Vec::with_capacity(4 + tp.data.len());
            block_payload.extend_from_slice(&encode_vint_size(tp.track_num));
            block_payload.extend_from_slice(&(delta as i16).to_be_bytes());
            block_payload.push(0x00); // Block flags (no lacing)
            block_payload.extend_from_slice(&tp.data);
            let mut group_body = Vec::new();
            group_body.extend_from_slice(&elem(0xA1, &block_payload)); // Block
            group_body.extend_from_slice(&elem_uint(0x9B, dur_ms)); // BlockDuration
            if !tp.keyframe {
                group_body.extend_from_slice(&elem(0xFB, &[0xFF])); // ReferenceBlock (-1)
            }
            cluster_body.extend_from_slice(&elem(0xA0, &group_body)); // BlockGroup
        } else {
            cluster_body.extend_from_slice(&build_simple_block(
                tp.track_num,
                delta as i16,
                tp.keyframe,
                &tp.data,
            ));
        }
    }
    if !cluster_body.is_empty() {
        clusters_bytes.extend_from_slice(&elem(0x1F43_B675, &cluster_body));
    }

    // 6. Assemble Segment and write atomically
    let mut seg_body =
        Vec::with_capacity(info_elem.len() + tracks_elem.len() + clusters_bytes.len());
    seg_body.extend_from_slice(&info_elem);
    seg_body.extend_from_slice(&tracks_elem);
    seg_body.extend_from_slice(&clusters_bytes);
    let segment = elem(0x1853_8067, &seg_body);

    let mut file_bytes = Vec::with_capacity(ebml_hdr.len() + segment.len());
    file_bytes.extend_from_slice(&ebml_hdr);
    file_bytes.extend_from_slice(&segment);

    super::metadata::verify_clean_metadata(&file_bytes)?;
    Ok(file_bytes)
}

/// Mux an optional video stream and one or more audio streams into a clean,
/// playback-only Matroska file at `target`.
pub fn write_mkv(
    target: &Path,
    video: Option<&MkvVideoTrack>,
    audio: &[MkvAudioTrack],
) -> Result<(), String> {
    let file_bytes = encode_mkv_bytes(video, audio)?;
    fs::write(target, &file_bytes)
        .map_err(|e| format!("Cannot write Matroska output {}: {e}", target.display()))
}

// ---------------------------------------------------------------------------
// Compressed Matroska video track extractor (for lossless video passthrough)
// ---------------------------------------------------------------------------

/// Read an EBML identifier and return the position after its final byte.
pub fn read_vint_id(data: &[u8], pos: usize) -> Option<(u32, usize)> {
    let first = *data.get(pos)?;
    if first == 0 {
        return None;
    }
    let len = first.leading_zeros() as usize + 1;
    if len > 4 || pos + len > data.len() {
        return None;
    }
    let mut id = 0u32;
    for &b in &data[pos..pos + len] {
        id = (id << 8) | u32::from(b);
    }
    Some((id, pos + len))
}

/// Read an EBML size and the next position. An all-ones size is unknown.
pub fn read_vint_size(data: &[u8], pos: usize) -> Option<(Option<u64>, usize)> {
    let first = *data.get(pos)?;
    if first == 0 {
        return None;
    }
    let len = first.leading_zeros() as usize + 1;
    if len > 8 || pos + len > data.len() {
        return None;
    }
    let mask = if len == 8 { 0u8 } else { 0xFFu8 >> len };
    let mut val = u64::from(first & mask);
    let mut all_ones = (first & mask) == mask;
    for &b in &data[pos + 1..pos + len] {
        if b != 0xFF {
            all_ones = false;
        }
        val = (val << 8) | u64::from(b);
    }
    Some((if all_ones { None } else { Some(val) }, pos + len))
}

fn read_vint_raw(data: &[u8], pos: usize) -> Option<(u64, usize, usize)> {
    let first = *data.get(pos)?;
    if first == 0 {
        return None;
    }
    let len = first.leading_zeros() as usize + 1;
    if len > 8 || pos + len > data.len() {
        return None;
    }
    let mask = if len == 8 { 0u8 } else { 0xFFu8 >> len };
    let mut val = u64::from(first & mask);
    for &b in &data[pos + 1..pos + len] {
        val = (val << 8) | u64::from(b);
    }
    Some((val, pos + len, len))
}

fn read_be_uint(data: &[u8]) -> u64 {
    let mut v = 0u64;
    for &b in data.iter().take(8) {
        v = (v << 8) | u64::from(b);
    }
    v
}

/// True when `id` is a top-level EBML element or a Matroska Segment child that
/// terminates an unknown-size `Cluster` (`0x1F43_B675`).
fn terminates_unknown_cluster(id: u32) -> bool {
    matches!(
        id,
        0x1A45_DFA3 // EBML
            | 0x1853_8067 // Segment
            | 0x1F43_B675 // Cluster
            | 0x114D_9B74 // SeekHead
            | 0x1549_A966 // Info
            | 0x1654_AE6B // Tracks
            | 0x1043_A770 // Chapters
            | 0x1C53_BB6B // Cues
            | 0x1254_C367 // Tags
            | 0x1941_A469 // Attachments
    )
}

/// Locate the end offset of an unknown-size Matroska master element (`Segment`
/// or `Cluster`) inside `data[start..limit]` per RFC 8794 Section 6.2.
pub fn find_unknown_ebml_end(id: u32, data: &[u8], start: usize, limit: usize) -> usize {
    let bound = limit.min(data.len());
    if id == 0x1853_8067 {
        let mut cur = start;
        while cur < bound {
            let Some((cid, after_id)) = read_vint_id(&data[..bound], cur) else {
                return bound;
            };
            if cid == 0x1A45_DFA3 {
                return cur;
            }
            let Some((csz, cstart)) = read_vint_size(&data[..bound], after_id) else {
                return bound;
            };
            cur = match csz {
                Some(sz) => cstart.saturating_add(sz as usize).min(bound),
                None => find_unknown_ebml_end(cid, data, cstart, bound),
            };
        }
        return bound;
    }
    if id == 0x1F43_B675 {
        let mut cur = start;
        while cur < bound {
            let Some((cid, after_id)) = read_vint_id(&data[..bound], cur) else {
                return bound;
            };
            if terminates_unknown_cluster(cid) {
                return cur;
            }
            let Some((csz, cstart)) = read_vint_size(&data[..bound], after_id) else {
                return bound;
            };
            match csz {
                Some(sz) => {
                    let next = cstart.saturating_add(sz as usize);
                    if next > bound {
                        return bound;
                    }
                    cur = next;
                }
                None => return bound,
            }
        }
        return bound;
    }
    bound
}

fn walk_ebml<'a>(data: &'a [u8], mut f: impl FnMut(u32, &'a [u8])) {
    let mut pos = 0usize;
    while pos < data.len() {
        // Skip zero padding bytes if present at tail of stream.
        if data[pos] == 0 {
            while pos < data.len() && data[pos] == 0 {
                pos += 1;
            }
            if pos >= data.len() {
                break;
            }
        }
        let Some((id, after_id)) = read_vint_id(data, pos) else {
            break;
        };
        let Some((size, start)) = read_vint_size(data, after_id) else {
            break;
        };
        let end = match size {
            Some(sz) => start.saturating_add(sz as usize).min(data.len()),
            None => find_unknown_ebml_end(id, data, start, data.len()),
        };
        f(id, &data[start..end]);
        pos = end;
    }
}

/// Unpack a Matroska `SimpleBlock` or `Block` payload into
/// `(track_number, relative_timestamp, flags, frames)`, supporting unlaced (0),
/// Xiph-laced (1), fixed-size-laced (2), and EBML-laced (3) blocks.
fn parse_block_frames(blk: &[u8]) -> Option<(u64, i16, u8, Vec<&[u8]>)> {
    let (tn, mut at, _) = read_vint_raw(blk, 0)?;
    let hdr = blk.get(at..at + 3)?;
    let rel = i16::from_be_bytes([hdr[0], hdr[1]]);
    let flags = hdr[2];
    let lacing = (flags >> 1) & 0x03;
    at += 3;
    if lacing == 0 {
        return Some((tn, rel, flags, vec![blk.get(at..)?]));
    }
    let count = usize::from(*blk.get(at)?) + 1;
    at += 1;
    if count < 2 {
        return Some((tn, rel, flags, vec![blk.get(at..)?]));
    }
    let mut lengths = Vec::with_capacity(count);
    match lacing {
        1 => {
            // Xiph lacing
            for _ in 0..count - 1 {
                let mut sz = 0usize;
                loop {
                    let b = *blk.get(at)?;
                    at += 1;
                    sz = sz.checked_add(usize::from(b))?;
                    if b < 255 {
                        break;
                    }
                }
                lengths.push(sz);
            }
        }
        2 => {
            // Fixed-size lacing
            let rem = blk.len().checked_sub(at)?;
            if rem % count != 0 {
                return None;
            }
            lengths.resize(count - 1, rem / count);
        }
        3 => {
            // EBML lacing
            let (first, next, _) = read_vint_raw(blk, at)?;
            at = next;
            let first_usize = usize::try_from(first).ok()?;
            lengths.push(first_usize);
            let mut prev = first_usize as i128;
            for _ in 1..count - 1 {
                let (enc, next_pos, width) = read_vint_raw(blk, at)?;
                at = next_pos;
                let bias = (1i128 << (7 * width - 1)) - 1;
                let sz = prev.checked_add(i128::from(enc) - bias)?;
                if sz < 0 || sz > usize::MAX as i128 {
                    return None;
                }
                lengths.push(sz as usize);
                prev = sz;
            }
        }
        _ => return None,
    }
    let used: usize = lengths.iter().try_fold(0usize, |a, &b| a.checked_add(b))?;
    let rem = blk.len().checked_sub(at)?;
    if used > rem {
        return None;
    }
    lengths.push(rem - used);
    let mut frames = Vec::with_capacity(count);
    for len in lengths {
        let end = at.checked_add(len)?;
        frames.push(blk.get(at..end)?);
        at = end;
    }
    Some((tn, rel, flags, frames))
}

fn checked_mkv_budget(needed: usize, resident_bytes: usize, label: &str) -> Result<usize, String> {
    let total = needed
        .checked_add(resident_bytes)
        .ok_or_else(|| format!("{label}: size overflow"))?;
    let budget = crate::memory_budget::shared_status();
    if !budget.mode.is_yolo() && total as u64 > budget.headroom_system {
        return Err(format!(
            "{label} needs {total} bytes, exceeding the available memory budget ({} mode, headroom {} bytes)",
            budget.mode.label(),
            budget.headroom_system
        ));
    }
    Ok(total)
}

fn read_mkv_file_within_budget(path: &Path, resident_bytes: usize) -> Result<Vec<u8>, String> {
    let mut file = File::open(path).map_err(|e| format!("Cannot read Matroska source: {e}"))?;
    let meta = file
        .metadata()
        .map_err(|e| format!("Cannot stat Matroska source: {e}"))?;
    let len = usize::try_from(meta.len())
        .map_err(|_| "Matroska source is too large for memory".to_owned())?;
    checked_mkv_budget(len, resident_bytes, "Matroska preview")?;
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|e| format!("Cannot allocate Matroska buffer: {e}"))?;
    data.resize(len, 0);
    file.read_exact(&mut data)
        .map_err(|e| format!("Cannot read Matroska source: {e}"))?;
    Ok(data)
}

/// Extract compressed H.264/HEVC video packets directly from a Matroska file
/// without decoding or re-encoding pictures. Returns `Ok(None)` for audio-only
/// Matroska files.
pub fn extract_mkv_video(path: &Path) -> Result<Option<MkvVideoTrack>, String> {
    extract_mkv_video_filtered(path, false, 0)
}

/// Extract compressed video packets for ANY Matroska/WebM video codec
/// (`V_MPEG4/ISO/AVC`, `V_MPEGH/ISO/HEVC`, `V_VP8`, `V_VP9`, `V_AV1`,
/// `V_PRORES`, `V_MJPEG`, `V_MPEG2`, `V_MS/VFW/FOURCC`, `V_UNCOMPRESSED`)
/// bounded by the active R16 resident memory budget.
pub fn extract_mkv_video_any(path: &Path) -> Result<Option<MkvVideoTrack>, String> {
    extract_mkv_video_any_within_budget(path, 0)
}

/// Extract compressed video packets for ANY Matroska/WebM video codec while
/// accounting for `resident_bytes` already held by the caller against the
/// active R16 Standard/Performance/YOLO memory budget.
pub fn extract_mkv_video_any_within_budget(
    path: &Path,
    resident_bytes: usize,
) -> Result<Option<MkvVideoTrack>, String> {
    extract_mkv_video_filtered(path, true, resident_bytes)
}

fn extract_mkv_video_filtered(
    path: &Path,
    accept_any_video: bool,
    resident_bytes: usize,
) -> Result<Option<MkvVideoTrack>, String> {
    let data = read_mkv_file_within_budget(path, resident_bytes)?;
    if data.len() < 4 || data[..4] != [0x1A, 0x45, 0xDF, 0xA3] {
        return Err("File is not a Matroska container".into());
    }
    let resident_with_container = resident_bytes.saturating_add(data.len());

    let mut ts_scale_ns = 1_000_000u64;
    let mut vid_track_num: Option<u64> = None;
    let mut codec_id = String::new();
    let mut codec_private = Vec::new();
    let mut width = 0u32;
    let mut height = 0u32;
    let mut default_dur_ns = 0u64;
    let mut clusters: Vec<&[u8]> = Vec::new();

    walk_ebml(&data, |id, seg| {
        if id == 0x1853_8067 {
            walk_ebml(seg, |cid, body| match cid {
                0x1549_A966 => walk_ebml(body, |iid, val| {
                    if iid == 0x2AD7_B1 {
                        ts_scale_ns = read_be_uint(val).max(1);
                    }
                }),
                0x1654_AE6B => walk_ebml(body, |tid, entry| {
                    if tid == 0xAE && vid_track_num.is_none() {
                        let mut tnum = 0u64;
                        let mut ttype = 0u64;
                        let mut cid_str = String::new();
                        let mut cpriv = Vec::new();
                        let mut w = 0u32;
                        let mut h = 0u32;
                        let mut ddur = 0u64;
                        walk_ebml(entry, |eid, eval| match eid {
                            0xD7 => tnum = read_be_uint(eval),
                            0x83 => ttype = read_be_uint(eval),
                            0x86 => {
                                cid_str = String::from_utf8_lossy(eval)
                                    .trim_end_matches('\0')
                                    .to_owned();
                            }
                            0x63A2 => cpriv = eval.to_vec(),
                            0x23E3_83 => ddur = read_be_uint(eval),
                            0xE0 => walk_ebml(eval, |vid, vval| match vid {
                                0xB0 => w = read_be_uint(vval) as u32,
                                0xBA => h = read_be_uint(vval) as u32,
                                _ => {}
                            }),
                            _ => {}
                        });
                        if ttype == 1
                            && (accept_any_video
                                || matches!(
                                    cid_str.as_str(),
                                    "V_MPEG4/ISO/AVC" | "V_MPEGH/ISO/HEVC"
                                ))
                        {
                            vid_track_num = Some(tnum);
                            codec_id = cid_str;
                            codec_private = cpriv;
                            width = w;
                            height = h;
                            default_dur_ns = ddur;
                        }
                    }
                }),
                0x1F43_B675 => clusters.push(body),
                _ => {}
            });
        }
    });

    let Some(vnum) = vid_track_num else {
        return Ok(None);
    };

    let is_avc = codec_id == "V_MPEG4/ISO/AVC";
    let is_hevc = codec_id == "V_MPEGH/ISO/HEVC";
    let nal_len_size = if is_avc && codec_private.len() >= 5 && codec_private[0] == 1 {
        let nls = usize::from((codec_private[4] & 0x03) + 1);
        codec_private[4] |= 0x03;
        nls
    } else if is_hevc && codec_private.len() >= 22 {
        let nls = usize::from((codec_private[21] & 0x03) + 1);
        codec_private[21] |= 0x03;
        nls
    } else {
        4
    };

    let default_frame_dur_ms = if default_dur_ns > 0 {
        ((default_dur_ns + 500_000) / 1_000_000).max(1)
    } else {
        40
    };
    let mut packets = Vec::new();
    let mut extracted_bytes = codec_private.len();
    let mut budget_err: Option<String> = None;
    checked_mkv_budget(extracted_bytes, resident_with_container, "Matroska preview")?;
    for cluster in clusters {
        if budget_err.is_some() {
            break;
        }
        let mut base_ticks = 0u64;
        walk_ebml(cluster, |cid, body| {
            if budget_err.is_some() {
                return;
            }
            if cid == 0xE7 {
                base_ticks = read_be_uint(body);
            } else if cid == 0xA3 || cid == 0xA0 {
                let (block_opt, is_simple, group_dur_ticks, has_ref) = if cid == 0xA3 {
                    (Some(body), true, None, false)
                } else {
                    let mut blk = None;
                    let mut bdur = None;
                    let mut href = false;
                    walk_ebml(body, |bid, bval| match bid {
                        0xA1 => blk = Some(bval),
                        0x9B => bdur = Some(read_be_uint(bval)),
                        0xFB => href = true,
                        _ => {}
                    });
                    (blk, false, bdur, href)
                };
                if let Some(blk) = block_opt {
                    if let Some((tn, rel, flags, frames)) = parse_block_frames(blk) {
                        if tn == vnum && !frames.is_empty() {
                            let abs_ticks = (base_ticks as i128 + i128::from(rel)).max(0) as u64;
                            let base_ts_ms =
                                (abs_ticks.saturating_mul(ts_scale_ns) + 500_000) / 1_000_000;
                            let per_frame_dur_ms = match group_dur_ticks {
                                Some(dt) if dt > 0 => {
                                    let total_ms =
                                        (dt.saturating_mul(ts_scale_ns) + 500_000) / 1_000_000;
                                    (total_ms / frames.len() as u64).max(1)
                                }
                                _ => default_frame_dur_ms,
                            };
                            let block_keyframe = if is_simple {
                                (flags & 0x80) != 0
                            } else {
                                !has_ref
                            };
                            for (idx, raw_frame) in frames.into_iter().enumerate() {
                                let next_extracted = match extracted_bytes
                                    .checked_add(raw_frame.len())
                                {
                                    Some(v) => v,
                                    None => {
                                        budget_err =
                                            Some("Matroska preview: packet size overflow".into());
                                        return;
                                    }
                                };
                                if let Err(err) = checked_mkv_budget(
                                    next_extracted,
                                    resident_with_container,
                                    "Matroska preview",
                                ) {
                                    budget_err = Some(err);
                                    return;
                                }
                                let cleaned = if is_avc {
                                    let norm = normalize_nal_length_size(raw_frame, nal_len_size);
                                    super::h264::strip_non_playback_sei(&norm)
                                } else if is_hevc {
                                    let norm = normalize_nal_length_size(raw_frame, nal_len_size);
                                    strip_hevc_non_playback_sei(&norm)
                                } else {
                                    let mut owned = Vec::new();
                                    if let Err(e) = owned.try_reserve_exact(raw_frame.len()) {
                                        budget_err =
                                            Some(format!("Cannot allocate Matroska packet: {e}"));
                                        return;
                                    }
                                    owned.extend_from_slice(raw_frame);
                                    owned
                                };
                                extracted_bytes = extracted_bytes.saturating_add(cleaned.len());
                                if let Err(err) = checked_mkv_budget(
                                    extracted_bytes,
                                    resident_with_container,
                                    "Matroska preview",
                                ) {
                                    budget_err = Some(err);
                                    return;
                                }
                                packets.push(MkvPacket {
                                    timestamp_ms: base_ts_ms
                                        .saturating_add(per_frame_dur_ms * idx as u64),
                                    duration_ms: per_frame_dur_ms,
                                    keyframe: block_keyframe && idx == 0,
                                    data: cleaned,
                                });
                            }
                        }
                    }
                }
            }
        });
    }
    if let Some(err) = budget_err {
        return Err(err);
    }

    if packets.is_empty() {
        return Ok(None);
    }

    let min_ts = packets.iter().map(|p| p.timestamp_ms).min().unwrap_or(0);
    let max_ts = packets.iter().map(|p| p.timestamp_ms).max().unwrap_or(0);
    let fps = mkv_fps_from_timing(default_dur_ns, packets.len(), min_ts, max_ts);

    Ok(Some(MkvVideoTrack {
        codec_id,
        codec_private,
        width,
        height,
        fps,
        packets,
    }))
}

fn mkv_fps_from_timing(
    default_dur_ns: u64,
    packet_count: usize,
    min_ts_ms: u64,
    max_ts_ms: u64,
) -> (u32, u32) {
    if default_dur_ns > 0 {
        let raw_fps = 1_000_000_000.0 / default_dur_ns as f64;
        if raw_fps.is_finite() && raw_fps > 0.0 {
            let rounded = raw_fps.round();
            if rounded >= 1.0 && (raw_fps - rounded).abs() < 0.005 {
                return (rounded.min(u32::MAX as f64) as u32, 1);
            }
            let ntsc = (raw_fps * 1001.0 / 1000.0).round();
            if ntsc >= 1.0 && (raw_fps - (ntsc * 1000.0 / 1001.0)).abs() < 0.005 {
                if let Some(num) = (ntsc as u64)
                    .checked_mul(1000)
                    .and_then(|v| u32::try_from(v).ok())
                {
                    return (num, 1001);
                }
            }
            let rate = rounded.clamp(1.0, u32::MAX as f64) as u32;
            return (rate, 1);
        }
    }
    if packet_count > 1 {
        let span = max_ts_ms.saturating_sub(min_ts_ms).max(1);
        let rate = (((packet_count - 1) as f64 * 1000.0) / span as f64)
            .round()
            .clamp(1.0, u32::MAX as f64) as u32;
        return (rate, 1);
    }
    (25, 1)
}

// ---------------------------------------------------------------------------
// Bounded Seek-Based Streaming Matroska/WebM Video Reader (R16 Memory Budget)
// ---------------------------------------------------------------------------

/// Lightweight file-offset index entry for one Matroska/WebM video frame.
/// Holds zero compressed frame bytes so multi-gigabyte containers can be indexed
/// and seeked within tight R16 Standard memory ceilings.
#[derive(Clone, Debug)]
pub struct MkvVideoPacketIndex {
    pub timestamp_ms: u64,
    pub duration_ms: u64,
    pub keyframe: bool,
    /// File offset of the frame payload (unlaced) or enclosing block (laced).
    pub file_offset: u64,
    /// Byte length of the frame payload (unlaced) or enclosing block (laced).
    pub byte_len: u64,
    /// `Some(frame_idx)` when `file_offset..file_offset+byte_len` is a laced
    /// `SimpleBlock`/`Block` body requiring unpacking of frame `frame_idx`.
    pub laced_frame_index: Option<usize>,
}

/// Streaming video track index built directly from a `File` handle without
/// loading container payloads into memory.
#[derive(Clone, Debug)]
pub struct MkvVideoStreamIndex {
    pub codec_id: String,
    pub codec_private: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub fps: (u32, u32),
    pub nal_len_size: usize,
    pub packets: Vec<MkvVideoPacketIndex>,
}

/// Streaming Matroska/WebM video track index paired with R16
/// [`crate::memory_budget::BudgetLease`] reservations covering its live packet
/// table, `codec_id` string, and `codec_private` configuration bytes.
///
/// `track` is declared before `_leases` so every heap buffer drops before its
/// ledger reservation is released.
#[derive(Debug)]
pub struct BudgetedMkvVideoStreamIndex {
    track: MkvVideoStreamIndex,
    _leases: Vec<crate::memory_budget::BudgetLease>,
}

impl BudgetedMkvVideoStreamIndex {
    /// Shared view of the indexed track metadata and packet table.
    pub fn track(&self) -> &MkvVideoStreamIndex {
        &self.track
    }

    /// Total bytes currently held in the R16 memory ledger for this index.
    pub fn reserved_bytes(&self) -> u64 {
        self._leases.iter().fold(0u64, |acc, lease| {
            acc.saturating_add(lease.reserved_bytes())
        })
    }
}

impl std::ops::Deref for BudgetedMkvVideoStreamIndex {
    type Target = MkvVideoStreamIndex;

    fn deref(&self) -> &Self::Target {
        &self.track
    }
}

fn check_mkv_budget(
    needed_bytes: u64,
    max_bytes: Option<u64>,
    context: &str,
) -> Result<(), String> {
    if let Some(limit) = max_bytes {
        if needed_bytes > limit {
            return Err(format!(
                "Preview Matroska {context} needs {needed_bytes} bytes, exceeding the available memory budget ({limit} bytes)"
            ));
        }
    }
    Ok(())
}

fn try_alloc_mkv_bytes(
    len: usize,
    max_bytes: Option<u64>,
    context: &str,
) -> Result<Vec<u8>, String> {
    check_mkv_budget(len as u64, max_bytes, context)?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(len)
        .map_err(|e| format!("Cannot allocate Matroska {context} ({len} bytes): {e}"))?;
    buf.resize(len, 0);
    Ok(buf)
}

/// Strip trailing ASCII NUL bytes from a raw EBML string payload.
///
/// Because `0x00` never appears inside a multi-byte UTF-8 sequence or an
/// invalid UTF-8 run, stripping trailing `0u8` bytes before lossy UTF-8
/// decoding yields the exact same result as `String::from_utf8_lossy(raw)
/// .trim_end_matches('\0')` without allocating a temporary `String`.
fn trim_trailing_nul_bytes(mut bytes: &[u8]) -> &[u8] {
    while let Some((&0, rest)) = bytes.split_last() {
        bytes = rest;
    }
    bytes
}

/// Measure the exact UTF-8 byte length that lossy decoding of `bytes` will
/// occupy without allocating any heap memory.
fn lossy_utf8_encoded_len(bytes: &[u8]) -> Result<usize, String> {
    let mut len = 0usize;
    for chunk in bytes.utf8_chunks() {
        len = len
            .checked_add(chunk.valid().len())
            .ok_or("Matroska CodecID length overflows address space")?;
        if !chunk.invalid().is_empty() {
            len = len
                .checked_add(char::REPLACEMENT_CHARACTER.len_utf8())
                .ok_or("Matroska CodecID length overflows address space")?;
        }
    }
    Ok(len)
}

/// Lossily decode `raw` (trimming trailing NUL bytes) into an R16-accounted
/// UTF-8 byte buffer, charging the exact resulting capacity before copying.
fn copy_lossy_utf8_into_accounted(
    raw: &[u8],
    dst: &mut crate::memory_budget::AccountedVec<u8>,
    what: &str,
) -> Result<(), String> {
    let trimmed = trim_trailing_nul_bytes(raw);
    let utf8_len = lossy_utf8_encoded_len(trimmed)?;
    dst.clear_and_release();
    if utf8_len == 0 {
        return Ok(());
    }
    dst.try_reserve_exact(utf8_len, what)?;
    for chunk in trimmed.utf8_chunks() {
        dst.extend_from_slice(chunk.valid().as_bytes())?;
        if !chunk.invalid().is_empty() {
            dst.extend_from_slice("\u{FFFD}".as_bytes())?;
        }
    }
    Ok(())
}

/// Lossily decode `raw` (trimming trailing NUL bytes) into a `String` while
/// enforcing `max_bytes` against `already_resident_bytes + utf8_len` before
/// allocating.
fn copy_lossy_utf8_within_budget(
    raw: &[u8],
    already_resident_bytes: usize,
    max_bytes: Option<u64>,
    context: &str,
) -> Result<String, String> {
    let trimmed = trim_trailing_nul_bytes(raw);
    let utf8_len = lossy_utf8_encoded_len(trimmed)?;
    if utf8_len == 0 {
        return Ok(String::new());
    }
    let peak = (already_resident_bytes as u64).saturating_add(utf8_len as u64);
    check_mkv_budget(peak, max_bytes, context)?;
    let mut out = Vec::new();
    out.try_reserve_exact(utf8_len)
        .map_err(|e| format!("Cannot allocate Matroska {context} ({utf8_len} bytes): {e}"))?;
    for chunk in trimmed.utf8_chunks() {
        out.extend_from_slice(chunk.valid().as_bytes());
        if !chunk.invalid().is_empty() {
            out.extend_from_slice("\u{FFFD}".as_bytes());
        }
    }
    String::from_utf8(out).map_err(|e| format!("Invalid UTF-8 in Matroska {context}: {e}"))
}

fn read_byte_at(file: &mut File, pos: u64, end: u64) -> Result<Option<u8>, String> {
    if pos >= end {
        return Ok(None);
    }
    file.seek(SeekFrom::Start(pos))
        .map_err(|e| format!("Seek Matroska at {pos}: {e}"))?;
    let mut b = [0u8; 1];
    match file.read(&mut b) {
        Ok(0) => Ok(None),
        Ok(_) => Ok(Some(b[0])),
        Err(e) => Err(format!("Read Matroska at {pos}: {e}")),
    }
}

fn read_vint_id_file(file: &mut File, pos: u64, end: u64) -> Result<Option<(u32, u64)>, String> {
    let Some(first) = read_byte_at(file, pos, end)? else {
        return Ok(None);
    };
    if first == 0 {
        return Ok(None);
    }
    let len = first.leading_zeros() as usize + 1;
    if len > 4 || pos.saturating_add(len as u64) > end {
        return Ok(None);
    }
    let mut buf = [0u8; 4];
    buf[0] = first;
    if len > 1 {
        file.read_exact(&mut buf[1..len])
            .map_err(|e| format!("Read Matroska element ID: {e}"))?;
    }
    let mut id = 0u32;
    for &b in &buf[..len] {
        id = (id << 8) | u32::from(b);
    }
    Ok(Some((id, pos + len as u64)))
}

fn read_vint_raw_file(
    file: &mut File,
    pos: u64,
    end: u64,
) -> Result<Option<(u64, u64, usize)>, String> {
    let Some(first) = read_byte_at(file, pos, end)? else {
        return Ok(None);
    };
    if first == 0 {
        return Ok(None);
    }
    let len = first.leading_zeros() as usize + 1;
    if len > 8 || pos.saturating_add(len as u64) > end {
        return Ok(None);
    }
    let mut buf = [0u8; 8];
    buf[0] = first;
    if len > 1 {
        file.read_exact(&mut buf[1..len])
            .map_err(|e| format!("Read Matroska VINT: {e}"))?;
    }
    let mask = if len == 8 {
        0u8
    } else {
        (1u8 << (8 - len)) - 1
    };
    let mut val = u64::from(first & mask);
    for &b in &buf[1..len] {
        val = (val << 8) | u64::from(b);
    }
    Ok(Some((val, pos + len as u64, len)))
}

fn read_vint_size_file(
    file: &mut File,
    pos: u64,
    end: u64,
) -> Result<Option<(Option<u64>, u64)>, String> {
    let Some((val, next, len)) = read_vint_raw_file(file, pos, end)? else {
        return Ok(None);
    };
    let all_ones = (1u64 << (7 * len)) - 1;
    if val == all_ones {
        Ok(Some((None, next)))
    } else {
        Ok(Some((Some(val), next)))
    }
}

fn read_be_uint_file(file: &mut File, pos: u64, len: u64) -> Result<u64, String> {
    let n = (len as usize).min(8);
    let mut buf = [0u8; 8];
    file.seek(SeekFrom::Start(pos))
        .map_err(|e| format!("Seek Matroska uint: {e}"))?;
    file.read_exact(&mut buf[..n])
        .map_err(|e| format!("Read Matroska uint: {e}"))?;
    Ok(read_be_uint(&buf[..n]))
}

fn skip_zero_padding_file(file: &mut File, mut pos: u64, end: u64) -> Result<u64, String> {
    let mut chunk = [0u8; 64];
    while pos < end {
        let to_read = (end - pos).min(chunk.len() as u64) as usize;
        file.seek(SeekFrom::Start(pos))
            .map_err(|e| format!("Seek Matroska padding: {e}"))?;
        let n = file
            .read(&mut chunk[..to_read])
            .map_err(|e| format!("Read Matroska padding: {e}"))?;
        if n == 0 {
            return Ok(end);
        }
        for (i, &b) in chunk[..n].iter().enumerate() {
            if b != 0 {
                return Ok(pos + i as u64);
            }
        }
        pos += n as u64;
    }
    Ok(end)
}

#[allow(clippy::too_many_arguments)]
fn index_cluster_streaming(
    file: &mut File,
    cluster_start: u64,
    cluster_limit: u64,
    known_size: bool,
    vnum: u64,
    ts_scale_ns: u64,
    default_frame_dur_ms: u64,
    max_bytes: Option<u64>,
    codec_private_len: usize,
    packets: &mut Vec<MkvVideoPacketIndex>,
) -> Result<u64, String> {
    let mut pos = cluster_start;
    let mut base_ticks = 0u64;

    while pos < cluster_limit {
        pos = skip_zero_padding_file(file, pos, cluster_limit)?;
        if pos >= cluster_limit {
            break;
        }
        let elem_start = pos;
        let Some((cid, after_id)) = read_vint_id_file(file, pos, cluster_limit)? else {
            break;
        };
        if !known_size && terminates_unknown_cluster(cid) {
            return Ok(elem_start);
        }
        let Some((size_opt, body_start)) = read_vint_size_file(file, after_id, cluster_limit)?
        else {
            break;
        };
        let Some(sz) = size_opt else {
            return Ok(cluster_limit);
        };
        let body_end = body_start.saturating_add(sz).min(cluster_limit);

        if cid == 0xE7 {
            base_ticks = read_be_uint_file(file, body_start, body_end - body_start)?;
        } else if cid == 0xA3 || cid == 0xA0 {
            let (blk_span, is_simple, group_dur_ticks, has_ref) = if cid == 0xA3 {
                (Some((body_start, body_end)), true, None, false)
            } else {
                let mut blk = None;
                let mut bdur = None;
                let mut href = false;
                let mut gp = body_start;
                while gp < body_end {
                    let Some((bid, b_after_id)) = read_vint_id_file(file, gp, body_end)? else {
                        break;
                    };
                    let Some((Some(bsz), b_body_start)) =
                        read_vint_size_file(file, b_after_id, body_end)?
                    else {
                        break;
                    };
                    let b_body_end = b_body_start.saturating_add(bsz).min(body_end);
                    match bid {
                        0xA1 => blk = Some((b_body_start, b_body_end)),
                        0x9B => {
                            bdur = Some(read_be_uint_file(
                                file,
                                b_body_start,
                                b_body_end - b_body_start,
                            )?)
                        }
                        0xFB => href = true,
                        _ => {}
                    }
                    gp = b_body_end;
                }
                (blk, false, bdur, href)
            };

            if let Some((blk_start, blk_end)) = blk_span {
                if let Some((tn, after_tn, _)) = read_vint_raw_file(file, blk_start, blk_end)? {
                    if tn == vnum && after_tn + 3 <= blk_end {
                        let mut hdr = [0u8; 3];
                        file.seek(SeekFrom::Start(after_tn))
                            .map_err(|e| format!("Seek Matroska block header: {e}"))?;
                        file.read_exact(&mut hdr)
                            .map_err(|e| format!("Read Matroska block header: {e}"))?;
                        let rel = i16::from_be_bytes([hdr[0], hdr[1]]);
                        let flags = hdr[2];
                        let lacing = (flags >> 1) & 0x03;
                        let payload_start = after_tn + 3;
                        let abs_ticks = (base_ticks as i128 + i128::from(rel)).max(0) as u64;
                        let base_ts_ms =
                            (abs_ticks.saturating_mul(ts_scale_ns) + 500_000) / 1_000_000;
                        let block_keyframe = if is_simple {
                            (flags & 0x80) != 0
                        } else {
                            !has_ref
                        };

                        if lacing == 0 {
                            let dur_ms = match group_dur_ticks {
                                Some(dt) if dt > 0 => {
                                    ((dt.saturating_mul(ts_scale_ns) + 500_000) / 1_000_000).max(1)
                                }
                                _ => default_frame_dur_ms,
                            };
                            packets.push(MkvVideoPacketIndex {
                                timestamp_ms: base_ts_ms,
                                duration_ms: dur_ms,
                                keyframe: block_keyframe,
                                file_offset: payload_start,
                                byte_len: blk_end.saturating_sub(payload_start),
                                laced_frame_index: None,
                            });
                        } else {
                            let blk_len = blk_end.saturating_sub(blk_start);
                            let blk_len_usize = usize::try_from(blk_len)
                                .map_err(|_| "Matroska laced block exceeds addressable memory")?;
                            let mut blk_buf =
                                try_alloc_mkv_bytes(blk_len_usize, max_bytes, "laced block")?;
                            file.seek(SeekFrom::Start(blk_start))
                                .map_err(|e| format!("Seek Matroska laced block: {e}"))?;
                            file.read_exact(&mut blk_buf)
                                .map_err(|e| format!("Read Matroska laced block: {e}"))?;
                            if let Some((_, _, _, frames)) = parse_block_frames(&blk_buf) {
                                let count = frames.len().max(1);
                                let per_frame_dur_ms = match group_dur_ticks {
                                    Some(dt) if dt > 0 => {
                                        let total_ms =
                                            (dt.saturating_mul(ts_scale_ns) + 500_000) / 1_000_000;
                                        (total_ms / count as u64).max(1)
                                    }
                                    _ => default_frame_dur_ms,
                                };
                                for idx in 0..count {
                                    packets.push(MkvVideoPacketIndex {
                                        timestamp_ms: base_ts_ms
                                            .saturating_add(per_frame_dur_ms * idx as u64),
                                        duration_ms: per_frame_dur_ms,
                                        keyframe: block_keyframe && idx == 0,
                                        file_offset: blk_start,
                                        byte_len: blk_len,
                                        laced_frame_index: Some(idx),
                                    });
                                }
                            }
                        }

                        // Periodically verify index metadata itself fits within R16 memory budget.
                        if packets.len() % 256 == 0 {
                            let index_bytes = (packets.len() as u64)
                                .saturating_mul(std::mem::size_of::<MkvVideoPacketIndex>() as u64)
                                .saturating_add(codec_private_len as u64);
                            check_mkv_budget(index_bytes, max_bytes, "packet index")?;
                        }
                    }
                }
            }
        }
        pos = body_end;
    }

    Ok(pos)
}

/// Index any Matroska/WebM video track by streaming EBML headers directly from disk
/// with `Seek`, never calling `fs::read` on the container and strictly enforcing
/// `max_bytes` (the active R16 headroom, or `None` in YOLO mode).
pub fn index_mkv_video_streaming(
    path: &Path,
    max_bytes: Option<u64>,
) -> Result<Option<MkvVideoStreamIndex>, String> {
    let mut file = File::open(path)
        .map_err(|e| format!("Cannot open Matroska source {}: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("Cannot stat Matroska source {}: {e}", path.display()))?
        .len();
    if file_len < 4 {
        return Err("File is not a Matroska container".into());
    }
    let mut sig = [0u8; 4];
    file.read_exact(&mut sig)
        .map_err(|e| format!("Cannot read Matroska header: {e}"))?;
    if sig != [0x1A, 0x45, 0xDF, 0xA3] {
        return Err("File is not a Matroska container".into());
    }

    let mut ts_scale_ns = 1_000_000u64;
    let mut vid_track_num: Option<u64> = None;
    let mut codec_id = String::new();
    let mut codec_private = Vec::new();
    let mut width = 0u32;
    let mut height = 0u32;
    let mut default_dur_ns = 0u64;
    let mut packets: Vec<MkvVideoPacketIndex> = Vec::new();
    let mut deferred_clusters: Vec<(u64, u64, bool)> = Vec::new();

    let mut top_pos = 0u64;
    while top_pos < file_len {
        top_pos = skip_zero_padding_file(&mut file, top_pos, file_len)?;
        if top_pos >= file_len {
            break;
        }
        let Some((top_id, after_id)) = read_vint_id_file(&mut file, top_pos, file_len)? else {
            break;
        };
        let Some((top_size, seg_start)) = read_vint_size_file(&mut file, after_id, file_len)?
        else {
            break;
        };
        let seg_limit = match top_size {
            Some(sz) => seg_start.saturating_add(sz).min(file_len),
            None => file_len,
        };
        if top_id != 0x1853_8067 {
            top_pos = seg_limit;
            continue;
        }

        let mut pos = seg_start;
        while pos < seg_limit {
            pos = skip_zero_padding_file(&mut file, pos, seg_limit)?;
            if pos >= seg_limit {
                break;
            }
            let elem_start = pos;
            let Some((cid, c_after_id)) = read_vint_id_file(&mut file, pos, seg_limit)? else {
                break;
            };
            if top_size.is_none() && cid == 0x1A45_DFA3 {
                pos = elem_start;
                break;
            }
            let Some((c_size, body_start)) = read_vint_size_file(&mut file, c_after_id, seg_limit)?
            else {
                break;
            };
            let known_size = c_size.is_some();
            let body_end = match c_size {
                Some(sz) => body_start.saturating_add(sz).min(seg_limit),
                None => seg_limit,
            };

            match cid {
                0x1549_A966 => {
                    // Info (small metadata element)
                    let len = usize::try_from(body_end - body_start)
                        .map_err(|_| "Matroska Info element exceeds memory")?;
                    let mut body = try_alloc_mkv_bytes(len, max_bytes, "Info header")?;
                    file.seek(SeekFrom::Start(body_start))
                        .map_err(|e| format!("Seek Matroska Info: {e}"))?;
                    file.read_exact(&mut body)
                        .map_err(|e| format!("Read Matroska Info: {e}"))?;
                    walk_ebml(&body, |iid, val| {
                        if iid == 0x2AD7_B1 {
                            ts_scale_ns = read_be_uint(val).max(1);
                        }
                    });
                    pos = body_end;
                }
                0x1654_AE6B => {
                    // Tracks (small metadata element)
                    let len = usize::try_from(body_end - body_start)
                        .map_err(|_| "Matroska Tracks element exceeds memory")?;
                    let mut body = try_alloc_mkv_bytes(len, max_bytes, "Tracks header")?;
                    file.seek(SeekFrom::Start(body_start))
                        .map_err(|e| format!("Seek Matroska Tracks: {e}"))?;
                    file.read_exact(&mut body)
                        .map_err(|e| format!("Read Matroska Tracks: {e}"))?;
                    let body_base = body.as_ptr() as usize;
                    let mut found_cid: Option<(usize, usize)> = None;
                    let mut found_cpriv: Option<(usize, usize)> = None;
                    walk_ebml(&body, |tid, entry| {
                        if tid == 0xAE && vid_track_num.is_none() {
                            let mut tnum = 0u64;
                            let mut ttype = 0u64;
                            let mut cid_span: Option<(usize, usize)> = None;
                            let mut cpriv_span: Option<(usize, usize)> = None;
                            let mut w = 0u32;
                            let mut h = 0u32;
                            let mut ddur = 0u64;
                            walk_ebml(entry, |eid, eval| match eid {
                                0xD7 => tnum = read_be_uint(eval),
                                0x83 => ttype = read_be_uint(eval),
                                0x86 => {
                                    let off = (eval.as_ptr() as usize).saturating_sub(body_base);
                                    cid_span = Some((off, eval.len()));
                                }
                                0x63A2 => {
                                    let off = (eval.as_ptr() as usize).saturating_sub(body_base);
                                    cpriv_span = Some((off, eval.len()));
                                }
                                0x23E3_83 => ddur = read_be_uint(eval),
                                0xE0 => walk_ebml(eval, |vid, vval| match vid {
                                    0xB0 => w = read_be_uint(vval) as u32,
                                    0xBA => h = read_be_uint(vval) as u32,
                                    _ => {}
                                }),
                                _ => {}
                            });
                            if ttype == 1 {
                                vid_track_num = Some(tnum);
                                found_cid = cid_span;
                                found_cpriv = cpriv_span;
                                width = w;
                                height = h;
                                default_dur_ns = ddur;
                            }
                        }
                    });
                    if let Some((off, clen)) = found_cid {
                        if let Some(slice) = body.get(off..off.saturating_add(clen)) {
                            codec_id = copy_lossy_utf8_within_budget(
                                slice,
                                body.len(),
                                max_bytes,
                                "codec ID",
                            )?;
                        }
                    }
                    if let Some((off, clen)) = found_cpriv {
                        if let Some(slice) = body.get(off..off.saturating_add(clen)) {
                            let peak = (body.len() as u64)
                                .saturating_add(codec_id.len() as u64)
                                .saturating_add(slice.len() as u64);
                            check_mkv_budget(peak, max_bytes, "codec private")?;
                            let mut cpriv = Vec::new();
                            cpriv.try_reserve_exact(slice.len()).map_err(|e| {
                                format!(
                                    "Cannot allocate Matroska codec private ({} bytes): {e}",
                                    slice.len()
                                )
                            })?;
                            cpriv.extend_from_slice(slice);
                            codec_private = cpriv;
                        }
                    }
                    pos = body_end;
                }
                0x1F43_B675 => {
                    // Cluster: stream block headers in place with O(1) payload memory!
                    if let Some(vnum) = vid_track_num {
                        let default_frame_dur_ms = if default_dur_ns > 0 {
                            ((default_dur_ns + 500_000) / 1_000_000).max(1)
                        } else {
                            40
                        };
                        pos = index_cluster_streaming(
                            &mut file,
                            body_start,
                            body_end,
                            known_size,
                            vnum,
                            ts_scale_ns,
                            default_frame_dur_ms,
                            max_bytes,
                            codec_private.len().saturating_add(codec_id.len()),
                            &mut packets,
                        )?;
                    } else if known_size {
                        deferred_clusters.push((body_start, body_end, true));
                        pos = body_end;
                    } else {
                        // Unknown-size cluster before Tracks: scan child headers to locate end.
                        let mut cp = body_start;
                        while cp < seg_limit {
                            cp = skip_zero_padding_file(&mut file, cp, seg_limit)?;
                            if cp >= seg_limit {
                                break;
                            }
                            let c_elem_start = cp;
                            let Some((sub_id, sub_after)) =
                                read_vint_id_file(&mut file, cp, seg_limit)?
                            else {
                                break;
                            };
                            if terminates_unknown_cluster(sub_id) {
                                cp = c_elem_start;
                                break;
                            }
                            let Some((Some(sub_sz), sub_body)) =
                                read_vint_size_file(&mut file, sub_after, seg_limit)?
                            else {
                                cp = seg_limit;
                                break;
                            };
                            cp = sub_body.saturating_add(sub_sz).min(seg_limit);
                        }
                        deferred_clusters.push((body_start, cp, true));
                        pos = cp;
                    }
                }
                _ => {
                    // Skip SeekHead, Cues, Tags, Chapters, Attachments, Void via O(1) seek.
                    pos = body_end;
                }
            }
        }
        top_pos = pos.max(seg_limit);
        if top_size.is_none() {
            top_pos = pos;
        }
    }

    let Some(vnum) = vid_track_num else {
        return Ok(None);
    };

    if !deferred_clusters.is_empty() {
        let default_frame_dur_ms = if default_dur_ns > 0 {
            ((default_dur_ns + 500_000) / 1_000_000).max(1)
        } else {
            40
        };
        let mut deferred_packets = Vec::new();
        for (c_start, c_end, known) in deferred_clusters {
            let _ = index_cluster_streaming(
                &mut file,
                c_start,
                c_end,
                known,
                vnum,
                ts_scale_ns,
                default_frame_dur_ms,
                max_bytes,
                codec_private.len().saturating_add(codec_id.len()),
                &mut deferred_packets,
            )?;
        }
        deferred_packets.extend(packets);
        packets = deferred_packets;
    }

    if packets.is_empty() {
        return Ok(None);
    }

    let index_bytes = (packets.len() as u64)
        .saturating_mul(std::mem::size_of::<MkvVideoPacketIndex>() as u64)
        .saturating_add(codec_private.len() as u64)
        .saturating_add(codec_id.len() as u64);
    check_mkv_budget(index_bytes, max_bytes, "packet index")?;

    let is_avc = codec_id == "V_MPEG4/ISO/AVC";
    let is_hevc = codec_id == "V_MPEGH/ISO/HEVC";
    let nal_len_size = if is_avc && codec_private.len() >= 5 && codec_private[0] == 1 {
        let nls = usize::from((codec_private[4] & 0x03) + 1);
        codec_private[4] |= 0x03;
        nls
    } else if is_hevc && codec_private.len() >= 22 {
        let nls = usize::from((codec_private[21] & 0x03) + 1);
        codec_private[21] |= 0x03;
        nls
    } else {
        4
    };

    let min_ts = packets.iter().map(|p| p.timestamp_ms).min().unwrap_or(0);
    let max_ts = packets.iter().map(|p| p.timestamp_ms).max().unwrap_or(0);
    let fps = mkv_fps_from_timing(default_dur_ns, packets.len(), min_ts, max_ts);

    Ok(Some(MkvVideoStreamIndex {
        codec_id,
        codec_private,
        width,
        height,
        fps,
        nal_len_size,
        packets,
    }))
}

#[allow(clippy::too_many_arguments)]
fn index_cluster_streaming_budgeted(
    file: &mut File,
    cluster_start: u64,
    cluster_limit: u64,
    known_size: bool,
    vnum: u64,
    ts_scale_ns: u64,
    default_frame_dur_ms: u64,
    yolo: bool,
    packets: &mut crate::memory_budget::AccountedVec<MkvVideoPacketIndex>,
) -> Result<u64, String> {
    let mut pos = cluster_start;
    let mut base_ticks = 0u64;

    while pos < cluster_limit {
        pos = skip_zero_padding_file(file, pos, cluster_limit)?;
        if pos >= cluster_limit {
            break;
        }
        let elem_start = pos;
        let Some((cid, after_id)) = read_vint_id_file(file, pos, cluster_limit)? else {
            break;
        };
        if !known_size && terminates_unknown_cluster(cid) {
            return Ok(elem_start);
        }
        let Some((size_opt, body_start)) = read_vint_size_file(file, after_id, cluster_limit)?
        else {
            break;
        };
        let Some(sz) = size_opt else {
            return Ok(cluster_limit);
        };
        let body_end = body_start.saturating_add(sz).min(cluster_limit);

        if cid == 0xE7 {
            base_ticks = read_be_uint_file(file, body_start, body_end - body_start)?;
        } else if cid == 0xA3 || cid == 0xA0 {
            let (blk_span, is_simple, group_dur_ticks, has_ref) = if cid == 0xA3 {
                (Some((body_start, body_end)), true, None, false)
            } else {
                let mut blk = None;
                let mut bdur = None;
                let mut href = false;
                let mut gp = body_start;
                while gp < body_end {
                    let Some((bid, b_after_id)) = read_vint_id_file(file, gp, body_end)? else {
                        break;
                    };
                    let Some((Some(bsz), b_body_start)) =
                        read_vint_size_file(file, b_after_id, body_end)?
                    else {
                        break;
                    };
                    let b_body_end = b_body_start.saturating_add(bsz).min(body_end);
                    match bid {
                        0xA1 => blk = Some((b_body_start, b_body_end)),
                        0x9B => {
                            bdur = Some(read_be_uint_file(
                                file,
                                b_body_start,
                                b_body_end - b_body_start,
                            )?)
                        }
                        0xFB => href = true,
                        _ => {}
                    }
                    gp = b_body_end;
                }
                (blk, false, bdur, href)
            };

            if let Some((blk_start, blk_end)) = blk_span {
                if let Some((tn, after_tn, _)) = read_vint_raw_file(file, blk_start, blk_end)? {
                    if tn == vnum && after_tn + 3 <= blk_end {
                        let mut hdr = [0u8; 3];
                        file.seek(SeekFrom::Start(after_tn))
                            .map_err(|e| format!("Seek Matroska block header: {e}"))?;
                        file.read_exact(&mut hdr)
                            .map_err(|e| format!("Read Matroska block header: {e}"))?;
                        let rel = i16::from_be_bytes([hdr[0], hdr[1]]);
                        let flags = hdr[2];
                        let lacing = (flags >> 1) & 0x03;
                        let payload_start = after_tn + 3;
                        let abs_ticks = (base_ticks as i128 + i128::from(rel)).max(0) as u64;
                        let base_ts_ms =
                            (abs_ticks.saturating_mul(ts_scale_ns) + 500_000) / 1_000_000;
                        let block_keyframe = if is_simple {
                            (flags & 0x80) != 0
                        } else {
                            !has_ref
                        };

                        if lacing == 0 {
                            let dur_ms = match group_dur_ticks {
                                Some(dt) if dt > 0 => {
                                    ((dt.saturating_mul(ts_scale_ns) + 500_000) / 1_000_000).max(1)
                                }
                                _ => default_frame_dur_ms,
                            };
                            packets.push(MkvVideoPacketIndex {
                                timestamp_ms: base_ts_ms,
                                duration_ms: dur_ms,
                                keyframe: block_keyframe,
                                file_offset: payload_start,
                                byte_len: blk_end.saturating_sub(payload_start),
                                laced_frame_index: None,
                            })?;
                        } else {
                            let blk_len = blk_end.saturating_sub(blk_start);
                            let blk_len_usize = usize::try_from(blk_len)
                                .map_err(|_| "Matroska laced block exceeds addressable memory")?;
                            let mut blk_buf =
                                crate::memory_budget::AccountedVec::<u8>::try_with_exact_capacity(
                                    blk_len_usize,
                                    "mkv_reader:laced_block",
                                    "Matroska laced block",
                                    yolo,
                                )?;
                            blk_buf.resize_filled(blk_len_usize, 0, "Matroska laced block")?;
                            file.seek(SeekFrom::Start(blk_start))
                                .map_err(|e| format!("Seek Matroska laced block: {e}"))?;
                            file.read_exact(blk_buf.as_mut_slice())
                                .map_err(|e| format!("Read Matroska laced block: {e}"))?;
                            if let Some((_, _, _, frames)) = parse_block_frames(blk_buf.as_slice())
                            {
                                let count = frames.len().max(1);
                                let per_frame_dur_ms = match group_dur_ticks {
                                    Some(dt) if dt > 0 => {
                                        let total_ms =
                                            (dt.saturating_mul(ts_scale_ns) + 500_000) / 1_000_000;
                                        (total_ms / count as u64).max(1)
                                    }
                                    _ => default_frame_dur_ms,
                                };
                                for idx in 0..count {
                                    packets.push(MkvVideoPacketIndex {
                                        timestamp_ms: base_ts_ms
                                            .saturating_add(per_frame_dur_ms * idx as u64),
                                        duration_ms: per_frame_dur_ms,
                                        keyframe: block_keyframe && idx == 0,
                                        file_offset: blk_start,
                                        byte_len: blk_len,
                                        laced_frame_index: Some(idx),
                                    })?;
                                }
                            }
                        }
                    }
                }
            }
        }
        pos = body_end;
    }

    Ok(pos)
}

/// Index any Matroska/WebM video track by streaming EBML headers directly from
/// disk while accounting for every temporary header buffer and retaining live
/// R16 [`crate::memory_budget::BudgetLease`] reservations for the returned
/// packet index, `codec_id` string, and `codec_private` configuration until
/// the caller drops the returned [`BudgetedMkvVideoStreamIndex`].
pub fn index_mkv_video_streaming_budgeted(
    path: &Path,
    yolo: bool,
) -> Result<Option<BudgetedMkvVideoStreamIndex>, String> {
    let mut file = File::open(path)
        .map_err(|e| format!("Cannot open Matroska source {}: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("Cannot stat Matroska source {}: {e}", path.display()))?
        .len();
    if file_len < 4 {
        return Err("File is not a Matroska container".into());
    }
    let mut sig = [0u8; 4];
    file.read_exact(&mut sig)
        .map_err(|e| format!("Cannot read Matroska header: {e}"))?;
    if sig != [0x1A, 0x45, 0xDF, 0xA3] {
        return Err("File is not a Matroska container".into());
    }

    let mut ts_scale_ns = 1_000_000u64;
    let mut vid_track_num: Option<u64> = None;
    let mut codec_id_bytes =
        crate::memory_budget::AccountedVec::<u8>::new("mkv_reader:codec_id", yolo);
    let mut codec_private =
        crate::memory_budget::AccountedVec::<u8>::new("mkv_reader:codec_private", yolo);
    let mut width = 0u32;
    let mut height = 0u32;
    let mut default_dur_ns = 0u64;
    let mut packets =
        crate::memory_budget::AccountedVec::<MkvVideoPacketIndex>::new("mkv_reader:packets", yolo);
    let mut deferred_clusters = crate::memory_budget::AccountedVec::<(u64, u64, bool)>::new(
        "mkv_reader:deferred_clusters",
        yolo,
    );

    let mut top_pos = 0u64;
    while top_pos < file_len {
        top_pos = skip_zero_padding_file(&mut file, top_pos, file_len)?;
        if top_pos >= file_len {
            break;
        }
        let Some((top_id, after_id)) = read_vint_id_file(&mut file, top_pos, file_len)? else {
            break;
        };
        let Some((top_size, seg_start)) = read_vint_size_file(&mut file, after_id, file_len)?
        else {
            break;
        };
        let seg_limit = match top_size {
            Some(sz) => seg_start.saturating_add(sz).min(file_len),
            None => file_len,
        };
        if top_id != 0x1853_8067 {
            top_pos = seg_limit;
            continue;
        }

        let mut pos = seg_start;
        while pos < seg_limit {
            pos = skip_zero_padding_file(&mut file, pos, seg_limit)?;
            if pos >= seg_limit {
                break;
            }
            let elem_start = pos;
            let Some((cid, c_after_id)) = read_vint_id_file(&mut file, pos, seg_limit)? else {
                break;
            };
            if top_size.is_none() && cid == 0x1A45_DFA3 {
                pos = elem_start;
                break;
            }
            let Some((c_size, body_start)) = read_vint_size_file(&mut file, c_after_id, seg_limit)?
            else {
                break;
            };
            let known_size = c_size.is_some();
            let body_end = match c_size {
                Some(sz) => body_start.saturating_add(sz).min(seg_limit),
                None => seg_limit,
            };

            match cid {
                0x1549_A966 => {
                    let len = usize::try_from(body_end - body_start)
                        .map_err(|_| "Matroska Info element exceeds memory")?;
                    let mut body =
                        crate::memory_budget::AccountedVec::<u8>::try_with_exact_capacity(
                            len,
                            "mkv_reader:info",
                            "Matroska Info header",
                            yolo,
                        )?;
                    body.resize_filled(len, 0, "Matroska Info header")?;
                    file.seek(SeekFrom::Start(body_start))
                        .map_err(|e| format!("Seek Matroska Info: {e}"))?;
                    file.read_exact(body.as_mut_slice())
                        .map_err(|e| format!("Read Matroska Info: {e}"))?;
                    walk_ebml(body.as_slice(), |iid, val| {
                        if iid == 0x2AD7_B1 {
                            ts_scale_ns = read_be_uint(val).max(1);
                        }
                    });
                    pos = body_end;
                }
                0x1654_AE6B => {
                    let len = usize::try_from(body_end - body_start)
                        .map_err(|_| "Matroska Tracks element exceeds memory")?;
                    let mut body =
                        crate::memory_budget::AccountedVec::<u8>::try_with_exact_capacity(
                            len,
                            "mkv_reader:tracks",
                            "Matroska Tracks header",
                            yolo,
                        )?;
                    body.resize_filled(len, 0, "Matroska Tracks header")?;
                    file.seek(SeekFrom::Start(body_start))
                        .map_err(|e| format!("Seek Matroska Tracks: {e}"))?;
                    file.read_exact(body.as_mut_slice())
                        .map_err(|e| format!("Read Matroska Tracks: {e}"))?;
                    let body_base = body.as_slice().as_ptr() as usize;
                    let mut found_cid: Option<(usize, usize)> = None;
                    let mut found_cpriv: Option<(usize, usize)> = None;
                    walk_ebml(body.as_slice(), |tid, entry| {
                        if tid == 0xAE && vid_track_num.is_none() {
                            let mut tnum = 0u64;
                            let mut ttype = 0u64;
                            let mut cid_span: Option<(usize, usize)> = None;
                            let mut cpriv_span: Option<(usize, usize)> = None;
                            let mut w = 0u32;
                            let mut h = 0u32;
                            let mut ddur = 0u64;
                            walk_ebml(entry, |eid, eval| match eid {
                                0xD7 => tnum = read_be_uint(eval),
                                0x83 => ttype = read_be_uint(eval),
                                0x86 => {
                                    let off = (eval.as_ptr() as usize).saturating_sub(body_base);
                                    cid_span = Some((off, eval.len()));
                                }
                                0x63A2 => {
                                    let off = (eval.as_ptr() as usize).saturating_sub(body_base);
                                    cpriv_span = Some((off, eval.len()));
                                }
                                0x23E3_83 => ddur = read_be_uint(eval),
                                0xE0 => walk_ebml(eval, |vid, vval| match vid {
                                    0xB0 => w = read_be_uint(vval) as u32,
                                    0xBA => h = read_be_uint(vval) as u32,
                                    _ => {}
                                }),
                                _ => {}
                            });
                            if ttype == 1 {
                                vid_track_num = Some(tnum);
                                found_cid = cid_span;
                                found_cpriv = cpriv_span;
                                width = w;
                                height = h;
                                default_dur_ns = ddur;
                            }
                        }
                    });
                    if let Some((off, clen)) = found_cid {
                        if let Some(slice) = body.as_slice().get(off..off.saturating_add(clen)) {
                            copy_lossy_utf8_into_accounted(
                                slice,
                                &mut codec_id_bytes,
                                "Matroska codec ID",
                            )?;
                        }
                    }
                    if let Some((off, clen)) = found_cpriv {
                        if let Some(slice) = body.as_slice().get(off..off.saturating_add(clen)) {
                            codec_private.clear_and_release();
                            codec_private
                                .try_reserve_exact(slice.len(), "Matroska codec private")?;
                            codec_private.extend_from_slice(slice)?;
                        }
                    }
                    pos = body_end;
                }
                0x1F43_B675 => {
                    if let Some(vnum) = vid_track_num {
                        let default_frame_dur_ms = if default_dur_ns > 0 {
                            ((default_dur_ns + 500_000) / 1_000_000).max(1)
                        } else {
                            40
                        };
                        pos = index_cluster_streaming_budgeted(
                            &mut file,
                            body_start,
                            body_end,
                            known_size,
                            vnum,
                            ts_scale_ns,
                            default_frame_dur_ms,
                            yolo,
                            &mut packets,
                        )?;
                    } else if known_size {
                        deferred_clusters.push((body_start, body_end, true))?;
                        pos = body_end;
                    } else {
                        let mut cp = body_start;
                        while cp < seg_limit {
                            cp = skip_zero_padding_file(&mut file, cp, seg_limit)?;
                            if cp >= seg_limit {
                                break;
                            }
                            let c_elem_start = cp;
                            let Some((sub_id, sub_after)) =
                                read_vint_id_file(&mut file, cp, seg_limit)?
                            else {
                                break;
                            };
                            if terminates_unknown_cluster(sub_id) {
                                cp = c_elem_start;
                                break;
                            }
                            let Some((Some(sub_sz), sub_body)) =
                                read_vint_size_file(&mut file, sub_after, seg_limit)?
                            else {
                                cp = seg_limit;
                                break;
                            };
                            cp = sub_body.saturating_add(sub_sz).min(seg_limit);
                        }
                        deferred_clusters.push((body_start, cp, true))?;
                        pos = cp;
                    }
                }
                _ => {
                    pos = body_end;
                }
            }
        }
        top_pos = pos.max(seg_limit);
        if top_size.is_none() {
            top_pos = pos;
        }
    }

    let Some(vnum) = vid_track_num else {
        return Ok(None);
    };

    if !deferred_clusters.is_empty() {
        let default_frame_dur_ms = if default_dur_ns > 0 {
            ((default_dur_ns + 500_000) / 1_000_000).max(1)
        } else {
            40
        };
        let mut deferred_packets = crate::memory_budget::AccountedVec::<MkvVideoPacketIndex>::new(
            "mkv_reader:packets",
            yolo,
        );
        for &(c_start, c_end, known) in deferred_clusters.as_slice() {
            let _ = index_cluster_streaming_budgeted(
                &mut file,
                c_start,
                c_end,
                known,
                vnum,
                ts_scale_ns,
                default_frame_dur_ms,
                yolo,
                &mut deferred_packets,
            )?;
        }
        if !packets.is_empty() {
            deferred_packets.try_reserve_exact(packets.len(), "Matroska deferred packets")?;
            for pkt in packets.as_slice() {
                deferred_packets.push(pkt.clone())?;
            }
        }
        packets = deferred_packets;
    }
    drop(deferred_clusters);

    if packets.is_empty() {
        return Ok(None);
    }

    let is_avc = codec_id_bytes.as_slice() == b"V_MPEG4/ISO/AVC";
    let is_hevc = codec_id_bytes.as_slice() == b"V_MPEGH/ISO/HEVC";
    let nal_len_size = if is_avc && codec_private.len() >= 5 && codec_private[0] == 1 {
        let nls = usize::from((codec_private[4] & 0x03) + 1);
        codec_private[4] |= 0x03;
        nls
    } else if is_hevc && codec_private.len() >= 22 {
        let nls = usize::from((codec_private[21] & 0x03) + 1);
        codec_private[21] |= 0x03;
        nls
    } else {
        4
    };

    let min_ts = packets.iter().map(|p| p.timestamp_ms).min().unwrap_or(0);
    let max_ts = packets.iter().map(|p| p.timestamp_ms).max().unwrap_or(0);
    let fps = mkv_fps_from_timing(default_dur_ns, packets.len(), min_ts, max_ts);

    let (packets_vec, packets_lease) = packets.into_parts();
    let (codec_private_vec, codec_private_lease) = codec_private.into_parts();
    let (codec_id_vec, codec_id_lease) = codec_id_bytes.into_parts();
    let codec_id = String::from_utf8(codec_id_vec)
        .map_err(|e| format!("Invalid UTF-8 in Matroska CodecID: {e}"))?;
    let mut leases = Vec::new();
    if packets_lease.reserved_bytes() > 0 {
        leases.push(packets_lease);
    }
    if codec_private_lease.reserved_bytes() > 0 {
        leases.push(codec_private_lease);
    }
    if codec_id_lease.reserved_bytes() > 0 {
        leases.push(codec_id_lease);
    }

    Ok(Some(BudgetedMkvVideoStreamIndex {
        track: MkvVideoStreamIndex {
            codec_id,
            codec_private: codec_private_vec,
            width,
            height,
            fps,
            nal_len_size,
            packets: packets_vec,
        },
        _leases: leases,
    }))
}

/// Read one compressed Matroska/WebM video packet by file offset, strictly
/// enforcing `max_bytes` (the active R16 headroom, or `None` in YOLO mode)
/// BEFORE allocating the packet buffer.
pub fn read_mkv_video_packet_budgeted(
    file: &mut File,
    index: &MkvVideoStreamIndex,
    pkt_idx: usize,
    max_bytes: Option<u64>,
) -> Result<Vec<u8>, String> {
    let entry = index
        .packets
        .get(pkt_idx)
        .ok_or("Matroska packet index out of range")?;
    let raw_len = usize::try_from(entry.byte_len)
        .map_err(|_| "Matroska video packet exceeds addressable memory")?;
    let mut raw = try_alloc_mkv_bytes(raw_len, max_bytes, "video packet")?;
    file.seek(SeekFrom::Start(entry.file_offset))
        .map_err(|e| format!("Seek Matroska video packet: {e}"))?;
    file.read_exact(&mut raw)
        .map_err(|e| format!("Read Matroska video packet: {e}"))?;

    let payload = if let Some(laced_idx) = entry.laced_frame_index {
        let (_, _, _, frames) =
            parse_block_frames(&raw).ok_or("Invalid laced Matroska video block")?;
        frames
            .get(laced_idx)
            .ok_or("Matroska laced frame index out of range")?
            .to_vec()
    } else {
        raw
    };

    let cleaned = if index.codec_id == "V_MPEG4/ISO/AVC" {
        let norm = normalize_nal_length_size(&payload, index.nal_len_size);
        super::h264::strip_non_playback_sei(&norm)
    } else if index.codec_id == "V_MPEGH/ISO/HEVC" {
        let norm = normalize_nal_length_size(&payload, index.nal_len_size);
        strip_hevc_non_playback_sei(&norm)
    } else {
        payload
    };
    Ok(cleaned)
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
        mkv.write_block(
            3,
            84,
            true,
            &[
                0x16, 0x00, 0x0B, 0x0F, 0x00, 0x08, 0x70, 0, 0, 0, 0x80, 0, 0, 0, 0x80, 0x00, 0x00,
            ],
        )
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
        pat.extend_from_slice(&[
            0x00, 0xB0, 0x0D, 0x00, 0x01, 0xC1, 0x00, 0x00, 0x00, 0x01, 0xE1, 0x00, 0, 0, 0, 0,
        ]);
        // PMT (PID 0x0100 -> H.264 0x1011, AC-3 0x1100 eng, Blu-ray PGS 0x1200 eng)
        let mut pmt = vec![0u8];
        let mut sec = vec![
            0x02, 0xB0, 0x00, 0x00, 0x01, 0xC1, 0x00, 0x00, 0xF0, 0x11, 0xF0, 0x00,
        ];
        // Video 0x1B on PID 0x1011
        sec.extend_from_slice(&[0x1B, 0xF0, 0x11, 0xF0, 0x00]);
        // Audio 0x81 (AC-3) on PID 0x1100 with ISO-639-2 descriptor 'eng'
        sec.extend_from_slice(&[
            0x81, 0xF1, 0x00, 0xF0, 0x06, 0x0A, 0x04, b'e', b'n', b'g', 0x00,
        ]);
        // Subtitle 0x90 (HDMV PGS) on PID 0x1200 with ISO-639-2 descriptor 'eng'
        sec.extend_from_slice(&[
            0x90, 0xF2, 0x00, 0xF0, 0x06, 0x0A, 0x04, b'e', b'n', b'g', 0x00,
        ]);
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
            0, 0, 0, 1, 0x67, 0x42, 0xC0, 0x1E, 0xD9, 0x00, 0xA0, 0x47, 0, 0, 0, 1, 0x68, 0xCE,
            0x3C, 0x80, 0, 0, 0, 1, 0x65, 0x88, 0x84, 0x00,
        ];
        for i in 0..4u64 {
            let pts = 90_000 + i * 3750;
            let vpes = make_pes(0xE0, pts, &annexb_key);
            ts.extend_from_slice(&make_bdav(0x1011, true, i as u8, &vpes));
            let apes = make_pes(0xBD, pts, &[0x0B, 0x77, 0x00, 0x00, 0x10, 0x00]);
            ts.extend_from_slice(&make_bdav(0x1100, true, i as u8, &apes));
        }
        let pgs_ds = [
            0x16, 0x00, 0x0B, 0x07, 0x80, 0x04, 0x38, 0, 0, 0, 0x80, 0, 0, 0, 0x80, 0x00, 0x00,
        ];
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
        assert_eq!(
            crate::media_pipeline::analysis::count_pictures(&mkv_path).unwrap(),
            4
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod playback_tests {
    use super::*;

    #[test]
    fn vorbis_xiph_lacing_roundtrips() {
        let headers = vec![
            b"\x01vorbis\x00\x00\x00\x00".to_vec(),
            vec![0x03; 300],
            b"\x05vorbissetup".to_vec(),
        ];
        let laced = xiph_lace_vorbis_headers(&headers).unwrap();
        let unlaced = unlace_vorbis_headers(&laced).unwrap();
        assert_eq!(unlaced[0], headers[0]);
        assert_eq!(unlaced[1], headers[1]);
        assert_eq!(unlaced[2], headers[2]);
    }

    #[test]
    fn read_vint_size_handles_eight_byte_known_and_unknown_sizes_without_overflow() {
        // ffmpeg 8-byte known size: 0x01 00 00 00 00 00 12 34
        let known = [0x01u8, 0x00, 0x00, 0x00, 0x00, 0x00, 0x12, 0x34];
        assert_eq!(read_vint_size(&known, 0), Some((Some(0x1234), 8)));

        // ffmpeg 8-byte unknown size: 0x01 FF FF FF FF FF FF FF
        let unknown8 = [0x01u8, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF];
        assert_eq!(read_vint_size(&unknown8, 0), Some((None, 8)));

        // 1-byte unknown size: 0xFF
        assert_eq!(read_vint_size(&[0xFF], 0), Some((None, 1)));
    }

    #[test]
    fn parse_block_frames_unlaces_xiph_fixed_and_ebml_lacing() {
        // Fixed-size lacing (flags = 0x80 | (2 << 1) = 0x84), 3 frames of 4 bytes each
        let mut fixed = vec![0x81, 0x00, 0x10, 0x84, 2];
        fixed.extend_from_slice(b"AAAABBBBCCCC");
        let (tn, rel, flags, frames) = parse_block_frames(&fixed).unwrap();
        assert_eq!((tn, rel, flags & 0x80), (1, 16, 0x80));
        assert_eq!(frames, vec![&b"AAAA"[..], &b"BBBB"[..], &b"CCCC"[..]]);

        // Xiph lacing (flags = 0x02), 3 frames: 3 bytes, 2 bytes, 4 bytes
        let mut xiph = vec![0x81, 0x00, 0x00, 0x02, 2, 3, 2];
        xiph.extend_from_slice(b"111223333");
        let (_, _, _, frames) = parse_block_frames(&xiph).unwrap();
        assert_eq!(frames, vec![&b"111"[..], &b"22"[..], &b"3333"[..]]);

        // EBML lacing (flags = 0x06), 3 frames: 4 bytes (0x84), 3 bytes (delta -1 -> bias 63 - 1 = 62 -> 0x80|62 = 0xBE), 5 bytes
        let mut ebml = vec![0x81, 0x00, 0x00, 0x06, 2, 0x84, 0xBE];
        ebml.extend_from_slice(b"XXXXYYYZZZZZ");
        let (_, _, _, frames) = parse_block_frames(&ebml).unwrap();
        assert_eq!(frames, vec![&b"XXXX"[..], &b"YYY"[..], &b"ZZZZZ"[..]]);
    }

    fn test_make_pes(stream_id: u8, pts_90k: u64, body: &[u8]) -> Vec<u8> {
        let mut pes = Vec::with_capacity(14 + body.len());
        pes.extend_from_slice(&[0, 0, 1, stream_id, 0, 0, 0x80, 0x80, 5]);
        pes.push(0x21 | (((pts_90k >> 30) as u8 & 0x07) << 1));
        pes.push((pts_90k >> 22) as u8);
        pes.push(0x01 | (((pts_90k >> 15) as u8 & 0x7F) << 1));
        pes.push((pts_90k >> 7) as u8);
        pes.push(0x01 | (((pts_90k as u8) & 0x7F) << 1));
        pes.extend_from_slice(body);
        pes
    }

    fn test_pgs_ds(tag: u8) -> Vec<u8> {
        let pcs = vec![
            0x00, 0x40, 0x00, 0x30, 0x10, 0x00, tag, 0x80, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00,
            0x00, 0x00, 0x10, 0x00, 0x10,
        ];
        let mut ds = Vec::new();
        ds.push(0x16);
        ds.extend_from_slice(&(pcs.len() as u16).to_be_bytes());
        ds.extend_from_slice(&pcs);
        ds.extend_from_slice(&[0x80, 0x00, 0x00]);
        ds
    }

    fn test_emit_ts(stream: &mut Vec<u8>, cc: &mut [u8; 4096], pid: u16, payload: &[u8]) {
        for (i, chunk) in payload.chunks(184).enumerate() {
            let mut p = [0xFFu8; 188];
            p[0] = 0x47;
            p[1] = ((pid >> 8) as u8 & 0x1F) | if i == 0 { 0x40 } else { 0 };
            p[2] = pid as u8;
            let c = cc[pid as usize] & 0x0F;
            cc[pid as usize] = cc[pid as usize].wrapping_add(1);
            let pad = 184 - chunk.len();
            if pad == 0 {
                p[3] = 0x10 | c;
                p[4..].copy_from_slice(chunk);
            } else {
                p[3] = 0x30 | c;
                p[4] = (pad - 1) as u8;
                if pad > 1 {
                    p[5] = 0;
                }
                p[188 - chunk.len()..].copy_from_slice(chunk);
            }
            stream.extend_from_slice(&p);
        }
    }

    fn test_split_pmt_section(video_pid: u16, sub_pid: u16, lang: [u8; 3]) -> Vec<u8> {
        // Build a valid PMT section > 210 bytes so it spans 2 TS packets (requiring continuation reassembly).
        let mut prog_desc = Vec::new();
        for _ in 0..8 {
            // Private/registration descriptor tag 0x05, len 20
            prog_desc.push(0x05);
            prog_desc.push(20);
            prog_desc.extend_from_slice(b"HDMV0123456789ABCDEF");
        }
        let info_len = prog_desc.len() as u16;
        let mut sec = vec![
            0x02,
            0xB0,
            0x00,
            0x00,
            0x01,
            0xC1,
            0x00,
            0x00,
            0xE0 | ((video_pid >> 8) as u8 & 0x1F),
            video_pid as u8,
            0xF0 | ((info_len >> 8) as u8 & 0x0F),
            info_len as u8,
        ];
        sec.extend_from_slice(&prog_desc);
        // MPEG-2 video stream
        sec.extend_from_slice(&[
            0x02,
            0xE0 | ((video_pid >> 8) as u8 & 0x1F),
            video_pid as u8,
            0xF0,
            0x00,
        ]);
        // HDMV PGS subtitle stream (0x90) with ISO 639 language descriptor
        sec.extend_from_slice(&[
            0x90,
            0xE0 | ((sub_pid >> 8) as u8 & 0x1F),
            sub_pid as u8,
            0xF0,
            0x06,
            0x0A,
            0x04,
            lang[0],
            lang[1],
            lang[2],
            0x00,
        ]);
        sec.extend_from_slice(&[0, 0, 0, 0]); // CRC placeholder
        let slen = (sec.len() - 3) as u16;
        sec[1] = 0xB0 | ((slen >> 8) as u8 & 0x0F);
        sec[2] = slen as u8;
        assert!(sec.len() > 200, "PMT section must span multiple TS packets");
        sec
    }

    #[test]
    fn transport_subtitles_discover_split_multi_packet_pmt_and_late_tables_past_8mib() {
        let dir =
            std::env::temp_dir().join(format!("mkv-ts-late-split-psi-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("late_split.ts");

        let mut stream = Vec::with_capacity(9 * 1024 * 1024);
        let mut cc = [0u8; 4096];

        // Emit > 8 MiB of leading null TS packets (PID 0x1FFF) so PAT & PMT appear past the old 8 MiB prefix cap.
        let mut null_pkt = [0xFFu8; 188];
        null_pkt[0] = 0x47;
        null_pkt[1] = 0x1F;
        null_pkt[2] = 0xFF;
        null_pkt[3] = 0x10;
        for _ in 0..46_000 {
            stream.extend_from_slice(&null_pkt);
        }
        assert!(stream.len() > 8 * 1024 * 1024);

        // Emit PAT split across two TS packets using a continuation packet + pointer_field.
        let pat_sec = [
            0x00, 0xB0, 13, 0x00, 0x01, 0xC1, 0x00, 0x00, 0x00, 0x01, 0xE1, 0x00, 0, 0, 0, 0,
        ];
        // Packet 1: PUSI=1, pointer=0, first 10 bytes of PAT
        let mut pat_p1 = vec![0x00];
        pat_p1.extend_from_slice(&pat_sec[..10]);
        test_emit_ts(&mut stream, &mut cc, 0, &pat_p1);
        // Packet 2: PUSI=1, pointer=6 (finishing the remaining 6 bytes of PAT, followed by a fresh PAT)
        let mut pat_p2 = vec![6u8];
        pat_p2.extend_from_slice(&pat_sec[10..]);
        pat_p2.extend_from_slice(&pat_sec);
        test_emit_ts(&mut stream, &mut cc, 0, &pat_p2);

        // Emit multi-packet split PMT (>200 bytes -> spans 2 TS packets with continuation packet).
        let pmt_sec = test_split_pmt_section(0x0101, 0x0102, *b"eng");
        let mut pmt_payload = vec![0u8];
        pmt_payload.extend_from_slice(&pmt_sec);
        test_emit_ts(&mut stream, &mut cc, 0x0100, &pmt_payload);

        // Emit video PES at origin PTS 90_000 (1000ms) and PGS Display Set at +2500ms.
        test_emit_ts(
            &mut stream,
            &mut cc,
            0x0101,
            &test_make_pes(0xE0, 90_000, &[0, 0, 1, 0xB3, 0, 0, 0, 0]),
        );
        let ds = test_pgs_ds(7);
        test_emit_ts(
            &mut stream,
            &mut cc,
            0x0102,
            &test_make_pes(0xBD, 90_000 + 2500 * 90, &ds),
        );
        std::fs::write(&path, &stream).unwrap();

        let subs = read_transport_subtitles(&path)
            .expect("split multi-packet PSI and late tables past 8 MiB must succeed");
        assert_eq!(subs.len(), 1);
        assert_eq!(subs[0].0.codec_id, "S_HDMV/PGS");
        assert_eq!(subs[0].0.language, *b"eng");
        assert_eq!(subs[0].1.len(), 1);
        assert_eq!(subs[0].1[0].pts_ms, 2500);
        assert_eq!(subs[0].1[0].data, ds);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn transport_subtitles_surface_errors_on_corrupt_pgs_and_pes() {
        let dir = std::env::temp_dir().join(format!("mkv-ts-corrupt-pgs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let write_ts_with_sub_pes = |name: &str, sub_pes: &[u8]| -> std::path::PathBuf {
            let p = dir.join(name);
            let mut stream = Vec::new();
            let mut cc = [0u8; 4096];
            test_emit_ts(
                &mut stream,
                &mut cc,
                0,
                &[0, 0, 0xB0, 13, 0, 1, 0xC1, 0, 0, 0, 1, 0xE1, 0, 0, 0, 0, 0],
            );
            let mut pmt = vec![0u8];
            pmt.extend_from_slice(&test_split_pmt_section(0x0101, 0x0102, *b"eng"));
            test_emit_ts(&mut stream, &mut cc, 0x0100, &pmt);
            test_emit_ts(
                &mut stream,
                &mut cc,
                0x0101,
                &test_make_pes(0xE0, 90_000, &[0, 0, 1, 0xB3, 0, 0, 0, 0]),
            );
            test_emit_ts(&mut stream, &mut cc, 0x0102, sub_pes);
            std::fs::write(&p, &stream).unwrap();
            p
        };

        // 1. Truncated PGS segment (declared length 40 bytes, only 4 bytes present)
        let trunc_pgs = test_make_pes(0xBD, 90_000, &[0x16, 0x00, 0x28, 0x00, 0x40, 0x00, 0x30]);
        let err1 = read_transport_subtitles(&write_ts_with_sub_pes("trunc_pgs.ts", &trunc_pgs))
            .expect_err("truncated PGS segment must surface error");
        assert!(err1.contains("Truncated PGS"), "{err1}");

        // 2. Invalid PGS segment type 0xFF
        let bad_seg = test_make_pes(0xBD, 90_000, &[0xFF, 0x00, 0x00]);
        let err2 = read_transport_subtitles(&write_ts_with_sub_pes("bad_seg.ts", &bad_seg))
            .expect_err("invalid PGS segment type must surface error");
        assert!(err2.contains("Invalid PGS"), "{err2}");

        // 3. Unclosed PGS Display Set (valid PCS without END 0x80)
        let pcs_only = test_make_pes(
            0xBD,
            90_000,
            &[
                0x16, 0x00, 0x0B, 0x00, 0x40, 0x00, 0x30, 0x10, 0x00, 0x01, 0x80, 0x00, 0x00, 0x00,
            ],
        );
        let err3 = read_transport_subtitles(&write_ts_with_sub_pes("unclosed_ds.ts", &pcs_only))
            .expect_err("unclosed PGS Display Set must surface error");
        assert!(err3.contains("Incomplete PGS"), "{err3}");

        // 4. Corrupt subtitle PES header
        let bad_pes = vec![0xDE, 0xAD, 0xBE, 0xEF, 0x00, 0x00, 0x80, 0x00, 0x00];
        let err4 = read_transport_subtitles(&write_ts_with_sub_pes("bad_pes.ts", &bad_pes))
            .expect_err("corrupt subtitle PES header must surface error");
        assert!(err4.contains("PES"), "{err4}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn streaming_mkv_indexer_reads_file_exceeding_budget_and_refuses_oversized_packet() {
        let dir =
            std::env::temp_dir().join(format!("disc-lib-mkv-stream-budget-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("stream_budget.mkv");

        // Write 12 video frames of 16 KiB each (~196 KiB total container, > 64 KiB budget).
        let track = MkvTrackSpec {
            track_number: 1,
            codec_id: "V_PRORES".to_owned(),
            codec_private: Vec::new(),
            language: *b"und",
            name: "Video".to_owned(),
            default_track: true,
            kind: MkvTrackKind::Video {
                width: 320,
                height: 180,
                default_duration_ns: 41_666_667,
                colour: Colour::default(),
                bits_per_channel: 10,
            },
        };
        let mut writer =
            MkvWriter::create(&path, "Streaming Budget Test", &[track]).expect("create mkv");
        for i in 0..12u64 {
            let mut payload = vec![(i as u8).wrapping_add(0x21); 16 * 1024];
            payload[0..4].copy_from_slice(&(i as u32).to_be_bytes());
            writer
                .write_block(1, i * 42, true, &payload)
                .expect("write video frame");
        }
        writer.finish(Some(12 * 42)).expect("finish mkv");
        let file_len = std::fs::metadata(&path).unwrap().len();
        assert!(
            file_len > 180 * 1024,
            "expected >180 KiB MKV, got {file_len}"
        );

        // Under a 64 KiB budget (smaller than total file!), streaming indexing + reading
        // frame 9 must succeed without loading the entire MKV file into memory.
        let index = index_mkv_video_streaming(&path, Some(64 * 1024))
            .expect("streaming index must fit in 64 KiB")
            .expect("video track present");
        assert_eq!(index.codec_id, "V_PRORES");
        assert_eq!(index.packets.len(), 12);

        let mut file = File::open(&path).unwrap();
        let pkt9 = read_mkv_video_packet_budgeted(&mut file, &index, 9, Some(64 * 1024))
            .expect("16 KiB packet must fit in 64 KiB budget");
        assert_eq!(pkt9.len(), 16 * 1024);
        assert_eq!(&pkt9[0..4], &9u32.to_be_bytes());

        // Under an 8 KiB budget (smaller than a single 16 KiB packet), reading must refuse
        // cleanly with a memory budget error BEFORE allocating the packet.
        let err = read_mkv_video_packet_budgeted(&mut file, &index, 9, Some(8 * 1024))
            .expect_err("16 KiB packet must be refused under 8 KiB budget");
        assert!(
            err.contains("memory budget"),
            "unexpected packet budget refusal: {err}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mkv_frame_rate_reports_high_rates_without_240_fps_clamp() {
        let _test_lock = crate::memory_budget::shared_budget_test_lock();
        let dir =
            std::env::temp_dir().join(format!("disc-lib-mkv-high-fps-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);

        // 1. Declared DefaultDuration above 240 fps (300, 480, 1000 fps) must not clamp to 240.
        for (label, default_duration_ns, expected_fps) in [
            ("300fps", 3_333_333u64, (300u32, 1u32)),
            ("480fps", 2_083_333u64, (480u32, 1u32)),
            ("1000fps", 1_000_000u64, (1000u32, 1u32)),
        ] {
            let path = dir.join(format!("declared_{label}.mkv"));
            let track = MkvTrackSpec {
                track_number: 1,
                codec_id: "V_PRORES".to_owned(),
                codec_private: Vec::new(),
                language: *b"und",
                name: "HighFPS".to_owned(),
                default_track: true,
                kind: MkvTrackKind::Video {
                    width: 64,
                    height: 32,
                    default_duration_ns,
                    colour: Colour::default(),
                    bits_per_channel: 10,
                },
            };
            let mut writer =
                MkvWriter::create(&path, "High FPS Declared", &[track]).expect("create mkv");
            for i in 0..4u64 {
                writer
                    .write_block(
                        1,
                        i * 2,
                        true,
                        &[0x00, 0x00, 0x00, 0x08, b'i', b'c', b'p', b'f'],
                    )
                    .expect("write frame");
            }
            writer.finish(Some(10)).expect("finish mkv");

            let streamed = index_mkv_video_streaming(&path, None)
                .expect("stream index")
                .expect("video track");
            assert_eq!(streamed.fps, expected_fps, "streaming {label}");

            let extracted = extract_mkv_video_any_within_budget(&path, 0)
                .expect("extract track")
                .expect("video track");
            assert_eq!(extracted.fps, expected_fps, "buffered {label}");
        }

        // 2. Timestamp-derived rate (default_duration_ns == 0) above 240 fps (500 fps = 2 ms/frame).
        let ts_path = dir.join("derived_500fps.mkv");
        let track = MkvTrackSpec {
            track_number: 1,
            codec_id: "V_PRORES".to_owned(),
            codec_private: Vec::new(),
            language: *b"und",
            name: "HighFPSDerived".to_owned(),
            default_track: true,
            kind: MkvTrackKind::Video {
                width: 64,
                height: 32,
                default_duration_ns: 0,
                colour: Colour::default(),
                bits_per_channel: 10,
            },
        };
        let mut writer = MkvWriter::create(&ts_path, "High FPS Timestamp Derived", &[track])
            .expect("create mkv");
        for i in 0..6u64 {
            writer
                .write_block(
                    1,
                    i * 2,
                    true,
                    &[0x00, 0x00, 0x00, 0x08, b'i', b'c', b'p', b'f'],
                )
                .expect("write frame");
        }
        writer.finish(Some(12)).expect("finish mkv");

        let streamed = index_mkv_video_streaming(&ts_path, None)
            .expect("stream index")
            .expect("video track");
        assert_eq!(
            streamed.fps,
            (500, 1),
            "streaming timestamp-derived 500 fps"
        );

        let extracted = extract_mkv_video_any_within_budget(&ts_path, 0)
            .expect("extract track")
            .expect("video track");
        assert_eq!(
            extracted.fps,
            (500, 1),
            "buffered timestamp-derived 500 fps"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn mkv_tracks_body_len(path: &Path) -> u64 {
        let mut file = File::open(path).expect("open mkv for Tracks size");
        let file_len = file.metadata().expect("stat mkv").len();
        let mut top_pos = 0u64;
        while top_pos < file_len {
            top_pos = skip_zero_padding_file(&mut file, top_pos, file_len).unwrap();
            let Some((top_id, after_id)) = read_vint_id_file(&mut file, top_pos, file_len).unwrap()
            else {
                break;
            };
            let Some((top_size, seg_start)) =
                read_vint_size_file(&mut file, after_id, file_len).unwrap()
            else {
                break;
            };
            let seg_limit = top_size
                .map(|sz| seg_start.saturating_add(sz).min(file_len))
                .unwrap_or(file_len);
            if top_id != 0x1853_8067 {
                top_pos = seg_limit;
                continue;
            }
            let mut pos = seg_start;
            while pos < seg_limit {
                pos = skip_zero_padding_file(&mut file, pos, seg_limit).unwrap();
                let Some((cid, c_after_id)) = read_vint_id_file(&mut file, pos, seg_limit).unwrap()
                else {
                    break;
                };
                let Some((c_size, body_start)) =
                    read_vint_size_file(&mut file, c_after_id, seg_limit).unwrap()
                else {
                    break;
                };
                let body_end = c_size
                    .map(|sz| body_start.saturating_add(sz).min(seg_limit))
                    .unwrap_or(seg_limit);
                if cid == 0x1654_AE6B {
                    return body_end - body_start;
                }
                pos = body_end;
            }
            top_pos = seg_limit;
        }
        panic!("Matroska file {} missing Tracks element", path.display());
    }

    fn mkv_ledger_entries(prefix: &str) -> Vec<(String, u64)> {
        let ledger = crate::memory_budget::shared_ledger()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        ledger
            .resident_modules()
            .into_iter()
            .filter(|m| m.name.starts_with(prefix))
            .map(|m| (m.name, m.system_bytes))
            .collect()
    }

    #[test]
    fn budgeted_mkv_indexer_accounts_large_codec_id_during_parse_and_while_resident() {
        use crate::memory_budget::{
            enter_local_config, shared_budget_test_lock, shared_status, BudgetConfig, BudgetLease,
            Ceiling, ResourceMode,
        };
        let _test_lock = shared_budget_test_lock();

        let dir = std::env::temp_dir().join(format!(
            "disc-lib-mkv-large-codec-id-{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);

        // 64 KiB valid CodecID so CodecID dominates the tiny 4-packet index.
        let large_codec_id = format!("V_CUSTOM/{}", "A".repeat(64 * 1024));
        let codec_id_len = large_codec_id.len() as u64;

        for (label, webm) in [("mkv", false), ("webm", true)] {
            let path = dir.join(format!("large_codec_id.{label}"));
            let track = MkvTrackSpec {
                track_number: 1,
                codec_id: large_codec_id.clone(),
                codec_private: Vec::new(),
                language: *b"und",
                name: "LargeCodecID".to_owned(),
                default_track: true,
                kind: MkvTrackKind::Video {
                    width: 16,
                    height: 16,
                    default_duration_ns: 40_000_000,
                    colour: Colour::default(),
                    bits_per_channel: 8,
                },
            };
            let mut writer = if webm {
                MkvWriter::create_webm(&path, "Large CodecID WebM", &[track]).expect("create webm")
            } else {
                MkvWriter::create(&path, "Large CodecID MKV", &[track]).expect("create mkv")
            };
            for i in 0..4u64 {
                writer
                    .write_block(1, i * 40, true, &[0x11, 0x22, 0x33, 0x44])
                    .expect("write video block");
            }
            writer.finish(Some(160)).expect("finish container");

            let tracks_len = mkv_tracks_body_len(&path);
            assert!(
                tracks_len > codec_id_len,
                "{label}: Tracks element ({tracks_len}) must contain the CodecID ({codec_id_len})"
            );

            // 1. Parse-time boundary: ceiling fits `mkv_reader:tracks` alone,
            //    but cannot fit `tracks + codec_id` while CodecID is copied
            //    beside the live Tracks buffer. Must refuse specifically at
            //    `mkv_reader:codec_id` and leave the ledger clean.
            let baseline = shared_status().resident_system;
            {
                let _tight = enter_local_config(BudgetConfig {
                    mode: ResourceMode::Standard,
                    ceiling: Ceiling::Bytes(baseline + tracks_len + codec_id_len / 2),
                    reserve: None,
                });
                let err = index_mkv_video_streaming_budgeted(&path, false)
                    .expect_err("ceiling fitting Tracks but not Tracks + CodecID must refuse");
                assert!(
                    err.contains("mkv_reader:codec_id"),
                    "{label}: refusal must name mkv_reader:codec_id: {err}"
                );
                assert!(
                    err.contains("resident memory"),
                    "{label}: refusal must be a scoped R16 memory-budget error: {err}"
                );
                assert!(
                    mkv_ledger_entries("mkv_reader:").is_empty(),
                    "{label}: refused parse must leave no mkv_reader reservations"
                );
            }

            // 2. Non-lease streaming indexer enforces the same Tracks + CodecID
            //    peak boundary too.
            {
                let err = index_mkv_video_streaming(&path, Some(tracks_len + codec_id_len / 2))
                    .expect_err("streaming indexer must refuse Tracks + CodecID above max_bytes");
                assert!(
                    err.contains("codec ID"),
                    "{label}: streaming refusal must name codec ID: {err}"
                );
                assert!(
                    err.contains("memory budget"),
                    "{label}: streaming refusal must name memory budget: {err}"
                );
            }

            // 3. Sufficient Standard ceiling succeeds, releases `mkv_reader:tracks`,
            //    and keeps `mkv_reader:codec_id` pinned in the ledger until the
            //    returned `BudgetedMkvVideoStreamIndex` drops.
            let baseline = shared_status().resident_system;
            {
                let _fit = enter_local_config(BudgetConfig {
                    mode: ResourceMode::Standard,
                    ceiling: Ceiling::Bytes(baseline + tracks_len + codec_id_len + 16_384),
                    reserve: None,
                });
                let held = index_mkv_video_streaming_budgeted(&path, false)
                    .expect("ceiling fitting Tracks + CodecID + packets must succeed")
                    .expect("video track present");
                assert_eq!(held.track().codec_id, large_codec_id);
                assert_eq!(held.track().packets.len(), 4);

                assert!(
                    mkv_ledger_entries("mkv_reader:tracks").is_empty(),
                    "{label}: temporary Tracks buffer must drop before return"
                );
                let cid_entries = mkv_ledger_entries("mkv_reader:codec_id");
                assert_eq!(
                    cid_entries.len(),
                    1,
                    "{label}: returned index must retain a live mkv_reader:codec_id lease: {cid_entries:?}"
                );
                let cid_reserved = cid_entries[0].1;
                assert_eq!(
                    cid_reserved,
                    held.track().codec_id.capacity() as u64,
                    "{label}: codec_id lease must match live String capacity"
                );
                assert!(
                    held.reserved_bytes() >= cid_reserved,
                    "{label}: reserved_bytes() must include retained codec_id lease"
                );
                let total_mkv_ledger: u64 = mkv_ledger_entries("mkv_reader:")
                    .into_iter()
                    .map(|(_, b)| b)
                    .sum();
                assert_eq!(
                    total_mkv_ledger,
                    held.reserved_bytes(),
                    "{label}: ledger mkv_reader total must match held.reserved_bytes()"
                );

                // Concurrent allocation cannot double-spend the live codec_id bytes.
                let live_total = shared_status().resident_system;
                let _tight_live = enter_local_config(BudgetConfig {
                    mode: ResourceMode::Standard,
                    ceiling: Ceiling::Bytes(live_total + codec_id_len / 2),
                    reserve: None,
                });
                assert!(
                    BudgetLease::reserve("test:codec_id_concurrent", codec_id_len, false).is_err(),
                    "{label}: concurrent reservation must be blocked while codec_id is live"
                );

                drop(held);
                assert!(
                    mkv_ledger_entries("mkv_reader:").is_empty(),
                    "{label}: dropping index must release codec_id and packet leases"
                );
                let recovered =
                    BudgetLease::reserve("test:codec_id_concurrent", codec_id_len, false)
                        .expect("headroom must recover immediately once index drops");
                drop(recovered);
            }

            // 4. Performance mode honors the same CodecID boundary; YOLO lifts it.
            let baseline = shared_status().resident_system;
            {
                let _perf = enter_local_config(BudgetConfig {
                    mode: ResourceMode::Performance,
                    ceiling: Ceiling::Bytes(baseline + tracks_len + codec_id_len / 2),
                    reserve: None,
                });
                let err = index_mkv_video_streaming_budgeted(&path, false)
                    .expect_err("Performance mode must refuse Tracks + CodecID over ceiling");
                assert!(err.contains("mkv_reader:codec_id"), "{label}: {err}");
                assert!(mkv_ledger_entries("mkv_reader:").is_empty());
            }
            {
                let _yolo = enter_local_config(BudgetConfig {
                    mode: ResourceMode::Yolo,
                    ceiling: Ceiling::Bytes(128),
                    reserve: None,
                });
                let held = index_mkv_video_streaming_budgeted(&path, true)
                    .expect("YOLO mode must lift the CodecID ceiling")
                    .expect("video track present");
                assert_eq!(held.track().codec_id, large_codec_id);
                assert_eq!(held.reserved_bytes(), 0);
                drop(held);
            }
        }

        // 5. Lossy UTF-8 decoding with trailing NUL trimming preserves semantics
        //    and accounts for expanded replacement-character bytes.
        let baseline = shared_status().resident_system;
        {
            let _std = enter_local_config(BudgetConfig {
                mode: ResourceMode::Standard,
                ceiling: Ceiling::Bytes(baseline + 16_384),
                reserve: None,
            });
            let mut accounted =
                crate::memory_budget::AccountedVec::<u8>::new("mkv_reader:codec_id", false);
            let raw = [b'V', b'_', 0xFF, b'X', 0, 0];
            copy_lossy_utf8_into_accounted(&raw, &mut accounted, "Matroska codec ID")
                .expect("lossy copy");
            let (vec, lease) = accounted.into_parts();
            let decoded = String::from_utf8(vec).expect("valid utf-8");
            assert_eq!(decoded, "V_\u{FFFD}X");
            assert_eq!(lease.reserved_bytes(), decoded.capacity() as u64);
            drop(decoded);
            drop(lease);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
