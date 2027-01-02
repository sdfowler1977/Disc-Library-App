//! In-house legacy container and tape intake adapters for Premiere ingest.
//!
//! Connects Disc Library's existing pure-Rust legacy demuxers and decoders
//! (RIFF AVI, IEC 61834 DV25, Flash Video FLV, MPEG-2/1 Program Stream / VOB,
//! DVD IFO, MPEG-TS / M2TS, bare MPEG-1/2 elementary video, and `DISCTAPE1`
//! tape captures, plus header analysis for Bink/Smacker/ASF) to the ingest
//! `analyze`, `plan`, `render`, `proxy`, and `split` paths while keeping
//! QuickTime/MP4 and Matroska untouched.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::disc_mastering::aac_dec::DecodedMp4VideoFrame;
use crate::disc_mastering::mp3_dec;
use crate::media_pipeline::{
    aac_lc::{self, AacLcStreamDecoder},
    ac3::{self, Ac3StreamDecoder},
    dv,
    h264::{self, AnnexBH264StreamDecoder, BaselineH264Decoder},
    legacy::Legacy,
    mp2::{self, Mp2Decoder},
    mp4::{self, PcmDepth},
    mpeg2::{self, Mpeg2Reader},
    prores,
    ps::{EsKind, PsDemuxer},
    source::{detect, probe as probe_media, SourceKind},
    transport::{Codec as TsCodec, TsDemuxer},
};

use super::cfr::{AudioTrackInfo, FrameRate, SourceTiming};
use super::dnxhr;
use super::stems::{AudioChunkStream, AudioTrackMeta, STREAM_BLOCK_FRAMES};
use super::R;

const TAPE_CONTAINER_MAGIC: [u8; 9] = *b"DISCTAPE1";
const TAPE_CONTAINER_VERSION: u32 = 1;

/// Unified source container classification for ingest operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IngestSourceKind {
    Mp4,
    Matroska,
    TapeCapture,
    DvdIfo,
    ProgramStream,
    TransportStream,
    Mpeg2Elementary,
    Avi,
    Dv,
    Flv,
    ProbeOnly(&'static str),
}

fn read_head(path: &Path, count: usize) -> R<Vec<u8>> {
    let mut file = File::open(path)
        .map_err(|e| format!("premiere_ingest: cannot open {}: {e}", path.display()))?;
    let mut buf = vec![0u8; count];
    let mut filled = 0usize;
    while filled < count {
        match file.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("premiere_ingest: cannot read {}: {e}", path.display())),
        }
    }
    buf.truncate(filled);
    Ok(buf)
}

fn is_dvd_ifo(head: &[u8]) -> bool {
    head.len() >= 12 && (&head[..12] == b"DVDVIDEO-VTS" || &head[..12] == b"DVDVIDEO-VMG")
}

/// Detect standard or legacy container family from a file's own bytes.
pub(crate) fn detect_ingest_kind(path: &Path) -> R<IngestSourceKind> {
    let head = read_head(path, 576)?;
    if head.starts_with(&TAPE_CONTAINER_MAGIC) {
        return Ok(IngestSourceKind::TapeCapture);
    }
    if is_dvd_ifo(&head) {
        return Ok(IngestSourceKind::DvdIfo);
    }
    match detect(path)? {
        SourceKind::Mp4 => Ok(IngestSourceKind::Mp4),
        SourceKind::Matroska => Ok(IngestSourceKind::Matroska),
        SourceKind::ProgramStream => Ok(IngestSourceKind::ProgramStream),
        SourceKind::TransportStream => Ok(IngestSourceKind::TransportStream),
        SourceKind::Mpeg2Elementary => Ok(IngestSourceKind::Mpeg2Elementary),
        SourceKind::Avi => Ok(IngestSourceKind::Avi),
        SourceKind::Asf => Ok(IngestSourceKind::ProbeOnly("asf")),
        SourceKind::Ac3Elementary => Err(format!(
            "premiere_ingest: {} holds no picture track (bare AC-3 audio stream)",
            path.display()
        )),
        SourceKind::Wav => Err(format!(
            "premiere_ingest: {} holds no picture track (WAV audio file)",
            path.display()
        )),
        SourceKind::Legacy(Legacy::Dv) => Ok(IngestSourceKind::Dv),
        SourceKind::Legacy(Legacy::Flv) => Ok(IngestSourceKind::Flv),
        SourceKind::Legacy(Legacy::Bink1 | Legacy::Bink2) => Ok(IngestSourceKind::ProbeOnly("bink")),
        SourceKind::Legacy(Legacy::Smacker) => Ok(IngestSourceKind::ProbeOnly("smacker")),
    }
}

// ---------------------------------------------------------------------------
// Indexed legacy source descriptors
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub(crate) enum LegacyIndex {
    Avi(AviIndex),
    Dv(DvIndex),
    Flv(FlvIndex),
    ProgramStream(PsIndex),
    TransportStream(TsIndex),
    Mpeg2Es(Mpeg2EsIndex),
    TapeCapture(TapeIndex),
}

impl LegacyIndex {
    pub fn open(path: &Path, kind: IngestSourceKind) -> R<Self> {
        match kind {
            IngestSourceKind::Avi => Ok(Self::Avi(AviIndex::open(path)?)),
            IngestSourceKind::Dv => Ok(Self::Dv(DvIndex::open(path)?)),
            IngestSourceKind::Flv => Ok(Self::Flv(FlvIndex::open(path)?)),
            IngestSourceKind::ProgramStream => {
                Ok(Self::ProgramStream(PsIndex::open_vobs(&[path.to_path_buf()], "mpeg-ps", &[])?))
            }
            IngestSourceKind::DvdIfo => Ok(Self::ProgramStream(PsIndex::open_ifo(path)?)),
            IngestSourceKind::TransportStream => Ok(Self::TransportStream(TsIndex::open(path)?)),
            IngestSourceKind::Mpeg2Elementary => Ok(Self::Mpeg2Es(Mpeg2EsIndex::open(path)?)),
            IngestSourceKind::TapeCapture => Ok(Self::TapeCapture(TapeIndex::open(path)?)),
            IngestSourceKind::ProbeOnly(name) => Err(format!(
                "premiere_ingest: {name} source {} has no built-in picture decoder",
                path.display()
            )),
            IngestSourceKind::Mp4 | IngestSourceKind::Matroska => {
                Err("premiere_ingest: internal dispatch error for MP4/Matroska".to_owned())
            }
        }
    }

    pub fn timing(&self) -> SourceTiming {
        match self {
            Self::Avi(i) => i.timing.clone(),
            Self::Dv(i) => i.timing.clone(),
            Self::Flv(i) => i.timing.clone(),
            Self::ProgramStream(i) => i.timing.clone(),
            Self::TransportStream(i) => i.timing.clone(),
            Self::Mpeg2Es(i) => i.timing.clone(),
            Self::TapeCapture(i) => i.timing.clone(),
        }
    }

    pub fn audio_track_count(&self) -> usize {
        match self {
            Self::Avi(i) => i.audio_streams.len(),
            Self::Dv(i) => i.audio_tracks,
            Self::Flv(i) => i.audio_tracks.len(),
            Self::ProgramStream(i) => i.audio_tracks.len(),
            Self::TransportStream(i) => i.audio_tracks.len(),
            Self::Mpeg2Es(_) => 0,
            Self::TapeCapture(i) => usize::from(i.audio_channels > 0 && i.sound_frames > 0),
        }
    }
}

/// Analyze timing for any legacy intake container (including probe-only containers).
pub(crate) fn analyze_legacy(path: &Path, kind: IngestSourceKind) -> R<SourceTiming> {
    if let IngestSourceKind::ProbeOnly(container_name) = kind {
        return analyze_probe_only(path, container_name);
    }
    let index = LegacyIndex::open(path, kind)?;
    Ok(index.timing())
}

fn analyze_probe_only(path: &Path, container_name: &str) -> R<SourceTiming> {
    let info = probe_media(path)?;
    if info.size.0 == 0 || info.size.1 == 0 {
        return Err(format!(
            "premiere_ingest: {} ({container_name}) holds no readable picture geometry",
            path.display()
        ));
    }
    let rate = FrameRate::new(info.fps.0.max(1), info.fps.1.max(1));
    let est_frames = ((u128::from(info.ticks) * u128::from(rate.num) + 5_000_000 * u128::from(rate.den))
        / (10_000_000 * u128::from(rate.den)))
        .max(1) as usize;
    Ok(constant_rate_timing(
        container_name,
        info.size.0,
        info.size.1,
        est_frames,
        rate,
        0,
        1_000,
        Vec::new(),
    ))
}

#[allow(clippy::too_many_arguments)]
fn constant_rate_timing(
    container: &str,
    width: u32,
    height: u32,
    frames: usize,
    rate: FrameRate,
    start_delay_ticks: u64,
    start_delay_timescale: u32,
    audio_tracks: Vec<AudioTrackInfo>,
) -> SourceTiming {
    let timescale = rate.num.max(1);
    let delta = u64::from(rate.den.max(1));
    let tick_pts: Vec<u64> = (0..frames).map(|i| i as u64 * delta).collect();
    let tick_durations = vec![delta; frames];
    let frame_ms = rate.frame_duration_ms();
    let total_ticks = frames as u128 * u128::from(delta);
    let duration_ms =
        ((total_ticks * 1_000 + u128::from(timescale / 2)) / u128::from(timescale)).max(1) as u64;
    let start_delay_ms = if start_delay_timescale > 0 {
        ((u128::from(start_delay_ticks) * 1_000 + u128::from(start_delay_timescale / 2))
            / u128::from(start_delay_timescale)) as u64
    } else {
        0
    };
    SourceTiming {
        container: container.to_owned(),
        width,
        height,
        frames,
        variable_frame_rate: false,
        nominal_rate: rate,
        average_rate: rate,
        frame_duration_ms: frame_ms,
        distinct_frame_durations: usize::from(frames > 0),
        shortest_frame_ms: if frames > 0 { frame_ms } else { 0 },
        longest_frame_ms: if frames > 0 { frame_ms } else { 0 },
        duration_ms,
        start_delay_ticks,
        start_delay_timescale: start_delay_timescale.max(1),
        start_delay_ms,
        audio_tracks,
        tick_timescale: timescale,
        tick_pts,
        tick_durations,
    }
}

// ---------------------------------------------------------------------------
// 1. RIFF AVI (file-backed chunk index + streaming video/audio)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub(crate) struct AviChunkSpan {
    offset: u64,
    size: u32,
}

#[derive(Debug, Clone)]
pub(crate) struct AviAudioStreamInfo {
    stream_index: usize,
    format_tag: u16,
    channels: u16,
    sample_rate: u32,
    bits_per_sample: u16,
    chunks: Vec<AviChunkSpan>,
}

#[derive(Debug, Clone)]
pub(crate) struct AviIndex {
    width: u32,
    height: u32,
    top_down: bool,
    bit_count: u16,
    bitfields: Option<[u32; 3]>,
    video_fourcc: String,
    video_chunks: Vec<AviChunkSpan>,
    audio_streams: Vec<AviAudioStreamInfo>,
    timing: SourceTiming,
}

fn le16(b: &[u8], at: usize) -> u16 {
    b.get(at..at + 2)
        .map(|s| u16::from_le_bytes([s[0], s[1]]))
        .unwrap_or(0)
}

fn le32(b: &[u8], at: usize) -> u32 {
    b.get(at..at + 4)
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        .unwrap_or(0)
}

fn extract_dib_mask(word: u32, mask: u32) -> u8 {
    if mask == 0 {
        return 0;
    }
    let shift = mask.trailing_zeros();
    let bits = (mask >> shift).count_ones();
    if bits == 0 || bits >= 32 {
        return 0;
    }
    let max_val = (1u32 << bits) - 1;
    let raw = (word & mask) >> shift;
    ((u64::from(raw) * 255 + u64::from(max_val) / 2) / u64::from(max_val)) as u8
}

fn read_exact_at(file: &mut File, offset: u64, len: usize) -> R<Vec<u8>> {
    file.seek(SeekFrom::Start(offset))
        .map_err(|e| format!("premiere_ingest: seek error at {offset}: {e}"))?;
    let mut buf = vec![0u8; len];
    file.read_exact(&mut buf)
        .map_err(|e| format!("premiere_ingest: read error at {offset}: {e}"))?;
    Ok(buf)
}

impl AviIndex {
    fn open(path: &Path) -> R<Self> {
        let mut file = File::open(path)
            .map_err(|e| format!("premiere_ingest: cannot open AVI {}: {e}", path.display()))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("premiere_ingest: cannot stat AVI {}: {e}", path.display()))?
            .len();
        if file_len < 12 {
            return Err(format!("premiere_ingest: {} is too short to be an AVI", path.display()));
        }
        let hdr = read_exact_at(&mut file, 0, 12)?;
        if &hdr[0..4] != b"RIFF" || &hdr[8..12] != b"AVI " {
            return Err(format!("premiere_ingest: {} is not a RIFF AVI file", path.display()));
        }
        let riff_size = u64::from(le32(&hdr, 4));
        let riff_end = (8 + riff_size).min(file_len);

        let mut width = 0u32;
        let mut height = 0u32;
        let mut video_top_down = false;
        let mut video_bit_count = 0u16;
        let mut video_bitfields: Option<[u32; 3]> = None;
        let mut fps_num = 25u32;
        let mut fps_den = 1u32;
        let mut video_stream_idx: Option<usize> = None;
        let mut video_fourcc = String::new();
        let mut audio_streams: Vec<AviAudioStreamInfo> = Vec::new();
        let mut video_chunks: Vec<AviChunkSpan> = Vec::new();
        let mut audio_chunks_by_stream: BTreeMap<usize, Vec<AviChunkSpan>> = BTreeMap::new();
        let mut stream_counter = 0usize;

        let mut pos = 12u64;
        while pos + 8 <= riff_end {
            let ch = read_exact_at(&mut file, pos, 8)?;
            let id = [ch[0], ch[1], ch[2], ch[3]];
            let size = u64::from(le32(&ch, 4));
            let data_start = pos + 8;
            let data_end = data_start.saturating_add(size).min(riff_end);

            if &id == b"LIST" && data_start + 4 <= data_end {
                let list_type = read_exact_at(&mut file, data_start, 4)?;
                if &list_type == b"hdrl" {
                    let mut hpos = data_start + 4;
                    while hpos + 8 <= data_end {
                        let sub = read_exact_at(&mut file, hpos, 8)?;
                        let sid = [sub[0], sub[1], sub[2], sub[3]];
                        let ssize = u64::from(le32(&sub, 4));
                        let sstart = hpos + 8;
                        let send = sstart.saturating_add(ssize).min(data_end);
                        if &sid == b"avih" && ssize >= 40 {
                            let avih = read_exact_at(&mut file, sstart, 40)?;
                            let us_per_frame = le32(&avih, 0);
                            if us_per_frame > 0 {
                                fps_num = 1_000_000;
                                fps_den = us_per_frame;
                            }
                            let w = le32(&avih, 32);
                            let h = le32(&avih, 36);
                            if w > 0 && h > 0 {
                                width = w;
                                height = h;
                            }
                        } else if &sid == b"LIST" && sstart + 4 <= send {
                            let ltype = read_exact_at(&mut file, sstart, 4)?;
                            if &ltype == b"strl" {
                                let this_stream = stream_counter;
                                stream_counter += 1;
                                let mut kind = [0u8; 4];
                                let mut handler = [0u8; 4];
                                let mut spos = sstart + 4;
                                while spos + 8 <= send {
                                    let st = read_exact_at(&mut file, spos, 8)?;
                                    let stid = [st[0], st[1], st[2], st[3]];
                                    let stsize = u64::from(le32(&st, 4));
                                    let ststart = spos + 8;
                                    let stend = ststart.saturating_add(stsize).min(send);
                                    if &stid == b"strh" && stsize >= 32 {
                                        let strh = read_exact_at(&mut file, ststart, 32)?;
                                        kind.copy_from_slice(&strh[0..4]);
                                        handler.copy_from_slice(&strh[4..8]);
                                        let scale = le32(&strh, 20);
                                        let rate = le32(&strh, 24);
                                        if &kind == b"vids" && video_stream_idx.is_none() {
                                            video_stream_idx = Some(this_stream);
                                            if scale > 0 && rate > 0 {
                                                fps_num = rate;
                                                fps_den = scale;
                                            }
                                            let hstr = String::from_utf8_lossy(&handler)
                                                .trim_end_matches('\0')
                                                .to_owned();
                                            if !hstr.trim().is_empty() {
                                                video_fourcc = hstr;
                                            }
                                        }
                                    } else if &stid == b"strf" {
                                        if &kind == b"vids" && stsize >= 40 {
                                            let bmi_len = (stsize as usize).min(52);
                                            let bmi = read_exact_at(&mut file, ststart, bmi_len)?;
                                            let bw = le32(&bmi, 4);
                                            let signed_bh = le32(&bmi, 8) as i32;
                                            let bh = signed_bh.unsigned_abs();
                                            if bw > 0 && bh > 0 {
                                                width = bw;
                                                height = bh;
                                                video_top_down = signed_bh < 0;
                                            }
                                            let bc = le16(&bmi, 14);
                                            if bc > 0 {
                                                video_bit_count = bc;
                                            }
                                            let comp_u32 = le32(&bmi, 16);
                                            if comp_u32 == 0 {
                                                if video_fourcc.trim().is_empty() {
                                                    video_fourcc = "DIB ".to_owned();
                                                }
                                            } else if comp_u32 == 3 {
                                                video_fourcc = "DIB ".to_owned();
                                                if bmi.len() >= 52 {
                                                    video_bitfields = Some([
                                                        le32(&bmi, 40),
                                                        le32(&bmi, 44),
                                                        le32(&bmi, 48),
                                                    ]);
                                                }
                                            } else {
                                                let comp = &bmi[16..20];
                                                let cstr = String::from_utf8_lossy(comp)
                                                    .trim_end_matches('\0')
                                                    .to_owned();
                                                if !cstr.is_empty() {
                                                    video_fourcc = cstr;
                                                }
                                            }
                                        } else if &kind == b"auds" && stsize >= 16 {
                                            let wf = read_exact_at(&mut file, ststart, 16)?;
                                            let tag = le16(&wf, 0);
                                            let ch = le16(&wf, 2).max(1);
                                            let sr = le32(&wf, 4).max(1);
                                            let bps = le16(&wf, 14);
                                            audio_streams.push(AviAudioStreamInfo {
                                                stream_index: this_stream,
                                                format_tag: tag,
                                                channels: ch,
                                                sample_rate: sr,
                                                bits_per_sample: bps,
                                                chunks: Vec::new(),
                                            });
                                        }
                                    }
                                    spos = stend + (stsize & 1);
                                }
                            }
                        }
                        hpos = send + (ssize & 1);
                    }
                } else if &list_type == b"movi" {
                    scan_avi_movi(
                        &mut file,
                        data_start + 4,
                        data_end,
                        video_stream_idx,
                        &mut video_chunks,
                        &mut audio_chunks_by_stream,
                    )?;
                }
            }
            pos = data_end + (size & 1);
        }

        if video_chunks.is_empty() {
            return Err(format!(
                "premiere_ingest: AVI {} holds no video frames",
                path.display()
            ));
        }

        // If width/height were absent from headers, probe the first DV frame.
        if (width == 0 || height == 0) && video_chunks[0].size >= 320 {
            let first = read_exact_at(&mut file, video_chunks[0].offset, 320)?;
            if let Ok(info) = dv::probe_iec_dv(&first) {
                width = info.width;
                height = info.height;
                fps_num = info.fps.0;
                fps_den = info.fps.1;
            }
        }
        if width == 0 || height == 0 {
            return Err(format!(
                "premiere_ingest: AVI {} has no readable picture geometry",
                path.display()
            ));
        }

        let mut audio_info = Vec::new();
        for (idx, stream) in audio_streams.iter_mut().enumerate() {
            stream.chunks = audio_chunks_by_stream
                .remove(&stream.stream_index)
                .unwrap_or_default();
            if stream.chunks.is_empty() {
                continue;
            }
            let codec = match stream.format_tag {
                0x0001 | 0x0003 => "pcm",
                0x0050 => "mp2",
                0x0055 => "mp3",
                0x2000 => "ac-3",
                0x00FF | 0x1610 | 0x706D => "aac",
                _ => "unknown",
            };
            audio_info.push(AudioTrackInfo {
                name: format!("Audio {}", idx + 1),
                language: "und".to_owned(),
                codec: codec.to_owned(),
                sample_rate: stream.sample_rate,
                channels: stream.channels,
                start_delay_ticks: 0,
                start_delay_timescale: 1_000,
                start_delay_ms: 0,
            });
        }
        audio_streams.retain(|s| !s.chunks.is_empty());

        let rate = FrameRate::new(fps_num, fps_den);
        let timing = constant_rate_timing(
            "avi",
            width,
            height,
            video_chunks.len(),
            rate,
            0,
            1_000,
            audio_info,
        );

        Ok(Self {
            width,
            height,
            top_down: video_top_down,
            bit_count: video_bit_count,
            bitfields: video_bitfields,
            video_fourcc,
            video_chunks,
            audio_streams,
            timing,
        })
    }
}

fn parse_avi_stream_id(id: &[u8; 4]) -> Option<(usize, [u8; 2])> {
    if !id[0].is_ascii_digit() || !id[1].is_ascii_digit() {
        return None;
    }
    let idx = usize::from(id[0] - b'0') * 10 + usize::from(id[1] - b'0');
    Some((idx, [id[2], id[3]]))
}

fn scan_avi_movi(
    file: &mut File,
    start: u64,
    end: u64,
    video_stream_idx: Option<usize>,
    video_chunks: &mut Vec<AviChunkSpan>,
    audio_chunks: &mut BTreeMap<usize, Vec<AviChunkSpan>>,
) -> R<()> {
    let mut pos = start;
    while pos + 8 <= end {
        let ch = read_exact_at(file, pos, 8)?;
        let id = [ch[0], ch[1], ch[2], ch[3]];
        let size = u64::from(le32(&ch, 4));
        let data_start = pos + 8;
        let data_end = data_start.saturating_add(size).min(end);
        if &id == b"LIST" && data_start + 4 <= data_end {
            let ltype = read_exact_at(file, data_start, 4)?;
            if &ltype == b"rec " {
                scan_avi_movi(
                    file,
                    data_start + 4,
                    data_end,
                    video_stream_idx,
                    video_chunks,
                    audio_chunks,
                )?;
            }
        } else if let Some((sidx, kind)) = parse_avi_stream_id(&id) {
            if size > 0 {
                if let Ok(size32) = u32::try_from(size) {
                    if (&kind == b"dc" || &kind == b"db")
                        && video_stream_idx.map_or(true, |v| v == sidx)
                    {
                        video_chunks.push(AviChunkSpan {
                            offset: data_start,
                            size: size32,
                        });
                    } else if &kind == b"wb" {
                        audio_chunks.entry(sidx).or_default().push(AviChunkSpan {
                            offset: data_start,
                            size: size32,
                        });
                    }
                }
            }
        }
        pos = data_end + (size & 1);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 2. Raw IEC 61834 DV25 tape stream (streaming frame-by-frame)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub(crate) struct DvIndex {
    pal: bool,
    frame_bytes: usize,
    frame_count: usize,
    audio_sample_rate: u32,
    audio_tracks: usize,
    timing: SourceTiming,
}

impl DvIndex {
    fn open(path: &Path) -> R<Self> {
        let file_len = std::fs::metadata(path)
            .map_err(|e| format!("premiere_ingest: cannot stat DV {}: {e}", path.display()))?
            .len();
        let probe_len = (file_len as usize).min(12 * dv::DV_SEQ_BYTES);
        let head = read_head(path, probe_len)?;
        let info = dv::probe_iec_dv(&head)?;
        let frame_count = (file_len as usize) / info.frame_bytes;
        if frame_count == 0 {
            return Err(format!(
                "premiere_ingest: DV {} holds less than one complete frame",
                path.display()
            ));
        }
        let rate = FrameRate::new(info.fps.0, info.fps.1);
        let sr = info.audio_sample_rate.unwrap_or(48_000);
        let mut audio_info = Vec::new();
        for idx in 0..info.audio_tracks {
            audio_info.push(AudioTrackInfo {
                name: format!("DV Audio {}", idx + 1),
                language: "und".to_owned(),
                codec: "pcm".to_owned(),
                sample_rate: sr,
                channels: info.audio_channels.unwrap_or(2),
                start_delay_ticks: 0,
                start_delay_timescale: 1_000,
                start_delay_ms: 0,
            });
        }
        let timing = constant_rate_timing(
            "dv",
            info.width,
            info.height,
            frame_count,
            rate,
            0,
            1_000,
            audio_info,
        );
        Ok(Self {
            pal: info.pal,
            frame_bytes: info.frame_bytes,
            frame_count,
            audio_sample_rate: sr,
            audio_tracks: info.audio_tracks,
            timing,
        })
    }
}

// ---------------------------------------------------------------------------
// 3. Flash Video FLV (file-backed tag index, H.264/AVC + AAC/MP3/PCM)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct FlvVideoTag {
    offset: u64,
    size: u32,
    pts_ms: u64,
}

#[derive(Debug, Clone, Copy)]
struct FlvAudioTag {
    offset: u64,
    size: u32,
    pts_ms: u64,
}

#[derive(Debug, Clone)]
struct FlvAudioIndex {
    name: String,
    language: String,
    sound_format: u8,
    sample_rate: u32,
    channels: u16,
    bits_per_sample: u16,
    aac_config: Vec<u8>,
    first_pts_ms: u64,
    tags: Vec<FlvAudioTag>,
}

#[derive(Debug, Clone)]
pub(crate) struct FlvIndex {
    avcc_record: Vec<u8>,
    video_tags: Vec<FlvVideoTag>,
    audio_tracks: Vec<FlvAudioIndex>,
    timing: SourceTiming,
}

impl FlvIndex {
    fn open(path: &Path) -> R<Self> {
        let mut file = File::open(path)
            .map_err(|e| format!("premiere_ingest: cannot open FLV {}: {e}", path.display()))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("premiere_ingest: cannot stat FLV {}: {e}", path.display()))?
            .len();
        if file_len < 13 {
            return Err(format!("premiere_ingest: {} is too short to be an FLV", path.display()));
        }
        let hdr = read_exact_at(&mut file, 0, 9)?;
        if &hdr[0..3] != b"FLV" {
            return Err(format!("premiere_ingest: {} is not an FLV file", path.display()));
        }
        let data_offset = u64::from(u32::from_be_bytes([hdr[5], hdr[6], hdr[7], hdr[8]])).max(9);
        let mut pos = data_offset + 4; // skip PreviousTagSize0

        let mut video_codec_id = 0u8;
        let mut avcc_record = Vec::new();
        let mut video_tags = Vec::new();
        let mut audio_format = None;
        let mut audio_sr = 48_000u32;
        let mut audio_ch = 2u16;
        let mut audio_bps = 16u16;
        let mut aac_config = Vec::new();
        let mut audio_tags = Vec::new();
        let mut enhanced_tracks: std::collections::BTreeMap<u8, FlvAudioIndex> =
            std::collections::BTreeMap::new();
        let mut track_meta: std::collections::BTreeMap<
            u8,
            crate::media_pipeline::flv_audio::FlvAudioTrackMeta,
        > = std::collections::BTreeMap::new();

        while pos + 11 <= file_len {
            let th = read_exact_at(&mut file, pos, 11)?;
            let tag_type = th[0] & 0x1F;
            let data_size = (u64::from(th[1]) << 16) | (u64::from(th[2]) << 8) | u64::from(th[3]);
            let dts_ms = (u64::from(th[7]) << 24)
                | (u64::from(th[4]) << 16)
                | (u64::from(th[5]) << 8)
                | u64::from(th[6]);
            let body_start = pos + 11;
            let body_end = body_start.saturating_add(data_size);
            if body_end > file_len {
                break;
            }
            if tag_type == 9 && data_size >= 1 {
                let head_len = (data_size as usize).min(5);
                let vh = read_exact_at(&mut file, body_start, head_len)?;
                let codec_id = vh[0] & 0x0F;
                if video_codec_id == 0 {
                    video_codec_id = codec_id;
                }
                if codec_id == 7 && data_size >= 5 {
                    let avc_pkt_type = vh[1];
                    let cts_raw = (i32::from(vh[2]) << 16) | (i32::from(vh[3]) << 8) | i32::from(vh[4]);
                    let cts_signed = if cts_raw & 0x80_0000 != 0 {
                        cts_raw | !0xFF_FFFF
                    } else {
                        cts_raw
                    };
                    if avc_pkt_type == 0 {
                        avcc_record = read_exact_at(&mut file, body_start + 5, (data_size - 5) as usize)?;
                    } else if avc_pkt_type == 1 && data_size > 5 {
                        let pts_ms = (i128::from(dts_ms) + i128::from(cts_signed)).max(0) as u64;
                        if let Ok(sz) = u32::try_from(data_size - 5) {
                            video_tags.push(FlvVideoTag {
                                offset: body_start + 5,
                                size: sz,
                                pts_ms,
                            });
                        }
                    }
                }
            } else if tag_type == 18 && data_size >= 1 {
                if let Ok(sz) = usize::try_from(data_size) {
                    if let Ok(script) = read_exact_at(&mut file, body_start, sz) {
                        for (tid, meta) in
                            crate::media_pipeline::flv_audio::parse_on_metadata_audio_track_map(
                                &script,
                            )
                        {
                            track_meta.insert(tid, meta);
                        }
                    }
                }
            } else if tag_type == 8 && data_size >= 1 {
                let head_len = (data_size as usize).min(2);
                let ah = read_exact_at(&mut file, body_start, head_len)?;
                let fmt = (ah[0] >> 4) & 0x0F;
                if fmt == crate::media_pipeline::flv_audio::SOUND_FORMAT_EX_HEADER {
                    let tag_len = usize::try_from(data_size)
                        .map_err(|_| "premiere_ingest: FLV audio tag size overflow")?;
                    let body = read_exact_at(&mut file, body_start, tag_len)?;
                    let segments = match crate::media_pipeline::flv_audio::parse_enhanced_audio_tag_scoped(
                        &body,
                    )? {
                        crate::media_pipeline::flv_audio::EnhancedAudioTagOutcome::Segments(
                            segments,
                        ) => segments,
                        crate::media_pipeline::flv_audio::EnhancedAudioTagOutcome::MalformedSequenceEnd(
                            _,
                        ) => Vec::new(),
                    };
                    for seg in segments {
                        let mapped_fmt = match &seg.fourcc {
                            b"mp4a" => crate::media_pipeline::flv_audio::SOUND_FORMAT_AAC,
                            b".mp3" => crate::media_pipeline::flv_audio::SOUND_FORMAT_MP3,
                            _ => crate::media_pipeline::flv_audio::SOUND_FORMAT_EX_HEADER,
                        };
                        let entry =
                            enhanced_tracks.entry(seg.track_id).or_insert_with(|| FlvAudioIndex {
                                name: format!("Audio {}", usize::from(seg.track_id) + 1),
                                language: "und".to_owned(),
                                sound_format: mapped_fmt,
                                // AES3 / ITU-R BS.646 broadcast defaults until SequenceStart config overrides.
                                sample_rate: 48_000,
                                channels: 2,
                                bits_per_sample: 16,
                                aac_config: Vec::new(),
                                first_pts_ms: dts_ms,
                                tags: Vec::new(),
                            });
                        match seg.packet_type {
                            crate::media_pipeline::flv_audio::AUDIO_PACKET_SEQUENCE_START
                                if &seg.fourcc == b"mp4a" =>
                            {
                                let cfg = &body[seg.body_offset..seg.body_offset + seg.body_len];
                                entry.aac_config = cfg.to_vec();
                                if let Ok((sr, ch)) = aac_lc::validate_aac_lc_config(cfg) {
                                    entry.sample_rate = sr;
                                    entry.channels = ch;
                                }
                            }
                            crate::media_pipeline::flv_audio::AUDIO_PACKET_CODED_FRAMES
                                if seg.body_len > 0 =>
                            {
                                if let Ok(sz) = u32::try_from(seg.body_len) {
                                    entry.tags.push(FlvAudioTag {
                                        offset: body_start + seg.body_offset as u64,
                                        size: sz,
                                        pts_ms: dts_ms,
                                    });
                                }
                            }
                            _ => {}
                        }
                    }
                    pos = body_end + 4;
                    continue;
                }
                let rate_code = (ah[0] >> 2) & 0x03;
                let size_flag = (ah[0] >> 1) & 0x01;
                let stereo = ah[0] & 0x01;
                if audio_format.is_none() {
                    audio_format = Some(fmt);
                    audio_sr = match rate_code {
                        0 => 5_512,
                        1 => 11_025,
                        2 => 22_050,
                        _ => 44_100,
                    };
                    audio_bps = if size_flag == 1 { 16 } else { 8 };
                    audio_ch = if stereo == 1 { 2 } else { 1 };
                }
                if fmt == 10 && data_size >= 2 {
                    if ah[1] == 0 {
                        aac_config = read_exact_at(&mut file, body_start + 2, (data_size - 2) as usize)?;
                        if let Ok((sr, ch)) = aac_lc::validate_aac_lc_config(&aac_config) {
                            audio_sr = sr;
                            audio_ch = ch;
                        }
                    } else if ah[1] == 1 && data_size > 2 {
                        if let Ok(sz) = u32::try_from(data_size - 2) {
                            audio_tags.push(FlvAudioTag {
                                offset: body_start + 2,
                                size: sz,
                                pts_ms: dts_ms,
                            });
                        }
                    }
                } else if data_size > 1 {
                    if let Ok(sz) = u32::try_from(data_size - 1) {
                        audio_tags.push(FlvAudioTag {
                            offset: body_start + 1,
                            size: sz,
                            pts_ms: dts_ms,
                        });
                    }
                }
            }
            pos = body_end + 4; // skip PreviousTagSize
        }

        if video_codec_id != 7 || avcc_record.is_empty() || video_tags.is_empty() {
            return Err(format!(
                "premiere_ingest: FLV {} uses video codec {} which has no built-in picture decoder (H.264/AVC FLV is supported)",
                path.display(),
                video_codec_id
            ));
        }

        let dec = BaselineH264Decoder::from_avcc(&avcc_record)?;
        let width = dec.width() as u32;
        let height = dec.height() as u32;

        let mut sorted_pts: Vec<u64> = video_tags.iter().map(|t| t.pts_ms).collect();
        sorted_pts.sort_unstable();
        let first_pts_ms = sorted_pts.first().copied().unwrap_or(0);
        let mut tick_pts = Vec::with_capacity(sorted_pts.len());
        let mut tick_durations = Vec::with_capacity(sorted_pts.len());
        let default_dur_ms = sorted_pts
            .windows(2)
            .map(|w| w[1].saturating_sub(w[0]))
            .find(|&d| d > 0)
            .unwrap_or(40);
        for (i, &pts) in sorted_pts.iter().enumerate() {
            let dur = sorted_pts
                .get(i + 1)
                .map(|&next| next.saturating_sub(pts))
                .filter(|&d| d > 0)
                .unwrap_or(default_dur_ms);
            tick_pts.push(pts.saturating_sub(first_pts_ms));
            tick_durations.push(dur);
        }
        let distinct: BTreeSet<u64> = tick_durations.iter().copied().collect();
        let total_ms = tick_pts
            .last()
            .zip(tick_durations.last())
            .map(|(&p, &d)| p + d)
            .unwrap_or(default_dur_ms)
            .max(1);
        let frames = tick_pts.len();
        let nominal_rate = FrameRate::new(1_000, default_dur_ms.max(1) as u32);
        let average_rate = FrameRate::new(
            (frames as u64).saturating_mul(1_000).min(u64::from(u32::MAX)) as u32,
            total_ms.min(u64::from(u32::MAX)).max(1) as u32,
        );

        let mut audio_tracks = Vec::new();
        let mut indexed_audio = Vec::new();
        if let Some(fmt) = audio_format.filter(|_| !audio_tags.is_empty()) {
            let first_audio_ms = audio_tags.iter().map(|t| t.pts_ms).min().unwrap_or(0);
            let codec = match fmt {
                10 => "aac",
                2 => "mp3",
                0 | 3 => "pcm",
                _ => "unknown",
            };
            audio_tracks.push(AudioTrackInfo {
                name: "Audio 1".to_owned(),
                language: "und".to_owned(),
                codec: codec.to_owned(),
                sample_rate: audio_sr,
                channels: audio_ch,
                start_delay_ticks: first_audio_ms,
                start_delay_timescale: 1_000,
                start_delay_ms: first_audio_ms,
            });
            indexed_audio.push(FlvAudioIndex {
                name: "Audio 1".to_owned(),
                language: "und".to_owned(),
                sound_format: fmt,
                sample_rate: audio_sr,
                channels: audio_ch,
                bits_per_sample: audio_bps,
                aac_config,
                first_pts_ms: first_audio_ms,
                tags: audio_tags,
            });
        }
        for (tid, mut track) in enhanced_tracks {
            if track.tags.is_empty() {
                continue;
            }
            track.first_pts_ms = track.tags.iter().map(|t| t.pts_ms).min().unwrap_or(0);
            if let Some(meta) = track_meta.get(&tid) {
                if let Some(name) = &meta.name {
                    track.name = name.clone();
                }
                if let Some(lang) = meta.language {
                    track.language = String::from_utf8_lossy(&lang).to_string();
                }
            }
            let codec = match track.sound_format {
                10 => "aac",
                2 => "mp3",
                0 | 3 => "pcm",
                _ => "unknown",
            };
            audio_tracks.push(AudioTrackInfo {
                name: track.name.clone(),
                language: track.language.clone(),
                codec: codec.to_owned(),
                sample_rate: track.sample_rate,
                channels: track.channels,
                start_delay_ticks: track.first_pts_ms,
                start_delay_timescale: 1_000,
                start_delay_ms: track.first_pts_ms,
            });
            indexed_audio.push(track);
        }

        let timing = SourceTiming {
            container: "flv".to_owned(),
            width,
            height,
            frames,
            variable_frame_rate: distinct.len() > 1,
            nominal_rate,
            average_rate,
            frame_duration_ms: tick_durations.first().copied().unwrap_or(default_dur_ms),
            distinct_frame_durations: distinct.len(),
            shortest_frame_ms: tick_durations.iter().copied().min().unwrap_or(default_dur_ms),
            longest_frame_ms: tick_durations.iter().copied().max().unwrap_or(default_dur_ms),
            duration_ms: total_ms,
            start_delay_ticks: first_pts_ms,
            start_delay_timescale: 1_000,
            start_delay_ms: first_pts_ms,
            audio_tracks,
            tick_timescale: 1_000,
            tick_pts,
            tick_durations,
        };

        Ok(Self {
            avcc_record,
            video_tags,
            audio_tracks: indexed_audio,
            timing,
        })
    }
}

// ---------------------------------------------------------------------------
// 4. MPEG-2 Program Stream (VOB / MPG) & DVD IFO
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct IfoAudioMeta {
    sample_rate: u32,
    channels: u16,
    language: [u8; 3],
}

fn parse_ifo_audio_meta(bytes: &[u8]) -> Vec<IfoAudioMeta> {
    if bytes.len() < 0x208 || &bytes[..12] != b"DVDVIDEO-VTS" {
        return Vec::new();
    }
    let count = usize::from(u16::from_be_bytes([bytes[0x202], bytes[0x203]])).min(8);
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = 0x204 + i * 8;
        if base + 8 > bytes.len() {
            break;
        }
        let b1 = bytes[base + 1];
        let sr = if ((b1 >> 4) & 3) == 1 { 96_000 } else { 48_000 };
        let ch = u16::from((b1 & 7) + 1);
        let lang = if bytes[base + 2].is_ascii_alphabetic() && bytes[base + 3].is_ascii_alphabetic() {
            let l0 = bytes[base + 2].to_ascii_lowercase();
            let l1 = bytes[base + 3].to_ascii_lowercase();
            match &[l0, l1] {
                b"en" => *b"eng",
                b"fr" => *b"fra",
                b"es" => *b"spa",
                b"de" => *b"deu",
                b"ja" => *b"jpn",
                b"it" => *b"ita",
                _ => [l0, l1, b' '],
            }
        } else {
            *b"und"
        };
        out.push(IfoAudioMeta {
            sample_rate: sr,
            channels: ch,
            language: lang,
        });
    }
    out
}

fn resolve_ifo_vobs(ifo_path: &Path) -> Vec<PathBuf> {
    let Some(dir) = ifo_path.parent() else {
        return Vec::new();
    };
    let stem = ifo_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_uppercase();
    let prefix = if stem.starts_with("VTS_") && stem.len() >= 6 {
        stem[..6].to_owned()
    } else {
        "VTS_01".to_owned()
    };
    let mut out = Vec::new();
    for n in 1..=9u8 {
        for ext in ["VOB", "vob"] {
            let cand = dir.join(format!("{prefix}_{n}.{ext}"));
            if cand.is_file() {
                out.push(cand);
                break;
            }
        }
    }
    out
}

#[derive(Debug, Clone)]
pub(crate) struct PsAudioTrackDesc {
    stream_id: u8,
    substream_id: Option<u8>,
    codec: &'static str,
    sample_rate: u32,
    channels: u16,
    language: [u8; 3],
    name: String,
    first_pts_90k: u64,
}

#[derive(Debug, Clone)]
pub(crate) struct PsIndex {
    vob_paths: Vec<PathBuf>,
    audio_tracks: Vec<PsAudioTrackDesc>,
    timing: SourceTiming,
}

impl PsIndex {
    fn open_ifo(ifo_path: &Path) -> R<Self> {
        let bytes = std::fs::read(ifo_path)
            .map_err(|e| format!("premiere_ingest: cannot read IFO {}: {e}", ifo_path.display()))?;
        let mut ifo_audio = parse_ifo_audio_meta(&bytes);
        if bytes.starts_with(b"DVDVIDEO-VMG") {
            if let Some(vts) = ifo_path.parent().map(|d| d.join("VTS_01_0.IFO")) {
                if let Ok(vb) = std::fs::read(&vts) {
                    let parsed = parse_ifo_audio_meta(&vb);
                    if !parsed.is_empty() {
                        ifo_audio = parsed;
                    }
                }
            }
        }
        let vobs = resolve_ifo_vobs(ifo_path);
        if vobs.is_empty() {
            return Err(format!(
                "premiere_ingest: DVD IFO {} has no accompanying title VOB files",
                ifo_path.display()
            ));
        }
        Self::open_vobs(&vobs, "dvd-ifo", &ifo_audio)
    }

    fn open_vobs(paths: &[PathBuf], container: &str, ifo_audio: &[IfoAudioMeta]) -> R<Self> {
        let mut width = 0u32;
        let mut height = 0u32;
        let mut fps = (25u32, 1u32);
        let mut saw_seq = false;
        let mut seq_buf = Vec::new();
        let mut video_first_pts: Option<u64> = None;
        let mut mpeg2_scanner = Mpeg2FrameScanner::new();

        struct AudioScan {
            first_pts: Option<u64>,
            sample_buf: Vec<u8>,
        }
        let mut audio_scans: BTreeMap<(u8, Option<u8>), AudioScan> = BTreeMap::new();

        for path in paths {
            let mut demuxer = PsDemuxer::open(path)?.all_audio();
            while let Some(chunk) = demuxer.next_chunk()? {
                match chunk.kind {
                    EsKind::Video => {
                        if video_first_pts.is_none() {
                            video_first_pts = chunk.pts;
                        }
                        if !saw_seq {
                            seq_buf.extend_from_slice(&chunk.data);
                            if let Some(seq) = mpeg2::find_sequence_header(&seq_buf) {
                                width = seq.width as u32;
                                height = seq.height as u32;
                                fps = (seq.frame_rate_num, seq.frame_rate_den);
                                saw_seq = true;
                            } else if seq_buf.len() > 256 * 1024 {
                                seq_buf.drain(..seq_buf.len() - 4096);
                            }
                        }
                        mpeg2_scanner.push(&chunk.data, None);
                    }
                    EsKind::Audio => {
                        let entry = audio_scans
                            .entry((chunk.stream_id, chunk.substream_id))
                            .or_insert_with(|| AudioScan {
                                first_pts: None,
                                sample_buf: Vec::new(),
                            });
                        if entry.first_pts.is_none() {
                            entry.first_pts = chunk.pts;
                        }
                        if entry.sample_buf.len() < 16 * 1024 {
                            let take = (16 * 1024 - entry.sample_buf.len()).min(chunk.data.len());
                            entry.sample_buf.extend_from_slice(&chunk.data[..take]);
                        }
                    }
                }
            }
        }
        mpeg2_scanner.finish();
        let video_frames = mpeg2_scanner.frame_pts.len();

        if !saw_seq || video_frames == 0 || width == 0 || height == 0 {
            return Err("premiere_ingest: program stream holds no decodable MPEG video".to_owned());
        }

        let base_pts = video_first_pts.unwrap_or(0);
        let mut audio_tracks = Vec::new();
        let mut audio_info = Vec::new();
        for (idx, ((stream_id, substream), scan)) in audio_scans.into_iter().enumerate() {
            let meta = ifo_audio.get(idx);
            let lang = meta.map_or(*b"und", |m| m.language);
            let name = format!("Audio {}", idx + 1);
            let first_pts = scan.first_pts.unwrap_or(base_pts);
            let (codec, sr, ch) = if matches!(substream, Some(0x80..=0x87)) {
                let split = ac3::split_syncframes(&scan.sample_buf);
                let hdr = split.frames.first().and_then(|f| ac3::parse_frame_header(f));
                (
                    "ac-3",
                    hdr.map_or(meta.map_or(48_000, |m| m.sample_rate), |h| h.sample_rate),
                    hdr.map_or(meta.map_or(2, |m| m.channels), |h| h.channels),
                )
            } else if matches!(substream, Some(0xA0..=0xA7)) {
                (
                    "pcm",
                    meta.map_or(48_000, |m| m.sample_rate),
                    meta.map_or(2, |m| m.channels),
                )
            } else if (0xC0..=0xDF).contains(&stream_id) {
                let split = mp2::split_syncframes(&scan.sample_buf);
                let mut dec = Mp2Decoder::new();
                let mut tmp = Vec::new();
                let hdr = split
                    .frames
                    .first()
                    .and_then(|f| dec.decode_frame(f, &mut tmp).ok());
                (
                    ".mp2",
                    hdr.map_or(meta.map_or(48_000, |m| m.sample_rate), |h| h.sample_rate),
                    hdr.map_or(meta.map_or(2, |m| m.channels), |h| h.channels),
                )
            } else {
                continue;
            };
            let delay_ms = (u128::from(first_pts) * 1_000 / 90_000) as u64;
            audio_tracks.push(PsAudioTrackDesc {
                stream_id,
                substream_id: substream,
                codec,
                sample_rate: sr.max(1),
                channels: ch.max(1),
                language: lang,
                name: name.clone(),
                first_pts_90k: first_pts,
            });
            audio_info.push(AudioTrackInfo {
                name,
                language: String::from_utf8_lossy(&lang).to_string(),
                codec: codec.to_owned(),
                sample_rate: sr.max(1),
                channels: ch.max(1),
                start_delay_ticks: first_pts,
                start_delay_timescale: 90_000,
                start_delay_ms: delay_ms,
            });
        }

        let rate = FrameRate::new(fps.0, fps.1);
        let timing = constant_rate_timing(
            container,
            width,
            height,
            video_frames,
            rate,
            base_pts,
            90_000,
            audio_info,
        );

        Ok(Self {
            vob_paths: paths.to_vec(),
            audio_tracks,
            timing,
        })
    }
}

// ---------------------------------------------------------------------------
// 5. MPEG Transport Stream (.ts / .m2ts) — file-backed streaming
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TsVideoCodec {
    Mpeg2,
    H264,
}

#[derive(Debug, Clone)]
pub(crate) struct TsAudioTrack {
    pid: u16,
    codec: TsCodec,
    codec_name: &'static str,
    sample_rate: u32,
    channels: u16,
    language: [u8; 3],
    name: String,
    first_pts_90k: u64,
}

#[derive(Debug, Clone)]
pub(crate) struct TsIndex {
    video_pid: u16,
    video_codec: TsVideoCodec,
    h264_max_reorder: usize,
    audio_tracks: Vec<TsAudioTrack>,
    timing: SourceTiming,
}

const ADTS_RATES: [u32; 13] = [
    96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025, 8_000,
    7_350,
];

fn split_adts_aac(data: &[u8]) -> Option<(u32, u16, [u8; 2], Vec<Vec<u8>>)> {
    let mut pos = 0usize;
    let mut frames = Vec::new();
    let mut rate = 48_000u32;
    let mut channels = 2u16;
    let mut config = [0x11, 0x90];
    while pos + 7 <= data.len() {
        if data[pos] != 0xFF || (data[pos + 1] & 0xF0) != 0xF0 {
            pos += 1;
            continue;
        }
        let no_crc = (data[pos + 1] & 1) != 0;
        let hdr_len = if no_crc { 7 } else { 9 };
        let profile = ((data[pos + 2] >> 6) & 3) + 1;
        let freq_idx = ((data[pos + 2] >> 2) & 0x0F) as usize;
        let chan_cfg = ((data[pos + 2] & 1) << 2) | (data[pos + 3] >> 6);
        let frame_len = ((usize::from(data[pos + 3] & 3)) << 11)
            | (usize::from(data[pos + 4]) << 3)
            | usize::from(data[pos + 5] >> 5);
        if frame_len < hdr_len || pos + frame_len > data.len() || freq_idx >= ADTS_RATES.len() {
            pos += 1;
            continue;
        }
        if frames.is_empty() {
            rate = ADTS_RATES[freq_idx];
            channels = match chan_cfg {
                1 => 1,
                2 => 2,
                6 => 6,
                c if c > 0 => u16::from(c),
                _ => 2,
            };
            let word = (u16::from(profile) << 11)
                | ((freq_idx as u16) << 7)
                | (u16::from(chan_cfg.max(1)) << 3);
            config = word.to_be_bytes();
        }
        let mut raw = data[pos + hdr_len..pos + frame_len].to_vec();
        let _ = mp4::clean_aac_sample(&mut raw);
        frames.push(raw);
        pos += frame_len;
    }
    if frames.is_empty() {
        None
    } else {
        Some((rate, channels, config, frames))
    }
}

fn probe_adts_header(data: &[u8]) -> Option<(u32, u16)> {
    let mut pos = 0usize;
    while pos + 7 <= data.len() {
        if data[pos] != 0xFF || (data[pos + 1] & 0xF0) != 0xF0 {
            pos += 1;
            continue;
        }
        let no_crc = (data[pos + 1] & 1) != 0;
        let hdr_len = if no_crc { 7 } else { 9 };
        let freq_idx = ((data[pos + 2] >> 2) & 0x0F) as usize;
        let chan_cfg = ((data[pos + 2] & 1) << 2) | (data[pos + 3] >> 6);
        let frame_len = ((usize::from(data[pos + 3] & 3)) << 11)
            | (usize::from(data[pos + 4]) << 3)
            | usize::from(data[pos + 5] >> 5);
        if frame_len < hdr_len || freq_idx >= ADTS_RATES.len() {
            pos += 1;
            continue;
        }
        let rate = ADTS_RATES[freq_idx];
        let channels = match chan_cfg {
            1 => 1,
            2 => 2,
            6 => 6,
            c if c > 0 => u16::from(c),
            _ => 2,
        };
        return Some((rate, channels));
    }
    None
}

fn pop_next_adts_frame(pending: &mut Vec<u8>) -> Option<Vec<u8>> {
    let mut pos = 0usize;
    while pos + 7 <= pending.len() {
        if pending[pos] != 0xFF || (pending[pos + 1] & 0xF0) != 0xF0 {
            pos += 1;
            continue;
        }
        let no_crc = (pending[pos + 1] & 1) != 0;
        let hdr_len = if no_crc { 7 } else { 9 };
        let freq_idx = ((pending[pos + 2] >> 2) & 0x0F) as usize;
        let frame_len = ((usize::from(pending[pos + 3] & 3)) << 11)
            | (usize::from(pending[pos + 4]) << 3)
            | usize::from(pending[pos + 5] >> 5);
        if frame_len < hdr_len || freq_idx >= ADTS_RATES.len() {
            pos += 1;
            continue;
        }
        if pos + frame_len > pending.len() {
            if pos > 0 {
                pending.drain(..pos);
            }
            return None;
        }
        let mut raw = pending[pos + hdr_len..pos + frame_len].to_vec();
        let _ = mp4::clean_aac_sample(&mut raw);
        pending.drain(..pos + frame_len);
        return Some(raw);
    }
    if pos > 0 {
        pending.drain(..pos);
    }
    None
}

const TS_PTS_MOD: u64 = 1u64 << 33;
const TS_PTS_HALF: u64 = 1u64 << 32;

fn unwrap_ts_pts(raw: u64, reference: u64) -> u64 {
    let ref_mod = reference & (TS_PTS_MOD - 1);
    let diff = raw.wrapping_sub(ref_mod) & (TS_PTS_MOD - 1);
    if diff < TS_PTS_HALF {
        reference.saturating_add(diff)
    } else {
        reference.saturating_sub(TS_PTS_MOD - diff)
    }
}

fn find_annexb_start_code(data: &[u8], from: usize) -> Option<(usize, usize)> {
    let mut i = from;
    while i + 3 <= data.len() {
        if i + 4 <= data.len() && data[i..i + 4] == [0, 0, 0, 1] {
            return Some((i, 4));
        }
        if data[i..i + 3] == [0, 0, 1] {
            return Some((i, 3));
        }
        i += 1;
    }
    None
}

#[derive(Debug, Clone, Copy)]
struct PendingMpeg2Picture {
    temporal_ref: u16,
    coding_type: u8,
    pts: Option<u64>,
    /// 0 = MPEG-1 / no coding extension (frame picture), 1 = top field, 2 = bottom field, 3 = frame picture.
    structure: u8,
}

/// Streaming MPEG-2 elementary stream scanner that indexes displayed frames
/// matching `Mpeg2Reader` (one entry per frame picture or complementary
/// top/bottom field pair), retaining only a bounded start-code tail in memory.
struct Mpeg2FrameScanner {
    buf: Vec<u8>,
    pts_marks: Vec<(usize, u64)>,
    cur_pic: Option<PendingMpeg2Picture>,
    pending_field: Option<PendingMpeg2Picture>,
    saw_anchor: bool,
    frame_pts: Vec<Option<u64>>,
}

impl Mpeg2FrameScanner {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            pts_marks: Vec::new(),
            cur_pic: None,
            pending_field: None,
            saw_anchor: false,
            frame_pts: Vec::new(),
        }
    }

    fn take_pts_up_to(&mut self, offset: usize) -> Option<u64> {
        let mut pts = None;
        let mut keep_from = 0usize;
        for (idx, &(mark_off, p)) in self.pts_marks.iter().enumerate() {
            if mark_off <= offset {
                pts = Some(p);
                keep_from = idx + 1;
            } else {
                break;
            }
        }
        if keep_from > 0 {
            self.pts_marks.drain(..keep_from);
        }
        pts
    }

    fn commit_pic(&mut self) {
        let Some(pic) = self.cur_pic.take() else {
            return;
        };
        let is_field = matches!(pic.structure, 1 | 2);
        // Mirror Mpeg2Reader: leading B-pictures before any I/P anchor are skipped.
        if !self.saw_anchor && self.pending_field.is_none() && pic.coding_type == 3 {
            return;
        }
        if is_field {
            if let Some(first) = self.pending_field {
                let valid_pair = first.structure != pic.structure
                    && first.temporal_ref == pic.temporal_ref
                    && (first.coding_type == 3) == (pic.coding_type == 3)
                    && !(first.coding_type == 2 && pic.coding_type == 1);
                if valid_pair {
                    if first.coding_type != 3 {
                        self.saw_anchor = true;
                    }
                    self.frame_pts.push(first.pts.or(pic.pts));
                    self.pending_field = None;
                } else {
                    self.pending_field = Some(pic);
                }
            } else {
                self.pending_field = Some(pic);
            }
        } else {
            self.pending_field = None;
            if pic.coding_type != 3 {
                self.saw_anchor = true;
            }
            self.frame_pts.push(pic.pts);
        }
    }

    fn drain_prefix(&mut self, count: usize) {
        if count == 0 {
            return;
        }
        self.buf.drain(..count);
        for (off, _) in &mut self.pts_marks {
            *off = off.saturating_sub(count);
        }
    }

    fn process(&mut self, eof: bool) {
        let mut pos = 0usize;
        while pos + 3 <= self.buf.len() {
            let Some(rel) = self.buf[pos..].windows(3).position(|w| w == [0x00, 0x00, 0x01]) else {
                let keep = if eof { 0 } else { self.buf.len().min(2) };
                let drop_n = self.buf.len() - keep;
                self.drain_prefix(drop_n);
                return;
            };
            let sc_pos = pos + rel;
            if sc_pos + 4 > self.buf.len() {
                if !eof {
                    self.drain_prefix(sc_pos);
                } else {
                    self.buf.clear();
                    self.pts_marks.clear();
                }
                return;
            }
            let code = self.buf[sc_pos + 3];
            match code {
                0x00 => {
                    if sc_pos + 6 > self.buf.len() {
                        if !eof {
                            self.drain_prefix(sc_pos);
                            return;
                        }
                        self.commit_pic();
                        let pts = self.take_pts_up_to(sc_pos + 3);
                        self.cur_pic = Some(PendingMpeg2Picture {
                            temporal_ref: 0,
                            coding_type: 1,
                            pts,
                            structure: 0,
                        });
                        pos = self.buf.len();
                        break;
                    }
                    self.commit_pic();
                    let b0 = self.buf[sc_pos + 4];
                    let b1 = self.buf[sc_pos + 5];
                    let temporal_ref = (u16::from(b0) << 2) | u16::from(b1 >> 6);
                    let coding_type = (b1 >> 3) & 0x07;
                    let pts = self.take_pts_up_to(sc_pos + 3);
                    self.cur_pic = Some(PendingMpeg2Picture {
                        temporal_ref,
                        coding_type,
                        pts,
                        structure: 0,
                    });
                    pos = sc_pos + 6;
                }
                0xB5 => {
                    if sc_pos + 7 > self.buf.len() {
                        if !eof {
                            self.drain_prefix(sc_pos);
                            return;
                        }
                        pos = sc_pos + 4;
                        continue;
                    }
                    let ext_id = self.buf[sc_pos + 4] >> 4;
                    if ext_id == 8 {
                        let structure = self.buf[sc_pos + 6] & 0x03;
                        if let Some(pic) = self.cur_pic.as_mut() {
                            pic.structure = structure;
                        }
                    }
                    pos = sc_pos + 4;
                }
                0xB3 | 0xB7 | 0xB8 => {
                    self.commit_pic();
                    if code == 0xB7 {
                        self.pending_field = None;
                        self.saw_anchor = false;
                    }
                    pos = sc_pos + 4;
                }
                _ => {
                    pos = sc_pos + 4;
                }
            }
        }
        if eof {
            self.buf.clear();
            self.pts_marks.clear();
        } else {
            let keep = (self.buf.len().saturating_sub(pos)).min(2);
            let drop_n = self.buf.len() - keep;
            self.drain_prefix(drop_n);
        }
    }

    fn push(&mut self, data: &[u8], pes_pts: Option<u64>) {
        if let Some(p) = pes_pts {
            self.pts_marks.push((self.buf.len(), p));
        }
        self.buf.extend_from_slice(data);
        self.process(false);
    }

    fn finish(&mut self) {
        self.process(true);
        self.commit_pic();
    }
}

struct H264TsScanner {
    buf: Vec<u8>,
    pts_marks: Vec<(usize, u64)>,
    sps: Option<h264::H264SpsSummary>,
    cur_has_vcl: bool,
    cur_au_pts: Option<u64>,
    cur_au_is_field: bool,
    pending_field: bool,
    pending_field_pts: Option<u64>,
    frame_pts: Vec<Option<u64>>,
}

impl H264TsScanner {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            pts_marks: Vec::new(),
            sps: None,
            cur_has_vcl: false,
            cur_au_pts: None,
            cur_au_is_field: false,
            pending_field: false,
            pending_field_pts: None,
            frame_pts: Vec::new(),
        }
    }

    fn flush_au(&mut self) {
        if !self.cur_has_vcl {
            return;
        }
        if self.cur_au_is_field {
            if self.pending_field {
                self.frame_pts.push(self.pending_field_pts.or(self.cur_au_pts));
                self.pending_field = false;
                self.pending_field_pts = None;
            } else {
                self.pending_field = true;
                self.pending_field_pts = self.cur_au_pts;
            }
        } else {
            if self.pending_field {
                self.frame_pts.push(self.pending_field_pts.take());
                self.pending_field = false;
            }
            self.frame_pts.push(self.cur_au_pts);
        }
        self.cur_has_vcl = false;
        self.cur_au_pts = None;
        self.cur_au_is_field = false;
    }

    fn take_pts_up_to(&mut self, offset: usize) -> Option<u64> {
        let mut pts = None;
        let mut keep_from = 0usize;
        for (idx, &(mark_off, p)) in self.pts_marks.iter().enumerate() {
            if mark_off <= offset {
                if pts.is_none() {
                    pts = Some(p);
                }
                keep_from = idx + 1;
            } else {
                break;
            }
        }
        if keep_from > 0 {
            self.pts_marks.drain(..keep_from);
        }
        pts
    }

    fn feed_nal(&mut self, nal: &[u8], nal_pts: Option<u64>) {
        if nal.is_empty() {
            return;
        }
        let nt = nal[0] & 0x1F;
        let (frame_mbs_only, frame_num_bits) = self
            .sps
            .map_or((true, 4), |s| (s.frame_mbs_only, s.frame_num_bits));
        let (first_mb_zero, is_field) = if matches!(nt, 1 | 5) {
            h264::inspect_vcl_nal_header(nal, frame_mbs_only, frame_num_bits)
        } else {
            (false, false)
        };
        let starts_new_au = match nt {
            6 | 7 | 8 | 9 => self.cur_has_vcl,
            1 | 5 => self.cur_has_vcl && first_mb_zero,
            _ => false,
        };
        if starts_new_au {
            self.flush_au();
        }
        if nt == 7 {
            if let Ok(summary) = h264::inspect_sps_nal(nal) {
                self.sps = Some(summary);
            }
        }
        if self.cur_au_pts.is_none() {
            self.cur_au_pts = nal_pts;
        }
        if matches!(nt, 1 | 5) {
            if !self.cur_has_vcl {
                self.cur_au_is_field = is_field;
            }
            self.cur_has_vcl = true;
        }
    }

    fn push(&mut self, data: &[u8], pes_pts: Option<u64>) {
        if let Some(p) = pes_pts {
            self.pts_marks.push((self.buf.len(), p));
        }
        self.buf.extend_from_slice(data);
        let Some((mut cur_pos, mut cur_sc)) = find_annexb_start_code(&self.buf, 0) else {
            if self.buf.len() > 3 {
                let drop_n = self.buf.len() - 3;
                self.buf.drain(..drop_n);
                for (off, _) in &mut self.pts_marks {
                    *off = off.saturating_sub(drop_n);
                }
            }
            return;
        };
        let mut ready: Vec<(Vec<u8>, Option<u64>)> = Vec::new();
        while let Some((next_pos, next_sc)) = find_annexb_start_code(&self.buf, cur_pos + cur_sc) {
            let nal_pts = self.take_pts_up_to(cur_pos + cur_sc);
            let start = cur_pos + cur_sc;
            let mut end = next_pos;
            while end > start && self.buf[end - 1] == 0 {
                end -= 1;
            }
            if end > start {
                ready.push((self.buf[start..end].to_vec(), nal_pts));
            }
            cur_pos = next_pos;
            cur_sc = next_sc;
        }
        if cur_pos > 0 {
            self.buf.drain(..cur_pos);
            for (off, _) in &mut self.pts_marks {
                *off = off.saturating_sub(cur_pos);
            }
        }
        for (nal, nal_pts) in ready {
            self.feed_nal(&nal, nal_pts);
        }
    }

    fn finish(&mut self) {
        if let Some((pos, sc)) = find_annexb_start_code(&self.buf, 0) {
            let nal_pts = self.take_pts_up_to(pos + sc);
            let start = pos + sc;
            let mut end = self.buf.len();
            while end > start && self.buf[end - 1] == 0 {
                end -= 1;
            }
            if end > start {
                let nal = self.buf[start..end].to_vec();
                self.buf.clear();
                self.feed_nal(&nal, nal_pts);
            }
        }
        self.buf.clear();
        self.flush_au();
        if self.pending_field {
            self.frame_pts.push(self.pending_field_pts.take());
            self.pending_field = false;
        }
    }
}

const TS_STANDARD_RATES: [(u32, u32); 10] = [
    (24_000, 1_001),
    (24, 1),
    (25, 1),
    (30_000, 1_001),
    (30, 1),
    (48, 1),
    (50, 1),
    (60_000, 1_001),
    (60, 1),
    (120, 1),
];

fn rate_matches_deltas_90k(rate: FrameRate, deltas: &[u64]) -> bool {
    if deltas.is_empty() {
        return true;
    }
    let period = 90_000.0 * f64::from(rate.den) / f64::from(rate.num.max(1));
    deltas
        .iter()
        .all(|&d| (d as f64 - period).abs() <= 2.5)
}

fn build_ts_timing(
    container: &str,
    width: u32,
    height: u32,
    raw_frame_pts: &[Option<u64>],
    header_rate: Option<FrameRate>,
    audio_raw: Vec<(u16, TsCodec, &'static str, u32, u16, [u8; 3], String, Option<u64>)>,
) -> (SourceTiming, Vec<TsAudioTrack>, usize) {
    let frames = raw_frame_pts.len();
    let mut unwrapped: Vec<Option<u64>> = Vec::with_capacity(frames);
    let mut last_unwrapped: Option<u64> = None;
    for &opt in raw_frame_pts {
        let mapped = opt.map(|raw| {
            let val = match last_unwrapped {
                Some(prev) => unwrap_ts_pts(raw, prev),
                None => raw,
            };
            last_unwrapped = Some(val);
            val
        });
        unwrapped.push(mapped);
    }

    let observed_pts: Vec<(u64, usize)> = unwrapped
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| p.map(|v| (v, i)))
        .collect();
    let has_any_pts = !observed_pts.is_empty();

    // Measure max reorder displacement between decode index and display rank.
    let max_reorder = if observed_pts.len() >= 2 {
        let mut by_pts = observed_pts.clone();
        by_pts.sort_by_key(|&(p, i)| (p, i));
        let mut max_disp = 0usize;
        for (rank, &(_, dec_pos)) in by_pts.iter().enumerate() {
            let dec_rank = observed_pts
                .iter()
                .position(|&(_, i)| i == dec_pos)
                .unwrap_or(rank);
            max_disp = max_disp.max(dec_rank.abs_diff(rank));
        }
        max_disp.min(16)
    } else if has_any_pts {
        0
    } else {
        16
    };

    // Estimate fallback frame step in 90 kHz ticks.
    let header_step_90k = header_rate.map(|r| {
        ((90_000u64 * u64::from(r.den) + u64::from(r.num) / 2) / u64::from(r.num.max(1))).max(1)
    });
    let mut sorted_obs: Vec<u64> = observed_pts.iter().map(|&(p, _)| p).collect();
    sorted_obs.sort_unstable();
    let mut obs_deltas: Vec<u64> = sorted_obs
        .windows(2)
        .filter_map(|w| {
            let d = w[1].saturating_sub(w[0]);
            (d > 0).then_some(d)
        })
        .collect();
    obs_deltas.sort_unstable();
    let median_obs_delta = if obs_deltas.is_empty() {
        None
    } else {
        Some(obs_deltas[obs_deltas.len() / 2])
    };
    let default_step_90k = median_obs_delta.or(header_step_90k).unwrap_or(3_600);

    // Fill any missing per-frame PTS by interpolating from neighbors.
    let mut filled_pts = Vec::with_capacity(frames);
    if !has_any_pts {
        for i in 0..frames {
            filled_pts.push(i as u64 * default_step_90k);
        }
    } else {
        let mut anchor: Option<u64> = None;
        for (i, &p) in unwrapped.iter().enumerate() {
            if let Some(v) = p {
                anchor = Some(v);
                filled_pts.push(v);
            } else if let Some(prev) = anchor {
                let next = prev.saturating_add(default_step_90k);
                anchor = Some(next);
                filled_pts.push(next);
            } else {
                // Leading frames before first observed PTS.
                let first_known = observed_pts[0];
                let back = (first_known.1.saturating_sub(i)) as u64 * default_step_90k;
                let v = first_known.0.saturating_sub(back);
                anchor = Some(v);
                filled_pts.push(v);
            }
        }
        filled_pts.sort_unstable();
    }

    let video_first_pts_90k = if has_any_pts {
        filled_pts.first().copied().unwrap_or(0)
    } else {
        0
    };

    // Build audio track metadata with unwrapped 90 kHz start delays.
    let mut audio_tracks = Vec::with_capacity(audio_raw.len());
    let mut audio_info = Vec::with_capacity(audio_raw.len());
    for (pid, codec, codec_name, sample_rate, channels, language, name, raw_audio_pts) in audio_raw
    {
        let first_pts_90k = match raw_audio_pts {
            Some(raw) if has_any_pts => unwrap_ts_pts(raw, video_first_pts_90k),
            Some(raw) => raw,
            None => video_first_pts_90k,
        };
        let delay_ms = ((u128::from(first_pts_90k) * 1_000 + 45_000) / 90_000) as u64;
        audio_info.push(AudioTrackInfo {
            name: name.clone(),
            language: String::from_utf8_lossy(&language).to_string(),
            codec: codec_name.to_owned(),
            sample_rate: sample_rate.max(1),
            channels: channels.max(1),
            start_delay_ticks: first_pts_90k,
            start_delay_timescale: 90_000,
            start_delay_ms: delay_ms,
        });
        audio_tracks.push(TsAudioTrack {
            pid,
            codec,
            codec_name,
            sample_rate: sample_rate.max(1),
            channels: channels.max(1),
            language,
            name,
            first_pts_90k,
        });
    }

    // Compute per-frame positive deltas across the sorted presentation timeline.
    let mut deltas_90k: Vec<u64> = Vec::with_capacity(frames.saturating_sub(1));
    for w in filled_pts.windows(2) {
        let d = w[1].saturating_sub(w[0]);
        if d > 0 {
            deltas_90k.push(d);
        }
    }

    // Determine whether the TS video cadence is constant or variable frame rate.
    let matched_cfr_rate = if !has_any_pts {
        Some(header_rate.unwrap_or_else(|| FrameRate::whole(25)))
    } else if let Some(hr) = header_rate.filter(|&r| rate_matches_deltas_90k(r, &deltas_90k)) {
        Some(hr)
    } else if !deltas_90k.is_empty() {
        let avg_period =
            deltas_90k.iter().copied().sum::<u64>() as f64 / deltas_90k.len() as f64;
        TS_STANDARD_RATES
            .iter()
            .map(|&(n, d)| FrameRate::new(n, d))
            .filter(|&r| rate_matches_deltas_90k(r, &deltas_90k))
            .min_by(|a, b| {
                let pa = 90_000.0 * f64::from(a.den) / f64::from(a.num);
                let pb = 90_000.0 * f64::from(b.den) / f64::from(b.num);
                (pa - avg_period)
                    .abs()
                    .partial_cmp(&(pb - avg_period).abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .or_else(|| {
                let min_d = deltas_90k.iter().copied().min().unwrap_or(0);
                let max_d = deltas_90k.iter().copied().max().unwrap_or(0);
                if min_d > 0 && max_d.saturating_sub(min_d) <= 2 {
                    Some(FrameRate::new(90_000, default_step_90k.min(u64::from(u32::MAX)) as u32))
                } else {
                    None
                }
            })
    } else {
        Some(header_rate.unwrap_or_else(|| FrameRate::whole(25)))
    };

    let timing = if let Some(cfr_rate) = matched_cfr_rate {
        constant_rate_timing(
            container,
            width,
            height,
            frames,
            cfr_rate,
            video_first_pts_90k,
            90_000,
            audio_info,
        )
    } else {
        // Genuine VFR transport stream: preserve exact 90 kHz presentation timestamps.
        let mut tick_pts = Vec::with_capacity(frames);
        let mut tick_durations = Vec::with_capacity(frames);
        let mut durations_ms = Vec::with_capacity(frames);
        for i in 0..frames {
            let rel = filled_pts[i].saturating_sub(video_first_pts_90k);
            let dur = if i + 1 < frames {
                filled_pts[i + 1]
                    .saturating_sub(filled_pts[i])
                    .max(1)
            } else {
                default_step_90k.max(1)
            };
            tick_pts.push(rel);
            tick_durations.push(dur);
            durations_ms.push(((u128::from(dur) * 1_000 + 45_000) / 90_000).max(1) as u64);
        }
        let distinct: BTreeSet<u64> = tick_durations.iter().copied().collect();
        let total_ticks = tick_pts
            .last()
            .zip(tick_durations.last())
            .map(|(&p, &d)| p + d)
            .unwrap_or(0);
        let duration_ms = ((u128::from(total_ticks) * 1_000 + 45_000) / 90_000).max(1) as u64;
        let average_rate = if total_ticks > 0 && frames > 0 {
            FrameRate::new(
                (frames as u64)
                    .saturating_mul(90_000)
                    .min(u64::from(u32::MAX)) as u32,
                total_ticks.min(u64::from(u32::MAX)).max(1) as u32,
            )
        } else {
            header_rate.unwrap_or_else(|| FrameRate::whole(25))
        };
        let nominal_rate = header_rate.unwrap_or(average_rate);
        let start_delay_ms =
            ((u128::from(video_first_pts_90k) * 1_000 + 45_000) / 90_000) as u64;
        SourceTiming {
            container: container.to_owned(),
            width,
            height,
            frames,
            variable_frame_rate: distinct.len() > 1,
            nominal_rate,
            average_rate,
            frame_duration_ms: durations_ms.first().copied().unwrap_or(0),
            distinct_frame_durations: distinct.len(),
            shortest_frame_ms: durations_ms.iter().copied().min().unwrap_or(0),
            longest_frame_ms: durations_ms.iter().copied().max().unwrap_or(0),
            duration_ms,
            start_delay_ticks: video_first_pts_90k,
            start_delay_timescale: 90_000,
            start_delay_ms,
            audio_tracks: audio_info,
            tick_timescale: 90_000,
            tick_pts,
            tick_durations,
        }
    };

    (timing, audio_tracks, max_reorder)
}

impl TsIndex {
    fn open(path: &Path) -> R<Self> {
        let mut demux = TsDemuxer::open(path).map_err(|e| {
            format!(
                "premiere_ingest: {} is not a valid MPEG transport stream: {e}",
                path.display()
            )
        })?;
        let container = if demux.packet_size() == 192 {
            "m2ts"
        } else {
            "mpeg-ts"
        };

        struct TsAudioScan {
            codec: TsCodec,
            language: [u8; 3],
            first_pts: Option<u64>,
            probe_buf: Vec<u8>,
        }

        let mut video_pid: Option<u16> = None;
        let mut video_codec: Option<TsVideoCodec> = None;

        // Streaming MPEG-2 state
        let mut mpeg2_seq_buf: Vec<u8> = Vec::new();
        let mut mpeg2_seq: Option<mpeg2::SequenceInfo> = None;
        let mut mpeg2_scanner = Mpeg2FrameScanner::new();

        // Streaming H.264 state
        let mut h264_scanner = H264TsScanner::new();

        // Streaming audio probe state (bounded to 16 KiB per track)
        let mut audio_scans: BTreeMap<u16, TsAudioScan> = BTreeMap::new();

        while let Some(chunk) = demux.next_chunk()? {
            match chunk.codec {
                TsCodec::Video | TsCodec::H264 => {
                    let chosen_pid = *video_pid.get_or_insert(chunk.pid);
                    if chunk.pid != chosen_pid {
                        continue;
                    }
                    let vc = *video_codec.get_or_insert(if chunk.codec == TsCodec::H264 {
                        TsVideoCodec::H264
                    } else {
                        TsVideoCodec::Mpeg2
                    });
                    match vc {
                        TsVideoCodec::Mpeg2 => {
                            if mpeg2_seq.is_none() {
                                mpeg2_seq_buf.extend_from_slice(&chunk.data);
                                if let Some(seq) = mpeg2::find_sequence_header(&mpeg2_seq_buf) {
                                    mpeg2_seq = Some(seq);
                                    mpeg2_seq_buf.clear();
                                    mpeg2_seq_buf.shrink_to_fit();
                                } else if mpeg2_seq_buf.len() > 256 * 1024 {
                                    mpeg2_seq_buf.drain(..mpeg2_seq_buf.len() - 4096);
                                }
                            }
                            let pes_pts = if chunk.pes_start { chunk.pts } else { None };
                            mpeg2_scanner.push(&chunk.data, pes_pts);
                        }
                        TsVideoCodec::H264 => {
                            let pes_pts = if chunk.pes_start { chunk.pts } else { None };
                            h264_scanner.push(&chunk.data, pes_pts);
                        }
                    }
                }
                TsCodec::Ac3 | TsCodec::Aac | TsCodec::MpegAudio | TsCodec::Lpcm => {
                    let entry = audio_scans.entry(chunk.pid).or_insert_with(|| TsAudioScan {
                        codec: chunk.codec,
                        language: chunk.language,
                        first_pts: None,
                        probe_buf: Vec::new(),
                    });
                    if entry.first_pts.is_none() && chunk.pts.is_some() {
                        entry.first_pts = chunk.pts;
                    }
                    if entry.probe_buf.len() < 16 * 1024 {
                        let take = (16 * 1024 - entry.probe_buf.len()).min(chunk.data.len());
                        entry.probe_buf.extend_from_slice(&chunk.data[..take]);
                    }
                }
                _ => {}
            }
        }

        let (vpid, vcodec) = match (video_pid, video_codec) {
            (Some(p), Some(c)) => (p, c),
            _ => {
                return Err(format!(
                    "premiere_ingest: transport stream {} holds no supported video track (MPEG-2 or H.264)",
                    path.display()
                ));
            }
        };

        let (width, height, header_rate, raw_frame_pts) = match vcodec {
            TsVideoCodec::Mpeg2 => {
                mpeg2_scanner.finish();
                let seq = mpeg2_seq.ok_or_else(|| {
                    "premiere_ingest: transport stream has no MPEG-2 sequence header".to_owned()
                })?;
                if mpeg2_scanner.frame_pts.is_empty() {
                    return Err(
                        "premiere_ingest: transport stream holds zero MPEG-2 pictures".to_owned(),
                    );
                }
                (
                    seq.width as u32,
                    seq.height as u32,
                    Some(FrameRate::new(seq.frame_rate_num, seq.frame_rate_den)),
                    mpeg2_scanner.frame_pts,
                )
            }
            TsVideoCodec::H264 => {
                h264_scanner.finish();
                let sps = h264_scanner.sps.ok_or_else(|| {
                    "premiere_ingest: transport stream has no H.264 SPS header".to_owned()
                })?;
                if h264_scanner.frame_pts.is_empty() {
                    return Err(
                        "premiere_ingest: transport stream holds zero H.264 pictures".to_owned(),
                    );
                }
                let vui_rate = sps
                    .timing
                    .frame_rate()
                    .map(|(n, d)| FrameRate::new(n, d));
                (sps.width as u32, sps.height as u32, vui_rate, h264_scanner.frame_pts)
            }
        };

        let mut audio_raw = Vec::new();
        for (pid, scan) in audio_scans {
            if scan.probe_buf.is_empty() {
                continue;
            }
            let name = format!("Audio {}", audio_raw.len() + 1);
            match scan.codec {
                TsCodec::Ac3 => {
                    let split = ac3::split_syncframes(&scan.probe_buf);
                    if let Some(hdr) = split
                        .frames
                        .first()
                        .and_then(|f| ac3::parse_frame_header(f))
                    {
                        audio_raw.push((
                            pid,
                            TsCodec::Ac3,
                            "ac-3",
                            hdr.sample_rate.max(1),
                            hdr.channels.max(1),
                            scan.language,
                            name,
                            scan.first_pts,
                        ));
                    }
                }
                TsCodec::Aac => {
                    if let Some((sr, ch)) = probe_adts_header(&scan.probe_buf) {
                        audio_raw.push((
                            pid,
                            TsCodec::Aac,
                            "aac",
                            sr.max(1),
                            ch.max(1),
                            scan.language,
                            name,
                            scan.first_pts,
                        ));
                    }
                }
                TsCodec::MpegAudio => {
                    let split = mp2::split_syncframes(&scan.probe_buf);
                    let mut dec = Mp2Decoder::new();
                    let mut tmp = Vec::new();
                    if let Some(hdr) = split
                        .frames
                        .first()
                        .and_then(|f| dec.decode_frame(f, &mut tmp).ok())
                    {
                        audio_raw.push((
                            pid,
                            TsCodec::MpegAudio,
                            ".mp2",
                            hdr.sample_rate.max(1),
                            hdr.channels.max(1),
                            scan.language,
                            name,
                            scan.first_pts,
                        ));
                    }
                }
                TsCodec::Lpcm => {
                    audio_raw.push((
                        pid,
                        TsCodec::Lpcm,
                        "pcm",
                        48_000,
                        2,
                        scan.language,
                        name,
                        scan.first_pts,
                    ));
                }
                _ => {}
            }
        }

        let (timing, audio_tracks, h264_max_reorder) = build_ts_timing(
            container,
            width,
            height,
            &raw_frame_pts,
            header_rate,
            audio_raw,
        );
        Ok(Self {
            video_pid: vpid,
            video_codec: vcodec,
            h264_max_reorder,
            audio_tracks,
            timing,
        })
    }
}

// ---------------------------------------------------------------------------
// 6. Bare MPEG-1 / MPEG-2 Elementary Video Stream (.m2v / .mpv)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub(crate) struct Mpeg2EsIndex {
    timing: SourceTiming,
}

impl Mpeg2EsIndex {
    fn open(path: &Path) -> R<Self> {
        let mut file = File::open(path)
            .map_err(|e| format!("premiere_ingest: cannot open MPEG-2 ES {}: {e}", path.display()))?;
        let mut seq_buf = Vec::new();
        let mut saw_seq = None;
        let mut mpeg2_scanner = Mpeg2FrameScanner::new();
        let mut buf = vec![0u8; 256 * 1024];
        loop {
            let n = file
                .read(&mut buf)
                .map_err(|e| format!("premiere_ingest: read MPEG-2 ES {}: {e}", path.display()))?;
            if n == 0 {
                break;
            }
            let chunk = &buf[..n];
            if saw_seq.is_none() {
                seq_buf.extend_from_slice(chunk);
                if let Some(seq) = mpeg2::find_sequence_header(&seq_buf) {
                    saw_seq = Some(seq);
                } else if seq_buf.len() > 256 * 1024 {
                    seq_buf.drain(..seq_buf.len() - 4096);
                }
            }
            mpeg2_scanner.push(chunk, None);
        }
        mpeg2_scanner.finish();
        let pic_count = mpeg2_scanner.frame_pts.len();
        let seq = saw_seq.ok_or_else(|| {
            format!("premiere_ingest: {} has no MPEG-2 sequence header", path.display())
        })?;
        if pic_count == 0 {
            return Err(format!(
                "premiere_ingest: {} holds no decodable MPEG-2 pictures",
                path.display()
            ));
        }
        let rate = FrameRate::new(seq.frame_rate_num, seq.frame_rate_den);
        let timing = constant_rate_timing(
            "mpeg2-es",
            seq.width as u32,
            seq.height as u32,
            pic_count,
            rate,
            0,
            1_000,
            Vec::new(),
        );
        Ok(Self {
            timing,
        })
    }
}

// ---------------------------------------------------------------------------
// 7. Native Tape Capture (DISCTAPE1) — streaming frame-by-frame
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub(crate) struct TapeIndex {
    width: usize,
    height: usize,
    frame_count: usize,
    video_offset: u64,
    frame_bytes: usize,
    audio_offset: u64,
    audio_channels: usize,
    audio_sample_rate: u32,
    sound_frames: usize,
    timing: SourceTiming,
}

impl TapeIndex {
    fn open(path: &Path) -> R<Self> {
        let mut file = File::open(path)
            .map_err(|e| format!("premiere_ingest: cannot open DISCTAPE1 {}: {e}", path.display()))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("premiere_ingest: cannot stat DISCTAPE1 {}: {e}", path.display()))?
            .len();
        let header_len = TAPE_CONTAINER_MAGIC.len() + 4 * 6 + 8 * 2; // 9 + 24 + 16 = 49
        if file_len < header_len as u64 {
            return Err(format!("premiere_ingest: {} is a truncated DISCTAPE1 capture", path.display()));
        }
        let hdr = read_exact_at(&mut file, 0, header_len)?;
        if &hdr[..9] != &TAPE_CONTAINER_MAGIC {
            return Err(format!("premiere_ingest: {} is not a DISCTAPE1 capture", path.display()));
        }
        let version = le32(&hdr, 9);
        if version != TAPE_CONTAINER_VERSION {
            return Err(format!("premiere_ingest: DISCTAPE1 version {version} is not supported"));
        }
        let w = le32(&hdr, 13) as usize;
        let h = le32(&hdr, 17) as usize;
        let _field_order = le32(&hdr, 21);
        let count = u64::from_le_bytes(hdr[25..33].try_into().unwrap()) as usize;
        let channels = le32(&hdr, 33) as usize;
        let sample_rate = le32(&hdr, 37);
        let sound_frames = u64::from_le_bytes(hdr[41..49].try_into().unwrap()) as usize;
        if w < 2 || h < 2 || w % 2 != 0 || h % 2 != 0 || count == 0 {
            return Err("premiere_ingest: invalid DISCTAPE1 geometry or frame count".to_owned());
        }
        let plane = w.checked_mul(h).ok_or("DISCTAPE1 geometry overflow")?;
        let cplane = (w / 2).checked_mul(h / 2).ok_or("DISCTAPE1 geometry overflow")?;
        let frame_bytes = plane
            .checked_add(cplane * 2)
            .ok_or("DISCTAPE1 frame size overflow")?;
        let video_bytes = (count as u64)
            .checked_mul(frame_bytes as u64)
            .ok_or("DISCTAPE1 video size overflow")?;
        let audio_offset = (header_len as u64)
            .checked_add(video_bytes)
            .ok_or("DISCTAPE1 offset overflow")?;
        let audio_bytes = (sound_frames as u64)
            .checked_mul(channels as u64)
            .and_then(|n| n.checked_mul(4))
            .ok_or("DISCTAPE1 audio size overflow")?;
        if audio_offset.saturating_add(audio_bytes) > file_len {
            return Err("premiere_ingest: DISCTAPE1 capture is truncated".to_owned());
        }
        let mut audio_tracks = Vec::new();
        if channels > 0 && sound_frames > 0 && sample_rate > 0 {
            audio_tracks.push(AudioTrackInfo {
                name: "Tape Audio".to_owned(),
                language: "und".to_owned(),
                codec: "pcm".to_owned(),
                sample_rate,
                channels: channels as u16,
                start_delay_ticks: 0,
                start_delay_timescale: 1_000,
                start_delay_ms: 0,
            });
        }
        let rate = FrameRate::new(30_000, 1_001);
        let timing = constant_rate_timing(
            "disctape",
            w as u32,
            h as u32,
            count,
            rate,
            0,
            1_000,
            audio_tracks,
        );
        Ok(Self {
            width: w,
            height: h,
            frame_count: count,
            video_offset: header_len as u64,
            frame_bytes,
            audio_offset,
            audio_channels: channels,
            audio_sample_rate: sample_rate,
            sound_frames,
            timing,
        })
    }
}

// ---------------------------------------------------------------------------
// Streaming Legacy Video Decoder
// ---------------------------------------------------------------------------

pub(crate) struct LegacyVideoStream {
    file: File,
    state: LegacyVideoState,
}

enum LegacyVideoState {
    Avi {
        width: usize,
        height: usize,
        top_down: bool,
        bit_count: u16,
        bitfields: Option<[u32; 3]>,
        fourcc_low: String,
        chunks: Vec<AviChunkSpan>,
        next_idx: usize,
        frame_dur_ms: u64,
        h264_decoder: Option<BaselineH264Decoder>,
        h264_queue: VecDeque<DecodedMp4VideoFrame>,
    },
    Dv {
        frame_bytes: usize,
        frame_count: usize,
        next_idx: usize,
        frame_dur_ms: u64,
        buf: Vec<u8>,
    },
    FlvH264 {
        tags: Vec<FlvVideoTag>,
        decoder: BaselineH264Decoder,
        nal_len_size: usize,
        decode_to_rank: Vec<usize>,
        reorder_buf: BTreeMap<usize, DecodedMp4VideoFrame>,
        next_decode_idx: usize,
        next_display_rank: usize,
        first_pts_ms: u64,
        scratch: Vec<u8>,
    },
    Mpeg2Ps {
        vobs: Vec<PathBuf>,
        vob_idx: usize,
        demuxer: Option<PsDemuxer>,
        reader: Mpeg2Reader,
        finished: bool,
        ready: VecDeque<DecodedMp4VideoFrame>,
        emitted: usize,
        frame_dur_ms: u64,
    },
    Mpeg2Es {
        reader: Mpeg2Reader,
        finished: bool,
        ready: VecDeque<DecodedMp4VideoFrame>,
        emitted: usize,
        frame_dur_ms: u64,
        buf: Vec<u8>,
    },
    TsMpeg2 {
        demuxer: TsDemuxer,
        reader: Mpeg2Reader,
        finished: bool,
        ready: VecDeque<DecodedMp4VideoFrame>,
        emitted: usize,
        tick_timescale: u32,
        tick_pts: Vec<u64>,
        tick_durations: Vec<u64>,
        frame_dur_ms: u64,
    },
    TsH264 {
        demuxer: TsDemuxer,
        decoder: AnnexBH264StreamDecoder,
        finished: bool,
        emitted: usize,
        tick_timescale: u32,
        tick_pts: Vec<u64>,
        tick_durations: Vec<u64>,
        frame_dur_ms: u64,
    },
    TapeCapture {
        width: usize,
        height: usize,
        video_offset: u64,
        frame_bytes: usize,
        frame_count: usize,
        next_idx: usize,
        frame_dur_ms: u64,
        buf: Vec<u8>,
    },
}

impl LegacyVideoStream {
    pub fn open(path: &Path, index: &LegacyIndex) -> R<Self> {
        let file = File::open(path)
            .map_err(|e| format!("premiere_ingest: cannot open {}: {e}", path.display()))?;
        let state = match index {
            LegacyIndex::Avi(avi) => LegacyVideoState::Avi {
                width: avi.width as usize,
                height: avi.height as usize,
                top_down: avi.top_down,
                bit_count: avi.bit_count,
                bitfields: avi.bitfields,
                fourcc_low: avi.video_fourcc.to_ascii_lowercase(),
                chunks: avi.video_chunks.clone(),
                next_idx: 0,
                frame_dur_ms: avi.timing.frame_duration_ms.max(1),
                h264_decoder: None,
                h264_queue: VecDeque::new(),
            },
            LegacyIndex::Dv(dv_idx) => LegacyVideoState::Dv {
                frame_bytes: dv_idx.frame_bytes,
                frame_count: dv_idx.frame_count,
                next_idx: 0,
                frame_dur_ms: dv_idx.timing.frame_duration_ms.max(1),
                buf: vec![0u8; dv_idx.frame_bytes],
            },
            LegacyIndex::Flv(flv) => {
                let mut avcc = flv.avcc_record.clone();
                let nal_len_size = if avcc.len() >= 5 && avcc[0] == 1 {
                    let nls = usize::from((avcc[4] & 0x03) + 1);
                    avcc[4] |= 0x03;
                    nls
                } else {
                    4
                };
                let decoder = BaselineH264Decoder::from_avcc(&avcc)?;
                let mut ordered: Vec<(u64, usize)> = flv
                    .video_tags
                    .iter()
                    .enumerate()
                    .map(|(i, t)| (t.pts_ms, i))
                    .collect();
                ordered.sort_by_key(|&(pts, i)| (pts, i));
                let mut decode_to_rank = vec![0usize; flv.video_tags.len()];
                for (rank, &(_, idx)) in ordered.iter().enumerate() {
                    decode_to_rank[idx] = rank;
                }
                let first_pts_ms = ordered.first().map_or(0, |p| p.0);
                LegacyVideoState::FlvH264 {
                    tags: flv.video_tags.clone(),
                    decoder,
                    nal_len_size,
                    decode_to_rank,
                    reorder_buf: BTreeMap::new(),
                    next_decode_idx: 0,
                    next_display_rank: 0,
                    first_pts_ms,
                    scratch: Vec::new(),
                }
            }
            LegacyIndex::ProgramStream(ps) => {
                let demuxer = if let Some(first) = ps.vob_paths.first() {
                    Some(PsDemuxer::open(first)?)
                } else {
                    None
                };
                LegacyVideoState::Mpeg2Ps {
                    vobs: ps.vob_paths.clone(),
                    vob_idx: 0,
                    demuxer,
                    reader: Mpeg2Reader::new(),
                    finished: false,
                    ready: VecDeque::new(),
                    emitted: 0,
                    frame_dur_ms: ps.timing.frame_duration_ms.max(1),
                }
            }
            LegacyIndex::Mpeg2Es(es) => LegacyVideoState::Mpeg2Es {
                reader: Mpeg2Reader::new(),
                finished: false,
                ready: VecDeque::new(),
                emitted: 0,
                frame_dur_ms: es.timing.frame_duration_ms.max(1),
                buf: vec![0u8; 256 * 1024],
            },
            LegacyIndex::TransportStream(ts) => {
                let demuxer = TsDemuxer::open(path)?.only_pid(ts.video_pid);
                let tick_timescale = ts.timing.tick_timescale.max(1);
                let tick_pts = ts.timing.tick_pts.clone();
                let tick_durations = ts.timing.tick_durations.clone();
                let frame_dur_ms = ts.timing.frame_duration_ms.max(1);
                match ts.video_codec {
                    TsVideoCodec::Mpeg2 => LegacyVideoState::TsMpeg2 {
                        demuxer,
                        reader: Mpeg2Reader::new(),
                        finished: false,
                        ready: VecDeque::new(),
                        emitted: 0,
                        tick_timescale,
                        tick_pts,
                        tick_durations,
                        frame_dur_ms,
                    },
                    TsVideoCodec::H264 => LegacyVideoState::TsH264 {
                        demuxer,
                        decoder: AnnexBH264StreamDecoder::new(ts.h264_max_reorder),
                        finished: false,
                        emitted: 0,
                        tick_timescale,
                        tick_pts,
                        tick_durations,
                        frame_dur_ms,
                    },
                }
            }
            LegacyIndex::TapeCapture(tape) => LegacyVideoState::TapeCapture {
                width: tape.width,
                height: tape.height,
                video_offset: tape.video_offset,
                frame_bytes: tape.frame_bytes,
                frame_count: tape.frame_count,
                next_idx: 0,
                frame_dur_ms: tape.timing.frame_duration_ms.max(1),
                buf: vec![0u8; tape.frame_bytes],
            },
        };
        Ok(Self { file, state })
    }

    pub fn into_file(self) -> File {
        self.file
    }

    pub fn next_frame(&mut self) -> R<Option<DecodedMp4VideoFrame>> {
        match &mut self.state {
            LegacyVideoState::Avi {
                width,
                height,
                top_down,
                bit_count,
                bitfields,
                fourcc_low,
                chunks,
                next_idx,
                frame_dur_ms,
                h264_decoder,
                h264_queue,
            } => {
                if let Some(f) = h264_queue.pop_front() {
                    return Ok(Some(f));
                }
                while *next_idx < chunks.len() {
                    let span = chunks[*next_idx].clone();
                    let idx = *next_idx;
                    *next_idx += 1;
                    let payload = read_exact_at(&mut self.file, span.offset, span.size as usize)?;
                    if payload.is_empty() {
                        continue;
                    }
                    let pts_ms = idx as u64 * *frame_dur_ms;
                    if matches!(fourcc_low.as_str(), "dvsd" | "dvhd" | "dv25" | "dv" | "dv  " | "cdvc")
                        || dv::is_iec_dv_frame(&payload)
                    {
                        let f = dv::decode_dv_frame_video(&payload)?;
                        return Ok(Some(DecodedMp4VideoFrame {
                            y: f.y,
                            u: f.u,
                            v: f.v,
                            pts_ms,
                            duration_ms: *frame_dur_ms,
                        }));
                    } else if matches!(fourcc_low.as_str(), "i420" | "iyuv" | "yv12") {
                        let ylen = (*width) * (*height);
                        let clen = (*width / 2) * (*height / 2);
                        if payload.len() < ylen + 2 * clen {
                            return Err("premiere_ingest: truncated planar YUV AVI frame".to_owned());
                        }
                        let (u, v) = if fourcc_low == "yv12" {
                            (
                                payload[ylen + clen..ylen + 2 * clen].to_vec(),
                                payload[ylen..ylen + clen].to_vec(),
                            )
                        } else {
                            (
                                payload[ylen..ylen + clen].to_vec(),
                                payload[ylen + clen..ylen + 2 * clen].to_vec(),
                            )
                        };
                        return Ok(Some(DecodedMp4VideoFrame {
                            y: payload[..ylen].to_vec(),
                            u,
                            v,
                            pts_ms,
                            duration_ms: *frame_dur_ms,
                        }));
                    } else if matches!(fourcc_low.as_str(), "yuy2" | "yuyv" | "uyvy") {
                        let (w, h) = (*width, *height);
                        let ylen = w * h;
                        let clen = (w / 2) * (h / 2);
                        if payload.len() < ylen * 2 {
                            return Err("premiere_ingest: truncated packed YUV AVI frame".to_owned());
                        }
                        let uyvy = fourcc_low == "uyvy";
                        let mut y = vec![16u8; ylen];
                        let mut u = vec![128u8; clen];
                        let mut v = vec![128u8; clen];
                        for row in 0..h {
                            for x2 in 0..w / 2 {
                                let p = (row * w + x2 * 2) * 2;
                                let (y0, cb, y1, cr) = if uyvy {
                                    (payload[p + 1], payload[p], payload[p + 3], payload[p + 2])
                                } else {
                                    (payload[p], payload[p + 1], payload[p + 2], payload[p + 3])
                                };
                                y[row * w + x2 * 2] = y0;
                                y[row * w + x2 * 2 + 1] = y1;
                                if row % 2 == 0 {
                                    u[(row / 2) * (w / 2) + x2] = cb;
                                    v[(row / 2) * (w / 2) + x2] = cr;
                                }
                            }
                        }
                        return Ok(Some(DecodedMp4VideoFrame {
                            y,
                            u,
                            v,
                            pts_ms,
                            duration_ms: *frame_dur_ms,
                        }));
                    } else if fourcc_low.is_empty()
                        || matches!(fourcc_low.as_str(), "dib" | "dib " | "rgb" | "rgb ")
                    {
                        let (w, h) = (*width, *height);
                        let effective_bpp = match *bit_count {
                            16 | 24 | 32 => *bit_count,
                            0 => {
                                if payload.len() >= w * 4 * h {
                                    32
                                } else if payload.len() >= ((w * 3 + 3) & !3) * h {
                                    24
                                } else if payload.len() >= ((w * 2 + 3) & !3) * h {
                                    16
                                } else {
                                    24
                                }
                            }
                            other => {
                                return Err(format!(
                                    "premiere_ingest: unsupported uncompressed AVI DIB bit depth {other}"
                                ));
                            }
                        };
                        let bytes_per_pixel = usize::from(effective_bpp / 8);
                        let stride = (w * bytes_per_pixel + 3) & !3;
                        if payload.len() < stride * h {
                            return Err("premiere_ingest: truncated uncompressed RGB AVI frame".to_owned());
                        }
                        let mut y = vec![16u8; w * h];
                        let mut u = vec![128u8; (w / 2) * (h / 2)];
                        let mut v = vec![128u8; (w / 2) * (h / 2)];
                        let read_rgb = |row_off: usize, x: usize| -> (f64, f64, f64) {
                            let p = row_off + x * bytes_per_pixel;
                            match effective_bpp {
                                16 => {
                                    let word = u32::from(u16::from_le_bytes([
                                        payload[p],
                                        payload[p + 1],
                                    ]));
                                    let [rm, gm, bm] =
                                        bitfields.unwrap_or([0x7C00, 0x03E0, 0x001F]);
                                    (
                                        f64::from(extract_dib_mask(word, rm)),
                                        f64::from(extract_dib_mask(word, gm)),
                                        f64::from(extract_dib_mask(word, bm)),
                                    )
                                }
                                32 => {
                                    if let Some([rm, gm, bm]) = *bitfields {
                                        let word = u32::from_le_bytes([
                                            payload[p],
                                            payload[p + 1],
                                            payload[p + 2],
                                            payload[p + 3],
                                        ]);
                                        (
                                            f64::from(extract_dib_mask(word, rm)),
                                            f64::from(extract_dib_mask(word, gm)),
                                            f64::from(extract_dib_mask(word, bm)),
                                        )
                                    } else {
                                        (
                                            f64::from(payload[p + 2]),
                                            f64::from(payload[p + 1]),
                                            f64::from(payload[p]),
                                        )
                                    }
                                }
                                _ => (
                                    f64::from(payload[p + 2]),
                                    f64::from(payload[p + 1]),
                                    f64::from(payload[p]),
                                ),
                            }
                        };
                        for row in 0..h {
                            let src_row = if *top_down {
                                row * stride
                            } else {
                                (h - 1 - row) * stride
                            };
                            for x in 0..w {
                                let (r, g, b) = read_rgb(src_row, x);
                                y[row * w + x] =
                                    (16.0 + (65.738 * r + 129.057 * g + 25.064 * b) / 256.0)
                                        .round()
                                        .clamp(0.0, 255.0) as u8;
                            }
                        }
                        for cy in 0..h / 2 {
                            let r0 = cy * 2;
                            let r1 = (r0 + 1).min(h - 1);
                            let src0 = if *top_down {
                                r0 * stride
                            } else {
                                (h - 1 - r0) * stride
                            };
                            let src1 = if *top_down {
                                r1 * stride
                            } else {
                                (h - 1 - r1) * stride
                            };
                            for cx in 0..w / 2 {
                                let x0 = cx * 2;
                                let x1 = (x0 + 1).min(w - 1);
                                let (r00, g00, b00) = read_rgb(src0, x0);
                                let (r01, g01, b01) = read_rgb(src0, x1);
                                let (r10, g10, b10) = read_rgb(src1, x0);
                                let (r11, g11, b11) = read_rgb(src1, x1);
                                let r = (r00 + r01 + r10 + r11) * 0.25;
                                let g = (g00 + g01 + g10 + g11) * 0.25;
                                let b = (b00 + b01 + b10 + b11) * 0.25;
                                let ci = cy * (w / 2) + cx;
                                u[ci] =
                                    (128.0 + (-37.945 * r - 74.494 * g + 112.439 * b) / 256.0)
                                        .round()
                                        .clamp(0.0, 255.0) as u8;
                                v[ci] =
                                    (128.0 + (112.439 * r - 94.154 * g - 18.285 * b) / 256.0)
                                        .round()
                                        .clamp(0.0, 255.0) as u8;
                            }
                        }
                        return Ok(Some(DecodedMp4VideoFrame {
                            y,
                            u,
                            v,
                            pts_ms,
                            duration_ms: *frame_dur_ms,
                        }));
                    } else if matches!(fourcc_low.as_str(), "apch" | "apcn" | "apcs" | "apco" | "ap4h" | "ap4x") {
                        let dec = prores::decode_prores_frame(&payload)?;
                        let (y, u, v) = dec.to_yuv420p_8bit();
                        return Ok(Some(DecodedMp4VideoFrame {
                            y,
                            u,
                            v,
                            pts_ms,
                            duration_ms: *frame_dur_ms,
                        }));
                    } else if matches!(fourcc_low.as_str(), "avdh" | "avdn" | "avds") {
                        let dec = dnxhr::decode_dnxhr_frame(&payload)?;
                        let (y, u, v) = dec.to_yuv420p_8bit();
                        return Ok(Some(DecodedMp4VideoFrame {
                            y,
                            u,
                            v,
                            pts_ms,
                            duration_ms: *frame_dur_ms,
                        }));
                    } else if matches!(fourcc_low.as_str(), "h264" | "avc1" | "x264") {
                        if h264_decoder.is_none() {
                            *h264_decoder = Some(BaselineH264Decoder::from_annexb(&payload)?);
                        }
                        let dec = h264_decoder.as_mut().unwrap();
                        for f in dec.decode_annexb_stream(&payload)? {
                            h264_queue.push_back(DecodedMp4VideoFrame {
                                y: f.y,
                                u: f.u,
                                v: f.v,
                                pts_ms,
                                duration_ms: *frame_dur_ms,
                            });
                        }
                        if let Some(f) = h264_queue.pop_front() {
                            return Ok(Some(f));
                        }
                    } else {
                        return Err(format!(
                            "premiere_ingest: AVI video codec {:?} has no built-in picture decoder",
                            fourcc_low
                        ));
                    }
                }
                Ok(None)
            }
            LegacyVideoState::Dv {
                frame_bytes,
                frame_count,
                next_idx,
                frame_dur_ms,
                buf,
            } => {
                if *next_idx >= *frame_count {
                    return Ok(None);
                }
                let off = (*next_idx as u64) * (*frame_bytes as u64);
                self.file
                    .seek(SeekFrom::Start(off))
                    .map_err(|e| format!("premiere_ingest: seek DV frame: {e}"))?;
                self.file
                    .read_exact(buf)
                    .map_err(|e| format!("premiere_ingest: read DV frame: {e}"))?;
                let dec = dv::decode_dv_frame_video(buf)?;
                let pts_ms = (*next_idx as u64) * (*frame_dur_ms);
                *next_idx += 1;
                Ok(Some(DecodedMp4VideoFrame {
                    y: dec.y,
                    u: dec.u,
                    v: dec.v,
                    pts_ms,
                    duration_ms: *frame_dur_ms,
                }))
            }
            LegacyVideoState::FlvH264 {
                tags,
                decoder,
                nal_len_size,
                decode_to_rank,
                reorder_buf,
                next_decode_idx,
                next_display_rank,
                first_pts_ms,
                scratch,
            } => {
                let total = tags.len();
                if *next_display_rank >= total {
                    return Ok(None);
                }
                while !reorder_buf.contains_key(next_display_rank) {
                    if *next_decode_idx >= total {
                        return Err("premiere_ingest: FLV video decoder returned fewer frames than tag table".to_owned());
                    }
                    let idx = *next_decode_idx;
                    *next_decode_idx += 1;
                    let tag = tags[idx];
                    self.file
                        .seek(SeekFrom::Start(tag.offset))
                        .map_err(|e| format!("premiere_ingest: seek FLV tag: {e}"))?;
                    scratch.resize(tag.size as usize, 0);
                    self.file
                        .read_exact(scratch)
                        .map_err(|e| format!("premiere_ingest: read FLV tag: {e}"))?;
                    let sample = normalize_flv_nal_len(scratch, *nal_len_size);
                    let f = decoder.decode_avcc_sample(&sample)?;
                    let rank = decode_to_rank[idx];
                    reorder_buf.insert(
                        rank,
                        DecodedMp4VideoFrame {
                            y: f.y,
                            u: f.u,
                            v: f.v,
                            pts_ms: tag.pts_ms.saturating_sub(*first_pts_ms),
                            duration_ms: 40,
                        },
                    );
                }
                let frame = reorder_buf.remove(next_display_rank);
                *next_display_rank += 1;
                Ok(frame)
            }
            LegacyVideoState::Mpeg2Ps {
                vobs,
                vob_idx,
                demuxer,
                reader,
                finished,
                ready,
                emitted,
                frame_dur_ms,
            } => {
                while ready.is_empty() {
                    if *finished {
                        return Ok(None);
                    }
                    if let Some(d) = demuxer.as_mut() {
                        match d.next_chunk()? {
                            Some(chunk) => {
                                if chunk.kind == EsKind::Video {
                                    reader.push(&chunk.data);
                                    for f in reader.next_pictures()? {
                                        let pts_ms = (*emitted as u64) * (*frame_dur_ms);
                                        *emitted += 1;
                                        ready.push_back(DecodedMp4VideoFrame {
                                            y: f.y,
                                            u: f.cb,
                                            v: f.cr,
                                            pts_ms,
                                            duration_ms: *frame_dur_ms,
                                        });
                                    }
                                }
                            }
                            None => {
                                *vob_idx += 1;
                                if let Some(next_vob) = vobs.get(*vob_idx) {
                                    *demuxer = Some(PsDemuxer::open(next_vob)?);
                                } else {
                                    *demuxer = None;
                                    *finished = true;
                                    reader.finish();
                                    for f in reader.next_pictures()? {
                                        let pts_ms = (*emitted as u64) * (*frame_dur_ms);
                                        *emitted += 1;
                                        ready.push_back(DecodedMp4VideoFrame {
                                            y: f.y,
                                            u: f.cb,
                                            v: f.cr,
                                            pts_ms,
                                            duration_ms: *frame_dur_ms,
                                        });
                                    }
                                }
                            }
                        }
                    } else {
                        *finished = true;
                        reader.finish();
                        for f in reader.next_pictures()? {
                            let pts_ms = (*emitted as u64) * (*frame_dur_ms);
                            *emitted += 1;
                            ready.push_back(DecodedMp4VideoFrame {
                                y: f.y,
                                u: f.cb,
                                v: f.cr,
                                pts_ms,
                                duration_ms: *frame_dur_ms,
                            });
                        }
                    }
                }
                Ok(ready.pop_front())
            }
            LegacyVideoState::Mpeg2Es {
                reader,
                finished,
                ready,
                emitted,
                frame_dur_ms,
                buf,
            } => {
                while ready.is_empty() {
                    if *finished {
                        return Ok(None);
                    }
                    let n = self
                        .file
                        .read(buf)
                        .map_err(|e| format!("premiere_ingest: read MPEG-2 ES: {e}"))?;
                    if n > 0 {
                        reader.push(&buf[..n]);
                    } else {
                        *finished = true;
                        reader.finish();
                    }
                    for f in reader.next_pictures()? {
                        let pts_ms = (*emitted as u64) * (*frame_dur_ms);
                        *emitted += 1;
                        ready.push_back(DecodedMp4VideoFrame {
                            y: f.y,
                            u: f.cb,
                            v: f.cr,
                            pts_ms,
                            duration_ms: *frame_dur_ms,
                        });
                    }
                }
                Ok(ready.pop_front())
            }
            LegacyVideoState::TsMpeg2 {
                demuxer,
                reader,
                finished,
                ready,
                emitted,
                tick_timescale,
                tick_pts,
                tick_durations,
                frame_dur_ms,
            } => {
                let ts_scale = u128::from((*tick_timescale).max(1));
                while ready.is_empty() {
                    if *finished {
                        return Ok(None);
                    }
                    match demuxer.next_chunk()? {
                        Some(chunk) => {
                            reader.push(&chunk.data);
                        }
                        None => {
                            *finished = true;
                            reader.finish();
                        }
                    }
                    for f in reader.next_pictures()? {
                        let idx = *emitted;
                        *emitted += 1;
                        let pts_ms = tick_pts
                            .get(idx)
                            .map(|&t| ((u128::from(t) * 1_000 + ts_scale / 2) / ts_scale) as u64)
                            .unwrap_or_else(|| idx as u64 * *frame_dur_ms);
                        let duration_ms = tick_durations
                            .get(idx)
                            .map(|&d| {
                                (((u128::from(d) * 1_000 + ts_scale / 2) / ts_scale) as u64).max(1)
                            })
                            .unwrap_or(*frame_dur_ms);
                        ready.push_back(DecodedMp4VideoFrame {
                            y: f.y,
                            u: f.cb,
                            v: f.cr,
                            pts_ms,
                            duration_ms,
                        });
                    }
                }
                Ok(ready.pop_front())
            }
            LegacyVideoState::TsH264 {
                demuxer,
                decoder,
                finished,
                emitted,
                tick_timescale,
                tick_pts,
                tick_durations,
                frame_dur_ms,
            } => {
                let ts_scale = u128::from((*tick_timescale).max(1));
                loop {
                    if let Some(f) = decoder.next_frame() {
                        let idx = *emitted;
                        *emitted += 1;
                        let pts_ms = tick_pts
                            .get(idx)
                            .map(|&t| ((u128::from(t) * 1_000 + ts_scale / 2) / ts_scale) as u64)
                            .unwrap_or_else(|| idx as u64 * *frame_dur_ms);
                        let duration_ms = tick_durations
                            .get(idx)
                            .map(|&d| {
                                (((u128::from(d) * 1_000 + ts_scale / 2) / ts_scale) as u64).max(1)
                            })
                            .unwrap_or(*frame_dur_ms);
                        return Ok(Some(DecodedMp4VideoFrame {
                            y: f.y,
                            u: f.u,
                            v: f.v,
                            pts_ms,
                            duration_ms,
                        }));
                    }
                    if *finished {
                        return Ok(None);
                    }
                    match demuxer.next_chunk()? {
                        Some(chunk) => {
                            decoder.push(&chunk.data)?;
                        }
                        None => {
                            *finished = true;
                            decoder.finish()?;
                        }
                    }
                }
            }
            LegacyVideoState::TapeCapture {
                width,
                height,
                video_offset,
                frame_bytes,
                frame_count,
                next_idx,
                frame_dur_ms,
                buf,
            } => {
                if *next_idx >= *frame_count {
                    return Ok(None);
                }
                let off = (*video_offset) + (*next_idx as u64) * (*frame_bytes as u64);
                self.file
                    .seek(SeekFrom::Start(off))
                    .map_err(|e| format!("premiere_ingest: seek DISCTAPE1 frame: {e}"))?;
                self.file
                    .read_exact(buf)
                    .map_err(|e| format!("premiere_ingest: read DISCTAPE1 frame: {e}"))?;
                let ylen = (*width) * (*height);
                let clen = (*width / 2) * (*height / 2);
                let pts_ms = (*next_idx as u64) * (*frame_dur_ms);
                *next_idx += 1;
                Ok(Some(DecodedMp4VideoFrame {
                    y: buf[..ylen].to_vec(),
                    u: buf[ylen..ylen + clen].to_vec(),
                    v: buf[ylen + clen..ylen + 2 * clen].to_vec(),
                    pts_ms,
                    duration_ms: *frame_dur_ms,
                }))
            }
        }
    }
}

fn normalize_flv_nal_len(sample: &[u8], nal_len_size: usize) -> Vec<u8> {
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

// ---------------------------------------------------------------------------
// Streaming Legacy Audio Decoder (feeds directly into stems::stream_one_track)
// ---------------------------------------------------------------------------

pub(crate) struct LegacyAudioStream {
    meta: AudioTrackMeta,
    kind: LegacyAudioStreamKind,
}

enum LegacyAudioStreamKind {
    AviPcm {
        chunks: Vec<AviChunkSpan>,
        chunk_idx: usize,
        byte_off: usize,
        format_tag: u16,
        bits_per_sample: u16,
        channels: usize,
    },
    AviAc3 {
        chunks: Vec<AviChunkSpan>,
        chunk_idx: usize,
        decoder: Ac3StreamDecoder,
        finished: bool,
    },
    AviMp2 {
        chunks: Vec<AviChunkSpan>,
        chunk_idx: usize,
        decoder: Mp2Decoder,
        pending: Vec<u8>,
    },
    AviMp3 {
        chunks: Vec<AviChunkSpan>,
        chunk_idx: usize,
        path: PathBuf,
    },
    AviAdtsAac {
        frames: Vec<Vec<u8>>,
        idx: usize,
        decoder: AacLcStreamDecoder,
    },
    Dv {
        pal: bool,
        frame_bytes: usize,
        frame_count: usize,
        track_idx: usize,
        next_frame: usize,
        buf: Vec<u8>,
    },
    FlvAac {
        tags: Vec<FlvAudioTag>,
        idx: usize,
        decoder: AacLcStreamDecoder,
    },
    FlvMp3 {
        tags: Vec<FlvAudioTag>,
        idx: usize,
        path: PathBuf,
    },
    FlvPcm {
        tags: Vec<FlvAudioTag>,
        idx: usize,
        bits_per_sample: u16,
        little_endian: bool,
    },
    PsTrack {
        vobs: Vec<PathBuf>,
        vob_idx: usize,
        demuxer: Option<PsDemuxer>,
        stream_id: u8,
        substream_id: Option<u8>,
        decoder: PsAudioDecoder,
        finished: bool,
    },
    TsTrack {
        demuxer: TsDemuxer,
        decoder: TsAudioDecoder,
        finished: bool,
    },
    TapeFloat32 {
        audio_offset: u64,
        channels: usize,
        total_frames: usize,
        emitted_frames: usize,
    },
}

enum PsAudioDecoder {
    Ac3(Ac3StreamDecoder),
    Mp2 { decoder: Mp2Decoder, pending: Vec<u8> },
    Lpcm { pending_byte: Option<u8> },
}

enum TsAudioDecoder {
    Ac3(Ac3StreamDecoder),
    Aac {
        decoder: AacLcStreamDecoder,
        pending: Vec<u8>,
    },
    Mp2 {
        decoder: Mp2Decoder,
        pending: Vec<u8>,
    },
    Lpcm {
        pending_byte: Option<u8>,
    },
}

impl LegacyAudioStream {
    pub fn open(index: &LegacyIndex, track_idx: usize, path: &Path, file: &mut File) -> R<Self> {
        match index {
            LegacyIndex::Avi(avi) => {
                let s = avi
                    .audio_streams
                    .get(track_idx)
                    .ok_or("premiere_ingest: AVI audio track index out of range")?;
                let channels = usize::from(s.channels.max(1));
                let sample_rate = s.sample_rate.max(1);
                let name = format!("Audio {}", track_idx + 1);
                let depth = if s.format_tag == 0x0001 && s.bits_per_sample >= 24 {
                    PcmDepth::Bits24
                } else {
                    PcmDepth::Bits16
                };
                match s.format_tag {
                    0x0001 | 0x0003 => Ok(Self {
                        meta: AudioTrackMeta {
                            name,
                            language: "und".to_owned(),
                            codec: "pcm".to_owned(),
                            depth,
                            sample_rate,
                            channels,
                            start_delay_ticks: 0,
                            start_delay_timescale: 1_000,
                            media_start_ticks: 0,
                            media_timescale: sample_rate,
                            start_delay_ms: 0,
                            max_packet_bytes: 64 * 1024,
                        },
                        kind: LegacyAudioStreamKind::AviPcm {
                            chunks: s.chunks.clone(),
                            chunk_idx: 0,
                            byte_off: 0,
                            format_tag: s.format_tag,
                            bits_per_sample: s.bits_per_sample,
                            channels,
                        },
                    }),
                    0x2000 => Ok(Self {
                        meta: AudioTrackMeta {
                            name,
                            language: "und".to_owned(),
                            codec: "ac-3".to_owned(),
                            depth: PcmDepth::Bits16,
                            sample_rate,
                            channels,
                            start_delay_ticks: 0,
                            start_delay_timescale: 1_000,
                            media_start_ticks: 0,
                            media_timescale: sample_rate,
                            start_delay_ms: 0,
                            max_packet_bytes: 64 * 1024,
                        },
                        kind: LegacyAudioStreamKind::AviAc3 {
                            chunks: s.chunks.clone(),
                            chunk_idx: 0,
                            decoder: Ac3StreamDecoder::new(),
                            finished: false,
                        },
                    }),
                    0x0050 => Ok(Self {
                        meta: AudioTrackMeta {
                            name,
                            language: "und".to_owned(),
                            codec: ".mp2".to_owned(),
                            depth: PcmDepth::Bits16,
                            sample_rate,
                            channels,
                            start_delay_ticks: 0,
                            start_delay_timescale: 1_000,
                            media_start_ticks: 0,
                            media_timescale: sample_rate,
                            start_delay_ms: 0,
                            max_packet_bytes: 64 * 1024,
                        },
                        kind: LegacyAudioStreamKind::AviMp2 {
                            chunks: s.chunks.clone(),
                            chunk_idx: 0,
                            decoder: Mp2Decoder::new(),
                            pending: Vec::new(),
                        },
                    }),
                    0x0055 => Ok(Self {
                        meta: AudioTrackMeta {
                            name,
                            language: "und".to_owned(),
                            codec: ".mp3".to_owned(),
                            depth: PcmDepth::Bits16,
                            sample_rate,
                            channels,
                            start_delay_ticks: 0,
                            start_delay_timescale: 1_000,
                            media_start_ticks: 0,
                            media_timescale: sample_rate,
                            start_delay_ms: 0,
                            max_packet_bytes: 64 * 1024,
                        },
                        kind: LegacyAudioStreamKind::AviMp3 {
                            chunks: s.chunks.clone(),
                            chunk_idx: 0,
                            path: path.to_path_buf(),
                        },
                    }),
                    0x00FF | 0x1610 | 0x706D => {
                        let mut raw = Vec::new();
                        for ch in &s.chunks {
                            raw.extend_from_slice(&read_exact_at(file, ch.offset, ch.size as usize)?);
                        }
                        let (sr, ch_cnt, _, frames) = split_adts_aac(&raw).ok_or_else(|| {
                            "premiere_ingest: AVI AAC audio track has no valid ADTS frames".to_owned()
                        })?;
                        let decoder = AacLcStreamDecoder::new(usize::from(ch_cnt), sr)?;
                        Ok(Self {
                            meta: AudioTrackMeta {
                                name,
                                language: "und".to_owned(),
                                codec: "aac".to_owned(),
                                depth: PcmDepth::Bits16,
                                sample_rate: sr,
                                channels: usize::from(ch_cnt),
                                start_delay_ticks: 0,
                                start_delay_timescale: 1_000,
                                media_start_ticks: 0,
                                media_timescale: sr,
                                start_delay_ms: 0,
                                max_packet_bytes: 16 * 1024,
                            },
                            kind: LegacyAudioStreamKind::AviAdtsAac {
                                frames,
                                idx: 0,
                                decoder,
                            },
                        })
                    }
                    other => Err(format!(
                        "premiere_ingest: AVI audio format tag 0x{other:04x} has no built-in decoder"
                    )),
                }
            }
            LegacyIndex::Dv(dv_idx) => Ok(Self {
                meta: AudioTrackMeta {
                    name: format!("DV Audio {}", track_idx + 1),
                    language: "und".to_owned(),
                    codec: "pcm".to_owned(),
                    depth: PcmDepth::Bits16,
                    sample_rate: dv_idx.audio_sample_rate,
                    channels: 2,
                    start_delay_ticks: 0,
                    start_delay_timescale: 1_000,
                    media_start_ticks: 0,
                    media_timescale: dv_idx.audio_sample_rate,
                    start_delay_ms: 0,
                    max_packet_bytes: dv_idx.frame_bytes,
                },
                kind: LegacyAudioStreamKind::Dv {
                    pal: dv_idx.pal,
                    frame_bytes: dv_idx.frame_bytes,
                    frame_count: dv_idx.frame_count,
                    track_idx,
                    next_frame: 0,
                    buf: vec![0u8; dv_idx.frame_bytes],
                },
            }),
            LegacyIndex::Flv(flv) => {
                if flv.audio_tracks.is_empty() {
                    return Err("premiere_ingest: FLV holds no audio track".into());
                }
                let a = flv
                    .audio_tracks
                    .get(track_idx)
                    .ok_or("premiere_ingest: FLV audio track out of range")?;
                let channels = usize::from(a.channels.max(1));
                let sample_rate = a.sample_rate.max(1);
                match a.sound_format {
                    10 => {
                        let (sr, ch) = if a.aac_config.len() >= 2 {
                            aac_lc::validate_aac_lc_config(&a.aac_config)?
                        } else {
                            (sample_rate, a.channels.max(1))
                        };
                        let decoder = AacLcStreamDecoder::new(usize::from(ch), sr)?;
                        Ok(Self {
                            meta: AudioTrackMeta {
                                name: a.name.clone(),
                                language: a.language.clone(),
                                codec: "aac".to_owned(),
                                depth: PcmDepth::Bits16,
                                sample_rate: sr,
                                channels: usize::from(ch),
                                start_delay_ticks: a.first_pts_ms,
                                start_delay_timescale: 1_000,
                                media_start_ticks: 0,
                                media_timescale: sr,
                                start_delay_ms: a.first_pts_ms,
                                max_packet_bytes: 16 * 1024,
                            },
                            kind: LegacyAudioStreamKind::FlvAac {
                                tags: a.tags.clone(),
                                idx: 0,
                                decoder,
                            },
                        })
                    }
                    2 => Ok(Self {
                        meta: AudioTrackMeta {
                            name: a.name.clone(),
                            language: a.language.clone(),
                            codec: ".mp3".to_owned(),
                            depth: PcmDepth::Bits16,
                            sample_rate,
                            channels,
                            start_delay_ticks: a.first_pts_ms,
                            start_delay_timescale: 1_000,
                            media_start_ticks: 0,
                            media_timescale: sample_rate,
                            start_delay_ms: a.first_pts_ms,
                            max_packet_bytes: 16 * 1024,
                        },
                        kind: LegacyAudioStreamKind::FlvMp3 {
                            tags: a.tags.clone(),
                            idx: 0,
                            path: path.to_path_buf(),
                        },
                    }),
                    0 | 3 => Ok(Self {
                        meta: AudioTrackMeta {
                            name: a.name.clone(),
                            language: a.language.clone(),
                            codec: "pcm".to_owned(),
                            depth: PcmDepth::Bits16,
                            sample_rate,
                            channels,
                            start_delay_ticks: a.first_pts_ms,
                            start_delay_timescale: 1_000,
                            media_start_ticks: 0,
                            media_timescale: sample_rate,
                            start_delay_ms: a.first_pts_ms,
                            max_packet_bytes: 64 * 1024,
                        },
                        kind: LegacyAudioStreamKind::FlvPcm {
                            tags: a.tags.clone(),
                            idx: 0,
                            bits_per_sample: a.bits_per_sample,
                            little_endian: a.sound_format == 3,
                        },
                    }),
                    other => Err(format!(
                        "premiere_ingest: FLV audio format {other} has no built-in decoder"
                    )),
                }
            }
            LegacyIndex::ProgramStream(ps) => {
                let tr = ps
                    .audio_tracks
                    .get(track_idx)
                    .ok_or("premiere_ingest: program stream audio track out of range")?;
                let decoder = match tr.codec {
                    "ac-3" => PsAudioDecoder::Ac3(Ac3StreamDecoder::new()),
                    ".mp2" => PsAudioDecoder::Mp2 {
                        decoder: Mp2Decoder::new(),
                        pending: Vec::new(),
                    },
                    "pcm" => PsAudioDecoder::Lpcm { pending_byte: None },
                    other => {
                        return Err(format!(
                            "premiere_ingest: program stream audio codec {other:?} is unsupported"
                        ));
                    }
                };
                let demuxer = ps
                    .vob_paths
                    .first()
                    .map(|p| PsDemuxer::open(p).map(PsDemuxer::all_audio))
                    .transpose()?;
                Ok(Self {
                    meta: AudioTrackMeta {
                        name: tr.name.clone(),
                        language: String::from_utf8_lossy(&tr.language).to_string(),
                        codec: tr.codec.to_owned(),
                        depth: PcmDepth::Bits16,
                        sample_rate: tr.sample_rate,
                        channels: usize::from(tr.channels),
                        start_delay_ticks: tr.first_pts_90k,
                        start_delay_timescale: 90_000,
                        media_start_ticks: 0,
                        media_timescale: tr.sample_rate,
                        start_delay_ms: (u128::from(tr.first_pts_90k) * 1_000 / 90_000) as u64,
                        max_packet_bytes: 64 * 1024,
                    },
                    kind: LegacyAudioStreamKind::PsTrack {
                        vobs: ps.vob_paths.clone(),
                        vob_idx: 0,
                        demuxer,
                        stream_id: tr.stream_id,
                        substream_id: tr.substream_id,
                        decoder,
                        finished: false,
                    },
                })
            }
            LegacyIndex::TransportStream(ts) => {
                let tr = ts
                    .audio_tracks
                    .get(track_idx)
                    .ok_or("premiere_ingest: transport stream audio track out of range")?;
                let delay_ms =
                    ((u128::from(tr.first_pts_90k) * 1_000 + 45_000) / 90_000) as u64;
                let meta = AudioTrackMeta {
                    name: tr.name.clone(),
                    language: String::from_utf8_lossy(&tr.language).to_string(),
                    codec: tr.codec_name.to_owned(),
                    depth: PcmDepth::Bits16,
                    sample_rate: tr.sample_rate,
                    channels: usize::from(tr.channels),
                    start_delay_ticks: tr.first_pts_90k,
                    start_delay_timescale: 90_000,
                    media_start_ticks: 0,
                    media_timescale: tr.sample_rate,
                    start_delay_ms: delay_ms,
                    max_packet_bytes: 64 * 1024,
                };
                let demuxer = TsDemuxer::open(path)?.only_pid(tr.pid);
                let decoder = match tr.codec {
                    TsCodec::Ac3 => TsAudioDecoder::Ac3(Ac3StreamDecoder::new()),
                    TsCodec::Aac => TsAudioDecoder::Aac {
                        decoder: AacLcStreamDecoder::new(
                            usize::from(tr.channels),
                            tr.sample_rate,
                        )?,
                        pending: Vec::new(),
                    },
                    TsCodec::MpegAudio => TsAudioDecoder::Mp2 {
                        decoder: Mp2Decoder::new(),
                        pending: Vec::new(),
                    },
                    TsCodec::Lpcm => TsAudioDecoder::Lpcm { pending_byte: None },
                    _ => return Err("premiere_ingest: unsupported TS audio codec".to_owned()),
                };
                Ok(Self {
                    meta,
                    kind: LegacyAudioStreamKind::TsTrack {
                        demuxer,
                        decoder,
                        finished: false,
                    },
                })
            }
            LegacyIndex::TapeCapture(tape) => Ok(Self {
                meta: AudioTrackMeta {
                    name: "Tape Audio".to_owned(),
                    language: "und".to_owned(),
                    codec: "pcm".to_owned(),
                    depth: PcmDepth::Bits24,
                    sample_rate: tape.audio_sample_rate,
                    channels: tape.audio_channels,
                    start_delay_ticks: 0,
                    start_delay_timescale: 1_000,
                    media_start_ticks: 0,
                    media_timescale: tape.audio_sample_rate,
                    start_delay_ms: 0,
                    max_packet_bytes: STREAM_BLOCK_FRAMES * tape.audio_channels * 4,
                },
                kind: LegacyAudioStreamKind::TapeFloat32 {
                    audio_offset: tape.audio_offset,
                    channels: tape.audio_channels,
                    total_frames: tape.sound_frames,
                    emitted_frames: 0,
                },
            }),
            LegacyIndex::Mpeg2Es(_) => {
                Err("premiere_ingest: MPEG-2 elementary stream carries no audio".to_owned())
            }
        }
    }
}

impl AudioChunkStream for LegacyAudioStream {
    fn metadata(&self) -> AudioTrackMeta {
        self.meta.clone()
    }

    fn next_chunk(&mut self, file: &mut File, out: &mut Vec<f32>) -> R<bool> {
        out.clear();
        match &mut self.kind {
            LegacyAudioStreamKind::AviPcm {
                chunks,
                chunk_idx,
                byte_off,
                format_tag,
                bits_per_sample,
                channels,
            } => {
                let bps_bytes = match (*format_tag, *bits_per_sample) {
                    (0x0003, _) => 4usize,
                    (_, 8) => 1,
                    (_, 24) => 3,
                    (_, 32) => 4,
                    _ => 2,
                };
                let frame_bytes = (*channels) * bps_bytes;
                let max_bytes = STREAM_BLOCK_FRAMES * frame_bytes;
                while *chunk_idx < chunks.len() && out.is_empty() {
                    let ch = &chunks[*chunk_idx];
                    let total = ch.size as usize;
                    if *byte_off >= total {
                        *chunk_idx += 1;
                        *byte_off = 0;
                        continue;
                    }
                    let rem = total - *byte_off;
                    let take = if rem > max_bytes {
                        (max_bytes / frame_bytes).max(1) * frame_bytes
                    } else {
                        rem
                    };
                    let raw = read_exact_at(file, ch.offset + *byte_off as u64, take)?;
                    *byte_off += take;
                    if *byte_off >= total {
                        *chunk_idx += 1;
                        *byte_off = 0;
                    }
                    match (*format_tag, *bits_per_sample) {
                        (0x0003, _) => {
                            for c in raw.chunks_exact(4) {
                                out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                            }
                        }
                        (_, 8) => {
                            for &b in &raw {
                                out.push((f32::from(b) - 128.0) / 128.0);
                            }
                        }
                        (_, 24) => {
                            for c in raw.chunks_exact(3) {
                                let v = ((i32::from(c[2] as i8)) << 16)
                                    | (i32::from(c[1]) << 8)
                                    | i32::from(c[0]);
                                out.push(v as f32 / 8_388_608.0);
                            }
                        }
                        (_, 32) => {
                            for c in raw.chunks_exact(4) {
                                out.push(
                                    i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32
                                        / 2_147_483_648.0,
                                );
                            }
                        }
                        _ => {
                            for c in raw.chunks_exact(2) {
                                out.push(f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0);
                            }
                        }
                    }
                }
                Ok(!out.is_empty())
            }
            LegacyAudioStreamKind::AviAc3 {
                chunks,
                chunk_idx,
                decoder,
                finished,
            } => {
                while out.is_empty() {
                    if *chunk_idx < chunks.len() {
                        let ch = &chunks[*chunk_idx];
                        *chunk_idx += 1;
                        let raw = read_exact_at(file, ch.offset, ch.size as usize)?;
                        decoder.decode_chunk(&raw, out)?;
                    } else if !*finished {
                        *finished = true;
                        decoder.finish()?;
                        return Ok(false);
                    } else {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            LegacyAudioStreamKind::AviMp2 {
                chunks,
                chunk_idx,
                decoder,
                pending,
            } => {
                while out.is_empty() {
                    if *chunk_idx >= chunks.len() {
                        return Ok(false);
                    }
                    let ch = &chunks[*chunk_idx];
                    *chunk_idx += 1;
                    let raw = read_exact_at(file, ch.offset, ch.size as usize)?;
                    pending.extend_from_slice(&raw);
                    let split = mp2::split_syncframes(pending);
                    if !split.frames.is_empty() {
                        for f in &split.frames {
                            let _ = decoder.decode_frame(f, out)?;
                        }
                        pending.drain(..split.consumed);
                    }
                }
                Ok(true)
            }
            LegacyAudioStreamKind::AviMp3 {
                chunks,
                chunk_idx,
                path,
            } => {
                while out.is_empty() {
                    if *chunk_idx >= chunks.len() {
                        return Ok(false);
                    }
                    let ch = &chunks[*chunk_idx];
                    *chunk_idx += 1;
                    let raw = read_exact_at(file, ch.offset, ch.size as usize)?;
                    let dec = mp3_dec::decode_mp3_bytes(&raw, path)?;
                    out.extend_from_slice(&dec.samples);
                }
                Ok(true)
            }
            LegacyAudioStreamKind::AviAdtsAac {
                frames,
                idx,
                decoder,
            } => {
                if *idx >= frames.len() {
                    return Ok(false);
                }
                decoder.decode_frame(&frames[*idx], out)?;
                *idx += 1;
                Ok(!out.is_empty())
            }
            LegacyAudioStreamKind::Dv {
                pal,
                frame_bytes,
                frame_count,
                track_idx,
                next_frame,
                buf,
            } => {
                while *next_frame < *frame_count && out.is_empty() {
                    let off = (*next_frame as u64) * (*frame_bytes as u64);
                    *next_frame += 1;
                    file.seek(SeekFrom::Start(off))
                        .map_err(|e| format!("premiere_ingest: seek DV audio: {e}"))?;
                    file.read_exact(buf)
                        .map_err(|e| format!("premiere_ingest: read DV audio: {e}"))?;
                    if let Some((_, tracks)) = dv::decode_dv_frame_audio(buf, *pal) {
                        if let Some(samples) = tracks.get(*track_idx) {
                            out.extend_from_slice(samples);
                        }
                    }
                }
                Ok(!out.is_empty())
            }
            LegacyAudioStreamKind::FlvAac { tags, idx, decoder } => {
                while *idx < tags.len() && out.is_empty() {
                    let tag = tags[*idx];
                    *idx += 1;
                    let raw = read_exact_at(file, tag.offset, tag.size as usize)?;
                    decoder.decode_frame(&raw, out)?;
                }
                Ok(!out.is_empty())
            }
            LegacyAudioStreamKind::FlvMp3 { tags, idx, path } => {
                while *idx < tags.len() && out.is_empty() {
                    let tag = tags[*idx];
                    *idx += 1;
                    let raw = read_exact_at(file, tag.offset, tag.size as usize)?;
                    let dec = mp3_dec::decode_mp3_bytes(&raw, path)?;
                    out.extend_from_slice(&dec.samples);
                }
                Ok(!out.is_empty())
            }
            LegacyAudioStreamKind::FlvPcm {
                tags,
                idx,
                bits_per_sample,
                little_endian,
            } => {
                while *idx < tags.len() && out.is_empty() {
                    let tag = tags[*idx];
                    *idx += 1;
                    let raw = read_exact_at(file, tag.offset, tag.size as usize)?;
                    if *bits_per_sample == 8 {
                        for &b in &raw {
                            out.push((f32::from(b) - 128.0) / 128.0);
                        }
                    } else if *little_endian {
                        for c in raw.chunks_exact(2) {
                            out.push(f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0);
                        }
                    } else {
                        for c in raw.chunks_exact(2) {
                            out.push(f32::from(i16::from_be_bytes([c[0], c[1]])) / 32768.0);
                        }
                    }
                }
                Ok(!out.is_empty())
            }
            LegacyAudioStreamKind::PsTrack {
                vobs,
                vob_idx,
                demuxer,
                stream_id,
                substream_id,
                decoder,
                finished,
            } => {
                while out.is_empty() {
                    if *finished {
                        return Ok(false);
                    }
                    if let Some(d) = demuxer.as_mut() {
                        match d.next_chunk()? {
                            Some(chunk) => {
                                if chunk.kind == EsKind::Audio
                                    && chunk.stream_id == *stream_id
                                    && chunk.substream_id == *substream_id
                                {
                                    match decoder {
                                        PsAudioDecoder::Ac3(dec) => {
                                            dec.decode_chunk(&chunk.data, out)?;
                                        }
                                        PsAudioDecoder::Mp2 {
                                            decoder: dec,
                                            pending,
                                        } => {
                                            pending.extend_from_slice(&chunk.data);
                                            let split = mp2::split_syncframes(pending);
                                            if !split.frames.is_empty() {
                                                for f in &split.frames {
                                                    let _ = dec.decode_frame(f, out)?;
                                                }
                                                pending.drain(..split.consumed);
                                            }
                                        }
                                        PsAudioDecoder::Lpcm { pending_byte } => {
                                            let mut pos = 0usize;
                                            if let Some(hi) = pending_byte.take() {
                                                if let Some(&lo) = chunk.data.first() {
                                                    out.push(
                                                        f32::from(i16::from_be_bytes([hi, lo]))
                                                            / 32768.0,
                                                    );
                                                    pos = 1;
                                                } else {
                                                    *pending_byte = Some(hi);
                                                }
                                            }
                                            let slice = &chunk.data[pos..];
                                            for pair in slice.chunks_exact(2) {
                                                out.push(
                                                    f32::from(i16::from_be_bytes([pair[0], pair[1]]))
                                                        / 32768.0,
                                                );
                                            }
                                            if slice.len() % 2 == 1 {
                                                *pending_byte = slice.last().copied();
                                            }
                                        }
                                    }
                                }
                            }
                            None => {
                                *vob_idx += 1;
                                if let Some(next_vob) = vobs.get(*vob_idx) {
                                    *demuxer = Some(PsDemuxer::open(next_vob)?.all_audio());
                                } else {
                                    *demuxer = None;
                                    *finished = true;
                                    if let PsAudioDecoder::Ac3(dec) = decoder {
                                        dec.finish()?;
                                    }
                                    return Ok(false);
                                }
                            }
                        }
                    } else {
                        *finished = true;
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            LegacyAudioStreamKind::TsTrack {
                demuxer,
                decoder,
                finished,
            } => {
                while out.is_empty() {
                    if let TsAudioDecoder::Aac {
                        decoder: dec,
                        pending,
                    } = decoder
                    {
                        if let Some(raw_au) = pop_next_adts_frame(pending) {
                            dec.decode_frame(&raw_au, out)?;
                            if !out.is_empty() {
                                return Ok(true);
                            }
                        }
                    }
                    if *finished {
                        return Ok(false);
                    }
                    match demuxer.next_chunk()? {
                        Some(chunk) => match decoder {
                            TsAudioDecoder::Ac3(dec) => {
                                dec.decode_chunk(&chunk.data, out)?;
                            }
                            TsAudioDecoder::Aac {
                                decoder: dec,
                                pending,
                            } => {
                                pending.extend_from_slice(&chunk.data);
                                if let Some(raw_au) = pop_next_adts_frame(pending) {
                                    dec.decode_frame(&raw_au, out)?;
                                }
                            }
                            TsAudioDecoder::Mp2 {
                                decoder: dec,
                                pending,
                            } => {
                                pending.extend_from_slice(&chunk.data);
                                let split = mp2::split_syncframes(pending);
                                if !split.frames.is_empty() {
                                    for f in &split.frames {
                                        let _ = dec.decode_frame(f, out)?;
                                    }
                                    pending.drain(..split.consumed);
                                }
                            }
                            TsAudioDecoder::Lpcm { pending_byte } => {
                                let mut pos = 0usize;
                                if let Some(hi) = pending_byte.take() {
                                    if let Some(&lo) = chunk.data.first() {
                                        out.push(
                                            f32::from(i16::from_be_bytes([hi, lo])) / 32768.0,
                                        );
                                        pos = 1;
                                    } else {
                                        *pending_byte = Some(hi);
                                    }
                                }
                                let slice = &chunk.data[pos..];
                                for pair in slice.chunks_exact(2) {
                                    out.push(
                                        f32::from(i16::from_be_bytes([pair[0], pair[1]])) / 32768.0,
                                    );
                                }
                                if slice.len() % 2 == 1 {
                                    *pending_byte = slice.last().copied();
                                }
                            }
                        },
                        None => {
                            *finished = true;
                            if let TsAudioDecoder::Ac3(dec) = decoder {
                                dec.finish()?;
                            }
                            if let TsAudioDecoder::Aac {
                                decoder: dec,
                                pending,
                            } = decoder
                            {
                                if let Some(raw_au) = pop_next_adts_frame(pending) {
                                    dec.decode_frame(&raw_au, out)?;
                                    if !out.is_empty() {
                                        return Ok(true);
                                    }
                                }
                            }
                            return Ok(false);
                        }
                    }
                }
                Ok(true)
            }
            LegacyAudioStreamKind::TapeFloat32 {
                audio_offset,
                channels,
                total_frames,
                emitted_frames,
            } => {
                if *emitted_frames >= *total_frames {
                    return Ok(false);
                }
                let take_frames = STREAM_BLOCK_FRAMES.min(*total_frames - *emitted_frames);
                let byte_off =
                    *audio_offset + (*emitted_frames as u64) * (*channels as u64) * 4;
                let raw = read_exact_at(file, byte_off, take_frames * (*channels) * 4)?;
                for c in raw.chunks_exact(4) {
                    out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
                *emitted_frames += take_frames;
                Ok(!out.is_empty())
            }
        }
    }
}
