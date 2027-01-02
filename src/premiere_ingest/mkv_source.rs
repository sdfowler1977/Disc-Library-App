//! File-backed streaming Matroska (`.mkv`) indexer and video frame decoder for
//! the ingest pipeline.
//!
//! Unlike full-file readers, this module scans EBML headers and block offsets
//! sequentially from disk so multi-gigabyte Matroska inputs never load compressed
//! media payloads into RAM, and decodes video frames on demand in presentation
//! order with bounded O(DPB) memory.

use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use crate::disc_mastering::aac_dec::DecodedMp4VideoFrame;
use crate::media_pipeline::{h264, hevc, prores};

use super::dnxhr;
use super::R;

/// One track described in a Matroska `Tracks` element.
#[derive(Debug, Clone)]
pub(crate) struct IndexedMkvTrack {
    pub track_number: u64,
    pub track_type: u64, // 1 = video, 2 = audio, 17 = subtitle
    pub codec_id: String,
    pub codec_private: Vec<u8>,
    pub language: [u8; 3],
    pub name: String,
    pub default_duration_ns: u64,
    pub codec_delay_ns: u64,
    pub width: u32,
    pub height: u32,
    pub sample_rate: u32,
    pub channels: u16,
    pub bit_depth: u32,
}

impl IndexedMkvTrack {
    pub fn is_video(&self) -> bool {
        self.track_type == 1
    }

    pub fn is_audio(&self) -> bool {
        self.track_type == 2
    }
}

/// One frame inside a Matroska `SimpleBlock` or `BlockGroup`, addressed by its
/// exact file offset and byte length so payloads are read on demand.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct IndexedMkvFrame {
    pub file_offset: u64,
    pub byte_len: u32,
    pub pts_ns: u64,
    pub duration_ns: Option<u64>,
    pub keyframe: bool,
}

/// File-backed index of a Matroska file's tracks and per-track frame locations.
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub(crate) struct MkvIndex {
    pub timestamp_scale_ns: u64,
    pub duration_ns: u64,
    pub tracks: Vec<IndexedMkvTrack>,
    pub frames_by_track: BTreeMap<u64, Vec<IndexedMkvFrame>>,
}

impl MkvIndex {
    /// Scan a Matroska file sequentially from disk without buffering media payloads.
    #[allow(dead_code)]
    pub fn open(path: &Path) -> R<Self> {
        let limit = super::resolve_mkv_metadata_limit(crate::memory_budget::shared_mode(), None);
        Self::open_with_limit(path, limit)
    }

    /// Scan a Matroska file sequentially from disk with an explicit per-element
    /// metadata read limit (`None` lifts the software limit, e.g. in YOLO mode).
    pub fn open_with_limit(path: &Path, metadata_limit_bytes: Option<u64>) -> R<Self> {
        let file =
            File::open(path).map_err(|e| format!("Cannot open Matroska {}: {e}", path.display()))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("Cannot stat Matroska {}: {e}", path.display()))?
            .len();
        let mut reader = BufReader::with_capacity(64 * 1024, file);

        let mut magic = [0u8; 4];
        reader
            .read_exact(&mut magic)
            .map_err(|e| format!("Cannot read Matroska header {}: {e}", path.display()))?;
        if magic != [0x1A, 0x45, 0xDF, 0xA3] {
            return Err(format!("{} is not a Matroska container", path.display()));
        }
        reader
            .seek(SeekFrom::Start(0))
            .map_err(|e| format!("Seek Matroska {}: {e}", path.display()))?;

        let mut timestamp_scale_ns = 1_000_000u64;
        let mut duration_raw = 0.0f64;
        let mut tracks = Vec::new();
        let mut frames_by_track: BTreeMap<u64, Vec<IndexedMkvFrame>> = BTreeMap::new();

        while let Some((id, size, data_pos)) = read_element_header(&mut reader, file_len)? {
            let elem_end = size
                .map(|s| data_pos.saturating_add(s).min(file_len))
                .unwrap_or(file_len);
            if id != 0x1853_8067 {
                reader
                    .seek(SeekFrom::Start(elem_end))
                    .map_err(|e| format!("Seek Matroska top-level element: {e}"))?;
                continue;
            }

            // Inside Segment (0x18538067)
            let mut cur = data_pos;
            while cur < elem_end {
                reader
                    .seek(SeekFrom::Start(cur))
                    .map_err(|e| format!("Seek Matroska segment child: {e}"))?;
                let Some((cid, csize, cdata)) = read_element_header(&mut reader, elem_end)? else {
                    break;
                };
                if cid == 0x1A45_DFA3 {
                    // Next concatenated EBML header terminates an unknown-size Segment.
                    break;
                }
                match cid {
                    0x1549_A966 => {
                        let cend = csize
                            .map(|s| cdata.saturating_add(s).min(elem_end))
                            .unwrap_or(elem_end);
                        let body =
                            read_exact_bounded(&mut reader, cend - cdata, metadata_limit_bytes)?;
                        parse_info(&body, &mut timestamp_scale_ns, &mut duration_raw);
                        cur = cend;
                    }
                    0x1654_AE6B => {
                        let cend = csize
                            .map(|s| cdata.saturating_add(s).min(elem_end))
                            .unwrap_or(elem_end);
                        let body =
                            read_exact_bounded(&mut reader, cend - cdata, metadata_limit_bytes)?;
                        tracks = parse_tracks(&body);
                        cur = cend;
                    }
                    0x1F43_B675 => {
                        let cluster_limit = csize
                            .map(|s| cdata.saturating_add(s).min(elem_end))
                            .unwrap_or(elem_end);
                        let next_pos = scan_cluster(
                            &mut reader,
                            cdata,
                            cluster_limit,
                            csize.is_none(),
                            timestamp_scale_ns,
                            metadata_limit_bytes,
                            &mut frames_by_track,
                        )?;
                        cur = next_pos;
                    }
                    _ => {
                        let Some(s) = csize else {
                            break;
                        };
                        cur = cdata.saturating_add(s).min(elem_end);
                    }
                }
            }
            break;
        }

        let max_pts_ns = frames_by_track
            .values()
            .flat_map(|list| list.iter())
            .map(|f| f.pts_ns.saturating_add(f.duration_ns.unwrap_or(0)))
            .max()
            .unwrap_or(0);
        let duration_ns = if duration_raw > 0.0 && duration_raw.is_finite() {
            ((duration_raw * timestamp_scale_ns as f64).round() as u64).max(max_pts_ns)
        } else {
            max_pts_ns
        };

        Ok(Self {
            timestamp_scale_ns,
            duration_ns,
            tracks,
            frames_by_track,
        })
    }

    pub fn video_track(&self) -> Option<&IndexedMkvTrack> {
        self.tracks.iter().find(|t| t.is_video())
    }

    pub fn audio_tracks(&self) -> impl Iterator<Item = &IndexedMkvTrack> {
        self.tracks.iter().filter(|t| t.is_audio())
    }

    pub fn track_frames(&self, track_number: u64) -> &[IndexedMkvFrame] {
        self.frames_by_track
            .get(&track_number)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Infer per-frame video durations (in nanoseconds) in presentation order.
    ///
    /// Explicit `BlockDuration` values are always preserved, and inter-frame
    /// timestamps (`next_pts - pts`) define every non-final frame. A final
    /// video frame without an explicit `BlockDuration` NEVER inherits the
    /// overall segment end (which would freeze the final picture whenever an
    /// audio track extends past the video); instead it uses the video track's
    /// `DefaultDuration` or the median observed inter-frame video interval.
    pub fn video_frame_durations_ns(
        &self,
        video: &IndexedMkvTrack,
        ordered_frames: &[IndexedMkvFrame],
    ) -> Vec<u64> {
        let n = ordered_frames.len();
        if n == 0 {
            return Vec::new();
        }
        let mut positive_deltas: Vec<u64> = Vec::with_capacity(n.saturating_sub(1));
        for w in ordered_frames.windows(2) {
            let d = w[1].pts_ns.saturating_sub(w[0].pts_ns);
            if d > 0 {
                positive_deltas.push(d);
            }
        }
        positive_deltas.sort_unstable();
        let median_delta_ns = if positive_deltas.is_empty() {
            None
        } else {
            Some(positive_deltas[positive_deltas.len() / 2])
        };
        let has_audio = self.audio_tracks().next().is_some();
        let inferred_final_ns = if video.default_duration_ns > 0 {
            video.default_duration_ns
        } else if let Some(med) = median_delta_ns {
            med
        } else if !has_audio {
            self.duration_ns
                .checked_sub(ordered_frames[n - 1].pts_ns)
                .filter(|&d| d > 0)
                .unwrap_or(40_000_000)
        } else {
            40_000_000
        };

        let mut out = Vec::with_capacity(n);
        for (rank, frame) in ordered_frames.iter().enumerate() {
            let dur_ns = frame
                .duration_ns
                .filter(|&d| d > 0)
                .or_else(|| {
                    ordered_frames
                        .get(rank + 1)
                        .map(|next| next.pts_ns.saturating_sub(frame.pts_ns))
                        .filter(|&d| d > 0)
                })
                .unwrap_or(inferred_final_ns);
            out.push(dur_ns);
        }
        out
    }
}

/// Read one indexed frame's raw payload bytes into `buf`.
pub(crate) fn read_frame_into(
    file: &mut File,
    frame: &IndexedMkvFrame,
    buf: &mut Vec<u8>,
) -> R<()> {
    file.seek(SeekFrom::Start(frame.file_offset))
        .map_err(|e| format!("Cannot seek Matroska frame: {e}"))?;
    buf.resize(frame.byte_len as usize, 0);
    file.read_exact(buf)
        .map_err(|e| format!("Cannot read Matroska frame: {e}"))
}

/// Read a slice of a frame's raw payload bytes directly from disk (for huge PCM frames).
pub(crate) fn read_frame_slice_into(
    file: &mut File,
    frame: &IndexedMkvFrame,
    offset_within_frame: usize,
    len: usize,
    buf: &mut Vec<u8>,
) -> R<()> {
    let end = offset_within_frame
        .checked_add(len)
        .filter(|&e| e <= frame.byte_len as usize)
        .ok_or_else(|| "Matroska frame slice out of bounds".to_owned())?;
    let _ = end;
    file.seek(SeekFrom::Start(
        frame.file_offset + offset_within_frame as u64,
    ))
    .map_err(|e| format!("Cannot seek Matroska frame slice: {e}"))?;
    buf.resize(len, 0);
    file.read_exact(buf)
        .map_err(|e| format!("Cannot read Matroska frame slice: {e}"))
}

/// Bounded O(DPB) streaming video decoder for Matroska sources.
pub(crate) struct MkvVideoStream {
    file: File,
    frames: Vec<IndexedMkvFrame>,
    nal_len_size: usize,
    decoder: MkvVideoDecoderState,
    display_timings: Vec<(u64, u64)>,
    next_decode_idx: usize,
    next_display_rank: usize,
    prefetched_first: Option<DecodedMp4VideoFrame>,
    scratch: Vec<u8>,
}

enum MkvVideoDecoderState {
    H264 {
        decoder: h264::BaselineH264Decoder,
        decode_to_rank: Vec<usize>,
        reorder_buf: BTreeMap<usize, (usize, usize, Vec<u8>, Vec<u8>, Vec<u8>)>,
    },
    Hevc {
        decoder: hevc::dec::HvccStreamDecoder,
        ready: VecDeque<hevc::dec::DecodedHevcFrame>,
        flushed: bool,
    },
    ProRes {
        rank_to_decode: Vec<usize>,
    },
    Dnxhr {
        rank_to_decode: Vec<usize>,
    },
    Vp8 {
        rank_to_decode: Vec<usize>,
    },
}

impl MkvVideoStream {
    /// Open a streaming presentation-ordered video decoder for a Matroska file.
    pub fn open(path: &Path, index: &MkvIndex) -> R<Self> {
        let video = index
            .video_track()
            .ok_or_else(|| format!("premiere_ingest: {} holds no picture track", path.display()))?;
        let frames = index.track_frames(video.track_number).to_vec();
        if frames.is_empty() {
            return Err(format!(
                "premiere_ingest: Matroska {} holds zero decodable pictures",
                path.display()
            ));
        }

        // Build presentation-order mapping matching `cfr::analyze_matroska_index`.
        let mut ordered: Vec<(u64, usize)> = frames
            .iter()
            .enumerate()
            .map(|(decode_idx, f)| (f.pts_ns, decode_idx))
            .collect();
        ordered.sort_by_key(|&(pts, idx)| (pts, idx));

        let first_pts = ordered.first().map_or(0, |p| p.0);
        let ordered_frames: Vec<IndexedMkvFrame> = ordered
            .iter()
            .map(|&(_, decode_idx)| frames[decode_idx])
            .collect();
        let durations_ns = index.video_frame_durations_ns(video, &ordered_frames);
        let mut decode_to_rank = vec![0usize; frames.len()];
        let mut rank_to_decode = Vec::with_capacity(frames.len());
        let mut display_timings = Vec::with_capacity(frames.len());
        for (rank, (&(pts_ns, decode_idx), &dur_ns)) in
            ordered.iter().zip(&durations_ns).enumerate()
        {
            decode_to_rank[decode_idx] = rank;
            rank_to_decode.push(decode_idx);
            let pts_ms = (pts_ns.saturating_sub(first_pts) + 500_000) / 1_000_000;
            let dur_ms = ((dur_ns + 500_000) / 1_000_000).max(1);
            display_timings.push((pts_ms, dur_ms));
        }

        let (decoder, nal_len_size) = build_mkv_video_decoder(video, decode_to_rank, rank_to_decode, path)?;
        let file =
            File::open(path).map_err(|e| format!("Cannot open Matroska {}: {e}", path.display()))?;

        let mut stream = Self {
            file,
            frames,
            nal_len_size,
            decoder,
            display_timings,
            next_decode_idx: 0,
            next_display_rank: 0,
            prefetched_first: None,
            scratch: Vec::new(),
        };

        let first_raw = stream
            .pull_next_raw()?
            .ok_or_else(|| "Matroska video decoder returned zero frames".to_owned())?;
        stream.next_display_rank = 1;
        let (pts0, dur0) = stream.display_timings.first().copied().unwrap_or((0, 40));
        stream.prefetched_first = Some(DecodedMp4VideoFrame {
            y: first_raw.2,
            u: first_raw.3,
            v: first_raw.4,
            pts_ms: pts0,
            duration_ms: dur0,
        });
        Ok(stream)
    }

    pub fn into_file(self) -> File {
        self.file
    }

    pub fn next_frame(&mut self) -> R<Option<DecodedMp4VideoFrame>> {
        if let Some(first) = self.prefetched_first.take() {
            return Ok(Some(first));
        }
        let Some((_w, _h, y, u, v)) = self.pull_next_raw()? else {
            return Ok(None);
        };
        let rank = self.next_display_rank;
        self.next_display_rank += 1;
        let (pts_ms, duration_ms) = self
            .display_timings
            .get(rank)
            .copied()
            .unwrap_or((rank as u64 * 40, 40));
        Ok(Some(DecodedMp4VideoFrame {
            y,
            u,
            v,
            pts_ms,
            duration_ms,
        }))
    }

    fn pull_next_raw(&mut self) -> R<Option<(usize, usize, Vec<u8>, Vec<u8>, Vec<u8>)>> {
        let total = self.frames.len();
        if self.next_display_rank >= total {
            return Ok(None);
        }
        match &mut self.decoder {
            MkvVideoDecoderState::H264 {
                decoder,
                decode_to_rank,
                reorder_buf,
            } => {
                while !reorder_buf.contains_key(&self.next_display_rank) {
                    if self.next_decode_idx >= total {
                        return Err(
                            "Matroska video decoder returned fewer frames than block table"
                                .to_owned(),
                        );
                    }
                    let idx = self.next_decode_idx;
                    self.next_decode_idx += 1;
                    let frame_meta = self.frames[idx];
                    read_frame_into(&mut self.file, &frame_meta, &mut self.scratch)?;
                    let sample = normalize_nal_length_size(&self.scratch, self.nal_len_size);
                    let f = decoder.decode_avcc_sample(&sample)?;
                    let rank = decode_to_rank[idx];
                    reorder_buf.insert(rank, (f.width, f.height, f.y, f.u, f.v));
                }
                Ok(reorder_buf.remove(&self.next_display_rank))
            }
            MkvVideoDecoderState::Hevc {
                decoder,
                ready,
                flushed,
            } => {
                while ready.is_empty() {
                    if self.next_decode_idx < total {
                        let idx = self.next_decode_idx;
                        self.next_decode_idx += 1;
                        let frame_meta = self.frames[idx];
                        read_frame_into(&mut self.file, &frame_meta, &mut self.scratch)?;
                        let sample = normalize_nal_length_size(&self.scratch, self.nal_len_size);
                        for frame in decoder.push_sample(&sample)? {
                            ready.push_back(frame);
                        }
                    } else if !*flushed {
                        *flushed = true;
                        for frame in decoder.flush() {
                            ready.push_back(frame);
                        }
                        if ready.is_empty() {
                            return Ok(None);
                        }
                    } else {
                        return Ok(None);
                    }
                }
                Ok(ready
                    .pop_front()
                    .map(|f| (f.width, f.height, f.y, f.u, f.v)))
            }
            MkvVideoDecoderState::ProRes { rank_to_decode } => {
                let idx = *rank_to_decode
                    .get(self.next_display_rank)
                    .ok_or_else(|| "Matroska ProRes display index out of range".to_owned())?;
                let frame_meta = self.frames[idx];
                read_frame_into(&mut self.file, &frame_meta, &mut self.scratch)?;
                let decoded = prores::decode_prores_frame(&self.scratch)?;
                let (y, u, v) = decoded.to_yuv420p_8bit();
                Ok(Some((decoded.width, decoded.height, y, u, v)))
            }
            MkvVideoDecoderState::Dnxhr { rank_to_decode } => {
                let idx = *rank_to_decode
                    .get(self.next_display_rank)
                    .ok_or_else(|| "Matroska DNxHR display index out of range".to_owned())?;
                let frame_meta = self.frames[idx];
                read_frame_into(&mut self.file, &frame_meta, &mut self.scratch)?;
                let decoded = dnxhr::decode_dnxhr_frame(&self.scratch)?;
                let (y, u, v) = decoded.to_yuv420p_8bit();
                Ok(Some((decoded.width, decoded.height, y, u, v)))
            }
            MkvVideoDecoderState::Vp8 { rank_to_decode } => {
                let idx = *rank_to_decode
                    .get(self.next_display_rank)
                    .ok_or_else(|| "Matroska VP8 display index out of range".to_owned())?;
                let frame_meta = self.frames[idx];
                read_frame_into(&mut self.file, &frame_meta, &mut self.scratch)?;
                let (w, h, y, u, v) =
                    crate::media_pipeline::vp8::decode_vp8_keyframe(&self.scratch)?;
                Ok(Some((w, h, y, u, v)))
            }
        }
    }
}

fn build_mkv_video_decoder(
    video: &IndexedMkvTrack,
    decode_to_rank: Vec<usize>,
    rank_to_decode: Vec<usize>,
    path: &Path,
) -> R<(MkvVideoDecoderState, usize)> {
    match video.codec_id.as_str() {
        "V_MPEG4/ISO/AVC" => {
            let mut avcc = video.codec_private.clone();
            let nal_len_size = if avcc.len() >= 5 && avcc[0] == 1 {
                let nls = usize::from((avcc[4] & 0x03) + 1);
                avcc[4] |= 0x03;
                nls
            } else {
                4
            };
            let decoder = h264::BaselineH264Decoder::from_avcc(&avcc)?;
            Ok((
                MkvVideoDecoderState::H264 {
                    decoder,
                    decode_to_rank,
                    reorder_buf: BTreeMap::new(),
                },
                nal_len_size,
            ))
        }
        "V_MPEGH/ISO/HEVC" => {
            let mut hvcc = video.codec_private.clone();
            let nal_len_size = if hvcc.len() >= 22 {
                let nls = usize::from((hvcc[21] & 0x03) + 1);
                hvcc[21] |= 0x03;
                nls
            } else {
                4
            };
            let decoder = hevc::dec::HvccStreamDecoder::from_hvcc(&hvcc)?;
            Ok((
                MkvVideoDecoderState::Hevc {
                    decoder,
                    ready: VecDeque::new(),
                    flushed: false,
                },
                nal_len_size,
            ))
        }
        "V_PRORES" => Ok((MkvVideoDecoderState::ProRes { rank_to_decode }, 4)),
        "V_DNXHR" | "V_DNXHD" => Ok((MkvVideoDecoderState::Dnxhr { rank_to_decode }, 4)),
        "V_VP8" => Ok((MkvVideoDecoderState::Vp8 { rank_to_decode }, 4)),
        "V_QUICKTIME" | "V_MS/VFW/FOURCC" => {
            let fourcc = extract_mkv_private_fourcc(&video.codec_id, &video.codec_private);
            match fourcc.as_deref() {
                Some("apch" | "apcn" | "apcs" | "apco" | "ap4h" | "ap4x") => {
                    Ok((MkvVideoDecoderState::ProRes { rank_to_decode }, 4))
                }
                Some("AVdh" | "AVdn" | "AVds") => Ok((MkvVideoDecoderState::Dnxhr { rank_to_decode }, 4)),
                other => Err(format!(
                    "premiere_ingest: unsupported Matroska video fourcc {:?} ({}) in {}",
                    other,
                    video.codec_id,
                    path.display()
                )),
            }
        }
        other => Err(format!(
            "premiere_ingest: unsupported Matroska video codec {:?} in {}",
            other,
            path.display()
        )),
    }
}

fn extract_mkv_private_fourcc(codec_id: &str, private: &[u8]) -> Option<String> {
    if codec_id == "V_QUICKTIME" && private.len() >= 8 {
        // QuickTime ImageDescription: 4-byte size + 4-byte fourcc
        if let Ok(s) = std::str::from_utf8(&private[4..8]) {
            return Some(s.to_owned());
        }
    }
    if codec_id == "V_MS/VFW/FOURCC" && private.len() >= 20 {
        // BITMAPINFOHEADER: biCompression is at offset 16..20
        if let Ok(s) = std::str::from_utf8(&private[16..20]) {
            return Some(s.to_owned());
        }
    }
    if private.len() >= 4 {
        if let Ok(s) = std::str::from_utf8(&private[..4]) {
            return Some(s.to_owned());
        }
    }
    None
}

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

// ---------------------------------------------------------------------------
// Streaming EBML scanner helpers
// ---------------------------------------------------------------------------

fn terminates_unknown_cluster(id: u32) -> bool {
    matches!(
        id,
        0x1A45_DFA3
            | 0x1853_8067
            | 0x1F43_B675
            | 0x114D_9B74
            | 0x1549_A966
            | 0x1654_AE6B
            | 0x1043_A770
            | 0x1C53_BB6B
            | 0x1254_C367
            | 0x1941_A469
    )
}

fn read_element_header(
    reader: &mut BufReader<File>,
    limit: u64,
) -> R<Option<(u32, Option<u64>, u64)>> {
    let mut pos = reader
        .stream_position()
        .map_err(|e| format!("Matroska position error: {e}"))?;
    // Skip any zero padding bytes between elements.
    loop {
        if pos >= limit {
            return Ok(None);
        }
        let mut first = [0u8; 1];
        if reader
            .read(&mut first)
            .map_err(|e| format!("Read Matroska EBML ID: {e}"))?
            == 0
        {
            return Ok(None);
        }
        if first[0] != 0 {
            let id_len = first[0].leading_zeros() as usize + 1;
            if id_len > 4 || pos + id_len as u64 > limit {
                return Ok(None);
            }
            let mut id = u32::from(first[0]);
            if id_len > 1 {
                let mut rest = [0u8; 3];
                reader
                    .read_exact(&mut rest[..id_len - 1])
                    .map_err(|e| format!("Read Matroska EBML ID bytes: {e}"))?;
                for &b in &rest[..id_len - 1] {
                    id = (id << 8) | u32::from(b);
                }
            }
            let size_pos = pos + id_len as u64;
            let Some((size, after_size)) = read_vint_size_stream(reader, size_pos, limit)? else {
                return Ok(None);
            };
            return Ok(Some((id, size, after_size)));
        }
        pos += 1;
    }
}

fn read_vint_size_stream(
    reader: &mut BufReader<File>,
    pos: u64,
    limit: u64,
) -> R<Option<(Option<u64>, u64)>> {
    if pos >= limit {
        return Ok(None);
    }
    let mut first = [0u8; 1];
    if reader
        .read(&mut first)
        .map_err(|e| format!("Read Matroska VINT size: {e}"))?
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
    let mask = if len == 8 { 0u8 } else { 0xFFu8 >> len };
    let mut val = u64::from(first[0] & mask);
    let mut all_ones = (first[0] & mask) == mask;
    if len > 1 {
        let mut rest = [0u8; 7];
        reader
            .read_exact(&mut rest[..len - 1])
            .map_err(|e| format!("Read Matroska VINT size bytes: {e}"))?;
        for &b in &rest[..len - 1] {
            if b != 0xFF {
                all_ones = false;
            }
            val = (val << 8) | u64::from(b);
        }
    }
    Ok(Some((
        if all_ones { None } else { Some(val) },
        pos + len as u64,
    )))
}

fn read_exact_bounded(
    reader: &mut BufReader<File>,
    len: u64,
    limit_bytes: Option<u64>,
) -> R<Vec<u8>> {
    if let Some(limit) = limit_bytes {
        if len > limit {
            return Err(format!(
                "Matroska metadata element ({len} bytes) exceeds configured {limit}-byte limit (raise mkv_metadata_limit_bytes, set it to 0, or use yolo mode)"
            ));
        }
    }
    let size = usize::try_from(len)
        .map_err(|_| "Matroska metadata element size overflow".to_owned())?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(size)
        .map_err(|_| format!("Matroska metadata element ({size} bytes) could not be allocated"))?;
    buf.resize(size, 0);
    reader
        .read_exact(&mut buf)
        .map_err(|e| format!("Read Matroska metadata: {e}"))?;
    Ok(buf)
}

#[allow(clippy::too_many_arguments)]
fn scan_cluster(
    reader: &mut BufReader<File>,
    start: u64,
    limit: u64,
    unknown_size: bool,
    timestamp_scale_ns: u64,
    metadata_limit_bytes: Option<u64>,
    frames_by_track: &mut BTreeMap<u64, Vec<IndexedMkvFrame>>,
) -> R<u64> {
    let mut cur = start;
    let mut cluster_ts_ticks = 0u64;
    while cur < limit {
        reader
            .seek(SeekFrom::Start(cur))
            .map_err(|e| format!("Seek Matroska cluster child: {e}"))?;
        let Some((id, size, data_pos)) = read_element_header(reader, limit)? else {
            return Ok(limit);
        };
        if unknown_size && terminates_unknown_cluster(id) {
            return Ok(cur);
        }
        let Some(sz) = size else {
            return Ok(limit);
        };
        let end = data_pos.saturating_add(sz).min(limit);
        match id {
            0xE7 => {
                let raw = read_exact_bounded(reader, end - data_pos, metadata_limit_bytes)?;
                cluster_ts_ticks = read_be_uint(&raw);
            }
            0xA3 => {
                index_block_from_stream(
                    reader,
                    data_pos,
                    end,
                    cluster_ts_ticks,
                    timestamp_scale_ns,
                    true,
                    None,
                    false,
                    frames_by_track,
                )?;
            }
            0xA0 => {
                // BlockGroup: scan children for Block (0xA1), BlockDuration (0x9B), ReferenceBlock (0xFB)
                let mut gcur = data_pos;
                let mut block_span: Option<(u64, u64)> = None;
                let mut block_dur_ticks: Option<u64> = None;
                let mut has_ref = false;
                while gcur < end {
                    reader
                        .seek(SeekFrom::Start(gcur))
                        .map_err(|e| format!("Seek Matroska BlockGroup child: {e}"))?;
                    let Some((gid, gsz, gdata)) = read_element_header(reader, end)? else {
                        break;
                    };
                    let Some(gsz) = gsz else {
                        break;
                    };
                    let gend = gdata.saturating_add(gsz).min(end);
                    match gid {
                        0xA1 => block_span = Some((gdata, gend)),
                        0x9B => {
                            let raw =
                                read_exact_bounded(reader, gend - gdata, metadata_limit_bytes)?;
                            block_dur_ticks = Some(read_be_uint(&raw));
                        }
                        0xFB => has_ref = true,
                        _ => {}
                    }
                    gcur = gend;
                }
                if let Some((bstart, bend)) = block_span {
                    reader
                        .seek(SeekFrom::Start(bstart))
                        .map_err(|e| format!("Seek Matroska Block: {e}"))?;
                    index_block_from_stream(
                        reader,
                        bstart,
                        bend,
                        cluster_ts_ticks,
                        timestamp_scale_ns,
                        false,
                        block_dur_ticks,
                        has_ref,
                        frames_by_track,
                    )?;
                }
            }
            _ => {}
        }
        cur = end;
    }
    Ok(cur)
}

#[allow(clippy::too_many_arguments)]
fn index_block_from_stream(
    reader: &mut BufReader<File>,
    block_start: u64,
    block_end: u64,
    cluster_ts_ticks: u64,
    timestamp_scale_ns: u64,
    is_simple: bool,
    group_dur_ticks: Option<u64>,
    has_ref: bool,
    frames_by_track: &mut BTreeMap<u64, Vec<IndexedMkvFrame>>,
) -> R<()> {
    let block_len = block_end.saturating_sub(block_start);
    if block_len < 4 {
        return Ok(());
    }
    // Read at most the first 256 bytes to parse the block header and lacing table
    // without touching the frame payload.
    let head_len = block_len.min(4096) as usize;
    let mut head = vec![0u8; head_len];
    reader
        .read_exact(&mut head)
        .map_err(|e| format!("Read Matroska block header: {e}"))?;

    let Some((track_num, mut at, _)) = read_vint_raw(&head, 0) else {
        return Ok(());
    };
    let Some(hdr) = head.get(at..at + 3) else {
        return Ok(());
    };
    let rel_ts = i16::from_be_bytes([hdr[0], hdr[1]]);
    let flags = hdr[2];
    let lacing = (flags >> 1) & 0x03;
    let keyframe = if is_simple {
        (flags & 0x80) != 0
    } else {
        !has_ref
    };
    at += 3;

    let abs_ticks = (i128::from(cluster_ts_ticks) + i128::from(rel_ts)).max(0) as u64;
    let base_pts_ns = abs_ticks.saturating_mul(timestamp_scale_ns);
    let group_dur_ns = group_dur_ticks.map(|d| d.saturating_mul(timestamp_scale_ns));

    if lacing == 0 {
        let payload_offset = block_start + at as u64;
        let payload_len = block_end.saturating_sub(payload_offset);
        if payload_len > 0 {
            if let Ok(len32) = u32::try_from(payload_len) {
                frames_by_track
                    .entry(track_num)
                    .or_default()
                    .push(IndexedMkvFrame {
                        file_offset: payload_offset,
                        byte_len: len32,
                        pts_ns: base_pts_ns,
                        duration_ns: group_dur_ns,
                        keyframe,
                    });
            }
        }
        return Ok(());
    }

    let Some(&lace_byte) = head.get(at) else {
        return Ok(());
    };
    let count = usize::from(lace_byte) + 1;
    at += 1;
    let mut lengths = Vec::with_capacity(count);
    match lacing {
        1 => {
            // Xiph lacing
            for _ in 0..count - 1 {
                let mut sz = 0usize;
                loop {
                    let Some(&b) = head.get(at) else {
                        return Ok(());
                    };
                    at += 1;
                    sz = sz.saturating_add(usize::from(b));
                    if b < 255 {
                        break;
                    }
                }
                lengths.push(sz as u64);
            }
        }
        2 => {
            // Fixed-size lacing
            let rem = block_end.saturating_sub(block_start + at as u64);
            if count == 0 || rem % (count as u64) != 0 {
                return Ok(());
            }
            lengths.resize(count - 1, rem / (count as u64));
        }
        3 => {
            // EBML lacing
            let Some((first, next, _)) = read_vint_raw(&head, at) else {
                return Ok(());
            };
            at = next;
            lengths.push(first);
            let mut prev = i128::from(first);
            for _ in 1..count - 1 {
                let Some((enc, next_pos, width)) = read_vint_raw(&head, at) else {
                    return Ok(());
                };
                at = next_pos;
                let bias = (1i128 << (7 * width - 1)) - 1;
                let sz = prev + i128::from(enc) - bias;
                if sz < 0 {
                    return Ok(());
                }
                lengths.push(sz as u64);
                prev = sz;
            }
        }
        _ => return Ok(()),
    }

    let payload_start = block_start + at as u64;
    let rem = block_end.saturating_sub(payload_start);
    let used: u64 = lengths.iter().copied().sum();
    if used > rem {
        return Ok(());
    }
    lengths.push(rem - used);

    let per_frame_dur = group_dur_ns.map(|d| (d / count as u64).max(1));
    let mut offset = payload_start;
    let list = frames_by_track.entry(track_num).or_default();
    for (idx, len) in lengths.into_iter().enumerate() {
        if len > 0 {
            if let Ok(len32) = u32::try_from(len) {
                let pts = base_pts_ns.saturating_add(
                    per_frame_dur
                        .unwrap_or(0)
                        .saturating_mul(idx as u64),
                );
                list.push(IndexedMkvFrame {
                    file_offset: offset,
                    byte_len: len32,
                    pts_ns: pts,
                    duration_ns: per_frame_dur,
                    keyframe: keyframe && idx == 0,
                });
            }
        }
        offset = offset.saturating_add(len);
    }
    Ok(())
}

fn parse_info(body: &[u8], timestamp_scale_ns: &mut u64, duration_raw: &mut f64) {
    walk_slice(body, |id, val| match id {
        0x2AD7_B1 => *timestamp_scale_ns = read_be_uint(val).max(1),
        0x4489 => *duration_raw = read_be_float(val),
        _ => {}
    });
}

fn parse_tracks(body: &[u8]) -> Vec<IndexedMkvTrack> {
    let mut tracks = Vec::new();
    walk_slice(body, |id, entry| {
        if id != 0xAE {
            return;
        }
        let mut tr = IndexedMkvTrack {
            track_number: 0,
            track_type: 0,
            codec_id: String::new(),
            codec_private: Vec::new(),
            language: *b"und",
            name: String::new(),
            default_duration_ns: 0,
            codec_delay_ns: 0,
            width: 0,
            height: 0,
            sample_rate: 48_000,
            channels: 2,
            bit_depth: 16,
        };
        walk_slice(entry, |eid, eval| match eid {
            0xD7 => tr.track_number = read_be_uint(eval),
            0x83 => tr.track_type = read_be_uint(eval),
            0x86 => {
                tr.codec_id = String::from_utf8_lossy(eval)
                    .trim_end_matches('\0')
                    .to_owned();
            }
            0x63A2 => tr.codec_private = eval.to_vec(),
            0x22B5_9C if eval.len() >= 3 => {
                tr.language = [eval[0], eval[1], eval[2]];
            }
            0x536E => {
                tr.name = String::from_utf8_lossy(eval)
                    .trim_end_matches('\0')
                    .to_owned();
            }
            0x23E3_83 => tr.default_duration_ns = read_be_uint(eval),
            0x56AA => tr.codec_delay_ns = read_be_uint(eval),
            0xE0 => walk_slice(eval, |vid, vval| match vid {
                0xB0 => tr.width = read_be_uint(vval) as u32,
                0xBA => tr.height = read_be_uint(vval) as u32,
                _ => {}
            }),
            0xE1 => walk_slice(eval, |aid, aval| match aid {
                0xB5 => {
                    let sr = read_be_float(aval).round();
                    if sr > 0.0 && sr.is_finite() {
                        tr.sample_rate = sr as u32;
                    }
                }
                0x9F => tr.channels = read_be_uint(aval).max(1) as u16,
                0x6264 => tr.bit_depth = read_be_uint(aval) as u32,
                _ => {}
            }),
            _ => {}
        });
        if tr.track_number > 0 {
            tracks.push(tr);
        }
    });
    tracks
}

fn walk_slice<'a>(data: &'a [u8], mut f: impl FnMut(u32, &'a [u8])) {
    let mut pos = 0usize;
    while pos < data.len() {
        while pos < data.len() && data[pos] == 0 {
            pos += 1;
        }
        if pos >= data.len() {
            break;
        }
        let Some((id, after_id)) = read_vint_id_slice(data, pos) else {
            break;
        };
        let Some((size, start)) = read_vint_size_slice(data, after_id) else {
            break;
        };
        let end = size
            .map(|s| start.saturating_add(s as usize).min(data.len()))
            .unwrap_or(data.len());
        f(id, &data[start..end]);
        pos = end;
    }
}

fn read_vint_id_slice(data: &[u8], pos: usize) -> Option<(u32, usize)> {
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

fn read_vint_size_slice(data: &[u8], pos: usize) -> Option<(Option<u64>, usize)> {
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

fn read_be_float(data: &[u8]) -> f64 {
    match data.len() {
        4 => f64::from(f32::from_be_bytes([data[0], data[1], data[2], data[3]])),
        8 => f64::from_be_bytes([
            data[0], data[1], data[2], data[3], data[4], data[5], data[6], data[7],
        ]),
        _ => 0.0,
    }
}
