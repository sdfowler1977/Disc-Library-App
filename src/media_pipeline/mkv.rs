//! Pure-Rust Matroska (EBML) container muxer and compressed video extractor.
//!
//! Writes playback-only Matroska (`.mkv` / `.mka`) files with zero provenance
//! elements (no `MuxingApp`, no `WritingApp`, no `DateUTC`, no segment title),
//! supporting optional H.264/HEVC video alongside one or more audio tracks
//! (`A_FLAC`, `A_AAC`, `A_OPUS`, `A_VORBIS`, `A_AC3`, `A_ALAC`, `A_PCM/FLOAT/IEEE`)
//! with explicit `FlagDefault`, `Language`, and `Name` track metadata.

use std::fs;
use std::path::Path;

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

fn elem_uint(id: u32, val: u64) -> Vec<u8> {
    let bytes = val.to_be_bytes();
    let first_nz = bytes.iter().position(|&b| b != 0).unwrap_or(7);
    elem(id, &bytes[first_nz..])
}

fn elem_f64(id: u32, val: f64) -> Vec<u8> {
    elem(id, &val.to_be_bytes())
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
    let end1 = end0.checked_add(lens[1]).ok_or("Vorbis header 1 overflow")?;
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
pub(crate) fn strip_hevc_non_playback_sei(sample: &[u8]) -> Vec<u8> {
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

/// Mux an optional video stream and one or more audio streams into a clean,
/// playback-only Matroska file at `target`.
pub fn write_mkv(
    target: &Path,
    video: Option<&MkvVideoTrack>,
    audio: &[MkvAudioTrack],
) -> Result<(), String> {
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

    // 2. Compute total segment duration in ms (TimestampScale = 1_000_000 ns = 1 ms)
    let mut total_dur_ms = 0u64;
    if let Some(v) = video {
        for pkt in &v.packets {
            total_dur_ms =
                total_dur_ms.max(pkt.timestamp_ms.saturating_add(pkt.duration_ms.max(1)));
        }
    }
    for a in audio {
        for pkt in &a.packets {
            total_dur_ms =
                total_dur_ms.max(pkt.timestamp_ms.saturating_add(pkt.duration_ms.max(1)));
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
        keyframe: bool,
        data: Vec<u8>,
    }
    let mut timeline: Vec<TaggedPacket> = Vec::new();
    let mut seq = 0usize;
    if let (Some(v), Some(vnum)) = (video, video_track_num) {
        let is_avc = v.codec_id == "V_MPEG4/ISO/AVC";
        let is_hevc = v.codec_id == "V_MPEGH/ISO/HEVC";
        // Monotonic decode clock for interleaving with audio so video packet
        // order is strictly preserved even when PTS carries B-frame reordering.
        let mut dts_ms = 0u64;
        for pkt in &v.packets {
            let cleaned = if is_avc {
                super::h264::strip_non_playback_sei(&pkt.data)
            } else if is_hevc {
                strip_hevc_non_playback_sei(&pkt.data)
            } else {
                pkt.data.clone()
            };
            timeline.push(TaggedPacket {
                track_num: vnum,
                is_video: true,
                mux_order_ms: dts_ms,
                seq,
                pts_ms: pkt.timestamp_ms,
                keyframe: pkt.keyframe,
                data: cleaned,
            });
            seq += 1;
            dts_ms = dts_ms.saturating_add(pkt.duration_ms.max(1));
        }
    }
    for (a, &anum) in audio.iter().zip(audio_track_nums.iter()) {
        let mut prev_ms = 0u64;
        for pkt in &a.packets {
            let order_ms = pkt.timestamp_ms.max(prev_ms);
            prev_ms = order_ms;
            timeline.push(TaggedPacket {
                track_num: anum,
                is_video: false,
                mux_order_ms: order_ms,
                seq,
                pts_ms: pkt.timestamp_ms,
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
        cluster_body.extend_from_slice(&build_simple_block(
            tp.track_num,
            delta as i16,
            tp.keyframe,
            &tp.data,
        ));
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
    fs::write(target, &file_bytes)
        .map_err(|e| format!("Cannot write Matroska output {}: {e}", target.display()))
}

// ---------------------------------------------------------------------------
// Compressed Matroska video track extractor (for lossless video passthrough)
// ---------------------------------------------------------------------------

pub(crate) fn read_vint_id(data: &[u8], pos: usize) -> Option<(u32, usize)> {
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

pub(crate) fn read_vint_size(data: &[u8], pos: usize) -> Option<(Option<u64>, usize)> {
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
pub(crate) fn find_unknown_ebml_end(id: u32, data: &[u8], start: usize, limit: usize) -> usize {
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

/// Extract compressed H.264/HEVC video packets directly from a Matroska file
/// without decoding or re-encoding pictures. Returns `Ok(None)` for audio-only
/// Matroska files.
pub fn extract_mkv_video(path: &Path) -> Result<Option<MkvVideoTrack>, String> {
    let data = fs::read(path).map_err(|e| format!("Cannot read Matroska source: {e}"))?;
    if data.len() < 4 || data[..4] != [0x1A, 0x45, 0xDF, 0xA3] {
        return Err("File is not a Matroska container".into());
    }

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
                            && matches!(
                                cid_str.as_str(),
                                "V_MPEG4/ISO/AVC" | "V_MPEGH/ISO/HEVC"
                            )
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
    for cluster in clusters {
        let mut base_ticks = 0u64;
        walk_ebml(cluster, |cid, body| {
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
                                let norm = normalize_nal_length_size(raw_frame, nal_len_size);
                                let cleaned = if is_avc {
                                    super::h264::strip_non_playback_sei(&norm)
                                } else if is_hevc {
                                    strip_hevc_non_playback_sei(&norm)
                                } else {
                                    norm
                                };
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

    if packets.is_empty() {
        return Ok(None);
    }

    let fps = if default_dur_ns > 0 {
        let rate = (1_000_000_000.0 / default_dur_ns as f64)
            .round()
            .clamp(1.0, 240.0) as u32;
        (rate, 1)
    } else if packets.len() > 1 {
        let min_ts = packets.iter().map(|p| p.timestamp_ms).min().unwrap_or(0);
        let max_ts = packets.iter().map(|p| p.timestamp_ms).max().unwrap_or(0);
        let span = max_ts.saturating_sub(min_ts).max(1);
        let rate = (((packets.len() - 1) as f64 * 1000.0) / span as f64)
            .round()
            .clamp(1.0, 240.0) as u32;
        (rate, 1)
    } else {
        (25, 1)
    };

    Ok(Some(MkvVideoTrack {
        codec_id,
        codec_private,
        width,
        height,
        fps,
        packets,
    }))
}

#[cfg(test)]
mod tests {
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
}
