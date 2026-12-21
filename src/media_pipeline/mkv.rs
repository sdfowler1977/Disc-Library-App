//! Pure-Rust Matroska (EBML) container muxer and compressed video extractor.
//!
//! Writes playback-only Matroska (`.mkv` / `.mka`) files with zero provenance
//! elements (no `MuxingApp`, no `WritingApp`, no `DateUTC`, no segment title),
//! supporting optional H.264/HEVC video alongside one or more audio tracks
//! (`A_FLAC`, `A_AAC`, `A_OPUS`, `A_VORBIS`, `A_AC3`, `A_ALAC`, `A_PCM/FLOAT/IEEE`)
//! with explicit `FlagDefault`, `Language`, and `Name` track metadata.

use std::fs;
use std::path::Path;

/// One video stream to mux into Matroska (compressed AVCC/HVCC samples).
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

/// One timestamped access unit in milliseconds.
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
            total_dur_ms = total_dur_ms.max(pkt.timestamp_ms.saturating_add(pkt.duration_ms.max(1)));
        }
    }
    for a in audio {
        for pkt in &a.packets {
            total_dur_ms = total_dur_ms.max(pkt.timestamp_ms.saturating_add(pkt.duration_ms.max(1)));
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

    // 5. Gather and chronologically sort all packets into Clusters
    struct TaggedPacket<'a> {
        track_num: u64,
        is_video: bool,
        pkt: &'a MkvPacket,
    }
    let mut timeline: Vec<TaggedPacket<'_>> = Vec::new();
    if let (Some(v), Some(vnum)) = (video, video_track_num) {
        for pkt in &v.packets {
            timeline.push(TaggedPacket {
                track_num: vnum,
                is_video: true,
                pkt,
            });
        }
    }
    for (a, &anum) in audio.iter().zip(audio_track_nums.iter()) {
        for pkt in &a.packets {
            timeline.push(TaggedPacket {
                track_num: anum,
                is_video: false,
                pkt,
            });
        }
    }
    timeline.sort_by_key(|tp| (tp.pkt.timestamp_ms, tp.track_num));

    let mut clusters_bytes = Vec::new();
    let mut cluster_body = Vec::new();
    let mut cluster_base: Option<u64> = None;

    for tp in timeline {
        let ts = tp.pkt.timestamp_ms;
        let need_new = match cluster_base {
            None => true,
            Some(base) => {
                ts.saturating_sub(base) >= 30_000
                    || (tp.is_video && tp.pkt.keyframe && ts > base && !cluster_body.is_empty())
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
        let rel = (ts.saturating_sub(base)).min(i16::MAX as u64) as i16;
        cluster_body.extend_from_slice(&build_simple_block(
            tp.track_num,
            rel,
            tp.pkt.keyframe,
            &tp.pkt.data,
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

fn read_vint_id(data: &[u8], pos: usize) -> Option<(u32, usize)> {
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

fn read_vint_size(data: &[u8], pos: usize) -> Option<(Option<u64>, usize)> {
    let first = *data.get(pos)?;
    if first == 0 {
        return None;
    }
    let len = first.leading_zeros() as usize + 1;
    if len > 8 || pos + len > data.len() {
        return None;
    }
    let mask = 0xFFu8 >> len;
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

fn read_be_uint(data: &[u8]) -> u64 {
    let mut v = 0u64;
    for &b in data.iter().take(8) {
        v = (v << 8) | u64::from(b);
    }
    v
}

fn walk_ebml<'a>(data: &'a [u8], mut f: impl FnMut(u32, &'a [u8])) {
    let mut pos = 0usize;
    while pos < data.len() {
        let Some((id, after_id)) = read_vint_id(data, pos) else {
            break;
        };
        let Some((size, start)) = read_vint_size(data, after_id) else {
            break;
        };
        let end = match size {
            Some(sz) => start.saturating_add(sz as usize).min(data.len()),
            None => data.len(),
        };
        f(id, &data[start..end]);
        pos = end;
    }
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
                            0x86 => cid_str = String::from_utf8_lossy(eval).into_owned(),
                            0x63A2 => cpriv = eval.to_vec(),
                            0x23E3_83 => ddur = read_be_uint(eval),
                            0xE0 => walk_ebml(eval, |vid, vval| match vid {
                                0xB0 => w = read_be_uint(vval) as u32,
                                0xBA => h = read_be_uint(vval) as u32,
                                _ => {}
                            }),
                            _ => {}
                        });
                        if ttype == 1 && matches!(cid_str.as_str(), "V_MPEG4/ISO/AVC" | "V_MPEGH/ISO/HEVC") {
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

    let frame_dur_ms = if default_dur_ns > 0 {
        (default_dur_ns / 1_000_000).max(1)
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
                let block_slice: Option<(&[u8], bool)> = if cid == 0xA3 {
                    Some((body, true))
                } else {
                    let mut blk = None;
                    walk_ebml(body, |bid, bval| {
                        if bid == 0xA1 {
                            blk = Some((bval, false));
                        }
                    });
                    blk
                };
                if let Some((blk, is_simple)) = block_slice {
                    if let Some((Some(tn), after_tn)) = read_vint_size(blk, 0) {
                        if tn == vnum && after_tn + 3 <= blk.len() {
                            let rel = i16::from_be_bytes([blk[after_tn], blk[after_tn + 1]]);
                            let flags = blk[after_tn + 2];
                            let lacing = (flags >> 1) & 3;
                            if lacing == 0 {
                                let abs_ticks = (base_ticks as i64 + i64::from(rel)).max(0) as u64;
                                let ts_ms = (abs_ticks.saturating_mul(ts_scale_ns)) / 1_000_000;
                                let keyframe = if is_simple {
                                    (flags & 0x80) != 0
                                } else {
                                    packets.is_empty()
                                };
                                packets.push(MkvPacket {
                                    timestamp_ms: ts_ms,
                                    duration_ms: frame_dur_ms,
                                    keyframe,
                                    data: blk[after_tn + 3..].to_vec(),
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
        let rate = (1_000_000_000.0 / default_dur_ns as f64).round().clamp(1.0, 240.0) as u32;
        (rate, 1)
    } else if packets.len() > 1 {
        let span = packets.last().unwrap().timestamp_ms.saturating_sub(packets[0].timestamp_ms).max(1);
        let rate = (((packets.len() - 1) as f64 * 1000.0) / span as f64).round().clamp(1.0, 240.0) as u32;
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
}
