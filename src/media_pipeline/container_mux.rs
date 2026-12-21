//! Pure-Rust multi-container video and audio muxers for restoration output.
//!
//! Writes genuine, specification-compliant containers with playback-only
//! headers (no tool signatures or provenance tags):
//! - ISO MP4 / M4V (`mp4`, `m4v`) and QuickTime (`mov`) via [`Mp4Writer`]
//! - Matroska (`mkv`) with H.264 (`V_MPEG4/ISO/AVC`) and AAC (`A_AAC`)
//! - WebM (`webm`) with VP8 (`V_VP8`) and Vorbis (`A_VORBIS`)
//! - MPEG Transport Stream (`ts`, `m2ts`) with Annex-B H.264 and ADTS AAC
//! - RIFF AVI (`avi`) with Annex-B H.264 and PCM 16-bit audio
//! - MPEG-2 Program Stream (`vob`, `mpg`, `mpeg`) with MPEG-2 video and DVD LPCM

use std::path::Path;

use super::aac::{AacEncoder, AacPcmStream};
use super::compute::ComputeTopology;
use super::h264::{H264EncoderConfig, RealH264Encoder};
use super::mp4::{AudioTrackSpec, Mp4Writer};
use super::types::{MediaTags, MemoryPolicy};
use super::vp8_vorbis::{encode_vorbis_stream, encode_vp8_keyframe};

type R<T> = Result<T, String>;

/// Planar 8-bit 4:2:0 frame input to the multi-container muxer.
pub struct MuxFrame<'a> {
    pub y: &'a [u8],
    pub cb: &'a [u8],
    pub cr: &'a [u8],
}

/// Decoded interleaved f32 audio track input to the multi-container muxer.
pub struct MuxAudio<'a> {
    pub name: &'a str,
    pub language: [u8; 3],
    pub sample_rate: u32,
    pub channels: usize,
    pub samples: &'a [f32],
}

/// Field layout carried into container headers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MuxFieldOrder {
    Unknown,
    Progressive,
    TopFieldFirst,
    BottomFieldFirst,
}

/// Output container format strictly matched by file extension.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputFormat {
    Mp4,
    Mov,
    Mkv,
    Webm,
    Ts,
    M2ts,
    Avi,
    Vob,
}

impl OutputFormat {
    /// Map a lowercase file extension (without leading dot) to a video container format.
    pub fn from_extension(ext: &str) -> Option<Self> {
        match ext {
            "mp4" | "m4v" => Some(Self::Mp4),
            "mov" => Some(Self::Mov),
            "mkv" => Some(Self::Mkv),
            "webm" => Some(Self::Webm),
            "ts" => Some(Self::Ts),
            "m2ts" => Some(Self::M2ts),
            "avi" => Some(Self::Avi),
            "vob" | "mpg" | "mpeg" => Some(Self::Vob),
            _ => None,
        }
    }
}

/// Encode and write planar 4:2:0 frames and audio tracks into the requested container format.
#[allow(clippy::too_many_arguments)]
pub fn write_container_format(
    path: &Path,
    format: OutputFormat,
    width: usize,
    height: usize,
    fps_num: u32,
    fps_den: u32,
    field_order: MuxFieldOrder,
    frames: &[MuxFrame<'_>],
    audio_tracks: &[MuxAudio<'_>],
) -> R<()> {
    if frames.is_empty() {
        return Err("The capture holds no pictures".into());
    }
    if width < 2 || height < 2 || width % 2 != 0 || height % 2 != 0 {
        return Err("Video pictures require even 4:2:0 geometry".into());
    }
    let fps_num = fps_num.max(1);
    let fps_den = fps_den.max(1);
    match format {
        OutputFormat::Mp4 => write_isobmff(path, false, width, height, fps_num, fps_den, field_order, frames, audio_tracks),
        OutputFormat::Mov => write_isobmff(path, true, width, height, fps_num, fps_den, field_order, frames, audio_tracks),
        OutputFormat::Mkv => write_mkv(path, width, height, fps_num, fps_den, field_order, frames, audio_tracks),
        OutputFormat::Webm => write_webm(path, width, height, fps_num, fps_den, field_order, frames, audio_tracks),
        OutputFormat::Ts => write_ts(path, false, width, height, fps_num, fps_den, frames, audio_tracks),
        OutputFormat::M2ts => write_ts(path, true, width, height, fps_num, fps_den, frames, audio_tracks),
        OutputFormat::Avi => write_avi(path, width, height, fps_num, fps_den, frames, audio_tracks),
        OutputFormat::Vob => write_vob(path, width, height, fps_num, fps_den, field_order, frames, audio_tracks),
    }
}

// --------------------------------------------------------- shared H.264 / AAC

struct CodedVideo {
    avcc_record: Vec<u8>,
    samples: Vec<(Vec<u8>, bool)>, // (avcc_sample, keyframe)
}

struct CodedAac {
    name: String,
    language: [u8; 3],
    sample_rate: u32,
    channels: u16,
    asc: [u8; 2],
    samples: Vec<(Vec<u8>, u32)>, // (raw aac frame, samples_per_channel)
}

fn encode_h264_frames(
    width: usize,
    height: usize,
    fps_num: u32,
    fps_den: u32,
    frames: &[MuxFrame<'_>],
) -> CodedVideo {
    let approx_fps = ((u64::from(fps_num) + u64::from(fps_den) / 2) / u64::from(fps_den)).max(1) as u32;
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut cfg = H264EncoderConfig::new(width, height, approx_fps, 5_000);
    cfg.fps_rational = Some((fps_num, fps_den));
    let mut encoder = RealH264Encoder::with_config(cfg);
    let avcc_record = encoder.avcc_record();
    let mut samples = Vec::with_capacity(frames.len());
    for (index, frame) in frames.iter().enumerate() {
        let pts = (index as u64 * 1_000_000 * u64::from(fps_den)) / u64::from(fps_num);
        let (pic, _) = encoder.encode_yuv420p(&topology, frame.y, frame.cb, frame.cr, pts, index == 0);
        samples.push((pic.avcc_sample, pic.keyframe));
    }
    for (pic, _) in encoder.flush_pictures(&topology) {
        samples.push((pic.avcc_sample, pic.keyframe));
    }
    CodedVideo { avcc_record, samples }
}

fn encode_aac_tracks(audio_tracks: &[MuxAudio<'_>]) -> Vec<CodedAac> {
    let mut out = Vec::new();
    for track in audio_tracks {
        if track.channels == 0 || track.samples.is_empty() {
            continue;
        }
        let rate = if track.sample_rate == 0 { 48_000 } else { track.sample_rate };
        let channels = (track.channels as u16).min(6);
        let encoder = AacEncoder::new(rate, channels, 192);
        let asc = encoder.audio_specific_config();
        let mut stream = AacPcmStream::new(encoder);
        let mut samples = Vec::new();
        for chunk in track.samples.chunks(track.channels * 4_096) {
            let pcm = interleave_i16(chunk, track.channels, usize::from(channels));
            for coded in stream.push(&pcm) {
                samples.push((coded.data, coded.samples_per_channel as u32));
            }
        }
        for coded in stream.finish() {
            samples.push((coded.data, coded.samples_per_channel as u32));
        }
        if !samples.is_empty() {
            out.push(CodedAac {
                name: if track.name.is_empty() { "Sound".to_string() } else { track.name.to_string() },
                language: track.language,
                sample_rate: rate,
                channels,
                asc,
                samples,
            });
        }
    }
    out
}

fn interleave_i16(samples: &[f32], src_ch: usize, dst_ch: usize) -> Vec<i16> {
    let frames = samples.len() / src_ch.max(1);
    let mut out = Vec::with_capacity(frames * dst_ch);
    for f in 0..frames {
        for c in 0..dst_ch {
            let s = samples[f * src_ch + c.min(src_ch - 1)];
            out.push((s.clamp(-1.0, 1.0) * 32_767.0).round() as i16);
        }
    }
    out
}

/// Extract SPS and PPS NAL units from an ISO `avcC` decoder configuration record.
fn avcc_param_sets(avcc: &[u8]) -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
    let mut sps = Vec::new();
    let mut pps = Vec::new();
    if avcc.len() < 7 {
        return (sps, pps);
    }
    let num_sps = (avcc[5] & 0x1F) as usize;
    let mut pos = 6usize;
    for _ in 0..num_sps {
        if pos + 2 > avcc.len() {
            return (sps, pps);
        }
        let len = u16::from_be_bytes([avcc[pos], avcc[pos + 1]]) as usize;
        pos += 2;
        if pos + len > avcc.len() {
            return (sps, pps);
        }
        sps.push(avcc[pos..pos + len].to_vec());
        pos += len;
    }
    if pos < avcc.len() {
        let num_pps = avcc[pos] as usize;
        pos += 1;
        for _ in 0..num_pps {
            if pos + 2 > avcc.len() {
                break;
            }
            let len = u16::from_be_bytes([avcc[pos], avcc[pos + 1]]) as usize;
            pos += 2;
            if pos + len > avcc.len() {
                break;
            }
            pps.push(avcc[pos..pos + len].to_vec());
            pos += len;
        }
    }
    (sps, pps)
}

/// Convert a 4-byte length-prefixed AVCC sample into an Annex-B access unit,
/// prepending SPS and PPS NAL units on keyframes.
fn avcc_sample_to_annexb(
    sample: &[u8],
    keyframe: bool,
    sps_list: &[Vec<u8>],
    pps_list: &[Vec<u8>],
    include_aud: bool,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(sample.len() + 64);
    if include_aud {
        out.extend_from_slice(&[0, 0, 0, 1, 0x09, 0xF0]);
    }
    if keyframe {
        for sps in sps_list {
            out.extend_from_slice(&[0, 0, 0, 1]);
            out.extend_from_slice(sps);
        }
        for pps in pps_list {
            out.extend_from_slice(&[0, 0, 0, 1]);
            out.extend_from_slice(pps);
        }
    }
    let mut pos = 0usize;
    while pos + 4 <= sample.len() {
        let len = u32::from_be_bytes([sample[pos], sample[pos + 1], sample[pos + 2], sample[pos + 3]]) as usize;
        pos += 4;
        if pos + len > sample.len() {
            break;
        }
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(&sample[pos..pos + len]);
        pos += len;
    }
    out
}

fn aac_sample_rate_index(rate: u32) -> u8 {
    match rate {
        96_000 => 0,
        88_200 => 1,
        64_000 => 2,
        48_000 => 3,
        44_100 => 4,
        32_000 => 5,
        24_000 => 6,
        22_050 => 7,
        16_000 => 8,
        12_000 => 9,
        11_025 => 10,
        8_000 => 11,
        _ => 3,
    }
}

fn wrap_adts_frame(raw_aac: &[u8], rate: u32, channels: u16) -> Vec<u8> {
    let frame_len = (7 + raw_aac.len()) as u16;
    let sr_idx = aac_sample_rate_index(rate);
    let ch = (channels as u8).min(7);
    let mut out = Vec::with_capacity(frame_len as usize);
    out.push(0xFF);
    out.push(0xF1); // MPEG-4, Layer 0, no CRC
    out.push(((1u8) << 6) | ((sr_idx & 0x0F) << 2) | ((ch >> 2) & 0x01)); // AAC-LC profile = 1
    out.push(((ch & 0x03) << 6) | ((frame_len >> 11) as u8 & 0x03));
    out.push(((frame_len >> 3) & 0xFF) as u8);
    out.push((((frame_len & 0x07) as u8) << 5) | 0x1F);
    out.push(0xFC);
    out.extend_from_slice(raw_aac);
    out
}

// --------------------------------------------------------- MP4 / M4V / MOV

#[allow(clippy::too_many_arguments)]
fn write_isobmff(
    path: &Path,
    quicktime: bool,
    width: usize,
    height: usize,
    fps_num: u32,
    fps_den: u32,
    field_order: MuxFieldOrder,
    frames: &[MuxFrame<'_>],
    audio_tracks: &[MuxAudio<'_>],
) -> R<()> {
    let coded_video = encode_h264_frames(width, height, fps_num, fps_den, frames);
    let coded_audio = encode_aac_tracks(audio_tracks);
    let approx_fps = ((u64::from(fps_num) + u64::from(fps_den) / 2) / u64::from(fps_den)).max(1) as u32;

    let mut movie = Mp4Writer::create(
        path,
        width as u32,
        height as u32,
        approx_fps,
        &MediaTags::default(),
        &[],
    )?;
    movie.set_quicktime(quicktime);
    movie.set_picture_rate(fps_num, fps_den)?;
    movie.set_video_config(coded_video.avcc_record);
    match field_order {
        MuxFieldOrder::TopFieldFirst => movie.set_field_order(2, 1),
        MuxFieldOrder::BottomFieldFirst => movie.set_field_order(2, 6),
        MuxFieldOrder::Progressive => movie.set_field_order(1, 0),
        MuxFieldOrder::Unknown => {}
    }

    for (sample, keyframe) in &coded_video.samples {
        movie.write_video_sample(sample, *keyframe)?;
    }

    for aac in &coded_audio {
        let track_id = movie.add_audio(AudioTrackSpec::aac(
            &aac.name,
            aac.language,
            aac.sample_rate,
            aac.channels,
            aac.asc,
        ));
        for (data, spf) in &aac.samples {
            movie.set_audio_frame_samples(track_id, *spf);
            movie.write_audio_sample(track_id, data)?;
        }
    }
    movie.finish()
}

// --------------------------------------------------------- EBML / MKV / WebM

fn ebml_vint_size(size: u64) -> Vec<u8> {
    if size < 0x7F {
        vec![0x80 | size as u8]
    } else if size < 0x3FFF {
        vec![0x40 | ((size >> 8) as u8), (size & 0xFF) as u8]
    } else if size < 0x1F_FFFF {
        vec![
            0x20 | ((size >> 16) as u8),
            ((size >> 8) & 0xFF) as u8,
            (size & 0xFF) as u8,
        ]
    } else if size < 0x0FFF_FFFF {
        vec![
            0x10 | ((size >> 24) as u8),
            ((size >> 16) & 0xFF) as u8,
            ((size >> 8) & 0xFF) as u8,
            (size & 0xFF) as u8,
        ]
    } else {
        let mut b = [0u8; 8];
        b[0] = 0x01;
        for i in 1..8 {
            b[i] = ((size >> (8 * (7 - i))) & 0xFF) as u8;
        }
        b.to_vec()
    }
}

fn ebml_elem(id: &[u8], payload: &[u8]) -> Vec<u8> {
    let sz = ebml_vint_size(payload.len() as u64);
    let mut out = Vec::with_capacity(id.len() + sz.len() + payload.len());
    out.extend_from_slice(id);
    out.extend_from_slice(&sz);
    out.extend_from_slice(payload);
    out
}

fn ebml_uint(id: &[u8], val: u64) -> Vec<u8> {
    let bytes = val.to_be_bytes();
    let first_nz = bytes.iter().position(|&b| b != 0).unwrap_or(7);
    ebml_elem(id, &bytes[first_nz..])
}

fn ebml_f64(id: &[u8], val: f64) -> Vec<u8> {
    ebml_elem(id, &val.to_be_bytes())
}

fn ebml_str(id: &[u8], s: &str) -> Vec<u8> {
    ebml_elem(id, s.as_bytes())
}

fn ebml_simple_block(track_num: u64, rel_ts: i16, keyframe: bool, payload: &[u8]) -> Vec<u8> {
    let tn = ebml_vint_size(track_num);
    let mut block = Vec::with_capacity(tn.len() + 3 + payload.len());
    block.extend_from_slice(&tn);
    block.extend_from_slice(&rel_ts.to_be_bytes());
    block.push(if keyframe { 0x80 } else { 0x00 });
    block.extend_from_slice(payload);
    ebml_elem(&[0xA3], &block)
}

struct EbmlPacket {
    track_num: u64,
    pts_ms: u64,
    keyframe: bool,
    data: Vec<u8>,
}

#[allow(clippy::too_many_arguments)]
fn build_ebml_container(
    doc_type: &str,
    doc_type_ver: u64,
    width: usize,
    height: usize,
    fps_num: u32,
    fps_den: u32,
    field_order: MuxFieldOrder,
    video_codec_id: &str,
    video_private: Option<&[u8]>,
    audio_entries: &[(u64, &str, &[u8], u32, u16, [u8; 3], &str)],
    mut packets: Vec<EbmlPacket>,
    duration_ms: f64,
) -> Vec<u8> {
    // EBML Header (playback-only)
    let mut hdr_body = Vec::new();
    hdr_body.extend_from_slice(&ebml_uint(&[0x42, 0x86], 1)); // EBMLVersion
    hdr_body.extend_from_slice(&ebml_uint(&[0x42, 0xF7], 1)); // EBMLReadVersion
    hdr_body.extend_from_slice(&ebml_uint(&[0x42, 0xF2], 4)); // EBMLMaxIDLength
    hdr_body.extend_from_slice(&ebml_uint(&[0x42, 0xF3], 8)); // EBMLMaxSizeLength
    hdr_body.extend_from_slice(&ebml_str(&[0x42, 0x82], doc_type));
    hdr_body.extend_from_slice(&ebml_uint(&[0x42, 0x87], doc_type_ver));
    hdr_body.extend_from_slice(&ebml_uint(&[0x42, 0x85], 2));
    let ebml_hdr = ebml_elem(&[0x1A, 0x45, 0xDF, 0xA3], &hdr_body);

    // Segment Info (TimestampScale = 1ms + Duration, zero tool tags)
    let mut info_body = Vec::new();
    info_body.extend_from_slice(&ebml_uint(&[0x2A, 0xD7, 0xB1], 1_000_000));
    if duration_ms > 0.0 {
        info_body.extend_from_slice(&ebml_f64(&[0x44, 0x89], duration_ms));
    }
    let info = ebml_elem(&[0x15, 0x49, 0xA9, 0x66], &info_body);

    // Tracks
    let default_dur_ns =
        (1_000_000_000u64 * u64::from(fps_den) + u64::from(fps_num) / 2) / u64::from(fps_num);
    let mut video_box = Vec::new();
    video_box.extend_from_slice(&ebml_uint(&[0xB0], width as u64)); // PixelWidth
    video_box.extend_from_slice(&ebml_uint(&[0xBA], height as u64)); // PixelHeight
    match field_order {
        MuxFieldOrder::TopFieldFirst => {
            video_box.extend_from_slice(&ebml_uint(&[0x9A], 1)); // FlagInterlaced = interlaced
            if doc_type == "matroska" {
                video_box.extend_from_slice(&ebml_uint(&[0x9D], 1)); // FieldOrder = TFF
            }
        }
        MuxFieldOrder::BottomFieldFirst => {
            video_box.extend_from_slice(&ebml_uint(&[0x9A], 1));
            if doc_type == "matroska" {
                video_box.extend_from_slice(&ebml_uint(&[0x9D], 6)); // FieldOrder = BFF
            }
        }
        MuxFieldOrder::Progressive => {
            video_box.extend_from_slice(&ebml_uint(&[0x9A], 2)); // progressive
        }
        MuxFieldOrder::Unknown => {}
    }

    let mut vtrack_body = Vec::new();
    vtrack_body.extend_from_slice(&ebml_uint(&[0xD7], 1)); // TrackNumber = 1
    vtrack_body.extend_from_slice(&ebml_uint(&[0x73, 0xC5], 1)); // TrackUID = 1
    vtrack_body.extend_from_slice(&ebml_uint(&[0x83], 1)); // TrackType = video
    vtrack_body.extend_from_slice(&ebml_uint(&[0x23, 0xE3, 0x83], default_dur_ns));
    vtrack_body.extend_from_slice(&ebml_str(&[0x86], video_codec_id));
    if let Some(priv_bytes) = video_private {
        vtrack_body.extend_from_slice(&ebml_elem(&[0x63, 0xA2], priv_bytes));
    }
    vtrack_body.extend_from_slice(&ebml_elem(&[0xE0], &video_box));
    let mut tracks_body = ebml_elem(&[0xAE], &vtrack_body);

    for &(tnum, codec_id, priv_bytes, rate, channels, lang, name) in audio_entries {
        let mut abox = Vec::new();
        abox.extend_from_slice(&ebml_f64(&[0xB5], f64::from(rate)));
        abox.extend_from_slice(&ebml_uint(&[0x9F], u64::from(channels)));

        let mut atrack = Vec::new();
        atrack.extend_from_slice(&ebml_uint(&[0xD7], tnum));
        atrack.extend_from_slice(&ebml_uint(&[0x73, 0xC5], tnum));
        atrack.extend_from_slice(&ebml_uint(&[0x83], 2)); // audio
        atrack.extend_from_slice(&ebml_str(&[0x86], codec_id));
        if !priv_bytes.is_empty() {
            atrack.extend_from_slice(&ebml_elem(&[0x63, 0xA2], priv_bytes));
        }
        let lang_str = std::str::from_utf8(&lang).unwrap_or("und");
        atrack.extend_from_slice(&ebml_str(&[0x22, 0xB5, 0x9C], lang_str));
        if !name.is_empty() {
            atrack.extend_from_slice(&ebml_str(&[0x53, 0x6E], name));
        }
        atrack.extend_from_slice(&ebml_elem(&[0xE1], &abox));
        tracks_body.extend_from_slice(&ebml_elem(&[0xAE], &atrack));
    }
    let tracks = ebml_elem(&[0x16, 0x54, 0xAE, 0x6B], &tracks_body);

    // Interleave packets by presentation timestamp, grouping into 5-second clusters
    packets.sort_by_key(|p| (p.pts_ms, p.track_num));
    let mut clusters_bytes = Vec::new();
    let mut idx = 0usize;
    while idx < packets.len() {
        let base_ts = packets[idx].pts_ms;
        let mut cbody = ebml_uint(&[0xE7], base_ts); // Cluster Timestamp
        while idx < packets.len() {
            let rel = packets[idx].pts_ms.saturating_sub(base_ts);
            if rel > 5_000 {
                break;
            }
            cbody.extend_from_slice(&ebml_simple_block(
                packets[idx].track_num,
                rel as i16,
                packets[idx].keyframe,
                &packets[idx].data,
            ));
            idx += 1;
        }
        clusters_bytes.extend_from_slice(&ebml_elem(&[0x1F, 0x43, 0xB6, 0x75], &cbody));
    }

    let mut seg_body = Vec::with_capacity(info.len() + tracks.len() + clusters_bytes.len());
    seg_body.extend_from_slice(&info);
    seg_body.extend_from_slice(&tracks);
    seg_body.extend_from_slice(&clusters_bytes);
    let segment = ebml_elem(&[0x18, 0x53, 0x80, 0x67], &seg_body);

    let mut out = Vec::with_capacity(ebml_hdr.len() + segment.len());
    out.extend_from_slice(&ebml_hdr);
    out.extend_from_slice(&segment);
    out
}

#[allow(clippy::too_many_arguments)]
fn write_mkv(
    path: &Path,
    width: usize,
    height: usize,
    fps_num: u32,
    fps_den: u32,
    field_order: MuxFieldOrder,
    frames: &[MuxFrame<'_>],
    audio_tracks: &[MuxAudio<'_>],
) -> R<()> {
    let coded_video = encode_h264_frames(width, height, fps_num, fps_den, frames);
    let coded_audio = encode_aac_tracks(audio_tracks);

    let mut packets = Vec::with_capacity(coded_video.samples.len() + 64);
    for (i, (sample, kf)) in coded_video.samples.into_iter().enumerate() {
        let pts_ms = (i as u64 * 1_000 * u64::from(fps_den)) / u64::from(fps_num);
        packets.push(EbmlPacket {
            track_num: 1,
            pts_ms,
            keyframe: kf,
            data: sample,
        });
    }
    let mut audio_entries = Vec::new();
    for (t_idx, aac) in coded_audio.iter().enumerate() {
        let tnum = (t_idx + 2) as u64;
        audio_entries.push((
            tnum,
            "A_AAC",
            &aac.asc[..],
            aac.sample_rate,
            aac.channels,
            aac.language,
            aac.name.as_str(),
        ));
        let mut sample_pos = 0u64;
        for (pkt, spf) in &aac.samples {
            let pts_ms = (sample_pos * 1_000) / u64::from(aac.sample_rate.max(1));
            packets.push(EbmlPacket {
                track_num: tnum,
                pts_ms,
                keyframe: true,
                data: pkt.clone(),
            });
            sample_pos += u64::from(*spf);
        }
    }
    let dur_ms = (frames.len() as f64 * 1_000.0 * f64::from(fps_den)) / f64::from(fps_num);
    let bytes = build_ebml_container(
        "matroska",
        4,
        width,
        height,
        fps_num,
        fps_den,
        field_order,
        "V_MPEG4/ISO/AVC",
        Some(&coded_video.avcc_record),
        &audio_entries,
        packets,
        dur_ms,
    );
    std::fs::write(path, bytes).map_err(|e| format!("Cannot write MKV output: {e}"))
}

#[allow(clippy::too_many_arguments)]
fn write_webm(
    path: &Path,
    width: usize,
    height: usize,
    fps_num: u32,
    fps_den: u32,
    field_order: MuxFieldOrder,
    frames: &[MuxFrame<'_>],
    audio_tracks: &[MuxAudio<'_>],
) -> R<()> {
    let mut packets = Vec::with_capacity(frames.len() + 64);
    for (i, frame) in frames.iter().enumerate() {
        let vp8 = encode_vp8_keyframe(frame.y, frame.cb, frame.cr, width, height, 12);
        let pts_ms = (i as u64 * 1_000 * u64::from(fps_den)) / u64::from(fps_num);
        packets.push(EbmlPacket {
            track_num: 1,
            pts_ms,
            keyframe: true,
            data: vp8,
        });
    }
    let mut coded_vorbis = Vec::new();
    for track in audio_tracks {
        if track.channels == 0 || track.samples.is_empty() {
            continue;
        }
        let rate = if track.sample_rate == 0 { 48_000 } else { track.sample_rate };
        let encoded = encode_vorbis_stream(track.samples, rate, track.channels)?;
        let name = if track.name.is_empty() { "Sound".to_string() } else { track.name.to_string() };
        coded_vorbis.push((name, track.language, rate, track.channels as u16, encoded));
    }
    let mut audio_entries = Vec::new();
    for (t_idx, (name, lang, rate, channels, vorb)) in coded_vorbis.iter().enumerate() {
        let tnum = (t_idx + 2) as u64;
        audio_entries.push((
            tnum,
            "A_VORBIS",
            vorb.codec_private.as_slice(),
            *rate,
            *channels,
            *lang,
            name.as_str(),
        ));
        for (p_idx, pkt) in vorb.packets.iter().enumerate() {
            let pts_ms = (p_idx as u64 * 128 * 1_000) / u64::from((*rate).max(1));
            packets.push(EbmlPacket {
                track_num: tnum,
                pts_ms,
                keyframe: true,
                data: pkt.clone(),
            });
        }
    }
    let dur_ms = (frames.len() as f64 * 1_000.0 * f64::from(fps_den)) / f64::from(fps_num);
    let bytes = build_ebml_container(
        "webm",
        2,
        width,
        height,
        fps_num,
        fps_den,
        field_order,
        "V_VP8",
        None,
        &audio_entries,
        packets,
        dur_ms,
    );
    std::fs::write(path, bytes).map_err(|e| format!("Cannot write WebM output: {e}"))
}

// --------------------------------------------------------- MPEG-TS / M2TS

fn mpeg_crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b) << 24;
        for _ in 0..8 {
            if (crc & 0x8000_0000) != 0 {
                crc = (crc << 1) ^ 0x04C1_1DB7;
            } else {
                crc <<= 1;
            }
        }
    }
    crc
}

fn encode_pes_pts(prefix: u8, pts_90k: u64) -> [u8; 5] {
    let p = pts_90k & 0x1_FFFF_FFFF;
    [
        (prefix << 4) | (((p >> 30) as u8 & 0x07) << 1) | 1,
        ((p >> 22) & 0xFF) as u8,
        (((p >> 15) as u8 & 0x7F) << 1) | 1,
        ((p >> 7) & 0xFF) as u8,
        (((p & 0x7F) as u8) << 1) | 1,
    ]
}

fn build_pes_packet(stream_id: u8, pts_90k: u64, payload: &[u8], unbounded: bool) -> Vec<u8> {
    let hdr_extra = 5usize; // PTS only
    let pes_len = if unbounded || payload.len() + 3 + hdr_extra > 0xFFFF {
        0u16
    } else {
        (payload.len() + 3 + hdr_extra) as u16
    };
    let mut out = Vec::with_capacity(9 + hdr_extra + payload.len());
    out.extend_from_slice(&[0x00, 0x00, 0x01, stream_id]);
    out.extend_from_slice(&pes_len.to_be_bytes());
    out.push(0x80); // marker bits '10'
    out.push(0x80); // PTS present
    out.push(hdr_extra as u8);
    out.extend_from_slice(&encode_pes_pts(0x02, pts_90k));
    out.extend_from_slice(payload);
    out
}

fn emit_ts_packet(out: &mut Vec<u8>, bdav: bool, arrival: &mut u32, pkt: &[u8; 188]) {
    if bdav {
        out.extend_from_slice(&(*arrival & 0x3FFF_FFFF).to_be_bytes());
        *arrival = arrival.wrapping_add(192);
    }
    out.extend_from_slice(pkt);
}

fn emit_psi_section(
    out: &mut Vec<u8>,
    bdav: bool,
    arrival: &mut u32,
    pid: u16,
    cc: &mut u8,
    section: &[u8],
) {
    let mut pkt = [0xFFu8; 188];
    pkt[0] = 0x47;
    pkt[1] = 0x40 | ((pid >> 8) as u8 & 0x1F);
    pkt[2] = (pid & 0xFF) as u8;
    pkt[3] = 0x10 | (*cc & 0x0F);
    *cc = (*cc + 1) & 0x0F;
    pkt[4] = 0x00; // pointer_field
    let take = section.len().min(183);
    pkt[5..5 + take].copy_from_slice(&section[..take]);
    emit_ts_packet(out, bdav, arrival, &pkt);
}

fn build_pat_section() -> Vec<u8> {
    let mut sec = vec![
        0x00, // table_id = PAT
        0xB0, 13, // section_length = 13
        0x00, 0x01, // transport_stream_id
        0xC1, // version 0, current_next = 1
        0x00, 0x00, // section_number, last_section_number
        0x00, 0x01, // program_number = 1
        0xE0 | 0x10, 0x00, // PMT PID = 0x1000
    ];
    let crc = mpeg_crc32(&sec);
    sec.extend_from_slice(&crc.to_be_bytes());
    sec
}

fn build_pmt_section(video_pid: u16, audio_specs: &[(u16, [u8; 3])]) -> Vec<u8> {
    let mut es_loop = Vec::new();
    // Video stream (H.264 = 0x1B)
    es_loop.push(0x1B);
    es_loop.push(0xE0 | ((video_pid >> 8) as u8 & 0x1F));
    es_loop.push((video_pid & 0xFF) as u8);
    es_loop.push(0xF0);
    es_loop.push(0x00);
    // Audio streams (ADTS AAC = 0x0F + ISO 639 language descriptor 0x0A)
    for &(apid, lang) in audio_specs {
        es_loop.push(0x0F);
        es_loop.push(0xE0 | ((apid >> 8) as u8 & 0x1F));
        es_loop.push((apid & 0xFF) as u8);
        es_loop.push(0xF0);
        es_loop.push(6); // descriptor length = 6
        es_loop.push(0x0A); // ISO 639 language descriptor
        es_loop.push(4);
        es_loop.extend_from_slice(&lang);
        es_loop.push(0x00); // audio_type = undefined
    }
    let sec_len = (9 + es_loop.len() + 4) as u16;
    let mut sec = vec![
        0x02, // table_id = PMT
        0xB0 | ((sec_len >> 8) as u8 & 0x0F),
        (sec_len & 0xFF) as u8,
        0x00, 0x01, // program_number = 1
        0xC1,
        0x00, 0x00,
        0xE0 | ((video_pid >> 8) as u8 & 0x1F),
        (video_pid & 0xFF) as u8, // PCR_PID = video_pid
        0xF0, 0x00, // program_info_length = 0
    ];
    sec.extend_from_slice(&es_loop);
    let crc = mpeg_crc32(&sec);
    sec.extend_from_slice(&crc.to_be_bytes());
    sec
}

fn emit_pes_as_ts(
    out: &mut Vec<u8>,
    bdav: bool,
    arrival: &mut u32,
    pid: u16,
    cc: &mut u8,
    pcr_90k: Option<u64>,
    pes: &[u8],
) {
    let mut pos = 0usize;
    let mut first = true;
    while pos < pes.len() {
        let mut pkt = [0xFFu8; 188];
        pkt[0] = 0x47;
        pkt[1] = (if first { 0x40 } else { 0x00 }) | ((pid >> 8) as u8 & 0x1F);
        pkt[2] = (pid & 0xFF) as u8;
        let rem = pes.len() - pos;
        let want_pcr = first && pcr_90k.is_some();
        if want_pcr {
            let pcr = pcr_90k.unwrap_or(0) & 0x1_FFFF_FFFF;
            let max_pay = 188 - 12; // 4 header + 1 af_len + 1 flags + 6 PCR = 12
            let pay_len = rem.min(max_pay);
            let stuff = max_pay - pay_len;
            pkt[3] = 0x30 | (*cc & 0x0F);
            pkt[4] = (7 + stuff) as u8;
            pkt[5] = 0x10; // PCR_flag
            pkt[6] = ((pcr >> 25) & 0xFF) as u8;
            pkt[7] = ((pcr >> 17) & 0xFF) as u8;
            pkt[8] = ((pcr >> 9) & 0xFF) as u8;
            pkt[9] = ((pcr >> 1) & 0xFF) as u8;
            pkt[10] = (((pcr & 1) as u8) << 7) | 0x7E;
            pkt[11] = 0x00;
            let start = 12 + stuff;
            pkt[start..start + pay_len].copy_from_slice(&pes[pos..pos + pay_len]);
            pos += pay_len;
        } else if rem >= 184 {
            pkt[3] = 0x10 | (*cc & 0x0F);
            pkt[4..188].copy_from_slice(&pes[pos..pos + 184]);
            pos += 184;
        } else {
            let af_len = 183 - rem;
            pkt[3] = 0x30 | (*cc & 0x0F);
            pkt[4] = af_len as u8;
            if af_len > 0 {
                pkt[5] = 0x00;
            }
            let start = 5 + af_len;
            pkt[start..start + rem].copy_from_slice(&pes[pos..pos + rem]);
            pos += rem;
        }
        *cc = (*cc + 1) & 0x0F;
        first = false;
        emit_ts_packet(out, bdav, arrival, &pkt);
    }
}

#[allow(clippy::too_many_arguments)]
fn write_ts(
    path: &Path,
    bdav: bool,
    width: usize,
    height: usize,
    fps_num: u32,
    fps_den: u32,
    frames: &[MuxFrame<'_>],
    audio_tracks: &[MuxAudio<'_>],
) -> R<()> {
    let coded_video = encode_h264_frames(width, height, fps_num, fps_den, frames);
    let coded_audio = encode_aac_tracks(audio_tracks);
    let (sps_list, pps_list) = avcc_param_sets(&coded_video.avcc_record);

    let video_pid = 0x0100u16;
    let audio_specs: Vec<(u16, [u8; 3])> = coded_audio
        .iter()
        .enumerate()
        .map(|(i, a)| (0x0101 + i as u16, a.language))
        .collect();
    let pat = build_pat_section();
    let pmt = build_pmt_section(video_pid, &audio_specs);

    // Collect (pts_90k, pid, is_video, is_keyframe, payload)
    struct TsUnit {
        pts: u64,
        pid: u16,
        stream_id: u8,
        keyframe: bool,
        payload: Vec<u8>,
    }
    let base_pts = 90_000u64;
    let mut units = Vec::with_capacity(coded_video.samples.len() + 64);
    for (i, (sample, kf)) in coded_video.samples.into_iter().enumerate() {
        let annexb = avcc_sample_to_annexb(&sample, kf, &sps_list, &pps_list, true);
        let pts = base_pts + (i as u64 * 90_000 * u64::from(fps_den)) / u64::from(fps_num);
        units.push(TsUnit {
            pts,
            pid: video_pid,
            stream_id: 0xE0,
            keyframe: kf,
            payload: annexb,
        });
    }
    for (i, aac) in coded_audio.iter().enumerate() {
        let apid = 0x0101 + i as u16;
        let mut spos = 0u64;
        for (pkt, spf) in &aac.samples {
            let adts = wrap_adts_frame(pkt, aac.sample_rate, aac.channels);
            let pts = base_pts + (spos * 90_000) / u64::from(aac.sample_rate.max(1));
            units.push(TsUnit {
                pts,
                pid: apid,
                stream_id: 0xC0 + (i as u8 & 0x1F),
                keyframe: false,
                payload: adts,
            });
            spos += u64::from(*spf);
        }
    }
    units.sort_by_key(|u| (u.pts, u.pid));

    let mut out = Vec::with_capacity(units.len() * 1024);
    let mut arrival = 0u32;
    let mut pat_cc = 0u8;
    let mut pmt_cc = 0u8;
    let mut video_cc = 0u8;
    let mut audio_ccs = vec![0u8; coded_audio.len()];

    for (u_idx, unit) in units.into_iter().enumerate() {
        if u_idx == 0 || (unit.pid == video_pid && unit.keyframe) {
            emit_psi_section(&mut out, bdav, &mut arrival, 0x0000, &mut pat_cc, &pat);
            emit_psi_section(&mut out, bdav, &mut arrival, 0x1000, &mut pmt_cc, &pmt);
        }
        let is_video = unit.pid == video_pid;
        let pes = build_pes_packet(unit.stream_id, unit.pts, &unit.payload, is_video);
        if is_video {
            emit_pes_as_ts(&mut out, bdav, &mut arrival, video_pid, &mut video_cc, Some(unit.pts), &pes);
        } else {
            let ai = (unit.pid - 0x0101) as usize;
            emit_pes_as_ts(&mut out, bdav, &mut arrival, unit.pid, &mut audio_ccs[ai], None, &pes);
        }
    }

    std::fs::write(path, out).map_err(|e| format!("Cannot write MPEG-TS output: {e}"))
}

// --------------------------------------------------------- RIFF AVI

fn riff_chunk(tag: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + body.len() + (body.len() & 1));
    out.extend_from_slice(tag);
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(body);
    if (body.len() & 1) == 1 {
        out.push(0);
    }
    out
}

fn riff_list(list_type: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut payload = Vec::with_capacity(4 + body.len());
    payload.extend_from_slice(list_type);
    payload.extend_from_slice(body);
    riff_chunk(b"LIST", &payload)
}

#[allow(clippy::too_many_arguments)]
fn write_avi(
    path: &Path,
    width: usize,
    height: usize,
    fps_num: u32,
    fps_den: u32,
    frames: &[MuxFrame<'_>],
    audio_tracks: &[MuxAudio<'_>],
) -> R<()> {
    let coded_video = encode_h264_frames(width, height, fps_num, fps_den, frames);
    let (sps_list, pps_list) = avcc_param_sets(&coded_video.avcc_record);
    let video_chunks: Vec<(Vec<u8>, bool)> = coded_video
        .samples
        .iter()
        .map(|(s, kf)| (avcc_sample_to_annexb(s, *kf, &sps_list, &pps_list, false), *kf))
        .collect();

    // Prepare uncompressed PCM 16-bit LE audio streams for every non-empty track
    struct AviPcm {
        rate: u32,
        channels: u16,
        pcm_bytes: Vec<u8>,
    }
    let mut avi_audio = Vec::new();
    for track in audio_tracks {
        if track.channels == 0 || track.samples.is_empty() {
            continue;
        }
        let rate = if track.sample_rate == 0 { 48_000 } else { track.sample_rate };
        let ch = (track.channels as u16).min(6);
        let i16s = interleave_i16(track.samples, track.channels, usize::from(ch));
        let mut bytes = Vec::with_capacity(i16s.len() * 2);
        for s in i16s {
            bytes.extend_from_slice(&s.to_le_bytes());
        }
        avi_audio.push(AviPcm { rate, channels: ch, pcm_bytes: bytes });
    }

    let n_streams = 1 + avi_audio.len();
    let us_per_frame = ((1_000_000u64 * u64::from(fps_den)) / u64::from(fps_num)).max(1) as u32;
    let total_frames = video_chunks.len() as u32;

    // avih (56 bytes)
    let mut avih = Vec::with_capacity(56);
    avih.extend_from_slice(&us_per_frame.to_le_bytes()); // dwMicroSecPerFrame
    avih.extend_from_slice(&0u32.to_le_bytes()); // dwMaxBytesPerSec
    avih.extend_from_slice(&0u32.to_le_bytes()); // dwPaddingGranularity
    avih.extend_from_slice(&0x0000_0010u32.to_le_bytes()); // AVIF_HASINDEX
    avih.extend_from_slice(&total_frames.to_le_bytes()); // dwTotalFrames
    avih.extend_from_slice(&0u32.to_le_bytes()); // dwInitialFrames
    avih.extend_from_slice(&(n_streams as u32).to_le_bytes()); // dwStreams
    avih.extend_from_slice(&0u32.to_le_bytes()); // dwSuggestedBufferSize
    avih.extend_from_slice(&(width as u32).to_le_bytes());
    avih.extend_from_slice(&(height as u32).to_le_bytes());
    avih.extend_from_slice(&[0u8; 16]); // dwReserved

    // Video strl
    let mut vstrh = Vec::with_capacity(56);
    vstrh.extend_from_slice(b"vids");
    vstrh.extend_from_slice(b"H264");
    vstrh.extend_from_slice(&0u32.to_le_bytes()); // flags
    vstrh.extend_from_slice(&0u32.to_le_bytes()); // priority/lang
    vstrh.extend_from_slice(&0u32.to_le_bytes()); // initial frames
    vstrh.extend_from_slice(&fps_den.to_le_bytes()); // dwScale
    vstrh.extend_from_slice(&fps_num.to_le_bytes()); // dwRate
    vstrh.extend_from_slice(&0u32.to_le_bytes()); // dwStart
    vstrh.extend_from_slice(&total_frames.to_le_bytes()); // dwLength
    vstrh.extend_from_slice(&0u32.to_le_bytes()); // dwSuggestedBufferSize
    vstrh.extend_from_slice(&0u32.to_le_bytes()); // dwQuality
    vstrh.extend_from_slice(&0u32.to_le_bytes()); // dwSampleSize
    vstrh.extend_from_slice(&0u16.to_le_bytes()); // rcFrame left
    vstrh.extend_from_slice(&0u16.to_le_bytes()); // top
    vstrh.extend_from_slice(&(width as u16).to_le_bytes());
    vstrh.extend_from_slice(&(height as u16).to_le_bytes());

    let mut vstrf = Vec::with_capacity(40);
    vstrf.extend_from_slice(&40u32.to_le_bytes()); // biSize
    vstrf.extend_from_slice(&(width as i32).to_le_bytes());
    vstrf.extend_from_slice(&(height as i32).to_le_bytes());
    vstrf.extend_from_slice(&1u16.to_le_bytes()); // biPlanes
    vstrf.extend_from_slice(&24u16.to_le_bytes()); // biBitCount
    vstrf.extend_from_slice(b"H264"); // biCompression
    vstrf.extend_from_slice(&((width * height * 3) as u32).to_le_bytes());
    vstrf.extend_from_slice(&[0u8; 16]);

    let mut vstrl_body = riff_chunk(b"strh", &vstrh);
    vstrl_body.extend_from_slice(&riff_chunk(b"strf", &vstrf));

    let mut hdrl_body = riff_chunk(b"avih", &avih);
    hdrl_body.extend_from_slice(&riff_list(b"strl", &vstrl_body));

    // Audio strl for each audio track
    for a in &avi_audio {
        let block_align = a.channels * 2;
        let avg_bps = a.rate * u32::from(block_align);
        let sample_frames = (a.pcm_bytes.len() / usize::from(block_align)) as u32;
        let mut astrh = Vec::with_capacity(56);
        astrh.extend_from_slice(b"auds");
        astrh.extend_from_slice(&[0u8; 4]);
        astrh.extend_from_slice(&0u32.to_le_bytes());
        astrh.extend_from_slice(&0u32.to_le_bytes());
        astrh.extend_from_slice(&0u32.to_le_bytes());
        astrh.extend_from_slice(&1u32.to_le_bytes()); // dwScale
        astrh.extend_from_slice(&a.rate.to_le_bytes()); // dwRate
        astrh.extend_from_slice(&0u32.to_le_bytes());
        astrh.extend_from_slice(&sample_frames.to_le_bytes());
        astrh.extend_from_slice(&0u32.to_le_bytes());
        astrh.extend_from_slice(&0u32.to_le_bytes());
        astrh.extend_from_slice(&u32::from(block_align).to_le_bytes());
        astrh.extend_from_slice(&[0u8; 8]);

        let mut astrf = Vec::with_capacity(18);
        astrf.extend_from_slice(&1u16.to_le_bytes()); // WAVE_FORMAT_PCM
        astrf.extend_from_slice(&a.channels.to_le_bytes());
        astrf.extend_from_slice(&a.rate.to_le_bytes());
        astrf.extend_from_slice(&avg_bps.to_le_bytes());
        astrf.extend_from_slice(&block_align.to_le_bytes());
        astrf.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
        astrf.extend_from_slice(&0u16.to_le_bytes()); // cbSize

        let mut astrl_body = riff_chunk(b"strh", &astrh);
        astrl_body.extend_from_slice(&riff_chunk(b"strf", &astrf));
        hdrl_body.extend_from_slice(&riff_list(b"strl", &astrl_body));
    }

    // Build movi + idx1
    let mut movi_body = Vec::new();
    let mut idx1_body = Vec::new();
    let n_vid = video_chunks.len().max(1);
    let mut audio_cursors = vec![0usize; avi_audio.len()];

    for (fi, (vbytes, kf)) in video_chunks.iter().enumerate() {
        let offset = (4 + movi_body.len()) as u32;
        movi_body.extend_from_slice(&riff_chunk(b"00dc", vbytes));
        idx1_body.extend_from_slice(b"00dc");
        idx1_body.extend_from_slice(&(if *kf { 0x10u32 } else { 0u32 }).to_le_bytes());
        idx1_body.extend_from_slice(&offset.to_le_bytes());
        idx1_body.extend_from_slice(&(vbytes.len() as u32).to_le_bytes());

        for (ai, a) in avi_audio.iter().enumerate() {
            let align = usize::from(a.channels * 2);
            let target = if fi + 1 == n_vid {
                a.pcm_bytes.len()
            } else {
                let total_samples = a.pcm_bytes.len() / align;
                ((total_samples * (fi + 1)) / n_vid) * align
            };
            let start = audio_cursors[ai];
            if target > start {
                let slice = &a.pcm_bytes[start..target];
                audio_cursors[ai] = target;
                let tag_num = ai + 1;
                let tag = [
                    b'0' + (tag_num / 10) as u8,
                    b'0' + (tag_num % 10) as u8,
                    b'w',
                    b'b',
                ];
                let aoff = (4 + movi_body.len()) as u32;
                movi_body.extend_from_slice(&riff_chunk(&tag, slice));
                idx1_body.extend_from_slice(&tag);
                idx1_body.extend_from_slice(&0x10u32.to_le_bytes());
                idx1_body.extend_from_slice(&aoff.to_le_bytes());
                idx1_body.extend_from_slice(&(slice.len() as u32).to_le_bytes());
            }
        }
    }

    let mut avi_body = riff_list(b"hdrl", &hdrl_body);
    avi_body.extend_from_slice(&riff_list(b"movi", &movi_body));
    avi_body.extend_from_slice(&riff_chunk(b"idx1", &idx1_body));

    let mut riff_payload = Vec::with_capacity(4 + avi_body.len());
    riff_payload.extend_from_slice(b"AVI ");
    riff_payload.extend_from_slice(&avi_body);
    let file_bytes = riff_chunk(b"RIFF", &riff_payload);
    std::fs::write(path, file_bytes).map_err(|e| format!("Cannot write AVI output: {e}"))
}

// --------------------------------------------------------- MPEG-2 PS (.vob/.mpg)

struct MsbBitWriter {
    out: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl MsbBitWriter {
    fn new() -> Self {
        Self { out: Vec::with_capacity(4096), cur: 0, bits: 0 }
    }

    fn put(&mut self, val: u32, count: u8) {
        for i in (0..count).rev() {
            self.cur = (self.cur << 1) | (((val >> i) & 1) as u8);
            self.bits += 1;
            if self.bits == 8 {
                self.out.push(self.cur);
                self.cur = 0;
                self.bits = 0;
            }
        }
    }

    fn align(&mut self) {
        if self.bits > 0 {
            self.cur <<= 8 - self.bits;
            self.out.push(self.cur);
            self.cur = 0;
            self.bits = 0;
        }
    }

    fn start_code(&mut self, code: u8) {
        self.align();
        self.out.extend_from_slice(&[0x00, 0x00, 0x01, code]);
    }
}

const MPEG2_ZIGZAG: [usize; 64] = [
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

const MPEG2_INTRA_Q: [i32; 64] = [
     8, 16, 19, 22, 26, 27, 29, 34,
    16, 16, 22, 24, 27, 29, 34, 37,
    19, 22, 26, 27, 29, 34, 34, 38,
    22, 22, 26, 27, 29, 34, 37, 40,
    22, 26, 27, 29, 32, 35, 40, 48,
    26, 27, 29, 32, 35, 40, 48, 58,
    26, 27, 29, 34, 38, 46, 56, 69,
    27, 29, 35, 38, 46, 56, 69, 83,
];

fn mpeg2_frame_rate_code(fps_num: u32, fps_den: u32) -> (u8, u32, u32) {
    let fps = f64::from(fps_num) / f64::from(fps_den.max(1));
    let table: [(u8, u32, u32, f64); 8] = [
        (1, 24_000, 1001, 23.976),
        (2, 24, 1, 24.0),
        (3, 25, 1, 25.0),
        (4, 30_000, 1001, 29.97),
        (5, 30, 1, 30.0),
        (6, 50, 1, 50.0),
        (7, 60_000, 1001, 59.94),
        (8, 60, 1, 60.0),
    ];
    let mut best = table[2];
    let mut best_err = f64::MAX;
    for entry in table {
        let err = (fps - entry.3).abs();
        if err < best_err {
            best_err = err;
            best = entry;
        }
    }
    (best.0, best.1, best.2)
}

fn dct_8x8_block(block: &[f64; 64]) -> [f64; 64] {
    let pi = std::f64::consts::PI;
    let mut cos_t = [[0.0f64; 8]; 8];
    for u in 0..8 {
        let cu = if u == 0 { (1.0 / 8.0_f64).sqrt() } else { (2.0 / 8.0_f64).sqrt() };
        for x in 0..8 {
            cos_t[u][x] = cu * (((2 * x + 1) as f64) * (u as f64) * pi / 16.0).cos();
        }
    }
    let mut tmp = [0.0f64; 64];
    for y in 0..8 {
        for u in 0..8 {
            let mut s = 0.0;
            for x in 0..8 {
                s += block[y * 8 + x] * cos_t[u][x];
            }
            tmp[y * 8 + u] = s;
        }
    }
    let mut out = [0.0f64; 64];
    for v in 0..8 {
        for u in 0..8 {
            let mut s = 0.0;
            for y in 0..8 {
                s += tmp[y * 8 + u] * cos_t[v][y];
            }
            out[v * 8 + u] = s;
        }
    }
    out
}

fn mpeg2_put_dc_diff(bw: &mut MsbBitWriter, diff: i32, chroma: bool) {
    // ISO/IEC 13818-2 Tables B.12 (luma) & B.13 (chroma)
    const LUMA_SZ: [(u32, u8); 12] = [
        (0b100, 3), (0b00, 2), (0b01, 2), (0b101, 3), (0b110, 3), (0b1110, 4),
        (0b11110, 5), (0b111110, 6), (0b1111110, 7), (0b11111110, 8), (0b111111110, 9), (0b111111111, 9),
    ];
    const CHROMA_SZ: [(u32, u8); 12] = [
        (0b00, 2), (0b01, 2), (0b10, 2), (0b110, 3), (0b1110, 4), (0b11110, 5),
        (0b111110, 6), (0b1111110, 7), (0b11111110, 8), (0b111111110, 9), (0b1111111110, 10), (0b1111111111, 10),
    ];
    let ad = diff.unsigned_abs().min(2047);
    let size = if ad == 0 { 0usize } else { (32 - ad.leading_zeros()) as usize };
    let (code, bits) = if chroma { CHROMA_SZ[size] } else { LUMA_SZ[size] };
    bw.put(code, bits);
    if size > 0 {
        let extra = if diff > 0 {
            diff as u32
        } else {
            ((1u32 << size) - 1) - ad
        };
        bw.put(extra, size as u8);
    }
}

fn mpeg2_put_ac_escape(bw: &mut MsbBitWriter, run: u8, level: i32) {
    // ISO/IEC 13818-2 Table B.14 escape: 000001 (6 bits) + run (6 bits) + signed 12-bit level
    let lv = level.clamp(-2047, 2047);
    bw.put(0b000001, 6);
    bw.put(u32::from(run & 0x3F), 6);
    bw.put((lv as u32) & 0x0FFF, 12);
}

fn encode_mpeg2_intra_frame(
    frame: &MuxFrame<'_>,
    width: usize,
    height: usize,
    fr_code: u8,
    field_order: MuxFieldOrder,
    q_scale_code: u8,
) -> Vec<u8> {
    let mb_w = width.div_ceil(16);
    let mb_h = height.div_ceil(16);
    let cw = width / 2;
    let ch = height / 2;
    let q_scale = i32::from(q_scale_code) * 2; // linear q_scale_type = 0

    let mut bw = MsbBitWriter::new();
    // Sequence header (0xB3)
    bw.start_code(0xB3);
    bw.put(width as u32, 12);
    bw.put(height as u32, 12);
    bw.put(1, 4); // square pixels SAR 1:1
    bw.put(u32::from(fr_code), 4);
    bw.put(0x3FFFF, 18); // VBR bitrate
    bw.put(1, 1); // marker
    bw.put(112, 10); // vbv_buffer_size
    bw.put(0, 1); // constrained
    bw.put(0, 1); // load_intra_quantizer_matrix = 0
    bw.put(0, 1); // load_non_intra_quantizer_matrix = 0

    // Sequence extension (0xB5, ext_id = 1)
    let progressive_seq = matches!(field_order, MuxFieldOrder::Progressive | MuxFieldOrder::Unknown);
    bw.start_code(0xB5);
    bw.put(1, 4); // sequence_extension_id
    bw.put(0x48, 8); // Main Profile @ Main Level
    bw.put(u32::from(progressive_seq), 1);
    bw.put(1, 2); // chroma_format = 4:2:0
    bw.put((width >> 12) as u32, 2);
    bw.put((height >> 12) as u32, 2);
    bw.put(0, 12); // bit_rate_extension
    bw.put(1, 1); // marker
    bw.put(0, 8); // vbv_buffer_size_extension
    bw.put(0, 1); // low_delay
    bw.put(0, 2); // frame_rate_ext_n
    bw.put(0, 5); // frame_rate_ext_d

    // Picture header (0x00)
    bw.start_code(0x00);
    bw.put(0, 10); // temporal_reference = 0 (every frame starts fresh GOP-less I-picture)
    bw.put(1, 3); // picture_coding_type = I
    bw.put(0xFFFF, 16); // vbv_delay
    bw.put(0, 1); // extra_bit_picture = 0

    // Picture coding extension (0xB5, ext_id = 8)
    let tff = field_order == MuxFieldOrder::TopFieldFirst;
    let prog_frame = progressive_seq;
    bw.start_code(0xB5);
    bw.put(8, 4); // picture_coding_extension_id
    bw.put(15, 4); bw.put(15, 4); bw.put(15, 4); bw.put(15, 4); // f_codes = 15 for I
    bw.put(0, 2); // intra_dc_precision = 8-bit (dc_mult = 8)
    bw.put(3, 2); // picture_structure = Frame picture
    bw.put(u32::from(tff), 1); // top_field_first
    bw.put(1, 1); // frame_pred_frame_dct = 1
    bw.put(0, 1); // concealment_motion_vectors = 0
    bw.put(0, 1); // q_scale_type = 0 (linear)
    bw.put(0, 1); // intra_vlc_format = 0 (Table B.14)
    bw.put(0, 1); // alternate_scan = 0 (zig-zag)
    bw.put(0, 1); // repeat_first_field = 0
    bw.put(u32::from(prog_frame), 1); // chroma_420_type
    bw.put(u32::from(prog_frame), 1); // progressive_frame
    bw.put(0, 1); // composite_display_flag = 0

    // One slice per macroblock row
    for mby in 0..mb_h {
        let slice_code = (mby + 1) as u8;
        bw.start_code(slice_code);
        bw.put(u32::from(q_scale_code), 5); // quantiser_scale_code
        bw.put(0, 1); // extra_bit_slice = 0
        let mut dc_pred = [128i32; 3]; // Y, Cb, Cr

        for mbx in 0..mb_w {
            bw.put(1, 1); // macroblock_address_increment = 1
            bw.put(1, 1); // macroblock_type = Intra (I-picture VLC '1')

            let encode_blk = |bw: &mut MsbBitWriter, pixels: &[f64; 64], comp: usize, dc_p: &mut [i32; 3]| {
                let dct = dct_8x8_block(pixels);
                let dc_q = (dct[0] / 8.0).round().clamp(1.0, 254.0) as i32;
                let diff = dc_q - dc_p[comp];
                dc_p[comp] = dc_q;
                mpeg2_put_dc_diff(bw, diff, comp > 0);

                let mut run = 0u8;
                for &zz in &MPEG2_ZIGZAG[1..] {
                    let denom = f64::from(q_scale * MPEG2_INTRA_Q[zz]);
                    let level = ((dct[zz] * 16.0) / denom).round() as i32;
                    if level == 0 {
                        run += 1;
                    } else {
                        mpeg2_put_ac_escape(bw, run, level);
                        run = 0;
                    }
                }
                bw.put(0b10, 2); // EOB (Table B.14)
            };

            // 4 luma 8x8 blocks
            for b in 0..4 {
                let sy = mby * 16 + (b / 2) * 8;
                let sx = mbx * 16 + (b % 2) * 8;
                let mut blk = [0.0f64; 64];
                for dy in 0..8 {
                    let py = (sy + dy).min(height - 1);
                    for dx in 0..8 {
                        let px = (sx + dx).min(width - 1);
                        blk[dy * 8 + dx] = f64::from(frame.y[py * width + px]);
                    }
                }
                encode_blk(&mut bw, &blk, 0, &mut dc_pred);
            }
            // Cb and Cr 8x8 blocks
            for (comp, plane) in [(1usize, frame.cb), (2usize, frame.cr)] {
                let sy = mby * 8;
                let sx = mbx * 8;
                let mut blk = [0.0f64; 64];
                for dy in 0..8 {
                    let py = (sy + dy).min(ch - 1);
                    for dx in 0..8 {
                        let px = (sx + dx).min(cw - 1);
                        blk[dy * 8 + dx] = f64::from(plane[py * cw + px]);
                    }
                }
                encode_blk(&mut bw, &blk, comp, &mut dc_pred);
            }
        }
    }
    bw.align();
    bw.out
}

fn write_ps_pack_header(out: &mut Vec<u8>, scr_90k: u64) {
    let s = scr_90k & 0x1_FFFF_FFFF;
    out.extend_from_slice(&[0x00, 0x00, 0x01, 0xBA]);
    out.push(0x44 | (((s >> 30) as u8 & 0x07) << 3) | ((s >> 28) as u8 & 0x03));
    out.push(((s >> 20) & 0xFF) as u8);
    out.push((((s >> 15) as u8 & 0x1F) << 3) | 0x04 | ((s >> 13) as u8 & 0x03));
    out.push(((s >> 5) & 0xFF) as u8);
    out.push((((s & 0x1F) as u8) << 3) | 0x04);
    out.push(0x01); // scr_ext = 0 + marker
    // program_mux_rate = 25200 (10.08 Mbps DVD max) -> 0x006270, shifted left 2 + markers
    out.push(0x01);
    out.push(0x89);
    out.push(0xC3);
    out.push(0xF8); // stuffing_length = 0
}

#[allow(clippy::too_many_arguments)]
fn write_vob(
    path: &Path,
    width: usize,
    height: usize,
    fps_num: u32,
    fps_den: u32,
    field_order: MuxFieldOrder,
    frames: &[MuxFrame<'_>],
    audio_tracks: &[MuxAudio<'_>],
) -> R<()> {
    let (fr_code, std_num, std_den) = mpeg2_frame_rate_code(fps_num, fps_den);
    let mut out = Vec::with_capacity(frames.len() * 16_384);
    let base_pts = 90_000u64;

    // Prepare DVD LPCM 48kHz 16-bit big-endian audio chunks (substream 0xA0 + track_idx)
    struct DvdLpcm {
        sub_id: u8,
        channels: u8,
        rate_code: u8, // 0 = 48 kHz, 1 = 96 kHz
        rate: u32,
        bytes: Vec<u8>,
    }
    let mut lpcm_tracks = Vec::new();
    for (i, track) in audio_tracks.iter().enumerate() {
        if track.channels == 0 || track.samples.is_empty() || i >= 8 {
            continue;
        }
        let rate = if track.sample_rate == 96_000 { 96_000 } else { 48_000 };
        let ch = (track.channels as u8).min(2);
        // Resample linearly to 48 kHz if input differs
        let src_rate = track.sample_rate.max(1);
        let src_frames = track.samples.len() / track.channels;
        let dst_frames = if src_rate == rate {
            src_frames
        } else {
            ((src_frames as u64 * u64::from(rate)) / u64::from(src_rate)) as usize
        };
        let mut pcm_be = Vec::with_capacity(dst_frames * usize::from(ch) * 2);
        for df in 0..dst_frames {
            let sf = if src_rate == rate {
                df
            } else {
                ((df as u64 * u64::from(src_rate)) / u64::from(rate)).min(src_frames.saturating_sub(1) as u64) as usize
            };
            for c in 0..usize::from(ch) {
                let s = track.samples[sf * track.channels + c.min(track.channels - 1)];
                let q = (s.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
                pcm_be.extend_from_slice(&q.to_be_bytes());
            }
        }
        lpcm_tracks.push(DvdLpcm {
            sub_id: 0xA0 + i as u8,
            channels: ch,
            rate_code: u8::from(rate == 96_000),
            rate,
            bytes: pcm_be,
        });
    }

    let mut audio_cursors = vec![0usize; lpcm_tracks.len()];
    let n_frames = frames.len();
    for (fi, frame) in frames.iter().enumerate() {
        let pts = base_pts + (fi as u64 * 90_000 * u64::from(std_den)) / u64::from(std_num);
        let mpeg2_frame = encode_mpeg2_intra_frame(frame, width, height, fr_code, field_order, 4);
        // Emit video PES in <= 60 KiB chunks inside PS packs
        for (ci, chunk) in mpeg2_frame.chunks(60_000).enumerate() {
            write_ps_pack_header(&mut out, pts);
            if ci == 0 {
                let pes = build_pes_packet(0xE0, pts, chunk, false);
                out.extend_from_slice(&pes);
            } else {
                let pes_len = (chunk.len() + 3) as u16;
                out.extend_from_slice(&[0x00, 0x00, 0x01, 0xE0]);
                out.extend_from_slice(&pes_len.to_be_bytes());
                out.extend_from_slice(&[0x80, 0x00, 0x00]);
                out.extend_from_slice(chunk);
            }
        }
        // Emit synchronized DVD LPCM audio packets
        for (ai, track) in lpcm_tracks.iter().enumerate() {
            let frame_bytes = usize::from(track.channels) * 2;
            let total_s = track.bytes.len() / frame_bytes;
            let target_s = if fi + 1 == n_frames {
                total_s
            } else {
                (total_s * (fi + 1)) / n_frames
            };
            let start_s = audio_cursors[ai];
            if target_s > start_s {
                audio_cursors[ai] = target_s;
                let slice = &track.bytes[start_s * frame_bytes..target_s * frame_bytes];
                // Split into <= 1920-byte DVD LPCM sub-packets (whole sample-frames)
                let max_chunk = (1920 / frame_bytes) * frame_bytes;
                let mut sub_off = 0usize;
                while sub_off < slice.len() {
                    let take = (slice.len() - sub_off).min(max_chunk);
                    let chunk_start_s = start_s + sub_off / frame_bytes;
                    let sub_pts = base_pts + (chunk_start_s as u64 * 90_000) / u64::from(track.rate);
                    let mut payload = Vec::with_capacity(7 + take);
                    payload.push(track.sub_id); // substream id 0xA0..0xA7
                    payload.push(1); // num_frames
                    payload.extend_from_slice(&4u16.to_be_bytes()); // first_access_unit_pointer
                    payload.push(0x00); // emphasis/mute/frame_number
                    payload.push(((track.rate_code & 3) << 4) | (track.channels - 1)); // 16-bit, 48/96kHz, ch
                    payload.push(0x80); // dynamic_range_control
                    payload.extend_from_slice(&slice[sub_off..sub_off + take]);
                    write_ps_pack_header(&mut out, sub_pts);
                    let pes = build_pes_packet(0xBD, sub_pts, &payload, false);
                    out.extend_from_slice(&pes);
                    sub_off += take;
                }
            }
        }
    }
    // Sequence end code + MPEG program end code
    out.extend_from_slice(&[0x00, 0x00, 0x01, 0xB7, 0x00, 0x00, 0x01, 0xB9]);
    std::fs::write(path, out).map_err(|e| format!("Cannot write MPEG-PS output: {e}"))
}


// --------------------------------------------------------- Unified YUV 4:2:0 Reader

/// One decoded audio track from a media container.
#[derive(Clone, Debug)]
pub struct DecodedAudioTrack {
    pub name: String,
    pub language: [u8; 3],
    pub sample_rate: u32,
    pub channels: usize,
    pub samples: Vec<f32>,
}

/// Complete decoded YUV 4:2:0 picture sequence, rational rate, field layout, and audio tracks.
pub struct DecodedMedia {
    pub width: usize,
    pub height: usize,
    pub fps: (u32, u32),
    pub field_order: MuxFieldOrder,
    pub frames: Vec<super::h264::DecodedYuvFrame>,
    pub audio_tracks: Vec<DecodedAudioTrack>,
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

fn reduce_fps(num: u64, den: u64) -> (u32, u32) {
    if num == 0 || den == 0 {
        return (25, 1);
    }
    let g = gcd_u64(num, den);
    let mut n = num / g;
    let mut d = den / g;
    // Snap near-standard broadcast rates (e.g. from millisecond/nanosecond rounding in MKV)
    let rate = n as f64 / d as f64;
    for &(sn, sd) in &[
        (24_000u32, 1001u32),
        (24, 1),
        (25, 1),
        (30_000, 1001),
        (30, 1),
        (50, 1),
        (60_000, 1001),
        (60, 1),
    ] {
        let std_rate = f64::from(sn) / f64::from(sd);
        if (rate - std_rate).abs() < 0.005 {
            return (sn, sd);
        }
    }
    while n > u64::from(u32::MAX) || d > u64::from(u32::MAX) {
        n >>= 1;
        d >>= 1;
    }
    ((n.max(1)) as u32, (d.max(1)) as u32)
}

/// Decode a real video container directly into YUV 4:2:0 frames + rational fps + field order + all audio tracks.
pub fn read_media_file(path: &Path) -> R<DecodedMedia> {
    let kind = match super::source::detect(path) {
        Ok(k) => k,
        Err(_) => {
            if super::mp4::read_tracks(path).is_ok() {
                super::source::SourceKind::Mp4
            } else {
                return Err(format!("Unsupported media container: {}", path.display()));
            }
        }
    };
    match kind {
        super::source::SourceKind::Mp4 => read_mp4_media(path),
        super::source::SourceKind::Matroska => read_mkv_media(path),
        super::source::SourceKind::Avi => read_avi_media(path),
        super::source::SourceKind::TransportStream => read_ts_media(path),
        super::source::SourceKind::ProgramStream => read_ps_or_m2v_media(path, true),
        super::source::SourceKind::Mpeg2Elementary => read_ps_or_m2v_media(path, false),
        other => Err(format!("Unsupported media container kind {other:?}")),
    }
}

fn decode_aac_asc_info(config: [u8; 2]) -> R<(u32, usize)> {
    let obj = config[0] >> 3;
    if obj != 2 {
        return Err("Only AAC-LC audio is supported".into());
    }
    let sr_idx = ((config[0] & 7) << 1) | (config[1] >> 7);
    let rate = [
        96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025,
        8_000, 7_350,
    ]
    .get(usize::from(sr_idx))
    .copied()
    .ok_or("Unsupported AAC sample rate")?;
    let channels = usize::from((config[1] >> 3) & 15);
    if !matches!(channels, 1 | 2 | 6) {
        return Err(format!("Unsupported AAC channel count {channels}"));
    }
    Ok((rate, channels))
}

fn decode_ac3_to_track(bytes: &[u8], name: String, language: [u8; 3]) -> R<DecodedAudioTrack> {
    let pcm = super::ac3::decode_pcm(bytes)?;
    let n = pcm.planes.first().map_or(0, Vec::len);
    let mut samples = Vec::with_capacity(n * pcm.channels);
    for i in 0..n {
        for plane in &pcm.planes {
            samples.push(f32::from(plane[i]) / 32_768.0);
        }
    }
    Ok(DecodedAudioTrack {
        name,
        language,
        sample_rate: pcm.sample_rate,
        channels: pcm.channels,
        samples,
    })
}

fn decode_adts_to_track(data: &[u8], name: String, language: [u8; 3]) -> R<DecodedAudioTrack> {
    let mut offset = 0usize;
    let mut packets = Vec::new();
    let mut fmt: Option<(u32, usize)> = None;
    while offset + 7 <= data.len() {
        let h = &data[offset..offset + 7];
        if h[0] != 0xFF || (h[1] & 0xF0) != 0xF0 {
            offset += 1;
            continue;
        }
        let no_crc = (h[1] & 1) != 0;
        let sr_idx = (h[2] >> 2) & 0x0F;
        let ch = usize::from(((h[2] & 1) << 2) | (h[3] >> 6));
        let flen = ((usize::from(h[3] & 3)) << 11) | (usize::from(h[4]) << 3) | usize::from(h[5] >> 5);
        let hlen = if no_crc { 7 } else { 9 };
        if flen < hlen || offset + flen > data.len() {
            break;
        }
        let rate = [
            96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000,
            11_025, 8_000, 7_350,
        ]
        .get(usize::from(sr_idx))
        .copied()
        .unwrap_or(48_000);
        if fmt.is_none() && ch > 0 {
            fmt = Some((rate, ch));
        }
        packets.push(data[offset + hlen..offset + flen].to_vec());
        offset += flen;
    }
    let (sample_rate, channels) = fmt.ok_or("No decodable ADTS AAC frames found")?;
    let samples = super::aac_lc::decode_audio(&packets, channels)?;
    Ok(DecodedAudioTrack {
        name,
        language,
        sample_rate,
        channels,
        samples,
    })
}

fn read_mp4_media(path: &Path) -> R<DecodedMedia> {
    let tracks = super::mp4::read_tracks(path)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("The file has no picture track")?;
    if !matches!(video.codec.as_str(), "avc1" | "avc3") {
        return Err(format!("Unsupported MP4 video codec {}", video.codec));
    }
    let mut decoder = super::h264::BaselineH264Decoder::from_avcc(&video.avcc_record)?;
    let mut file = std::fs::File::open(path).map_err(|e| format!("Cannot read the file: {e}"))?;
    let mut timed = Vec::with_capacity(video.sizes.len());
    let mut decode_tick = 0i128;
    for index in 0..video.sizes.len() {
        let sample = super::mp4::read_sample(&mut file, video, index)?;
        let decoded = decoder.decode_avcc_sample(&sample)?;
        let display_tick = decode_tick
            + i128::from(video.composition_offsets.get(index).copied().unwrap_or(0));
        timed.push((display_tick, index, decoded));
        let delta = video
            .sample_durations
            .get(index)
            .copied()
            .unwrap_or(video.sample_delta.max(1));
        decode_tick += i128::from(delta);
    }
    if timed.is_empty() {
        return Err("The file holds no pictures".into());
    }
    timed.sort_by_key(|(tick, idx, _)| (*tick, *idx));
    let frames: Vec<_> = timed.into_iter().map(|(_, _, f)| f).collect();
    let width = frames[0].width;
    let height = frames[0].height;

    let fps = if video.timescale > 0 && video.duration_ticks > 0 {
        let uniform = !video.sample_durations.is_empty()
            && video.sample_durations.iter().all(|&d| d == video.sample_delta)
            && video.sample_delta > 0;
        if uniform {
            reduce_fps(u64::from(video.timescale), u64::from(video.sample_delta))
        } else {
            reduce_fps(
                u64::from(video.timescale) * frames.len() as u64,
                video.duration_ticks,
            )
        }
    } else if video.timescale > 0 && video.sample_delta > 0 {
        reduce_fps(u64::from(video.timescale), u64::from(video.sample_delta))
    } else {
        (25, 1)
    };

    let field_order = match video.field_order {
        Some((2, 9)) | Some((2, 1)) => MuxFieldOrder::TopFieldFirst,
        Some((2, 14)) | Some((2, 6)) => MuxFieldOrder::BottomFieldFirst,
        Some((1, 0)) => MuxFieldOrder::Progressive,
        _ => {
            if decoder.is_interlaced() {
                if decoder.top_field_first() == Some(false) {
                    MuxFieldOrder::BottomFieldFirst
                } else {
                    MuxFieldOrder::TopFieldFirst
                }
            } else {
                MuxFieldOrder::Progressive
            }
        }
    };

    let mut audio_tracks = Vec::new();
    for track in tracks.iter().filter(|t| &t.handler == b"soun") {
        let name = if track.name.is_empty() {
            "Sound".to_string()
        } else {
            track.name.clone()
        };
        if track.is_ac3 {
            let mut bytes = Vec::new();
            for index in 0..track.sizes.len() {
                bytes.extend_from_slice(&super::mp4::read_sample(&mut file, track, index)?);
            }
            if !bytes.is_empty() {
                audio_tracks.push(decode_ac3_to_track(&bytes, name, track.language)?);
            }
        } else if track.codec == "mp4a" {
            let mut samples = Vec::with_capacity(track.sizes.len());
            for index in 0..track.sizes.len() {
                samples.push(super::mp4::read_sample(&mut file, track, index)?);
            }
            if !samples.is_empty() {
                let (rate, channels) = decode_aac_asc_info(track.audio_specific_config)?;
                let pcm = super::aac_lc::decode_audio(&samples, channels)?;
                audio_tracks.push(DecodedAudioTrack {
                    name,
                    language: track.language,
                    sample_rate: rate,
                    channels,
                    samples: pcm,
                });
            }
        }
    }

    Ok(DecodedMedia {
        width,
        height,
        fps,
        field_order,
        frames,
        audio_tracks,
    })
}

// ---------- Matroska / WebM native YUV 4:2:0 reader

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

fn read_vint_len(data: &[u8], pos: usize) -> Option<(Option<usize>, usize)> {
    let first = *data.get(pos)?;
    if first == 0 {
        return None;
    }
    let len = first.leading_zeros() as usize + 1;
    if len > 8 || pos + len > data.len() {
        return None;
    }
    let mask = if len == 8 { 0u8 } else { (1u8 << (8 - len)) - 1 };
    let mut val = u64::from(first & mask);
    let mut all_ones = (first & mask) == mask;
    for &b in &data[pos + 1..pos + len] {
        val = (val << 8) | u64::from(b);
        if b != 0xFF {
            all_ones = false;
        }
    }
    Some((if all_ones { None } else { Some(val as usize) }, pos + len))
}

fn walk_ebml(data: &[u8], mut f: impl FnMut(u32, &[u8]) -> R<()>) -> R<()> {
    let mut pos = 0usize;
    while pos < data.len() {
        let Some((id, p1)) = read_vint_id(data, pos) else {
            break;
        };
        let Some((sz, p2)) = read_vint_len(data, p1) else {
            break;
        };
        let end = match sz {
            Some(s) => (p2 + s).min(data.len()),
            None => data.len(),
        };
        f(id, &data[p2..end])?;
        if sz.is_none() || end <= pos {
            break;
        }
        pos = end;
    }
    Ok(())
}

fn parse_ebml_u64(b: &[u8]) -> u64 {
    let mut v = 0u64;
    for &x in b.iter().take(8) {
        v = (v << 8) | u64::from(x);
    }
    v
}

fn parse_ebml_f64(b: &[u8]) -> f64 {
    match b.len() {
        8 => f64::from_be_bytes(b.try_into().unwrap_or([0; 8])),
        4 => f64::from(f32::from_be_bytes(b.try_into().unwrap_or([0; 4]))),
        _ => 0.0,
    }
}

fn split_mkv_block<'a>(block: &'a [u8]) -> R<(u64, i16, Vec<&'a [u8]>)> {
    let (tn_opt, p1) = read_vint_len(block, 0).ok_or("Truncated Matroska block track number")?;
    let tn = tn_opt.ok_or("Unknown Matroska block track number")? as u64;
    if p1 + 3 > block.len() {
        return Err("Truncated Matroska block header".into());
    }
    let rel = i16::from_be_bytes([block[p1], block[p1 + 1]]);
    let flags = block[p1 + 2];
    let lace = (flags >> 1) & 3;
    let mut pos = p1 + 3;
    if lace == 0 {
        return Ok((tn, rel, vec![&block[pos..]]));
    }
    let count = usize::from(*block.get(pos).ok_or("Truncated Matroska lace count")?) + 1;
    pos += 1;
    let mut sizes = Vec::with_capacity(count);
    match lace {
        1 => {
            // Xiph lacing
            for _ in 0..count - 1 {
                let mut sz = 0usize;
                loop {
                    let b = *block.get(pos).ok_or("Truncated Xiph lace")?;
                    pos += 1;
                    sz += usize::from(b);
                    if b < 255 {
                        break;
                    }
                }
                sizes.push(sz);
            }
        }
        2 => {
            // Fixed-size lacing
            let rem = block.len().saturating_sub(pos);
            let each = rem / count;
            for _ in 0..count - 1 {
                sizes.push(each);
            }
        }
        _ => {
            // EBML lacing
            let (first_opt, p_next) = read_vint_len(block, pos).ok_or("Truncated EBML lace")?;
            let mut cur = first_opt.ok_or("Invalid EBML lace")? as i64;
            pos = p_next;
            sizes.push(cur.max(0) as usize);
            for _ in 1..count - 1 {
                let first_b = *block.get(pos).ok_or("Truncated EBML lace delta")?;
                let len = first_b.leading_zeros() as usize + 1;
                let (raw_opt, p_n) = read_vint_len(block, pos).ok_or("Truncated EBML lace delta")?;
                let raw = raw_opt.ok_or("Invalid EBML lace delta")? as i64;
                let bias = (1i64 << (7 * len - 1)) - 1;
                cur += raw - bias;
                pos = p_n;
                sizes.push(cur.max(0) as usize);
            }
        }
    }
    let mut frames = Vec::with_capacity(count);
    for sz in sizes {
        let end = (pos + sz).min(block.len());
        frames.push(&block[pos..end]);
        pos = end;
    }
    if pos <= block.len() {
        frames.push(&block[pos..]);
    }
    Ok((tn, rel, frames))
}

fn read_mkv_media(path: &Path) -> R<DecodedMedia> {
    let data = std::fs::read(path).map_err(|e| format!("Cannot read Matroska file: {e}"))?;
    #[derive(Default)]
    struct Trk {
        num: u64,
        kind: u64,
        codec: String,
        private: Vec<u8>,
        default_dur: u64,
        flag_interlaced: u64,
        field_order: u64,
        rate: u32,
        channels: usize,
        depth: u64,
        language: [u8; 3],
        name: String,
    }
    let mut scale = 1_000_000u64;
    let mut tracks: Vec<Trk> = Vec::new();
    let mut clusters: Vec<Vec<u8>> = Vec::new();
    walk_ebml(&data, |id, seg| {
        if id == 0x1853_8067 {
            walk_ebml(seg, |cid, body| {
                match cid {
                    0x1549_A966 => walk_ebml(body, |k, v| {
                        if k == 0x2A_D7B1 {
                            scale = parse_ebml_u64(v).max(1);
                        }
                        Ok(())
                    })?,
                    0x1654_AE6B => walk_ebml(body, |k, v| {
                        if k == 0xAE {
                            let mut t = Trk {
                                language: *b"und",
                                ..Trk::default()
                            };
                            walk_ebml(v, |tk, tv| {
                                match tk {
                                    0xD7 => t.num = parse_ebml_u64(tv),
                                    0x83 => t.kind = parse_ebml_u64(tv),
                                    0x86 => t.codec = String::from_utf8_lossy(tv).into_owned(),
                                    0x63A2 => t.private = tv.to_vec(),
                                    0x23_E383 => t.default_dur = parse_ebml_u64(tv),
                                    0x22_B59C => {
                                        if tv.len() >= 3 {
                                            t.language.copy_from_slice(&tv[..3]);
                                        }
                                    }
                                    0x536E => t.name = String::from_utf8_lossy(tv).into_owned(),
                                    0xE0 => walk_ebml(tv, |vk, vv| {
                                        match vk {
                                            0x9A => t.flag_interlaced = parse_ebml_u64(vv),
                                            0x9D => t.field_order = parse_ebml_u64(vv),
                                            _ => {}
                                        }
                                        Ok(())
                                    })?,
                                    0xE1 => walk_ebml(tv, |ak, av| {
                                        match ak {
                                            0xB5 => t.rate = parse_ebml_f64(av).round() as u32,
                                            0x9F => t.channels = parse_ebml_u64(av) as usize,
                                            0x6264 => t.depth = parse_ebml_u64(av),
                                            _ => {}
                                        }
                                        Ok(())
                                    })?,
                                    _ => {}
                                }
                                Ok(())
                            })?;
                            tracks.push(t);
                        }
                        Ok(())
                    })?,
                    0x1F43_B675 => clusters.push(body.to_vec()),
                    _ => {}
                }
                Ok(())
            })?;
        }
        Ok(())
    })?;

    let video = tracks
        .iter()
        .find(|t| t.kind == 1)
        .ok_or("Matroska file has no video track")?;
    let audio_trks: Vec<&Trk> = tracks.iter().filter(|t| t.kind == 2).collect();
    let mut audio_pkts: Vec<Vec<Vec<u8>>> = vec![Vec::new(); audio_trks.len()];

    let mut v_samples: Vec<(i64, Vec<u8>)> = Vec::new();
    for cluster in &clusters {
        let mut base = 0u64;
        walk_ebml(cluster, |id, p| {
            if id == 0xE7 {
                base = parse_ebml_u64(p);
            } else if id == 0xA3 {
                let (tn, rel, parts) = split_mkv_block(p)?;
                let ts = base as i64 + i64::from(rel);
                if tn == video.num {
                    for part in parts {
                        v_samples.push((ts, part.to_vec()));
                    }
                } else if let Some(ai) = audio_trks.iter().position(|t| t.num == tn) {
                    for part in parts {
                        audio_pkts[ai].push(part.to_vec());
                    }
                }
            } else if id == 0xA0 {
                walk_ebml(p, |gid, gp| {
                    if gid == 0xA1 {
                        let (tn, rel, parts) = split_mkv_block(gp)?;
                        let ts = base as i64 + i64::from(rel);
                        if tn == video.num {
                            for part in parts {
                                v_samples.push((ts, part.to_vec()));
                            }
                        } else if let Some(ai) = audio_trks.iter().position(|t| t.num == tn) {
                            for part in parts {
                                audio_pkts[ai].push(part.to_vec());
                            }
                        }
                    }
                    Ok(())
                })?;
            }
            Ok(())
        })?;
    }

    let mut timed: Vec<(i64, usize, super::h264::DecodedYuvFrame)> = Vec::new();
    let mut codec_interlaced = false;
    let mut codec_tff: Option<bool> = None;

    match video.codec.as_str() {
        "V_MPEG4/ISO/AVC" => {
            let mut dec = super::h264::BaselineH264Decoder::from_avcc(&video.private)?;
            for (idx, (ts, sample)) in v_samples.iter().enumerate() {
                let f = dec.decode_avcc_sample(sample)?;
                timed.push((*ts, idx, f));
            }
            codec_interlaced = dec.is_interlaced();
            codec_tff = dec.top_field_first();
        }
        "V_VP8" => {
            let mut dec = super::vp8_vorbis::Vp8Decoder::new();
            for (idx, (ts, sample)) in v_samples.iter().enumerate() {
                let f = dec.decode_frame(sample)?;
                timed.push((*ts, idx, f));
            }
        }
        "V_MPEG2" => {
            let mut dec = super::mpeg2::Mpeg2Reader::new();
            for (_, sample) in &v_samples {
                dec.push(sample);
            }
            dec.finish();
            let mut idx = 0usize;
            loop {
                let pics = dec.next_pictures()?;
                if pics.is_empty() {
                    break;
                }
                for p in pics {
                    codec_tff = Some(p.top_field_first);
                    let ts = v_samples.get(idx).map(|(t, _)| *t).unwrap_or(idx as i64);
                    timed.push((
                        ts,
                        idx,
                        super::h264::DecodedYuvFrame {
                            width: p.width,
                            height: p.height,
                            y: p.y,
                            u: p.cb,
                            v: p.cr,
                        },
                    ));
                    idx += 1;
                }
            }
        }
        other => return Err(format!("Unsupported Matroska video codec {other}")),
    }

    if timed.is_empty() {
        return Err("Matroska file contains no decodable pictures".into());
    }
    timed.sort_by_key(|(ts, idx, _)| (*ts, *idx));

    let fps = if video.default_dur > 0 {
        reduce_fps(1_000_000_000, video.default_dur)
    } else if timed.len() > 1 {
        let span = timed.last().unwrap().0 - timed[0].0;
        if span > 0 {
            reduce_fps((timed.len() as u64 - 1) * 1_000_000_000, span as u64 * scale)
        } else {
            (25, 1)
        }
    } else {
        (25, 1)
    };

    let field_order = match (video.flag_interlaced, video.field_order) {
        (1, 1) | (1, 9) => MuxFieldOrder::TopFieldFirst,
        (1, 6) | (1, 14) => MuxFieldOrder::BottomFieldFirst,
        (2, _) => MuxFieldOrder::Progressive,
        _ if codec_interlaced => {
            if codec_tff == Some(false) {
                MuxFieldOrder::BottomFieldFirst
            } else {
                MuxFieldOrder::TopFieldFirst
            }
        }
        _ => MuxFieldOrder::Progressive,
    };

    let frames: Vec<_> = timed.into_iter().map(|(_, _, f)| f).collect();
    let width = frames[0].width;
    let height = frames[0].height;

    let mut audio_tracks = Vec::new();
    for (trk, pkts) in audio_trks.iter().zip(audio_pkts.into_iter()) {
        if pkts.is_empty() {
            continue;
        }
        let name = if trk.name.is_empty() { "Sound".to_string() } else { trk.name.clone() };
        match trk.codec.as_str() {
            "A_AAC" => {
                let (rate, ch) = if trk.private.len() >= 2 {
                    decode_aac_asc_info([trk.private[0], trk.private[1]])?
                } else {
                    (trk.rate.max(48_000), trk.channels.max(1))
                };
                let pcm = super::aac_lc::decode_audio(&pkts, ch)?;
                audio_tracks.push(DecodedAudioTrack {
                    name,
                    language: trk.language,
                    sample_rate: rate,
                    channels: ch,
                    samples: pcm,
                });
            }
            "A_AC3" => {
                let raw = pkts.concat();
                audio_tracks.push(decode_ac3_to_track(&raw, name, trk.language)?);
            }
            "A_VORBIS" => {
                let (rate, ch, pcm) = super::vp8_vorbis::decode_vorbis_matroska(&trk.private, &pkts)?;
                audio_tracks.push(DecodedAudioTrack {
                    name,
                    language: trk.language,
                    sample_rate: rate,
                    channels: ch,
                    samples: pcm,
                });
            }
            "A_PCM/INT/LIT" if trk.depth == 16 && trk.channels > 0 => {
                let mut pcm = Vec::new();
                for pkt in &pkts {
                    for pair in pkt.chunks_exact(2) {
                        pcm.push(f32::from(i16::from_le_bytes([pair[0], pair[1]])) / 32_768.0);
                    }
                }
                audio_tracks.push(DecodedAudioTrack {
                    name,
                    language: trk.language,
                    sample_rate: trk.rate.max(48_000),
                    channels: trk.channels,
                    samples: pcm,
                });
            }
            "A_PCM/FLOAT/IEEE" if trk.depth == 32 && trk.channels > 0 => {
                let mut pcm = Vec::new();
                for pkt in &pkts {
                    for quad in pkt.chunks_exact(4) {
                        pcm.push(f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]));
                    }
                }
                audio_tracks.push(DecodedAudioTrack {
                    name,
                    language: trk.language,
                    sample_rate: trk.rate.max(48_000),
                    channels: trk.channels,
                    samples: pcm,
                });
            }
            _ => {}
        }
    }

    Ok(DecodedMedia {
        width,
        height,
        fps,
        field_order,
        frames,
        audio_tracks,
    })
}

// ---------- AVI native YUV 4:2:0 reader

fn read_avi_media(path: &Path) -> R<DecodedMedia> {
    let data = std::fs::read(path).map_err(|e| format!("Cannot read AVI file: {e}"))?;
    if data.len() < 12 || &data[0..4] != b"RIFF" || &data[8..12] != b"AVI " {
        return Err("Not a valid AVI file".into());
    }
    let riff_end = (8 + u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize).min(data.len());

    #[derive(Default)]
    struct AviStream {
        kind: [u8; 4],
        handler: [u8; 4],
        scale: u32,
        rate: u32,
        strf: Vec<u8>,
    }
    let mut streams: Vec<AviStream> = Vec::new();
    let mut movi_range: Option<(usize, usize)> = None;

    fn scan_chunks(buf: &[u8], start: usize, end: usize, mut f: impl FnMut(&[u8; 4], usize, usize)) {
        let mut pos = start;
        while pos + 8 <= end {
            let tag: [u8; 4] = [buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]];
            let sz = u32::from_le_bytes([buf[pos + 4], buf[pos + 5], buf[pos + 6], buf[pos + 7]]) as usize;
            let p_start = pos + 8;
            let p_end = (p_start + sz).min(end);
            f(&tag, p_start, p_end);
            pos = p_end + (sz & 1);
            if pos <= start {
                break;
            }
        }
    }

    scan_chunks(&data, 12, riff_end, |tag, s, e| {
        if tag == b"LIST" && s + 4 <= e {
            let kind = &data[s..s + 4];
            if kind == b"hdrl" {
                scan_chunks(&data, s + 4, e, |ctag, cs, ce| {
                    if ctag == b"LIST" && cs + 4 <= ce && &data[cs..cs + 4] == b"strl" {
                        let mut st = AviStream::default();
                        scan_chunks(&data, cs + 4, ce, |stag, ss, se| {
                            if stag == b"strh" && se - ss >= 28 {
                                st.kind.copy_from_slice(&data[ss..ss + 4]);
                                st.handler.copy_from_slice(&data[ss + 4..ss + 8]);
                                st.scale = u32::from_le_bytes([data[ss + 20], data[ss + 21], data[ss + 22], data[ss + 23]]);
                                st.rate = u32::from_le_bytes([data[ss + 24], data[ss + 25], data[ss + 26], data[ss + 27]]);
                            } else if stag == b"strf" {
                                st.strf = data[ss..se].to_vec();
                            }
                        });
                        streams.push(st);
                    }
                });
            } else if kind == b"movi" {
                movi_range = Some((s + 4, e));
            }
        }
    });

    let vid_idx = streams
        .iter()
        .position(|s| &s.kind == b"vids")
        .ok_or("AVI has no video stream")?;
    let vstream = &streams[vid_idx];
    let (ms, me) = movi_range.ok_or("AVI has no movi data")?;
    let fps = reduce_fps(u64::from(vstream.rate.max(1)), u64::from(vstream.scale.max(1)));

    let bi_comp = vstream.strf.get(16..20).unwrap_or(&vstream.handler);
    let is_h264 = matches!(&vstream.handler, b"H264" | b"h264" | b"AVC1" | b"avc1" | b"X264" | b"x264")
        || matches!(bi_comp, b"H264" | b"h264" | b"AVC1" | b"avc1" | b"X264" | b"x264");
    let is_mpeg2 = matches!(&vstream.handler, b"MPG2" | b"mpg2" | b"MPEG")
        || matches!(bi_comp, b"MPG2" | b"mpg2" | b"MPEG");
    let is_raw = vstream.handler == [0; 4] || &vstream.handler == b"DIB " || bi_comp == [0; 4];
    if !is_h264 && !is_mpeg2 && !is_raw {
        return Err(format!(
            "Unsupported AVI video codec {}",
            String::from_utf8_lossy(&vstream.handler)
        ));
    }

    let mut raw_video_chunks: Vec<&[u8]> = Vec::new();
    let mut audio_raw: Vec<Vec<u8>> = vec![Vec::new(); streams.len()];
    scan_chunks(&data, ms, me, |tag, s, e| {
        if let Ok(idx) = std::str::from_utf8(&tag[..2]).unwrap_or("").parse::<usize>() {
            if idx == vid_idx && (&tag[2..] == b"dc" || &tag[2..] == b"db") {
                if e > s {
                    raw_video_chunks.push(&data[s..e]);
                }
            } else if &tag[2..] == b"wb" && idx < streams.len() && &streams[idx].kind == b"auds" {
                audio_raw[idx].extend_from_slice(&data[s..e]);
            }
        }
    });

    let mut frames = Vec::new();
    let mut field_order = MuxFieldOrder::Progressive;
    if is_h264 {
        let extra = if vstream.strf.len() > 40 { &vstream.strf[40..] } else { &[] };
        if extra.len() >= 7 && extra[0] == 1 {
            let mut dec = super::h264::BaselineH264Decoder::from_avcc(extra)?;
            for chunk in raw_video_chunks {
                frames.push(dec.decode_avcc_sample(chunk)?);
            }
            if dec.is_interlaced() {
                field_order = if dec.top_field_first() == Some(false) {
                    MuxFieldOrder::BottomFieldFirst
                } else {
                    MuxFieldOrder::TopFieldFirst
                };
            }
        } else {
            let mut dec = super::h264::BaselineH264Decoder::new_annexb();
            let mut concat = Vec::new();
            for chunk in raw_video_chunks {
                concat.extend_from_slice(chunk);
            }
            frames = dec.decode_annexb_stream(&concat)?;
            if dec.is_interlaced() {
                field_order = if dec.top_field_first() == Some(false) {
                    MuxFieldOrder::BottomFieldFirst
                } else {
                    MuxFieldOrder::TopFieldFirst
                };
            }
        }
    } else if is_mpeg2 {
        let mut dec = super::mpeg2::Mpeg2Reader::new();
        for chunk in raw_video_chunks {
            dec.push(chunk);
        }
        dec.finish();
        loop {
            let pics = dec.next_pictures()?;
            if pics.is_empty() {
                break;
            }
            for p in pics {
                frames.push(super::h264::DecodedYuvFrame {
                    width: p.width,
                    height: p.height,
                    y: p.y,
                    u: p.cb,
                    v: p.cr,
                });
            }
        }
    } else if vstream.strf.len() >= 16 {
        let w = u32::from_le_bytes([vstream.strf[4], vstream.strf[5], vstream.strf[6], vstream.strf[7]]) as usize;
        let raw_h = i32::from_le_bytes([vstream.strf[8], vstream.strf[9], vstream.strf[10], vstream.strf[11]]);
        let h = raw_h.unsigned_abs() as usize;
        let bpp = usize::from(u16::from_le_bytes([vstream.strf[14], vstream.strf[15]])) / 8;
        let stride = (w * bpp + 3) & !3;
        for chunk in raw_video_chunks {
            if chunk.len() < stride * h {
                continue;
            }
            let mut rgb = vec![0u8; w * h * 3];
            for y in 0..h {
                let sy = if raw_h > 0 { h - 1 - y } else { y };
                for x in 0..w {
                    let s = sy * stride + x * bpp;
                    let d = (y * w + x) * 3;
                    rgb[d] = chunk[s + 2];
                    rgb[d + 1] = chunk[s + 1];
                    rgb[d + 2] = chunk[s];
                }
            }
            let (y, u, v) = super::color::rgb24_to_yuv420p(&rgb, w, h)?;
            frames.push(super::h264::DecodedYuvFrame { width: w, height: h, y, u, v });
        }
    }

    if frames.is_empty() {
        return Err("AVI contains no decodable frames".into());
    }
    let width = frames[0].width;
    let height = frames[0].height;

    let mut audio_tracks = Vec::new();
    for (idx, st) in streams.iter().enumerate() {
        if &st.kind != b"auds" || audio_raw[idx].is_empty() || st.strf.len() < 16 {
            continue;
        }
        let fmt_tag = u16::from_le_bytes([st.strf[0], st.strf[1]]);
        let channels = usize::from(u16::from_le_bytes([st.strf[2], st.strf[3]]));
        let rate = u32::from_le_bytes([st.strf[4], st.strf[5], st.strf[6], st.strf[7]]);
        let bits = u16::from_le_bytes([st.strf[14], st.strf[15]]);
        if fmt_tag == 0x0001 && bits == 16 && channels > 0 {
            let mut pcm = Vec::with_capacity(audio_raw[idx].len() / 2);
            for pair in audio_raw[idx].chunks_exact(2) {
                pcm.push(f32::from(i16::from_le_bytes([pair[0], pair[1]])) / 32_768.0);
            }
            audio_tracks.push(DecodedAudioTrack {
                name: format!("Sound {}", audio_tracks.len() + 1),
                language: *b"und",
                sample_rate: rate.max(48_000),
                channels,
                samples: pcm,
            });
        } else if fmt_tag == 0x2000 {
            audio_tracks.push(decode_ac3_to_track(
                &audio_raw[idx],
                format!("Sound {}", audio_tracks.len() + 1),
                *b"und",
            )?);
        }
    }

    Ok(DecodedMedia {
        width,
        height,
        fps,
        field_order,
        frames,
        audio_tracks,
    })
}

// ---------- MPEG-TS & MPEG-PS / M2V native YUV 4:2:0 readers

fn read_ts_media(path: &Path) -> R<DecodedMedia> {
    let bytes = std::fs::read(path).map_err(|e| format!("Cannot read transport stream: {e}"))?;
    let tracks = super::transport::demux(&bytes)?;
    let mut video_bytes = Vec::new();
    let mut is_h264 = false;
    let mut audio_tracks = Vec::new();
    for track in tracks {
        match track.codec {
            super::transport::Codec::Video if video_bytes.is_empty() => video_bytes = track.bytes,
            super::transport::Codec::H264 if video_bytes.is_empty() => {
                video_bytes = track.bytes;
                is_h264 = true;
            }
            super::transport::Codec::Video | super::transport::Codec::H264 => {}
            super::transport::Codec::Ac3 => {
                audio_tracks.push(decode_ac3_to_track(
                    &track.bytes,
                    format!("Sound {}", track.pid),
                    track.language,
                )?);
            }
            super::transport::Codec::Aac => {
                audio_tracks.push(decode_adts_to_track(
                    &track.bytes,
                    format!("Sound {}", track.pid),
                    track.language,
                )?);
            }
        }
    }
    if video_bytes.is_empty() {
        return Err("Transport stream has no video track".into());
    }
    if is_h264 {
        let mut dec = super::h264::BaselineH264Decoder::new_annexb();
        let frames = dec.decode_annexb_stream(&video_bytes)?;
        if frames.is_empty() {
            return Err("Transport stream contains no decodable H.264 pictures".into());
        }
        let field_order = if dec.is_interlaced() {
            if dec.top_field_first() == Some(false) {
                MuxFieldOrder::BottomFieldFirst
            } else {
                MuxFieldOrder::TopFieldFirst
            }
        } else {
            MuxFieldOrder::Progressive
        };
        let fps = super::source::probe(path)
            .ok()
            .map(|i| i.fps)
            .filter(|&(n, d)| n > 0 && d > 0)
            .unwrap_or((25, 1));
        return Ok(DecodedMedia {
            width: frames[0].width,
            height: frames[0].height,
            fps,
            field_order,
            frames,
            audio_tracks,
        });
    }
    decode_mpeg2_es(&video_bytes, audio_tracks)
}

fn read_ps_or_m2v_media(path: &Path, is_ps: bool) -> R<DecodedMedia> {
    let mut video_bytes = Vec::new();
    let mut ac3_streams: Vec<(u8, Vec<u8>)> = Vec::new();
    let mut lpcm_streams: Vec<(u8, u32, usize, Vec<f32>)> = Vec::new();
    if is_ps {
        let mut demux = super::ps::PsDemuxer::open(path)?.all_audio();
        while let Some(chunk) = demux.next_chunk()? {
            match chunk.kind {
                super::ps::EsKind::Video => video_bytes.extend_from_slice(&chunk.data),
                super::ps::EsKind::Audio => {
                    let id = chunk.substream_id.unwrap_or(chunk.stream_id);
                    if (0x80..=0x87).contains(&id) {
                        if let Some((_, b)) = ac3_streams.iter_mut().find(|(s, _)| *s == id) {
                            b.extend_from_slice(&chunk.data);
                        } else {
                            ac3_streams.push((id, chunk.data));
                        }
                    } else if (0xA0..=0xA7).contains(&id) {
                        let (rate, channels) = chunk.lpcm_format.unwrap_or((48_000, 2));
                        let mut samples = Vec::with_capacity(chunk.data.len() / 2);
                        for pair in chunk.data.chunks_exact(2) {
                            samples.push(f32::from(i16::from_be_bytes([pair[0], pair[1]])) / 32_768.0);
                        }
                        if let Some((_, _, _, s)) = lpcm_streams.iter_mut().find(|(s, _, _, _)| *s == id) {
                            s.extend_from_slice(&samples);
                        } else {
                            lpcm_streams.push((id, rate, channels, samples));
                        }
                    }
                }
            }
        }
    } else {
        video_bytes = std::fs::read(path).map_err(|e| format!("Cannot read MPEG-2 stream: {e}"))?;
    }

    let mut audio_tracks = Vec::new();
    for (id, bytes) in ac3_streams {
        if !bytes.is_empty() {
            audio_tracks.push(decode_ac3_to_track(
                &bytes,
                format!("Sound {}", id - 0x80 + 1),
                *b"und",
            )?);
        }
    }
    for (id, rate, ch, mut samples) in lpcm_streams {
        let whole = (samples.len() / ch.max(1)) * ch.max(1);
        samples.truncate(whole);
        if !samples.is_empty() {
            audio_tracks.push(DecodedAudioTrack {
                name: format!("Sound {}", id - 0xA0 + 1),
                language: *b"und",
                sample_rate: rate,
                channels: ch,
                samples,
            });
        }
    }
    decode_mpeg2_es(&video_bytes, audio_tracks)
}

fn decode_mpeg2_es(video_bytes: &[u8], audio_tracks: Vec<DecodedAudioTrack>) -> R<DecodedMedia> {
    let seq = super::mpeg2::find_sequence_header(video_bytes);
    let fps = seq
        .map(|s| reduce_fps(u64::from(s.frame_rate_num), u64::from(s.frame_rate_den)))
        .unwrap_or((25, 1));
    let mut dec = super::mpeg2::Mpeg2Reader::new();
    dec.push(video_bytes);
    dec.finish();
    let mut frames = Vec::new();
    let mut saw_tff = false;
    loop {
        let pics = dec.next_pictures()?;
        if pics.is_empty() {
            break;
        }
        for p in pics {
            if p.top_field_first {
                saw_tff = true;
            }
            frames.push(super::h264::DecodedYuvFrame {
                width: p.width,
                height: p.height,
                y: p.y,
                u: p.cb,
                v: p.cr,
            });
        }
    }
    if frames.is_empty() {
        return Err("MPEG-2 stream contains no decodable pictures".into());
    }
    let field_order = if saw_tff {
        MuxFieldOrder::TopFieldFirst
    } else {
        MuxFieldOrder::Progressive
    };
    Ok(DecodedMedia {
        width: frames[0].width,
        height: frames[0].height,
        fps,
        field_order,
        frames,
        audio_tracks,
    })
}
