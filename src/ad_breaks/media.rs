use super::{
    analysis::{self, Audio, StreamingAudioBinner, Visual},
    retained_time, Cut, Thresholds, R,
};
use crate::audio_mastering::Soundtrack;
use crate::footage::{self, Clip};
use crate::interchange_atoms::Chapter;
use crate::media_pipeline::{
    self,
    aac_lc::AacLcStreamDecoder,
    compute::parallel_map,
    ffv1::{decode_ffv1_frame, Ffv1Encoder},
    h264::BaselineH264Decoder,
    mkv,
    mp4::{
        self,
        sample_edits::{SampleEntry, TrackEdit},
    },
    mpeg2::{DecodedFrame, Mpeg2Reader},
    source,
    types::{MarkerKind, MarkerSpan},
};
use crate::scene_qc::Picture;
use disc_library::memory_budget::{self, BudgetPolicy, ResourceMode};
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

struct SubtitleStream {
    codec_id: String,
    codec_private: Vec<u8>,
    language: [u8; 3],
    name: String,
    blocks: Vec<mkv::MkvBlock>,
}

struct OutSubtitleBlock {
    track_number: u64,
    pts_ms: u64,
    duration_ms: Option<u64>,
    data: Vec<u8>,
}

struct WaveStreamMeta {
    fmt_chunk: Vec<u8>,
    code: u16,
    channels: usize,
    sample_rate: u32,
    bits: u16,
    sample_stride: usize,
    block_align: usize,
    data_offset: u64,
    total_frames: u64,
}

#[derive(Debug)]
pub(super) struct NativeTapeMeta {
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) field_order: crate::vhs_restore::FieldOrder,
    pub(super) frame_count: usize,
    pub(super) channels: usize,
    pub(super) sample_rate: u32,
    pub(super) sound_frames: u64,
    pub(super) frames_offset: u64,
    pub(super) sound_offset: u64,
    pub(super) frame_bytes: usize,
}

struct MkvStreamMeta {
    index: mkv::MkvStreamIndex,
    video_track: Option<mkv::MkvDemuxTrack>,
    audio_tracks: Vec<mkv::MkvDemuxTrack>,
}

enum Media {
    Movie {
        tracks: Vec<mp4::Mp4Track>,
        movie_clock: u64,
        edits: Vec<(u64, u64)>,
    },
    Native(NativeTapeMeta),
    Wave(WaveStreamMeta),
    Matroska(MkvStreamMeta),
    Tape(Clip),
    Decoded(Clip),
}

pub(super) struct Recording {
    pub duration: u64,
    pub pictures: Vec<(u64, Visual)>,
    pub audio_bins: Option<Vec<Option<Audio>>>,
    pub has_audio: bool,
    pub streamed: bool,
    pub peak_working_bytes: u64,
    pub effective_stream_chunk_bytes: u64,
    pub effective_audio_working_bytes: u64,
    copy_chunk_bytes: usize,
    sound: Option<Soundtrack>,
    media: Media,
    subtitles: Vec<SubtitleStream>,
    // Display times suitable for a splice, in source order.
    starts: Vec<u64>,
    resumes: Vec<u64>,
}

const DEFAULT_YOLO_STREAM_CHUNK_BYTES: u64 = 8 * 1024 * 1024;
const DEFAULT_AUDIO_WORKING_BYTES: u64 = 2 * 1024 * 1024;
const DEFAULT_IO_COPY_BYTES: usize = 256 * 1024;

pub(crate) fn streaming_chunk_bytes(policy: &BudgetPolicy, cfg: &Thresholds) -> u64 {
    if cfg.stream_chunk_bytes > 0 {
        return cfg.stream_chunk_bytes;
    }
    match policy.mode {
        ResourceMode::Yolo => DEFAULT_YOLO_STREAM_CHUNK_BYTES,
        ResourceMode::Standard | ResourceMode::Performance => {
            let ceiling = policy.system_ceiling();
            (ceiling / 16).clamp(64 * 1024, 4 * 1024 * 1024)
        }
    }
}

pub(crate) fn audio_working_bytes(
    policy: &BudgetPolicy,
    cfg: &Thresholds,
    chunk_budget: u64,
) -> u64 {
    if cfg.audio_working_bytes > 0 {
        return cfg.audio_working_bytes;
    }
    match policy.mode {
        ResourceMode::Yolo => chunk_budget,
        ResourceMode::Standard | ResourceMode::Performance => {
            chunk_budget.min(DEFAULT_AUDIO_WORKING_BYTES)
        }
    }
}

fn io_copy_buffer_bytes(cfg: &Thresholds, chunk_budget: u64) -> usize {
    if cfg.stream_chunk_bytes > 0 {
        usize::try_from(chunk_budget)
            .unwrap_or(usize::MAX)
            .max(4096)
    } else {
        DEFAULT_IO_COPY_BYTES
    }
}

fn reserve_working_budget(
    policy: &BudgetPolicy,
    bytes: u64,
    peak: &mut u64,
) -> R<memory_budget::DispatchLease> {
    let lease = memory_budget::reserve_dispatch(policy, bytes.max(1), None)?;
    *peak = (*peak).max(bytes);
    Ok(lease)
}

fn parse_wave_format(body: &[u8]) -> R<(u16, usize, u32, u16, usize)> {
    if body.len() < 16 {
        return Err("The format chunk is too short".into());
    }
    let raw_code = u16::from_le_bytes([body[0], body[1]]);
    let channels = usize::from(u16::from_le_bytes([body[2], body[3]]));
    let rate = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
    let block_align = usize::from(u16::from_le_bytes([body[12], body[13]]));
    let bits = u16::from_le_bytes([body[14], body[15]]);
    let code = if raw_code == 0xfffe && body.len() >= 26 {
        u16::from_le_bytes([body[24], body[25]])
    } else {
        raw_code
    };
    if channels == 0 || rate == 0 {
        return Err("Invalid wave audio clock".into());
    }
    let sample_stride = match (code, bits) {
        (1, 8) => 1,
        (1, 16) => 2,
        (1, 24) => 3,
        (1, 32) => 4,
        (3, 32) => 4,
        (3, 64) => 8,
        _ => {
            return Err(format!(
                "The wave file holds an encoding this module does not read: {code}/{bits}"
            ))
        }
    };
    if block_align == 0 || block_align != channels * sample_stride {
        return Err("Wave sample alignment mismatch".into());
    }
    Ok((code, channels, rate, bits, sample_stride))
}

fn decode_wave_chunk(
    raw: &[u8],
    channels: usize,
    bits: u16,
    code: u16,
    sample_stride: usize,
    out: &mut Vec<f32>,
) {
    out.clear();
    let frames = raw.len() / (sample_stride * channels);
    out.reserve(frames * channels);
    for frame in 0..frames {
        for ch in 0..channels {
            let at = (frame * channels + ch) * sample_stride;
            let s = match (code, bits) {
                (1, 8) => (f32::from(raw[at]) - 128.0) / 128.0,
                (1, 16) => f32::from(i16::from_le_bytes([raw[at], raw[at + 1]])) / 32768.0,
                (1, 24) => {
                    let v = u32::from_le_bytes([raw[at], raw[at + 1], raw[at + 2], 0]);
                    let signed = if v & 0x80_0000 != 0 {
                        (v | 0xFF00_0000) as i32
                    } else {
                        v as i32
                    };
                    signed as f32 / 8_388_608.0
                }
                (1, 32) => {
                    i32::from_le_bytes([raw[at], raw[at + 1], raw[at + 2], raw[at + 3]]) as f32
                        / 2_147_483_648.0
                }
                (3, 32) => f32::from_le_bytes([raw[at], raw[at + 1], raw[at + 2], raw[at + 3]]),
                (3, 64) => f64::from_le_bytes([
                    raw[at],
                    raw[at + 1],
                    raw[at + 2],
                    raw[at + 3],
                    raw[at + 4],
                    raw[at + 5],
                    raw[at + 6],
                    raw[at + 7],
                ]) as f32,
                _ => 0.0,
            };
            out.push(s);
        }
    }
}

fn parse_wave_stream_meta(file: &mut File) -> R<WaveStreamMeta> {
    let file_len = file.metadata().map_err(|e| e.to_string())?.len();
    file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    let mut header = [0u8; 12];
    file.read_exact(&mut header)
        .map_err(|_| "Truncated wave header".to_string())?;
    let is_rf64 = &header[..4] == b"RF64";
    if (!is_rf64 && &header[..4] != b"RIFF") || &header[8..12] != b"WAVE" {
        return Err("The file is not a wave file".into());
    }
    let mut pos = 12u64;
    let mut ds64_data_size: Option<u64> = None;
    let mut fmt_chunk: Option<Vec<u8>> = None;
    let mut data_span: Option<(u64, u64)> = None;
    while pos + 8 <= file_len {
        file.seek(SeekFrom::Start(pos)).map_err(|e| e.to_string())?;
        let mut chunk = [0u8; 8];
        if file.read_exact(&mut chunk).is_err() {
            break;
        }
        let raw_size = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        let size = if is_rf64 && &chunk[..4] == b"data" && raw_size == u32::MAX {
            ds64_data_size.ok_or("The RF64 wave file carries no ds64 size for its data chunk")?
        } else {
            u64::from(raw_size)
        };
        let body_start = pos + 8;
        let body_end = body_start
            .checked_add(size)
            .ok_or("Wave chunk size overflow")?;
        if body_end > file_len {
            return Err("Truncated wave chunk".into());
        }
        match &chunk[..4] {
            b"ds64" if size >= 28 => {
                let mut buf = [0u8; 28];
                file.read_exact(&mut buf).map_err(|e| e.to_string())?;
                ds64_data_size = Some(u64::from_le_bytes(buf[8..16].try_into().unwrap()));
            }
            b"fmt " => {
                if size > 64 * 1024 {
                    return Err("The wave format chunk is unexpectedly large".into());
                }
                let mut body = vec![0u8; size as usize];
                file.read_exact(&mut body).map_err(|e| e.to_string())?;
                fmt_chunk = Some(body);
            }
            b"data" => {
                if data_span.is_some() {
                    return Err("Multiple wave data chunks".into());
                }
                data_span = Some((body_start, size));
            }
            _ => {}
        }
        pos = body_end.checked_add(size & 1).ok_or("Wave chunk offset overflow")?;
    }
    let fmt = fmt_chunk.ok_or("Missing wave format")?;
    let (data_offset, data_size) = data_span.ok_or("Missing wave data")?;
    let (code, channels, sample_rate, bits, sample_stride) = parse_wave_format(&fmt)?;
    let block_align = channels * sample_stride;
    if data_size == 0 || data_size % block_align as u64 != 0 {
        return Err("Wave sample alignment mismatch".into());
    }
    let total_frames = data_size / block_align as u64;
    Ok(WaveStreamMeta {
        fmt_chunk: fmt,
        code,
        channels,
        sample_rate,
        bits,
        sample_stride,
        block_align,
        data_offset,
        total_frames,
    })
}

fn stream_wave_audio_bins(
    file: &mut File,
    meta: &WaveStreamMeta,
    policy: &BudgetPolicy,
    cfg: &Thresholds,
    chunk_budget: u64,
    audio_budget: u64,
    peak: &mut u64,
) -> R<(Vec<Option<Audio>>, u64)> {
    let budget = if cfg.audio_working_bytes > 0 {
        audio_budget
    } else {
        chunk_budget
    };
    let per_frame_mem = (meta.block_align + meta.channels * 4).max(1) as u64;
    let computed_frames = (budget / per_frame_mem) as usize;
    let chunk_frames = if cfg.audio_working_bytes > 0
        || cfg.stream_chunk_bytes > 0
        || policy.mode == ResourceMode::Yolo
    {
        computed_frames
            .max(1)
            .min(usize::try_from(meta.total_frames).unwrap_or(usize::MAX).max(1))
    } else {
        computed_frames.clamp(1024, (meta.sample_rate as usize).saturating_mul(10).max(1024))
    };
    let raw_bytes = chunk_frames * meta.block_align;
    let f32_bytes = chunk_frames * meta.channels * 4;
    let _lease = reserve_working_budget(policy, (raw_bytes + f32_bytes) as u64, peak)?;

    file.seek(SeekFrom::Start(meta.data_offset))
        .map_err(|e| e.to_string())?;
    let mut raw = vec![0u8; raw_bytes];
    let mut pcm = Vec::with_capacity(chunk_frames * meta.channels);
    let mut binner = StreamingAudioBinner::new(meta.sample_rate, meta.channels, 0);
    let mut remaining = meta.total_frames;
    while remaining > 0 {
        let take_frames = (remaining as usize).min(chunk_frames);
        let need = take_frames * meta.block_align;
        file.read_exact(&mut raw[..need])
            .map_err(|e| format!("Truncated wave audio: {e}"))?;
        decode_wave_chunk(
            &raw[..need],
            meta.channels,
            meta.bits,
            meta.code,
            meta.sample_stride,
            &mut pcm,
        );
        binner.push_samples(&pcm)?;
        remaining -= take_frames as u64;
    }
    let duration = ms(meta.total_frames, meta.sample_rate);
    Ok((binner.finish(duration), duration))
}

pub(super) fn read_disctape_header(path: &Path, file: &mut File) -> R<NativeTapeMeta> {
    crate::tape_media::validate_regular_source_path(path)?;
    let file_len = file.metadata().map_err(|e| e.to_string())?.len();
    file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    let mut hdr = [0u8; 49];
    file.read_exact(&mut hdr)
        .map_err(|_| "The capture is cut short".to_string())?;
    if hdr[..crate::vhs_restore::CONTAINER_MAGIC.len()] != crate::vhs_restore::CONTAINER_MAGIC {
        return Err(format!("{} is not a tape capture", path.display()));
    }
    let u32_at = |o: usize| u32::from_le_bytes(hdr[o..o + 4].try_into().unwrap());
    let u64_at = |o: usize| u64::from_le_bytes(hdr[o..o + 8].try_into().unwrap());
    let version = u32_at(9);
    if version != crate::vhs_restore::CONTAINER_VERSION {
        return Err(format!("Capture version {version} is not supported"));
    }
    let width = u32_at(13) as usize;
    let height = u32_at(17) as usize;
    let field_order = crate::vhs_restore::FieldOrder::from_id(u32_at(21))?;
    let frame_count = usize::try_from(u64_at(25)).map_err(|_| "Capture frame count overflow")?;
    let channels = u32_at(33) as usize;
    let sample_rate = u32_at(37);
    let sound_frames = u64_at(41);
    if width < 2 || height < 2 || width % 2 != 0 || height % 2 != 0 {
        return Err("Tape pictures use even 4:2:0 geometry".into());
    }
    if frame_count == 0 {
        return Err("Capture holds 0 pictures".into());
    }
    if channels > 64 {
        return Err(format!("Capture holds {channels} sound channels"));
    }
    let plane = width.checked_mul(height).ok_or("Capture geometry overflows")?;
    let cplane = (width / 2)
        .checked_mul(height / 2)
        .ok_or("Capture geometry overflows")?;
    let frame_bytes = cplane
        .checked_mul(2)
        .and_then(|c| plane.checked_add(c))
        .ok_or("Capture frame size overflows")?;
    let frames_bytes = (frame_count as u64)
        .checked_mul(frame_bytes as u64)
        .ok_or("Capture video size overflows")?;
    let sound_bytes = sound_frames
        .checked_mul(channels as u64)
        .and_then(|n| n.checked_mul(4))
        .ok_or("Capture sound size overflows")?;
    let frames_offset = 49u64;
    let sound_offset = frames_offset
        .checked_add(frames_bytes)
        .ok_or("Capture offset overflow")?;
    let required = sound_offset
        .checked_add(sound_bytes)
        .ok_or("The capture is cut short")?;
    if required > file_len {
        return Err("The capture is cut short".into());
    }
    Ok(NativeTapeMeta {
        width,
        height,
        field_order,
        frame_count,
        channels,
        sample_rate,
        sound_frames,
        frames_offset,
        sound_offset,
        frame_bytes,
    })
}

fn stream_mp4_audio_bins(
    file: &mut File,
    track: &mp4::Mp4Track,
    a_media_start: u64,
    delay_ms: u64,
    policy: &BudgetPolicy,
    cfg: &Thresholds,
    chunk_budget: u64,
    audio_budget: u64,
    peak: &mut u64,
) -> R<(Vec<Option<Audio>>, u64)> {
    let push_with_skip = |binner: &mut StreamingAudioBinner,
                              skip_remaining: &mut u64,
                              channels: usize,
                              pcm: &[f32]|
     -> R<()> {
        if pcm.is_empty() {
            return Ok(());
        }
        if pcm.len() % channels != 0 || pcm.iter().any(|v| !v.is_finite()) {
            return Err("Invalid audio samples".into());
        }
        let frames = (pcm.len() / channels) as u64;
        if *skip_remaining >= frames {
            *skip_remaining -= frames;
            return Ok(());
        }
        let offset_samples = (*skip_remaining as usize) * channels;
        *skip_remaining = 0;
        binner.push_samples(&pcm[offset_samples..])
    };

    let (sample_rate, binner) = if track.codec == "mp4a" {
        let (rate, ch_u16) =
            crate::media_pipeline::aac_lc::validate_aac_lc_config(track.aac_config())?;
        let channels = usize::from(ch_u16);
        let aac_reserve = if cfg.audio_working_bytes > 0 {
            audio_budget
        } else {
            (1024 * channels * 4 * 16 + 64 * 1024) as u64
        };
        let _lease = reserve_working_budget(policy, aac_reserve, peak)?;
        let mut decoder = AacLcStreamDecoder::new(channels, rate)?;
        let mut binner = StreamingAudioBinner::new(rate, channels, delay_ms);
        let mut skip_remaining =
            (a_media_start as u128 * u128::from(rate) / u128::from(track.timescale)) as u64;
        let mut sample_buf = Vec::new();
        let mut pcm_buf = Vec::with_capacity(1024 * channels);
        for index in 0..track.sizes.len() {
            mp4::read_sample_into(file, track, index, &mut sample_buf)?;
            pcm_buf.clear();
            decoder.decode_frame(&sample_buf, &mut pcm_buf)?;
            push_with_skip(&mut binner, &mut skip_remaining, channels, &pcm_buf)?;
        }
        (rate, binner)
    } else if matches!(
        track.codec.as_str(),
        "sowt" | "twos" | "fl32" | "in24" | "in32" | "lpcm"
    ) {
        let channels = usize::from(track.channels.max(1));
        let rate = track.sample_rate.max(1);
        let word_bytes: usize = match track.codec.as_str() {
            "in24" => 3,
            "in32" | "fl32" => 4,
            _ => 2,
        };
        let frame_bytes = channels * word_bytes;
        let pcm_budget = if cfg.audio_working_bytes > 0 {
            audio_budget
        } else {
            chunk_budget
        };
        let computed_pcm_frames =
            (pcm_budget / ((frame_bytes + channels * 4) as u64).max(1)) as usize;
        let max_pcm_frames = if cfg.audio_working_bytes > 0
            || cfg.stream_chunk_bytes > 0
            || policy.mode == ResourceMode::Yolo
        {
            computed_pcm_frames.max(1)
        } else {
            computed_pcm_frames.clamp(1024, (rate as usize).saturating_mul(10).max(1024))
        };
        let _lease = reserve_working_budget(
            policy,
            (max_pcm_frames * (frame_bytes + channels * 4)) as u64,
            peak,
        )?;
        let mut binner = StreamingAudioBinner::new(rate, channels, delay_ms);
        let mut skip_remaining =
            (a_media_start as u128 * u128::from(rate) / u128::from(track.timescale)) as u64;
        let mut raw_buf = Vec::new();
        let mut pcm_buf = Vec::with_capacity(max_pcm_frames * channels);
        let decode_pcm = |raw: &[u8], out: &mut Vec<f32>| {
            out.clear();
            match track.codec.as_str() {
                "sowt" => out.extend(
                    raw.chunks_exact(2)
                        .map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0),
                ),
                "twos" | "lpcm" => out.extend(
                    raw.chunks_exact(2)
                        .map(|c| f32::from(i16::from_be_bytes([c[0], c[1]])) / 32768.0),
                ),
                "in24" => out.extend(raw.chunks_exact(3).map(|c| {
                    let v = ((i32::from(c[0]) << 24)
                        | (i32::from(c[1]) << 16)
                        | (i32::from(c[2]) << 8))
                        >> 8;
                    (f64::from(v) / 8_388_608.0) as f32
                })),
                "in32" => out.extend(raw.chunks_exact(4).map(|c| {
                    i32::from_be_bytes([c[0], c[1], c[2], c[3]]) as f32 / 2_147_483_648.0
                })),
                _ => out.extend(
                    raw.chunks_exact(4)
                        .map(|c| f32::from_be_bytes([c[0], c[1], c[2], c[3]])),
                ),
            }
        };
        let mut carry: Vec<u8> = Vec::new();
        for index in 0..track.sizes.len() {
            mp4::read_sample_into(file, track, index, &mut raw_buf)?;
            carry.extend_from_slice(&raw_buf);
            if carry.len() >= max_pcm_frames * frame_bytes || index + 1 == track.sizes.len() {
                let usable = (carry.len() / frame_bytes) * frame_bytes;
                if usable > 0 {
                    decode_pcm(&carry[..usable], &mut pcm_buf);
                    push_with_skip(&mut binner, &mut skip_remaining, channels, &pcm_buf)?;
                    carry.drain(..usable);
                }
            }
        }
        (rate, binner)
    } else if track.codec == "alac" {
        let batch_pkts = 64usize;
        let _lease = reserve_working_budget(policy, audio_budget, peak)?;
        let mut binner: Option<StreamingAudioBinner> = None;
        let mut skip_remaining = 0u64;
        let mut rate = 0u32;
        let mut batch = Vec::with_capacity(batch_pkts);
        for index in 0..track.sizes.len() {
            batch.push(mp4::read_sample(file, track, index)?);
            if batch.len() == batch_pkts || index + 1 == track.sizes.len() {
                let decoded = disc_library::audio_codecs::alac::decode_alac_packets(
                    &track.alac_cookie,
                    &batch,
                )?;
                batch.clear();
                if binner.is_none() {
                    rate = decoded.sample_rate;
                    skip_remaining = (a_media_start as u128 * u128::from(rate)
                        / u128::from(track.timescale)) as u64;
                    binner = Some(StreamingAudioBinner::new(rate, decoded.channels, delay_ms));
                }
                if let Some(b) = binner.as_mut() {
                    push_with_skip(b, &mut skip_remaining, decoded.channels, &decoded.samples)?;
                }
            }
        }
        let binner = binner.ok_or("Empty ALAC audio track")?;
        (rate, binner)
    } else if track.is_ac3 || matches!(track.codec.as_str(), ".mp2" | ".mp3") {
        let batch_pkts = 64usize;
        let _lease = reserve_working_budget(policy, audio_budget, peak)?;
        let mut binner: Option<StreamingAudioBinner> = None;
        let mut skip_remaining = 0u64;
        let mut rate = 0u32;
        let mut batch = Vec::new();
        for index in 0..track.sizes.len() {
            batch.extend(mp4::read_sample(file, track, index)?);
            if (index + 1) % batch_pkts == 0 || index + 1 == track.sizes.len() {
                let decoded = if track.is_ac3 {
                    footage::pcm_from_ac3(&batch)?
                } else {
                    footage::pcm_from_mp2(&batch)?
                };
                batch.clear();
                if binner.is_none() {
                    rate = decoded.sample_rate;
                    skip_remaining = (a_media_start as u128 * u128::from(rate)
                        / u128::from(track.timescale)) as u64;
                    binner = Some(StreamingAudioBinner::new(rate, decoded.channels, delay_ms));
                }
                if let Some(b) = binner.as_mut() {
                    push_with_skip(b, &mut skip_remaining, decoded.channels, &decoded.samples)?;
                }
            }
        }
        let binner = binner.ok_or("Empty compressed audio track")?;
        (rate, binner)
    } else {
        return Err(format!(
            "Audio codec {} is not decodable; sound cannot be preserved",
            track.codec
        ));
    };

    let kept_frames = binner.total_frames();
    if kept_frames == 0 {
        return Err("Audio edit exceeds the decoded recording".into());
    }
    let audio_duration = ms(kept_frames, sample_rate) + delay_ms;
    Ok((binner.finish(audio_duration), audio_duration))
}

fn can_stream_mkv_video(codec_id: &str) -> bool {
    matches!(codec_id, "V_FFV1" | "V_MPEG4/ISO/AVC" | "V_VP8" | "V_MS/VFW/FOURCC")
}

fn can_stream_mkv_audio(codec_id: &str) -> bool {
    matches!(codec_id, "A_PCM/FLOAT/IEEE" | "A_PCM/INT/LIT")
}

fn decode_mkv_pcm_block(
    codec_id: &str,
    bit_depth: u16,
    raw: &[u8],
    out: &mut Vec<f32>,
) -> R<()> {
    out.clear();
    match (codec_id, bit_depth) {
        ("A_PCM/FLOAT/IEEE", 32) | ("A_PCM/FLOAT/IEEE", 0) => {
            if raw.len() % 4 != 0 {
                return Err("Truncated Matroska float PCM block".into());
            }
            out.extend(
                raw.chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
            );
            Ok(())
        }
        ("A_PCM/INT/LIT", 16) | ("A_PCM/INT/LIT", 0) => {
            if raw.len() % 2 != 0 {
                return Err("Truncated Matroska 16-bit PCM block".into());
            }
            out.extend(
                raw.chunks_exact(2)
                    .map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0),
            );
            Ok(())
        }
        ("A_PCM/INT/LIT", 24) => {
            if raw.len() % 3 != 0 {
                return Err("Truncated Matroska 24-bit PCM block".into());
            }
            out.extend(raw.chunks_exact(3).map(|c| {
                let v = u32::from_le_bytes([c[0], c[1], c[2], 0]);
                let signed = if v & 0x80_0000 != 0 {
                    (v | 0xFF00_0000) as i32
                } else {
                    v as i32
                };
                signed as f32 / 8_388_608.0
            }));
            Ok(())
        }
        _ => Err(format!("Unsupported Matroska PCM format {codec_id}/{bit_depth}")),
    }
}

fn vfw_dib_thumbnail(codec_private: &[u8], data: &[u8], width: usize, height: usize) -> R<Picture> {
    if codec_private.len() < 20 {
        return Err("Invalid Matroska bitmap header".into());
    }
    let depth = u16::from_le_bytes([codec_private[14], codec_private[15]]);
    let h_signed = i32::from_le_bytes(codec_private[8..12].try_into().unwrap());
    let top_down = h_signed < 0;
    let bpp = match depth {
        24 => 3usize,
        32 => 4usize,
        _ => return Err("Unsupported Matroska bitmap depth".into()),
    };
    let stride = (width * bpp).next_multiple_of(4);
    if data.len() < stride * height {
        return Err("Truncated Matroska bitmap frame".into());
    }
    let mut p = Picture::solid(W as u32, H as u32, 0);
    for i in 0..W * H {
        let sx = (i % W) * width / W;
        let sy = (i / W) * height / H;
        let row = if top_down { sy } else { height - 1 - sy };
        let pos = row * stride + sx * bpp;
        let (b, g, r) = (data[pos] as i32, data[pos + 1] as i32, data[pos + 2] as i32);
        p.luma[i] = (((66 * r + 129 * g + 25 * b + 128) >> 8) + 16) as u8;
        if i % 2 == 0 && (i / W) % 2 == 0 {
            let c = (i / W / 2) * (W / 2) + (i % W) / 2;
            p.cb[c] = (((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128) as u8;
            p.cr[c] = (((112 * r - 94 * g - 18 * b + 128) >> 8) + 128) as u8;
        }
    }
    Ok(p)
}

fn ms(samples: u64, rate: u32) -> u64 {
    ((samples as u128 * 1000 + u128::from(rate) / 2) / u128::from(rate)) as u64
}

fn scale_round(value: u64, num: u64, den: u64) -> R<u64> {
    if den == 0 {
        return Err("Invalid clock denominator".into());
    }
    u64::try_from((u128::from(value) * u128::from(num) + u128::from(den) / 2) / u128::from(den))
        .map_err(|_| "Timestamp scaling overflow".into())
}

fn map_ms(t: u64, cuts: &[Cut]) -> u64 {
    let mut removed = 0u64;
    for c in cuts {
        if t <= c.start_ms {
            break;
        }
        removed += t.min(c.end_ms) - c.start_ms;
    }
    t - removed
}

fn map_ticks(t: u64, cuts: &[(u64, u64)]) -> u64 {
    let mut removed = 0u64;
    for &(start, end) in cuts {
        if t <= start {
            break;
        }
        removed += t.min(end) - start;
    }
    t - removed
}

fn has_reordering(track: &mp4::Mp4Track) -> bool {
    let Some(&first) = track.composition_offsets.first() else {
        return false;
    };
    track.composition_offsets.iter().any(|&v| v != first)
}

fn track_clock(
    track: &mp4::Mp4Track,
    orig_media_start: u64,
    orig_delay_movie: u64,
    movie_clock: u64,
) -> R<(Vec<u64>, Vec<u64>)> {
    if track.timescale == 0
        || track.sizes.len() != track.sample_durations.len()
        || track.sample_durations.contains(&0)
        || track.sizes.is_empty()
    {
        return Err("Incomplete sample timing".into());
    }
    let delay_ms = scale_round(orig_delay_movie, 1000, movie_clock)?;
    let mut ticks = 0u64;
    let mut decode_ticks = Vec::with_capacity(track.sizes.len());
    let mut times = Vec::with_capacity(track.sizes.len());
    for (i, &d) in track.sample_durations.iter().enumerate() {
        decode_ticks.push(ticks);
        let ctts = i128::from(track.composition_offsets.get(i).copied().unwrap_or(0));
        let pts = i128::from(ticks) + ctts - i128::from(orig_media_start);
        times.push(ms(pts.max(0) as u64, track.timescale) + delay_ms);
        ticks = ticks
            .checked_add(u64::from(d))
            .ok_or("Track duration overflow")?;
    }
    Ok((decode_ticks, times))
}

fn track_duration_ms(
    track: &mp4::Mp4Track,
    orig_media_start: u64,
    orig_delay_movie: u64,
    movie_clock: u64,
) -> R<u64> {
    let delay_ms = scale_round(orig_delay_movie, 1000, movie_clock)?;
    if track.composition_offsets.is_empty() {
        return Ok(ms(
            track.duration_ticks.saturating_sub(orig_media_start),
            track.timescale,
        ) + delay_ms);
    }
    let mut ticks = 0u64;
    let mut max_end = 0u64;
    for (i, &d) in track.sample_durations.iter().enumerate() {
        let ctts = i128::from(track.composition_offsets.get(i).copied().unwrap_or(0));
        let end = i128::from(ticks) + i128::from(d) + ctts - i128::from(orig_media_start);
        if end > 0 {
            max_end = max_end.max(end as u64);
        }
        ticks = ticks
            .checked_add(u64::from(d))
            .ok_or("Track duration overflow")?;
    }
    Ok(ms(max_end, track.timescale) + delay_ms)
}

fn sample_index_at(track: &mp4::Mp4Track, times: &[u64], target_ms: u64, min_idx: usize) -> usize {
    if track.is_video() && has_reordering(track) && !track.sync_samples.is_empty() {
        if target_ms == 0 && min_idx == 0 {
            return 0;
        }
        for &sync_one_based in &track.sync_samples {
            let idx = (sync_one_based as usize).saturating_sub(1);
            if idx >= min_idx && idx < times.len() && times[idx] >= target_ms {
                return idx;
            }
        }
        return times.len();
    }
    min_idx + times[min_idx..].partition_point(|&v| v < target_ms)
}

fn recompute_track_elst(
    track: &mp4::Mp4Track,
    orig_media_start: u64,
    orig_delay_movie: u64,
    movie_clock: u64,
    first_kept: usize,
    first_decode_tick: u64,
    cuts_before_first: &[Cut],
) -> R<(u64, u64)> {
    if cuts_before_first.is_empty() && first_kept == 0 {
        return Ok((orig_media_start, orig_delay_movie));
    }
    let scale = u64::from(track.timescale);
    let c0 = i128::from(
        track
            .composition_offsets
            .get(first_kept)
            .copied()
            .unwrap_or(0),
    );
    let orig_delay_track = i128::from(scale_round(orig_delay_movie, scale, movie_clock)?);
    let orig_pts_track =
        orig_delay_track + i128::from(first_decode_tick) + c0 - i128::from(orig_media_start);

    let removed_ms: u64 = cuts_before_first.iter().map(|c| c.end_ms - c.start_ms).sum();
    let removed_track = i128::from(scale_round(removed_ms, scale, 1000)?);

    if let Some(last_cut) = cuts_before_first.last() {
        let cut_end_track = i128::from(scale_round(last_cut.end_ms, scale, 1000)?);
        if orig_pts_track < cut_end_track {
            let trim_track = cut_end_track - orig_pts_track;
            let resume_ms = last_cut.end_ms.saturating_sub(removed_ms);
            let new_delay_movie = scale_round(resume_ms, movie_clock, 1000)?;
            let media_start = c0 + trim_track;
            if media_start >= 0 {
                return Ok((
                    u64::try_from(media_start).map_err(|_| "Media start overflow")?,
                    new_delay_movie,
                ));
            }
            let extra_delay = scale_round(
                u64::try_from(-media_start).map_err(|_| "Delay overflow")?,
                movie_clock,
                scale,
            )?;
            return Ok((
                0,
                new_delay_movie
                    .checked_add(extra_delay)
                    .ok_or("Track delay overflow")?,
            ));
        }
    }

    let target_pts_track = orig_pts_track - removed_track;
    if target_pts_track >= 0 && c0 >= 0 {
        let new_delay_movie = scale_round(
            u64::try_from(target_pts_track).map_err(|_| "Delay overflow")?,
            movie_clock,
            scale,
        )?;
        let new_media_start = u64::try_from(c0).map_err(|_| "Media start overflow")?;
        Ok((new_media_start, new_delay_movie))
    } else {
        let offset = target_pts_track - c0;
        if offset >= 0 {
            let new_delay_movie = scale_round(
                u64::try_from(offset).map_err(|_| "Delay overflow")?,
                movie_clock,
                scale,
            )?;
            Ok((0, new_delay_movie))
        } else {
            let new_media_start =
                u64::try_from(-offset).map_err(|_| "Media start overflow")?;
            Ok((new_media_start, 0))
        }
    }
}

fn is_pgs_clear(data: &[u8]) -> bool {
    let mut pos = 0usize;
    while pos + 3 <= data.len() {
        let seg_type = data[pos];
        let seg_len = u16::from_be_bytes([data[pos + 1], data[pos + 2]]) as usize;
        let body_start = pos + 3;
        let body_end = body_start + seg_len;
        if body_end > data.len() {
            break;
        }
        if seg_type == 0x16 && seg_len >= 11 {
            return data[body_start + 10] == 0;
        }
        pos = body_end;
    }
    false
}

fn trim_mkv_subtitles(
    track_number: u64,
    stream: &SubtitleStream,
    cuts: &[Cut],
    source_duration: u64,
) -> Vec<OutSubtitleBlock> {
    let mut blocks = stream.blocks.clone();
    blocks.sort_by_key(|b| b.pts_ms);
    let mut out = Vec::new();
    let is_pgs = stream.codec_id == "S_HDMV/PGS";
    let mut pgs_active = false;

    for (idx, blk) in blocks.iter().enumerate() {
        if let Some(dur) = blk.duration_ms {
            let out_start = map_ms(blk.pts_ms, cuts);
            let out_end = map_ms(blk.pts_ms.saturating_add(dur), cuts);
            if out_end > out_start {
                out.push(OutSubtitleBlock {
                    track_number,
                    pts_ms: out_start,
                    duration_ms: Some(out_end - out_start),
                    data: blk.data.clone(),
                });
            }
        } else if is_pgs {
            let next_pts = blocks
                .get(idx + 1)
                .map_or(source_duration.max(blk.pts_ms.saturating_add(1)), |b| {
                    b.pts_ms.max(blk.pts_ms)
                });
            let out_start = map_ms(blk.pts_ms, cuts);
            let out_end = map_ms(next_pts, cuts);
            let visible = out_end > out_start
                || (idx + 1 == blocks.len() && retained_time(blk.pts_ms, cuts).is_some());
            if !visible {
                continue;
            }
            let clear = is_pgs_clear(&blk.data);
            if clear {
                if !pgs_active {
                    continue;
                }
                pgs_active = false;
            } else {
                pgs_active = true;
            }
            out.push(OutSubtitleBlock {
                track_number,
                pts_ms: out_start,
                duration_ms: None,
                data: blk.data.clone(),
            });
        } else if let Some(out_pts) = retained_time(blk.pts_ms, cuts) {
            out.push(OutSubtitleBlock {
                track_number,
                pts_ms: out_pts,
                duration_ms: None,
                data: blk.data.clone(),
            });
        }
    }
    out
}

const W: usize = 80;
const H: usize = 48;

fn plane(data: &[u8], width: usize, height: usize, step: usize) -> Vec<u8> {
    let (w, h) = (W / step, H / step);
    (0..w * h)
        .map(|i| data[(i / w * height / h) * width + (i % w * width / w)])
        .collect()
}

fn rgb(frame: &[u8], width: usize, height: usize) -> Picture {
    let mut p = Picture::solid(W as u32, H as u32, 0);
    for i in 0..W * H {
        let pos = ((i / W * height / H) * width + (i % W * width / W)) * 3;
        let (r, g, b) = (
            frame[pos] as i32,
            frame[pos + 1] as i32,
            frame[pos + 2] as i32,
        );
        p.luma[i] = (((66 * r + 129 * g + 25 * b + 128) >> 8) + 16) as u8;
        if i % 2 == 0 && (i / W) % 2 == 0 {
            let c = (i / W / 2) * (W / 2) + (i % W) / 2;
            p.cb[c] = (((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128) as u8;
            p.cr[c] = (((112 * r - 94 * g - 18 * b + 128) >> 8) + 128) as u8;
        }
    }
    p
}

fn thumbnail(w: usize, h: usize, y: &[u8], u: &[u8], v: &[u8]) -> R<Picture> {
    if w < 2 || h < 2 || y.len() < w * h || u.len() < w / 2 * (h / 2) || v.len() < w / 2 * (h / 2) {
        return Err("Truncated picture plane".into());
    }
    Picture::new(
        W as u32,
        H as u32,
        plane(y, w, h, 1),
        plane(u, w / 2, h / 2, 2),
        plane(v, w / 2, h / 2, 2),
    )
}

// The MPEG reader maintains prediction state across input chunks. Run it a
// second time for export so the first pass retains only the small observations.
fn tape_batches(
    path: &Path,
    read_chunk_bytes: usize,
    mut visit: impl FnMut(&[DecodedFrame]) -> R<()>,
) -> R<()> {
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let mut reader = Mpeg2Reader::new();
    let mut bytes = vec![0; read_chunk_bytes.max(4096)];
    loop {
        let n = file.read(&mut bytes).map_err(|e| e.to_string())?;
        if n == 0 {
            reader.finish();
        } else {
            reader.push(&bytes[..n]);
        }
        loop {
            let frames = reader.next_pictures()?;
            if frames.is_empty() {
                break;
            }
            visit(&frames)?;
        }
        if n == 0 {
            break;
        }
    }
    Ok(())
}

fn movie_pictures(
    file: &mut File,
    track: &mp4::Mp4Track,
    orig_media_start: u64,
    elst_delay_ms: u64,
    cfg: &Thresholds,
) -> R<Vec<(u64, Visual)>> {
    let mut decoder = BaselineH264Decoder::from_avcc(&track.avcc_record)?;
    let mut result = Vec::new();
    let mut ticks = 0i128;
    let mut buf = Vec::new();
    let mut batch = Vec::new();
    let mut times = Vec::new();
    for (i, &duration) in track.sample_durations.iter().enumerate() {
        mp4::read_sample_into(file, track, i, &mut buf)?;
        let frame = decoder.decode_avcc_sample(&buf)?;
        let pts = ticks + i128::from(track.composition_offsets.get(i).copied().unwrap_or(0))
            - i128::from(orig_media_start);
        if pts + i128::from(duration) > 0 {
            batch.push(thumbnail(
                frame.width,
                frame.height,
                &frame.y,
                &frame.u,
                &frame.v,
            )?);
            times.push(ms(pts.max(0) as u64, track.timescale) + elst_delay_ms);
        }
        ticks += i128::from(duration);
        if batch.len() == 256 || (i + 1 == track.sizes.len() && !batch.is_empty()) {
            result.extend(times.drain(..).zip(analysis::pictures(&batch, cfg)));
            batch.clear();
        }
    }
    result.sort_by_key(|(ms, _)| *ms);
    Ok(result)
}

fn clip_pictures(clip: &Clip, times: &[u64], cfg: &Thresholds) -> R<Vec<(u64, Visual)>> {
    let mut pictures = Vec::new();
    if times.len() != clip.frames.len() {
        return Err("Picture clock does not match the decoded recording".into());
    }
    let area = clip
        .width
        .checked_mul(clip.height)
        .and_then(|v| v.checked_mul(3))
        .ok_or("Picture size overflow")?;
    if clip.frames.iter().any(|f| f.len() != area || area == 0) {
        return Err("Truncated source picture".into());
    }
    let topology = media_pipeline::active_topology(false);
    for batch in clip.frames.chunks(256) {
        let (reduced, _) = parallel_map(&topology, "Chapter thumbnails", batch, |f| {
            rgb(f, clip.width, clip.height)
        });
        pictures.extend(analysis::pictures(&reduced, cfg));
    }
    Ok(times.iter().copied().zip(pictures).collect())
}

impl Recording {
    pub fn read(path: &Path, cfg: &Thresholds, keep_media_for_export: bool) -> R<Self> {
        let policy = memory_budget::shared_system_policy();
        let chunk_budget = streaming_chunk_bytes(&policy, cfg);
        let audio_budget = audio_working_bytes(&policy, cfg, chunk_budget);
        let copy_chunk_bytes = io_copy_buffer_bytes(cfg, chunk_budget);
        let mut file = File::open(path).map_err(|e| format!("Cannot open recording: {e}"))?;
        let mut head = [0u8; 12];
        file.read_exact(&mut head)
            .map_err(|e| format!("Truncated recording: {e}"))?;
        let mut recording = Self {
            duration: 0,
            pictures: Vec::new(),
            audio_bins: None,
            has_audio: false,
            streamed: false,
            peak_working_bytes: 0,
            effective_stream_chunk_bytes: chunk_budget,
            effective_audio_working_bytes: audio_budget,
            copy_chunk_bytes,
            sound: None,
            media: Media::Decoded(Clip {
                width: 0,
                height: 0,
                fps: (0, 1),
                frames: Vec::new(),
                audio: Vec::new(),
            }),
            subtitles: Vec::new(),
            starts: Vec::new(),
            resumes: Vec::new(),
        };
        let kind = source::detect(path).ok();
        if (&head[..4] == b"RIFF" || &head[..4] == b"RF64") && &head[8..] == b"WAVE" {
            let meta = parse_wave_stream_meta(&mut file)?;
            let (bins, duration) = stream_wave_audio_bins(
                &mut file,
                &meta,
                &policy,
                cfg,
                chunk_budget,
                audio_budget,
                &mut recording.peak_working_bytes,
            )?;
            recording.audio_bins = Some(bins);
            recording.has_audio = true;
            recording.streamed = true;
            recording.duration = duration;
            recording.media = Media::Wave(meta);
        } else if head.starts_with(&crate::vhs_restore::CONTAINER_MAGIC) {
            // Version one uses the tape loader's 30000/1001 picture clock.
            let meta = read_disctape_header(path, &mut file)?;
            let topology = media_pipeline::active_topology(false);
            let time = |i: usize| ms(i as u64 * 1001, 30000);
            let plane = meta.width * meta.height;
            let cplane = (meta.width / 2) * (meta.height / 2);
            let per_frame_working = (meta.frame_bytes as u64)
                .saturating_add((W * H * 3 / 2) as u64)
                .max(1);
            let batch_frames = ((chunk_budget / per_frame_working) as usize)
                .max(1)
                .min(meta.frame_count.max(1));
            let batch_bytes = (batch_frames as u64).saturating_mul(per_frame_working);
            {
                let _lease =
                    reserve_working_budget(&policy, batch_bytes, &mut recording.peak_working_bytes)?;
                file.seek(SeekFrom::Start(meta.frames_offset))
                    .map_err(|e| e.to_string())?;
                let mut buf = vec![0u8; batch_frames * meta.frame_bytes];
                let mut done = 0usize;
                while done < meta.frame_count {
                    let take = (meta.frame_count - done).min(batch_frames);
                    let need = take * meta.frame_bytes;
                    file.read_exact(&mut buf[..need])
                        .map_err(|_| "The capture is cut short".to_string())?;
                    let slices: Vec<&[u8]> = buf[..need].chunks_exact(meta.frame_bytes).collect();
                    let (small, _) = parallel_map(&topology, "Capture thumbnails", &slices, |raw| {
                        thumbnail(
                            meta.width,
                            meta.height,
                            &raw[..plane],
                            &raw[plane..plane + cplane],
                            &raw[plane + cplane..meta.frame_bytes],
                        )
                    });
                    for v in analysis::pictures(&small.into_iter().collect::<R<Vec<_>>>()?, cfg) {
                        let at = time(recording.starts.len());
                        recording.starts.push(at);
                        recording.pictures.push((at, v));
                    }
                    done += take;
                }
            }
            recording.duration = time(meta.frame_count);
            recording.resumes = recording.starts.clone();
            if meta.sound_frames > 0 {
                if meta.channels == 0 || meta.sample_rate == 0 {
                    return Err("Invalid capture audio clock".into());
                }
                let frame_bytes = meta.channels * 4;
                let tape_audio_budget = if cfg.audio_working_bytes > 0 {
                    audio_budget
                } else {
                    chunk_budget
                };
                let computed_audio_frames =
                    (tape_audio_budget / ((frame_bytes * 2) as u64).max(1)) as usize;
                let audio_chunk_frames = if cfg.audio_working_bytes > 0
                    || cfg.stream_chunk_bytes > 0
                    || policy.mode == ResourceMode::Yolo
                {
                    computed_audio_frames
                        .max(1)
                        .min(usize::try_from(meta.sound_frames).unwrap_or(usize::MAX).max(1))
                } else {
                    computed_audio_frames
                        .clamp(1024, (meta.sample_rate as usize).saturating_mul(10).max(1024))
                };
                let audio_bytes = (audio_chunk_frames * frame_bytes) as u64;
                let _lease = reserve_working_budget(
                    &policy,
                    audio_bytes * 2,
                    &mut recording.peak_working_bytes,
                )?;
                file.seek(SeekFrom::Start(meta.sound_offset))
                    .map_err(|e| e.to_string())?;
                let mut raw = vec![0u8; audio_chunk_frames * frame_bytes];
                let mut pcm = Vec::with_capacity(audio_chunk_frames * meta.channels);
                let mut binner = StreamingAudioBinner::new(meta.sample_rate, meta.channels, 0);
                let mut remaining = meta.sound_frames;
                while remaining > 0 {
                    let take = (remaining as usize).min(audio_chunk_frames);
                    let need = take * frame_bytes;
                    file.read_exact(&mut raw[..need])
                        .map_err(|_| "The capture is cut short".to_string())?;
                    pcm.clear();
                    pcm.extend(
                        raw[..need]
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
                    );
                    binner.push_samples(&pcm)?;
                    remaining -= take as u64;
                }
                let bins_duration = recording
                    .duration
                    .max(ms(meta.sound_frames, meta.sample_rate));
                recording.audio_bins = Some(binner.finish(bins_duration));
                recording.has_audio = true;
            }
            recording.streamed = true;
            recording.media = Media::Native(meta);
        } else if matches!(
            kind,
            Some(source::SourceKind::ProgramStream | source::SourceKind::Mpeg2Elementary)
        ) {
            let info = source::probe(path)?;
            let (num, den) = info.fps;
            if num == 0 || den == 0 {
                return Err("Invalid tape picture rate".into());
            }
            let (width, height) = (info.size.0 as usize, info.size.1 as usize);
            let time = |i: usize| ms(i as u64 * den as u64, num);
            let topology = media_pipeline::active_topology(false);
            let _lease = reserve_working_budget(
                &policy,
                audio_budget,
                &mut recording.peak_working_bytes,
            )?;
            tape_batches(path, copy_chunk_bytes, |frames| {
                let (reduced, _) = parallel_map(&topology, "Tape thumbnails", frames, |f| {
                    if (f.width, f.height) != (width, height) || width % 2 != 0 || height % 2 != 0 {
                        return Err("Tape picture geometry changes or is not aligned".into());
                    }
                    thumbnail(width, height, &f.y, &f.cb, &f.cr)
                });
                for v in analysis::pictures(&reduced.into_iter().collect::<R<Vec<_>>>()?, cfg) {
                    let at = time(recording.starts.len());
                    recording.starts.push(at);
                    recording.pictures.push((at, v));
                }
                Ok(())
            })?;
            if recording.starts.is_empty() {
                return Err("No tape pictures decoded".into());
            }
            recording.duration = time(recording.starts.len());
            recording.resumes = recording.starts.clone();
            let mut audio = if kind == Some(source::SourceKind::ProgramStream) {
                footage::program_tracks(path, None)?
            } else {
                Vec::new()
            };
            if !audio.is_empty() {
                let first = audio.remove(0);
                let mut binner = StreamingAudioBinner::new(first.sample_rate, first.channels, 0);
                binner.push_samples(&first.samples)?;
                let audio_dur = ms(first.frames() as u64, first.sample_rate);
                recording.audio_bins = Some(binner.finish(recording.duration.max(audio_dur)));
                recording.has_audio = true;
                if keep_media_for_export {
                    recording.sound = Some(first);
                } else {
                    audio.clear();
                }
            }
            recording.streamed = true;
            recording.media = Media::Tape(Clip {
                width,
                height,
                fps: info.fps,
                frames: Vec::new(),
                audio,
            });
        } else if &head[4..8] == b"ftyp" || kind == Some(source::SourceKind::Mp4) {
            let tracks = mp4::read_tracks(path)?;
            let (movie_clock, edits) = mp4::read_track_edits(path)?;
            if tracks.len() != edits.len() {
                return Err("Track edit list count mismatch".into());
            }
            let mut streamed_video = true;
            if let Some((v_idx, v)) = tracks.iter().enumerate().find(|(_, t)| t.is_video()) {
                let (v_media_start, v_delay_movie) = edits[v_idx];
                let v_delay_ms = scale_round(v_delay_movie, 1000, movie_clock)?;
                let (_, times) = track_clock(v, v_media_start, v_delay_movie, movie_clock)?;
                let sync: Vec<_> = times
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| {
                        v.sync_samples.is_empty()
                            || v.sync_samples.binary_search(&(*i as u32 + 1)).is_ok()
                    })
                    .map(|(_, &t)| t)
                    .collect();
                recording.duration = track_duration_ms(v, v_media_start, v_delay_movie, movie_clock)?;
                recording.pictures = if matches!(v.codec.as_str(), "avc1" | "avc3") {
                    let batch_est = (W * H * 3 / 2 * 256) as u64
                        + (u64::from(v.width.max(16)) * u64::from(v.height.max(16)) * 3 / 2);
                    let _lease = reserve_working_budget(
                        &policy,
                        batch_est.min(chunk_budget),
                        &mut recording.peak_working_bytes,
                    )?;
                    movie_pictures(&mut file, v, v_media_start, v_delay_ms, cfg)?
                } else {
                    streamed_video = false;
                    let file_len = file.metadata().map_err(|e| e.to_string())?.len();
                    let _lease = reserve_working_budget(
                        &policy,
                        file_len.max(1),
                        &mut recording.peak_working_bytes,
                    )?;
                    let mut display = times.clone();
                    display.sort_unstable();
                    clip_pictures(&footage::read_picture_only(path)?, &display, cfg)?
                };
                recording.starts = if has_reordering(v) {
                    sync.clone()
                } else {
                    times
                };
                recording.resumes = sync;
            }
            if let Some((a_idx, a)) = tracks
                .iter()
                .enumerate()
                .filter(|(_, t)| t.is_audio())
                .min_by_key(|(_, t)| !t.enabled)
            {
                let (a_media_start, a_delay_movie) = edits[a_idx];
                let (_, times) = track_clock(a, a_media_start, a_delay_movie, movie_clock)?;
                let a_delay_ms = scale_round(a_delay_movie, 1000, movie_clock)?;
                let (bins, audio_duration) = stream_mp4_audio_bins(
                    &mut file,
                    a,
                    a_media_start,
                    a_delay_ms,
                    &policy,
                    cfg,
                    chunk_budget,
                    audio_budget,
                    &mut recording.peak_working_bytes,
                )?;
                recording.audio_bins = Some(bins);
                recording.has_audio = true;
                if recording.duration == 0 {
                    recording.duration = audio_duration;
                }
                if recording.pictures.is_empty() {
                    recording.starts = times.clone();
                    recording.resumes = times;
                }
            }
            recording.streamed = streamed_video;
            recording.media = Media::Movie {
                tracks,
                movie_clock,
                edits,
            };
        } else if kind == Some(source::SourceKind::Matroska) {
            let index = mkv::index_mkv_media(path)?;
            let video_track = index.tracks.iter().find(|t| t.track_type == 1).cloned();
            let audio_tracks: Vec<mkv::MkvDemuxTrack> = index
                .tracks
                .iter()
                .filter(|t| t.track_type == 2)
                .cloned()
                .collect();
            let can_stream = video_track
                .as_ref()
                .is_none_or(|v| can_stream_mkv_video(&v.codec_id))
                && audio_tracks
                    .iter()
                    .all(|a| can_stream_mkv_audio(&a.codec_id));
            if can_stream && (video_track.is_some() || audio_tracks.len() == 1) {
                let mut blk_buf = Vec::new();
                for tr in index.tracks.iter().filter(|t| t.track_type == 17) {
                    let mut blocks = Vec::new();
                    for span in index
                        .blocks
                        .iter()
                        .filter(|b| b.track_number == tr.track_number)
                    {
                        mkv::read_mkv_block_span(&mut file, span, &mut blk_buf)?;
                        blocks.push(mkv::MkvBlock {
                            track_number: span.track_number,
                            pts_ms: span.pts_ms,
                            duration_ms: span.duration_ms,
                            keyframe: span.keyframe,
                            data: blk_buf.clone(),
                        });
                    }
                    recording.subtitles.push(SubtitleStream {
                        codec_id: tr.codec_id.clone(),
                        codec_private: tr.codec_private.clone(),
                        language: tr.language,
                        name: tr.name.clone(),
                        blocks,
                    });
                }
                if let Some(ref vt) = video_track {
                    let (w, h) = (vt.width as usize, vt.height as usize);
                    if w < 2 || h < 2 {
                        return Err("Matroska video track has invalid geometry".into());
                    }
                    let frame_est = (w * h * 4).max(64 * 1024) as u64;
                    let _lease = reserve_working_budget(
                        &policy,
                        frame_est.min(chunk_budget),
                        &mut recording.peak_working_bytes,
                    )?;
                    let mut h264_dec = if vt.codec_id == "V_MPEG4/ISO/AVC" {
                        Some(BaselineH264Decoder::from_avcc(&vt.codec_private)?)
                    } else {
                        None
                    };
                    let mut batch = Vec::new();
                    let mut times = Vec::new();
                    let v_spans: Vec<&mkv::MkvBlockSpan> = index
                        .blocks
                        .iter()
                        .filter(|b| b.track_number == vt.track_number)
                        .collect();
                    for (idx, span) in v_spans.iter().enumerate() {
                        mkv::read_mkv_block_span(&mut file, span, &mut blk_buf)?;
                        let pic = match vt.codec_id.as_str() {
                            "V_FFV1" => {
                                let (y, u, v) =
                                    decode_ffv1_frame(&vt.codec_private, &blk_buf, w, h)?;
                                thumbnail(w, h, &y, &u, &v)?
                            }
                            "V_MPEG4/ISO/AVC" => {
                                let dec = h264_dec.as_mut().unwrap();
                                let frame = dec.decode_avcc_sample(&blk_buf)?;
                                thumbnail(frame.width, frame.height, &frame.y, &frame.u, &frame.v)?
                            }
                            "V_VP8" => {
                                let (fw, fh, y, u, v) =
                                    crate::media_pipeline::vp8::decode_vp8_keyframe(&blk_buf)?;
                                thumbnail(fw, fh, &y, &u, &v)?
                            }
                            "V_MS/VFW/FOURCC" => {
                                vfw_dib_thumbnail(&vt.codec_private, &blk_buf, w, h)?
                            }
                            _ => unreachable!(),
                        };
                        batch.push(pic);
                        times.push(span.pts_ms);
                        recording.starts.push(span.pts_ms);
                        if span.keyframe || vt.codec_id != "V_MPEG4/ISO/AVC" {
                            recording.resumes.push(span.pts_ms);
                        }
                        if batch.len() == 128 || idx + 1 == v_spans.len() {
                            recording
                                .pictures
                                .extend(times.drain(..).zip(analysis::pictures(&batch, cfg)));
                            batch.clear();
                        }
                    }
                    if recording.resumes.is_empty() {
                        recording.resumes = recording.starts.clone();
                    }
                    let frame_dur_ms = if vt.default_duration_ns > 0 {
                        (vt.default_duration_ns / 1_000_000).max(1)
                    } else if recording.starts.len() >= 2 {
                        recording.starts[1]
                            .saturating_sub(recording.starts[0])
                            .max(1)
                    } else {
                        40
                    };
                    let last_end = recording
                        .starts
                        .last()
                        .copied()
                        .unwrap_or(0)
                        .saturating_add(frame_dur_ms);
                    recording.duration = index.duration_ms.max(last_end);
                }
                if let Some(at) = audio_tracks.first() {
                    let rate = at.sample_rate.max(1);
                    let ch = usize::from(at.channels.max(1));
                    let _lease = reserve_working_budget(
                        &policy,
                        audio_budget,
                        &mut recording.peak_working_bytes,
                    )?;
                    let mut binner = StreamingAudioBinner::new(rate, ch, 0);
                    let mut pcm = Vec::new();
                    for span in index
                        .blocks
                        .iter()
                        .filter(|b| b.track_number == at.track_number)
                    {
                        mkv::read_mkv_block_span(&mut file, span, &mut blk_buf)?;
                        decode_mkv_pcm_block(&at.codec_id, at.bit_depth, &blk_buf, &mut pcm)?;
                        binner.push_samples(&pcm)?;
                    }
                    if binner.total_frames() > 0 {
                        let audio_dur = ms(binner.total_frames(), rate);
                        if recording.duration == 0 {
                            recording.duration = audio_dur;
                        }
                        recording.audio_bins =
                            Some(binner.finish(recording.duration.max(audio_dur)));
                        recording.has_audio = true;
                    }
                }
                recording.streamed = true;
                recording.media = Media::Matroska(MkvStreamMeta {
                    index,
                    video_track,
                    audio_tracks,
                });
            } else {
                // Fallback for MKV codecs requiring full decode; reserve memory under R16 policy.
                let file_len = file.metadata().map_err(|e| e.to_string())?.len();
                let _lease = reserve_working_budget(
                    &policy,
                    file_len.saturating_mul(2).max(1),
                    &mut recording.peak_working_bytes,
                )?;
                let mut clip = footage::read(path)?;
                let mut blk_buf = Vec::new();
                for tr in index.tracks.iter().filter(|t| t.track_type == 17) {
                    let mut blocks = Vec::new();
                    for span in index
                        .blocks
                        .iter()
                        .filter(|b| b.track_number == tr.track_number)
                    {
                        mkv::read_mkv_block_span(&mut file, span, &mut blk_buf)?;
                        blocks.push(mkv::MkvBlock {
                            track_number: span.track_number,
                            pts_ms: span.pts_ms,
                            duration_ms: span.duration_ms,
                            keyframe: span.keyframe,
                            data: blk_buf.clone(),
                        });
                    }
                    recording.subtitles.push(SubtitleStream {
                        codec_id: tr.codec_id.clone(),
                        codec_private: tr.codec_private.clone(),
                        language: tr.language,
                        name: tr.name.clone(),
                        blocks,
                    });
                }
                if !clip.frames.is_empty() {
                    let (num, den) = clip.fps;
                    if num == 0 || den == 0 {
                        return Err("Invalid picture rate".into());
                    }
                    let time = |i: usize| ms(i as u64 * den as u64, num);
                    recording.duration = time(clip.frames.len());
                    recording.starts = (0..clip.frames.len()).map(time).collect();
                    recording.resumes = recording.starts.clone();
                    recording.pictures = clip_pictures(&clip, &recording.starts, cfg)?;
                    if !keep_media_for_export {
                        clip.frames.clear();
                        clip.frames.shrink_to_fit();
                    }
                } else if clip.audio.len() != 1 {
                    return Err("Choose a single audio recording for wave export".into());
                }
                if !clip.audio.is_empty() {
                    let first = clip.audio.remove(0);
                    let mut binner =
                        StreamingAudioBinner::new(first.sample_rate, first.channels, 0);
                    binner.push_samples(&first.samples)?;
                    let audio_dur = ms(first.frames() as u64, first.sample_rate);
                    if recording.duration == 0 {
                        recording.duration = audio_dur;
                    }
                    recording.audio_bins = Some(binner.finish(recording.duration.max(audio_dur)));
                    recording.has_audio = true;
                    if keep_media_for_export {
                        recording.sound = Some(first);
                    } else {
                        clip.audio.clear();
                    }
                }
                recording.media = Media::Decoded(clip);
            }
        } else {
            let file_len = file.metadata().map_err(|e| e.to_string())?.len();
            let _lease = reserve_working_budget(
                &policy,
                file_len.saturating_mul(2).max(1),
                &mut recording.peak_working_bytes,
            )?;
            let mut clip = footage::read(path)?;
            if kind == Some(source::SourceKind::TransportStream) {
                let subs = mkv::read_transport_subtitles(path)?;
                for (tr, blocks) in subs {
                    recording.subtitles.push(SubtitleStream {
                        codec_id: tr.codec_id,
                        codec_private: tr.codec_private,
                        language: tr.language,
                        name: tr.name,
                        blocks,
                    });
                }
            }
            if !clip.frames.is_empty() {
                let (num, den) = clip.fps;
                if num == 0 || den == 0 {
                    return Err("Invalid picture rate".into());
                }
                let time = |i: usize| ms(i as u64 * den as u64, num);
                recording.duration = time(clip.frames.len());
                recording.starts = (0..clip.frames.len()).map(time).collect();
                recording.resumes = recording.starts.clone();
                recording.pictures = clip_pictures(&clip, &recording.starts, cfg)?;
                if !keep_media_for_export {
                    clip.frames.clear();
                    clip.frames.shrink_to_fit();
                }
            } else if clip.audio.len() != 1 {
                return Err("Choose a single audio recording for wave export".into());
            }
            if !clip.audio.is_empty() {
                let first = clip.audio.remove(0);
                let mut binner = StreamingAudioBinner::new(first.sample_rate, first.channels, 0);
                binner.push_samples(&first.samples)?;
                let audio_dur = ms(first.frames() as u64, first.sample_rate);
                if recording.duration == 0 {
                    recording.duration = audio_dur;
                }
                recording.audio_bins = Some(binner.finish(recording.duration.max(audio_dur)));
                recording.has_audio = true;
                if keep_media_for_export {
                    recording.sound = Some(first);
                } else {
                    clip.audio.clear();
                }
            }
            recording.media = Media::Decoded(clip);
        }
        if recording.duration == 0 || recording.duration.div_ceil(analysis::BIN) > u32::MAX as u64 {
            return Err("Invalid recording duration".into());
        }
        Ok(recording)
    }

    pub fn extension(&self, source: &Path) -> String {
        match &self.media {
            Media::Native(_) => "disctape".into(),
            Media::Movie { .. } => source
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("mp4")
                .to_lowercase(),
            Media::Tape(_) => "mkv".into(),
            Media::Matroska(meta) if meta.video_track.is_some() => "mkv".into(),
            Media::Decoded(clip) if !clip.frames.is_empty() => "mkv".into(),
            _ => "wav".into(),
        }
    }

    pub fn align(&self, cuts: &mut [Cut], gaps: &[analysis::Gap], cfg: &Thresholds) -> R<()> {
        let nearest = |times: &[u64], target: u64, start: bool| -> R<u64> {
            if times.is_empty() || target == 0 || target == self.duration {
                return Ok(target);
            }
            // A keyframe outside a detected gap can discard the start of the
            // returning program. Snap inwards when there is no safe padding.
            let gap = gaps.iter().find(|g| g.split_ms == target);
            let lower = gap.map_or(target, |g| g.start_ms);
            let upper = gap.map_or(target, |g| g.end_ms);
            let i = times.partition_point(|&v| v < target);
            let value = times[i.saturating_sub(1)..(i + 1).min(times.len())]
                .iter()
                .filter(|&&v| if start { v >= lower } else { v <= upper })
                .min_by_key(|&&v| v.abs_diff(target))
                .copied()
                .filter(|&v| v.abs_diff(target) <= cfg.snap_ms)
                .ok_or_else(|| format!("No safe sample within {} ms of {target} ms. Adjust the break or export chapters.",cfg.snap_ms))?;
            Ok(value)
        };
        for cut in cuts {
            cut.start_ms = nearest(&self.starts, cut.start_ms, true)?;
            cut.end_ms = nearest(&self.resumes, cut.end_ms, false)?;
        }
        Ok(())
    }

    pub fn write(
        self,
        source: &Path,
        path: &Path,
        cuts: &[Cut],
        chapters: &[Chapter],
        duration: u64,
    ) -> R<()> {
        match self.media {
            Media::Native(ref meta) => {
                stream_disctape_export(
                    source,
                    path,
                    meta,
                    &self.starts,
                    cuts,
                    self.copy_chunk_bytes,
                )
            }
            Media::Movie {
                ref tracks,
                movie_clock,
                ref edits,
            } => {
                if tracks.iter().filter(|t| t.is_video()).count() > 1
                    || tracks
                        .iter()
                        .any(|t| !t.is_audio() && !t.is_video() && !t.is_subtitle())
                {
                    return Err("Sample copying requires one picture angle, audio, and subtitle tracks only. Chapter export remains available.".into());
                }
                let mut track_edits = Vec::with_capacity(tracks.len());
                for (track_idx, t) in tracks.iter().enumerate() {
                    let (orig_media_start, orig_delay_movie) = edits[track_idx];
                    if t.is_subtitle() {
                        track_edits.push(build_subtitle_track_edit(
                            t,
                            orig_media_start,
                            orig_delay_movie,
                            movie_clock,
                            cuts,
                            duration,
                        )?);
                        continue;
                    }
                    let (decode_ticks, times) =
                        track_clock(t, orig_media_start, orig_delay_movie, movie_clock)?;
                    let track_end_ms =
                        track_duration_ms(t, orig_media_start, orig_delay_movie, movie_clock)?;
                    let mut kept = Vec::new();
                    let mut cuts_before_first: Vec<Cut> = Vec::new();
                    let mut start = 0usize;
                    let mut out_ticks_written = 0u64;
                    let mut first_elst: Option<(u64, u64)> = None;
                    let mut removed_ms_so_far = 0u64;
                    for &cut in cuts {
                        let a = sample_index_at(t, &times, cut.start_ms, start);
                        if a < start {
                            return Err("Cuts overlap on the sample clock".into());
                        }
                        if a > start {
                            if kept.is_empty() {
                                first_elst = Some(recompute_track_elst(
                                    t,
                                    orig_media_start,
                                    orig_delay_movie,
                                    movie_clock,
                                    start,
                                    decode_ticks[start],
                                    &cuts_before_first,
                                )?);
                            }
                            for idx in start..a {
                                kept.push(idx);
                                out_ticks_written += u64::from(t.sample_durations[idx]);
                            }
                        }
                        if kept.is_empty() {
                            cuts_before_first.push(cut);
                        }
                        removed_ms_so_far += cut.end_ms - cut.start_ms;
                        let target_ms = if t.is_audio() && !kept.is_empty() {
                            let (ms_start, d_movie) = first_elst.unwrap();
                            let delay_track =
                                scale_round(d_movie, u64::from(t.timescale), movie_clock)?;
                            let out_end_track = i128::from(delay_track)
                                + i128::from(out_ticks_written)
                                - i128::from(ms_start);
                            let out_end_ms = if out_end_track <= 0 {
                                0i64
                            } else {
                                ms(out_end_track as u64, t.timescale) as i64
                            };
                            let desired_out_ms = (cut.end_ms - removed_ms_so_far) as i64;
                            let drift_ms = out_end_ms - desired_out_ms;
                            cut.end_ms.saturating_add_signed(drift_ms)
                        } else {
                            cut.end_ms
                        };
                        let mut b = if cut.end_ms >= track_end_ms {
                            times.len()
                        } else {
                            sample_index_at(t, &times, target_ms, a)
                        };
                        if cut.end_ms < track_end_ms
                            && t.is_audio()
                            && b > a
                            && b < times.len()
                            && times[b - 1].abs_diff(target_ms) < times[b].abs_diff(target_ms)
                        {
                            b -= 1;
                        }
                        if b < a {
                            return Err("Cuts overlap on the sample clock".into());
                        }
                        start = b;
                    }
                    if start < t.sizes.len() {
                        if kept.is_empty() {
                            first_elst = Some(recompute_track_elst(
                                t,
                                orig_media_start,
                                orig_delay_movie,
                                movie_clock,
                                start,
                                decode_ticks[start],
                                &cuts_before_first,
                            )?);
                        }
                        kept.extend(start..t.sizes.len());
                    }
                    let (media_start, delay_movie) =
                        first_elst.unwrap_or((orig_media_start, orig_delay_movie));
                    track_edits.push(TrackEdit {
                        samples: kept
                            .into_iter()
                            .map(|index| SampleEntry::Copy {
                                index,
                                duration: None,
                            })
                            .collect(),
                        media_start,
                        delay_movie,
                    });
                }
                let expected_counts: Vec<usize> = tracks
                    .iter()
                    .zip(&track_edits)
                    .filter(|(t, e)| !(t.is_subtitle() && e.samples.is_empty()))
                    .map(|(_, e)| e.samples.len())
                    .collect();
                let output = File::create(path).map_err(|e| e.to_string())?;
                mp4::sample_edits::copy_selection(source, output, tracks, &track_edits, chapters)?;
                mp4::sample_edits::verify_copied_movie(path, &expected_counts)
            }
            Media::Wave(ref meta) => {
                stream_wave_export(source, path, meta, cuts, self.copy_chunk_bytes)
            }
            Media::Matroska(ref meta) => {
                stream_mkv_export(source, path, meta, &self.subtitles, self.duration, cuts, chapters, duration)
            }
            Media::Decoded(ref clip) if clip.frames.is_empty() => {
                let s = self.sound.as_ref().ok_or("Missing sound")?;
                let mut samples = Vec::new();
                for range in ranges(s, cuts) {
                    samples.extend_from_slice(&s.samples[range]);
                }
                let audio = Soundtrack::new(s.sample_rate, s.channels, samples);
                crate::audio_mastering::write_wave(
                    path,
                    &audio,
                    crate::audio_mastering::WaveFormat::Float32,
                )
            }
            Media::Tape(ref clip) => {
                self.lossless_clip(clip, Some(source), path, cuts, chapters, duration)
            }
            Media::Decoded(ref clip) => {
                self.lossless_clip(clip, None, path, cuts, chapters, duration)
            }
        }
    }

    // Decoded legacy sources have no general packet splice contract. Store every
    // decoded RGB byte in bottom-up DIB rows and all PCM channels as float.
    fn lossless_clip(
        &self,
        clip: &Clip,
        tape: Option<&Path>,
        path: &Path,
        cuts: &[Cut],
        chapters: &[Chapter],
        duration: u64,
    ) -> R<()> {
        let mut bitmap = vec![0u8; 40];
        let stride = (3 * clip.width).next_multiple_of(4);
        for (at, value) in [
            (0, 40),
            (4, clip.width),
            (8, clip.height),
            (20, stride * clip.height),
        ] {
            bitmap[at..at + 4].copy_from_slice(
                &u32::try_from(value)
                    .map_err(|_| "Picture too large")?
                    .to_le_bytes(),
            );
        }
        bitmap[12] = 1;
        bitmap[14] = 24;
        let (codec_id, codec_private) = if tape.is_some() {
            (
                "V_FFV1",
                Ffv1Encoder::new(clip.width, clip.height).codec_private,
            )
        } else {
            ("V_MS/VFW/FOURCC", bitmap)
        };
        let mut tracks = vec![mkv::MkvTrackSpec {
            track_number: 1,
            codec_id: codec_id.into(),
            codec_private,
            language: *b"und",
            name: "Picture".into(),
            default_track: true,
            kind: mkv::MkvTrackKind::Video {
                width: clip.width as u32,
                height: clip.height as u32,
                default_duration_ns: 1_000_000_000 * u64::from(clip.fps.1) / u64::from(clip.fps.0),
                colour: Default::default(),
                bits_per_channel: 8,
            },
        }];
        let audio: Vec<_> = self.sound.iter().chain(&clip.audio).collect();
        for (i, s) in audio.iter().enumerate() {
            tracks.push(mkv::MkvTrackSpec {
                track_number: i as u64 + 2,
                codec_id: "A_PCM/FLOAT/IEEE".into(),
                codec_private: vec![],
                language: s.language,
                name: s.name.clone(),
                default_track: i == 0,
                kind: mkv::MkvTrackKind::Audio {
                    sample_rate: s.sample_rate,
                    channels: s.channels as u16,
                },
            });
        }
        let first_sub_track = audio.len() as u64 + 2;
        let mut sub_events = Vec::new();
        for (i, sub) in self.subtitles.iter().enumerate() {
            let track_number = first_sub_track + i as u64;
            tracks.push(mkv::MkvTrackSpec {
                track_number,
                codec_id: sub.codec_id.clone(),
                codec_private: sub.codec_private.clone(),
                language: sub.language,
                name: sub.name.clone(),
                default_track: false,
                kind: mkv::MkvTrackKind::Subtitle,
            });
            sub_events.extend(trim_mkv_subtitles(track_number, sub, cuts, self.duration));
        }
        sub_events.sort_by_key(|e| (e.pts_ms, e.track_number));
        let mut sub_cursor = 0usize;

        let mut writer = mkv::MkvWriter::create(path, "", &tracks)?;
        let mut block = |i: usize, pts: u64, pixels: &[u8]| -> R<()> {
            while let Some(ev) = sub_events.get(sub_cursor) {
                if ev.pts_ms > pts {
                    break;
                }
                writer.write_block_with_duration(
                    ev.track_number,
                    ev.pts_ms,
                    ev.duration_ms,
                    true,
                    &ev.data,
                )?;
                sub_cursor += 1;
            }
            let start = self.starts[i];
            let end = self.starts.get(i + 1).copied().unwrap_or(self.duration);
            writer.write_block(1, pts, true, pixels)?;
            for (j, s) in audio.iter().enumerate() {
                let a = sample_at(s, start);
                let b = if end == self.duration {
                    s.samples.len()
                } else {
                    sample_at(s, end)
                };
                if a < b {
                    let data: Vec<u8> = s.samples[a..b]
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect();
                    writer.write_block(j as u64 + 2, pts, true, &data)?;
                }
            }
            Ok(())
        };
        if let Some(source) = tape {
            let mut offset = 0;
            let topology = media_pipeline::active_topology(false);
            tape_batches(source, self.copy_chunk_bytes, |frames| {
                if offset + frames.len() > self.starts.len()
                    || frames
                        .iter()
                        .any(|f| (f.width, f.height) != (clip.width, clip.height))
                {
                    return Err("Tape geometry or length changed during analysis".into());
                }
                let retained: Vec<_> = frames
                    .iter()
                    .enumerate()
                    .filter_map(|(i, f)| {
                        retained_time(self.starts[offset + i], cuts).map(|pts| (offset + i, pts, f))
                    })
                    .collect();
                let (packets, _) = parallel_map(
                    &topology,
                    "Lossless tape pictures",
                    &retained,
                    |(_, _, f)| {
                        Ffv1Encoder::new(f.width, f.height).encode_yuv420p(&f.y, &f.cb, &f.cr)
                    },
                );
                for ((i, pts, _), packet) in retained.into_iter().zip(packets) {
                    block(i, pts, &packet)?;
                }
                offset += frames.len();
                Ok(())
            })?;
            if offset != self.starts.len() {
                return Err("Incomplete tape on export".into());
            }
        } else {
            let mut pixels = vec![0u8; stride * clip.height];
            for (i, frame) in clip.frames.iter().enumerate() {
                let Some(pts) = retained_time(self.starts[i], cuts) else {
                    continue;
                };
                for (dst, row) in pixels
                    .chunks_exact_mut(stride)
                    .zip(frame.rchunks_exact(3 * clip.width))
                {
                    for (out, p) in dst.chunks_exact_mut(3).zip(row.chunks_exact(3)) {
                        out.copy_from_slice(&[p[2], p[1], p[0]]);
                    }
                }
                block(i, pts, &pixels)?;
            }
        }
        while let Some(ev) = sub_events.get(sub_cursor) {
            writer.write_block_with_duration(
                ev.track_number,
                ev.pts_ms,
                ev.duration_ms,
                true,
                &ev.data,
            )?;
            sub_cursor += 1;
        }
        let marks: Vec<_> = chapters
            .iter()
            .enumerate()
            .map(|(i, c)| MarkerSpan {
                start_ms: c.start_ms,
                end_ms: chapters.get(i + 1).map_or(duration, |c| c.start_ms),
                kind: MarkerKind::Chapter,
                label: c.label.clone(),
            })
            .collect();
        writer.finish_with_chapters(Some(duration), &marks)
    }
}

fn build_subtitle_track_edit(
    track: &mp4::Mp4Track,
    orig_media_start: u64,
    orig_delay_movie: u64,
    movie_clock: u64,
    cuts: &[Cut],
    retained_duration_ms: u64,
) -> R<TrackEdit> {
    if track.timescale == 0 || track.sizes.len() != track.sample_durations.len() {
        return Err("Incomplete subtitle sample timing".into());
    }
    let scale = u64::from(track.timescale);
    let mut cut_ticks = Vec::with_capacity(cuts.len());
    for c in cuts {
        cut_ticks.push((
            scale_round(c.start_ms, scale, 1000)?,
            scale_round(c.end_ms, scale, 1000)?,
        ));
    }
    let orig_delay_track = i128::from(scale_round(orig_delay_movie, scale, movie_clock)?);
    let mut samples = Vec::new();
    let mut first_out_start: Option<u64> = None;
    let mut decode_tick = 0u64;
    for (i, &dur) in track.sample_durations.iter().enumerate() {
        let d_start = decode_tick;
        let d_end = decode_tick
            .checked_add(u64::from(dur))
            .ok_or("Subtitle track duration overflow")?;
        decode_tick = d_end;
        if dur == 0 {
            continue;
        }
        let p_start = orig_delay_track + i128::from(d_start) - i128::from(orig_media_start);
        let p_end = orig_delay_track + i128::from(d_end) - i128::from(orig_media_start);
        if p_end <= 0 {
            continue;
        }
        let vis_start = p_start.max(0) as u64;
        let vis_end = p_end as u64;
        let out_start = map_ticks(vis_start, &cut_ticks);
        let out_end = map_ticks(vis_end, &cut_ticks);
        if out_end <= out_start {
            continue;
        }
        let new_dur =
            u32::try_from(out_end - out_start).map_err(|_| "Subtitle duration overflow")?;
        first_out_start.get_or_insert(out_start);
        samples.push(SampleEntry::Copy {
            index: i,
            duration: Some(new_dur),
        });
    }
    // Timed text can start with a zero-byte gap. When the cuts remove
    // every actual cue, that gap alone cannot clear the retained timeline.
    if matches!(track.codec.as_str(), "tx3g" | "text")
        && samples.iter().all(|s| {
            matches!(s, SampleEntry::Copy { index, .. } if track.sizes[*index] == 0)
        })
    {
        samples.clear();
    }
    if samples.is_empty() {
        if matches!(track.codec.as_str(), "tx3g" | "mp4s" | "text") {
            let retained_ticks = scale_round(retained_duration_ms, scale, 1000)?
                .clamp(1, u64::from(u32::MAX)) as u32;
            samples.push(SampleEntry::Synthetic {
                data: vec![0x00, 0x00],
                duration: retained_ticks,
            });
        }
        return Ok(TrackEdit {
            samples,
            media_start: 0,
            delay_movie: 0,
        });
    }
    let delay_movie = if cuts.is_empty() && orig_media_start == 0 {
        orig_delay_movie
    } else {
        scale_round(first_out_start.unwrap_or(0), movie_clock, scale)?
    };
    Ok(TrackEdit {
        samples,
        media_start: 0,
        delay_movie,
    })
}

fn sample_at(sound: &Soundtrack, time: u64) -> usize {
    (((time * u64::from(sound.sample_rate) + 500) / 1000) as usize).min(sound.frames())
        * sound.channels
}

fn ranges(sound: &Soundtrack, cuts: &[Cut]) -> Vec<std::ops::Range<usize>> {
    let mut kept = Vec::new();
    let mut start = 0;
    for c in cuts {
        kept.push(start..sample_at(sound, c.start_ms));
        start = sample_at(sound, c.end_ms);
    }
    kept.push(start..sound.samples.len());
    kept
}

fn frame_at(total_frames: u64, sample_rate: u32, time_ms: u64) -> u64 {
    ((u128::from(time_ms) * u128::from(sample_rate) + 500) / 1000).min(u128::from(total_frames))
        as u64
}

fn frame_ranges(total_frames: u64, sample_rate: u32, cuts: &[Cut]) -> Vec<std::ops::Range<u64>> {
    let mut kept = Vec::new();
    let mut start = 0u64;
    for c in cuts {
        let end = frame_at(total_frames, sample_rate, c.start_ms);
        if end > start {
            kept.push(start..end);
        }
        start = frame_at(total_frames, sample_rate, c.end_ms);
    }
    if total_frames > start {
        kept.push(start..total_frames);
    }
    kept
}

fn copy_byte_range(
    src: &mut File,
    dst: &mut BufWriter<File>,
    offset: u64,
    mut remaining: u64,
    buf: &mut [u8],
) -> R<()> {
    src.seek(SeekFrom::Start(offset))
        .map_err(|e| e.to_string())?;
    while remaining > 0 {
        let take = (remaining as usize).min(buf.len());
        src.read_exact(&mut buf[..take])
            .map_err(|e| e.to_string())?;
        dst.write_all(&buf[..take]).map_err(|e| e.to_string())?;
        remaining -= take as u64;
    }
    Ok(())
}

/// Stream-copy retained `.disctape` video frames and audio samples directly from
/// `source` to `path` with fixed working buffers instead of holding the recording in RAM.
fn stream_disctape_export(
    source: &Path,
    path: &Path,
    meta: &NativeTapeMeta,
    starts: &[u64],
    cuts: &[Cut],
    copy_chunk_bytes: usize,
) -> R<()> {
    let kept_indices: Vec<usize> = starts
        .iter()
        .enumerate()
        .filter_map(|(i, &t)| retained_time(t, cuts).map(|_| i))
        .collect();
    let kept_audio = if meta.sound_frames > 0 {
        frame_ranges(meta.sound_frames, meta.sample_rate, cuts)
    } else {
        Vec::new()
    };
    let kept_sound_frames: u64 = kept_audio.iter().map(|r| r.end - r.start).sum();

    let mut src = File::open(source).map_err(|e| e.to_string())?;
    let mut dst = BufWriter::new(File::create(path).map_err(|e| e.to_string())?);
    dst.write_all(&crate::vhs_restore::CONTAINER_MAGIC)
        .map_err(|e| e.to_string())?;
    dst.write_all(&crate::vhs_restore::CONTAINER_VERSION.to_le_bytes())
        .map_err(|e| e.to_string())?;
    dst.write_all(&(meta.width as u32).to_le_bytes())
        .map_err(|e| e.to_string())?;
    dst.write_all(&(meta.height as u32).to_le_bytes())
        .map_err(|e| e.to_string())?;
    dst.write_all(&meta.field_order.id().to_le_bytes())
        .map_err(|e| e.to_string())?;
    dst.write_all(&(kept_indices.len() as u64).to_le_bytes())
        .map_err(|e| e.to_string())?;
    dst.write_all(&(meta.channels as u32).to_le_bytes())
        .map_err(|e| e.to_string())?;
    dst.write_all(&meta.sample_rate.to_le_bytes())
        .map_err(|e| e.to_string())?;
    dst.write_all(&kept_sound_frames.to_le_bytes())
        .map_err(|e| e.to_string())?;

    let mut frame_buf = vec![0u8; meta.frame_bytes];
    for idx in kept_indices {
        let off = meta.frames_offset + (idx as u64) * (meta.frame_bytes as u64);
        src.seek(SeekFrom::Start(off)).map_err(|e| e.to_string())?;
        src.read_exact(&mut frame_buf).map_err(|e| e.to_string())?;
        dst.write_all(&frame_buf).map_err(|e| e.to_string())?;
    }
    let audio_frame_bytes = (meta.channels as u64) * 4;
    let total_audio_bytes: u64 = kept_audio
        .iter()
        .map(|r| (r.end - r.start).saturating_mul(audio_frame_bytes))
        .sum();
    let buf_len = copy_chunk_bytes
        .min(usize::try_from(total_audio_bytes).unwrap_or(usize::MAX).max(4096))
        .max(4096);
    let mut copy_buf = vec![0u8; buf_len];
    for r in kept_audio {
        let off = meta.sound_offset + r.start * audio_frame_bytes;
        let len = (r.end - r.start) * audio_frame_bytes;
        copy_byte_range(&mut src, &mut dst, off, len, &mut copy_buf)?;
    }
    dst.flush().map_err(|e| e.to_string())
}

/// Stream-copy retained WAV/RF64 byte ranges directly from `source` to `path`,
/// preserving native integer or float sample words at 8/16/24/32/64 bits without
/// reading the source file into memory.
fn stream_wave_export(
    source: &Path,
    path: &Path,
    meta: &WaveStreamMeta,
    cuts: &[Cut],
    copy_chunk_bytes: usize,
) -> R<()> {
    let ranges = frame_ranges(meta.total_frames, meta.sample_rate, cuts);
    let kept_frames: u64 = ranges.iter().map(|r| r.end - r.start).sum();
    let data_bytes: u64 = kept_frames
        .checked_mul(meta.block_align as u64)
        .ok_or("Wave output size overflow")?;
    let fmt = &meta.fmt_chunk;
    let fmt_padded = (fmt.len() as u64).next_multiple_of(2);
    let data_padded = data_bytes.next_multiple_of(2);
    let riff_body = 4u64 + 8 + fmt_padded + 8 + data_padded;

    let mut src = File::open(source).map_err(|e| e.to_string())?;
    let mut dst = BufWriter::new(File::create(path).map_err(|e| e.to_string())?);
    let write_all = |dst: &mut BufWriter<File>, b: &[u8]| dst.write_all(b).map_err(|e| e.to_string());

    if let Ok(riff_len_u32) = u32::try_from(riff_body) {
        write_all(&mut dst, b"RIFF")?;
        write_all(&mut dst, &riff_len_u32.to_le_bytes())?;
        write_all(&mut dst, b"WAVEfmt ")?;
        write_all(&mut dst, &(fmt.len() as u32).to_le_bytes())?;
        write_all(&mut dst, fmt)?;
        if fmt.len() % 2 == 1 {
            write_all(&mut dst, &[0])?;
        }
        write_all(&mut dst, b"data")?;
        write_all(&mut dst, &(data_bytes as u32).to_le_bytes())?;
    } else {
        // RF64 header for > 4 GiB output wave files.
        let ds64_len = 28u32;
        let rf64_size = 4u64 + 8 + u64::from(ds64_len) + 8 + fmt_padded + 8 + data_padded;
        write_all(&mut dst, b"RF64")?;
        write_all(&mut dst, &u32::MAX.to_le_bytes())?;
        write_all(&mut dst, b"WAVEds64")?;
        write_all(&mut dst, &ds64_len.to_le_bytes())?;
        write_all(&mut dst, &rf64_size.to_le_bytes())?;
        write_all(&mut dst, &data_bytes.to_le_bytes())?;
        write_all(&mut dst, &kept_frames.to_le_bytes())?;
        write_all(&mut dst, &0u32.to_le_bytes())?;
        write_all(&mut dst, b"fmt ")?;
        write_all(&mut dst, &(fmt.len() as u32).to_le_bytes())?;
        write_all(&mut dst, fmt)?;
        if fmt.len() % 2 == 1 {
            write_all(&mut dst, &[0])?;
        }
        write_all(&mut dst, b"data")?;
        write_all(&mut dst, &u32::MAX.to_le_bytes())?;
    }

    let buf_len = copy_chunk_bytes
        .min(usize::try_from(data_bytes).unwrap_or(usize::MAX).max(4096))
        .max(4096);
    let mut copy_buf = vec![0u8; buf_len];
    for r in ranges {
        let off = meta.data_offset + r.start * meta.block_align as u64;
        let len = (r.end - r.start) * meta.block_align as u64;
        copy_byte_range(&mut src, &mut dst, off, len, &mut copy_buf)?;
    }
    if data_bytes % 2 == 1 {
        write_all(&mut dst, &[0])?;
    }
    dst.flush().map_err(|e| e.to_string())
}

/// Stream-export a Matroska source by reading kept video/audio blocks one at a
/// time from disk instead of holding decoded video frames in memory.
#[allow(clippy::too_many_arguments)]
fn stream_mkv_export(
    source: &Path,
    path: &Path,
    meta: &MkvStreamMeta,
    subtitles: &[SubtitleStream],
    source_duration: u64,
    cuts: &[Cut],
    chapters: &[Chapter],
    duration: u64,
) -> R<()> {
    let mut src = File::open(source).map_err(|e| e.to_string())?;
    if meta.video_track.is_none() {
        let at = meta
            .audio_tracks
            .first()
            .ok_or("Missing Matroska audio track")?;
        let rate = at.sample_rate.max(1);
        let ch = usize::from(at.channels.max(1));
        let mut pcm_all = Vec::new();
        let mut blk_buf = Vec::new();
        let mut pcm_blk = Vec::new();
        for span in meta
            .index
            .blocks
            .iter()
            .filter(|b| b.track_number == at.track_number)
        {
            mkv::read_mkv_block_span(&mut src, span, &mut blk_buf)?;
            decode_mkv_pcm_block(&at.codec_id, at.bit_depth, &blk_buf, &mut pcm_blk)?;
            pcm_all.extend_from_slice(&pcm_blk);
        }
        let s = Soundtrack::new(rate, ch, pcm_all);
        let mut kept = Vec::new();
        for r in ranges(&s, cuts) {
            kept.extend_from_slice(&s.samples[r]);
        }
        return crate::audio_mastering::write_wave(
            path,
            &Soundtrack::new(rate, ch, kept),
            crate::audio_mastering::WaveFormat::Float32,
        );
    }

    let vt = meta.video_track.as_ref().unwrap();
    let mut tracks = Vec::new();
    let v_out_num = 1u64;
    tracks.push(mkv::MkvTrackSpec {
        track_number: v_out_num,
        codec_id: vt.codec_id.clone(),
        codec_private: vt.codec_private.clone(),
        language: vt.language,
        name: vt.name.clone(),
        default_track: true,
        kind: mkv::MkvTrackKind::Video {
            width: vt.width,
            height: vt.height,
            default_duration_ns: vt.default_duration_ns,
            colour: Default::default(),
            bits_per_channel: 8,
        },
    });
    let mut audio_num_map: Vec<(u64, u64)> = Vec::new();
    for (i, at) in meta.audio_tracks.iter().enumerate() {
        let out_num = i as u64 + 2;
        audio_num_map.push((at.track_number, out_num));
        tracks.push(mkv::MkvTrackSpec {
            track_number: out_num,
            codec_id: at.codec_id.clone(),
            codec_private: at.codec_private.clone(),
            language: at.language,
            name: at.name.clone(),
            default_track: i == 0,
            kind: mkv::MkvTrackKind::Audio {
                sample_rate: at.sample_rate,
                channels: at.channels,
            },
        });
    }
    let first_sub = meta.audio_tracks.len() as u64 + 2;
    let mut sub_events = Vec::new();
    for (i, sub) in subtitles.iter().enumerate() {
        let out_num = first_sub + i as u64;
        tracks.push(mkv::MkvTrackSpec {
            track_number: out_num,
            codec_id: sub.codec_id.clone(),
            codec_private: sub.codec_private.clone(),
            language: sub.language,
            name: sub.name.clone(),
            default_track: false,
            kind: mkv::MkvTrackKind::Subtitle,
        });
        sub_events.extend(trim_mkv_subtitles(out_num, sub, cuts, source_duration));
    }
    sub_events.sort_by_key(|e| (e.pts_ms, e.track_number));
    let mut sub_cursor = 0usize;

    let mut writer = mkv::MkvWriter::create(path, "", &tracks)?;
    let mut blk_buf = Vec::new();
    for span in &meta.index.blocks {
        let out_track = if span.track_number == vt.track_number {
            Some(v_out_num)
        } else {
            audio_num_map
                .iter()
                .find(|&&(src_n, _)| src_n == span.track_number)
                .map(|&(_, dst_n)| dst_n)
        };
        let Some(dst_track) = out_track else {
            continue;
        };
        let Some(pts) = retained_time(span.pts_ms, cuts) else {
            continue;
        };
        while let Some(ev) = sub_events.get(sub_cursor) {
            if ev.pts_ms > pts {
                break;
            }
            writer.write_block_with_duration(
                ev.track_number,
                ev.pts_ms,
                ev.duration_ms,
                true,
                &ev.data,
            )?;
            sub_cursor += 1;
        }
        mkv::read_mkv_block_span(&mut src, span, &mut blk_buf)?;
        writer.write_block_with_duration(
            dst_track,
            pts,
            span.duration_ms,
            span.keyframe,
            &blk_buf,
        )?;
    }
    while let Some(ev) = sub_events.get(sub_cursor) {
        writer.write_block_with_duration(
            ev.track_number,
            ev.pts_ms,
            ev.duration_ms,
            true,
            &ev.data,
        )?;
        sub_cursor += 1;
    }
    let marks: Vec<_> = chapters
        .iter()
        .enumerate()
        .map(|(i, c)| MarkerSpan {
            start_ms: c.start_ms,
            end_ms: chapters.get(i + 1).map_or(duration, |c| c.start_ms),
            kind: MarkerKind::Chapter,
            label: c.label.clone(),
        })
        .collect();
    writer.finish_with_chapters(Some(duration), &marks)
}
