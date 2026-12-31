//! Movie adapter shared by the operations panel, CLI and served tools.
use super::video_stabilizer_media::DiscLibraryStabilizerHost;
use crate::legacy_footage::avi_sound::AudioLayout;
use crate::media_pipeline::{
    aac::{AacEncoder, AacPcmStream},
    ac3::Ac3StreamEncoder,
    metadata::looks_like_provenance,
    mkv::{self, MkvMetadata, MkvStreamIndex, MkvTrackKind, MkvTrackSpec, MkvWriter},
    profile::Colour,
};
use disc_library::{
    audio_codecs::{
        alac::{AlacStreamDecoder, AlacStreamEncoder},
        flac, mpeg_audio, ogg, opus, PcmTrack,
    },
    lip_sync::{self, Analysis, Audio, Lag, MouthTracker, Region, SegmentPlan, SegmentSpec},
    media_pipeline::{
        aac_lc, ac3,
        mp4::{
            self,
            sample_edits::{self, AudioOutputSpec, OutputBitDepth, OutputCodec},
            BudgetedMp4Tracks, Mp4Track,
        },
    },
    memory_budget::{self, AccountedVec, BudgetLease},
    settings_registry::LIP_SYNC_DEFAULTS,
    video_stabilizer::StreamingHost,
};
use serde_json::{json, Map, Value};
use std::{
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
};

type R<T> = Result<T, String>;

pub(super) fn arguments(args: &[String]) -> R<String> {
    let defaults: Value = serde_json::from_str(LIP_SYNC_DEFAULTS).map_err(|e| e.to_string())?;
    let mut values = Map::new();
    for pair in args.chunks(2) {
        let flag = &pair[0];
        let key = flag
            .strip_prefix("--")
            .ok_or("Expected an option name")?
            .replace('-', "_");
        let arg = pair
            .get(1)
            .ok_or_else(|| format!("Missing value for {flag}"))?;
        let value = if matches!(key.as_str(), "source" | "output") || defaults[&key].is_string() {
            Value::String(arg.clone())
        } else {
            serde_json::from_str(arg).map_err(|_| format!("Invalid value for {flag}"))?
        };
        if values.insert(key, value).is_some() {
            return Err(format!("Duplicate option {flag}"));
        }
    }
    Ok(Value::Object(values).to_string())
}

pub(super) fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    if values.contains_key("overwrite") {
        return Err("Choose overwrite for an individual destination".into());
    }
    crate::operation_contract::check("lip_sync_correction", &Value::Object(values.clone()), true)?;
    let mut defaults: Map<String, Value> =
        serde_json::from_str(LIP_SYNC_DEFAULTS).map_err(|e| e.to_string())?;
    defaults.extend(values.clone());
    Options::parse(&Value::Object(defaults)).map(|_| ())
}

struct Options {
    analysis: Analysis,
    region: Option<Region>,
    analysis_width: usize,
    track: usize,
    manual: Option<Lag>,
    target: f64,
    grain: f64,
    search: f64,
    fade: f64,
    segments: Vec<SegmentSpec>,
    audio_output: AudioOutputSpec,
}

fn parse_bit_depth(v: &Value) -> R<OutputBitDepth> {
    if v.is_null() {
        return Ok(OutputBitDepth::Auto);
    }
    if let Some(s) = v.as_str() {
        return OutputBitDepth::parse(s);
    }
    if let Some(n) = v.as_u64() {
        return match n {
            16 => Ok(OutputBitDepth::Int16),
            24 => Ok(OutputBitDepth::Int24),
            32 => Ok(OutputBitDepth::Int32),
            other => Err(format!(
                "Unsupported audio_bit_depth {other}; choose auto, 16, 24, 32, 32f, or 64f"
            )),
        };
    }
    Err("Invalid audio_bit_depth".into())
}

fn parse_segments(v: &Value) -> R<Vec<SegmentSpec>> {
    if v.is_null() {
        return Ok(Vec::new());
    }
    let arr = v.as_array().ok_or("segments must be an array of segment objects")?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let obj = item
            .as_object()
            .ok_or("Each timing segment must be a JSON object")?;
        for key in obj.keys() {
            if !matches!(key.as_str(), "start_ms" | "end_ms" | "offset_ms" | "drift_ppm") {
                return Err(format!("Unknown timing segment field {key:?}"));
            }
        }
        let req_f64 = |key: &str| -> R<f64> {
            obj.get(key)
                .and_then(Value::as_f64)
                .filter(|n| n.is_finite())
                .ok_or_else(|| format!("Timing segment requires finite {key}"))
        };
        let opt_f64 = |key: &str| -> R<Option<f64>> {
            match obj.get(key) {
                None | Some(Value::Null) => Ok(None),
                Some(val) => val
                    .as_f64()
                    .filter(|n| n.is_finite())
                    .map(Some)
                    .ok_or_else(|| format!("Timing segment has invalid {key}")),
            }
        };
        out.push(SegmentSpec {
            start_ms: req_f64("start_ms")?,
            end_ms: req_f64("end_ms")?,
            offset_ms: opt_f64("offset_ms")?,
            drift_ppm: opt_f64("drift_ppm")?,
        });
    }
    lip_sync::validate_segments(&out)?;
    Ok(out)
}

impl Options {
    fn parse(x: &Value) -> R<Self> {
        let number = |key: &str| {
            x[key]
                .as_f64()
                .filter(|v| v.is_finite())
                .ok_or_else(|| format!("Invalid {key}"))
        };
        let count = |key: &str| {
            x[key]
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| format!("Invalid {key}"))
        };
        let analysis = Analysis {
            sensitivity: number("sensitivity")?,
            max_offset_ms: number("max_offset_ms")?,
            step_ms: number("step_ms")?,
            window_ms: number("window_ms")?,
            min_confidence: number("min_confidence")?,
            speech_low_hz: number("speech_low_hz")?,
            speech_high_hz: number("speech_high_hz")?,
            workers: count("workers")?,
        };
        analysis.validate()?;
        let region = Region {
            x: number("mouth_x")?,
            y: number("mouth_y")?,
            width: number("mouth_width")?,
            height: number("mouth_height")?,
        };
        region.validate()?;
        let lag = Lag {
            offset_ms: number("offset_ms")?,
            drift_ppm: number("drift_ppm")?,
        };
        if lag.drift_ppm <= -1e6 {
            return Err("drift_ppm must preserve a forward audio clock".into());
        }
        let grain = number("grain_ms")?;
        let search = number("search_ms")?;
        let fade = number("fade_ms")?;
        if grain <= 0. || search < 0. || fade < 0. {
            return Err("Use positive grain_ms and non-negative search_ms and fade_ms".into());
        }
        let codec_str = x
            .get("audio_codec")
            .and_then(Value::as_str)
            .unwrap_or("auto");
        let audio_codec = OutputCodec::parse(codec_str)?;
        let audio_bit_depth = match x.get("audio_bit_depth") {
            Some(v) => parse_bit_depth(v)?,
            None => OutputBitDepth::Auto,
        };
        let audio_bitrate_kbps = match x.get("audio_bitrate_kbps") {
            None | Some(Value::Null) => 0u32,
            Some(v) => v
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or("Invalid audio_bitrate_kbps")?,
        };
        let segments = match x.get("segments") {
            Some(v) => parse_segments(v)?,
            None => Vec::new(),
        };
        Ok(Self {
            analysis,
            region: (x["mouth_mode"] == "region").then_some(region),
            analysis_width: count("analysis_width")?,
            track: count("audio_track")?,
            manual: (x["offset_mode"] == "manual").then_some(lag),
            target: number("target_ms")?,
            grain,
            search,
            fade,
            segments,
            audio_output: AudioOutputSpec {
                codec: audio_codec,
                bit_depth: audio_bit_depth,
                bitrate_kbps: audio_bitrate_kbps,
            },
        })
    }
}

fn io(e: std::io::Error) -> String {
    format!("Lip-sync movie: {e}")
}

enum Container {
    Iso {
        tracks: BudgetedMp4Tracks,
        selected: usize,
    },
    Avi(AudioLayout),
    Mkv {
        metadata: MkvMetadata,
        index: MkvStreamIndex,
        selected_track_number: u64,
        selected_audio_codec: String,
        selected_audio_bit_depth: Option<String>,
        video_pts_ms: Vec<u64>,
    },
}

struct Movie {
    container: Container,
    rate: u32,
    channels: usize,
    audio_start: f64,
    video_origin: f64,
    video_start: f64,
    video_end: Option<f64>,
    source_audio_codec: String,
    source_audio_bit_depth: Option<String>,
    samples: Vec<f64>,
    _memory: BudgetLease,
}

fn samples_for(frames: usize, channels: usize) -> R<(usize, BudgetLease)> {
    let count = frames
        .checked_mul(channels)
        .ok_or("Audio sample count overflow")?;
    let bytes = (count as u64)
        .checked_mul(16)
        .ok_or("Audio storage overflow")?;
    Ok((count, BudgetLease::reserve("lip_sync:audio", bytes, false)?))
}

fn mp4_source_depth_label(track: &Mp4Track) -> Option<String> {
    if let Some(fmt) = track.pcm {
        return OutputBitDepth::from_pcm_depth(fmt.depth)
            .label()
            .map(str::to_owned);
    }
    if track.codec == "alac" {
        let cfg = if track.alac_cookie.len() >= 28 && track.alac_cookie[..4] == [0, 0, 0, 0] {
            &track.alac_cookie[4..28]
        } else if track.alac_cookie.len() >= 24 {
            &track.alac_cookie[..24]
        } else {
            return None;
        };
        return matches!(cfg[5], 16 | 24 | 32).then(|| cfg[5].to_string());
    }
    if track.codec == "fLaC" {
        let info = if track.avcc_record.len() >= 42 && &track.avcc_record[..4] == b"fLaC" {
            &track.avcc_record[8..42]
        } else if track.avcc_record.len() >= 34 {
            &track.avcc_record[..34]
        } else {
            return None;
        };
        let packed = u64::from_be_bytes(info[10..18].try_into().ok()?);
        let bps = (((packed >> 36) & 0x1F) as u8) + 1;
        return Some(bps.to_string());
    }
    None
}

fn audio_packets(
    file: &mut File,
    track: &Mp4Track,
    pcm: &mut Vec<f64>,
    expected: usize,
    check: &dyn Fn() -> R<()>,
) -> R<()> {
    let channels = track.channels as usize;
    let rate = track.sample_rate;
    let mut aac = None;
    let mut alac = None;
    let mut ac3 = None;
    let mut flac_packets: Option<Vec<Vec<u8>>> = None;
    let mut mpeg_bytes: Option<Vec<u8>> = None;
    if track.pcm.is_none() {
        match track.codec.as_str() {
            "mp4a" => {
                if aac_lc::validate_aac_lc_config(track.aac_config())? != (rate, track.channels) {
                    return Err("AAC configuration disagrees with movie clock or layout".into());
                }
                aac = Some(aac_lc::AacLcStreamDecoder::new(channels, rate)?);
            }
            "alac" => {
                let decoder = AlacStreamDecoder::new(&track.alac_cookie)?;
                if decoder.channels() != channels || decoder.sample_rate() != rate {
                    return Err("Inconsistent lossless audio format".into());
                }
                alac = Some(decoder);
            }
            "fLaC" => {
                if track.avcc_record.is_empty() {
                    return Err("MP4 FLAC track is missing dfLa STREAMINFO".into());
                }
                flac_packets = Some(Vec::with_capacity(track.sizes.len()));
            }
            "ac-3" => ac3 = Some(ac3::Ac3StreamDecoder::new()),
            ".mp2" | ".mp3" => mpeg_bytes = Some(Vec::new()),
            other => return Err(format!("Unsupported movie audio codec {other}")),
        }
    }
    let mut packet = Vec::new();
    let mut decoded_f32 = Vec::new();
    let mut decoded_f64 = Vec::new();
    let max = track.sizes.iter().copied().max().unwrap_or_default();
    let _packet = BudgetLease::reserve("lip_sync:packet", u64::from(max), false)?;
    packet
        .try_reserve_exact(max as usize)
        .map_err(|_| "Audio packet allocation failed")?;
    for i in 0..track.sizes.len() {
        if i % 128 == 0 {
            check()?;
        }
        mp4::read_sample_into(file, track, i, &mut packet)?;
        if let Some(ref mut flac_pkts) = flac_packets {
            flac_pkts.push(packet.clone());
            continue;
        }
        if let Some(ref mut raw) = mpeg_bytes {
            raw.extend_from_slice(&packet);
            continue;
        }
        decoded_f32.clear();
        decoded_f64.clear();
        if let Some(format) = track.pcm {
            if packet.len() / usize::from(format.depth.bits() / 8) > expected - pcm.len() {
                return Err("PCM data exceeds its declared duration".into());
            }
            format.decode_f64(&packet, channels, pcm)?;
        } else if let Some(decoder) = &mut aac {
            decoder.decode_frame(&packet, &mut decoded_f32)?;
        } else if let Some(decoder) = &mut alac {
            decoder.decode_packet_f64(&packet, &mut decoded_f64)?;
        } else if let Some(decoder) = &mut ac3 {
            decoder.decode_chunk(&packet, &mut decoded_f32)?;
        }
        let remaining = expected - pcm.len();
        if !decoded_f64.is_empty() {
            if remaining == 0 || (decoded_f64.len() > remaining && i + 1 != track.sizes.len()) {
                return Err("Audio packet timing exceeds its declared duration".into());
            }
            pcm.extend(decoded_f64.iter().take(remaining).copied());
        } else if !decoded_f32.is_empty() {
            // A partial final access unit can include padding. A clock that
            // discards whole packets would silently lose part of the dialogue.
            if remaining == 0 || (decoded_f32.len() > remaining && i + 1 != track.sizes.len()) {
                return Err("Audio packet timing exceeds its declared duration".into());
            }
            pcm.extend(decoded_f32.iter().take(remaining).map(|&v| v as f64));
        }
    }
    if let Some(pkts) = flac_packets {
        check()?;
        let (sr, ch, _, samples) = flac::decode_flac_packets_f64(&track.avcc_record, &pkts)?;
        if sr != rate || ch != channels {
            return Err("Inconsistent MP4 FLAC audio format".into());
        }
        let take = samples.len().min(expected);
        pcm.extend_from_slice(&samples[..take]);
    }
    if let Some(raw) = mpeg_bytes {
        check()?;
        let track_pcm = mpeg_audio::decode_mpeg_audio(&raw)?;
        if track_pcm.sample_rate != rate || track_pcm.channels != channels {
            return Err("Inconsistent MPEG audio format".into());
        }
        pcm.extend(track_pcm.samples.iter().take(expected).map(|&v| f64::from(v)));
    }
    if let Some(mut decoder) = ac3 {
        decoder.finish()?;
        if decoder.channels() != Some(channels) || decoder.sample_rate() != Some(rate) {
            return Err("Inconsistent AC-3 layout".into());
        }
    }
    Ok(())
}

fn decode_mkv_pcm_f64(
    codec_id: &str,
    bit_depth: u16,
    channels: usize,
    packets: &[Vec<u8>],
) -> R<(Vec<f64>, String)> {
    let big_endian = codec_id == "A_PCM/INT/BIG";
    let float = codec_id == "A_PCM/FLOAT/IEEE";
    let bytes_per_sample = usize::from(bit_depth / 8);
    if float {
        if !matches!(bit_depth, 32 | 64) {
            return Err(format!("Unsupported Matroska float PCM bit depth {bit_depth}"));
        }
    } else if !matches!(bit_depth, 8 | 16 | 24 | 32) {
        return Err(format!("Unsupported Matroska integer PCM bit depth {bit_depth}"));
    }
    let total_bytes: usize = packets.iter().map(Vec::len).sum();
    let frame_bytes = channels
        .checked_mul(bytes_per_sample)
        .filter(|&v| v > 0)
        .ok_or("Invalid Matroska PCM frame size")?;
    if total_bytes % frame_bytes != 0 {
        return Err("Matroska PCM ends in a partial sample frame".into());
    }
    let total_samples = total_bytes / bytes_per_sample;
    let mut out = Vec::new();
    out.try_reserve_exact(total_samples)
        .map_err(|_| "Matroska PCM allocation failed")?;
    for pkt in packets {
        if pkt.len() % bytes_per_sample != 0 {
            return Err("Matroska PCM packet has partial sample".into());
        }
        for b in pkt.chunks_exact(bytes_per_sample) {
            let sample = match (float, big_endian, bytes_per_sample) {
                (false, _, 1) => (b[0] as f64 - 128.0) / 128.0,
                (false, false, 2) => f64::from(i16::from_le_bytes([b[0], b[1]])) / 32768.0,
                (false, true, 2) => f64::from(i16::from_be_bytes([b[0], b[1]])) / 32768.0,
                (false, false, 3) => {
                    f64::from(i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8) / 8_388_608.0
                }
                (false, true, 3) => {
                    f64::from(i32::from_be_bytes([b[0], b[1], b[2], 0]) >> 8) / 8_388_608.0
                }
                (false, false, 4) => {
                    f64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])) / 2_147_483_648.0
                }
                (false, true, 4) => {
                    f64::from(i32::from_be_bytes([b[0], b[1], b[2], b[3]])) / 2_147_483_648.0
                }
                (true, _, 4) => f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
                (true, _, 8) => {
                    f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
                }
                _ => unreachable!(),
            };
            out.push(sample);
        }
    }
    let label = if float {
        format!("{bit_depth}f")
    } else {
        bit_depth.to_string()
    };
    Ok((out, label))
}

fn encode_mkv_pcm_bytes(
    codec_id: &str,
    bit_depth: u16,
    samples: &[f64],
    out: &mut Vec<u8>,
) -> R<()> {
    let big_endian = codec_id == "A_PCM/INT/BIG";
    let float = codec_id == "A_PCM/FLOAT/IEEE";
    out.clear();
    for &x in samples {
        let s = if x.is_finite() { x } else { 0.0 };
        // RFC 9559 (Matroska A_PCM/INT/*): 8-bit unsigned offset-binary [0, 255]
        // and 16/24/32-bit signed two's-complement [-2^(N-1), 2^(N-1) - 1].
        match (float, big_endian, bit_depth) {
            (true, _, 64) => out.extend_from_slice(&s.to_le_bytes()),
            (true, _, 32) => out.extend_from_slice(&(s as f32).to_le_bytes()),
            (false, _, 8) => out.push((s * 128.0 + 128.0).round().clamp(0.0, 255.0) as u8),
            (false, false, 16) => {
                let v = ((s * 32768.0).round() as i64).clamp(-32768, 32767) as i16;
                out.extend_from_slice(&v.to_le_bytes());
            }
            (false, true, 16) => {
                let v = ((s * 32768.0).round() as i64).clamp(-32768, 32767) as i16;
                out.extend_from_slice(&v.to_be_bytes());
            }
            (false, false, 24) => {
                let v = ((s * 8_388_608.0).round() as i64).clamp(-8_388_608, 8_388_607) as i32;
                out.extend_from_slice(&v.to_le_bytes()[..3]);
            }
            (false, true, 24) => {
                let v = ((s * 8_388_608.0).round() as i64).clamp(-8_388_608, 8_388_607) as i32;
                out.extend_from_slice(&v.to_be_bytes()[1..]);
            }
            (false, false, 32) => {
                let v = ((s * 2_147_483_648.0).round() as i64)
                    .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
                out.extend_from_slice(&v.to_le_bytes());
            }
            (false, true, 32) => {
                let v = ((s * 2_147_483_648.0).round() as i64)
                    .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
                out.extend_from_slice(&v.to_be_bytes());
            }
            _ => return Err(format!("Unsupported Matroska PCM bit depth {bit_depth}")),
        }
    }
    Ok(())
}

fn decode_mkv_audio(
    file: &mut File,
    track: &mkv::MkvDemuxTrack,
    blocks: &[mkv::MkvBlockSpan],
    check: &dyn Fn() -> R<()>,
) -> R<(u32, usize, Vec<f64>, Option<String>)> {
    let mut packets: Vec<Vec<u8>> = Vec::new();
    let mut buf = Vec::new();
    for (i, span) in blocks.iter().enumerate() {
        if i % 128 == 0 {
            check()?;
        }
        if span.track_number != track.track_number {
            continue;
        }
        mkv::read_mkv_block_span(file, span, &mut buf)?;
        packets.push(buf.clone());
    }
    if packets.is_empty() {
        return Err("Matroska audio track contains no packets".into());
    }
    let channels = usize::from(track.channels);
    let rate = track.sample_rate;
    if rate == 0 || channels == 0 {
        return Err("Invalid Matroska audio sample rate or channels".into());
    }
    match track.codec_id.as_str() {
        "A_PCM/INT/LIT" | "A_PCM/INT/BIG" | "A_PCM/FLOAT/IEEE" => {
            let bits = if track.bit_depth > 0 {
                track.bit_depth
            } else if track.codec_id == "A_PCM/FLOAT/IEEE" {
                32
            } else {
                16
            };
            let (samples, label) = decode_mkv_pcm_f64(&track.codec_id, bits, channels, &packets)?;
            Ok((rate, channels, samples, Some(label)))
        }
        "A_FLAC" => {
            if track.codec_private.is_empty() {
                return Err("Matroska FLAC track is missing CodecPrivate STREAMINFO".into());
            }
            let (sr, ch, bps, samples) = flac::decode_flac_packets_f64(&track.codec_private, &packets)?;
            Ok((sr, ch, samples, Some(bps.to_string())))
        }
        "A_ALAC" => {
            let decoder = AlacStreamDecoder::new(&track.codec_private)?;
            let mut samples = Vec::new();
            for (i, pkt) in packets.iter().enumerate() {
                if i % 128 == 0 {
                    check()?;
                }
                decoder.decode_packet_f64(pkt, &mut samples)?;
            }
            Ok((
                decoder.sample_rate(),
                decoder.channels(),
                samples,
                Some(decoder.bit_depth().to_string()),
            ))
        }
        "A_AAC" | "A_AAC/MPEG4/LC" | "A_AAC/MPEG2/LC" => {
            let (dec_rate, dec_ch) = if !track.codec_private.is_empty() {
                aac_lc::validate_aac_lc_config(&track.codec_private).unwrap_or((rate, track.channels))
            } else {
                (rate, track.channels)
            };
            let mut dec = aac_lc::AacLcStreamDecoder::new(usize::from(dec_ch), dec_rate)?;
            let mut tmp = Vec::new();
            let mut samples = Vec::new();
            for (i, pkt) in packets.iter().enumerate() {
                if i % 128 == 0 {
                    check()?;
                }
                tmp.clear();
                dec.decode_frame(pkt, &mut tmp)?;
                samples.extend(tmp.iter().map(|&v| f64::from(v)));
            }
            Ok((dec_rate, usize::from(dec_ch), samples, None))
        }
        "A_AC3" => {
            let mut dec = ac3::Ac3StreamDecoder::new();
            let mut tmp = Vec::new();
            let mut samples = Vec::new();
            for (i, pkt) in packets.iter().enumerate() {
                if i % 128 == 0 {
                    check()?;
                }
                tmp.clear();
                dec.decode_chunk(pkt, &mut tmp)?;
                samples.extend(tmp.iter().map(|&v| f64::from(v)));
            }
            dec.finish()?;
            let sr = dec.sample_rate().unwrap_or(rate);
            let ch = dec.channels().unwrap_or(channels);
            Ok((sr, ch, samples, None))
        }
        "A_OPUS" => {
            let pcm_track = if track.codec_private.starts_with(b"OpusHead") {
                opus::decode_opus_packets(&track.codec_private, &packets, None)?
            } else if packets.len() >= 2 && packets[0].starts_with(b"OpusHead") {
                opus::decode_opus_packets(&packets[0], &packets[1..], None)?
            } else {
                return Err("Matroska Opus track missing OpusHead header".into());
            };
            Ok((
                pcm_track.sample_rate,
                pcm_track.channels,
                pcm_track.samples.into_iter().map(f64::from).collect(),
                None,
            ))
        }
        "A_VORBIS" => {
            let pcm_track = if !track.codec_private.is_empty() {
                let [id, comment, setup] = mkv::unlace_vorbis_headers(&track.codec_private)?;
                ogg::decode_vorbis_packets(&id, &comment, &setup, &packets, None)?
            } else if packets.len() >= 4 {
                ogg::decode_vorbis_packets(&packets[0], &packets[1], &packets[2], &packets[3..], None)?
            } else {
                return Err("Matroska Vorbis track missing setup headers".into());
            };
            Ok((
                pcm_track.sample_rate,
                pcm_track.channels,
                pcm_track.samples.into_iter().map(f64::from).collect(),
                None,
            ))
        }
        "A_MPEG/L3" | "A_MPEG/L2" => {
            let mut joined = Vec::new();
            for pkt in &packets {
                joined.extend_from_slice(pkt);
            }
            let pcm_track = mpeg_audio::decode_mpeg_audio(&joined)?;
            Ok((
                pcm_track.sample_rate,
                pcm_track.channels,
                pcm_track.samples.into_iter().map(f64::from).collect(),
                None,
            ))
        }
        other => Err(format!("Unsupported Matroska audio codec {other}")),
    }
}

fn encode_mkv_replacement_audio(
    source_codec: &str,
    source_depth: Option<&str>,
    rate: u32,
    channels: usize,
    audio_start_ms: f64,
    pcm: &[f64],
    spec: AudioOutputSpec,
    webm: bool,
    check: &dyn Fn() -> R<()>,
) -> R<(
    String,
    Vec<u8>,
    u16,
    Vec<(Vec<u8>, u64, Option<u64>)>,
    Option<&'static str>,
)> {
    let resolved_codec = match spec.codec {
        OutputCodec::Auto => {
            if webm {
                if source_codec == "A_VORBIS" {
                    OutputCodec::Vorbis
                } else {
                    OutputCodec::Opus
                }
            } else if source_codec.starts_with("A_PCM/") {
                OutputCodec::Pcm
            } else if source_codec == "A_ALAC" {
                OutputCodec::Alac
            } else {
                OutputCodec::Flac
            }
        }
        other => other,
    };
    if webm && !matches!(resolved_codec, OutputCodec::Opus | OutputCodec::Vorbis) {
        return Err("WebM output supports only Opus or Vorbis audio".into());
    }
    // RFC 9559 (Matroska Cluster/SimpleBlock): track timestamps are unsigned (>= 0 ms).
    let start_ms = audio_start_ms.max(0.0);
    let total_frames = pcm.len() / channels;
    let pts_for_frame = |frame: usize| -> u64 {
        (start_ms + frame as f64 * 1000.0 / f64::from(rate)).round().max(0.0) as u64
    };
    match resolved_codec {
        OutputCodec::Pcm => {
            if spec.bitrate_kbps != 0 {
                return Err("audio_bitrate_kbps applies only to lossy audio codecs".into());
            }
            let (codec_id, bits, label): (&str, u16, &'static str) = match spec.bit_depth {
                OutputBitDepth::Auto => match (source_codec, source_depth) {
                    ("A_PCM/INT/BIG", Some("16")) => ("A_PCM/INT/BIG", 16, "16"),
                    ("A_PCM/INT/BIG", Some("24")) => ("A_PCM/INT/BIG", 24, "24"),
                    ("A_PCM/INT/BIG", Some("32")) => ("A_PCM/INT/BIG", 32, "32"),
                    ("A_PCM/FLOAT/IEEE", Some("64f")) => ("A_PCM/FLOAT/IEEE", 64, "64f"),
                    ("A_PCM/FLOAT/IEEE", _) => ("A_PCM/FLOAT/IEEE", 32, "32f"),
                    (_, Some("16")) => ("A_PCM/INT/LIT", 16, "16"),
                    (_, Some("24")) => ("A_PCM/INT/LIT", 24, "24"),
                    (_, Some("32")) => ("A_PCM/INT/LIT", 32, "32"),
                    _ => ("A_PCM/INT/LIT", 24, "24"),
                },
                OutputBitDepth::Int16 => ("A_PCM/INT/LIT", 16, "16"),
                OutputBitDepth::Int24 => ("A_PCM/INT/LIT", 24, "24"),
                OutputBitDepth::Int32 => ("A_PCM/INT/LIT", 32, "32"),
                OutputBitDepth::Float32 => ("A_PCM/FLOAT/IEEE", 32, "32f"),
                OutputBitDepth::Float64 => ("A_PCM/FLOAT/IEEE", 64, "64f"),
            };
            let mut packets = Vec::new();
            let mut raw = Vec::new();
            let mut frame_pos = 0usize;
            for chunk in pcm.chunks(4096 * channels) {
                check()?;
                let n = chunk.len() / channels;
                encode_mkv_pcm_bytes(codec_id, bits, chunk, &mut raw)?;
                let pts = pts_for_frame(frame_pos);
                let next_pts = pts_for_frame(frame_pos + n);
                packets.push((raw.clone(), pts, Some(next_pts.saturating_sub(pts))));
                frame_pos += n;
            }
            Ok((codec_id.into(), Vec::new(), bits, packets, Some(label)))
        }
        OutputCodec::Flac => {
            if spec.bitrate_kbps != 0 {
                return Err("audio_bitrate_kbps applies only to lossy audio codecs".into());
            }
            let bits = match spec.bit_depth {
                OutputBitDepth::Auto => match source_depth {
                    Some("16") if source_codec == "A_FLAC" => 16u8,
                    _ => 24u8,
                },
                OutputBitDepth::Int16 => 16,
                OutputBitDepth::Int24 => 24,
                OutputBitDepth::Int32 | OutputBitDepth::Float32 | OutputBitDepth::Float64 => {
                    return Err("FLAC supports 16 or 24-bit integer samples".into());
                }
            };
            check()?;
            let (header, frames) = flac::encode_flac_packets_f64(pcm, rate, channels, bits)?;
            let mut packets = Vec::with_capacity(frames.len());
            let mut frame_pos = 0usize;
            for (bytes, n) in frames {
                check()?;
                let pts = pts_for_frame(frame_pos);
                let next_pts = pts_for_frame(frame_pos + n as usize);
                packets.push((bytes, pts, Some(next_pts.saturating_sub(pts))));
                frame_pos += n as usize;
            }
            let label = if bits == 16 { "16" } else { "24" };
            Ok((
                "A_FLAC".into(),
                header,
                u16::from(bits),
                packets,
                Some(label),
            ))
        }
        OutputCodec::Alac => {
            if spec.bitrate_kbps != 0 {
                return Err("audio_bitrate_kbps applies only to lossy audio codecs".into());
            }
            let bits = match spec.bit_depth {
                OutputBitDepth::Auto => match source_depth {
                    Some("16") if source_codec == "A_ALAC" => 16u8,
                    Some("32") if source_codec == "A_ALAC" => 32u8,
                    _ => 24u8,
                },
                OutputBitDepth::Int16 => 16,
                OutputBitDepth::Int24 => 24,
                OutputBitDepth::Int32 => 32,
                OutputBitDepth::Float32 | OutputBitDepth::Float64 => {
                    return Err(
                        "ALAC supports 16, 24, or 32-bit integer samples; select PCM for float output"
                            .into(),
                    );
                }
            };
            let mut encoder = AlacStreamEncoder::new_with_bit_depth(rate, channels, bits)?;
            let cookie = encoder.magic_cookie();
            let mut packets = Vec::new();
            let mut frame_pos = 0usize;
            for chunk in pcm.chunks(4096 * channels) {
                check()?;
                for (bytes, n) in encoder.push_f64(chunk)? {
                    let pts = pts_for_frame(frame_pos);
                    let next_pts = pts_for_frame(frame_pos + n as usize);
                    packets.push((bytes, pts, Some(next_pts.saturating_sub(pts))));
                    frame_pos += n as usize;
                }
            }
            if let Some((bytes, n)) = encoder.finish()? {
                let pts = pts_for_frame(frame_pos);
                let next_pts = pts_for_frame(frame_pos + n as usize);
                packets.push((bytes, pts, Some(next_pts.saturating_sub(pts))));
            }
            let label = match bits {
                16 => "16",
                24 => "24",
                _ => "32",
            };
            Ok((
                "A_ALAC".into(),
                cookie,
                u16::from(bits),
                packets,
                Some(label),
            ))
        }
        OutputCodec::Aac => {
            if spec.bit_depth != OutputBitDepth::Auto {
                return Err(
                    "audio_bit_depth applies only to PCM, ALAC, or FLAC; use audio_bitrate_kbps for AAC"
                        .into(),
                );
            }
            // ISO/IEC 14496-3 Table 1.19 channelConfiguration 1..=7 maps to 1, 2, 3, 4, 5, 6, or 8 channels.
            if !matches!(channels, 1 | 2 | 3 | 4 | 5 | 6 | 8) {
                return Err(format!("AAC-LC does not support {channels} channels"));
            }
            if AacEncoder::nearest_sample_rate(rate) != rate {
                return Err(format!("AAC-LC does not support {rate} Hz"));
            }
            // Match AacEncoder default per-channel rate (96 kbps/ch, src/media_pipeline/aac.rs).
            let bitrate = if spec.bitrate_kbps == 0 {
                96 * channels as u32
            } else {
                spec.bitrate_kbps
            };
            let encoder = AacEncoder::new(rate, channels as u16, bitrate);
            let asc = encoder.audio_specific_config().to_vec();
            let mut stream = AacPcmStream::new(encoder);
            let mut f32_buf = Vec::new();
            let mut packets = Vec::new();
            let mut frame_pos = 0usize;
            for chunk in pcm.chunks(4096 * channels) {
                check()?;
                f32_buf.clear();
                f32_buf.extend(chunk.iter().map(|&s| s as f32));
                for frame in stream.push_f32(&f32_buf) {
                    let rem = total_frames.saturating_sub(frame_pos);
                    if rem == 0 {
                        break;
                    }
                    let take = 1024usize.min(rem);
                    let pts = pts_for_frame(frame_pos);
                    let next_pts = pts_for_frame(frame_pos + take);
                    packets.push((frame.data, pts, Some(next_pts.saturating_sub(pts))));
                    frame_pos += take;
                }
            }
            for frame in stream.finish() {
                let rem = total_frames.saturating_sub(frame_pos);
                if rem == 0 {
                    break;
                }
                let take = 1024usize.min(rem);
                let pts = pts_for_frame(frame_pos);
                let next_pts = pts_for_frame(frame_pos + take);
                packets.push((frame.data, pts, Some(next_pts.saturating_sub(pts))));
                frame_pos += take;
            }
            Ok(("A_AAC".into(), asc, 0, packets, None))
        }
        OutputCodec::Ac3 => {
            if spec.bit_depth != OutputBitDepth::Auto {
                return Err(
                    "audio_bit_depth applies only to PCM, ALAC, or FLAC; use audio_bitrate_kbps for AC-3"
                        .into(),
                );
            }
            // ATSC A/52 Section 5.4.1: AC-3 supports 32/44.1/48 kHz and 1..=6 channels.
            if !matches!(rate, 32_000 | 44_100 | 48_000) || !(1..=6).contains(&channels) {
                return Err(format!(
                    "AC-3 requires 32/44.1/48 kHz and 1..=6 channels, got {rate} Hz / {channels} ch"
                ));
            }
            let mut encoder = Ac3StreamEncoder::new(rate, channels, spec.bitrate_kbps)?;
            let mut f32_buf = Vec::new();
            let mut packets = Vec::new();
            let mut frame_pos = 0usize;
            for chunk in pcm.chunks(4096 * channels) {
                check()?;
                f32_buf.clear();
                f32_buf.extend(chunk.iter().map(|&s| s as f32));
                for (bytes, n) in encoder.push_f32(&f32_buf)? {
                    let rem = total_frames.saturating_sub(frame_pos);
                    if rem == 0 {
                        break;
                    }
                    let take = (n as usize).min(rem);
                    let pts = pts_for_frame(frame_pos);
                    let next_pts = pts_for_frame(frame_pos + take);
                    packets.push((bytes, pts, Some(next_pts.saturating_sub(pts))));
                    frame_pos += take;
                }
            }
            for (bytes, n) in encoder.flush()? {
                let rem = total_frames.saturating_sub(frame_pos);
                if rem == 0 {
                    break;
                }
                let take = (n as usize).min(rem);
                let pts = pts_for_frame(frame_pos);
                let next_pts = pts_for_frame(frame_pos + take);
                packets.push((bytes, pts, Some(next_pts.saturating_sub(pts))));
                frame_pos += take;
            }
            Ok(("A_AC3".into(), Vec::new(), 0, packets, None))
        }
        OutputCodec::Opus => {
            if spec.bit_depth != OutputBitDepth::Auto {
                return Err(
                    "audio_bit_depth applies only to PCM, ALAC, or FLAC; use audio_bitrate_kbps for Opus"
                        .into(),
                );
            }
            let track = PcmTrack::new(rate, channels, pcm.iter().map(|&v| v as f32).collect());
            check()?;
            let (head, raw_pkts, _) = opus::encode_opus_packets(&track, spec.bitrate_kbps)?;
            let mut packets = Vec::with_capacity(raw_pkts.len());
            for (i, bytes) in raw_pkts.into_iter().enumerate() {
                let pts = (start_ms + i as f64 * 20.0).round() as u64;
                packets.push((bytes, pts, Some(20)));
            }
            Ok(("A_OPUS".into(), head, 0, packets, None))
        }
        OutputCodec::Vorbis => {
            if spec.bit_depth != OutputBitDepth::Auto {
                return Err(
                    "audio_bit_depth applies only to PCM, ALAC, or FLAC; use audio_bitrate_kbps for Vorbis"
                        .into(),
                );
            }
            let track = PcmTrack::new(rate, channels, pcm.iter().map(|&v| v as f32).collect());
            check()?;
            let (headers, raw_pkts) = ogg::encode_vorbis_packets(&track, spec.bitrate_kbps)?;
            let private = mkv::xiph_lace_vorbis_headers(&headers)?;
            let mut packets = Vec::with_capacity(raw_pkts.len());
            let mut prev_granule = 0u64;
            for (bytes, granule) in raw_pkts {
                let pts = pts_for_frame(prev_granule as usize);
                let next_pts = pts_for_frame(granule as usize);
                packets.push((bytes, pts, Some(next_pts.saturating_sub(pts))));
                prev_granule = granule;
            }
            Ok(("A_VORBIS".into(), private, 0, packets, None))
        }
        OutputCodec::Auto => unreachable!(),
    }
}

impl Movie {
    fn open(source: &Path, index: usize, check: &dyn Fn() -> R<()>) -> R<Self> {
        let mut file =
            File::open(source).map_err(|e| format!("Cannot open {}: {e}", source.display()))?;
        let mut header = [0; 12];
        file.read_exact(&mut header).map_err(io)?;
        if &header[..4] == b"RIFF" && &header[8..] == b"AVI " {
            let layout = AudioLayout::open(&mut file, index)?;
            let (_, memory) = samples_for(layout.frames(), layout.channels)?;
            let samples = layout.decode(&mut file, check)?;
            let depth = layout.bit_depth_label().to_owned();
            return Ok(Self {
                video_origin: layout.video_start,
                video_start: layout.video_start,
                video_end: None,
                audio_start: layout.audio_start,
                rate: layout.rate,
                channels: layout.channels,
                source_audio_codec: "pcm".into(),
                source_audio_bit_depth: Some(depth),
                container: Container::Avi(layout),
                samples,
                _memory: memory,
            });
        }
        if header[..4] == [0x1A, 0x45, 0xDF, 0xA3] {
            let metadata = mkv::read_mkv_metadata(source)?;
            let stream_index = mkv::index_mkv_media(source)?;
            let video_track = stream_index
                .tracks
                .iter()
                .find(|t| t.track_type == 1)
                .ok_or("Matroska movie has no video track")?;
            let audio_track = stream_index
                .tracks
                .iter()
                .filter(|t| t.track_type == 2)
                .nth(index)
                .ok_or_else(|| format!("Movie audio track {index} does not exist"))?
                .clone();
            let mut video_pts_ms: Vec<u64> = stream_index
                .blocks
                .iter()
                .filter(|b| b.track_number == video_track.track_number)
                .map(|b| b.pts_ms)
                .collect();
            video_pts_ms.sort_unstable();
            if video_pts_ms.is_empty() {
                return Err("Empty Matroska video track".into());
            }
            let audio_start = stream_index
                .blocks
                .iter()
                .filter(|b| b.track_number == audio_track.track_number)
                .map(|b| b.pts_ms)
                .min()
                .unwrap_or(0) as f64;
            let (rate, channels, samples, source_depth) =
                decode_mkv_audio(&mut file, &audio_track, &stream_index.blocks, check)?;
            let (_, memory) = samples_for(samples.len() / channels.max(1), channels)?;
            let video_origin = video_pts_ms[0] as f64;
            return Ok(Self {
                source_audio_codec: audio_track.codec_id.clone(),
                source_audio_bit_depth: source_depth.clone(),
                container: Container::Mkv {
                    metadata,
                    index: stream_index,
                    selected_track_number: audio_track.track_number,
                    selected_audio_codec: audio_track.codec_id,
                    selected_audio_bit_depth: source_depth,
                    video_pts_ms,
                },
                rate,
                channels,
                audio_start,
                video_origin,
                video_start: video_origin,
                video_end: None,
                samples,
                _memory: memory,
            });
        }
        let yolo = memory_budget::effective_config().mode.is_yolo();
        let moov = mp4::top_level_box_budgeted(source, b"moov", yolo)?;
        let tracks = mp4::tracks_from_header_budgeted(&moov, yolo)?;
        let file_size = file.metadata().map_err(io)?.len();
        for track in tracks.iter() {
            if track.sizes.len() != track.offsets.len()
                || track
                    .offsets
                    .iter()
                    .zip(&track.sizes)
                    .any(|(&offset, &size)| {
                        offset > file_size || u64::from(size) > file_size - offset
                    })
            {
                return Err("Movie sample extends outside the source file".into());
            }
        }
        let (vi, video) = tracks
            .iter()
            .enumerate()
            .find(|(_, t)| t.is_video())
            .ok_or("Missing movie video track")?;
        let (selected, sound) = tracks
            .iter()
            .enumerate()
            .filter(|(_, t)| t.is_audio())
            .nth(index)
            .ok_or_else(|| format!("Movie audio track {index} does not exist"))?;
        let (video_start, video_end) = sample_edits::presentation_span(&moov, vi, video)?;
        let (delay, audio_end) = sample_edits::presentation_span(&moov, selected, sound)?;
        let mut dts = 0i128;
        let mut first = i128::MAX;
        for (i, &duration) in video.sample_durations.iter().enumerate() {
            first = first.min(dts + video.composition_offsets.get(i).copied().unwrap_or(0) as i128);
            dts += duration as i128;
        }
        if first == i128::MAX {
            return Err("Empty movie video track".into());
        }
        let video_origin = video_start
            + 1000. * (first - video.media_start as i128) as f64 / video.timescale as f64;
        let rate = sound.sample_rate;
        let channels = sound.channels as usize;
        if rate == 0 || channels == 0 {
            return Err("Invalid sound sample rate or channels".into());
        }
        let sample_at = |ticks: u64| -> R<usize> {
            usize::try_from(
                (ticks as u128 * rate as u128 + sound.timescale as u128 / 2)
                    / sound.timescale as u128,
            )
            .map_err(|_| "Sound duration overflow".into())
        };
        let raw_frames = sample_at(sound.duration_ticks)?;
        let lead = (delay * rate as f64 / 1000.).round() as usize;
        let skip = sample_at(sound.media_start)?;
        let (count, memory) = samples_for(
            raw_frames.checked_add(lead).ok_or("Audio delay overflow")?,
            channels,
        )?;
        let mut samples = Vec::new();
        samples
            .try_reserve_exact(count)
            .map_err(|_| "Soundtrack allocation failed")?;
        audio_packets(&mut file, sound, &mut samples, raw_frames * channels, check)?;
        if samples.len() < raw_frames * channels || skip >= raw_frames {
            return Err("Movie audio does not cover its declared duration".into());
        }
        // Flatten only the selected track's playback edit into PCM. This
        // makes a correction into a leading empty edit possible.
        let mut frames = raw_frames - skip + lead;
        if let Some(end) = audio_end {
            frames = frames.min((end * rate as f64 / 1000.).round() as usize);
        }
        samples.resize(count, 0.);
        samples.copy_within(skip * channels..raw_frames * channels, lead * channels);
        samples[..lead * channels].fill(0.);
        samples.truncate(frames * channels);
        let source_audio_codec = sound.codec.clone();
        let source_audio_bit_depth = mp4_source_depth_label(sound);
        Ok(Self {
            container: Container::Iso { tracks, selected },
            rate,
            channels,
            audio_start: 0.,
            video_origin,
            video_start,
            video_end,
            source_audio_codec,
            source_audio_bit_depth,
            samples,
            _memory: memory,
        })
    }

    fn audio(&self) -> Audio<'_> {
        Audio {
            samples: &self.samples,
            channels: self.channels,
            rate: self.rate,
            start_ms: self.audio_start,
        }
    }

    fn container_family(&self) -> ContainerFamily {
        match &self.container {
            Container::Avi(_) => ContainerFamily::Avi,
            Container::Iso { .. } => ContainerFamily::Iso,
            Container::Mkv { .. } => ContainerFamily::Mkv,
        }
    }

    fn write(
        &self,
        source: &Path,
        output_path: &Path,
        file: File,
        stage: &Path,
        pcm: &[f64],
        spec: AudioOutputSpec,
        check: &dyn Fn() -> R<()>,
    ) -> R<(String, Option<String>)> {
        match &self.container {
            Container::Iso { tracks, selected } => {
                let depth = sample_edits::replace_soundtrack_with_spec(
                    source, file, tracks, *selected, pcm, spec, check,
                )?;
                check()?;
                let delivered = mp4::read_tracks_budgeted(stage, false)?;
                if delivered.len() != tracks.len() {
                    return Err("Movie track count changed".into());
                }
                for (index, (a, b)) in tracks.iter().zip(delivered.iter()).enumerate() {
                    if a.handler != b.handler
                        || a.language != b.language
                        || a.enabled != b.enabled
                        || a.channels != b.channels
                        || a.sample_rate != b.sample_rate
                        || a.width != b.width
                        || a.height != b.height
                        || (index != *selected
                            && (a.timescale != b.timescale
                                || a.sample_durations != b.sample_durations
                                || a.composition_offsets != b.composition_offsets
                                || a.codec != b.codec
                                || a.media_start != b.media_start
                                || a.edit_delay_ticks != b.edit_delay_ticks
                                || a.sync_samples != b.sync_samples))
                    {
                        return Err(format!("Playback metadata changed on movie track {index}"));
                    }
                }
                let result = &delivered[*selected];
                if result.duration_ticks != (pcm.len() / self.channels) as u64
                    || result.timescale != self.rate
                {
                    return Err("Replacement soundtrack duration changed".into());
                }
                Ok((result.codec.clone(), depth.map(str::to_owned)))
            }
            Container::Avi(layout) => {
                if !matches!(spec.codec, OutputCodec::Auto | OutputCodec::Pcm) {
                    return Err("AVI output supports PCM audio; select auto or pcm".into());
                }
                if spec.bitrate_kbps != 0 {
                    return Err("audio_bitrate_kbps applies only to lossy audio codecs".into());
                }
                let src_depth = layout.bit_depth_label();
                if let Some(req_label) = spec.bit_depth.label() {
                    if req_label != src_depth {
                        return Err(format!(
                            "AVI in-place replacement preserves source PCM depth ({src_depth}); select auto or {src_depth}"
                        ));
                    }
                }
                layout.write(&mut File::open(source).map_err(io)?, file, pcm, check)?;
                if fs::metadata(source).map_err(io)?.len() != fs::metadata(stage).map_err(io)?.len()
                {
                    return Err("AVI output size changed".into());
                }
                Ok(("pcm".into(), Some(src_depth.to_owned())))
            }
            Container::Mkv {
                metadata,
                index,
                selected_track_number,
                selected_audio_codec,
                selected_audio_bit_depth,
                ..
            } => {
                let webm = output_path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("webm"));
                let (new_codec_id, new_private, new_bit_depth, new_packets, reported_depth) =
                    encode_mkv_replacement_audio(
                        selected_audio_codec,
                        selected_audio_bit_depth.as_deref(),
                        self.rate,
                        self.channels,
                        self.audio_start,
                        pcm,
                        spec,
                        webm,
                        check,
                    )?;
                let mut specs = Vec::with_capacity(index.tracks.len());
                let mut audio_depths: Vec<(u64, u16)> = Vec::new();
                for tr in &index.tracks {
                    let is_selected = tr.track_number == *selected_track_number;
                    let kind = match tr.track_type {
                        1 => MkvTrackKind::Video {
                            width: tr.width,
                            height: tr.height,
                            default_duration_ns: tr.default_duration_ns,
                            colour: Colour::default(),
                            bits_per_channel: 8,
                        },
                        2 => {
                            let bits = if is_selected {
                                new_bit_depth
                            } else {
                                tr.bit_depth
                            };
                            if bits > 0 {
                                audio_depths.push((tr.track_number, bits));
                            }
                            let out_rate = if is_selected && new_codec_id == "A_OPUS" {
                                48_000
                            } else {
                                tr.sample_rate
                            };
                            MkvTrackKind::Audio {
                                sample_rate: out_rate,
                                channels: tr.channels,
                            }
                        }
                        _ => MkvTrackKind::Subtitle,
                    };
                    let (codec_id, codec_private) = if is_selected {
                        (new_codec_id.clone(), new_private.clone())
                    } else {
                        (tr.codec_id.clone(), tr.codec_private.clone())
                    };
                    specs.push(MkvTrackSpec {
                        track_number: tr.track_number,
                        codec_id,
                        codec_private,
                        language: tr.language,
                        name: if looks_like_provenance(&tr.name) {
                            String::new()
                        } else {
                            tr.name.clone()
                        },
                        default_track: tr.track_number == 1 || is_selected,
                        kind,
                    });
                }
                let title = metadata
                    .title
                    .as_deref()
                    .filter(|t| !looks_like_provenance(t))
                    .unwrap_or("");
                let clean_tags: Vec<(String, String)> = metadata
                    .tags
                    .iter()
                    .filter(|(k, v)| !looks_like_provenance(k) && !looks_like_provenance(v))
                    .cloned()
                    .collect();
                let doc_type = if webm { "webm" } else { "matroska" };
                let mut writer = MkvWriter::create_with_options(
                    file,
                    title,
                    &specs,
                    &audio_depths,
                    &clean_tags,
                    &metadata.attachments,
                    doc_type,
                )?;
                let mut src_file = File::open(source).map_err(io)?;
                let other_blocks: Vec<&mkv::MkvBlockSpan> = index
                    .blocks
                    .iter()
                    .filter(|b| b.track_number != *selected_track_number)
                    .collect();
                let mut oi = 0usize;
                let mut ai = 0usize;
                let mut payload = Vec::new();
                while oi < other_blocks.len() || ai < new_packets.len() {
                    if (oi + ai) % 128 == 0 {
                        check()?;
                    }
                    let take_other = match (other_blocks.get(oi), new_packets.get(ai)) {
                        (Some(ob), Some((_, apts, _))) => ob.pts_ms <= *apts,
                        (Some(_), None) => true,
                        (None, Some(_)) => false,
                        (None, None) => break,
                    };
                    if take_other {
                        let ob = other_blocks[oi];
                        oi += 1;
                        mkv::read_mkv_block_span(&mut src_file, ob, &mut payload)?;
                        writer.write_block_with_duration(
                            ob.track_number,
                            ob.pts_ms,
                            ob.duration_ms,
                            ob.keyframe,
                            &payload,
                        )?;
                    } else {
                        let (bytes, pts, dur) = &new_packets[ai];
                        ai += 1;
                        writer.write_block_with_duration(
                            *selected_track_number,
                            *pts,
                            *dur,
                            true,
                            bytes,
                        )?;
                    }
                }
                let duration_ms = Some(index.duration_ms.max(
                    (self.audio_start
                        + (pcm.len() / self.channels) as f64 * 1000.0 / f64::from(self.rate))
                    .round() as u64,
                ));
                writer.finish_with_chapters(duration_ms, &metadata.chapters)?;
                check()?;
                let delivered = mkv::read_mkv_metadata(stage)?;
                if delivered.tracks.len() != index.tracks.len() {
                    return Err("Matroska track count changed".into());
                }
                let delivered_audio = delivered
                    .tracks
                    .iter()
                    .find(|t| t.track_number == *selected_track_number)
                    .ok_or("Replacement Matroska audio track missing")?;
                if delivered_audio.codec_id != new_codec_id {
                    return Err("Replacement Matroska audio codec mismatch".into());
                }
                Ok((new_codec_id, reported_depth.map(str::to_owned)))
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ContainerFamily {
    Avi,
    Iso,
    Mkv,
}

struct Staged(PathBuf);

impl Staged {
    fn publish(self, output: &Path, overwrite: bool, cancel: &AtomicBool) -> R<()> {
        if cancel.load(Ordering::Acquire) {
            return Err("Lip-sync correction cancelled".into());
        }
        if overwrite {
            fs::rename(&self.0, output).map_err(io)
        } else {
            fs::hard_link(&self.0, output).map_err(io)
        }
    }
}

impl Drop for Staged {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn destination(x: &Value, source: &Path, family: ContainerFamily) -> R<PathBuf> {
    let path = PathBuf::from(
        x["output"]
            .as_str()
            .filter(|v| !v.trim().is_empty())
            .ok_or("Correction needs an output movie")?,
    );
    let ext = path
        .extension()
        .and_then(|v| v.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let valid = match family {
        ContainerFamily::Avi => ext == "avi",
        ContainerFamily::Iso => matches!(ext.as_str(), "mp4" | "mov" | "m4v"),
        ContainerFamily::Mkv => matches!(ext.as_str(), "mkv" | "webm"),
    };
    if !valid {
        return Err("Choose an output container matching the source (MP4/MOV/M4V, MKV/WebM, or AVI)".into());
    }
    if let Ok(m) = fs::symlink_metadata(&path) {
        if !m.is_file() || source.canonicalize().map_err(io)? == path.canonicalize().map_err(io)? {
            return Err("Choose a regular destination distinct from the source".into());
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let src = fs::metadata(source).map_err(io)?;
            if m.ino() == src.ino() && m.dev() == src.dev() {
                return Err("Output aliases the source movie".into());
            }
        }
        if x["overwrite"] != true {
            return Err("Output exists. Choose another destination or enable overwrite".into());
        }
    }
    Ok(path)
}

pub(super) fn operation(x: &Value, cancel: &AtomicBool) -> R<Value> {
    let check = || {
        if cancel.load(Ordering::Acquire) {
            Err("Lip-sync correction cancelled".to_string())
        } else {
            Ok(())
        }
    };
    check()?;
    let opts = Options::parse(x)?;
    let source = Path::new(
        x["source"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .ok_or("Provide a source movie")?,
    );
    let movie = Movie::open(source, opts.track, &check)?;
    let analyze = x["mode"] == "analyze";
    let output = if analyze {
        None
    } else {
        Some(destination(x, source, movie.container_family())?)
    };
    let host = DiscLibraryStabilizerHost;
    let info = host.probe(source)?;
    let mut reader = host.open_reader(source)?;
    let bytes = (info.width as u64)
        .checked_mul(info.height as u64)
        .and_then(|v| v.checked_mul(24))
        .ok_or("Picture storage overflow")?;
    let _frames = BudgetLease::reserve("lip_sync:picture", bytes, false)?;
    let mut tracker = MouthTracker::new(info.width, info.height, opts.analysis_width, opts.region)?;
    let mut pictures = AccountedVec::new("lip_sync:presentation", false);
    let mut ticks = 0u128;
    let mut frames = 0usize;
    let time = |ticks: u128| movie.video_origin + 1000. * ticks as f64 / info.timescale as f64;
    let mkv_pts: Option<&[u64]> = match &movie.container {
        Container::Mkv { video_pts_ms, .. } => Some(video_pts_ms.as_slice()),
        _ => None,
    };
    // RFC 9559 Section 5.1.3.1: Matroska TimestampScale defaults to 1,000,000 ns (1 ms)
    // when a track does not declare DefaultDuration.
    let default_frame_ms = 1000. * info.default_duration as f64 / info.timescale.max(1) as f64;
    let fallback_frame_ms = if default_frame_ms > 0.0 {
        default_frame_ms
    } else {
        1.0
    };
    let mut last_end_ms = movie.video_origin;
    loop {
        check()?;
        let Some(rgb) = reader.next_frame()? else {
            break;
        };
        let (start, end) = if let Some(pts_list) = mkv_pts {
            if let Some(&pts) = pts_list.get(frames) {
                let s = pts as f64;
                let e = pts_list
                    .get(frames + 1)
                    .map(|&next| next as f64)
                    .filter(|&next| next > s)
                    .unwrap_or(s + fallback_frame_ms);
                (s, e)
            } else {
                let s = last_end_ms;
                (s, s + fallback_frame_ms)
            }
        } else {
            let start = time(ticks).max(movie.video_start);
            ticks += info
                .sample_durations
                .get(frames)
                .copied()
                .unwrap_or(info.default_duration) as u128;
            let end = time(ticks).min(movie.video_end.unwrap_or(f64::INFINITY));
            (start, end)
        };
        if end > start {
            pictures.push(tracker.measure(&rgb, start, end)?)?;
            last_end_ms = end;
        }
        frames += 1;
    }
    if frames == 0
        || pictures.is_empty()
        || reader.picture_count_hint().is_some_and(|n| n != frames)
    {
        return Err("Video has no complete presentation timeline".into());
    }
    drop(reader);
    let region = tracker.region();
    drop(tracker);
    drop(_frames);
    let audio = movie.audio();
    if audio.samples.iter().any(|v| !v.is_finite()) {
        return Err("Non-finite sample in soundtrack".into());
    }
    let duration_ms = last_end_ms - movie.video_origin;

    if !opts.segments.is_empty() {
        let mut segment_reports = Vec::with_capacity(opts.segments.len());
        let mut plans = Vec::with_capacity(opts.segments.len());
        let mut all_observations = Vec::new();
        let mut first_workers: Option<usize> = None;
        let mut first_offset: Option<f64> = None;
        let mut first_constant: Option<f64> = None;
        let mut first_drift: Option<f64> = None;
        let mut first_confidence: Option<f64> = None;
        let mut first_note: Option<String> = None;

        for (seg_idx, seg) in opts.segments.iter().enumerate() {
            check()?;
            let is_last = seg_idx + 1 == opts.segments.len();
            let seg_pics: Vec<_> = pictures
                .as_slice()
                .iter()
                .copied()
                .filter(|p| {
                    let mid = (p.start_ms + p.end_ms) / 2.0;
                    mid >= seg.start_ms && if is_last { mid <= seg.end_ms } else { mid < seg.end_ms }
                })
                .collect();
            let manual_for_seg = if seg.offset_ms.is_some() || opts.manual.is_some() {
                Some(Lag {
                    offset_ms: seg
                        .offset_ms
                        .or_else(|| opts.manual.map(|m| m.offset_ms))
                        .unwrap_or(0.0),
                    drift_ppm: seg
                        .drift_ppm
                        .or_else(|| opts.manual.map(|m| m.drift_ppm))
                        .unwrap_or(0.0),
                })
            } else {
                None
            };
            let measurement = if seg_pics.is_empty() {
                lip_sync::Measurement::Inconclusive(format!(
                    "Segment {:.0}-{:.0} ms has no displayed pictures",
                    seg.start_ms, seg.end_ms
                ))
            } else {
                lip_sync::measure(&seg_pics, audio, opts.analysis, cancel)?
            };
            let (measured, note) = match measurement {
                lip_sync::Measurement::Match(e) => (Some(e), None),
                lip_sync::Measurement::Inconclusive(reason)
                    if manual_for_seg.is_some() && !analyze =>
                {
                    (None, Some(reason))
                }
                lip_sync::Measurement::Inconclusive(reason) => {
                    return Err(format!(
                        "Segment {:.0}-{:.0} ms: {reason}",
                        seg.start_ms, seg.end_ms
                    ));
                }
            };
            let seg_measured_offset = measured.as_ref().map(|e| e.lag.at(seg.start_ms));
            let seg_measured_drift = measured.as_ref().map(|e| e.lag.drift_ppm);
            let seg_constant = measured.as_ref().map(|e| e.constant_ms);
            let seg_confidence = measured.as_ref().map(|e| e.confidence);
            if first_workers.is_none() {
                first_workers = measured.as_ref().map(|e| e.workers);
            }
            if first_offset.is_none() {
                first_offset = seg_measured_offset;
                first_constant = seg_constant;
                first_drift = seg_measured_drift;
                first_confidence = seg_confidence;
            }
            if first_note.is_none() {
                first_note = note.clone();
            }
            if let Some(e) = &measured {
                for p in &e.observations {
                    all_observations.push(json!({
                        "time_ms": p.time_ms,
                        "lag_ms": p.lag_ms,
                        "confidence": p.confidence
                    }));
                }
            }
            let mut seg_entry = json!({
                "start_ms": seg.start_ms,
                "end_ms": seg.end_ms,
                "offset_ms": seg_measured_offset,
                "constant_ms": seg_constant,
                "drift_ppm": seg_measured_drift,
                "confidence": seg_confidence,
                "analysis_note": note,
            });
            if output.is_some() {
                let mut lag = match manual_for_seg {
                    Some(l) => l,
                    None => {
                        let e = measured.as_ref().ok_or("Missing segment timing estimate")?;
                        if x["mode"] == "constant" {
                            Lag {
                                offset_ms: e.constant_ms,
                                drift_ppm: 0.0,
                            }
                        } else {
                            Lag {
                                offset_ms: e.lag.at(seg.start_ms),
                                drift_ppm: e.lag.drift_ppm,
                            }
                        }
                    }
                };
                if x["mode"] == "constant" {
                    lag.drift_ppm = 0.0;
                }
                let plan = SegmentPlan {
                    start_ms: seg.start_ms,
                    end_ms: seg.end_ms,
                    lag,
                }
                .correction(opts.target);
                seg_entry["applied_offset_ms"] = json!(plan.lag.offset_ms);
                seg_entry["applied_drift_ppm"] = json!(plan.lag.drift_ppm);
                plans.push(plan);
            }
            segment_reports.push(seg_entry);
        }

        let mut report = json!({
            "source": source,
            "mode": x["mode"],
            "offset_mode": x["offset_mode"],
            "target_ms": opts.target,
            "offset_ms": first_offset,
            "constant_ms": first_constant,
            "drift_ppm": first_drift,
            "confidence": first_confidence,
            "observations": all_observations,
            "segments": segment_reports,
            "analysis_note": first_note,
            "audio_track": opts.track,
            "source_audio_codec": movie.source_audio_codec,
            "source_audio_bit_depth": movie.source_audio_bit_depth,
            "sample_rate": audio.rate,
            "channels": audio.channels,
            "audio_frames": audio.samples.len() / audio.channels,
            "frames": frames,
            "analyzed_frames": pictures.len(),
            "width": info.width,
            "height": info.height,
            "duration_ms": duration_ms,
            "workers": first_workers,
            "requested_workers": opts.analysis.workers,
            "mouth": {"x": region.x, "y": region.y, "width": region.width, "height": region.height}
        });
        if let Some(output) = output {
            let corrected =
                lip_sync::correct_segments(audio, &plans, opts.grain, opts.search, opts.fade, cancel)?;
            check()?;
            let (path, file) = mp4::open_unique_scratch_file(&output, "movie")?;
            let stage = Staged(path);
            let (codec, depth) = movie.write(
                source,
                &output,
                file,
                &stage.0,
                &corrected,
                opts.audio_output,
                &check,
            )?;
            report["output"] = json!(output);
            report["audio_codec"] = json!(codec);
            report["audio_bit_depth"] = json!(depth);
            if let Some(first) = plans.first() {
                report["applied_offset_ms"] = json!(first.lag.offset_ms);
                report["applied_drift_ppm"] = json!(first.lag.drift_ppm);
            }
            stage.publish(&output, x["overwrite"] == true, cancel)?;
        }
        return Ok(report);
    }

    let measurement = lip_sync::measure(pictures.as_slice(), audio, opts.analysis, cancel)?;
    let (measured, note) = match measurement {
        lip_sync::Measurement::Match(e) => (Some(e), None),
        lip_sync::Measurement::Inconclusive(reason) if opts.manual.is_some() && !analyze => {
            (None, Some(reason))
        }
        lip_sync::Measurement::Inconclusive(reason) => return Err(reason),
    };
    check()?;
    let detected = measured.as_ref();
    let observations: Vec<_> = detected
        .into_iter()
        .flat_map(|e| e.observations.iter())
        .map(|p| json!({"time_ms":p.time_ms,"lag_ms":p.lag_ms,"confidence":p.confidence}))
        .collect();
    let mut report = json!({
        "source":source,"mode":x["mode"],"offset_mode":x["offset_mode"],"target_ms":opts.target,
        "offset_ms":detected.map(|e|e.lag.offset_ms),"constant_ms":detected.map(|e|e.constant_ms),
        "drift_ppm":detected.map(|e|e.lag.drift_ppm),"confidence":detected.map(|e|e.confidence),
        "observations":observations,"segments":[],"analysis_note":note,"audio_track":opts.track,
        "source_audio_codec":movie.source_audio_codec,"source_audio_bit_depth":movie.source_audio_bit_depth,
        "sample_rate":audio.rate,"channels":audio.channels,"audio_frames":audio.samples.len()/audio.channels,
        "frames":frames,"analyzed_frames":pictures.len(),"width":info.width,"height":info.height,
        "duration_ms":duration_ms,"workers":detected.map(|e|e.workers),"requested_workers":opts.analysis.workers,
        "mouth":{"x":region.x,"y":region.y,"width":region.width,"height":region.height}
    });
    if let Some(output) = output {
        let mut lag = match opts.manual {
            Some(lag) => lag,
            None => {
                let estimate = detected.ok_or("Missing timing estimate")?;
                if x["mode"] == "constant" {
                    Lag {
                        offset_ms: estimate.constant_ms,
                        drift_ppm: 0.,
                    }
                } else {
                    estimate.lag
                }
            }
        };
        if x["mode"] == "constant" {
            lag.drift_ppm = 0.;
        }
        let lag = lag.correction(opts.target);
        let corrected = lip_sync::correct(audio, lag, opts.grain, opts.search, cancel)?;
        check()?;
        let (path, file) = mp4::open_unique_scratch_file(&output, "movie")?;
        let stage = Staged(path);
        let (codec, depth) = movie.write(
            source,
            &output,
            file,
            &stage.0,
            &corrected,
            opts.audio_output,
            &check,
        )?;
        report["output"] = json!(output);
        report["audio_codec"] = json!(codec);
        report["audio_bit_depth"] = json!(depth);
        report["applied_offset_ms"] = json!(lag.offset_ms);
        report["applied_drift_ppm"] = json!(lag.drift_ppm);
        // No fallible post-publication work. A failed, conflicting or
        // cancelled render drops only the exclusively created sibling.
        stage.publish(&output, x["overwrite"] == true, cancel)?;
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        audio_mastering::Soundtrack,
        legacy_footage::{write_avi, AviVideoCodec},
    };

    #[test]
    fn lip_sync_avi_keeps_unselected_track_and_pcm_precision() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("speech-avi");
        let source = data.path.join("speech.avi");
        let output = data.path.join("timed.avi");
        let pcm: Vec<_> = (0..16000)
            .map(|i| ((i % 207) - 103) as f32 / 8_388_608.)
            .collect();
        let voice = Soundtrack::new(16000, 1, pcm.clone());
        let ambient = Soundtrack::new(16000, 1, vec![-0.25; 16000]);
        write_avi(
            &source,
            32,
            24,
            (25, 1),
            AviVideoCodec::Rgb24,
            &vec![vec![172; 32 * 24 * 3]; 25],
            &[(&ambient, 16), (&voice, 24)],
        )
        .unwrap();
        let mut fields: Value = serde_json::from_str(LIP_SYNC_DEFAULTS).unwrap();
        fields["source"] = json!(source);
        fields["output"] = json!(output);
        fields["audio_track"] = json!(1);
        fields["offset_mode"] = json!("manual");
        fields["offset_ms"] = json!(25);
        let report = operation(&fields, &AtomicBool::new(false)).unwrap();
        assert_eq!(report["frames"], 25);
        assert_eq!(report["audio_codec"], "pcm");
        assert_eq!(report["audio_bit_depth"], "24");
        let read = |path: &Path, index| {
            let mut f = File::open(path).unwrap();
            AudioLayout::open(&mut f, index)
                .unwrap()
                .decode(&mut f, &|| Ok(()))
                .unwrap()
        };
        assert_eq!(read(&source, 0), read(&output, 0));
        let corrected = read(&output, 1);
        assert!(corrected[..15600]
            .iter()
            .zip(&pcm[400..])
            .all(|(&a, &b)| a == b as f64));
        assert!(corrected[15600..].iter().all(|&x| x == 0.));
        assert_eq!(
            fs::metadata(&source).unwrap().len(),
            fs::metadata(&output).unwrap().len()
        );
    }

    #[test]
    fn lip_sync_multi_segment_opendml_avi_is_supported_end_to_end() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("speech-avi-avix");
        let base_avi = data.path.join("base.avi");
        let source = data.path.join("opendml.avi");
        let output = data.path.join("timed-opendml.avi");
        let pcm1: Vec<f32> = (0..8000).map(|i| ((i % 97) - 48) as f32 / 32768.0).collect();
        let pcm2: Vec<f32> = (0..8000).map(|i| ((i % 131) - 65) as f32 / 32768.0).collect();
        let voice1 = Soundtrack::new(16000, 1, pcm1.clone());
        let frame_rgb = vec![160u8; 32 * 24 * 3];
        write_avi(
            &base_avi,
            32,
            24,
            (25, 1),
            AviVideoCodec::Rgb24,
            &vec![frame_rgb.clone(); 12],
            &[(&voice1, 16)],
        )
        .unwrap();

        // Append a real OpenDML RIFF AVIX segment carrying additional video & audio chunks.
        let mut raw = fs::read(&base_avi).unwrap();
        if raw.len() % 2 == 1 {
            raw.push(0);
        }
        let mut movi_body = Vec::new();
        // 13 more BGR24 video frames (32*24*3 = 2304 bytes each, 00db)
        let frame_bgr = vec![160u8; 32 * 24 * 3];
        for _ in 0..13 {
            movi_body.extend_from_slice(b"00db");
            movi_body.extend_from_slice(&(frame_bgr.len() as u32).to_le_bytes());
            movi_body.extend_from_slice(&frame_bgr);
        }
        // 8000 more 16-bit PCM audio samples (01wb)
        let mut audio_bytes = Vec::with_capacity(pcm2.len() * 2);
        for &s in &pcm2 {
            let v = ((s * 32768.0).round() as i32).clamp(-32768, 32767) as i16;
            audio_bytes.extend_from_slice(&v.to_le_bytes());
        }
        movi_body.extend_from_slice(b"01wb");
        movi_body.extend_from_slice(&(audio_bytes.len() as u32).to_le_bytes());
        movi_body.extend_from_slice(&audio_bytes);

        let list_len = (4 + movi_body.len()) as u32;
        let avix_len = 4 + 8 + list_len;
        raw.extend_from_slice(b"RIFF");
        raw.extend_from_slice(&avix_len.to_le_bytes());
        raw.extend_from_slice(b"AVIX");
        raw.extend_from_slice(b"LIST");
        raw.extend_from_slice(&list_len.to_le_bytes());
        raw.extend_from_slice(b"movi");
        raw.extend_from_slice(&movi_body);
        fs::write(&source, &raw).unwrap();

        let mut fields: Value = serde_json::from_str(LIP_SYNC_DEFAULTS).unwrap();
        fields["source"] = json!(source);
        fields["output"] = json!(output);
        fields["offset_mode"] = json!("manual");
        fields["offset_ms"] = json!(50);
        let report = operation(&fields, &AtomicBool::new(false)).unwrap();
        assert_eq!(report["frames"], 25);
        assert_eq!(report["audio_frames"], 16000);
        assert_eq!(report["audio_codec"], "pcm");
        assert_eq!(report["audio_bit_depth"], "16");

        let mut f = File::open(&output).unwrap();
        let corrected = AudioLayout::open(&mut f, 0)
            .unwrap()
            .decode(&mut f, &|| Ok(()))
            .unwrap();
        let mut combined = pcm1;
        combined.extend_from_slice(&pcm2);
        assert_eq!(corrected.len(), 16000);
        // 50 ms at 16 kHz = 800 samples shifted left across both RIFF AVI and RIFF AVIX segments.
        assert!(corrected[..15200]
            .iter()
            .zip(&combined[800..])
            .all(|(&a, &b)| (a - b as f64).abs() < 1e-9));
        assert!(corrected[15200..].iter().all(|&x| x == 0.0));
        assert_eq!(
            fs::metadata(&source).unwrap().len(),
            fs::metadata(&output).unwrap().len()
        );
    }

    #[test]
    fn lip_sync_staged_file_is_discarded_on_cancel_or_publication_conflict() {
        use std::io::Write;
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("speech-publication");
        let output = data.path.join("playback.mov");
        for cancel in [true, false] {
            let (path, mut file) = mp4::open_unique_scratch_file(&output, "movie").unwrap();
            let staged = Staged(path.clone());
            file.write_all(b"replacement").unwrap();
            drop(file);
            fs::write(&output, b"existing").unwrap();
            let flag = AtomicBool::new(cancel);
            let error = staged.publish(&output, cancel, &flag).unwrap_err();
            assert_eq!(error.contains("cancelled"), cancel);
            assert!(!path.exists());
            assert_eq!(fs::read(&output).unwrap(), b"existing");
        }
    }
}
