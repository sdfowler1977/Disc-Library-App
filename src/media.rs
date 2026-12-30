//! Media Foundation orchestration over thin safe COM wrappers in disc-os-ffi.
use disc_os_ffi::media_mf::*;
pub use disc_os_ffi::media_mf::Info;
use std::path::Path;
type R<T> = Result<T, String>;

fn uses_in_house_mpeg_ps(src: &Path) -> bool {
    matches!(
        crate::media_pipeline::source::detect(src),
        Ok(
            crate::media_pipeline::source::SourceKind::ProgramStream
                | crate::media_pipeline::source::SourceKind::Mpeg2Elementary
        )
    )
}

fn info_from_pipeline(info: crate::media_pipeline::source::Info) -> Info {
    Info {
        size: info.size,
        par: info.par,
        fps: info.fps,
        ticks: info.ticks,
        video: info.video,
        audio: info.audio,
    }
}

/// Probe a media source. DVD VOB / MPEG-2 program streams and bare MPEG-2
/// elementary streams are probed through the in-house Rust demuxer rather
/// than Windows Media Foundation (which rejects VOB containers with C00D36E5).
pub fn probe(src: &Path) -> R<Info> {
    if uses_in_house_mpeg_ps(src) {
        return crate::media_pipeline::probe(src).map(info_from_pipeline);
    }
    disc_os_ffi::media_mf::probe(src)
}

use crate::hw_encoder_tuning::{
    self, CodecAdjustment, CodecProfile, CodecSupport, EncodeReceipt, NegotiatedCodec,
    RateControlMode,
};

/// The rate control modes the platform's encoders offer.
const MODES: [RateControlMode; 3] = [
    RateControlMode::ConstantBitrate,
    RateControlMode::VariableBitrate,
    RateControlMode::ConstantQuality,
];

/// The encoder families the machine offers, in the order the product prefers
/// them.
///
/// The high efficiency codec comes first, then the newest codec, then the
/// baseline codec every machine has. The software path is always at the end
/// of the list, so there is always somewhere for the negotiation to land.
pub fn encoder_families() -> Vec<CodecSupport> {
    let mut support: Vec<CodecSupport> = disc_os_ffi::media_mf::encoder_families()
        .into_iter()
        .map(|family| CodecSupport {
            codec: match family.codec {
                VideoCodec::H264 => hw_encoder_tuning::VideoCodec::H264,
                VideoCodec::Hevc => hw_encoder_tuning::VideoCodec::Hevc,
                VideoCodec::Av1 => hw_encoder_tuning::VideoCodec::Av1,
            },
            max_bit_depth: family.pixel_format.bits(),
            rate_control_modes: &MODES,
            max_lookahead_frames: 0,
            hardware: family.hardware,
        })
        .collect();
    support.push(CodecSupport::baseline());
    support
}

/// The codec and the picture format the machine's encoder will use.
///
/// The high efficiency codec at ten bits is asked for first. The negotiation
/// falls back through the machine's own list, records every change it makes
/// and always lands somewhere.
pub fn negotiate(request: &CodecProfile, families: &[CodecSupport]) -> NegotiatedCodec {
    hw_encoder_tuning::negotiate_codec(request, families)
}

/// The four character code the platform writes for a codec.
fn fourcc(codec: hw_encoder_tuning::VideoCodec) -> u32 {
    match codec {
        hw_encoder_tuning::VideoCodec::H264 => u32::from_le_bytes(*b"H264"),
        hw_encoder_tuning::VideoCodec::Hevc => u32::from_le_bytes(*b"H265"),
        hw_encoder_tuning::VideoCodec::Av1 => u32::from_le_bytes(*b"AV01"),
        other => {
            let b = other.sample_entry().as_bytes();
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        }
    }
}

/// The codec a finished file really holds.
fn codec_of(code: u32) -> Option<hw_encoder_tuning::VideoCodec> {
    [
        hw_encoder_tuning::VideoCodec::H264,
        hw_encoder_tuning::VideoCodec::Hevc,
        hw_encoder_tuning::VideoCodec::Av1,
    ]
    .into_iter()
    .find(|codec| fourcc(*codec) == code)
}

/// The platform's codec for a negotiated codec.
pub fn platform_codec(codec: hw_encoder_tuning::VideoCodec) -> VideoCodec {
    match codec {
        hw_encoder_tuning::VideoCodec::H264 => VideoCodec::H264,
        hw_encoder_tuning::VideoCodec::Hevc => VideoCodec::Hevc,
        hw_encoder_tuning::VideoCodec::Av1 => VideoCodec::Av1,
        _ => VideoCodec::H264,
    }
}

/// The platform's picture format for a negotiated depth.
pub fn platform_format(pixel_format: hw_encoder_tuning::PixelFormat) -> PixelFormat {
    match pixel_format {
        hw_encoder_tuning::PixelFormat::P010 => PixelFormat::P010,
        hw_encoder_tuning::PixelFormat::Nv12 => PixelFormat::Nv12,
    }
}

/// The negotiated format the platform's picture format stands for.
pub fn tuned_format(format: PixelFormat) -> hw_encoder_tuning::PixelFormat {
    match format {
        PixelFormat::P010 => hw_encoder_tuning::PixelFormat::P010,
        PixelFormat::Nv12 => hw_encoder_tuning::PixelFormat::Nv12,
    }
}

/// The platform's rate control mode for a negotiated mode.
fn platform_mode(mode: RateControlMode) -> RateControl {
    match mode {
        RateControlMode::ConstantBitrate => RateControl::ConstantBitrate,
        RateControlMode::VariableBitrate
        | RateControlMode::VariableBitrateTwoPass
        | RateControlMode::ConstantRateFactor
        | RateControlMode::ConstantQuality
        | RateControlMode::ConstantQuantizer => RateControl::VariableBitrate,
    }
}

fn geometry(i: &Info, height: u32) -> R<((u32, u32), (u32, u32), (u32, u32))> {
    let (w, h) = i.size;
    if w < 16 || h < 16 || w > 8192 || h > 4320 {
        return Err("Unsupported picture size".into());
    }
    let par = if i.par.0 == 0 || i.par.1 == 0 {
        (1, 1)
    } else {
        i.par
    };
    let mut fps = i.fps;
    if fps.1 == 0 || fps.0 as f64 / fps.1 as f64 > 120.0 || fps.0 == 0 {
        return Err("Invalid frame rate".into());
    }
    if fps.0 > 1000000 {
        fps = (
            (fps.0 as f64 / fps.1 as f64 * 10000.0).round() as u32,
            10000,
        )
    }
    if height == 0 {
        return Ok((i.size, par, fps));
    }
    let aspect = w as f64 * par.0 as f64 / h as f64 / par.1 as f64;
    if !(0.25..=4.0).contains(&aspect) {
        return Err("Invalid aspect ratio".into());
    }
    let even = |x: f64| (x * 0.5).round() as u32 * 2;
    let oh = (height as f64).min(height as f64 * 16.0 / 9.0 / aspect);
    Ok(((even(oh * aspect), even(oh)), (1, 1), fps))
}
pub fn encode(
    src: &Path,
    out: &Path,
    height: u32,
    hw: bool,
    detail: bool,
    quality: crate::quality::Quality,
    mut progress: impl FnMut(f32) -> R<()>,
) -> R<String> {
    if uses_in_house_mpeg_ps(src) {
        let info = probe(src)?;
        let (_, h) = target(&info, height)?;
        let bitrate = quality.kbps(h, false);
        let summary = crate::quality::encode(
            src,
            out,
            &info,
            height,
            quality,
            detail,
            &mut progress,
        )?;
        let receipt = EncodeReceipt {
            platform: hw_encoder_tuning::EncoderPlatform::host(),
            codec: hw_encoder_tuning::VideoCodec::H264,
            pixel_format: hw_encoder_tuning::PixelFormat::Nv12,
            bit_depth: 8,
            hardware: false,
            bitrate_kbps: bitrate,
            rate_control: RateControlMode::VariableBitrate,
            lookahead_frames: 0,
            adjustments: vec![CodecAdjustment::SoftwarePath],
        };
        return Ok(format!("{summary}  ·  {}", receipt.summary()));
    }
    let _s = Session::new()?;
    let r = C::reader(src)?;
    let i = r.info()?;
    let (size, par, fps) = geometry(&i, height)?;
    r.decode()?;
    let plan = crate::hw_encoder_tuning::plan(crate::hw_encoder_tuning::PlanRequest {
        platform: crate::hw_encoder_tuning::EncoderPlatform::host(),
        format: crate::hw_encoder_tuning::PictureFormat::from_rational(size.0, size.1, fps.0, fps.1),
        step: crate::hw_encoder_tuning::RateStep::from_index(quality.rate_id).unwrap_or_default(),
        hardware_preferred: hw,
        software_bitrate_kbps: quality.kbps(size.1, false),
        capabilities: &crate::hw_encoder_tuning::HardwareCapabilities::for_platform(
            crate::hw_encoder_tuning::EncoderPlatform::host(),
        ),
    });
    let bitrate = plan.bitrate_for(hw);
    // The codec and the picture depth the machine's encoder will use. The
    // high efficiency codec at ten bits is asked for first; the negotiation
    // falls back through the machine's own list and records every change.
    let request = CodecProfile {
        codec: hw_encoder_tuning::VideoCodec::Hevc,
        bit_depth: 10,
        rate_control: plan.profile().rate.mode,
        lookahead_frames: 0,
        hardware: hw,
    };
    let negotiated = negotiate(&request, &encoder_families());
    let mut adjustments = negotiated.adjustments.clone();
    // The picture the decoder hands over. A source that cannot be decoded at
    // the negotiated depth is fed at eight bits instead, and the change is
    // recorded rather than hidden. The encoder is fed the picture the
    // decoder really produces, so the two never disagree about the depth.
    let mut format = platform_format(negotiated.pixel_format);
    match C::video_input_type(format, size, par, fps) {
        Ok(t) => {
            if let Err(_) = r.set(V, &t) {
                adjustments.push(CodecAdjustment::BitDepth {
                    asked: negotiated.bit_depth,
                    allowed: 8,
                });
                format = PixelFormat::Nv12;
                let t = C::video_input_type(PixelFormat::Nv12, size, par, fps)?;
                r.set(V, &t)?;
            }
        }
        Err(e) => return Err(e),
    }
    let w = C::writer(out, hw)?;
    let t = C::video_output_type(platform_codec(negotiated.codec))?;
    t.geometry(size, par, fps)?;
    t.u(g(0xad76a80b2d5c4e0bb37564e520137036), 100)?;
    apply_encoder_settings(
        &t,
        &VideoEncoderSettings {
            codec: platform_codec(negotiated.codec),
            pixel_format: format,
            bit_depth: format.bits(),
            bitrate_bps: bitrate * 1000,
            rate_control: platform_mode(negotiated.rate_control),
            keyframe_distance: plan.profile().gop.keyframe_interval_frames,
        },
    )?;
    let v = w.stream(&t, &r.current(V)?)?;
    let t = C::ty(AUD, kind(0x1610))?;
    t.u(CHANNELS, 2)?;
    t.u(HZ, 48000)?;
    t.u(BITS, 16)?;
    t.u(BYTES, 24000)?;
    let a = w.stream(&t, &r.current(A)?)?;
    w.begin_writing()?;
    let mut model = crate::detail::Filter::default();
    let mut done = [false; 2];
    let mut first = [None; 2];
    let mut last = [0i64; 2];
    let mut count = [0u64; 2];
    let mut zero = None;
    while !done[0] || !done[1] {
        let n = if done[0] || (!done[1] && last[1] < last[0]) {
            1
        } else {
            0
        };
        let (sample, ts, flags) = r.read([V, A][n])?;
        if flags & 2 != 0 {
            done[n] = true;
        }
        if sample.is_null() {
            if !done[n] && flags & 256 != 0 {
                last[n] = ts;
            }
            continue;
        }
        if flags & 32 != 0 && n == 0 && r.current(V)?.ratio(SIZE) != size {
            return Err("Frame size changed during encoding".into());
        }
        first[n].get_or_insert(ts);
        let start = *zero.get_or_insert(ts);
        let adj = (ts - start).max(0);
        if count[n] > 0 && ts < last[n] - 1_000_000 {
            return Err("Disc timestamps reset. Review title boundaries.".into());
        }
        last[n] = ts;
        count[n] += 1;
        if detail && n == 0 {
            // The cleanup filter works on eight bit samples. A picture that
            // came out of the decoder at ten bits is narrowed for the
            // filter and widened again afterwards, so the picture the
            // encoder is fed is the one the filter worked on and it keeps
            // the depth it was decoded at.
            sample.pixels(|p| {
                if format == PixelFormat::P010 {
                    let words: Vec<u16> = p
                        .chunks_exact(2)
                        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
                        .collect();
                    let mut eight = hw_encoder_tuning::narrow_picture(&words, size.0, size.1)
                        .ok_or("The decoded picture is too short for the frame")?;
                    model.process(&mut eight, size.0 as usize, size.1 as usize)?;
                    let widened = hw_encoder_tuning::widen_picture(&eight, size.0, size.1)
                        .ok_or("The cleaned picture is too short for the frame")?;
                    for (slot, word) in p.chunks_exact_mut(2).zip(widened) {
                        slot.copy_from_slice(&word.to_le_bytes());
                    }
                    Ok(())
                } else {
                    model.process(p, size.0 as usize, size.1 as usize)
                }
            })?;
        }
        sample.set_sample_time(adj)?;
        w.write_sample([v, a][n], &sample)?;
        if n == 0 && count[n] % 8 == 1 {
            progress((adj as f32 / i.ticks.max(1) as f32).min(0.999))?
        }
    }
    w.finalize()?;
    drop(w);
    if count.contains(&0) || (last[0] - last[1]).abs() > 25_000_000 {
        return Err(format!("Incomplete audio or video {count:?}"));
    }
    let d = (last[0] - first[0].unwrap_or(0)) as f64 / 1e7;
    if i.ticks as f64 / 1e7 > d * 1.03 + 2.0 {
        return Err(format!("Short read. Only {d:.1} seconds decoded"));
    }
    let check = C::reader(out)?;
    let result = check.info()?;
    check.decode()?;
    // The file must really hold the codec that was negotiated. A file that
    // holds another codec is refused rather than passed off.
    let actual = codec_of(result.video);
    if result.size != size
        || result.audio != 0x1610
        || actual != Some(negotiated.codec)
        || (result.ticks as f64 / 1e7 - d).abs() > 2.0
    {
        return Err(format!("MP4 verification failed {result:?}"));
    }
    let receipt = EncodeReceipt {
        platform: hw_encoder_tuning::EncoderPlatform::host(),
        codec: negotiated.codec,
        // The receipt names the codec and the picture format the file really
        // holds, so a record of the job never claims a picture was made in a
        // way it was not.
        pixel_format: tuned_format(format),
        bit_depth: format.bits(),
        hardware: negotiated.hardware,
        bitrate_kbps: bitrate,
        rate_control: negotiated.rate_control,
        lookahead_frames: negotiated.lookahead_frames,
        adjustments,
    };
    Ok(format!(
        "{} × {}   ·   {:.1} s   ·   {} / {}   ·   {} Mbps target",
        size.0,
        size.1,
        result.ticks as f64 / 1e7,
        receipt.codec.label(),
        receipt.pixel_format.label(),
        bitrate as f32 / 1000.
    ))
}

pub fn preview(src: &Path, start_ms: u64, mut frame: impl FnMut(Vec<u32>, (u32, u32), i64) -> bool) -> R<()> {
    if uses_in_house_mpeg_ps(src) {
        return crate::media_pipeline::preview_stream_from(src, start_ms, &mut frame);
    }
    let _s = Session::new()?;
    let r = C::reader(src)?;
    let i = r.info()?;
    r.select(ALL, false)?;
    r.select(V, true)?;
    let ((w, h), par, fps) = geometry(&i, 360)?;
    let t = C::ty(VID, NV)?;
    t.geometry((w, h), par, fps)?;
    r.set(V, &t)?;
    let (w, h) = (w as usize, h as usize);
    let mut first = None;
    loop {
        let (sample, ts, f) = r.read(V)?;
        if f & 2 != 0 {
            break;
        }
        if sample.is_null() {
            continue;
        }
        let start = *first.get_or_insert(ts);
        let ms = (ts - start) / 10000;
        if ms < start_ms as i64 {
            continue;
        }
        let mut buf = vec![0u32; 640 * 360];
        sample.pixels(|p| {
            if p.len() < w * h * 3 / 2 {
                return Err("Preview format unavailable".into());
            }
            for y in 0..h {
                for x in 0..w {
                    let c = p[y * w + x] as i32 - 16;
                    let uv = w * h + y / 2 * w + (x & !1);
                    let u = p[uv] as i32 - 128;
                    let v = p[uv + 1] as i32 - 128;
                    let k = |f: i32| ((298 * c + f + 128) >> 8).clamp(0, 255) as u32;
                    buf[(y + (360 - h) / 2) * 640 + x + (640 - w) / 2] =
                        (k(409 * v) << 16) | (k(-100 * u - 208 * v) << 8) | k(516 * u);
                }
            }
            Ok(())
        })?;
        if !frame(buf, (640, 360), ms) {
            break;
        }
    }
    Ok(())
}
pub fn target(i: &Info, h: u32) -> R<(u32, u32)> {
    Ok(geometry(i, h)?.0)
}

/// Decoded preview audio: PCM sample count, peak level and recent level in dBFS (x10).
#[derive(Default)]
pub struct PreviewAudio {
    pub samples: std::sync::atomic::AtomicU64,
    pub peak: std::sync::atomic::AtomicU32,
    pub recent_peak: std::sync::atomic::AtomicU32,
    pub done: std::sync::atomic::AtomicBool,
}
impl PreviewAudio {
    pub fn db(level: u32) -> f32 {
        if level == 0 { -96.0 } else { 20.0 * (level as f32 / 32768.0).log10() }
    }
}

fn record_preview_stats(
    count: u64,
    channels: usize,
    peak: u32,
    hz: u64,
    start: std::time::Instant,
    decoded: &mut u64,
    stats: &std::sync::Arc<PreviewAudio>,
) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    if count == 0 {
        return false;
    }
    let channels = channels.max(1);
    *decoded += count;
    stats.samples.fetch_add(count * channels as u64, Relaxed);
    stats.peak.fetch_max(peak, Relaxed);
    stats.recent_peak.store(peak, Relaxed);
    let media_ms = *decoded * 1000 / hz.max(1);
    if media_ms > 30000 {
        return true;
    }
    let elapsed = start.elapsed().as_millis() as u64;
    if media_ms > elapsed {
        std::thread::sleep(std::time::Duration::from_millis(media_ms - elapsed));
    }
    false
}

fn record_preview_f32(
    samples: &[f32],
    channels: usize,
    hz: u64,
    start: std::time::Instant,
    decoded: &mut u64,
    stats: &std::sync::Arc<PreviewAudio>,
) -> bool {
    let channels = channels.max(1);
    let count = (samples.len() / channels) as u64;
    if count == 0 {
        return false;
    }
    let mut peak = 0u32;
    for &s in samples {
        let q = (s * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
        peak = peak.max(q.unsigned_abs() as u32);
    }
    record_preview_stats(count, channels, peak, hz, start, decoded, stats)
}

fn preview_mpeg_ps_audio(src: &Path, stats: &std::sync::Arc<PreviewAudio>) -> R<()> {
    use crate::media_pipeline::{
        ac3::Ac3StreamDecoder,
        mp2::{self, Mp2Decoder},
        ps::{EsKind, PsDemuxer},
        source::{self, SourceKind},
    };
    use std::sync::atomic::Ordering::Relaxed;

    match source::detect(src)? {
        SourceKind::ProgramStream => {}
        SourceKind::Mpeg2Elementary => return Err("The source has no audio track".into()),
        _ => return Err("Unsupported program stream source".into()),
    }

    let mut demuxer = PsDemuxer::open(src)?;
    let mut ac3_dec = Ac3StreamDecoder::new();
    let mut mp2_dec = Mp2Decoder::new();
    let mut mp2_pending: Vec<u8> = Vec::new();
    let mut lpcm_pending: Vec<u8> = Vec::new();
    let mut lpcm_format: Option<(usize, u64)> = None;
    let mut pcm_f32: Vec<f32> = Vec::new();
    let start = std::time::Instant::now();
    let mut decoded = 0u64;
    let mut saw_audio = false;
    let mut saw_ac3 = false;
    let mut reached_limit = false;

    while let Some(chunk) = demuxer.next_chunk()? {
        if chunk.kind != EsKind::Audio {
            continue;
        }
        saw_audio = true;
        if matches!(chunk.substream_id, Some(0x80..=0x87)) {
            saw_ac3 = true;
            pcm_f32.clear();
            ac3_dec.decode_chunk(&chunk.data, &mut pcm_f32)?;
            if !pcm_f32.is_empty() {
                let channels = ac3_dec.channels().unwrap_or(1).max(1);
                let hz = u64::from(ac3_dec.sample_rate().unwrap_or(48_000).max(1));
                let frame_samples = 1536 * channels;
                for frame_pcm in pcm_f32.chunks(frame_samples) {
                    if record_preview_f32(frame_pcm, channels, hz, start, &mut decoded, stats) {
                        reached_limit = true;
                        break;
                    }
                }
                if reached_limit {
                    break;
                }
            }
        } else if (0xC0..=0xDF).contains(&chunk.stream_id) {
            mp2_pending.extend_from_slice(&chunk.data);
            let split = mp2::split_syncframes(&mp2_pending);
            for frame in &split.frames {
                pcm_f32.clear();
                let info = mp2_dec.decode_frame(frame, &mut pcm_f32)?;
                let channels = usize::from(info.channels).max(1);
                let hz = u64::from(info.sample_rate.max(1));
                if record_preview_f32(&pcm_f32, channels, hz, start, &mut decoded, stats) {
                    reached_limit = true;
                    break;
                }
            }
            if split.consumed > 0 {
                mp2_pending.drain(..split.consumed);
            }
            if reached_limit {
                break;
            }
        } else if matches!(chunk.substream_id, Some(0xA0..=0xA7)) {
            let flags = chunk
                .lpcm_flags
                .ok_or("Missing DVD LPCM subheader metadata")?;
            let quant = (flags >> 6) & 0x03;
            if quant != 0 {
                let bits = match quant {
                    1 => "20-bit",
                    2 => "24-bit",
                    _ => "reserved",
                };
                return Err(format!("Preview audio format unavailable ({bits} DVD LPCM)"));
            }
            let hz = match (flags >> 4) & 0x03 {
                0 => 48_000u64,
                1 => 96_000u64,
                _ => return Err("Unsupported DVD LPCM sample rate".into()),
            };
            let channels = usize::from(flags & 0x07) + 1;
            if let Some((prev_ch, prev_hz)) = lpcm_format {
                if prev_ch != channels || prev_hz != hz {
                    return Err("DVD LPCM audio format changed within the stream".into());
                }
            } else {
                lpcm_format = Some((channels, hz));
            }
            lpcm_pending.extend_from_slice(&chunk.data);
            let frame_bytes = 2 * channels;
            let usable = (lpcm_pending.len() / frame_bytes) * frame_bytes;
            if usable > 0 {
                let mut peak = 0u32;
                for s in lpcm_pending[..usable].chunks_exact(2) {
                    let v = i16::from_be_bytes([s[0], s[1]]).unsigned_abs() as u32;
                    peak = peak.max(v);
                }
                let count = (usable / frame_bytes) as u64;
                lpcm_pending.drain(..usable);
                if record_preview_stats(count, channels, peak, hz, start, &mut decoded, stats) {
                    break;
                }
            }
        } else if let Some(sub) = chunk.substream_id {
            return Err(format!(
                "Preview audio format unavailable for program stream substream 0x{sub:02X}"
            ));
        } else {
            return Err(format!(
                "Preview audio format unavailable for program stream 0x{:02X}",
                chunk.stream_id
            ));
        }
    }

    if decoded == 0 {
        if saw_ac3 {
            ac3_dec.finish()?;
        }
        return Err(if saw_audio {
            "The source has no decodable audio frames".into()
        } else {
            "The source has no audio track".into()
        });
    }

    stats.done.store(true, Relaxed);
    Ok(())
}

/// Decode the audio track of a preview source to 16-bit PCM, paced in real time, and record levels.
pub fn preview_audio(src: &Path, stats: &std::sync::Arc<PreviewAudio>) -> R<()> {
    use std::sync::atomic::Ordering::Relaxed;
    if uses_in_house_mpeg_ps(src) {
        return preview_mpeg_ps_audio(src, stats);
    }
    let _s = Session::new()?;
    let r = C::reader(src)?;
    r.select(ALL, false)?;
    r.select(A, true)?;
    let t = C::ty(AUD, kind(1))?;
    r.set(A, &t)?;
    let cur = r.current(A)?;
    let channels = cur.get(CHANNELS).max(1) as usize;
    let hz = cur.get(HZ).max(1) as u64;
    let bits = cur.get(BITS);
    if bits != 16 {
        return Err(format!("Preview audio format unavailable ({bits}-bit)"));
    }
    let start = std::time::Instant::now();
    let mut decoded = 0u64;
    loop {
        let (sample, _ts, f) = r.read(A)?;
        if f & 2 != 0 {
            break;
        }
        if sample.is_null() {
            continue;
        }
        let (count, peak) = sample.pixels(|p| {
            let mut peak = 0u32;
            for s in p.chunks_exact(2) {
                let v = i16::from_le_bytes([s[0], s[1]]).unsigned_abs() as u32;
                peak = peak.max(v);
            }
            Ok(((p.len() / 2 / channels) as u64, peak))
        })?;
        decoded += count;
        stats.samples.fetch_add(count * channels as u64, Relaxed);
        stats.peak.fetch_max(peak, Relaxed);
        stats.recent_peak.store(peak, Relaxed);
        let media_ms = decoded * 1000 / hz;
        if media_ms > 30000 {
            break;
        }
        let elapsed = start.elapsed().as_millis() as u64;
        if media_ms > elapsed {
            std::thread::sleep(std::time::Duration::from_millis(media_ms - elapsed));
        }
    }
    stats.done.store(true, Relaxed);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_pipeline::{
        ac3::{self, Ac3Role},
        mp2,
        mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect},
    };
    use std::path::PathBuf;
    use std::sync::atomic::Ordering::Relaxed;
    use std::sync::Arc;

    fn scratch(tag: &str) -> PathBuf {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("tmp")
            .join(format!(
                "media-preview-audio-{tag}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn mpeg2_pack_header() -> [u8; 14] {
        [
            0x00, 0x00, 0x01, 0xBA, 0x44, 0x00, 0x04, 0x00, 0x04, 0x01, 0x01, 0x89, 0xC3, 0xF8,
        ]
    }

    fn pes_packet(stream_id: u8, payload: &[u8]) -> Vec<u8> {
        let mut out = vec![0x00, 0x00, 0x01, stream_id];
        let len = u16::try_from(payload.len() + 3).expect("PES packet length fits u16");
        out.extend_from_slice(&len.to_be_bytes());
        out.extend_from_slice(&[0x80, 0x00, 0x00]);
        out.extend_from_slice(payload);
        out
    }

    fn sample_video_es() -> Vec<u8> {
        generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 64,
            height: 48,
            frame_count: 2,
            aspect: VideoAspect::Ratio4x3,
            telecined: false,
            letterboxed: false,
            luma_level: 120,
        })
    }

    fn synthetic_mp2_frame(subband0_code: u32) -> Vec<u8> {
        let mut out = vec![0u8; 576];
        out[0] = 0xFF;
        out[1] = 0xFD;
        out[2] = 0xA4;
        out[3] = 0x00;

        let mut bit_pos = 32usize;
        let mut put = |val: u32, width: u8| {
            for shift in (0..width).rev() {
                let b = ((val >> shift) & 1) as u8;
                out[bit_pos >> 3] |= b << (7 - (bit_pos & 7));
                bit_pos += 1;
            }
        };

        put(2, 4);
        put(2, 4);
        for sb in 1..27 {
            let nbal = if sb < 11 {
                4
            } else if sb < 23 {
                3
            } else {
                2
            };
            put(0, nbal);
            put(0, nbal);
        }
        put(2, 2);
        put(2, 2);
        put(6, 6);
        put(9, 6);
        for gr in 0..12u32 {
            let code_l = (subband0_code + gr) % 7;
            let code_r = (6 - (gr % 7)).min(6);
            for _ in 0..3 {
                put(code_l, 3);
            }
            for _ in 0..3 {
                put(code_r, 3);
            }
        }
        out
    }

    #[test]
    fn preview_audio_decodes_mpeg_ps_ac3_pcm_and_measures_levels() {
        let dir = scratch("ac3");
        let path = dir.join("title_ac3.vob");
        let ac3_stream = ac3::generate_ac3_stream(4, Ac3Role::Main);
        let expected_pcm = ac3::decode_pcm(&ac3_stream).expect("reference AC-3 decode");
        let expected_samples: u64 = expected_pcm
            .planes
            .iter()
            .map(|plane| plane.len() as u64)
            .sum();
        let expected_peak = expected_pcm
            .planes
            .iter()
            .flat_map(|plane| plane.iter())
            .map(|&s| s.unsigned_abs() as u32)
            .max()
            .unwrap_or(0);
        assert!(expected_peak > 0, "fixture AC-3 track must be audible");

        let mut ps = Vec::new();
        ps.extend_from_slice(&mpeg2_pack_header());
        ps.extend(pes_packet(0xE0, &sample_video_es()));
        for (idx, chunk) in ac3_stream.chunks(1024).enumerate() {
            let mut body = if idx == 0 {
                vec![0x80, 0x01, 0x00, 0x01]
            } else {
                vec![0x80, 0x00, 0x00, 0x00]
            };
            body.extend_from_slice(chunk);
            ps.extend(pes_packet(0xBD, &body));
        }
        std::fs::write(&path, &ps).unwrap();

        let stats = Arc::new(PreviewAudio::default());
        preview_audio(&path, &stats).expect("MPEG-PS AC-3 preview must decode");
        assert!(stats.done.load(Relaxed), "done flag must be set on completion");
        assert_eq!(
            stats.samples.load(Relaxed),
            expected_samples,
            "decoded PCM sample count must match actual AC-3 frames, not ticks proxy"
        );
        assert_eq!(
            stats.peak.load(Relaxed),
            expected_peak,
            "peak must match actual decoded 16-bit PCM peak"
        );
        assert!(
            stats.recent_peak.load(Relaxed) > 0,
            "recent_peak must reflect decoded PCM level"
        );
        assert!(
            PreviewAudio::db(stats.peak.load(Relaxed)) > -40.0,
            "measured dBFS must reflect audible signal instead of -96.0 silence"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn preview_audio_decodes_mpeg_ps_mp2_pcm_and_measures_levels() {
        let dir = scratch("mp2");
        let path = dir.join("title_mp2.mpg");
        let mut mp2_stream = Vec::new();
        for i in 0..4u32 {
            mp2_stream.extend_from_slice(&synthetic_mp2_frame(i + 1));
        }
        let expected_pcm = mp2::decode_pcm(&mp2_stream).expect("reference MP2 decode");
        let expected_peak = expected_pcm
            .samples
            .iter()
            .map(|&s| {
                ((s * 32768.0).round().clamp(-32768.0, 32767.0) as i16).unsigned_abs() as u32
            })
            .max()
            .unwrap_or(0);
        assert!(expected_peak > 0, "fixture MP2 track must be audible");

        let mut ps = Vec::new();
        ps.extend_from_slice(&mpeg2_pack_header());
        ps.extend(pes_packet(0xE0, &sample_video_es()));
        for chunk in mp2_stream.chunks(500) {
            ps.extend(pes_packet(0xC0, chunk));
        }
        std::fs::write(&path, &ps).unwrap();

        let stats = Arc::new(PreviewAudio::default());
        preview_audio(&path, &stats).expect("MPEG-PS MP2 preview must decode");
        assert!(stats.done.load(Relaxed));
        assert_eq!(stats.samples.load(Relaxed), expected_pcm.samples.len() as u64);
        assert_eq!(stats.peak.load(Relaxed), expected_peak);
        assert!(stats.recent_peak.load(Relaxed) > 0);
        assert!(PreviewAudio::db(stats.peak.load(Relaxed)) > -40.0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn preview_audio_decodes_mpeg_ps_dvd_lpcm_16bit_and_measures_levels() {
        let dir = scratch("lpcm");
        let path = dir.join("title_lpcm.vob");
        // 480 stereo frames at 48 kHz (10 ms) with exact known peak amplitude 16384 (~ -6.0 dBFS).
        let mut lpcm_bytes = Vec::with_capacity(480 * 4);
        for i in 0..480usize {
            let l: i16 = if i % 4 < 2 { 16384 } else { -16384 };
            let r: i16 = if i % 4 < 2 { 8192 } else { -8192 };
            lpcm_bytes.extend_from_slice(&l.to_be_bytes());
            lpcm_bytes.extend_from_slice(&r.to_be_bytes());
        }

        let mut ps = Vec::new();
        ps.extend_from_slice(&mpeg2_pack_header());
        ps.extend(pes_packet(0xE0, &sample_video_es()));
        let mut body = vec![0xA0, 0x06, 0x00, 0x04, 0x00, 0x01, 0x80];
        body.extend_from_slice(&lpcm_bytes);
        ps.extend(pes_packet(0xBD, &body));
        std::fs::write(&path, &ps).unwrap();

        let stats = Arc::new(PreviewAudio::default());
        preview_audio(&path, &stats).expect("MPEG-PS DVD LPCM preview must decode");
        assert!(stats.done.load(Relaxed));
        assert_eq!(stats.samples.load(Relaxed), 480 * 2);
        assert_eq!(stats.peak.load(Relaxed), 16384);
        assert_eq!(stats.recent_peak.load(Relaxed), 16384);
        let db = PreviewAudio::db(stats.peak.load(Relaxed));
        assert!((db - (-6.02)).abs() < 0.1, "expected ~-6.02 dBFS, got {db}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn preview_audio_rejects_video_only_corrupted_and_unsupported_mpeg_ps_honestly() {
        let dir = scratch("errors");

        // 1. Video-only MPEG-2 PS has no audio track.
        let video_only = dir.join("video_only.vob");
        let mut ps = Vec::new();
        ps.extend_from_slice(&mpeg2_pack_header());
        ps.extend(pes_packet(0xE0, &sample_video_es()));
        std::fs::write(&video_only, &ps).unwrap();
        let stats = Arc::new(PreviewAudio::default());
        let err = preview_audio(&video_only, &stats).unwrap_err();
        assert!(err.contains("no audio"), "unexpected error: {err}");
        assert!(!stats.done.load(Relaxed));
        assert_eq!(stats.samples.load(Relaxed), 0);
        assert_eq!(stats.peak.load(Relaxed), 0);

        // 2. Bare MPEG-2 video elementary stream has no audio track.
        let bare_m2v = dir.join("clip.m2v");
        std::fs::write(&bare_m2v, &sample_video_es()).unwrap();
        let stats = Arc::new(PreviewAudio::default());
        let err = preview_audio(&bare_m2v, &stats).unwrap_err();
        assert!(err.contains("no audio"), "unexpected error: {err}");
        assert!(!stats.done.load(Relaxed));
        assert_eq!(stats.samples.load(Relaxed), 0);

        // 3. Corrupted AC-3 CRC must fail instead of returning fake success.
        let bad_ac3 = dir.join("bad_ac3.vob");
        let mut frame = ac3::generate_ac3_stream(1, Ac3Role::Main);
        let last = frame.len() - 1;
        frame[last] ^= 0xFF;
        let mut ps = Vec::new();
        ps.extend_from_slice(&mpeg2_pack_header());
        ps.extend(pes_packet(0xE0, &sample_video_es()));
        let mut body = vec![0x80, 0x01, 0x00, 0x01];
        body.extend_from_slice(&frame);
        ps.extend(pes_packet(0xBD, &body));
        std::fs::write(&bad_ac3, &ps).unwrap();
        let stats = Arc::new(PreviewAudio::default());
        let err = preview_audio(&bad_ac3, &stats).unwrap_err();
        assert!(err.contains("CRC"), "expected AC-3 CRC failure, got: {err}");
        assert!(!stats.done.load(Relaxed));
        assert_eq!(stats.samples.load(Relaxed), 0);
        assert_eq!(stats.peak.load(Relaxed), 0);

        // 4. Unsupported substream (DTS 0x88) must fail instead of returning fake success.
        let dts_vob = dir.join("dts.vob");
        let mut ps = Vec::new();
        ps.extend_from_slice(&mpeg2_pack_header());
        ps.extend(pes_packet(0xE0, &sample_video_es()));
        ps.extend(pes_packet(0xBD, &[0x88, 0x01, 0x00, 0x01, 0x7F, 0xFE, 0x80, 0x01]));
        std::fs::write(&dts_vob, &ps).unwrap();
        let stats = Arc::new(PreviewAudio::default());
        let err = preview_audio(&dts_vob, &stats).unwrap_err();
        assert!(err.contains("0x88"), "expected substream 0x88 error, got: {err}");
        assert!(!stats.done.load(Relaxed));
        assert_eq!(stats.samples.load(Relaxed), 0);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
