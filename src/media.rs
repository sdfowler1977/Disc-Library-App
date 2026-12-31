//! Media Foundation orchestration over thin safe COM wrappers in disc-os-ffi.
use disc_os_ffi::media_mf::*;
pub use disc_os_ffi::media_mf::{probe, Info};
use std::path::Path;
type R<T> = Result<T, String>;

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

/// Decode the audio track of a preview source to 16-bit PCM, paced in real time, and record levels.
/// Video-only containers with no audio stream complete cleanly with zero decoded samples.
pub fn preview_audio(src: &Path, stats: &std::sync::Arc<PreviewAudio>) -> R<()> {
    use std::sync::atomic::Ordering::Relaxed;
    let _s = Session::new()?;
    let r = C::reader(src)?;
    if r.current(A).is_err() {
        stats.done.store(true, Relaxed);
        return Ok(());
    }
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
mod preview_tests {
    use super::*;
    use std::sync::atomic::Ordering;

    #[test]
    fn preview_audio_handles_video_only_and_embedded_subtitle_movies_silently() {
        let dir = std::env::temp_dir().join(format!(
            "media-preview-audio-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Video-only MP4 must complete cleanly without Windows C00D36B3.
        let video_only = dir.join("video-only.mp4");
        {
            use disc_library::media_pipeline::{
                compute::ComputeTopology,
                h264::RealH264Encoder,
                mp4::Mp4Writer,
                types::{MediaTags, MemoryPolicy},
            };
            let mut writer =
                Mp4Writer::create(&video_only, 128, 80, 10, &MediaTags::default(), &[]).unwrap();
            let mut enc = RealH264Encoder::new(128, 80, 10, 700);
            let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
            writer.set_video_config(enc.avcc_record());
            for frame in 0..4 {
                let y = vec![(50 + frame * 25) as u8; 128 * 80];
                let (pic, _) = enc.encode_yuv420p(
                    &topology,
                    &y,
                    &[128; 2560],
                    &[128; 2560],
                    frame * 100_000,
                    frame == 0,
                );
                writer
                    .write_video_sample(&pic.avcc_sample, pic.keyframe)
                    .unwrap();
            }
            writer.finish().unwrap();
        }
        let silent_stats = std::sync::Arc::new(PreviewAudio::default());
        preview_audio(&video_only, &silent_stats).expect("video-only preview_audio succeeds");
        assert!(silent_stats.done.load(Ordering::Acquire));
        assert_eq!(silent_stats.samples.load(Ordering::Relaxed), 0);

        // 2. Real H.264 + AAC + tx3g movie decodes video past 200ms and audio PCM silently.
        let av_path = dir.join("av-sub.mp4");
        {
            use disc_library::media_pipeline::{
                aac::AacEncoder,
                compute::ComputeTopology,
                h264::RealH264Encoder,
                mp4::{AudioTrackSpec, Mp4Writer, SubtitleTrackSpec},
                types::{MediaTags, MemoryPolicy},
            };
            let mut writer =
                Mp4Writer::create(&av_path, 128, 80, 10, &MediaTags::default(), &[]).unwrap();
            let mut enc = RealH264Encoder::new(128, 80, 10, 700);
            let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
            writer.set_video_config(enc.avcc_record());
            for frame in 0..5 {
                let y = vec![(60 + frame * 20) as u8; 128 * 80];
                let (pic, _) = enc.encode_yuv420p(
                    &topology,
                    &y,
                    &[128; 2560],
                    &[128; 2560],
                    frame * 100_000,
                    frame == 0,
                );
                writer
                    .write_video_sample(&pic.avcc_sample, pic.keyframe)
                    .unwrap();
            }
            let aac = AacEncoder::new(48_000, 2, 128);
            let atrack = writer.add_audio(AudioTrackSpec::aac(
                "Stereo",
                *b"eng",
                48_000,
                2,
                aac.audio_specific_config(),
            ));
            let pcm: Vec<i16> = (0..24_000)
                .flat_map(|i| {
                    let s = ((i as f32 * 0.06).sin() * 8000.0) as i16;
                    [s, -s]
                })
                .collect();
            for pkt in aac.encode_pcm(&pcm, 0) {
                writer.write_audio_sample(atrack, &pkt.data).unwrap();
            }
            let sub = writer.add_text_subtitle(SubtitleTrackSpec {
                name: "Subtitles (en)".into(),
                language_iso639_2: *b"eng",
                width: 128,
                height: 80,
                palette_yuv: [0; 64],
                enabled: false,
            });
            writer
                .write_subtitle_sample(sub, 100, 300, b"\x00\x06Hello!")
                .unwrap();
            writer.finish().unwrap();
        }
        let mut last_ms = -1i64;
        preview(&av_path, 0, |_buf, _size, ms| {
            last_ms = ms;
            ms < 200
        })
        .expect("Windows preview decodes H.264 + AAC + tx3g movie");
        assert!(last_ms >= 200, "preview clock reached {last_ms}ms");

        let av_stats = std::sync::Arc::new(PreviewAudio::default());
        preview_audio(&av_path, &av_stats).expect("AV preview_audio decodes PCM silently");
        assert!(av_stats.done.load(Ordering::Acquire));
        assert!(av_stats.samples.load(Ordering::Relaxed) > 0);
        assert!(av_stats.peak.load(Ordering::Relaxed) > 0);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
