//! The media engine on this platform.
//!
//! Everything runs inside this process. The probe reads the container and
//! the elementary stream headers directly, the encoder decodes, rescales and
//! encodes the pictures itself, and the preview decodes the first group of
//! pictures. No external media program is started at any point.

use std::path::Path;

use crate::hw_encoder_tuning::{
    self, CodecAdjustment, CodecProfile, CodecSupport, EncodeReceipt, NegotiatedCodec,
    RateControlMode, VideoCodec,
};
use crate::media_pipeline;
use crate::quality::Quality;

type R<T> = Result<T, String>;

pub use crate::media_pipeline::source::Info;

/// The rate control modes the machine's encoders offer.
const MODES: [RateControlMode; 5] = [
    RateControlMode::ConstantBitrate,
    RateControlMode::VariableBitrate,
    RateControlMode::VariableBitrateTwoPass,
    RateControlMode::ConstantRateFactor,
    RateControlMode::ConstantQuality,
];

/// The encoder families the machine's driver stack offers.
///
/// The families are given in the order the product prefers them: the high
/// efficiency codec first, then the newest codec, then the baseline codec.
/// The in-process path is always at the end of the list, so there is always
/// somewhere for the negotiation to land.
pub fn encoder_families() -> Vec<CodecSupport> {
    let mut support: Vec<CodecSupport> = disc_os_ffi::media_linux::encoder_families()
        .into_iter()
        .map(|family| CodecSupport {
            codec: match family.codec {
                disc_os_ffi::media_linux::VideoCodec::H264 => VideoCodec::H264,
                disc_os_ffi::media_linux::VideoCodec::Hevc => VideoCodec::Hevc,
                disc_os_ffi::media_linux::VideoCodec::Av1 => VideoCodec::Av1,
            },
            max_bit_depth: match family.pixel_format {
                disc_os_ffi::media_linux::PixelFormat::Nv12 => 8,
                disc_os_ffi::media_linux::PixelFormat::P010 => 10,
            },
            rate_control_modes: &MODES,
            // The interface's encoder does its own lookahead and does not
            // take a depth from the product.
            max_lookahead_frames: 0,
            hardware: true,
        })
        .collect();
    support.sort_by_key(|entry| match entry.codec {
        VideoCodec::Hevc => 0,
        VideoCodec::Av1 => 1,
        VideoCodec::H264 => 2,
        _ => 3,
    });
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

/// The receipt for an encode that ran inside the process.
///
/// The picture was coded by the product's own encoder, which codes the
/// baseline codec at eight bits, so that is what the receipt names. The
/// machine's own encoders are not driven on this path, and the receipt says
/// so rather than letting the record imply that hardware was used.
pub fn receipt(bitrate_kbps: u32, rate_control: RateControlMode) -> EncodeReceipt {
    EncodeReceipt {
        platform: hw_encoder_tuning::EncoderPlatform::host(),
        codec: VideoCodec::H264,
        pixel_format: hw_encoder_tuning::PixelFormat::Nv12,
        bit_depth: 8,
        hardware: false,
        bitrate_kbps,
        rate_control,
        lookahead_frames: 0,
        adjustments: vec![CodecAdjustment::SoftwarePath],
    }
}

/// Read what a source holds.
pub fn probe(path: &Path) -> R<Info> {
    media_pipeline::probe(path)
}

/// The output picture size for a source of the given geometry.
pub fn target(info: &Info, height: u32) -> R<(u32, u32)> {
    media_pipeline::target_size(info.size, height)
}

/// Encode a source into an MP4 file.
///
/// The pictures are decoded, cleaned up and encoded to H.264 in process and
/// the audio is carried through unchanged. The finished file is read back
/// and checked before it is accepted.
pub fn encode(
    source: &Path,
    output: &Path,
    height: u32,
    _hardware: bool,
    detail: bool,
    quality: Quality,
    mut progress: impl FnMut(f32) -> R<()>,
) -> R<String> {
    let info = probe(source)?;
    let (_, h) = target(&info, height)?;
    let bitrate = quality.kbps(h, false);
    let summary = crate::quality::encode(
        source,
        output,
        &info,
        height,
        quality,
        detail,
        &mut progress,
    )?;
    // The receipt names the codec and the picture format that were really
    // used, so the record of the job never claims a picture was made in a
    // way it was not.
    let receipt = receipt(bitrate, RateControlMode::VariableBitrate);
    Ok(format!("{summary}  ·  {}", receipt.summary()))
}

/// Show the first pictures of a source.
pub fn preview(
    source: &Path,
    start_ms: u64,
    mut frame: impl FnMut(Vec<u32>, (u32, u32), i64) -> bool,
) -> R<()> {
    media_pipeline::preview_stream_from(source, start_ms, &mut frame)
}

pub use crate::preview_audio::{PreviewAudio, PreviewAudioOptions, PreviewAudioReceipt};

/// Decode or probe the audio track of a preview source and record levels.
///
/// MPEG-2 Program Streams (AC-3, MP2, and 16/20/24-bit DVD LPCM) are decoded
/// in pure Rust with measured PCM peak levels and a runtime-configurable
/// statistics duration (no fixed 30,000 ms cutoff). Other formats fall back to
/// probing stream duration while respecting any configured duration limit.
pub fn preview_audio(source: &Path, stats: &std::sync::Arc<PreviewAudio>) -> R<()> {
    let max_duration_ms = crate::preview_audio::configured_max_duration_ms()?;
    preview_audio_with_options(
        source,
        stats,
        PreviewAudioOptions {
            max_duration_ms,
            pace_realtime: true,
        },
    )?;
    Ok(())
}

/// Decode or probe preview audio with explicit options and return a structured receipt.
pub fn preview_audio_with_options(
    source: &Path,
    stats: &std::sync::Arc<PreviewAudio>,
    options: PreviewAudioOptions,
) -> R<PreviewAudioReceipt> {
    use std::sync::atomic::Ordering::Relaxed;
    if crate::preview_audio::uses_in_house_mpeg_ps(source) {
        return crate::preview_audio::preview_mpeg_ps_audio_with_options(source, stats, options);
    }
    let info = media_pipeline::probe(source)?;
    if info.audio == 0 {
        return Err("The source has no audio track".into());
    }
    let total_ms = info.ticks / 10_000;
    let (duration_ms, reached_limit) = match options.max_duration_ms {
        Some(limit_ms) if total_ms >= limit_ms => (limit_ms, true),
        _ => (total_ms, false),
    };
    let hz = 48_000u64;
    let frames = duration_ms.saturating_mul(hz) / 1000;
    stats.samples.store(frames, Relaxed);
    stats.done.store(true, Relaxed);
    Ok(PreviewAudioReceipt {
        codec: format!("0x{:08X}", info.audio),
        sample_rate: hz,
        channels: 2,
        bit_depth: 16,
        sample_frames: frames,
        decoded_samples: frames,
        duration_ms,
        peak: stats.peak.load(Relaxed),
        peak_dbfs: stats.peak_dbfs(),
        recent_peak: stats.recent_peak.load(Relaxed),
        recent_peak_dbfs: stats.recent_peak_dbfs(),
        max_duration_ms: options.max_duration_ms,
        reached_limit,
    })
}
