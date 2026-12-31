//! Streaming reads and independent, sample-accurate movie publication across
//! configurable containers, video codecs, rate control modes, audio codecs,
//! high bit depths, and chroma subsamplings.
use super::*;
use crate::audio_codecs::{
    alac::{AlacStreamDecoder, AlacStreamEncoder},
    flac, mpeg_audio,
};
use crate::media_pipeline::{
    aac::{AacEncoder, AacPcmStream},
    aac_lc::AacLcStreamDecoder,
    ac3::{Ac3StreamDecoder, Ac3StreamEncoder},
    analysis,
    av1_cpu::{Av1SoftwareDecoder, Av1SoftwareEncoder},
    compute::ComputeTopology,
    dv,
    h264::{
        BaselineH264Decoder, DecodedYuvFrame, H264EncoderConfig, RateControlMode, RealH264Encoder,
        YuvChromaFormat,
    },
    hevc::{dec::HvccStreamDecoder, HevcPrecisionIntraEncoder},
    mezzanine::{self, DnxhrEncoder, DnxhrProfile, Ffv1Encoder, ProResEncoder, ProResProfile},
    mkv::{self, MkvTrackKind, MkvTrackSpec, MkvWriter},
    mp2::Mp2Decoder,
    mp4::{self, AudioCodec, Mp4Brand, Mp4Track, Mp4Writer, PcmDepth, PcmFormat},
    mpeg2,
    opus_celt::OpusMultistreamDecoder,
    profile::Colour,
    source::{self, SourceKind},
    types::MemoryPolicy,
    video_track, vp8,
    vp9::Vp9Decoder,
    MediaTags,
};
use crate::time_remap::{ChromaSubsampling, ColorMetadata, YuvPicture};
use std::borrow::Cow;
use std::fs::{self, File};
use std::sync::atomic::AtomicU64;

pub(super) struct Stage(PathBuf);

impl Drop for Stage {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

impl Stage {
    fn create(output: &Path, extension: &str) -> R<(Self, File)> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        loop {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = output.join(format!(
                ".highlight-{}-{id}.{extension}",
                std::process::id()
            ));
            match File::create_new(&path) {
                Ok(file) => return Ok((Self(path), file)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(format!("Cannot stage clip in {}: {e}", output.display())),
            }
        }
    }

    pub(super) fn publish(&self, output: &Path) -> R<()> {
        // Link only a fully closed movie. The filesystem checks for an
        // existing destination atomically, including a dangling symlink.
        fs::hard_link(&self.0, output).map_err(|e| {
            format!(
                "Cannot publish {} without overwriting: {e}",
                output.display()
            )
        })
    }

    pub(super) fn rollback(&self, output: &Path) {
        if disc_os_ffi::fs::same_file_identity(&self.0, output) {
            let _ = fs::remove_file(output);
        }
    }
}

pub(super) struct Crop {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

pub(super) fn crop(settings: &Settings, format: &Format) -> R<Crop> {
    let (width, height) = (format.width, format.height);
    // ISO/IEC 14496-12 §12.1.3.2 VisualSampleEntry width/height are 16-bit unsigned
    // integers (0..=65535); YUV 4:2:0 / 4:2:2 requires even picture dimensions.
    if width % 2 != 0 || height % 2 != 0 || width > u16::MAX as usize || height > u16::MAX as usize
    {
        return Err(
            "Clips require even picture dimensions representable by the movie track".into(),
        );
    }
    let (w, h) = match settings.orientation {
        Orientation::Portrait if width >= height => ((height * 9 / 16) & !1, height),
        Orientation::Landscape if height >= width => (width, (width * 9 / 16) & !1),
        _ => (width, height),
    };
    // ITU-T H.264 §6.2, SMPTE RDD 36 (ProRes), and SMPTE ST 2019-1 (DNxHR)
    // require at least one 16x16 macroblock.
    if w < 16 || h < 16 {
        return Err("The requested crop is smaller than an encoder macroblock".into());
    }
    let origin = |focus: f64, size: usize, span: usize| {
        ((focus * size as f64 - span as f64 * 0.5).max(0.0).round() as usize).min(size - span) & !1
    };
    Ok(Crop {
        x: origin(settings.focus_x, width, w),
        y: origin(settings.focus_y, height, h),
        w,
        h,
    })
}

impl Crop {
    fn plane_u8<'a>(
        &self,
        data: &'a [u8],
        stride: usize,
        sub_x: usize,
        sub_y: usize,
    ) -> Cow<'a, [u8]> {
        let width = self.w / sub_x;
        let height = self.h / sub_y;
        let first = (self.y / sub_y) * stride + (self.x / sub_x);
        if width == stride && self.x == 0 {
            return (&data[first..first + width * height]).into();
        }
        let mut result = Vec::with_capacity(width * height);
        for row in 0..height {
            let offset = first + row * stride;
            result.extend_from_slice(&data[offset..offset + width]);
        }
        result.into()
    }

    fn plane_u16<'a>(
        &self,
        data: &'a [u16],
        stride: usize,
        sub_x: usize,
        sub_y: usize,
    ) -> Cow<'a, [u16]> {
        let width = self.w / sub_x;
        let height = self.h / sub_y;
        let first = (self.y / sub_y) * stride + (self.x / sub_x);
        if width == stride && self.x == 0 {
            return (&data[first..first + width * height]).into();
        }
        let mut result = Vec::with_capacity(width * height);
        for row in 0..height {
            let offset = first + row * stride;
            result.extend_from_slice(&data[offset..offset + width]);
        }
        result.into()
    }
}

fn chroma_subsampling_factors(chroma: YuvChromaFormat) -> (usize, usize) {
    match chroma {
        YuvChromaFormat::Monochrome400 => (0, 0),
        YuvChromaFormat::Yuv420 => (2, 2),
        YuvChromaFormat::Yuv422 => (2, 1),
        YuvChromaFormat::Yuv444 => (1, 1),
    }
}

fn scale_sample_u16(value: u16, src_depth: u8, dst_depth: u8) -> u16 {
    // Target unsigned integer sample domain is 0..=(2^dst_depth - 1).
    let max_dst = (1u32 << dst_depth) - 1;
    if src_depth == dst_depth {
        value
    } else if src_depth < dst_depth {
        let shift = dst_depth - src_depth;
        ((u32::from(value) << shift).min(max_dst)) as u16
    } else {
        let shift = src_depth - dst_depth;
        let round = 1u32 << (shift - 1);
        (((u32::from(value) + round) >> shift).min(max_dst)) as u16
    }
}

fn convert_chroma_u16(
    src: &[u16],
    src_chroma: YuvChromaFormat,
    dst_chroma: YuvChromaFormat,
    w: usize,
    h: usize,
    depth: u8,
) -> Vec<u16> {
    let neutral = (1u32 << (depth - 1)) as u16;
    let (dw, dh) = dst_chroma.chroma_dimensions(w, h);
    if dw == 0 || dh == 0 {
        return Vec::new();
    }
    if src_chroma == YuvChromaFormat::Monochrome400 || src.is_empty() {
        return vec![neutral; dw * dh];
    }
    if src_chroma == dst_chroma {
        return src.to_vec();
    }
    let (sw, sh) = src_chroma.chroma_dimensions(w, h);
    match (src_chroma, dst_chroma) {
        (YuvChromaFormat::Yuv422, YuvChromaFormat::Yuv420) => {
            let mut out = vec![0u16; dw * dh];
            for y in 0..dh {
                let r0 = (y * 2).min(sh - 1);
                let r1 = (y * 2 + 1).min(sh - 1);
                for x in 0..dw {
                    let a = u32::from(src[r0 * sw + x]);
                    let b = u32::from(src[r1 * sw + x]);
                    out[y * dw + x] = ((a + b + 1) >> 1) as u16;
                }
            }
            out
        }
        (YuvChromaFormat::Yuv444, YuvChromaFormat::Yuv420) => {
            let mut out = vec![0u16; dw * dh];
            for y in 0..dh {
                let r0 = (y * 2).min(sh - 1);
                let r1 = (y * 2 + 1).min(sh - 1);
                for x in 0..dw {
                    let c0 = (x * 2).min(sw - 1);
                    let c1 = (x * 2 + 1).min(sw - 1);
                    let sum = u32::from(src[r0 * sw + c0])
                        + u32::from(src[r0 * sw + c1])
                        + u32::from(src[r1 * sw + c0])
                        + u32::from(src[r1 * sw + c1]);
                    out[y * dw + x] = ((sum + 2) >> 2) as u16;
                }
            }
            out
        }
        (YuvChromaFormat::Yuv444, YuvChromaFormat::Yuv422) => {
            let mut out = vec![0u16; dw * dh];
            for y in 0..dh {
                for x in 0..dw {
                    let c0 = (x * 2).min(sw - 1);
                    let c1 = (x * 2 + 1).min(sw - 1);
                    let sum = u32::from(src[y * sw + c0]) + u32::from(src[y * sw + c1]);
                    out[y * dw + x] = ((sum + 1) >> 1) as u16;
                }
            }
            out
        }
        (YuvChromaFormat::Yuv420, YuvChromaFormat::Yuv422) => {
            let mut out = vec![0u16; dw * dh];
            for y in 0..dh {
                let sy = (y / 2).min(sh - 1);
                out[y * dw..(y + 1) * dw].copy_from_slice(&src[sy * sw..(sy + 1) * sw]);
            }
            out
        }
        (YuvChromaFormat::Yuv420, YuvChromaFormat::Yuv444) => {
            let mut out = vec![0u16; dw * dh];
            for y in 0..dh {
                let sy = (y / 2).min(sh - 1);
                for x in 0..dw {
                    let sx = (x / 2).min(sw - 1);
                    out[y * dw + x] = src[sy * sw + sx];
                }
            }
            out
        }
        (YuvChromaFormat::Yuv422, YuvChromaFormat::Yuv444) => {
            let mut out = vec![0u16; dw * dh];
            for y in 0..dh {
                for x in 0..dw {
                    let sx = (x / 2).min(sw - 1);
                    out[y * dw + x] = src[y * sw + sx];
                }
            }
            out
        }
        _ => vec![neutral; dw * dh],
    }
}

fn cropped_u8_420<'a>(
    crop: &Crop,
    format: &Format,
    p: &'a Picture,
) -> (Cow<'a, [u8]>, Cow<'a, [u8]>, Cow<'a, [u8]>) {
    if format.bit_depth == 8 && format.chroma == YuvChromaFormat::Yuv420 {
        if let Planes::U8 { y, u, v } = &p.planes {
            return (
                crop.plane_u8(y, format.width, 1, 1),
                crop.plane_u8(u, format.width / 2, 2, 2),
                crop.plane_u8(v, format.width / 2, 2, 2),
            );
        }
    }
    let (y16, u16p, v16p) = cropped_u16(crop, format, p, 8, YuvChromaFormat::Yuv420);
    // 8-bit unsigned sample domain is 0..=u8::MAX (255).
    (
        Cow::Owned(
            y16.into_iter()
                .map(|s| s.min(u16::from(u8::MAX)) as u8)
                .collect(),
        ),
        Cow::Owned(
            u16p.into_iter()
                .map(|s| s.min(u16::from(u8::MAX)) as u8)
                .collect(),
        ),
        Cow::Owned(
            v16p.into_iter()
                .map(|s| s.min(u16::from(u8::MAX)) as u8)
                .collect(),
        ),
    )
}

fn cropped_u16(
    crop: &Crop,
    format: &Format,
    p: &Picture,
    target_depth: u8,
    target_chroma: YuvChromaFormat,
) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
    let (sub_x, sub_y) = chroma_subsampling_factors(format.chroma);
    let (cw_src, _) = format.chroma.chroma_dimensions(format.width, format.height);
    let (y_raw, u_raw, v_raw): (Vec<u16>, Vec<u16>, Vec<u16>) = match &p.planes {
        Planes::U8 { y, u, v } => {
            let cy = crop.plane_u8(y, format.width, 1, 1);
            let y_out: Vec<u16> = cy
                .iter()
                .map(|&s| scale_sample_u16(u16::from(s), 8, target_depth))
                .collect();
            if sub_x == 0 {
                (y_out, Vec::new(), Vec::new())
            } else {
                let cu = crop.plane_u8(u, cw_src, sub_x, sub_y);
                let cv = crop.plane_u8(v, cw_src, sub_x, sub_y);
                (
                    y_out,
                    cu.iter()
                        .map(|&s| scale_sample_u16(u16::from(s), 8, target_depth))
                        .collect(),
                    cv.iter()
                        .map(|&s| scale_sample_u16(u16::from(s), 8, target_depth))
                        .collect(),
                )
            }
        }
        Planes::U16 { y, u, v } => {
            let cy = crop.plane_u16(y, format.width, 1, 1);
            let y_out: Vec<u16> = cy
                .iter()
                .map(|&s| scale_sample_u16(s, format.bit_depth, target_depth))
                .collect();
            if sub_x == 0 {
                (y_out, Vec::new(), Vec::new())
            } else {
                let cu = crop.plane_u16(u, cw_src, sub_x, sub_y);
                let cv = crop.plane_u16(v, cw_src, sub_x, sub_y);
                (
                    y_out,
                    cu.iter()
                        .map(|&s| scale_sample_u16(s, format.bit_depth, target_depth))
                        .collect(),
                    cv.iter()
                        .map(|&s| scale_sample_u16(s, format.bit_depth, target_depth))
                        .collect(),
                )
            }
        }
    };
    let u_out = convert_chroma_u16(
        &u_raw,
        format.chroma,
        target_chroma,
        crop.w,
        crop.h,
        target_depth,
    );
    let v_out = convert_chroma_u16(
        &v_raw,
        format.chroma,
        target_chroma,
        crop.w,
        crop.h,
        target_depth,
    );
    (y_raw, u_out, v_out)
}

// SMPTE RDD 36 §6.4 slice quantization scale range is 1..=224.
const PRORES_MAX_QSCALE: u8 = 224;
// DNxHR encoder stores per-macroblock qscale in u8 (1..=255) within SMPTE ST 2019-1's 11-bit qscale field.
const DNXHR_MAX_QSCALE: u8 = u8::MAX;
// ITU-T H.264 Annex A §A.3.1 MaxDpbFrames ceiling across all levels is 16 frames.
const H264_MAX_DPB_FRAMES: usize = 16;

fn rate_control_mode(settings: &Settings) -> RateControlMode {
    match settings.rate_control {
        RateControl::Lossless => RateControlMode::Lossless,
        // ITU-T H.264 §7.4.2.2 / H.265 §7.4.3.2.2 8-bit QP range 0..=51 (tenths 0..=510).
        RateControl::Crf => RateControlMode::CrfTenths {
            crf_tenths: (settings.quality * 10.0).round().clamp(0.0, 510.0) as u16,
        },
        RateControl::Cqp => RateControlMode::Cqp {
            qp: settings.quality.round().clamp(0.0, 51.0) as u8,
        },
        RateControl::Vbr => RateControlMode::Vbr,
        RateControl::Cbr => RateControlMode::Cbr,
    }
}

fn av1_base_q_idx(settings: &Settings) -> R<u8> {
    match settings.rate_control {
        RateControl::Lossless => Ok(0),
        // AV1 Bitstream Specification §5.9.12 base_q_idx is an 8-bit unsigned integer (0..=255).
        RateControl::Cqp => Ok((settings.quality * 5.0).round().clamp(0.0, 255.0) as u8),
        RateControl::Crf | RateControl::Vbr | RateControl::Cbr => Err(
            "AV1 output currently supports lossless and cqp rate control; its encoder has no crf, vbr or cbr controller".into(),
        ),
    }
}

fn mezzanine_qscale(settings: &Settings, max_qscale: u8) -> R<u8> {
    match settings.rate_control {
        RateControl::Cqp => {
            // Maps ITU-T H.264/H.265 0..=51 quality scale linearly onto 1..=max_qscale.
            let mapped = 1.0 + (settings.quality / 51.0) * f64::from(max_qscale.saturating_sub(1));
            Ok(mapped.round().clamp(1.0, f64::from(max_qscale)) as u8)
        }
        RateControl::Lossless | RateControl::Crf | RateControl::Vbr | RateControl::Cbr => Err(
            "ProRes and DNxHR output support cqp only; their encoders do not provide lossless, crf, vbr or cbr control".into(),
        ),
    }
}

fn hevc_chroma(chroma: YuvChromaFormat) -> (YuvChromaFormat, ChromaSubsampling) {
    match chroma {
        YuvChromaFormat::Yuv444 => (YuvChromaFormat::Yuv444, ChromaSubsampling::Yuv444),
        YuvChromaFormat::Yuv422 => (YuvChromaFormat::Yuv422, ChromaSubsampling::Yuv422),
        YuvChromaFormat::Yuv420 | YuvChromaFormat::Monochrome400 => {
            (YuvChromaFormat::Yuv420, ChromaSubsampling::Yuv420)
        }
    }
}

fn color_metadata(color: Option<(u16, u16, u16, bool)>) -> ColorMetadata {
    match color {
        Some((primaries, transfer_characteristics, matrix_coefficients, full_range)) => {
            ColorMetadata {
                primaries,
                transfer_characteristics,
                matrix_coefficients,
                full_range,
            }
        }
        None => ColorMetadata::default(),
    }
}

fn mkv_colour(color: Option<(u16, u16, u16, bool)>) -> Colour {
    let Some((prim, transfer, matrix, full)) = color else {
        return Colour::default();
    };
    let primaries = match prim {
        1 => Some("bt709".into()),
        6 => Some("smpte170m".into()),
        9 => Some("bt2020".into()),
        _ => None,
    };
    let transfer = match transfer {
        1 => Some("bt709".into()),
        6 => Some("smpte170m".into()),
        16 => Some("smpte2084".into()),
        18 => Some("arib-std-b67".into()),
        _ => None,
    };
    let space = match matrix {
        1 => Some("bt709".into()),
        6 => Some("smpte170m".into()),
        9 => Some("bt2020nc".into()),
        _ => None,
    };
    Colour {
        transfer,
        primaries,
        space,
        range: Some(if full { "pc" } else { "tv" }.into()),
    }
}

enum VideoEncoder {
    H264 {
        encoder: RealH264Encoder,
        keyframe_interval: u32,
        frame_idx: u64,
    },
    Hevc {
        encoder: Box<HevcPrecisionIntraEncoder>,
        bit_depth: u8,
        target_chroma: YuvChromaFormat,
        chroma_subsampling: ChromaSubsampling,
        color: ColorMetadata,
    },
    Av1 {
        encoder: Box<Av1SoftwareEncoder>,
        bit_depth: u8,
        keyframe_interval: u32,
        frame_idx: u64,
    },
    ProRes {
        encoder: Box<ProResEncoder>,
        is_444: bool,
    },
    Dnxhr {
        encoder: Box<DnxhrEncoder>,
        bit_depth: u8,
        is_444: bool,
    },
    Ffv1 {
        encoder: Box<Ffv1Encoder>,
        bit_depth: u8,
    },
}

impl VideoEncoder {
    fn encode(
        &mut self,
        topology: &ComputeTopology,
        crop: &Crop,
        format: &Format,
        p: &Picture,
        pts_us: u64,
    ) -> R<(Vec<u8>, bool)> {
        match self {
            Self::H264 {
                encoder,
                keyframe_interval,
                frame_idx,
            } => {
                let force_key =
                    *keyframe_interval <= 1 || (*frame_idx % u64::from(*keyframe_interval)) == 0;
                *frame_idx += 1;
                let (y, u, v) = cropped_u8_420(crop, format, p);
                let (encoded, _) =
                    encoder.try_encode_yuv420p(topology, &y, &u, &v, pts_us, force_key)?;
                Ok((encoded.avcc_sample, encoded.keyframe))
            }
            Self::Hevc {
                encoder,
                bit_depth,
                target_chroma,
                chroma_subsampling,
                color,
            } => {
                let (y, u, v) = cropped_u16(crop, format, p, *bit_depth, *target_chroma);
                let pic = YuvPicture::new(
                    crop.w as u32,
                    crop.h as u32,
                    *bit_depth,
                    *chroma_subsampling,
                    *color,
                    y,
                    u,
                    v,
                    None,
                )
                .map_err(|e| e.to_string())?;
                let (sample, _) = encoder.encode_idr_hvcc_rc(&pic)?;
                Ok((sample, true))
            }
            Self::Av1 {
                encoder,
                bit_depth,
                keyframe_interval,
                frame_idx,
            } => {
                let force_key =
                    *keyframe_interval <= 1 || (*frame_idx % u64::from(*keyframe_interval)) == 0;
                *frame_idx += 1;
                if *bit_depth == 8 {
                    let (y, u, v) = cropped_u8_420(crop, format, p);
                    encoder.encode_yuv420p_8bit(&y, &u, &v, force_key)
                } else {
                    let (y, u, v) =
                        cropped_u16(crop, format, p, *bit_depth, YuvChromaFormat::Yuv420);
                    encoder.encode_yuv420p_u16(&y, &u, &v, force_key)
                }
            }
            Self::ProRes { encoder, is_444 } => {
                if *is_444 {
                    let (y, u, v) = cropped_u16(crop, format, p, 10, YuvChromaFormat::Yuv444);
                    let sample = encoder.encode_yuv444p_10bit(&y, &u, &v, None)?;
                    Ok((sample, true))
                } else {
                    let (y, u, v) = cropped_u16(crop, format, p, 10, YuvChromaFormat::Yuv422);
                    let sample = encoder.encode_yuv422p_10bit(&y, &u, &v)?;
                    Ok((sample, true))
                }
            }
            Self::Dnxhr {
                encoder,
                bit_depth,
                is_444,
            } => {
                if *is_444 {
                    let (y, u, v) = cropped_u16(crop, format, p, 10, YuvChromaFormat::Yuv444);
                    let sample = encoder.encode_yuv444p_10bit(&y, &u, &v)?;
                    Ok((sample, true))
                } else {
                    let (y, u, v) =
                        cropped_u16(crop, format, p, *bit_depth, YuvChromaFormat::Yuv422);
                    let sample = encoder.encode_yuv422p_u16(&y, &u, &v)?;
                    Ok((sample, true))
                }
            }
            Self::Ffv1 { encoder, bit_depth } => {
                if *bit_depth == 8 {
                    let (y, u, v) = cropped_u8_420(crop, format, p);
                    let sample = encoder.encode_yuv420p_8bit(&y, &u, &v)?;
                    Ok((sample, true))
                } else {
                    let (y, u, v) =
                        cropped_u16(crop, format, p, *bit_depth, YuvChromaFormat::Yuv420);
                    let sample = encoder.encode_yuv420p_u16(&y, &u, &v)?;
                    Ok((sample, true))
                }
            }
        }
    }
}

fn resample_interleaved_f32(
    input: &[f32],
    channels: usize,
    src_rate: u32,
    dst_rate: u32,
) -> Vec<f32> {
    if input.is_empty() || channels == 0 || src_rate == dst_rate || src_rate == 0 || dst_rate == 0 {
        return input.to_vec();
    }
    let src_frames = input.len() / channels;
    if src_frames == 0 {
        return Vec::new();
    }
    // Non-empty input produces at least 1 output audio frame.
    let dst_frames = ((src_frames as u128 * u128::from(dst_rate) + u128::from(src_rate / 2))
        / u128::from(src_rate))
    .max(1) as usize;
    let mut out = Vec::with_capacity(dst_frames * channels);
    let ratio = f64::from(src_rate) / f64::from(dst_rate);
    for i in 0..dst_frames {
        let pos = i as f64 * ratio;
        let idx = (pos.floor() as usize).min(src_frames - 1);
        let next = (idx + 1).min(src_frames - 1);
        let frac = (pos - idx as f64) as f32;
        for ch in 0..channels {
            let a = input[idx * channels + ch];
            let b = input[next * channels + ch];
            out.push(a + (b - a) * frac);
        }
    }
    out
}

enum AudioTrackEncoder {
    Pcm {
        depth: PcmDepth,
        sample_rate: u32,
        channels: u16,
    },
    Alac {
        encoder: AlacStreamEncoder,
        sample_rate: u32,
        channels: u16,
    },
    Aac {
        encoder: AacPcmStream,
        src_rate: u32,
        dst_rate: u32,
        channels: u16,
    },
    Ac3 {
        encoder: Box<Ac3StreamEncoder>,
        src_rate: u32,
        dst_rate: u32,
        channels: u16,
    },
}

impl AudioTrackEncoder {
    fn sample_rate(&self) -> u32 {
        match self {
            Self::Pcm { sample_rate, .. } | Self::Alac { sample_rate, .. } => *sample_rate,
            Self::Aac { dst_rate, .. } | Self::Ac3 { dst_rate, .. } => *dst_rate,
        }
    }

    fn channels(&self) -> u16 {
        match self {
            Self::Pcm { channels, .. }
            | Self::Alac { channels, .. }
            | Self::Aac { channels, .. }
            | Self::Ac3 { channels, .. } => *channels,
        }
    }

    fn is_exact_frame_count(&self) -> bool {
        matches!(self, Self::Pcm { .. } | Self::Alac { .. })
    }
}

enum ContainerOut {
    Mp4(Mp4Writer),
    Mkv {
        writer: MkvWriter,
        audio_track_numbers: Vec<u64>,
    },
}

pub(super) struct Writer {
    pub clip: Clip,
    out: ContainerOut,
    stage: Stage,
    crop: Crop,
    video_encoder: VideoEncoder,
    audio_encoders: Vec<AudioTrackEncoder>,
    written_audio_ticks: Vec<u64>,
    topology: ComputeTopology,
    durations: memory_budget::AccountedVec<u32>,
    _workspace: BudgetLease,
}

fn source_pcm_depth(spec: &AudioTrackSpec) -> PcmDepth {
    match spec.codec {
        AudioCodec::Pcm { depth } => depth,
        _ => PcmDepth::Float32,
    }
}

impl Writer {
    pub fn open(
        dir: &Path,
        settings: &Settings,
        format: &Format,
        start: u64,
        event: u64,
    ) -> R<Self> {
        let crop = crop(settings, format)?;
        let (width, height) = (crop.w, crop.h);
        let ext = settings.container.extension();
        let path = dir.join(format!("{}-{start}.{ext}", settings.prefix));
        let (stage, file) = Stage::create(dir, ext)?;
        let out_depth = settings.resolve_output_depth(format.bit_depth);
        // ISO/IEC 14496-12 §8.4.2 / §8.6.1.2: timescale and sample delta are >= 1 tick;
        // nominal header fps >= 1 is immediately overridden by set_picture_rate.
        let fps_f64 = f64::from(format.scale) / f64::from(format.delta.max(1));
        let rounded_fps = fps_f64.round().max(1.0) as u32;
        let topology = ComputeTopology::discover(
            if settings.yolo {
                MemoryPolicy::Yolo
            } else {
                crate::media_pipeline::active_memory_policy()
            },
            false,
        );

        let (video_encoder, workspace_bytes, fourcc, cfg_fourcc, cfg_bytes, mkv_video_codec_id) =
            match settings.video_codec {
                VideoCodec::H264 => {
                    let bitrate = match settings.rate_control {
                        RateControl::Vbr | RateControl::Cbr => settings.video_bitrate_kbps,
                        _ => 0,
                    };
                    let mut cfg = H264EncoderConfig::new_rational(
                        width,
                        height,
                        format.scale,
                        format.delta,
                        bitrate,
                    );
                    cfg.rate_control = rate_control_mode(settings);
                    cfg.max_bitrate_kbps =
                        (settings.max_bitrate_kbps > 0).then_some(settings.max_bitrate_kbps);
                    cfg.all_intra = settings.keyframe_interval <= 1;
                    cfg.keyframe_interval = settings.keyframe_interval.max(1);
                    if let Some((prim, transfer, matrix, full)) = format.color {
                        cfg.color_primaries = prim.try_into().ok();
                        cfg.transfer_characteristics = transfer.try_into().ok();
                        cfg.matrix_coefficients = matrix.try_into().ok();
                        cfg.full_range = full;
                    }
                    let work = RealH264Encoder::streaming_working_bytes(&cfg, &topology)?;
                    let encoder = RealH264Encoder::with_config(cfg);
                    let avcc = encoder.avcc_record();
                    (
                        VideoEncoder::H264 {
                            encoder,
                            keyframe_interval: settings.keyframe_interval,
                            frame_idx: 0,
                        },
                        work,
                        *b"avc1",
                        *b"avcC",
                        avcc,
                        "V_MPEG4/ISO/AVC",
                    )
                }
                VideoCodec::Hevc => {
                    let (target_chroma, chroma_subsampling) = hevc_chroma(format.chroma);
                    let color = color_metadata(format.color);
                    let target_kbps = match settings.rate_control {
                        RateControl::Vbr | RateControl::Cbr => settings.video_bitrate_kbps,
                        _ => settings.video_bitrate_kbps.max(1),
                    };
                    let max_kbps =
                        (settings.max_bitrate_kbps > 0).then_some(settings.max_bitrate_kbps);
                    let encoder = HevcPrecisionIntraEncoder::with_rate_control(
                        width,
                        height,
                        (format.scale, format.delta),
                        out_depth,
                        chroma_subsampling,
                        color,
                        target_kbps,
                        max_kbps,
                        rate_control_mode(settings),
                    )?;
                    let hvcc = encoder.hvcc();
                    let work = (width * height * 8) as u64;
                    (
                        VideoEncoder::Hevc {
                            encoder: Box::new(encoder),
                            bit_depth: out_depth,
                            target_chroma,
                            chroma_subsampling,
                            color,
                        },
                        work,
                        *b"hvc1",
                        *b"hvcC",
                        hvcc,
                        "V_MPEGH/ISO/HEVC",
                    )
                }
                VideoCodec::Av1 => {
                    let q = av1_base_q_idx(settings)?;
                    let encoder = Av1SoftwareEncoder::new(width, height, out_depth, q, 1, 1)?;
                    let av1c = encoder.av1c_record().to_vec();
                    let work = (width * height * 8) as u64;
                    (
                        VideoEncoder::Av1 {
                            encoder: Box::new(encoder),
                            bit_depth: out_depth,
                            keyframe_interval: settings.keyframe_interval,
                            frame_idx: 0,
                        },
                        work,
                        *b"av01",
                        *b"av1C",
                        av1c,
                        "V_AV1",
                    )
                }
                VideoCodec::ProRes => {
                    let is_444 = format.chroma == YuvChromaFormat::Yuv444;
                    let profile = if is_444 {
                        ProResProfile::ProRes4444
                    } else {
                        ProResProfile::Hq422
                    };
                    let mut encoder = ProResEncoder::new(width, height, profile)?;
                    encoder.qscale = mezzanine_qscale(settings, PRORES_MAX_QSCALE)?;
                    // ITU-T H.273 / SMPTE RDD 36 stores CICP color fields as 8-bit unsigned codes (0..=255).
                    if let Some((prim, transfer, matrix, _)) = format.color {
                        if let Ok(v) = u8::try_from(prim) {
                            encoder.color_primaries = v;
                        }
                        if let Ok(v) = u8::try_from(transfer) {
                            encoder.transfer_characteristics = v;
                        }
                        if let Ok(v) = u8::try_from(matrix) {
                            encoder.matrix_coefficients = v;
                        }
                    }
                    let work = (width * height * 8) as u64;
                    (
                        VideoEncoder::ProRes {
                            encoder: Box::new(encoder),
                            is_444,
                        },
                        work,
                        profile.fourcc(),
                        [0; 4],
                        Vec::new(),
                        "V_QUICKTIME",
                    )
                }
                VideoCodec::Dnxhr => {
                    let is_444 = format.chroma == YuvChromaFormat::Yuv444;
                    let profile = if is_444 {
                        DnxhrProfile::Rgb444
                    } else if out_depth >= 10 {
                        DnxhrProfile::Hqx
                    } else {
                        DnxhrProfile::Hq
                    };
                    let mut encoder = DnxhrEncoder::new(width, height, profile)?;
                    encoder.qscale = mezzanine_qscale(settings, DNXHR_MAX_QSCALE)?;
                    let work = (width * height * 8) as u64;
                    (
                        VideoEncoder::Dnxhr {
                            encoder: Box::new(encoder),
                            bit_depth: profile.bit_depth(),
                            is_444,
                        },
                        work,
                        *b"AVdn",
                        [0; 4],
                        Vec::new(),
                        "V_MS/VFW/FOURCC",
                    )
                }
                VideoCodec::Ffv1 => {
                    let encoder = Ffv1Encoder::new(width, height, out_depth)?;
                    let glbl = encoder.configuration_record().to_vec();
                    let work = (width * height * 8) as u64;
                    (
                        VideoEncoder::Ffv1 {
                            encoder: Box::new(encoder),
                            bit_depth: out_depth,
                        },
                        work,
                        *b"FFV1",
                        *b"glbl",
                        glbl,
                        "V_FFV1",
                    )
                }
            };

        let workspace = BudgetLease::reserve(
            "live_highlight_clips:encoder",
            workspace_bytes,
            settings.yolo,
        )?;

        let mut audio_encoders = Vec::with_capacity(format.audio.len());
        let mut mp4_audio_specs = Vec::with_capacity(format.audio.len());
        let mut mkv_audio_specs = Vec::with_capacity(format.audio.len());

        for (idx, sound) in format.audio.iter().enumerate() {
            let src_rate = sound.spec.sample_rate;
            let ch = sound.spec.channels;
            match settings.audio_codec {
                AudioFormat::Pcm
                | AudioFormat::Pcm16
                | AudioFormat::Pcm24
                | AudioFormat::PcmF32 => {
                    let depth = match settings.audio_codec {
                        AudioFormat::Pcm => source_pcm_depth(&sound.spec),
                        AudioFormat::Pcm16 => PcmDepth::Bits16,
                        AudioFormat::Pcm24 => PcmDepth::Bits24,
                        AudioFormat::PcmF32 => PcmDepth::Float32,
                        _ => unreachable!(),
                    };
                    let spec = AudioTrackSpec::pcm(
                        sound.spec.name.clone(),
                        sound.spec.language_iso639_2,
                        src_rate,
                        ch,
                        depth,
                    );
                    let mkv_codec = match depth {
                        PcmDepth::Float32 | PcmDepth::Float64 => "A_PCM/FLOAT/IEEE",
                        _ => "A_PCM/INT/LIT",
                    };
                    mp4_audio_specs.push((spec, sound.enabled));
                    mkv_audio_specs.push(MkvTrackSpec {
                        track_number: (idx + 2) as u64,
                        codec_id: mkv_codec.into(),
                        codec_private: Vec::new(),
                        language: sound.spec.language_iso639_2,
                        name: sound.spec.name.clone(),
                        default_track: sound.enabled,
                        kind: MkvTrackKind::AudioPcm {
                            sample_rate: src_rate,
                            channels: ch,
                            bit_depth: depth.bits(),
                        },
                    });
                    audio_encoders.push(AudioTrackEncoder::Pcm {
                        depth,
                        sample_rate: src_rate,
                        channels: ch,
                    });
                }
                AudioFormat::Alac => {
                    let enc = AlacStreamEncoder::new(src_rate, usize::from(ch))?;
                    let cookie = enc.magic_cookie();
                    let spec = AudioTrackSpec::alac(
                        sound.spec.name.clone(),
                        sound.spec.language_iso639_2,
                        src_rate,
                        ch,
                        cookie.clone(),
                    );
                    mp4_audio_specs.push((spec, sound.enabled));
                    mkv_audio_specs.push(MkvTrackSpec {
                        track_number: (idx + 2) as u64,
                        codec_id: "A_ALAC".into(),
                        codec_private: cookie,
                        language: sound.spec.language_iso639_2,
                        name: sound.spec.name.clone(),
                        default_track: sound.enabled,
                        kind: MkvTrackKind::Audio {
                            sample_rate: src_rate,
                            channels: ch,
                        },
                    });
                    audio_encoders.push(AudioTrackEncoder::Alac {
                        encoder: enc,
                        sample_rate: src_rate,
                        channels: ch,
                    });
                }
                AudioFormat::Aac => {
                    // ISO/IEC 14496-3 Table 1.19 channelConfiguration 1..=7 supports 1,2,3,4,5,6,8 channels.
                    if !matches!(ch, 1 | 2 | 3 | 4 | 5 | 6 | 8) {
                        return Err(format!(
                            "AAC-LC supports 1, 2, 3, 4, 5, 6 or 8 channels, got {ch}"
                        ));
                    }
                    let dst_rate = AacEncoder::nearest_sample_rate(src_rate);
                    let enc = AacEncoder::new(dst_rate, ch, settings.audio_bitrate_kbps);
                    let asc = enc.audio_specific_config();
                    let stream = AacPcmStream::new(enc);
                    let spec = AudioTrackSpec::aac(
                        sound.spec.name.clone(),
                        sound.spec.language_iso639_2,
                        dst_rate,
                        ch,
                        asc,
                    );
                    mp4_audio_specs.push((spec, sound.enabled));
                    mkv_audio_specs.push(MkvTrackSpec {
                        track_number: (idx + 2) as u64,
                        codec_id: "A_AAC".into(),
                        codec_private: asc.to_vec(),
                        language: sound.spec.language_iso639_2,
                        name: sound.spec.name.clone(),
                        default_track: sound.enabled,
                        kind: MkvTrackKind::Audio {
                            sample_rate: dst_rate,
                            channels: ch,
                        },
                    });
                    audio_encoders.push(AudioTrackEncoder::Aac {
                        encoder: stream,
                        src_rate,
                        dst_rate,
                        channels: ch,
                    });
                }
                AudioFormat::Ac3 => {
                    let enc = Ac3StreamEncoder::new(
                        src_rate,
                        usize::from(ch),
                        settings.audio_bitrate_kbps,
                    )?;
                    let dst_rate = enc.sample_rate();
                    let spec = AudioTrackSpec::ac3(
                        sound.spec.name.clone(),
                        sound.spec.language_iso639_2,
                        dst_rate,
                        ch,
                    );
                    mp4_audio_specs.push((spec, sound.enabled));
                    mkv_audio_specs.push(MkvTrackSpec {
                        track_number: (idx + 2) as u64,
                        codec_id: "A_AC3".into(),
                        codec_private: Vec::new(),
                        language: sound.spec.language_iso639_2,
                        name: sound.spec.name.clone(),
                        default_track: sound.enabled,
                        kind: MkvTrackKind::Audio {
                            sample_rate: dst_rate,
                            channels: ch,
                        },
                    });
                    audio_encoders.push(AudioTrackEncoder::Ac3 {
                        encoder: Box::new(enc),
                        src_rate,
                        dst_rate,
                        channels: ch,
                    });
                }
            }
        }

        let out = match settings.container {
            Container::Mov | Container::Mp4 => {
                let mut writer = Mp4Writer::create_with_file(
                    &stage.0,
                    file,
                    width as u32,
                    height as u32,
                    rounded_fps,
                    &MediaTags::default(),
                    &[],
                )?;
                writer.set_brand(if settings.container == Container::Mov {
                    Mp4Brand::QuickTime
                } else {
                    Mp4Brand::Isom
                });
                writer.set_yolo(settings.yolo)?;
                writer.set_picture_rate(format.scale, format.delta)?;
                if &fourcc == b"avc1" {
                    writer.set_video_config(cfg_bytes);
                } else {
                    writer.set_video_codec(fourcc, cfg_fourcc, cfg_bytes);
                }
                if let Some((p, t, m, r)) = format.color {
                    writer.set_color_info(p, t, m, r);
                }
                if let Some(icc) = &format.icc {
                    writer.set_color_icc(icc.clone());
                }
                writer.set_hdr_boxes(format.hdr.clone());
                for (spec, enabled) in mp4_audio_specs {
                    let track = writer.add_audio(spec);
                    writer.set_audio_default(track, enabled);
                }
                ContainerOut::Mp4(writer)
            }
            Container::Mkv => {
                let default_duration_ns =
                    (u64::from(format.delta) * 1_000_000_000) / u64::from(format.scale.max(1));
                let mut tracks = Vec::with_capacity(1 + mkv_audio_specs.len());
                tracks.push(MkvTrackSpec {
                    track_number: 1,
                    codec_id: mkv_video_codec_id.into(),
                    codec_private: cfg_bytes,
                    language: *b"und",
                    name: "Video".into(),
                    default_track: true,
                    kind: MkvTrackKind::Video {
                        width: width as u32,
                        height: height as u32,
                        default_duration_ns,
                        colour: mkv_colour(format.color),
                        bits_per_channel: out_depth,
                    },
                });
                let audio_track_numbers = mkv_audio_specs.iter().map(|t| t.track_number).collect();
                tracks.extend(mkv_audio_specs);
                let writer = MkvWriter::streaming(file, "", &tracks)?;
                ContainerOut::Mkv {
                    writer,
                    audio_track_numbers,
                }
            }
        };

        let clip = Clip {
            path,
            start,
            end: start,
            first_event: event,
            last_event: event,
            events: 0,
            peak_audio: 0.0,
            peak_visual: 0.0,
            width,
            height,
            frames: 0,
            audio_frames: vec![0; format.audio.len()],
            bytes: 0,
            container: settings.container,
            video_codec: settings.video_codec,
            rate_control: settings.rate_control,
            audio_codec: settings.audio_codec,
            bit_depth: out_depth,
        };
        Ok(Self {
            clip,
            out,
            stage,
            crop,
            video_encoder,
            audio_encoders,
            written_audio_ticks: vec![0; format.audio.len()],
            topology,
            durations: memory_budget::AccountedVec::new(
                "live_highlight_clips:durations",
                settings.yolo,
            ),
            _workspace: workspace,
        })
    }

    fn write_audio_packet(&mut self, index: usize, payload: &[u8], dur_ticks: u32) -> R<()> {
        match &mut self.out {
            ContainerOut::Mp4(writer) => {
                writer.write_audio_sample_with_duration(index, payload, dur_ticks)?;
            }
            ContainerOut::Mkv {
                writer,
                audio_track_numbers,
            } => {
                let rate = self.audio_encoders[index].sample_rate();
                // RFC 9559 Matroska TimestampScale = 1_000_000 ns (1 ms/tick): minimum non-zero block duration is 1 ms.
                let pts_ms = rescale(self.written_audio_ticks[index], rate, 1000);
                let dur_ms = rescale(u64::from(dur_ticks), rate, 1000).max(1);
                writer.write_block_with_duration(
                    audio_track_numbers[index],
                    pts_ms,
                    Some(dur_ms),
                    true,
                    payload,
                )?;
            }
        }
        self.written_audio_ticks[index] += u64::from(dur_ticks);
        Ok(())
    }

    pub fn append(&mut self, format: &Format, p: &Picture) -> R<()> {
        if p.start != self.clip.end {
            return Err("Missing picture in highlight interval".into());
        }
        let pts_us = rescale(p.start - self.clip.start, format.scale, 1_000_000);
        let (sample, keyframe) =
            self.video_encoder
                .encode(&self.topology, &self.crop, format, p, pts_us)?;
        let dur_ticks: u32 = (p.end - p.start)
            .try_into()
            .map_err(|_| "Picture duration overflow")?;
        match &mut self.out {
            ContainerOut::Mp4(writer) => {
                writer.write_video_sample(&sample, keyframe)?;
            }
            ContainerOut::Mkv { writer, .. } => {
                // RFC 9559 Matroska TimestampScale = 1_000_000 ns (1 ms/tick): minimum non-zero block duration is 1 ms.
                let pts_ms = rescale(p.start - self.clip.start, format.scale, 1000);
                let dur_ms = rescale(p.end - p.start, format.scale, 1000).max(1);
                writer.write_block_with_duration(1, pts_ms, Some(dur_ms), keyframe, &sample)?;
            }
        }
        self.durations.push(dur_ticks)?;

        for (i, samples) in p.audio.iter().enumerate() {
            let ch = usize::from(self.audio_encoders[i].channels());
            if ch == 0 || samples.len() % ch != 0 {
                return Err("Audio samples are not aligned to channel count".into());
            }
            let src_frames = (samples.len() / ch) as u64;
            self.clip.audio_frames[i] += src_frames;
            if samples.is_empty() {
                continue;
            }
            let packets: Vec<(Vec<u8>, u32)> = match &mut self.audio_encoders[i] {
                AudioTrackEncoder::Pcm { depth, .. } => match &mut self.out {
                    ContainerOut::Mp4(writer) => {
                        writer.write_pcm_samples_f64(i, samples)?;
                        self.written_audio_ticks[i] += src_frames;
                        Vec::new()
                    }
                    ContainerOut::Mkv { .. } => {
                        let mut bytes = Vec::new();
                        encode_mkv_pcm_f64(*depth, samples, &mut bytes);
                        let ticks = u32::try_from(src_frames)
                            .map_err(|_| "Audio frame count exceeds u32 duration ticks")?;
                        vec![(bytes, ticks)]
                    }
                },
                AudioTrackEncoder::Alac { encoder, .. } => {
                    let f32s: Vec<f32> = samples.iter().map(|&s| s as f32).collect();
                    encoder.push_f32(&f32s)?
                }
                AudioTrackEncoder::Aac {
                    encoder,
                    src_rate,
                    dst_rate,
                    channels,
                } => {
                    let raw: Vec<f32> = samples.iter().map(|&s| s as f32).collect();
                    let resampled = if *src_rate != *dst_rate {
                        resample_interleaved_f32(&raw, usize::from(*channels), *src_rate, *dst_rate)
                    } else {
                        raw
                    };
                    encoder
                        .push_f32(&resampled)
                        .into_iter()
                        .map(|f| (f.data, f.samples_per_channel))
                        .collect()
                }
                AudioTrackEncoder::Ac3 {
                    encoder,
                    src_rate,
                    dst_rate,
                    channels,
                } => {
                    let raw: Vec<f32> = samples.iter().map(|&s| s as f32).collect();
                    let resampled = if *src_rate != *dst_rate {
                        resample_interleaved_f32(&raw, usize::from(*channels), *src_rate, *dst_rate)
                    } else {
                        raw
                    };
                    encoder.push_f32(&resampled)?
                }
            };
            for (pkt, dur) in packets {
                self.write_audio_packet(i, &pkt, dur)?;
            }
        }
        self.clip.frames += 1;
        self.clip.end = p.end;
        Ok(())
    }

    pub fn finish(mut self, format: &Format) -> R<(Clip, Stage)> {
        // Flush any buffered samples in compressed audio encoders.
        for i in 0..self.audio_encoders.len() {
            let tail: Vec<(Vec<u8>, u32)> = match &mut self.audio_encoders[i] {
                AudioTrackEncoder::Pcm { .. } => Vec::new(),
                AudioTrackEncoder::Alac { encoder, .. } => encoder.finish()?.into_iter().collect(),
                AudioTrackEncoder::Aac { encoder, .. } => encoder
                    .finish()
                    .into_iter()
                    .map(|f| (f.data, f.samples_per_channel))
                    .collect(),
                AudioTrackEncoder::Ac3 { encoder, .. } => encoder.flush()?,
            };
            for (pkt, dur) in tail {
                self.write_audio_packet(i, &pkt, dur)?;
            }
        }

        let start_ms = rescale(self.clip.start, format.scale, 1000);
        let end_ms = rescale(self.clip.end, format.scale, 1000);
        let chapters: Vec<MarkerSpan> = format
            .chapters
            .iter()
            .filter(|c| c.start_ms < end_ms && c.end_ms > start_ms)
            .cloned()
            .map(|mut c| {
                c.start_ms = c.start_ms.saturating_sub(start_ms);
                c.end_ms = c.end_ms.min(end_ms) - start_ms;
                c
            })
            .collect();

        match self.out {
            ContainerOut::Mp4(mut writer) => {
                writer.set_chapters(chapters);
                writer.set_video_durations(&self.durations)?;
                writer.finish()?;
                let tracks = mp4::read_tracks_budgeted(
                    &self.stage.0,
                    self.topology.memory.policy == MemoryPolicy::Yolo,
                )?;
                let video = tracks
                    .tracks()
                    .iter()
                    .find(|t| t.is_video())
                    .ok_or("Missing clip picture track")?;
                let audio = tracks
                    .tracks()
                    .iter()
                    .filter(|t| t.is_audio())
                    .collect::<Vec<_>>();
                if video.width as usize != self.clip.width
                    || video.height as usize != self.clip.height
                    || video.sample_durations.as_slice() != &*self.durations
                    || video.timescale != format.scale
                    || audio.len() != format.audio.len()
                    || audio.iter().enumerate().any(|(i, t)| {
                        let expected_ticks = if self.audio_encoders[i].is_exact_frame_count() {
                            self.clip.audio_frames[i]
                        } else {
                            self.written_audio_ticks[i]
                        };
                        t.duration_ticks != expected_ticks
                            || t.channels != self.audio_encoders[i].channels()
                            || t.sample_rate != self.audio_encoders[i].sample_rate()
                            || t.enabled != format.audio[i].enabled
                    })
                {
                    return Err(
                        "Highlight playback tracks differ from the selected interval".into(),
                    );
                }
            }
            ContainerOut::Mkv { writer, .. } => {
                // RFC 9559 Matroska TimestampScale = 1_000_000 ns (1 ms/tick): minimum non-zero segment duration is 1 ms.
                let total_ms = end_ms.saturating_sub(start_ms).max(1);
                writer.finish_with_chapters(Some(total_ms), &chapters)?;
                let yolo = self.topology.memory.policy == MemoryPolicy::Yolo;
                let header = mkv::read_mkv_stream_header(&self.stage.0, yolo)?;
                let video = header
                    .tracks
                    .iter()
                    .find(|t| t.track_type == 1)
                    .ok_or("Missing clip picture track")?;
                let mut cursor = mkv::MkvBlockCursor::new(&header);
                let verify_file = File::open(&self.stage.0).map_err(|e| e.to_string())?;
                let mut verify_reader = std::io::BufReader::new(verify_file);
                let mut video_blocks = 0u64;
                while cursor
                    .next_block(&mut verify_reader, Some(video.track_number))?
                    .is_some()
                {
                    video_blocks = video_blocks.saturating_add(1);
                }
                let audio: Vec<_> = header.tracks.iter().filter(|t| t.track_type == 2).collect();
                if video.width as usize != self.clip.width
                    || video.height as usize != self.clip.height
                    || video_blocks != self.clip.frames
                    || audio.len() != format.audio.len()
                    || audio.iter().enumerate().any(|(i, t)| {
                        let depth_mismatch = match self.audio_encoders[i] {
                            AudioTrackEncoder::Pcm { depth, .. } => {
                                t.bit_depth != u64::from(depth.bits())
                            }
                            _ => false,
                        };
                        depth_mismatch
                            || t.channels != self.audio_encoders[i].channels()
                            || t.sample_rate != self.audio_encoders[i].sample_rate()
                            || t.default_track != format.audio[i].enabled
                    })
                {
                    return Err(
                        "Highlight playback tracks differ from the selected interval".into(),
                    );
                }
            }
        }

        self.clip.bytes = fs::metadata(&self.stage.0)
            .map_err(|e| e.to_string())?
            .len();
        Ok((self.clip, self.stage))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RawPcmFormat {
    UInt8,
    Int16 { little_endian: bool },
    Int24 { little_endian: bool },
    Int32 { little_endian: bool },
    Float32 { little_endian: bool },
    Float64 { little_endian: bool },
}

enum Decoder {
    Pcm(PcmFormat),
    RawPcm(RawPcmFormat),
    Aac(Box<AacLcStreamDecoder>),
    Ac3(Box<Ac3StreamDecoder>),
    Alac(AlacStreamDecoder),
    Flac { header: Vec<u8> },
    Opus(Box<OpusMultistreamDecoder>),
    Mp2(Box<Mp2Decoder>),
    Mp3,
}

fn decode_flac_header(raw: &[u8]) -> R<Vec<u8>> {
    if raw.len() >= 42 && &raw[..4] == b"fLaC" {
        Ok(raw.to_vec())
    } else if raw.len() >= 38 {
        let mut header = Vec::with_capacity(4 + raw.len());
        header.extend_from_slice(b"fLaC");
        header.extend_from_slice(raw);
        Ok(header)
    } else if raw.len() >= 34 {
        Ok(raw.to_vec())
    } else {
        Err("FLAC codec header is truncated".into())
    }
}

fn normalize_alac_cookie(raw: &[u8]) -> &[u8] {
    if raw.len() >= 36 && &raw[4..8] == b"alac" {
        &raw[12..36]
    } else if raw.len() >= 28 && &raw[..4] == b"\0\0\0\0" {
        &raw[4..28]
    } else {
        raw
    }
}

// Keep only the current decoded sound packet. Boundaries use absolute sample
// indices so fractional frame rates cannot accumulate rounding errors.
struct Sound<'a> {
    track: &'a Mp4Track,
    decoder: Decoder,
    packet: usize,
    offset: u64,
    data: Vec<f64>,
    delay: i128,
}

fn delay(track: &Mp4Track, rate: u32) -> i128 {
    if track.start_delay_timescale != 0 {
        rescale(track.start_delay_ticks, track.start_delay_timescale, rate).into()
    } else {
        rescale(track.start_delay_ms, 1000, rate).into()
    }
}

impl<'a> Sound<'a> {
    fn new(t: &'a Mp4Track, video: &Mp4Track) -> R<(Self, SoundFormat)> {
        let (rate, channels) = (t.sample_rate, t.channels as usize);
        if channels == 0 || rate == 0 || t.timescale == 0 {
            return Err("Invalid highlight audio clock or channels".into());
        }
        let (decoder, depth) = if let Some(pcm) = t.pcm {
            (Decoder::Pcm(pcm), pcm.depth)
        } else {
            let dec = match t.codec.as_str() {
                "mp4a" => {
                    let (hz, ch) =
                        crate::media_pipeline::aac_lc::validate_aac_lc_config(t.aac_config())?;
                    if (hz, ch) != (rate, t.channels) {
                        return Err("Inconsistent AAC configuration".into());
                    }
                    Decoder::Aac(Box::new(AacLcStreamDecoder::new(channels, rate)?))
                }
                "ac-3" => Decoder::Ac3(Box::new(Ac3StreamDecoder::new())),
                "alac" => {
                    let dec = AlacStreamDecoder::new(normalize_alac_cookie(&t.alac_cookie))?;
                    if (dec.sample_rate(), dec.channels()) != (rate, channels) {
                        return Err("Inconsistent lossless audio configuration".into());
                    }
                    Decoder::Alac(dec)
                }
                "fLaC" => Decoder::Flac {
                    header: decode_flac_header(&t.avcc_record)?,
                },
                ".mp2" => Decoder::Mp2(Box::new(Mp2Decoder::new())),
                ".mp3" => Decoder::Mp3,
                "Opus" => Decoder::Opus(Box::new(OpusMultistreamDecoder::new(channels))),
                other => return Err(format!("Unsupported highlight audio codec {other}")),
            };
            (dec, PcmDepth::Float32)
        };
        let spec = AudioTrackSpec::pcm(t.name.clone(), t.language, rate, t.channels, depth);
        let delay = delay(t, rate)
            - delay(video, rate)
            - i128::from(rescale(t.media_start, t.timescale, rate));
        Ok((
            Self {
                track: t,
                decoder,
                packet: 0,
                offset: 0,
                data: Vec::new(),
                delay,
            },
            SoundFormat {
                spec,
                enabled: t.enabled,
            },
        ))
    }

    fn read(
        &mut self,
        file: &mut File,
        start: u64,
        end: u64,
        scale: u32,
        cancel: &AtomicBool,
    ) -> R<Vec<f64>> {
        let t = self.track;
        let ch = t.channels as usize;
        let from = rescale(start, scale, t.sample_rate);
        let until = rescale(end, scale, t.sample_rate);
        let count = usize::try_from(until - from)
            .ok()
            .and_then(|n| n.checked_mul(ch))
            .ok_or("Audio size overflow")?;
        let mut samples = Vec::new();
        samples
            .try_reserve_exact(count)
            .map_err(|e| e.to_string())?;
        samples.resize(count, 0.0);
        let mut pos = i128::from(from) - self.delay;
        let stop = i128::from(until) - self.delay;
        while pos < stop {
            check_cancel(cancel)?;
            let current = i128::from(self.offset);
            let next = current + (self.data.len() / ch) as i128;
            if pos < current {
                pos = current;
                continue;
            }
            if pos < next {
                let first = (pos - current) as usize * ch;
                let dst = (pos + self.delay - i128::from(from)) as usize * ch;
                let n = (next.min(stop) - pos) as usize * ch;
                samples[dst..dst + n].copy_from_slice(&self.data[first..first + n]);
                pos = next;
                continue;
            }
            if self.packet == t.sizes.len() {
                break;
            }
            self.offset = next.try_into().map_err(|_| "Audio timestamp overflow")?;
            self.data.clear();
            let bytes = mp4::read_sample(file, t, self.packet)?;
            self.packet += 1;
            decode_audio_packet(&mut self.decoder, &bytes, ch, t.sample_rate, &mut self.data)?;
            if self.data.is_empty()
                || self.data.len() % ch != 0
                || self.data.iter().any(|s| !s.is_finite())
            {
                return Err("Invalid audio packet in recording".into());
            }
        }
        Ok(samples)
    }
}

fn encode_mkv_pcm_f64(depth: PcmDepth, samples: &[f64], out: &mut Vec<u8>) {
    match depth {
        PcmDepth::Float64 => {
            out.reserve(samples.len() * 8);
            for &s in samples {
                out.extend_from_slice(&s.to_le_bytes());
            }
        }
        PcmDepth::Float32 => {
            out.reserve(samples.len() * 4);
            for &s in samples {
                out.extend_from_slice(&(s as f32).to_le_bytes());
            }
        }
        PcmDepth::Bits24 => {
            // Signed 24-bit two's-complement range [-2^23, 2^23 - 1] preserves exact round-trip.
            out.reserve(samples.len() * 3);
            for &s in samples {
                let v = ((s * 8_388_608.0).round() as i64).clamp(-8_388_608, 8_388_607) as i32;
                let b = v.to_le_bytes();
                out.extend_from_slice(&b[..3]);
            }
        }
        PcmDepth::Bits16 => {
            // Signed 16-bit two's-complement range [-2^15, 2^15 - 1] preserves exact round-trip.
            out.reserve(samples.len() * 2);
            for &s in samples {
                let v = ((s * 32_768.0).round() as i64).clamp(-32_768, 32_767) as i16;
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
}

fn decode_raw_pcm_f64(
    format: RawPcmFormat,
    bytes: &[u8],
    channels: usize,
    out: &mut Vec<f64>,
) -> R<()> {
    let bps = match format {
        RawPcmFormat::UInt8 => 1usize,
        RawPcmFormat::Int16 { .. } => 2,
        RawPcmFormat::Int24 { .. } => 3,
        RawPcmFormat::Int32 { .. } | RawPcmFormat::Float32 { .. } => 4,
        RawPcmFormat::Float64 { .. } => 8,
    };
    let stride = bps.saturating_mul(channels);
    if stride == 0 || bytes.len() % stride != 0 {
        return Err("Unaligned Matroska PCM audio block".into());
    }
    out.reserve(bytes.len() / bps);
    match format {
        // RFC 9559 / Matroska Codec Mappings: 8-bit integer PCM is unsigned [0..=255].
        RawPcmFormat::UInt8 => {
            for &b in bytes {
                out.push((f64::from(b) - 128.0) / 128.0);
            }
        }
        RawPcmFormat::Int16 { little_endian } => {
            for c in bytes.chunks_exact(2) {
                let v = if little_endian {
                    i16::from_le_bytes([c[0], c[1]])
                } else {
                    i16::from_be_bytes([c[0], c[1]])
                };
                out.push(f64::from(v) / 32_768.0);
            }
        }
        RawPcmFormat::Int24 { little_endian } => {
            for c in bytes.chunks_exact(3) {
                let raw = if little_endian {
                    i32::from_le_bytes([0, c[0], c[1], c[2]]) >> 8
                } else {
                    i32::from_be_bytes([c[0], c[1], c[2], 0]) >> 8
                };
                out.push(f64::from(raw) / 8_388_608.0);
            }
        }
        RawPcmFormat::Int32 { little_endian } => {
            for c in bytes.chunks_exact(4) {
                let v = if little_endian {
                    i32::from_le_bytes([c[0], c[1], c[2], c[3]])
                } else {
                    i32::from_be_bytes([c[0], c[1], c[2], c[3]])
                };
                out.push(f64::from(v) / 2_147_483_648.0);
            }
        }
        RawPcmFormat::Float32 { little_endian } => {
            for c in bytes.chunks_exact(4) {
                let v = if little_endian {
                    f32::from_le_bytes([c[0], c[1], c[2], c[3]])
                } else {
                    f32::from_be_bytes([c[0], c[1], c[2], c[3]])
                };
                out.push(f64::from(v));
            }
        }
        RawPcmFormat::Float64 { little_endian } => {
            for c in bytes.chunks_exact(8) {
                let arr: [u8; 8] = c.try_into().unwrap();
                let v = if little_endian {
                    f64::from_le_bytes(arr)
                } else {
                    f64::from_be_bytes(arr)
                };
                out.push(v);
            }
        }
    }
    Ok(())
}

fn decode_audio_packet(
    decoder: &mut Decoder,
    bytes: &[u8],
    channels: usize,
    sample_rate: u32,
    out: &mut Vec<f64>,
) -> R<()> {
    let mut pcm = Vec::new();
    match decoder {
        Decoder::Pcm(format) => format.decode_f64(bytes, channels, out)?,
        Decoder::RawPcm(format) => decode_raw_pcm_f64(*format, bytes, channels, out)?,
        Decoder::Aac(d) => {
            d.decode_frame(bytes, &mut pcm)?;
            out.extend(pcm.into_iter().map(f64::from));
        }
        Decoder::Ac3(d) => {
            d.decode_chunk(bytes, &mut pcm)?;
            if d.sample_rate() != Some(sample_rate) || d.channels() != Some(channels) {
                return Err("Inconsistent AC-3 configuration".into());
            }
            out.extend(pcm.into_iter().map(f64::from));
        }
        Decoder::Alac(d) => {
            d.decode_packet(bytes, &mut pcm)?;
            out.extend(pcm.into_iter().map(f64::from));
        }
        Decoder::Flac { header } => {
            let track = flac::decode_flac_packets(header, &[bytes.to_vec()])?;
            if track.channels != channels || track.sample_rate != sample_rate {
                return Err("Inconsistent FLAC configuration".into());
            }
            out.extend(track.samples.into_iter().map(f64::from));
        }
        Decoder::Opus(d) => {
            let i16s = d.decode_frame(bytes)?;
            out.extend(i16s.into_iter().map(|s| f64::from(s) / 32768.0));
        }
        Decoder::Mp2(d) => {
            d.decode_frame(bytes, &mut pcm)?;
            out.extend(pcm.into_iter().map(f64::from));
        }
        Decoder::Mp3 => {
            let track = mpeg_audio::decode_mpeg_audio(bytes)?;
            out.extend(track.samples.into_iter().map(f64::from));
        }
    }
    Ok(())
}

fn decoded_frame_to_planes(
    frame: DecodedYuvFrame,
) -> R<(usize, usize, u8, YuvChromaFormat, Planes)> {
    let depth = frame.bit_depth();
    let chroma = frame.chroma_format;
    if depth > 8 {
        if let Some(hbd) = frame.high_bit_depth {
            return Ok((
                frame.width,
                frame.height,
                hbd.bit_depth,
                chroma,
                Planes::U16 {
                    y: hbd.y,
                    u: hbd.u,
                    v: hbd.v,
                },
            ));
        }
        if !frame.y16.is_empty() {
            return Ok((
                frame.width,
                frame.height,
                depth,
                chroma,
                Planes::U16 {
                    y: frame.y16,
                    u: frame.u16_plane,
                    v: frame.v16_plane,
                },
            ));
        }
    }
    Ok((
        frame.width,
        frame.height,
        8,
        chroma,
        Planes::U8 {
            y: frame.y,
            u: frame.u,
            v: frame.v,
        },
    ))
}

fn vp9_frame_to_decoded(frame: crate::media_pipeline::vp9::Vp9Frame) -> DecodedYuvFrame {
    let chroma = YuvChromaFormat::from_subsampling(
        false,
        frame.subsampling_x != 0,
        frame.subsampling_y != 0,
    );
    if frame.bit_depth > 8 {
        let shift = frame.bit_depth - 8;
        let round = 1u32 << (shift - 1);
        // 8-bit preview plane unsigned sample domain 0..=u8::MAX (255).
        let down = |s: &u16| (((u32::from(*s) + round) >> shift).min(u32::from(u8::MAX))) as u8;
        DecodedYuvFrame {
            width: frame.width,
            height: frame.height,
            bit_depth: frame.bit_depth,
            chroma_format: chroma,
            y: frame.y.iter().map(down).collect(),
            u: frame.u.iter().map(down).collect(),
            v: frame.v.iter().map(down).collect(),
            y16: frame.y.clone(),
            u16_plane: frame.u.clone(),
            v16_plane: frame.v.clone(),
            field_order: crate::media_pipeline::h264::H264FieldOrder::Progressive,
            high_bit_depth: Some(crate::media_pipeline::h264::HighBitDepthPlanes {
                bit_depth: frame.bit_depth,
                y: frame.y,
                u: frame.u,
                v: frame.v,
            }),
        }
    } else {
        DecodedYuvFrame {
            width: frame.width,
            height: frame.height,
            bit_depth: 8,
            chroma_format: chroma,
            // 8-bit unsigned sample domain 0..=u8::MAX (255).
            y: frame
                .y
                .into_iter()
                .map(|v| v.min(u16::from(u8::MAX)) as u8)
                .collect(),
            u: frame
                .u
                .into_iter()
                .map(|v| v.min(u16::from(u8::MAX)) as u8)
                .collect(),
            v: frame
                .v
                .into_iter()
                .map(|v| v.min(u16::from(u8::MAX)) as u8)
                .collect(),
            y16: Vec::new(),
            u16_plane: Vec::new(),
            v16_plane: Vec::new(),
            field_order: crate::media_pipeline::h264::H264FieldOrder::Progressive,
            high_bit_depth: None,
        }
    }
}

fn planar_frame_to_decoded(frame: disc_os_ffi::video_decode::PlanarFrame) -> DecodedYuvFrame {
    use disc_os_ffi::video_decode::Planes as FfiPlanes;
    let w = frame.width as usize;
    let h = frame.height as usize;
    match frame.planes {
        FfiPlanes::Eight { y, u, v } => DecodedYuvFrame::from_8bit_420(
            w,
            h,
            y,
            u,
            v,
            crate::media_pipeline::h264::H264FieldOrder::Progressive,
        ),
        FfiPlanes::Ten { y, u, v } => DecodedYuvFrame::from_ten_bit(
            w,
            h,
            y,
            u,
            v,
            crate::media_pipeline::h264::H264FieldOrder::Progressive,
        ),
    }
}

fn u16_planes_to_decoded(
    width: usize,
    height: usize,
    bit_depth: u8,
    chroma: YuvChromaFormat,
    y: Vec<u16>,
    u: Vec<u16>,
    v: Vec<u16>,
) -> DecodedYuvFrame {
    if bit_depth <= 8 {
        // 8-bit unsigned sample domain 0..=u8::MAX (255).
        return DecodedYuvFrame {
            width,
            height,
            bit_depth: 8,
            chroma_format: chroma,
            y: y.into_iter()
                .map(|s| s.min(u16::from(u8::MAX)) as u8)
                .collect(),
            u: u.into_iter()
                .map(|s| s.min(u16::from(u8::MAX)) as u8)
                .collect(),
            v: v.into_iter()
                .map(|s| s.min(u16::from(u8::MAX)) as u8)
                .collect(),
            y16: Vec::new(),
            u16_plane: Vec::new(),
            v16_plane: Vec::new(),
            field_order: crate::media_pipeline::h264::H264FieldOrder::Progressive,
            high_bit_depth: None,
        };
    }
    let shift = bit_depth - 8;
    let round = 1u32 << (shift - 1);
    // 8-bit preview plane unsigned sample domain 0..=u8::MAX (255).
    let down = |s: &u16| (((u32::from(*s) + round) >> shift).min(u32::from(u8::MAX))) as u8;
    DecodedYuvFrame {
        width,
        height,
        bit_depth,
        chroma_format: chroma,
        y: y.iter().map(down).collect(),
        u: u.iter().map(down).collect(),
        v: v.iter().map(down).collect(),
        y16: y.clone(),
        u16_plane: u.clone(),
        v16_plane: v.clone(),
        field_order: crate::media_pipeline::h264::H264FieldOrder::Progressive,
        high_bit_depth: Some(crate::media_pipeline::h264::HighBitDepthPlanes {
            bit_depth,
            y,
            u,
            v,
        }),
    }
}

/// Replay a saved program through the same clock and detector as a live feed.
pub fn process(source: &Path, output: &Path, settings: Settings, cancel: &AtomicBool) -> R<Report> {
    settings.validate()?;
    check_cancel(cancel)?;
    if !source.is_file() {
        return Err(format!("Missing recording file {}", source.display()));
    }
    if !output.is_dir() {
        return Err(format!("Missing output folder {}", output.display()));
    }
    let _budget = memory_budget::enter_local_config(settings.budget());
    match source::detect(source)? {
        SourceKind::Mp4 => process_mp4(source, output, settings, cancel),
        SourceKind::Matroska => process_mkv(source, output, settings, cancel),
        other => Err(format!(
            "Unsupported highlight container format ({other:?}); use MP4, MOV or Matroska/WebM"
        )),
    }
}

fn process_mp4(source: &Path, output: &Path, settings: Settings, cancel: &AtomicBool) -> R<Report> {
    let tracks = mp4::read_tracks_budgeted(source, settings.yolo)?;
    let tracks = tracks.tracks();
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("Recording has no picture track")?;
    if video.sizes.is_empty() || video.timescale == 0 {
        return Err("Recording has no timed pictures".into());
    }
    let mut pictures = File::open(source).map_err(|e| e.to_string())?;
    let mut audio_file = File::open(source).map_err(|e| e.to_string())?;
    let (mut sound, audio) = tracks
        .iter()
        .filter(|t| t.is_audio())
        .map(|t| Sound::new(t, video))
        .collect::<R<Vec<_>>>()?
        .into_iter()
        .unzip::<_, _, Vec<_>, Vec<_>>();
    let clock = video.presentation_timeline()?;
    let mut chapters = mp4::read_chapters(source)?;
    // The chapter list stores starts only. Its final entry runs to the
    // end of the movie and can also cover the beginning of a later clip.
    if let Some(last) = chapters.last_mut() {
        last.end_ms = rescale(clock.duration_ticks, video.timescale, 1000);
    }
    let yolo = settings.yolo;
    let schedule = settings.schedule()?;
    let mut session: Option<Session> = None;
    let mut pending_audio = Some(audio);
    let mut pending_chapters = Some(chapters);
    let mut pending_settings = Some(settings);
    let mut on_frame = |index: usize, frame: DecodedYuvFrame| -> R<bool> {
        check_cancel(cancel)?;
        let stamp = clock
            .samples
            .get(index)
            .ok_or("Missing picture timestamp")?;
        let start = stamp.pts;
        let end = start
            .checked_add(stamp.duration)
            .ok_or("Picture timestamp overflow")?;
        let (fw, fh, bit_depth, chroma, planes) = decoded_frame_to_planes(frame)?;
        if session.is_none() {
            let format = Format {
                width: fw,
                height: fh,
                bit_depth,
                chroma,
                scale: video.timescale,
                // ISO/IEC 14496-12 §8.6.1.2 stts requires a positive sample_delta >= 1 tick.
                delta: video.sample_delta.max(1),
                audio: pending_audio.take().unwrap_or_default(),
                color: video.color_nclx,
                icc: video.color_icc.clone(),
                hdr: video.hdr_boxes.clone(),
                chapters: pending_chapters.take().unwrap_or_default(),
            };
            let s = pending_settings
                .take()
                .ok_or("Highlight settings already consumed")?;
            session = Some(Session::new(s, output, format, schedule.clone(), false)?);
        }
        let active = session.as_mut().unwrap();
        if (fw, fh, bit_depth, chroma)
            != (
                active.format.width,
                active.format.height,
                active.format.bit_depth,
                active.format.chroma,
            )
        {
            return Err(
                "Highlight input changed picture dimensions, bit depth or chroma format".into(),
            );
        }
        let count = sound
            .iter()
            .try_fold(0usize, |n, s| {
                let frames = rescale(end, video.timescale, s.track.sample_rate)
                    - rescale(start, video.timescale, s.track.sample_rate);
                usize::try_from(frames)
                    .ok()?
                    .checked_mul(s.track.channels as usize)?
                    .checked_add(n)
            })
            .ok_or("Highlight audio size overflow")?;
        let plane_bytes = Planes::byte_len(fw, fh, bit_depth, chroma);
        let lease = Picture::reserve(plane_bytes, count, yolo)?;
        let audio = sound
            .iter_mut()
            .map(|s| s.read(&mut audio_file, start, end, video.timescale, cancel))
            .collect::<R<_>>()?;
        active.push(
            Picture {
                start,
                end,
                planes,
                audio,
                _lease: lease,
            },
            cancel,
        )?;
        Ok(true)
    };
    schedule.run(|| match video.codec.as_str() {
        "avc1" | "avc3" => analysis::stream_ordered_avc_frames_from_software(
            &mut pictures,
            video,
            0,
            &mut on_frame,
        ),
        "hev1" | "hvc1" => video_track::stream_ordered_hevc_frames_from_software(
            &mut pictures,
            video,
            0,
            &mut on_frame,
        ),
        "av01" => video_track::stream_ordered_av1_frames_from_software(
            &mut pictures,
            video,
            0,
            &mut on_frame,
        ),
        "vp09" => {
            let mut dec = Vp9Decoder::new();
            for index in 0..video.sizes.len() {
                let sample = mp4::read_sample(&mut pictures, video, index)?;
                let frame = dec.decode_packet(&sample)?;
                if !on_frame(index, vp9_frame_to_decoded(frame))? {
                    break;
                }
            }
            Ok(())
        }
        "vp08" => {
            for index in 0..video.sizes.len() {
                let sample = mp4::read_sample(&mut pictures, video, index)?;
                let (w, h, y, u, v) = vp8::decode_vp8_keyframe(&sample)?;
                let frame = DecodedYuvFrame::from_8bit_420(
                    w,
                    h,
                    y,
                    u,
                    v,
                    crate::media_pipeline::h264::H264FieldOrder::Progressive,
                );
                if !on_frame(index, frame)? {
                    break;
                }
            }
            Ok(())
        }
        "apco" | "apcs" | "apcn" | "apch" | "ap4h" | "ap4x" => {
            for index in 0..video.sizes.len() {
                let sample = mp4::read_sample(&mut pictures, video, index)?;
                let decoded = mezzanine::decode_prores_frame_4444(&sample)?;
                let chroma = if decoded.is_444 {
                    YuvChromaFormat::Yuv444
                } else {
                    YuvChromaFormat::Yuv422
                };
                let frame = u16_planes_to_decoded(
                    decoded.width,
                    decoded.height,
                    10,
                    chroma,
                    decoded.y,
                    decoded.u,
                    decoded.v,
                );
                if !on_frame(index, frame)? {
                    break;
                }
            }
            Ok(())
        }
        "AVdn" | "AVdh" => {
            for index in 0..video.sizes.len() {
                let sample = mp4::read_sample(&mut pictures, video, index)?;
                let decoded = mezzanine::decode_dnxhr_frame_444(&sample)?;
                let chroma = if decoded.is_444 {
                    YuvChromaFormat::Yuv444
                } else {
                    YuvChromaFormat::Yuv422
                };
                let frame = u16_planes_to_decoded(
                    decoded.width,
                    decoded.height,
                    decoded.bit_depth,
                    chroma,
                    decoded.y,
                    decoded.u,
                    decoded.v,
                );
                if !on_frame(index, frame)? {
                    break;
                }
            }
            Ok(())
        }
        "FFV1" => {
            for index in 0..video.sizes.len() {
                let sample = mp4::read_sample(&mut pictures, video, index)?;
                let planar = mezzanine::decode_ffv1_frame(
                    &video.avcc_record,
                    video.width as usize,
                    video.height as usize,
                    &sample,
                )?;
                if !on_frame(index, planar_frame_to_decoded(planar))? {
                    break;
                }
            }
            Ok(())
        }
        "m2v1" | "mp2v" => {
            stream_mp4_mpeg2_frames(&mut pictures, video, yolo, cancel, &mut on_frame).map(|_| ())
        }
        "dvc " | "dvcp" | "dvpp" | "dvh2" | "dvhp" | "dvhq" => {
            for index in 0..video.sizes.len() {
                let sample = mp4::read_sample(&mut pictures, video, index)?;
                let dv_frame = dv::decode_dv_frame_video(&sample)?;
                let frame = DecodedYuvFrame::from_8bit_420(
                    dv_frame.width,
                    dv_frame.height,
                    dv_frame.y,
                    dv_frame.u,
                    dv_frame.v,
                    crate::media_pipeline::h264::H264FieldOrder::Progressive,
                );
                if !on_frame(index, frame)? {
                    break;
                }
            }
            Ok(())
        }
        codec => Err(format!("Unsupported highlight video codec {codec}")),
    })?;
    let session = session.ok_or("Recording produced no decoded pictures")?;
    if session.report.frames != clock.samples.len() as u64 {
        return Err("Incomplete recording picture track".into());
    }
    session.finish(cancel)
}

/// Stream MPEG-2 samples from an MP4/MOV track one sample and one decoded
/// picture at a time so memory stays bounded regardless of recording length.
/// Returns the peak compressed elementary-stream buffer capacity observed.
pub(super) fn stream_mp4_mpeg2_frames(
    pictures: &mut File,
    video: &Mp4Track,
    yolo: bool,
    cancel: &AtomicBool,
    on_frame: &mut impl FnMut(usize, DecodedYuvFrame) -> R<bool>,
) -> R<usize> {
    let mut decoder = mpeg2::Mpeg2Reader::new();
    let mut lease = BudgetLease::empty();
    let mut emitted = 0usize;
    let mut peak_input_bytes = 0usize;
    let mut stop = false;
    if video.avcc_record.starts_with(&[0, 0, 1]) {
        decoder.try_push(&video.avcc_record, |bytes| {
            lease.resize("live_highlight_clips:mpeg2", bytes as u64, yolo)
        })?;
        peak_input_bytes = peak_input_bytes.max(decoder.input_bytes());
    }
    for index in 0..video.sizes.len() {
        check_cancel(cancel)?;
        let sample = mp4::read_sample(pictures, video, index)?;
        decoder.try_push(&sample, |bytes| {
            lease.resize("live_highlight_clips:mpeg2", bytes as u64, yolo)
        })?;
        peak_input_bytes = peak_input_bytes.max(decoder.input_bytes());
        loop {
            check_cancel(cancel)?;
            let frames = decoder.next_pictures_admitted(|bytes, _| {
                lease.resize("live_highlight_clips:mpeg2", bytes as u64, yolo)
            })?;
            if frames.is_empty() {
                break;
            }
            for f in frames {
                let frame = DecodedYuvFrame::from_8bit_420(
                    f.width,
                    f.height,
                    f.y,
                    f.cb,
                    f.cr,
                    crate::media_pipeline::h264::H264FieldOrder::Progressive,
                );
                if !on_frame(emitted, frame)? {
                    stop = true;
                    break;
                }
                emitted += 1;
            }
            if stop {
                break;
            }
        }
        if stop {
            break;
        }
    }
    if !stop {
        decoder.finish();
        loop {
            check_cancel(cancel)?;
            let frames = decoder.next_pictures_admitted(|bytes, _| {
                lease.resize("live_highlight_clips:mpeg2", bytes as u64, yolo)
            })?;
            if frames.is_empty() {
                break;
            }
            for f in frames {
                let frame = DecodedYuvFrame::from_8bit_420(
                    f.width,
                    f.height,
                    f.y,
                    f.cb,
                    f.cr,
                    crate::media_pipeline::h264::H264FieldOrder::Progressive,
                );
                if !on_frame(emitted, frame)? {
                    break;
                }
                emitted += 1;
            }
        }
    }
    Ok(peak_input_bytes)
}

pub(super) struct MkvAudioChunk {
    start_sample: u64,
    pub(super) samples: Vec<f64>,
    _lease: BudgetLease,
}

/// One streaming Matroska audio decoder and a budgeted rolling sample window.
/// Blocks are read on demand from an O(1) cursor and only decoded packets
/// overlapping the current video interval remain resident, so RAM stays
/// bounded regardless of recording duration.
pub(super) struct MkvSound {
    track_number: u64,
    sample_rate: u32,
    channels: u16,
    decoder: Decoder,
    cursor: mkv::MkvBlockCursor,
    peeked: Option<mkv::MkvBlockSpan>,
    raw: memory_budget::AccountedVec<u8>,
    yolo: bool,
    pub(super) chunks: std::collections::VecDeque<MkvAudioChunk>,
}

impl MkvSound {
    pub(super) fn from_track(
        track: &mkv::MkvDemuxTrack,
        cursor: mkv::MkvBlockCursor,
        yolo: bool,
    ) -> R<(Self, SoundFormat)> {
        let rate = track.sample_rate;
        let ch = track.channels as usize;
        if rate == 0 || ch == 0 {
            return Err("Invalid Matroska audio clock or channels".into());
        }
        let (decoder, depth) = match track.codec_id.as_str() {
            // RFC 9559 §5.1.4.1.30.5 BitDepth validated at full RFC 8794 §7.2 u64 width.
            "A_PCM/INT/LIT" | "A_PCM/INT/BIG" => {
                let little_endian = track.codec_id == "A_PCM/INT/LIT";
                match track.bit_depth {
                    8 => (Decoder::RawPcm(RawPcmFormat::UInt8), PcmDepth::Bits16),
                    0 | 16 => (
                        Decoder::RawPcm(RawPcmFormat::Int16 { little_endian }),
                        PcmDepth::Bits16,
                    ),
                    24 => (
                        Decoder::RawPcm(RawPcmFormat::Int24 { little_endian }),
                        PcmDepth::Bits24,
                    ),
                    32 => (
                        Decoder::RawPcm(RawPcmFormat::Int32 { little_endian }),
                        // Preserve all 32 signed integer bits without f32 24-bit truncation.
                        PcmDepth::Float64,
                    ),
                    other => {
                        return Err(format!(
                            "Unsupported Matroska integer PCM bit depth {other}"
                        ));
                    }
                }
            }
            "A_PCM/FLOAT/IEEE" => match track.bit_depth {
                0 | 32 => (
                    Decoder::RawPcm(RawPcmFormat::Float32 {
                        little_endian: true,
                    }),
                    PcmDepth::Float32,
                ),
                64 => (
                    Decoder::RawPcm(RawPcmFormat::Float64 {
                        little_endian: true,
                    }),
                    PcmDepth::Float64,
                ),
                other => {
                    return Err(format!("Unsupported Matroska float PCM bit depth {other}"));
                }
            },
            id if id == "A_AAC" || id.starts_with("A_AAC/") => (
                Decoder::Aac(Box::new(AacLcStreamDecoder::new(ch, rate)?)),
                PcmDepth::Float32,
            ),
            "A_AC3" => (
                Decoder::Ac3(Box::new(Ac3StreamDecoder::new())),
                PcmDepth::Float32,
            ),
            "A_ALAC" => (
                Decoder::Alac(AlacStreamDecoder::new(normalize_alac_cookie(
                    &track.codec_private,
                ))?),
                PcmDepth::Float32,
            ),
            "A_FLAC" => (
                Decoder::Flac {
                    header: decode_flac_header(&track.codec_private)?,
                },
                PcmDepth::Float32,
            ),
            "A_OPUS" => (
                Decoder::Opus(Box::new(OpusMultistreamDecoder::new(ch))),
                PcmDepth::Float32,
            ),
            "A_MPEG/L2" => (Decoder::Mp2(Box::new(Mp2Decoder::new())), PcmDepth::Float32),
            "A_MPEG/L3" => (Decoder::Mp3, PcmDepth::Float32),
            other => {
                return Err(format!(
                    "Unsupported highlight Matroska audio codec {other}"
                ));
            }
        };
        let spec = AudioTrackSpec::pcm(
            track.name.clone(),
            track.language,
            rate,
            track.channels,
            depth,
        );
        Ok((
            Self {
                track_number: track.track_number,
                sample_rate: rate,
                channels: track.channels,
                decoder,
                cursor,
                peeked: None,
                raw: memory_budget::AccountedVec::new("live_highlight_clips:mkv_audio_block", yolo),
                yolo,
                chunks: std::collections::VecDeque::new(),
            },
            SoundFormat {
                spec,
                enabled: track.default_track,
            },
        ))
    }

    pub(super) fn slice(&mut self, file: &mut File, start_ms: u64, end_ms: u64) -> R<Vec<f64>> {
        let ch = usize::from(self.channels);
        let from = rescale(start_ms, 1000, self.sample_rate);
        let until = rescale(end_ms, 1000, self.sample_rate);
        let count = usize::try_from(until.saturating_sub(from))
            .ok()
            .and_then(|n| n.checked_mul(ch))
            .ok_or("Audio size overflow")?;
        loop {
            if self.peeked.is_none() {
                self.peeked = self.cursor.next_block(file, Some(self.track_number))?;
            }
            let Some(next_pts) = self.peeked.as_ref().map(|b| b.pts_ms) else {
                break;
            };
            if next_pts >= end_ms {
                break;
            }
            let block = self.peeked.take().unwrap();
            let block_start = rescale(block.pts_ms, 1000, self.sample_rate);
            let mut frame_offset = 0u64;
            let decoder = &mut self.decoder;
            let sample_rate = self.sample_rate;
            let yolo = self.yolo;
            let chunks = &mut self.chunks;
            mkv::for_each_mkv_block_frame(file, &block, &mut self.raw, |_, _, encoded| {
                if encoded.is_empty() {
                    return Ok(());
                }
                let est_bytes = match decoder {
                    Decoder::RawPcm(fmt) => {
                        let bps = match fmt {
                            RawPcmFormat::UInt8 => 1usize,
                            RawPcmFormat::Int16 { .. } => 2,
                            RawPcmFormat::Int24 { .. } => 3,
                            RawPcmFormat::Int32 { .. } | RawPcmFormat::Float32 { .. } => 4,
                            RawPcmFormat::Float64 { .. } => 8,
                        };
                        (encoded.len() / bps)
                            .checked_mul(size_of::<f64>())
                            .ok_or("Audio chunk size overflow")? as u64
                    }
                    _ => 0,
                };
                let mut chunk_lease =
                    BudgetLease::reserve("live_highlight_clips:mkv_audio_chunk", est_bytes, yolo)?;
                let mut samples = Vec::new();
                decode_audio_packet(decoder, encoded, ch, sample_rate, &mut samples)?;
                if !samples.is_empty() {
                    if samples.len() % ch != 0 || samples.iter().any(|s| !s.is_finite()) {
                        return Err("Invalid audio packet in recording".into());
                    }
                    let sample_count = samples.len() / ch;
                    let chunk_start = block_start.saturating_add(frame_offset);
                    if chunk_start.saturating_add(sample_count as u64) > from {
                        let live_bytes = samples
                            .capacity()
                            .checked_mul(size_of::<f64>())
                            .ok_or("Audio chunk size overflow")?
                            as u64;
                        chunk_lease.resize(
                            "live_highlight_clips:mkv_audio_chunk",
                            live_bytes,
                            yolo,
                        )?;
                        chunks.push_back(MkvAudioChunk {
                            start_sample: chunk_start,
                            samples,
                            _lease: chunk_lease,
                        });
                    }
                    frame_offset = frame_offset.saturating_add(sample_count as u64);
                }
                Ok(())
            })?;
        }
        let mut out = vec![0.0f64; count];
        for chunk in &self.chunks {
            let chunk_frames = (chunk.samples.len() / ch) as u64;
            let chunk_end = chunk.start_sample.saturating_add(chunk_frames);
            let copy_start = from.max(chunk.start_sample);
            let copy_end = until.min(chunk_end);
            if copy_end <= copy_start {
                continue;
            }
            let src_frame = usize::try_from(copy_start - chunk.start_sample)
                .map_err(|_| "Audio chunk offset exceeds addressable memory")?;
            let dst_frame = usize::try_from(copy_start - from)
                .map_err(|_| "Audio window offset exceeds addressable memory")?;
            let frames = usize::try_from(copy_end - copy_start)
                .map_err(|_| "Audio window length exceeds addressable memory")?;
            let sample_count = frames.checked_mul(ch).ok_or("Audio size overflow")?;
            let src = src_frame.checked_mul(ch).ok_or("Audio size overflow")?;
            let dst = dst_frame.checked_mul(ch).ok_or("Audio size overflow")?;
            out[dst..dst + sample_count].copy_from_slice(&chunk.samples[src..src + sample_count]);
        }
        while self.chunks.front().is_some_and(|chunk| {
            chunk
                .start_sample
                .saturating_add((chunk.samples.len() / ch) as u64)
                <= from
        }) {
            self.chunks.pop_front();
        }
        Ok(out)
    }
}

fn queue_mkv_frame(
    pending: &mut Option<(u64, Option<u64>, DecodedYuvFrame)>,
    pts_ms: u64,
    duration_ms: Option<u64>,
    frame: DecodedYuvFrame,
    default_delta_ms: u64,
    on_frame: &mut impl FnMut(u64, u64, DecodedYuvFrame) -> R<()>,
) -> R<()> {
    if let Some((start, duration, previous)) = pending.take() {
        let end = duration
            .filter(|&duration| duration > 0)
            .map_or_else(
                || {
                    if pts_ms > start {
                        pts_ms
                    } else {
                        start.saturating_add(default_delta_ms)
                    }
                },
                |duration| start.saturating_add(duration),
            )
            .max(start.saturating_add(1));
        on_frame(start, end, previous)?;
    }
    *pending = Some((pts_ms, duration_ms, frame));
    Ok(())
}

fn hevc_frame_to_decoded(
    frame: crate::media_pipeline::hevc::dec::DecodedHevcFrame,
) -> DecodedYuvFrame {
    if frame.bit_depth_luma >= 10 {
        if let (Some(y), Some(u), Some(v)) = (frame.y16, frame.u16, frame.v16) {
            let chroma = if u.is_empty() {
                YuvChromaFormat::Monochrome400
            } else if u.len() == frame.width * frame.height {
                YuvChromaFormat::Yuv444
            } else if u.len() == frame.width.div_ceil(2) * frame.height {
                YuvChromaFormat::Yuv422
            } else {
                YuvChromaFormat::Yuv420
            };
            return u16_planes_to_decoded(
                frame.width,
                frame.height,
                frame.bit_depth_luma,
                chroma,
                y,
                u,
                v,
            );
        }
    }
    DecodedYuvFrame::from_8bit_420(
        frame.width,
        frame.height,
        frame.y,
        frame.u,
        frame.v,
        crate::media_pipeline::h264::H264FieldOrder::Progressive,
    )
}

fn remember_mkv_pts(
    pending: &mut std::collections::BTreeMap<(u64, u64), Option<u64>>,
    sequence: &mut u64,
    pts_ms: u64,
    duration_ms: Option<u64>,
) -> R<()> {
    pending.insert((pts_ms, *sequence), duration_ms);
    *sequence = sequence
        .checked_add(1)
        .ok_or("Matroska picture sequence exceeds addressable timestamps")?;
    Ok(())
}

fn deliver_ordered_mkv_frame(
    pending: &mut std::collections::BTreeMap<(u64, u64), Option<u64>>,
    decoded: &mut u64,
    on_frame: &mut impl FnMut(u64, Option<u64>, DecodedYuvFrame) -> R<()>,
    frame: DecodedYuvFrame,
) -> R<()> {
    let (key, duration) = pending
        .pop_first()
        .ok_or("Matroska decoder returned an untimed picture")?;
    on_frame(key.0, duration, frame)?;
    *decoded = decoded.saturating_add(1);
    Ok(())
}

fn mkv_frame_timing(
    block: &mkv::MkvBlockSpan,
    frame_index: u64,
    frame_count: u64,
    default_delta_ms: u64,
) -> (u64, Option<u64>) {
    // RFC 9559 Matroska TimestampScale = 1_000_000 ns (1 ms/tick): minimum positive frame delta is 1 ms.
    let default_delta_ms = default_delta_ms.max(1);
    let explicit_duration = block.duration_ms.filter(|&duration| duration > 0);
    let (step_ms, duration_ms) = match (explicit_duration, frame_count) {
        (Some(duration), 1) => (default_delta_ms, Some(duration)),
        (Some(duration), count) if count > 1 && duration >= count => {
            let step = duration / count;
            let frame_duration = if frame_index + 1 == count {
                duration.saturating_sub(step.saturating_mul(count - 1))
            } else {
                step
            };
            (step, Some(frame_duration))
        }
        _ => (default_delta_ms, None),
    };
    (
        block
            .pts_ms
            .saturating_add(frame_index.saturating_mul(step_ms)),
        duration_ms,
    )
}

fn decoded_yuv_frame_bytes(frame: &DecodedYuvFrame) -> u64 {
    let mut bytes = frame
        .y
        .capacity()
        .saturating_add(frame.u.capacity())
        .saturating_add(frame.v.capacity());
    bytes = bytes.saturating_add(
        frame
            .y16
            .capacity()
            .saturating_add(frame.u16_plane.capacity())
            .saturating_add(frame.v16_plane.capacity())
            .saturating_mul(size_of::<u16>()),
    );
    if let Some(ref hbd) = frame.high_bit_depth {
        bytes = bytes.saturating_add(
            hbd.y
                .capacity()
                .saturating_add(hbd.u.capacity())
                .saturating_add(hbd.v.capacity())
                .saturating_mul(size_of::<u16>()),
        );
    }
    bytes as u64
}

fn emit_lowest_mkv_frame(
    pending: &mut Vec<(u64, u64, Option<u64>, DecodedYuvFrame, BudgetLease)>,
    on_frame: &mut impl FnMut(u64, Option<u64>, DecodedYuvFrame) -> R<()>,
) -> R<()> {
    let lowest = pending
        .iter()
        .enumerate()
        .min_by_key(|(_, (pts_ms, sequence, _, _, _))| (*pts_ms, *sequence))
        .map(|(index, _)| index)
        .ok_or("Matroska reorder window is empty")?;
    let (pts_ms, _, duration_ms, frame, lease) = pending.swap_remove(lowest);
    drop(lease);
    on_frame(pts_ms, duration_ms, frame)
}

fn decode_mkv_video(
    scan_reader: &mut std::io::BufReader<File>,
    file: &mut File,
    video: &mkv::MkvDemuxTrack,
    mut cursor: mkv::MkvBlockCursor,
    default_delta_ms: u64,
    yolo: bool,
    cancel: &AtomicBool,
    mut on_frame: impl FnMut(u64, Option<u64>, DecodedYuvFrame) -> R<()>,
) -> R<u64> {
    use std::collections::BTreeMap;

    let mut raw =
        memory_budget::AccountedVec::<u8>::new("live_highlight_clips:mkv_video_block", yolo);
    let mut pending_pts = BTreeMap::<(u64, u64), Option<u64>>::new();
    let mut sequence = 0u64;
    let mut decoded = 0u64;
    match video.codec_id.as_str() {
        "V_MPEG4/ISO/AVC" => {
            let mut decoder = BaselineH264Decoder::from_avcc(&video.codec_private)?;
            let mut pending = Vec::with_capacity(H264_MAX_DPB_FRAMES + 1);
            let mut sequence = 0u64;
            while let Some(block) = cursor.next_block(scan_reader, Some(video.track_number))? {
                check_cancel(cancel)?;
                mkv::for_each_mkv_block_frame(
                    file,
                    &block,
                    &mut raw,
                    |index, frame_count, packet| {
                        let (pts_ms, duration_ms) =
                            mkv_frame_timing(&block, index, frame_count, default_delta_ms);
                        let (frame, _, _) = decoder.decode_avcc_sample_with_poc(packet)?;
                        let dpb_lease = BudgetLease::reserve(
                            "live_highlight_clips:mkv_dpb",
                            decoded_yuv_frame_bytes(&frame),
                            yolo,
                        )?;
                        pending.push((pts_ms, sequence, duration_ms, frame, dpb_lease));
                        sequence = sequence
                            .checked_add(1)
                            .ok_or("Matroska picture sequence exceeds addressable timestamps")?;
                        if pending.len() > H264_MAX_DPB_FRAMES {
                            emit_lowest_mkv_frame(&mut pending, &mut on_frame)?;
                            decoded = decoded.saturating_add(1);
                        }
                        Ok(())
                    },
                )?;
            }
            pending.sort_by_key(|(pts_ms, sequence, _, _, _)| (*pts_ms, *sequence));
            for (pts_ms, _, duration_ms, frame, lease) in pending {
                drop(lease);
                on_frame(pts_ms, duration_ms, frame)?;
                decoded = decoded.saturating_add(1);
            }
        }
        "V_MPEGH/ISO/HEVC" => {
            let mut decoder = HvccStreamDecoder::from_hvcc(&video.codec_private)?;
            while let Some(block) = cursor.next_block(scan_reader, Some(video.track_number))? {
                check_cancel(cancel)?;
                mkv::for_each_mkv_block_frame(file, &block, &mut raw, |index, count, packet| {
                    let (pts_ms, duration) =
                        mkv_frame_timing(&block, index, count, default_delta_ms);
                    remember_mkv_pts(&mut pending_pts, &mut sequence, pts_ms, duration)?;
                    for decoded_frame in decoder.push_sample(packet)? {
                        deliver_ordered_mkv_frame(
                            &mut pending_pts,
                            &mut decoded,
                            &mut on_frame,
                            hevc_frame_to_decoded(decoded_frame),
                        )?;
                    }
                    Ok(())
                })?;
            }
            for decoded_frame in decoder.flush() {
                deliver_ordered_mkv_frame(
                    &mut pending_pts,
                    &mut decoded,
                    &mut on_frame,
                    hevc_frame_to_decoded(decoded_frame),
                )?;
            }
            if !pending_pts.is_empty() {
                return Err(format!(
                    "HEVC decoder returned {decoded} pictures for {} timed samples",
                    sequence
                ));
            }
        }
        "V_AV1" => {
            let mut decoder = if video.codec_private.is_empty() {
                Av1SoftwareDecoder::new()
            } else {
                Av1SoftwareDecoder::from_av1c(&video.codec_private)?
            };
            while let Some(block) = cursor.next_block(scan_reader, Some(video.track_number))? {
                check_cancel(cancel)?;
                mkv::for_each_mkv_block_frame(file, &block, &mut raw, |index, count, packet| {
                    let (pts_ms, duration) =
                        mkv_frame_timing(&block, index, count, default_delta_ms);
                    if let Some(frame) = decoder.decode_obu_sample(packet)? {
                        on_frame(pts_ms, duration, frame)?;
                        decoded = decoded.saturating_add(1);
                    }
                    Ok(())
                })?;
            }
        }
        "V_VP9" => {
            let mut decoder = Vp9Decoder::new();
            while let Some(block) = cursor.next_block(scan_reader, Some(video.track_number))? {
                check_cancel(cancel)?;
                mkv::for_each_mkv_block_frame(file, &block, &mut raw, |index, count, packet| {
                    let (pts_ms, duration) =
                        mkv_frame_timing(&block, index, count, default_delta_ms);
                    on_frame(
                        pts_ms,
                        duration,
                        vp9_frame_to_decoded(decoder.decode_packet(packet)?),
                    )?;
                    decoded = decoded.saturating_add(1);
                    Ok(())
                })?;
            }
        }
        "V_VP8" => {
            while let Some(block) = cursor.next_block(scan_reader, Some(video.track_number))? {
                check_cancel(cancel)?;
                mkv::for_each_mkv_block_frame(file, &block, &mut raw, |index, count, packet| {
                    let (pts_ms, duration) =
                        mkv_frame_timing(&block, index, count, default_delta_ms);
                    let (width, height, y, u, v) = vp8::decode_vp8_keyframe(packet)?;
                    on_frame(
                        pts_ms,
                        duration,
                        DecodedYuvFrame::from_8bit_420(
                            width,
                            height,
                            y,
                            u,
                            v,
                            crate::media_pipeline::h264::H264FieldOrder::Progressive,
                        ),
                    )?;
                    decoded = decoded.saturating_add(1);
                    Ok(())
                })?;
            }
        }
        "V_FFV1" => {
            while let Some(block) = cursor.next_block(scan_reader, Some(video.track_number))? {
                check_cancel(cancel)?;
                mkv::for_each_mkv_block_frame(file, &block, &mut raw, |index, count, packet| {
                    let (pts_ms, duration) =
                        mkv_frame_timing(&block, index, count, default_delta_ms);
                    let planar = mezzanine::decode_ffv1_frame(
                        &video.codec_private,
                        video.width as usize,
                        video.height as usize,
                        packet,
                    )?;
                    on_frame(pts_ms, duration, planar_frame_to_decoded(planar))?;
                    decoded = decoded.saturating_add(1);
                    Ok(())
                })?;
            }
        }
        "V_MPEG2" | "V_MPEG1" => {
            let mut decoder = mpeg2::Mpeg2Reader::new();
            let mut lease = BudgetLease::empty();
            while let Some(block) = cursor.next_block(scan_reader, Some(video.track_number))? {
                check_cancel(cancel)?;
                mkv::for_each_mkv_block_frame(file, &block, &mut raw, |index, count, packet| {
                    let (pts_ms, duration) =
                        mkv_frame_timing(&block, index, count, default_delta_ms);
                    remember_mkv_pts(&mut pending_pts, &mut sequence, pts_ms, duration)?;
                    decoder.try_push(packet, |bytes| {
                        lease.resize("live_highlight_clips:mpeg2", bytes as u64, yolo)
                    })?;
                    loop {
                        check_cancel(cancel)?;
                        let frames = decoder.next_pictures_admitted(|bytes, _| {
                            lease.resize("live_highlight_clips:mpeg2", bytes as u64, yolo)
                        })?;
                        if frames.is_empty() {
                            break;
                        }
                        for frame in frames {
                            deliver_ordered_mkv_frame(
                                &mut pending_pts,
                                &mut decoded,
                                &mut on_frame,
                                DecodedYuvFrame::from_8bit_420(
                                    frame.width,
                                    frame.height,
                                    frame.y,
                                    frame.cb,
                                    frame.cr,
                                    crate::media_pipeline::h264::H264FieldOrder::Progressive,
                                ),
                            )?;
                        }
                    }
                    Ok(())
                })?;
            }
            decoder.finish();
            loop {
                check_cancel(cancel)?;
                let frames = decoder.next_pictures_admitted(|bytes, _| {
                    lease.resize("live_highlight_clips:mpeg2", bytes as u64, yolo)
                })?;
                if frames.is_empty() {
                    break;
                }
                for frame in frames {
                    deliver_ordered_mkv_frame(
                        &mut pending_pts,
                        &mut decoded,
                        &mut on_frame,
                        DecodedYuvFrame::from_8bit_420(
                            frame.width,
                            frame.height,
                            frame.y,
                            frame.cb,
                            frame.cr,
                            crate::media_pipeline::h264::H264FieldOrder::Progressive,
                        ),
                    )?;
                }
            }
            if !pending_pts.is_empty() {
                return Err(format!(
                    "MPEG decoder returned {decoded} pictures for {} timed samples",
                    sequence
                ));
            }
        }
        codec => {
            return Err(format!(
                "Unsupported highlight Matroska video codec {codec}"
            ));
        }
    }
    Ok(decoded)
}

fn probe_mkv_video_delta(
    source: &Path,
    header: &mkv::MkvStreamHeader,
    video: &mkv::MkvDemuxTrack,
) -> R<u64> {
    let file = File::open(source).map_err(|error| error.to_string())?;
    let mut reader = std::io::BufReader::new(file);
    let mut cursor = mkv::MkvBlockCursor::new(header);
    if video.default_duration_ns > 0 {
        if cursor
            .next_block(&mut reader, Some(video.track_number))?
            .is_none()
        {
            return Err("Recording has no timed pictures".into());
        }
        // RFC 9559 Matroska TimestampScale = 1_000_000 ns (1 ms/tick): minimum positive frame delta is 1 ms.
        return Ok((video.default_duration_ns / 1_000_000).max(1));
    }
    // Probe one H.264 MaxDpbFrames reorder window (ITU-T H.264 Annex A §A.3.1 = 16)
    // plus two frames on the stack so B-frame reordered streams infer the true
    // inter-frame spacing in O(1) memory without indexing the full recording.
    let mut sample_pts = [0u64; H264_MAX_DPB_FRAMES + 2];
    let mut count = 0usize;
    while count < sample_pts.len() {
        let Some(block) = cursor.next_block(&mut reader, Some(video.track_number))? else {
            break;
        };
        sample_pts[count] = block.pts_ms;
        count += 1;
    }
    if count == 0 {
        return Err("Recording has no timed pictures".into());
    }
    sample_pts[..count].sort_unstable();
    if let Some(delta) = sample_pts[..count]
        .windows(2)
        .map(|pair| pair[1].saturating_sub(pair[0]))
        .find(|&delta| delta > 0)
    {
        return Ok(delta);
    }
    let first = sample_pts[0];
    while let Some(block) = cursor.next_block(&mut reader, Some(video.track_number))? {
        let delta = block.pts_ms.abs_diff(first);
        if delta > 0 {
            return Ok(delta);
        }
    }
    // 30 fps fallback (1000 / 30 = 33 ms at Matroska 1 ms timescale) when
    // DefaultDuration and inter-frame spacing are both absent.
    Ok(33)
}

fn process_mkv(source: &Path, output: &Path, settings: Settings, cancel: &AtomicBool) -> R<Report> {
    let yolo = settings.yolo;
    let header = mkv::read_mkv_stream_header(source, yolo)?;
    let video = header
        .tracks
        .iter()
        .find(|track| track.track_type == 1)
        .cloned()
        .ok_or("Recording has no picture track")?;
    let audio_tracks = header
        .tracks
        .iter()
        .filter(|track| track.track_type == 2)
        .cloned()
        .collect::<Vec<_>>();
    let default_delta_ms = probe_mkv_video_delta(source, &header, &video)?;
    let delta_u32 = u32::try_from(default_delta_ms)
        .map_err(|_| "Matroska picture duration exceeds ISO/IEC 14496-12 32-bit sample_delta")?;

    let mut mkv_sounds = Vec::with_capacity(audio_tracks.len());
    let mut audio_formats = Vec::with_capacity(audio_tracks.len());
    for track in &audio_tracks {
        let (sound, format) = MkvSound::from_track(track, mkv::MkvBlockCursor::new(&header), yolo)?;
        mkv_sounds.push(sound);
        audio_formats.push(format);
    }

    let mut chapters = header.chapters.clone();
    if let Some(last) = chapters.last_mut() {
        if last.end_ms == 0 {
            last.end_ms = header.duration_ms.unwrap_or(u64::MAX);
        }
    }
    let video_cursor = mkv::MkvBlockCursor::new(&header);
    let schedule = settings.schedule()?;
    let mut session: Option<Session> = None;
    let mut pending_audio = Some(audio_formats);
    let mut pending_chapters = Some(chapters);
    let mut pending_settings = Some(settings);
    let mut audio_file = File::open(source).map_err(|error| error.to_string())?;
    let mut video_file = File::open(source).map_err(|error| error.to_string())?;
    let mut video_scan = std::io::BufReader::new(File::open(source).map_err(|e| e.to_string())?);

    let mut on_timed_frame = |start: u64, end: u64, frame: DecodedYuvFrame| -> R<()> {
        check_cancel(cancel)?;
        let (width, height, bit_depth, chroma, planes) = decoded_frame_to_planes(frame)?;
        if session.is_none() {
            let format = Format {
                width,
                height,
                bit_depth,
                chroma,
                scale: 1000,
                delta: delta_u32,
                audio: pending_audio.take().unwrap_or_default(),
                color: Some((1, 1, 1, false)),
                icc: None,
                hdr: Vec::new(),
                chapters: pending_chapters.take().unwrap_or_default(),
            };
            let settings = pending_settings
                .take()
                .ok_or("Highlight settings already consumed")?;
            session = Some(Session::new(
                settings,
                output,
                format,
                schedule.clone(),
                false,
            )?);
        }
        let active = session.as_mut().unwrap();
        if (width, height, bit_depth, chroma)
            != (
                active.format.width,
                active.format.height,
                active.format.bit_depth,
                active.format.chroma,
            )
        {
            return Err(
                "Highlight input changed picture dimensions, bit depth or chroma format".into(),
            );
        }
        let count = mkv_sounds
            .iter()
            .try_fold(0usize, |count, sound| {
                let frames = rescale(end, 1000, sound.sample_rate).saturating_sub(rescale(
                    start,
                    1000,
                    sound.sample_rate,
                ));
                usize::try_from(frames)
                    .ok()?
                    .checked_mul(usize::from(sound.channels))?
                    .checked_add(count)
            })
            .ok_or("Highlight audio size overflow")?;
        let lease = Picture::reserve(
            Planes::byte_len(width, height, bit_depth, chroma),
            count,
            active.settings.yolo,
        )?;
        let audio = mkv_sounds
            .iter_mut()
            .map(|sound| sound.slice(&mut audio_file, start, end))
            .collect::<R<_>>()?;
        active.push(
            Picture {
                start,
                end,
                planes,
                audio,
                _lease: lease,
            },
            cancel,
        )
    };

    let mut pending_frame = None;
    let mut queue_frame = |pts_ms, duration_ms, frame| {
        queue_mkv_frame(
            &mut pending_frame,
            pts_ms,
            duration_ms,
            frame,
            default_delta_ms,
            &mut on_timed_frame,
        )
    };
    let decoded = schedule.run(|| {
        decode_mkv_video(
            &mut video_scan,
            &mut video_file,
            &video,
            video_cursor,
            default_delta_ms,
            yolo,
            cancel,
            &mut queue_frame,
        )
    })?;
    drop(queue_frame);
    if let Some((start, duration, frame)) = pending_frame.take() {
        let end = duration
            .filter(|&duration| duration > 0)
            .map_or_else(
                || start.saturating_add(default_delta_ms),
                |duration| start.saturating_add(duration),
            )
            .max(start.saturating_add(1));
        on_timed_frame(start, end, frame)?;
    }
    if decoded == 0 {
        return Err("Recording produced no decoded pictures".into());
    }
    let session = session.ok_or("Recording produced no decoded pictures")?;
    if session.report.frames != decoded {
        return Err(format!(
            "Incomplete recording picture track: processed {} of {decoded} decoded pictures",
            session.report.frames
        ));
    }
    drop(header);
    session.finish(cancel)
}
