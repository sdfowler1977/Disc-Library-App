//! Media boundary for shot-based color restoration. ISO movies keep their
//! original presentation clock, edits and audio samples. Other sources use
//! their measured timeline and the product's PCM or packet-preserving muxer.
use crate::engine_cli::scope_movie::{render_intra, IntraFormat};
use crate::footage::{self, PrecisionFrame, PrecisionVideoReader};
use crate::legacy_footage::hevc::HevcPrecisionIntraEncoder;
use crate::media_pipeline::{
    active_topology,
    compute::ComputeTopology,
    h264::{H264EncoderConfig, RateControlMode, RealH264Encoder},
    mp4::{self, AudioTrackSpec, Mp4Brand, Mp4Writer, PcmDepth},
};
use crate::memory_budget::{effective_config, BudgetLease};
use crate::tape_media::{self, LoadedMedia, MediaFieldOrder};
use crate::time_remap::{ChromaSubsampling, ColorMetadata, YuvPicture};
use disc_library::faded_color_restoration::{
    gpu_masked_by_env, AcceleratorMode, Analysis, ComputeReceipt, Plan, Settings,
};
use serde_json::{json, Map, Value};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

type R<T> = Result<T, String>;

pub const OPERATION: &str = "faded_color_restoration";

/// Resolve whether hardware accelerators are enabled under the active R20
/// scheduling policy (enabled by default unless explicitly disabled).
fn accelerators_enabled_by_policy() -> bool {
    if std::env::var("DISC_LIBRARY_DISABLE_ACCELERATORS")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
    {
        return false;
    }
    if !crate::overrides::accelerators_enabled() {
        return false;
    }
    let extra = crate::overrides::load_extra_settings();
    if crate::overrides::resolve_force_software(&extra).value {
        return false;
    }
    true
}

fn resolve_hw_accelerators(mode: AcceleratorMode) -> bool {
    match mode {
        AcceleratorMode::Cpu | AcceleratorMode::Simd => false,
        AcceleratorMode::Auto => accelerators_enabled_by_policy(),
        AcceleratorMode::Gpu | AcceleratorMode::Npu => true,
    }
}

fn tuning(input: &Map<String, Value>) -> R<(Settings, u32)> {
    let mut config = Settings::default();
    let mut bitrate = 0;
    for (name, value) in input {
        let number = || {
            value
                .as_f64()
                .ok_or_else(|| format!("{name} needs a number"))
        };
        let unsigned = || {
            value
                .as_u64()
                .ok_or_else(|| format!("{name} needs an unsigned integer"))
        };
        match name.as_str() {
            "strength" => config.strength = number()?,
            "balance_strength" => config.balance_strength = number()?,
            "contrast_strength" => config.contrast_strength = number()?,
            "color_strength" => config.color_strength = number()?,
            "black_percentile" => config.black_percentile = number()?,
            "white_percentile" => config.white_percentile = number()?,
            "target_black" => config.target_black = number()?,
            "target_white" => config.target_white = number()?,
            "target_chroma" => config.target_chroma = number()?,
            "neutral_radius" => config.neutral_radius = number()?,
            "lighting_protection" => config.lighting_protection = number()?,
            "cut_threshold" => config.cut_threshold = number()?,
            "temporal_smoothing" => config.temporal_smoothing = number()?,
            "drift_tracking" => config.drift_tracking = number()?,
            "workers" => {
                config.workers =
                    usize::try_from(unsigned()?).map_err(|_| "Worker count overflows")?
            }
            "read_cache_frames" => {
                config.read_cache_frames =
                    usize::try_from(unsigned()?).map_err(|_| "Read cache frame count overflows")?
            }
            "min_chroma_tile" => {
                config.min_chroma_tile = u32::try_from(unsigned()?)
                    .map_err(|_| "min_chroma_tile exceeds the picture dimension type")?;
            }
            "accelerator" => {
                let text = value
                    .as_str()
                    .ok_or_else(|| format!("{name} needs a text value"))?;
                config.accelerator = AcceleratorMode::parse(text)?;
            }
            "bitrate_kbps" => {
                bitrate = u32::try_from(unsigned()?).map_err(|_| "Video bitrate overflows")?
            }
            _ => return Err(format!("{name} is not a color restoration setting")),
        }
    }
    config.validate()?;
    Ok((config, bitrate))
}

pub fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    tuning(values).map(|_| ())
}

fn check_cancel(cancel: &dyn Fn() -> bool) -> R<()> {
    if cancel() {
        Err("Color restoration cancelled".into())
    } else {
        Ok(())
    }
}

enum Decoder {
    Movie(PrecisionVideoReader),
    Tape(LoadedMedia),
}

struct Source {
    decoder: Decoder,
    count: usize,
    rate: (u32, u32),
    audio: usize,
    format: &'static str,
    read_cache_frames: usize,
    _memory: BudgetLease,
}

impl Source {
    fn open(path: &Path, settings: Settings, topology: &ComputeTopology) -> R<Self> {
        let mut file =
            File::open(path).map_err(|e| format!("Cannot open source {}: {e}", path.display()))?;
        let meta = file.metadata().map_err(|e| e.to_string())?;
        if !meta.is_file() || meta.len() == 0 {
            return Err("Source must be a nonempty media file".into());
        }
        // tape_media::is_iec_dv_frame checks four 80-byte DIF blocks (320 bytes).
        let mut head = [0; 320];
        let n = file.read(&mut head).map_err(|e| e.to_string())?;
        let is_tape = head[..n].starts_with(&tape_media::TAPE_CONTAINER_MAGIC)
            || tape_media::is_iec_dv_frame(&head[..n]);
        let format = crate::engine_cli::scope_container(path)?;
        let yolo = effective_config().mode.is_yolo();
        // Source::open at 486cf20d: 8× tape bytes, 16 bytes/decoded pixel,
        // 3× nonstreamed file bytes, 64 bytes/pixel opening scratch, then
        // 128 bytes/pixel and 512 bytes/frame. Byte sums saturate at u64::MAX.
        let mut memory = BudgetLease::empty();
        let (decoder, count, rate, audio, width, height, depth, retained, read_cache_frames) =
            if is_tape {
                memory.resize(OPERATION, meta.len().saturating_mul(8), yolo)?;
                let tape = tape_media::load_media(
                    path.to_str().ok_or("Invalid tape path")?,
                    None,
                    MediaFieldOrder::Unknown,
                )?;
                let info = (
                    tape.frames.len(),
                    tape.fps,
                    tape.audio_tracks.len(),
                    tape.width,
                    tape.height,
                );
                let cache_frames =
                    settings.effective_read_cache_frames(topology.memory.policy, info.0);
                (
                    Decoder::Tape(tape),
                    info.0,
                    info.1,
                    info.2,
                    info.3,
                    info.4,
                    8,
                    memory.reserved_bytes(),
                    cache_frames,
                )
            } else {
                let probe = footage::probe_precision_header(path)?;
                let pixels = (probe.width as u64).saturating_mul(probe.height as u64);
                let read_cache_frames =
                    settings.effective_read_cache_frames(topology.memory.policy, probe.frame_count);
                // Budget at most the available frames. A valid source has at
                // least one. Allocation estimates follow Source::open at 486cf20d.
                let cache_slots = read_cache_frames.min(probe.frame_count.max(1)) as u64;
                let cache_estimate = pixels.saturating_mul(16).saturating_mul(cache_slots);
                let estimate = if probe.supports_streaming {
                    cache_estimate
                } else {
                    pixels
                        .saturating_mul(probe.frame_count as u64)
                        .saturating_mul(16)
                        .saturating_add(meta.len().saturating_mul(3))
                        .saturating_add(probe.estimated_audio_bytes)
                };
                memory.resize(
                    OPERATION,
                    estimate.saturating_add(pixels.saturating_mul(64)),
                    yolo,
                )?;
                let reader = PrecisionVideoReader::open(path, read_cache_frames)?;
                let header = reader.header();
                let info = (
                    header.frame_count,
                    header.fps,
                    header.audio_tracks,
                    header.width,
                    header.height,
                    if header.is_native_yuv {
                        header.bit_depth
                    } else {
                        16
                    },
                );
                let retained = estimate
                    .max(reader.cache_resident_bytes())
                    .saturating_add(reader.decode_group_bytes()?);
                (
                    Decoder::Movie(reader),
                    info.0,
                    info.1,
                    info.2,
                    info.3,
                    info.4,
                    info.5,
                    retained,
                    read_cache_frames,
                )
            };
        if count == 0 || rate.0 == 0 || rate.1 == 0 {
            return Err("Source needs timed video pictures".into());
        }
        let pixels = width.checked_mul(height).ok_or("Picture size overflow")?;
        // Both frame passes stream. Reserve decoder surfaces, simultaneous
        // source, chunks and assembled planes, encoder scratch and the plan.
        let peak = retained
            .saturating_add((pixels as u64).saturating_mul(128))
            .saturating_add((count as u64).saturating_mul(512))
            .saturating_add(settings.histogram_bytes(topology, depth, pixels));
        memory.resize(OPERATION, peak, yolo)?;
        Ok(Self {
            decoder,
            count,
            rate,
            audio,
            format,
            read_cache_frames,
            _memory: memory,
        })
    }

    fn time(&self, i: usize) -> f64 {
        if let Decoder::Movie(reader) = &self.decoder {
            if let Some(times) = reader.header().presentation_ns() {
                if let Some(t) = times.get(i) {
                    return *t as f64 * 1e-9;
                }
            }
        }
        i as f64 * f64::from(self.rate.1) / f64::from(self.rate.0)
    }

    fn frame(&mut self, i: usize) -> R<YuvPicture> {
        match &mut self.decoder {
            Decoder::Movie(reader) => match reader.load_frame(i)? {
                PrecisionFrame::Yuv(pic) => Ok(pic),
                PrecisionFrame::Rgb16(pic) => {
                    let header = reader.header();
                    Ok(YuvPicture::from_picture(
                        &pic,
                        16,
                        ChromaSubsampling::Yuv444,
                        header.color,
                    ))
                }
            },
            Decoder::Tape(tape) => {
                let frame = &tape.frames[i];
                YuvPicture::from_yuv420p8(
                    frame.width,
                    frame.height,
                    ColorMetadata::bt601(),
                    &frame.luma,
                    &frame.cb,
                    &frame.cr,
                )
                .map_err(|e| e.to_string())
            }
        }
    }

    fn analyze(
        &mut self,
        settings: Settings,
        topology: &ComputeTopology,
        cancel: &dyn Fn() -> bool,
    ) -> R<Plan> {
        let first = self.frame(0)?;
        let mut analysis = Analysis::new(settings, &first)?;
        analysis.push(&first, self.time(0), topology)?;
        drop(first);
        for i in 1..self.count {
            check_cancel(cancel)?;
            analysis.push(&self.frame(i)?, self.time(i), topology)?;
        }
        check_cancel(cancel)?;
        analysis.finish()
    }
}

#[cfg(any(windows, target_os = "linux"))]
fn i420_to_nv12(y: &[u8], u: &[u8], v: &[u8], dst: &mut Vec<u8>) -> R<()> {
    if u.len() != v.len() {
        return Err("Mismatched chroma plane lengths".into());
    }
    let uv = u.len();
    dst.clear();
    dst.reserve(y.len() + uv * 2);
    dst.extend_from_slice(y);
    for i in 0..uv {
        dst.push(u[i]);
        dst.push(v[i]);
    }
    Ok(())
}

enum HardwareAvc {
    #[cfg(windows)]
    Mf(disc_os_ffi::media_mf::MfLiveVideoEncoder),
    #[cfg(target_os = "linux")]
    Nvenc(disc_os_ffi::media_linux::NvencLiveVideoEncoder),
    #[cfg(target_os = "linux")]
    Vulkan(disc_os_ffi::vulkan_video::VulkanVideoLiveEncoder),
    #[cfg(target_os = "linux")]
    Vaapi(disc_os_ffi::media_linux::VaapiLiveVideoEncoder),
}

impl HardwareAvc {
    // All-intra video requires a keyframe interval of one picture. Hardware
    // clocks use 10^6 microseconds or 10^7 hundred-nanosecond ticks per second.
    fn open(width: usize, height: usize, fps: u32, bitrate_kbps: u32) -> R<Self> {
        let width = u32::try_from(width).map_err(|_| "AVC width overflows")?;
        let height = u32::try_from(height).map_err(|_| "AVC height overflows")?;
        let mut errors = Vec::new();
        #[cfg(windows)]
        {
            use disc_os_ffi::media_mf::{MfLiveVideoEncoder, PixelFormat, VideoCodec};
            match MfLiveVideoEncoder::open_codec(
                VideoCodec::H264,
                PixelFormat::Nv12,
                width,
                height,
                fps,
                bitrate_kbps,
                1,
                true,
            ) {
                Ok(hw) => return Ok(Self::Mf(hw)),
                Err(e) => errors.push(format!("Media Foundation: {e}")),
            }
        }
        #[cfg(target_os = "linux")]
        {
            use disc_os_ffi::media_linux::{
                NvencLiveVideoEncoder, PixelFormat, VaapiLiveVideoEncoder, VideoCodec,
            };
            match NvencLiveVideoEncoder::open_codec(
                VideoCodec::H264,
                PixelFormat::Nv12,
                width,
                height,
                fps,
                bitrate_kbps,
                1,
            ) {
                Ok(hw) => return Ok(Self::Nvenc(hw)),
                Err(e) => errors.push(format!("NVENC: {e}")),
            }
            match disc_os_ffi::vulkan_video::VulkanVideoLiveEncoder::open_codec(
                VideoCodec::H264,
                PixelFormat::Nv12,
                width,
                height,
                fps,
                bitrate_kbps,
                1,
            ) {
                Ok(hw) => return Ok(Self::Vulkan(hw)),
                Err(e) => errors.push(format!("Vulkan Video: {e}")),
            }
            match VaapiLiveVideoEncoder::open_codec(
                VideoCodec::H264,
                PixelFormat::Nv12,
                width,
                height,
                fps,
                bitrate_kbps,
                1,
            ) {
                Ok(hw) => return Ok(Self::Vaapi(hw)),
                Err(e) => errors.push(format!("VA-API: {e}")),
            }
        }
        if errors.is_empty() {
            Err("no hardware H.264 encoder compiled for this platform".into())
        } else {
            Err(errors.join("; "))
        }
    }

    fn label(&self) -> &'static str {
        match self {
            #[cfg(windows)]
            Self::Mf(_) => "hw-h264-media-foundation",
            #[cfg(target_os = "linux")]
            Self::Nvenc(_) => "hw-h264-nvenc",
            #[cfg(target_os = "linux")]
            Self::Vulkan(_) => "hw-h264-vulkan-video",
            #[cfg(target_os = "linux")]
            Self::Vaapi(_) => "hw-h264-vaapi",
        }
    }
}

enum Encoder {
    HwAvc {
        hw: Box<HardwareAvc>,
        fallback: Box<RealH264Encoder>,
        fps: u32,
        nv12: Vec<u8>,
        avcc_record: Option<Vec<u8>>,
        used_fallback: bool,
        frames_emitted: usize,
    },
    Avc(Box<RealH264Encoder>),
    Hevc(Box<HevcPrecisionIntraEncoder>, u8),
    Rgba,
    Planar,
}

impl Encoder {
    fn new(
        first: &YuvPicture,
        source: &Source,
        settings: Settings,
        topology: &ComputeTopology,
        mov: bool,
        bitrate: u32,
    ) -> R<(Self, IntraFormat, Option<String>)> {
        let w = first.width() as usize;
        let h = first.height() as usize;
        let color = first.color();
        let fps = source.rate;
        let rgb_depth = match &source.decoder {
            Decoder::Movie(reader) if !reader.header().is_native_yuv => {
                Some(reader.header().bit_depth)
            }
            _ => None,
        };
        // Encoder::new at 486cf20d preserves RGB through 12-bit HEVC or
        // 16-bit MOV. AVC uses even 8-bit 4:2:0 planes at least one 16×16
        // luma macroblock across, matching combing_video/preview.rs::encoder.
        // The visual entry declares 24 RGB or 32 RGBA component bits.
        let depth = rgb_depth.map_or(first.bit_depth(), |d| if d <= 12 { 12 } else { 16 });
        let mut format = IntraFormat {
            dimensions: (first.width(), first.height(), 24),
            codec: *b"avc1",
            config: None,
            extensions: Vec::new(),
            color: Some(color),
        };
        let mode = if bitrate == 0 {
            RateControlMode::Lossless
        } else {
            RateControlMode::Vbr
        };
        let mut hw_fallback_note: Option<String> = None;
        let encoder = if first.alpha().is_some() || depth == 16 {
            if !mov || bitrate != 0 {
                return Err("Use lossless MOV (bitrate_kbps 0) for 16-bit video or alpha".into());
            }
            if first.alpha().is_some() || rgb_depth.is_some() {
                format.codec = *b"b64a";
                format.dimensions.2 = 32;
                Self::Rgba
            } else {
                format.codec = footage::yuv16_fourcc(first.chroma());
                Self::Planar
            }
        } else if depth == 8
            && first.chroma() == ChromaSubsampling::Yuv420
            && w % 2 == 0
            && h % 2 == 0
            && w >= 16
            && h >= 16
        {
            let mut cfg = H264EncoderConfig::new_rational(w, h, fps.0, fps.1, bitrate);
            cfg.rate_control = mode;
            cfg.color_primaries = u8::try_from(color.primaries).ok();
            cfg.transfer_characteristics = u8::try_from(color.transfer_characteristics).ok();
            cfg.matrix_coefficients = u8::try_from(color.matrix_coefficients).ok();
            cfg.full_range = color.full_range;
            let sw = RealH264Encoder::with_config(cfg);
            format.config = Some((*b"avcC", sw.avcc_record()));
            let want_hw = bitrate > 0
                && topology.accelerators_enabled
                && !gpu_masked_by_env()
                && matches!(
                    settings.accelerator,
                    AcceleratorMode::Auto | AcceleratorMode::Gpu
                );
            if want_hw {
                // Hardware accepts whole frames per second. One is the least
                // positive rate. The source presentation clock remains intact.
                let nominal_fps = ((f64::from(fps.0) / f64::from(fps.1)).round() as u32).max(1);
                match HardwareAvc::open(w, h, nominal_fps, bitrate) {
                    Ok(hw) => Self::HwAvc {
                        hw: Box::new(hw),
                        fallback: Box::new(sw),
                        fps: nominal_fps,
                        nv12: Vec::new(),
                        avcc_record: None,
                        used_fallback: false,
                        frames_emitted: 0,
                    },
                    Err(err) => {
                        hw_fallback_note = Some(format!(
                            "hardware H.264 encoder unavailable ({err}); executed on multicore CPU"
                        ));
                        Self::Avc(Box::new(sw))
                    }
                }
            } else {
                Self::Avc(Box::new(sw))
            }
        } else {
            let encoder = HevcPrecisionIntraEncoder::with_rate_control(
                w,
                h,
                fps,
                depth,
                first.chroma(),
                color,
                bitrate,
                None,
                mode,
            )?;
            format.codec = *b"hvc1";
            format.config = Some((*b"hvcC", encoder.hvcc()));
            Self::Hevc(Box::new(encoder), depth)
        };
        Ok((encoder, format, hw_fallback_note))
    }

    fn backend_label(&self) -> &'static str {
        match self {
            Self::HwAvc {
                hw, used_fallback, ..
            } => {
                if *used_fallback {
                    "owned-h264"
                } else {
                    hw.label()
                }
            }
            Self::Avc(_) => "owned-h264",
            Self::Hevc(_, _) => "owned-hevc",
            Self::Rgba => "b64a",
            Self::Planar => "yuv16",
        }
    }

    fn updated_avcc(&self) -> Option<Vec<u8>> {
        match self {
            Self::HwAvc {
                avcc_record,
                used_fallback,
                fallback,
                ..
            } => {
                if *used_fallback {
                    Some(fallback.avcc_record())
                } else {
                    avcc_record.clone()
                }
            }
            _ => None,
        }
    }

    fn encode(&mut self, frame: &YuvPicture, time: f64, topology: &ComputeTopology) -> R<Vec<u8>> {
        match self {
            Self::HwAvc {
                hw,
                fallback,
                fps,
                nv12,
                avcc_record,
                used_fallback,
                frames_emitted,
            } => {
                let (y, u, v) = frame.to_yuv420p8();
                if !*used_fallback {
                    #[cfg(any(windows, target_os = "linux"))]
                    {
                        i420_to_nv12(&y, &u, &v, nv12)?;
                        let pts_us = (time * 1e6).round() as u64;
                        let packets = match hw.as_mut() {
                            #[cfg(windows)]
                            HardwareAvc::Mf(enc) => {
                                let dur_hns = 10_000_000i64 / i64::from(*fps);
                                let pts_hns = (pts_us as i64).saturating_mul(10);
                                enc.encode_frame(nv12, pts_hns, dur_hns, true)
                            }
                            #[cfg(target_os = "linux")]
                            HardwareAvc::Nvenc(enc) => {
                                let dur_us = 1_000_000u64 / u64::from(*fps);
                                enc.encode_frame(nv12, pts_us, dur_us, true)
                            }
                            #[cfg(target_os = "linux")]
                            HardwareAvc::Vulkan(enc) => {
                                let dur_us = 1_000_000u64 / u64::from(*fps);
                                enc.encode_frame(nv12, pts_us, dur_us, true)
                            }
                            #[cfg(target_os = "linux")]
                            HardwareAvc::Vaapi(enc) => {
                                let dur_us = 1_000_000u64 / u64::from(*fps);
                                enc.encode_frame(nv12, pts_us, dur_us, true)
                            }
                        };
                        if let Ok(mut pkts) = packets {
                            // render_intra requires exactly one nonempty keyframe per
                            // input picture. Never mix encoders after emitting a sample.
                            if pkts.len() == 1 && pkts[0].keyframe && !pkts[0].sample.is_empty() {
                                let pkt = pkts.remove(0);
                                if let Some(cfg) = pkt.config_record.filter(|c| !c.is_empty()) {
                                    *avcc_record = Some(cfg);
                                }
                                if avcc_record.is_some() {
                                    *frames_emitted += 1;
                                    return Ok(pkt.sample);
                                }
                            }
                        }
                        if *frames_emitted > 0 {
                            return Err(
                                "Hardware H.264 encoder failed mid-stream; rerun with accelerator cpu"
                                    .into(),
                            );
                        }
                        *used_fallback = true;
                    }
                    #[cfg(not(any(windows, target_os = "linux")))]
                    {
                        *used_fallback = true;
                    }
                }
                let (sample, _) = fallback.encode_yuv420p_checked(
                    topology,
                    &y,
                    &u,
                    &v,
                    (time * 1e6).round() as u64,
                    true,
                )?;
                if !sample.keyframe {
                    return Err("Expected an independently decodable video frame".into());
                }
                *frames_emitted += 1;
                Ok(sample.avcc_sample)
            }
            Self::Avc(encoder) => {
                let (y, u, v) = frame.to_yuv420p8();
                let (sample, _) = encoder.encode_yuv420p_checked(
                    topology,
                    &y,
                    &u,
                    &v,
                    (time * 1e6).round() as u64,
                    true,
                )?;
                if !sample.keyframe {
                    return Err("Expected an independently decodable video frame".into());
                }
                Ok(sample.avcc_sample)
            }
            Self::Hevc(encoder, depth) => {
                let converted;
                let pic = if frame.bit_depth() != *depth {
                    converted = frame.convert(*depth, frame.chroma());
                    &converted
                } else {
                    frame
                };
                Ok(encoder.encode_idr_hvcc_rc(pic)?.0)
            }
            Self::Rgba => Ok(footage::pack_b64a(&frame.to_picture16())),
            Self::Planar => Ok(footage::pack_yuv16(frame)?.1),
        }
    }
}

fn write_audio(
    source: &mut Source,
    path: &Path,
    writer: &mut Mp4Writer,
    cancel: &dyn Fn() -> bool,
) -> R<()> {
    let yolo = effective_config().mode.is_yolo();
    if source.format == "mkv" && source.audio > 0 {
        if let Decoder::Movie(reader) = &source.decoder {
            let total = reader
                .header()
                .audio_track_compressed_bytes
                .iter()
                .fold(0u64, |sum, value| sum.saturating_add(*value));
            // write_audio at 486cf20d reserves 3× the compressed track bytes.
            let _memory = BudgetLease::reserve(OPERATION, total.saturating_mul(3), yolo)?;
            if let Some(tracks) = crate::legacy_footage::matroska_compressed_audio(path)? {
                if tracks.len() != source.audio {
                    return Err("Missing Matroska soundtrack".into());
                }
                let delay = tracks.iter().map(|t| t.video_delay_ms).max().unwrap_or(0);
                writer.set_video_delay_ms(delay)?;
                for track in tracks {
                    let id = writer.add_audio(track.spec);
                    writer.set_audio_lead_ms(id, delay - track.video_delay_ms);
                    writer.set_audio_media_start(id, track.media_start)?;
                    if track.samples.len() != track.durations.len() {
                        return Err("Invalid audio timing".into());
                    }
                    for (sample, duration) in track.samples.iter().zip(track.durations) {
                        check_cancel(cancel)?;
                        writer.write_audio_sample_with_duration(id, sample, duration)?;
                    }
                }
                return Ok(());
            }
        }
    }
    for i in 0..source.audio {
        check_cancel(cancel)?;
        let _audio_memory;
        let sound = match &mut source.decoder {
            Decoder::Movie(reader) => {
                let size = *reader
                    .header()
                    .audio_track_decode_peak_bytes
                    .get(i)
                    .ok_or("Missing audio track geometry")?;
                _audio_memory = BudgetLease::reserve(OPERATION, size, yolo)?;
                reader.read_audio_track(i, None)?.0
            }
            Decoder::Tape(tape) => {
                let pcm = tape_media::decode_preserved_track_to_pcm(&tape.audio_tracks[i])?
                    .ok_or("Empty tape soundtrack")?;
                let mut sound = crate::audio_mastering::Soundtrack::new(
                    pcm.sample_rate,
                    pcm.channels,
                    pcm.samples,
                );
                sound.language = pcm.language;
                sound
            }
        };
        let depth = if sound.source_f64_samples.is_some() {
            PcmDepth::Float64
        } else if sound.source_pcm_float {
            PcmDepth::Float32
        } else {
            sound
                .source_pcm_bits
                .map(PcmDepth::from)
                .unwrap_or(PcmDepth::Float32)
        };
        // The PCM entry needs a positive rate and 1..=65535 channels (u16).
        if sound.channels == 0
            || sound.sample_rate == 0
            || sound.samples.len() % sound.channels != 0
        {
            return Err("Invalid audio track".into());
        }
        let id = writer.add_audio(AudioTrackSpec::pcm(
            "",
            sound.language,
            sound.sample_rate,
            u16::try_from(sound.channels).map_err(|_| "Too many audio channels")?,
            depth,
        ));
        if let Some(samples) = &sound.source_f64_samples {
            writer.write_pcm_samples_f64(id, samples)?;
        } else {
            writer.write_pcm_samples(id, &sound.samples)?;
        }
    }
    Ok(())
}

fn timeline(writer: &mut Mp4Writer, source: &Source) -> R<()> {
    if let Decoder::Movie(reader) = &source.decoder {
        if let Some(times) = reader.header().presentation_ns() {
            if times.len() != source.count + 1 {
                return Err("Video timeline length mismatch".into());
            }
            // One terminal presentation boundary and one positive duration
            // per sample, reduced from 10^9 nanoseconds/s to u32 movie ticks.
            let mut unit = 1_000_000_000u64;
            for pair in times.windows(2) {
                let mut delta = pair[1]
                    .checked_sub(pair[0])
                    .filter(|v| *v > 0)
                    .ok_or("Invalid video duration")?;
                while delta != 0 {
                    (unit, delta) = (delta, unit % delta);
                }
            }
            let durations = times
                .windows(2)
                .map(|p| {
                    u32::try_from((p[1] - p[0]) / unit)
                        .map_err(|_| "Picture duration exceeds the movie clock".to_owned())
                })
                .collect::<R<Vec<_>>>()?;
            writer.set_picture_rate((1_000_000_000 / unit) as u32, durations[0])?;
            return writer.set_video_durations(&durations);
        }
    }
    writer.set_picture_rate(source.rate.0, source.rate.1)
}

struct Stage(PathBuf);

impl Drop for Stage {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn destination(path: &Path, source: &Path, overwrite: bool) -> R<bool> {
    let mov = match path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
        .as_str()
    {
        "mp4" | "m4v" => false,
        "mov" => true,
        _ => return Err("Choose a .mov, .mp4 or .m4v output".into()),
    };
    match fs::symlink_metadata(path) {
        Ok(m) if !m.is_file() || disc_os_ffi::fs::same_file_identity(path, source) => {
            return Err("Output must be a regular file distinct from the source".into());
        }
        Ok(_) if !overwrite => {
            return Err("Output already exists. Choose another path or enable overwrite".into())
        }
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
            return Err(format!("Cannot inspect output: {e}"))
        }
        _ => {}
    }
    Ok(mov)
}

struct Export<'a> {
    source: &'a Path,
    output: &'a Path,
    overwrite: bool,
    mov: bool,
    bitrate: u32,
}

impl Export<'_> {
    fn render(
        &self,
        source: &mut Source,
        plan: &Plan,
        settings: Settings,
        topology: &ComputeTopology,
        receipt: &mut ComputeReceipt,
        cancel: &dyn Fn() -> bool,
    ) -> R<Value> {
        check_cancel(cancel)?;
        let first = source.frame(0)?;
        let (mut encoder, mut format, hw_note) =
            Encoder::new(&first, source, settings, topology, self.mov, self.bitrate)?;
        if let Some(note) = hw_note {
            if receipt.fallback_reason.is_none() {
                receipt.fallback_reason = Some(note);
            }
        }
        let codec = String::from_utf8_lossy(&format.codec).into_owned();
        let (temporary, mut file) =
            mp4::open_unique_scratch_file(self.output, if self.mov { "mov" } else { "mp4" })?;
        let stage = Stage(temporary);
        let iso = matches!(source.format, "mp4" | "mov");
        // Movie fiel count/order pairs: progressive 1/0, top first 2/9,
        // bottom first 2/14 (Export::render at 486cf20d).
        let field_order = match &source.decoder {
            Decoder::Tape(tape) => match tape.frames[0].field_order {
                MediaFieldOrder::TopFieldFirst => Some((2, 9)),
                MediaFieldOrder::BottomFieldFirst => Some((2, 14)),
                MediaFieldOrder::Progressive => Some((1, 0)),
                MediaFieldOrder::Unknown => None,
            },
            _ => None,
        };
        let mut write_frames = |count: usize,
                                write: &mut dyn FnMut(&[u8]) -> R<()>|
         -> R<Option<Vec<u8>>> {
            if count != source.count {
                return Err("Source frame count changed".into());
            }
            for i in 0..count {
                check_cancel(cancel)?;
                // An untouched RGB sample must avoid even the last bit of
                // rounding from a round trip through the working matrix.
                if matches!(encoder, Encoder::Rgba) && plan.corrections[i] == Default::default() {
                    if let Decoder::Movie(reader) = &mut source.decoder {
                        if let PrecisionFrame::Rgb16(pic) = reader.load_frame(i)? {
                            write(&footage::pack_b64a(&pic))?;
                            continue;
                        }
                    }
                }
                let frame = source.frame(i)?;
                let (restored, frame_receipt) = plan.restore_with_receipt(i, &frame, topology)?;
                receipt.merge(&frame_receipt);
                let sample = encoder.encode(&restored, source.time(i), topology)?;
                check_cancel(cancel)?;
                write(&sample)?;
            }
            Ok(encoder.updated_avcc())
        };
        if iso {
            render_intra(
                self.source,
                &mut file,
                self.mov,
                cancel,
                |_, count, write| {
                    if let Some(avcc) = write_frames(count, write)? {
                        format.config = Some((*b"avcC", avcc));
                    }
                    Ok(format)
                },
            )?;
        } else {
            let mut writer = Mp4Writer::create_with_file(
                &stage.0,
                file.try_clone().map_err(|e| e.to_string())?,
                first.width(),
                first.height(),
                1,
                &Default::default(),
                &[],
            )?;
            writer.set_yolo(effective_config().mode.is_yolo())?;
            if self.mov {
                writer.set_brand(Mp4Brand::QuickTime);
            }
            let (tag, data) = format.config.unwrap_or_default();
            writer.set_video_codec(format.codec, tag, data);
            if let Some((count, order)) = field_order {
                writer.set_field_order(count, order);
            }
            let color = first.color();
            writer.set_color_info(
                color.primaries,
                color.transfer_characteristics,
                color.matrix_coefficients,
                color.full_range,
            );
            if let Some(avcc) = write_frames(plan.corrections.len(), &mut |sample| {
                writer.write_video_sample(sample, true)
            })? {
                writer.set_video_codec(format.codec, *b"avcC", avcc);
            }
            timeline(&mut writer, source)?;
            write_audio(source, self.source, &mut writer, cancel)?;
            check_cancel(cancel)?;
            writer.finish()?;
        }
        receipt.media_encoder = Some(encoder.backend_label().to_owned());
        file.sync_all()
            .map_err(|e| format!("Cannot sync video: {e}"))?;
        drop(file);
        check_cancel(cancel)?;
        let header = footage::probe_precision_header(&stage.0)?;
        if (header.width, header.height) != (first.width() as usize, first.height() as usize)
            || header.frame_count != source.count
            || header.audio_tracks != source.audio
        {
            return Err("Staged video dimensions, frame count or soundtrack count changed".into());
        }
        let verify_cache_frames =
            settings.effective_read_cache_frames(topology.memory.policy, source.count);
        let mut verification = PrecisionVideoReader::open(&stage.0, verify_cache_frames)?;
        verification.load_frame(0)?;
        verification.load_frame(source.count - 1)?;
        drop(verification);
        let result = json!({"path":self.output, "codec":codec, "bit_depth":header.bit_depth,
            "chroma":header.chroma.label(), "audio_tracks":header.audio_tracks,
            "bytes":fs::metadata(&stage.0).map_err(|e| e.to_string())?.len()});
        destination(self.output, self.source, self.overwrite)?;
        check_cancel(cancel)?;
        if self.overwrite {
            fs::rename(&stage.0, self.output)
        } else {
            fs::hard_link(&stage.0, self.output)
        }
        .map_err(|e| format!("Cannot publish video: {e}"))?;
        Ok(result)
    }
}

pub fn operation(input: &Value, stop: Option<&AtomicBool>) -> R<Value> {
    run(input, &|| {
        stop.is_some_and(|flag| flag.load(Ordering::Acquire)) || crate::net::operation_cancelled()
    })
}

fn run(input: &Value, cancel: &dyn Fn() -> bool) -> R<Value> {
    check_cancel(cancel)?;
    let mut options = input
        .as_object()
        .ok_or("Expected color restoration settings")?
        .clone();
    for field in ["action", "source", "output", "overwrite"] {
        options.remove(field);
    }
    let (settings, bitrate) = tuning(&options)?;
    let path = |key: &str| {
        input[key]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .map(Path::new)
            .ok_or_else(|| format!("Provide a {key} path"))
    };
    let input_path = path("source")?;
    let action = input["action"].as_str().unwrap_or("restore");
    let export = match action {
        "analyze" => {
            if input.get("output").is_some() || input.get("overwrite").is_some() {
                return Err("Output and overwrite belong to restore".into());
            }
            None
        }
        "restore" => {
            let output = path("output")?;
            let overwrite = input["overwrite"].as_bool().unwrap_or(false);
            Some(Export {
                source: input_path,
                output,
                overwrite,
                bitrate,
                mov: destination(output, input_path, overwrite)?,
            })
        }
        _ => return Err("Choose analyze or restore".into()),
    };
    let topology = active_topology(resolve_hw_accelerators(settings.accelerator));
    let mut source = Source::open(input_path, settings, &topology)?;
    let plan = source.analyze(settings, &topology, cancel)?;
    let mut receipt = plan.compute_receipt(&topology);
    let shots: Vec<_> = plan.shots.iter().map(|shot| {
        let correction = plan.corrections[(shot.start + shot.end) / 2];
        json!({
            "start_frame":shot.start, "end_frame_exclusive":shot.end,
            "start_seconds":source.time(shot.start), "end_seconds":source.time(shot.end),
            "cut_score":shot.cut_score, "black_point":shot.black, "white_point":shot.white,
            "white_balance":{"shadow_cb_cr":shot.balance.axis[0],"highlight_cb_cr":shot.balance.axis[1],
                             "neutral_support":shot.balance.support},
            "chroma_rms":shot.chroma_rms, "color_fade":shot.fade,
            "confidence":shot.confidence,
            "midpoint_correction":{"shadow_cb_cr":correction.cast[0],"highlight_cb_cr":correction.cast[1],
                "chroma_gain":1.0 + correction.chroma_boost,
                "black_shift":-correction.shadows, "white_shift":correction.highlights}
        })
    }).collect();
    let mut response = json!({"operation":OPERATION, "action":action, "source":input_path,
        "frames":source.count, "frame_rate":source.rate, "audio_tracks":source.audio,
        "duration_seconds":source.time(source.count), "shot_count":shots.len(), "shots":shots,
        "settings":options, "workers":settings.worker_count(&topology), "threads_used":plan.threads,
        "read_cache_frames":source.read_cache_frames, "accelerator":settings.accelerator.key(),
        "min_chroma_tile":settings.min_chroma_tile,
        "resource_mode":effective_config().mode.key()});
    check_cancel(cancel)?;
    if let Some(export) = export {
        response["video"] = export.render(
            &mut source,
            &plan,
            settings,
            &topology,
            &mut receipt,
            cancel,
        )?;
        response["output"] = input["output"].clone();
    }
    response["compute"] = receipt.to_json();
    Ok(response)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn faded_color_restoration_cancel_after_encoding_keeps_existing_file() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("color-publication");
        let source = data.path.join("input.mov");
        let output = data.path.join("output.mov");
        let mut movie = Mp4Writer::create(&source, 32, 32, 25, &Default::default(), &[]).unwrap();
        movie.set_brand(Mp4Brand::QuickTime);
        movie.set_video_codec(*b"b64a", [0; 4], Vec::new());
        let bytes: Vec<_> = (0..1024)
            .flat_map(|x| {
                let light = 8000 + x * 44;
                [u16::MAX, light + 2048, light, light - 1024]
                    .into_iter()
                    .flat_map(u16::to_be_bytes)
            })
            .collect();
        for _ in 0..3 {
            movie.write_video_sample(&bytes, true).unwrap();
        }
        movie.finish().unwrap();
        fs::write(&output, b"existing recording").unwrap();
        let request = json!({"source":source,"output":output,"overwrite":true,"strength":0.0});
        let staged = || {
            fs::read_dir(&data.path).unwrap().flatten().find(|e| {
                e.file_name()
                    .to_string_lossy()
                    .starts_with(".output.mov.tmp-")
            })
        };
        let cancelled = run(&request, &|| {
            staged().is_some_and(|e| e.metadata().unwrap().len() > bytes.len() as u64 * 2)
        });
        assert!(cancelled.unwrap_err().contains("cancelled"));
        assert!(staged().is_none());
        assert_eq!(fs::read(&output).unwrap(), b"existing recording");
        let stop = AtomicBool::new(true);
        assert!(
            crate::engine_cli::operation_cancellable(OPERATION, &request.to_string(), &stop)
                .unwrap_err()
                .contains("cancelled")
        );
        assert_eq!(fs::read(&output).unwrap(), b"existing recording");
        run(&request, &|| false).unwrap();
        let tracks = mp4::read_tracks(&output).unwrap();
        let mut file = File::open(&output).unwrap();
        for i in 0..3 {
            assert_eq!(mp4::read_sample(&mut file, &tracks[0], i).unwrap(), bytes);
        }
    }

    #[test]
    fn faded_color_restoration_wires_default_accelerators_and_configurable_read_cache() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("color-accel-cache");
        let source = data.path.join("input.mov");
        let output = data.path.join("output.mov");
        let mut movie = Mp4Writer::create(&source, 32, 32, 25, &Default::default(), &[]).unwrap();
        movie.set_brand(Mp4Brand::QuickTime);
        movie.set_video_codec(*b"b64a", [0; 4], Vec::new());
        let bytes: Vec<_> = (0..1024)
            .flat_map(|x| {
                let light = 8000 + x * 44;
                [u16::MAX, light + 2048, light, light - 1024]
                    .into_iter()
                    .flat_map(u16::to_be_bytes)
            })
            .collect();
        for _ in 0..3 {
            movie.write_video_sample(&bytes, true).unwrap();
        }
        movie.finish().unwrap();

        let auto = run(&json!({"action":"analyze","source":source}), &|| false).unwrap();
        assert_eq!(auto["accelerator"], "auto");
        assert_eq!(auto["compute"]["accelerators_enabled"], true);
        assert_eq!(
            auto["read_cache_frames"],
            disc_library::faded_color_restoration::DEFAULT_STANDARD_READ_CACHE_FRAMES
        );

        let explicit = run(
            &json!({
                "action":"restore",
                "source":source,
                "output":output,
                "accelerator":"cpu",
                "read_cache_frames":11
            }),
            &|| false,
        )
        .unwrap();
        assert_eq!(explicit["accelerator"], "cpu");
        assert_eq!(explicit["compute"]["accelerators_enabled"], false);
        assert_eq!(explicit["compute"]["selected_backend"], "cpu_scalar");
        assert_eq!(explicit["compute"]["media_encoder"], "b64a");
        assert_eq!(explicit["read_cache_frames"], 11);
    }
}
