//! Streaming adapter for joint restoration. Only two source pictures and
//! their common field are needed, regardless of the output frame rate.
use crate::footage::{self, PrecisionFrame, PrecisionHeader, PrecisionVideoReader};
use crate::media_pipeline::{
    active_topology,
    compute::ComputeTopology,
    h264::{self, EncoderPreference, H264EncoderConfig, RealH264Encoder},
    mp4::{self, AudioTrackSpec, Mp4Brand, Mp4Track, Mp4Writer, PcmDepth, PcmOrder},
    source::{self, SourceKind},
    types::{MediaTags, MemoryPolicy},
};
use crate::screen_capture::studio::recorder::LiveVideoEncoder;
use disc_library::{
    memory_budget::BudgetLease,
    space_time_restoration::{
        AcceleratorMode, Codec, DeviceReceipt, Engine, Frame, Interval, MotionField, Options,
        StageReceipt, Timeline,
    },
    time_remap::{ChromaSubsampling, ColorMetadata},
};
use serde_json::{json, Value};
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
};

#[derive(Default)]
pub(crate) struct Progress {
    pub cancel: AtomicBool,
    completed: AtomicUsize,
    total: AtomicUsize,
}

impl Progress {
    pub fn status(&self) -> String {
        let done = self.completed.load(Ordering::Relaxed);
        let total = self.total.load(Ordering::Relaxed);
        if self.cancel.load(Ordering::Acquire) {
            "Cancelling restoration…".into()
        } else if total == 0 {
            "Reading source timing…".into()
        } else if done == total {
            "Finishing movie…".into()
        } else {
            format!("Restoring video   {done} / {total} frames")
        }
    }
}

struct Staged(PathBuf);

impl Drop for Staged {
    fn drop(&mut self) {
        if !self.0.as_os_str().is_empty() {
            let _ = fs::remove_file(&self.0);
        }
    }
}

fn check(cancelled: &dyn Fn() -> bool) -> Result<(), String> {
    if cancelled() {
        Err("Space-time restoration cancelled".into())
    } else {
        Ok(())
    }
}

fn load(reader: &mut PrecisionVideoReader, index: usize) -> Result<Frame, String> {
    Ok(match reader.load_frame(index)? {
        PrecisionFrame::Yuv(p) => Frame::yuv(&p),
        PrecisionFrame::Rgb16(p) => Frame::rgb(&p),
    })
}

// Pass through encoded packets with their sample durations, edit offsets,
// labels and default flags. The output audio clock is the sampling rate.
fn packet_spec(t: &Mp4Track) -> Result<AudioTrackSpec, String> {
    let (rate, channels) = (t.sample_rate, t.channels);
    if rate == 0
        || channels == 0
        || t.timescale != rate
        || t.sizes.len() != t.sample_durations.len()
    {
        return Err(format!("Cannot preserve audio clock for {}", t.name));
    }
    let spec = match t.codec.as_str() {
        "mp4a" => {
            let config = t.aac_config();
            let (hz, layout) = crate::media_pipeline::aac_lc::validate_aac_lc_config(config)?;
            if hz != rate || layout != channels || config.len() < 2 {
                return Err("Audio sample description does not match its clock or layout".into());
            }
            AudioTrackSpec::aac(&t.name, t.language, rate, channels, [config[0], config[1]])
        }
        "ac-3" => AudioTrackSpec::ac3(&t.name, t.language, rate, channels),
        "alac" if !t.alac_cookie.is_empty() => {
            AudioTrackSpec::alac(&t.name, t.language, rate, channels, t.alac_cookie.clone())
        }
        _ if t.pcm.is_some() => {
            AudioTrackSpec::pcm(&t.name, t.language, rate, channels, t.pcm.unwrap().depth)
        }
        _ => return Err(format!("Cannot preserve {} audio in this movie", t.codec)),
    };
    Ok(spec)
}

fn copy_tracks(
    source: &Path,
    tracks: &[Mp4Track],
    writer: &mut Mp4Writer,
    yolo: bool,
    cancelled: &dyn Fn() -> bool,
) -> Result<(), String> {
    let mut file = File::open(source).map_err(|e| e.to_string())?;
    let length = file.metadata().map_err(|e| e.to_string())?.len();
    let mut largest = 0;
    for t in tracks
        .iter()
        .filter(|t| t.is_audio() || (t.is_subtitle() && t.codec == "tx3g"))
    {
        if t.sizes.len() != t.offsets.len() || t.sizes.len() != t.sample_durations.len() {
            return Err("Incomplete sound or caption sample table".into());
        }
        for (&size, &offset) in t.sizes.iter().zip(&t.offsets) {
            if offset
                .checked_add(u64::from(size))
                .is_none_or(|end| end > length)
            {
                return Err("Sound or caption packet extends beyond the source movie".into());
            }
            largest = largest.max(size);
        }
    }
    let _buffer = BudgetLease::reserve("restoration packet", u64::from(largest), yolo)?;
    let mut packet = Vec::new();
    packet
        .try_reserve_exact(largest as usize)
        .map_err(|_| "Cannot allocate movie packet")?;
    for t in tracks.iter().filter(|t| t.is_audio()) {
        let id = writer.add_audio(packet_spec(t)?);
        writer.set_audio_default(id, t.enabled);
        writer.set_audio_media_start(id, t.media_start)?;
        writer.set_audio_lead_ms(id, t.start_delay_ms);
        for (i, &duration) in t.sample_durations.iter().enumerate() {
            check(cancelled)?;
            mp4::read_sample_into(&mut file, t, i, &mut packet)?;
            if let Some(pcm) = t.pcm {
                let bytes = usize::from(pcm.depth.bits() / 8);
                let order = if pcm.depth == PcmDepth::Bits16 {
                    PcmOrder::Little
                } else {
                    PcmOrder::Big
                };
                if packet.len() % (bytes * usize::from(t.channels)) != 0 {
                    return Err("Incomplete PCM sound packet".into());
                }
                if pcm.order != order {
                    for value in packet.chunks_exact_mut(bytes) {
                        value.reverse();
                    }
                }
            } else if t.codec == "mp4a" {
                mp4::clean_aac_sample(&mut packet)?;
            }
            writer.write_audio_sample_with_duration(id, &packet, duration)?;
        }
    }
    for t in tracks
        .iter()
        .filter(|t| t.is_subtitle() && t.codec == "tx3g")
    {
        if t.timescale == 0 {
            return Err("Invalid caption clock".into());
        }
        let id = writer.add_text_subtitle(mp4::SubtitleTrackSpec {
            name: t.name.clone(),
            language_iso639_2: t.language,
            width: t.width,
            height: t.height,
            palette_yuv: [0; 64],
            enabled: t.enabled,
        });
        let millis = |tick: u64| {
            ((u128::from(tick) * 1000 + u128::from(t.timescale / 2)) / u128::from(t.timescale))
                as u64
        };
        let mut tick = 0u64;
        for (i, &duration) in t.sample_durations.iter().enumerate() {
            check(cancelled)?;
            mp4::read_sample_into(&mut file, t, i, &mut packet)?;
            let start = millis(tick);
            tick += u64::from(duration);
            writer.write_subtitle_sample(
                id,
                t.start_delay_ms + start,
                millis(tick) - start,
                &packet,
            )?;
        }
    }
    Ok(())
}

fn decoded_audio(
    reader: &mut PrecisionVideoReader,
    writer: &mut Mp4Writer,
    yolo: bool,
    cancelled: &dyn Fn() -> bool,
) -> Result<(), String> {
    for i in 0..reader.header().audio_tracks {
        check(cancelled)?;
        let bytes = reader.header().audio_track_decode_peak_bytes[i];
        let _lease = BudgetLease::reserve("restoration audio", bytes, yolo)?;
        let (track, _) = reader.read_audio_track(i, (!yolo).then_some(bytes))?;
        let channels = u16::try_from(track.channels)
            .ok()
            .filter(|&n| n > 0)
            .ok_or("Invalid channel count")?;
        let id = writer.add_audio(AudioTrackSpec::pcm(
            track.name,
            track.language,
            track.sample_rate,
            channels,
            PcmDepth::Float32,
        ));
        for samples in track.samples.chunks(4096 * track.channels) {
            check(cancelled)?;
            writer.write_pcm_samples(id, samples)?;
        }
    }
    Ok(())
}

const HARDWARE_RETRY_PREFIX: &str = "space-time hardware retry: ";

struct HardwareH264 {
    encoder: Box<LiveVideoEncoder>,
    pixel_buffer: Vec<u8>,
    config_set: bool,
    submitted_frames: usize,
    written_frames: usize,
    host_bytes_submitted: u64,
    adapter_label: String,
}

enum H264Backend {
    Cpu(Box<RealH264Encoder>),
    Hardware(HardwareH264),
}

enum EncoderKind {
    H264(H264Backend),
    Yuv,
    Rgba,
}

struct Encoder {
    kind: EncoderKind,
    fallback_reason: Option<String>,
}

fn select_hardware_encoder<T>(
    allowed: bool,
    full_range: bool,
    open: impl FnOnce() -> Result<T, String>,
) -> (Option<T>, Option<String>) {
    if !allowed {
        return (None, None);
    }
    if full_range {
        return (
            None,
            Some("full-range H.264 requires the deterministic CPU encoder".into()),
        );
    }
    match open() {
        Ok(encoder) => (Some(encoder), None),
        Err(reason) => (
            None,
            Some(format!(
                "no compatible native H.264 media encoder: {reason}"
            )),
        ),
    }
}

impl Encoder {
    fn new(
        writer: &mut Mp4Writer,
        options: &Options,
        header: &PrecisionHeader,
        rate: (u32, u32),
        (width, height): (u32, u32),
        accelerators_allowed: bool,
        prior_fallback_reason: Option<String>,
    ) -> Result<Self, String> {
        let avc_size = width >= 16 && height >= 16 && width % 2 == 0 && height % 2 == 0;
        let codec = match options.video_codec {
            Codec::Auto if header.has_alpha || (!header.is_native_yuv && header.bit_depth > 8) => {
                Codec::Rgba16
            }
            Codec::Auto
                if !avc_size
                    || header.bit_depth > 8
                    || header.chroma != ChromaSubsampling::Yuv420 =>
            {
                Codec::Yuv16
            }
            Codec::Auto => Codec::H264,
            other => other,
        };
        if header.has_alpha && codec != Codec::Rgba16 {
            return Err("Select auto or rgba16 to preserve source alpha".into());
        }
        if codec != Codec::H264 && (options.bitrate_kbps != 0 || options.keyframe_interval != 0) {
            return Err("Bitrate and keyframe interval apply to H.264 video only".into());
        }
        let pixels = u64::from(width) * u64::from(height);
        match codec {
            Codec::H264 => {
                if !avc_size {
                    return Err(
                        "H.264 requires even output dimensions of at least 16 pixels".into(),
                    );
                }
                let bitrate = if options.bitrate_kbps == 0 {
                    // Scale the default with the actual sample throughput.
                    let samples = u128::from(pixels) * u128::from(rate.0);
                    u32::try_from(samples.div_ceil(u128::from(rate.1) * 5000))
                        .map_err(|_| "Automatic video bitrate overflow")?
                } else {
                    options.bitrate_kbps
                };
                let mut cfg = H264EncoderConfig::new_rational(
                    width as usize,
                    height as usize,
                    rate.0,
                    rate.1,
                    bitrate,
                );
                cfg.encoder_preference = EncoderPreference::ForceSoftware;
                if options.keyframe_interval > 0 {
                    cfg.keyframe_interval = options.keyframe_interval;
                }
                cfg.full_range = header.color.full_range;
                cfg.color_primaries = header.color.primaries.try_into().ok();
                cfg.transfer_characteristics =
                    header.color.transfer_characteristics.try_into().ok();
                cfg.matrix_coefficients = header.color.matrix_coefficients.try_into().ok();
                let gop = cfg.keyframe_interval.max(1);
                let fps = h264::rounded_fps(rate.0, rate.1);
                let (hardware, fallback_reason) =
                    select_hardware_encoder(accelerators_allowed, header.color.full_range, || {
                        LiveVideoEncoder::open_hardware_h264(
                            width as usize,
                            height as usize,
                            fps,
                            bitrate,
                            gop,
                        )
                    });
                if hardware.is_some() || fallback_reason.is_some() {
                    let fallback_reason = fallback_reason.or(prior_fallback_reason);
                    if let Some(encoder) = hardware {
                        let adapter_label = encoder.label();
                        return Ok(Self {
                            kind: EncoderKind::H264(H264Backend::Hardware(HardwareH264 {
                                encoder: Box::new(encoder),
                                pixel_buffer: Vec::new(),
                                config_set: false,
                                submitted_frames: 0,
                                written_frames: 0,
                                host_bytes_submitted: 0,
                                adapter_label,
                            })),
                            fallback_reason,
                        });
                    }
                    let encoder = Box::new(RealH264Encoder::with_config(cfg));
                    writer.set_video_config(encoder.avcc_record());
                    return Ok(Self {
                        kind: EncoderKind::H264(H264Backend::Cpu(encoder)),
                        fallback_reason,
                    });
                }
                let encoder = Box::new(RealH264Encoder::with_config(cfg));
                writer.set_video_config(encoder.avcc_record());
                Ok(Self {
                    kind: EncoderKind::H264(H264Backend::Cpu(encoder)),
                    fallback_reason: prior_fallback_reason,
                })
            }
            Codec::Yuv16 | Codec::Rgba16 => {
                let rgba = codec == Codec::Rgba16;
                if pixels * if rgba { 8 } else { 6 } > u64::from(u32::MAX) {
                    return Err("Uncompressed picture exceeds the movie sample size field".into());
                }
                writer.set_video_codec(if rgba { *b"b64a" } else { *b"Y416" }, [0; 4], Vec::new());
                let fallback_reason = prior_fallback_reason.or_else(|| {
                    accelerators_allowed.then(|| {
                        "selected uncompressed precision and alpha format has no compatible native media encoder".into()
                    })
                });
                Ok(Self {
                    kind: if rgba {
                        EncoderKind::Rgba
                    } else {
                        EncoderKind::Yuv
                    },
                    fallback_reason,
                })
            }
            Codec::Auto => unreachable!(),
        }
    }

    fn write(
        &mut self,
        writer: &mut Mp4Writer,
        cpu: &ComputeTopology,
        frame: &Frame,
        color: ColorMetadata,
        ns: u64,
        fps: u32,
        key: bool,
    ) -> Result<(), String> {
        match &mut self.kind {
            EncoderKind::H264(H264Backend::Cpu(enc)) => {
                let (y, u, v) = frame.to_yuv(color)?.to_yuv420p8();
                let (sample, _) = enc.encode_yuv420p_checked(cpu, &y, &u, &v, ns / 1000, key)?;
                writer.write_video_sample(&sample.avcc_sample, sample.keyframe)
            }
            EncoderKind::H264(H264Backend::Hardware(hw)) => {
                let (y, u, v) = frame.to_yuv(color)?.to_yuv420p8();
                hw.submitted_frames += 1;
                let pts_ms = ns.saturating_add(500_000) / 1_000_000;
                let emitted = hw
                    .encoder
                    .encode_i420(cpu, &y, &u, &v, &mut hw.pixel_buffer, fps, pts_ms, key)
                    .map_err(|error| {
                        format!("{HARDWARE_RETRY_PREFIX}{}: {error}", hw.adapter_label)
                    })?;
                hw.host_bytes_submitted = hw
                    .host_bytes_submitted
                    .saturating_add(hw.pixel_buffer.len() as u64);
                for packet in emitted {
                    if packet.codec != disc_os_ffi::h264_annexb::LiveVideoCodec::H264 {
                        return Err(format!(
                            "{HARDWARE_RETRY_PREFIX}{} returned a non-H.264 access unit",
                            hw.adapter_label
                        ));
                    }
                    if !hw.config_set {
                        if let Some(config) = packet.config_record {
                            writer.set_video_config(config);
                            hw.config_set = true;
                        }
                    }
                    writer
                        .write_video_sample(&packet.sample, packet.keyframe)
                        .map_err(|error| {
                            format!("{HARDWARE_RETRY_PREFIX}{}: {error}", hw.adapter_label)
                        })?;
                    hw.written_frames += 1;
                }
                Ok(())
            }
            EncoderKind::Yuv => {
                writer.write_video_sample(&footage::pack_yuv16(&frame.to_yuv(color)?)?.1, true)
            }
            EncoderKind::Rgba => {
                writer.write_video_sample(&footage::pack_b64a(&frame.to_picture(color)?), true)
            }
        }
    }

    fn finish(&mut self, writer: &mut Mp4Writer) -> Result<(), String> {
        let EncoderKind::H264(H264Backend::Hardware(hw)) = &mut self.kind else {
            return Ok(());
        };
        for packet in hw.encoder.flush_frames() {
            if packet.codec != disc_os_ffi::h264_annexb::LiveVideoCodec::H264 {
                return Err(format!(
                    "{HARDWARE_RETRY_PREFIX}{} returned a non-H.264 flush packet",
                    hw.adapter_label
                ));
            }
            if !hw.config_set {
                if let Some(config) = packet.config_record {
                    writer.set_video_config(config);
                    hw.config_set = true;
                }
            }
            writer
                .write_video_sample(&packet.sample, packet.keyframe)
                .map_err(|error| {
                    format!("{HARDWARE_RETRY_PREFIX}{} flush: {error}", hw.adapter_label)
                })?;
            hw.written_frames += 1;
        }
        if !hw.config_set || hw.written_frames != hw.submitted_frames {
            return Err(format!(
                "{HARDWARE_RETRY_PREFIX}{} emitted {} of {} pictures with configuration={}",
                hw.adapter_label, hw.written_frames, hw.submitted_frames, hw.config_set
            ));
        }
        Ok(())
    }

    fn hardware(&self) -> Option<&HardwareH264> {
        match &self.kind {
            EncoderKind::H264(H264Backend::Hardware(hw)) => Some(hw),
            _ => None,
        }
    }

    fn device_id(&self) -> String {
        self.hardware().map_or_else(
            || "cpu:0".into(),
            |hw| hw.encoder.execution_device_id().to_owned(),
        )
    }

    fn engine_name(&self) -> String {
        self.hardware().map_or_else(
            || match &self.kind {
                EncoderKind::H264(_) => "owned-h264-cpu".into(),
                EncoderKind::Yuv => "owned-yuv16-cpu".into(),
                EncoderKind::Rgba => "owned-rgba16-cpu".into(),
            },
            |hw| hw.adapter_label.clone(),
        )
    }

    fn precision_bits(&self) -> u8 {
        match &self.kind {
            EncoderKind::H264(_) => 8,
            EncoderKind::Yuv | EncoderKind::Rgba => 16,
        }
    }

    fn host_bytes_submitted(&self) -> u64 {
        self.hardware().map_or(0, |hw| hw.host_bytes_submitted)
    }

    fn adapter_frames(&self) -> usize {
        self.hardware().map_or(0, |hw| hw.written_frames)
    }
}

pub(crate) fn operation(
    input: &Value,
    cancel: Option<&AtomicBool>,
    progress: Option<&Progress>,
) -> Result<Value, String> {
    operation_with_stop(
        input,
        &|| cancel.is_some_and(|flag| flag.load(Ordering::Acquire)),
        progress,
    )
}

pub(crate) fn operation_with_stop(
    input: &Value,
    stop: &(dyn Fn() -> bool + Sync),
    progress: Option<&Progress>,
) -> Result<Value, String> {
    let accelerators_allowed = crate::timecode_slate::accelerators_enabled_by_policy();
    match operation_attempt(input, stop, progress, accelerators_allowed, None) {
        Err(error) if accelerators_allowed => {
            let Some(reason) = error.strip_prefix(HARDWARE_RETRY_PREFIX) else {
                return Err(error);
            };
            if let Some(progress) = progress {
                progress.completed.store(0, Ordering::Relaxed);
                progress.total.store(0, Ordering::Relaxed);
            }
            operation_attempt(input, stop, progress, false, Some(reason.to_owned()))
        }
        result => result,
    }
}

fn operation_attempt(
    input: &Value,
    stop: &(dyn Fn() -> bool + Sync),
    progress: Option<&Progress>,
    accelerators_allowed: bool,
    prior_fallback_reason: Option<String>,
) -> Result<Value, String> {
    // Structured agent requests can carry a thread-local token. Capture it
    // before dispatch so the workers also observe the caller's cancellation.
    let token = crate::net::operation_token();
    let cancelled = || {
        stop()
            || token
                .as_ref()
                .is_some_and(|flag| flag.load(Ordering::Acquire))
            || disc_os_ffi::fs::shutdown_requested()
    };
    let started = std::time::Instant::now();
    check(&cancelled)?;
    let fields = input.as_object().ok_or("Expected restoration fields")?;
    let options = Options::parse(fields)?;
    let source = Path::new(
        fields
            .get("source")
            .or_else(|| fields.get("source_path"))
            .and_then(Value::as_str)
            .ok_or("Missing source")?,
    );
    let output = Path::new(input["output"].as_str().ok_or("Missing output")?);
    if !source.is_file() {
        return Err(format!("Missing video source {}", source.display()));
    }
    crate::container_recording::validate_safe_new_output_path(output)?;
    let extension = output
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if !matches!(extension.as_str(), "mp4" | "mov") {
        return Err("Choose an MP4 or MOV output".into());
    }
    let compute_accelerators_allowed = match options.accelerator {
        AcceleratorMode::Cpu => false,
        AcceleratorMode::Auto => accelerators_allowed,
        AcceleratorMode::Gpu | AcceleratorMode::Npu => true,
    };
    let encoder_accelerators_allowed =
        accelerators_allowed && options.accelerator != AcceleratorMode::Cpu;
    let mut cpu = active_topology(compute_accelerators_allowed);
    if options.workers > 0 {
        cpu.default_workers = options.workers;
    }
    let yolo = cpu.memory.policy == MemoryPolicy::Yolo;
    let probe = footage::probe_precision_header(source)?;
    let dims = options.dimensions(probe.width, probe.height)?;
    // Reserve the reader, four-frame sliding window, motion pyramid, dense
    // tracks, spatial bins, IBP residuals, gathered output and encoder before
    // any decoding.
    let source_pixels = probe.width as u128 * probe.height as u128;
    let output_pixels = u128::from(dims.0) * u128::from(dims.1);
    let loaded = if probe.supports_streaming {
        0
    } else {
        source_pixels * 8 * probe.frame_count as u128 + u128::from(probe.estimated_audio_bytes)
    };
    let bytes = source_pixels * 320 + output_pixels * 80 + loaded + probe.frame_count as u128 * 64;
    let _lease = BudgetLease::reserve(
        "restoration pictures",
        bytes.try_into().map_err(|_| "Picture size overflow")?,
        yolo,
    )?;
    let mut reader = PrecisionVideoReader::open(source, 2)?;
    let _decode = BudgetLease::reserve("restoration decode", reader.decode_group_bytes()?, yolo)?;
    let header = reader.header().clone();
    if header.width != probe.width || header.height != probe.height {
        return Err("Source geometry changed while opening".into());
    }
    let clock = Timeline::new(
        options.rate,
        header.fps,
        header.frame_count,
        header.presentation_ns(),
    )?;
    let _index = BudgetLease::reserve("restoration timing", clock.frames as u64 * 4, yolo)?;
    let mut durations = Vec::new();
    durations
        .try_reserve_exact(clock.frames)
        .map_err(|_| "Cannot allocate picture times")?;
    if let Some(p) = progress {
        p.total.store(clock.frames, Ordering::Relaxed);
    }
    let iso = matches!(source::detect(source), Ok(SourceKind::Mp4));
    let tracks = iso
        .then(|| mp4::read_tracks_budgeted(source, yolo))
        .transpose()?;
    let chapters = if iso {
        mp4::read_chapters(source)?
    } else {
        Vec::new()
    };
    check(&cancelled)?;
    if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let tags = MediaTags {
        title: if iso {
            mp4::read_mp4_title(source)?.unwrap_or_default()
        } else {
            String::new()
        },
        ..MediaTags::default()
    };
    let (path, file) = mp4::open_unique_scratch_file(output, "restoration")?;
    let mut stage = Staged(path);
    let mut writer = Mp4Writer::create_with_file(
        &stage.0,
        file,
        dims.0,
        dims.1,
        h264::rounded_fps(clock.rate.0, clock.rate.1),
        &tags,
        &chapters,
    )?;
    writer.set_yolo(yolo)?;
    if extension == "mov" {
        writer.set_brand(Mp4Brand::QuickTime);
    }
    let mut encoder = Encoder::new(
        &mut writer,
        &options,
        &header,
        clock.rate,
        dims,
        encoder_accelerators_allowed,
        prior_fallback_reason,
    )?;
    let color = header.color;
    writer.set_color_info(
        color.primaries,
        color.transfer_characteristics,
        color.matrix_coefficients,
        color.full_range,
    );
    if let Some(icc) = header.icc_profile.as_ref() {
        writer.set_color_icc(icc.clone());
    }
    if let Some(tracks) = tracks.as_ref() {
        let video = tracks
            .iter()
            .find(|t| t.is_video())
            .ok_or("Missing picture track")?;
        // Install the delay before the clock. Changing the tick scale after
        // generating the variable durations would change their meaning.
        writer.set_video_delay_ms(video.start_delay_ms)?;
        writer.set_hdr_boxes(
            video
                .hdr_boxes
                .iter()
                .filter(|(tag, _)| matches!(tag, b"mdcv" | b"clli"))
                .cloned()
                .collect(),
        );
        copy_tracks(source, tracks, &mut writer, yolo, &cancelled)?;
    } else {
        decoded_audio(&mut reader, &mut writer, yolo, &cancelled)?;
    }
    writer.set_picture_rate(clock.timescale, clock.delta)?;
    let mut engine = Engine::new(&options, &cpu, &cancelled);
    let mut i = 0;
    let mut key = true;
    // Four-frame sliding window `[prev, first, second, next]` with cached
    // per-interval motion fields so every source frame is decoded at most once
    // and every adjacent pair is estimated at most once (`motion_pairs == count - 1`).
    let mut frames_win: std::collections::BTreeMap<usize, Frame> = std::collections::BTreeMap::new();
    let mut fields_win: std::collections::BTreeMap<usize, MotionField> =
        std::collections::BTreeMap::new();
    let ensure_frame = |reader: &mut PrecisionVideoReader,
                        cache: &mut std::collections::BTreeMap<usize, Frame>,
                        idx: usize|
     -> Result<(), String> {
        if !cache.contains_key(&idx) {
            let frame = load(reader, idx)?;
            cache.insert(idx, frame);
        }
        Ok(())
    };
    // The final frame has no successor. Its incoming field still carries
    // complementary observations. Reuse that pair through the last hold.
    let position = |i| {
        let (left, time) = clock.sample(i);
        if left > 0 && left + 1 == header.frame_count {
            (left - 1, 1.0)
        } else {
            (left, time)
        }
    };
    while i < clock.frames {
        check(&cancelled)?;
        let (left, _) = position(i);
        // Evict frames and motion fields strictly older than `left - 1`.
        let keep_from = left.saturating_sub(1);
        frames_win.retain(|&idx, _| idx >= keep_from);
        fields_win.retain(|&idx, _| idx >= keep_from);

        ensure_frame(&mut reader, &mut frames_win, left)?;
        let has_second = left + 1 < header.frame_count;
        if has_second {
            ensure_frame(&mut reader, &mut frames_win, left + 1)?;
            if !fields_win.contains_key(&left) {
                let f0 = frames_win.get(&left).unwrap();
                let f1 = frames_win.get(&(left + 1)).unwrap();
                let field = engine.measure_motion(f0, f1)?;
                fields_win.insert(left, field);
            }
        }
        let has_prev = left > 0 && frames_win.contains_key(&(left - 1)) && fields_win.contains_key(&(left - 1));
        let has_next = has_second && left + 2 < header.frame_count;
        if has_next {
            ensure_frame(&mut reader, &mut frames_win, left + 2)?;
            if !fields_win.contains_key(&(left + 1)) {
                let f1 = frames_win.get(&(left + 1)).unwrap();
                let f2 = frames_win.get(&(left + 2)).unwrap();
                let field = engine.measure_motion(f1, f2)?;
                fields_win.insert(left + 1, field);
            }
        }

        let cut = has_second && fields_win.get(&left).is_some_and(MotionField::is_cut);
        let mut previous_time = None;
        let mut held = None;
        while i < clock.frames && position(i).0 == left {
            let time = position(i).1;
            let phase = if cut && time < 1.0 { 0.0 } else { time };
            if previous_time != Some(phase) {
                held = None;
                if cut && phase == 1.0 {
                    key = true;
                }
            }
            let frame = if let Some(frame) = held.take() {
                frame
            } else if has_second {
                let first = frames_win.get(&left).unwrap();
                let second = frames_win.get(&(left + 1)).unwrap();
                let cur_field = fields_win.get(&left).unwrap();
                let cur_ref = Interval::from_field(first, second, cur_field);
                let prev_ref = has_prev.then(|| {
                    let prev_f = frames_win.get(&(left - 1)).unwrap();
                    let prev_field = fields_win.get(&(left - 1)).unwrap();
                    Interval::from_field(prev_f, first, prev_field)
                });
                let next_ref = has_next.then(|| {
                    let next_f = frames_win.get(&(left + 2)).unwrap();
                    let next_field = fields_win.get(&(left + 1)).unwrap();
                    Interval::from_field(second, next_f, next_field)
                });
                engine.render_window(prev_ref, cur_ref, next_ref, phase)?
            } else {
                let first = frames_win.get(&left).unwrap();
                engine.still(first)?
            };
            check(&cancelled)?;
            durations.push(clock.duration(i)?);
            encoder.write(
                &mut writer,
                &cpu,
                &frame,
                color,
                clock.start(i),
                h264::rounded_fps(clock.rate.0, clock.rate.1),
                key,
            )?;
            key = false;
            previous_time = Some(phase);
            if cut || phase == 1.0 || !has_second {
                held = Some(frame);
            }
            i += 1;
            if let Some(p) = progress {
                p.completed.store(i, Ordering::Relaxed);
            }
        }
        key = cut;
    }
    check(&cancelled)?;
    encoder.finish(&mut writer)?;
    writer.set_video_durations(&durations)?;
    writer.finish()?;
    check(&cancelled)?;
    let result = mp4::read_tracks_budgeted(&stage.0, yolo)?;
    let video = result
        .iter()
        .find(|t| t.is_video())
        .ok_or("Missing restored video")?;
    let audio_tracks = result.iter().filter(|t| t.is_audio()).count();
    if (video.width, video.height) != dims
        || video.sizes.len() != clock.frames
        || video.timescale != clock.timescale
        || video.sample_durations != durations
        || audio_tracks != header.audio_tracks
    {
        return Err(
            "Restored movie did not retain the planned geometry, timing or soundtracks".into(),
        );
    }
    let completed = File::options()
        .write(true)
        .open(&stage.0)
        .map_err(|e| e.to_string())?;
    completed.sync_all().map_err(|e| e.to_string())?;
    let bytes = completed.metadata().map_err(|e| e.to_string())?.len();
    drop(completed);
    let m = &engine.measurements;
    let motion_receipt = engine.motion_receipt();
    let recon_receipt = engine.reconstruction_receipt();
    let discovered_devices = engine.discovered_accelerators();
    let encoder_hardware = encoder.hardware().is_some();
    let motion_hardware = motion_receipt.hardware_accelerated();
    let recon_hardware = recon_receipt.hardware_accelerated();
    let hardware = motion_hardware || recon_hardware || encoder_hardware;
    let simd_isa = disc_os_ffi::simd::active_simd_isa();

    let motion_engine = motion_receipt.execution_engine(m.motion_pairs > 0);
    let reconstruction_engine = recon_receipt.execution_engine(m.frames_rendered > 0);
    let cpu_mode = if m.workers_used > 1 {
        "cpu-multicore"
    } else {
        "cpu-single"
    };
    let mut engine_parts: Vec<&str> = Vec::new();
    let any_gpu = motion_receipt
        .executed_devices
        .iter()
        .chain(recon_receipt.executed_devices.iter())
        .any(|d| d.backend == "gpu" && d.dispatches > 0);
    let any_npu = motion_receipt
        .executed_devices
        .iter()
        .chain(recon_receipt.executed_devices.iter())
        .any(|d| d.backend == "npu" && d.dispatches > 0);
    if any_gpu {
        engine_parts.push("gpu-compute");
    }
    if any_npu {
        engine_parts.push("npu-compute");
    }
    engine_parts.push(cpu_mode);
    if encoder_hardware {
        engine_parts.push("hardware-media");
    }
    let execution_engine = engine_parts.join("+");

    let device_id = if motion_hardware {
        motion_receipt.device_id.clone()
    } else if recon_hardware {
        recon_receipt.device_id.clone()
    } else {
        encoder.device_id()
    };

    let encoder_fallback_used =
        encoder_accelerators_allowed && !encoder_hardware && encoder.fallback_reason.is_some();
    let fallback_used =
        motion_receipt.fallback_used || recon_receipt.fallback_used || encoder_fallback_used;
    let fallback_reason = motion_receipt
        .fallback_reason
        .clone()
        .or_else(|| recon_receipt.fallback_reason.clone())
        .or_else(|| encoder_fallback_used.then(|| encoder.fallback_reason.clone()).flatten());

    let device_rows = |devices: &[DeviceReceipt]| -> Vec<Value> {
        devices
            .iter()
            .map(|d| {
                json!({
                    "id": d.id,
                    "name": d.name,
                    "backend": d.backend,
                    "engine": d.engine,
                    "unified_memory": d.unified_memory,
                    "dispatches": d.dispatches,
                    "bytes_computed": d.bytes_computed,
                    "elapsed_us": d.elapsed_us,
                    "residency_bytes": d.peak_residency_bytes,
                    "host_device_transfers": d.host_device_transfers,
                    "transfer_bytes": d.transfer_bytes,
                    "precision": "f32",
                })
            })
            .collect()
    };
    let stage_json = |receipt: &StageReceipt, engine_label: &str| -> Value {
        json!({
            "stage": receipt.stage,
            "requested_accelerator": receipt.requested,
            "selected_backend": receipt.selected_backend,
            "engine": engine_label,
            "device_id": receipt.device_id,
            "hardware_accelerated": receipt.hardware_accelerated(),
            "accelerator_dispatches": receipt.accelerator_dispatches,
            "cpu_dispatches": receipt.cpu_dispatches,
            "workers_used": receipt.cpu_workers_used,
            "fallback_dispatches": receipt.fallback_dispatches,
            "fallback_used": receipt.fallback_used,
            "fallback_reason": receipt.fallback_reason,
            "bytes_computed": receipt.bytes_computed,
            "host_device_transfers": receipt.host_device_transfers,
            "transfer_bytes": receipt.transfer_bytes,
            "elapsed_us": receipt.elapsed_us,
            "executed_devices": device_rows(&receipt.executed_devices),
            "numeric_format": "f32",
        })
    };
    let mut executed_devices = device_rows(&motion_receipt.executed_devices);
    executed_devices.extend(device_rows(&recon_receipt.executed_devices));

    let total_host_bytes_submitted = encoder
        .host_bytes_submitted()
        .saturating_add(motion_receipt.transfer_bytes)
        .saturating_add(recon_receipt.transfer_bytes);
    let total_adapter_calls = encoder.hardware().map_or(0, |hw| hw.submitted_frames) as u64
        + motion_receipt.accelerator_dispatches
        + recon_receipt.accelerator_dispatches;

    let execution = json!({
        "engine": execution_engine,
        "device_id": device_id,
        "accelerator": options.accelerator.as_str(),
        "encoder_engine": encoder.engine_name(),
        "hardware_accelerated": hardware,
        "accelerator_policy_enabled": compute_accelerators_allowed || encoder_accelerators_allowed,
        "fallback_used": fallback_used,
        "fallback_reason": fallback_reason,
        "motion_engine": motion_engine,
        "reconstruction_engine": reconstruction_engine,
        "cpu_vector_isa": simd_isa,
        "motion_numeric_format": "f32",
        "precision_bits": encoder.precision_bits(),
        "workers": m.workers_used,
        "motion_workers": m.motion_workers_used,
        "reconstruction_workers": m.reconstruction_workers_used,
        "scheduled_workers": engine.workers(),
        "encoded_frames": encoder.adapter_frames(),
        "native_adapter_calls": total_adapter_calls,
        "host_bytes_submitted": total_host_bytes_submitted,
        "discovered_devices": discovered_devices,
        "executed_devices": executed_devices,
        "stages": {
            "motion": stage_json(&motion_receipt, &motion_engine),
            "reconstruction": stage_json(&recon_receipt, &reconstruction_engine),
            "encoder": {
                "stage": "encoder",
                "engine": encoder.engine_name(),
                "device_id": encoder.device_id(),
                "hardware_accelerated": encoder_hardware,
                "fallback_used": encoder_fallback_used,
                "fallback_reason": encoder_fallback_used.then(|| encoder.fallback_reason.clone()).flatten(),
                "encoded_frames": encoder.adapter_frames(),
                "submitted_frames": encoder.hardware().map_or(0, |hw| hw.submitted_frames),
                "host_bytes_submitted": encoder.host_bytes_submitted(),
                "precision_bits": encoder.precision_bits(),
            }
        },
        "residency": if hardware { "host staging buffer; accelerator owns device residency" } else { "system memory" },
        "elapsed_us": started.elapsed().as_micros() as u64,
        "resource_mode": format!("{:?}", cpu.memory.policy).to_ascii_lowercase()
    });
    let report = json!({
        "operation":"space_time_restoration","source":source,"output":output,
        "source_width":header.width,"source_height":header.height,"source_frames":header.frame_count,
        "width":video.width,"height":video.height,"video_frames":clock.frames,
        "target_fps_num":clock.rate.0,"target_fps_den":clock.rate.1,"duration_ns":clock.end_ns,
        "video_codec":video.codec,"audio_tracks":audio_tracks,"audio_passthrough":iso && audio_tracks>0,
        "chapters":chapters.len(),"bytes":bytes,"scene_cuts":m.scene_cuts,
        "occluded_samples":m.occluded_samples,"motion_pairs":m.motion_pairs,
        "multi_frame_windows":m.multi_frame_windows,"ibp_iterations":m.ibp_iterations,
        "settings":fields, "workers":m.workers_used,"requested_workers":options.workers,
        "execution":execution
    });
    crate::container_recording::validate_safe_new_output_path(output)?;
    check(&cancelled)?;
    disc_os_ffi::fs::atomic_move_no_replace(&stage.0, output)
        .map_err(|e| format!("Cannot publish movie: {e}"))?;
    stage.0.clear();
    Ok(report)
}
