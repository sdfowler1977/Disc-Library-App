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
use disc_library::{
    memory_budget::BudgetLease,
    space_time_restoration::{Codec, Engine, Frame, Options, Timeline},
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

enum Encoder {
    H264(Box<RealH264Encoder>),
    Yuv,
    Rgba,
}

impl Encoder {
    fn new(
        writer: &mut Mp4Writer,
        options: &Options,
        header: &PrecisionHeader,
        rate: (u32, u32),
        (width, height): (u32, u32),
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
                let encoder = Box::new(RealH264Encoder::with_config(cfg));
                writer.set_video_config(encoder.avcc_record());
                Ok(Self::H264(encoder))
            }
            Codec::Yuv16 | Codec::Rgba16 => {
                let rgba = codec == Codec::Rgba16;
                if pixels * if rgba { 8 } else { 6 } > u64::from(u32::MAX) {
                    return Err("Uncompressed picture exceeds the movie sample size field".into());
                }
                writer.set_video_codec(if rgba { *b"b64a" } else { *b"Y416" }, [0; 4], Vec::new());
                Ok(if rgba { Self::Rgba } else { Self::Yuv })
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
        key: bool,
    ) -> Result<(), String> {
        match self {
            Self::H264(enc) => {
                let (y, u, v) = frame.to_yuv(color)?.to_yuv420p8();
                let (sample, _) = enc.encode_yuv420p_checked(cpu, &y, &u, &v, ns / 1000, key)?;
                writer.write_video_sample(&sample.avcc_sample, sample.keyframe)
            }
            Self::Yuv => {
                writer.write_video_sample(&footage::pack_yuv16(&frame.to_yuv(color)?)?.1, true)
            }
            Self::Rgba => {
                writer.write_video_sample(&footage::pack_b64a(&frame.to_picture(color)?), true)
            }
        }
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
    let mut cpu = active_topology(false);
    if options.workers > 0 {
        cpu.default_workers = options.workers;
    }
    let yolo = cpu.memory.policy == MemoryPolicy::Yolo;
    let probe = footage::probe_precision_header(source)?;
    let dims = options.dimensions(probe.width, probe.height)?;
    // Reserve the reader, two full-precision endpoints, motion pyramid, dense
    // tracks, spatial bins, gathered output and encoder before any decoding.
    let source_pixels = probe.width as u128 * probe.height as u128;
    let output_pixels = u128::from(dims.0) * u128::from(dims.1);
    let loaded = if probe.supports_streaming {
        0
    } else {
        source_pixels * 8 * probe.frame_count as u128 + u128::from(probe.estimated_audio_bytes)
    };
    let bytes = source_pixels * 224 + output_pixels * 48 + loaded + probe.frame_count as u128 * 64;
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
    let mut encoder = Encoder::new(&mut writer, &options, &header, clock.rate, dims)?;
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
    let mut last = None;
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
        let first = match last.take() {
            Some((index, frame)) if index == left => frame,
            _ => load(&mut reader, left)?,
        };
        let second = (left + 1 < header.frame_count)
            .then(|| load(&mut reader, left + 1))
            .transpose()?;
        let pair = second
            .as_ref()
            .map(|right| engine.interval(&first, right))
            .transpose()?;
        let mut previous_time = None;
        let mut held = None;
        while i < clock.frames && position(i).0 == left {
            let time = position(i).1;
            let cut = pair.as_ref().is_some_and(|p| p.is_cut());
            let phase = if cut && time < 1. { 0. } else { time };
            if previous_time != Some(phase) {
                held = None;
                if cut && phase == 1. {
                    key = true;
                }
            }
            let frame = if let Some(frame) = held.take() {
                frame
            } else if let Some(pair) = &pair {
                engine.render(pair, phase)?
            } else {
                engine.still(&first)?
            };
            check(&cancelled)?;
            durations.push(clock.duration(i)?);
            encoder.write(&mut writer, &cpu, &frame, color, clock.start(i), key)?;
            key = false;
            previous_time = Some(phase);
            if cut || phase == 1. || pair.is_none() {
                held = Some(frame);
            }
            i += 1;
            if let Some(p) = progress {
                p.completed.store(i, Ordering::Relaxed);
            }
        }
        key = pair.is_some_and(|p| p.is_cut());
        last = second.map(|frame| (left + 1, frame));
    }
    check(&cancelled)?;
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
    let report = json!({
        "operation":"space_time_restoration","source":source,"output":output,
        "source_width":header.width,"source_height":header.height,"source_frames":header.frame_count,
        "width":video.width,"height":video.height,"video_frames":clock.frames,
        "target_fps_num":clock.rate.0,"target_fps_den":clock.rate.1,"duration_ns":clock.end_ns,
        "video_codec":video.codec,"audio_tracks":audio_tracks,"audio_passthrough":iso && audio_tracks>0,
        "chapters":chapters.len(),"bytes":bytes,"scene_cuts":m.scene_cuts,
        "occluded_samples":m.occluded_samples,"motion_pairs":m.motion_pairs,
        "settings":fields, "workers":m.workers_used,"requested_workers":options.workers,
        "execution":{"engine":"cpu","workers":m.workers_used,"scheduled_workers":engine.workers(),
            "resource_mode":format!("{:?}",cpu.memory.policy).to_ascii_lowercase()}
    });
    crate::container_recording::validate_safe_new_output_path(output)?;
    check(&cancelled)?;
    disc_os_ffi::fs::atomic_move_no_replace(&stage.0, output)
        .map_err(|e| format!("Cannot publish movie: {e}"))?;
    stage.0.clear();
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn space_time_restoration_cancellation_token_is_scoped_to_one_dispatch() {
        let stop = Arc::new(AtomicBool::new(true));
        let call = || operation(&json!({}), None, None).unwrap_err();
        let stopped = crate::net::with_operation_token(&stop, call);
        assert!(stopped.contains("cancelled"));
        assert_eq!(call(), "Missing source");
    }
}
