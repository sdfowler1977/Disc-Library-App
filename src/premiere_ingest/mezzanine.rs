//! The mezzanine the ingest pre-work writes.
//!
//! A mezzanine is the copy an editing session cuts from: every picture is
//! coded on its own, the picture times are constant, and the sound sits
//! exactly where the picture it belongs to sits.

use serde_json::{json, Value};
use std::borrow::Cow;
use std::path::Path;

use crate::disc_mastering::aac_dec::{
    open_mp4_video_stream, DecodedMp4VideoFrame, Mp4MediaStream,
};
use crate::media_pipeline::compute::ComputeTopology;
use crate::media_pipeline::h264::{self, H264EncoderConfig, RealH264Encoder};
use crate::media_pipeline::mp4::{AudioTrackSpec, Mp4Brand, Mp4Writer, PcmDepth};
use crate::media_pipeline::prores::{ProResEncoder, ProResProfile};
use crate::media_pipeline::types::MediaTags;

use super::cfr::{self, FrameRate};
use super::dnxhr::DnxhrEncoder;
use super::presets::{MezzanineCodec, RateControl};
use super::{IngestRequest, R};

/// The bitrate the encoder is given when the rate control does not name one.
const DEFAULT_BITRATE_KBPS: u32 = 8_000;

/// What one write is asked to produce.
pub struct RenderOptions {
    /// The suffix the output file gets when the request names none.
    pub default_suffix: &'static str,
    /// The codec the write uses when the request names none.
    pub default_codec: MezzanineCodec,
    /// The codec the write uses whatever the request names; the edit proxy
    /// holds this so a proxy is always cut frame by frame.
    pub forced_codec: Option<MezzanineCodec>,
    /// How much smaller the written picture is; one keeps the source size.
    pub scale_divisor: u32,
}

/// Write the mezzanine a request asks for.
pub fn render(request: &IngestRequest) -> R<Value> {
    render_with(
        request,
        &RenderOptions {
            default_suffix: "_mezzanine.mov",
            default_codec: MezzanineCodec::ProRes(ProResProfile::Standard),
            forced_codec: None,
            scale_divisor: 1,
        },
    )
}

/// Write a mezzanine with the given options.
///
/// The picture times, the sound and the file itself are the same whatever
/// the resource mode is; the mode only says how much of the work runs at the
/// same time.
pub fn render_with(request: &IngestRequest, options: &RenderOptions) -> R<Value> {
    let input = super::input_path(request)?;
    let output = super::output_path(request, options.default_suffix)?;
    let (codec, rate_control) = match options.forced_codec {
        Some(codec) => (codec, super::presets::resolve_rate_control_for(request)?),
        None => super::presets::resolve_codec_and_rate_with(request, options.default_codec)?,
    };
    let mode = super::resolve_resource_mode(request.resource_mode.as_deref())?;
    let workers = super::worker_count(mode);

    let timing = cfr::analyze_source(&input)?;
    if timing.container != "quicktime/mp4" {
        return Err(format!(
            "premiere_ingest: the mezzanine is written from a QuickTime or MP4 source; {} holds Matroska",
            input.display()
        ));
    }
    let rate = match request.frame_rate.as_deref() {
        Some(raw) => cfr::resolve_rate(raw)?,
        None => timing.nominal_rate,
    };
    let plan = cfr::plan_constant_rate(&timing, rate)?;

    let divisor = options.scale_divisor.max(1);
    let width = (timing.width / divisor) & !1u32;
    let height = (timing.height / divisor) & !1u32;
    if width < 16 || height < 16 {
        return Err(format!(
            "premiere_ingest: {} is too small to hold a mezzanine picture",
            input.display()
        ));
    }

    let mut writer = Mp4Writer::create(&output, width, height, rate.num, &MediaTags::default(), &[])?;
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_picture_rate(rate.num, rate.den)?;

    let mut stream = open_mp4_video_stream(&input)?;
    let durations = match codec {
        MezzanineCodec::H264 => write_h264_pictures(
            &input,
            &mut stream,
            &mut writer,
            &plan,
            rate,
            width,
            height,
            timing.width as usize,
            timing.height as usize,
            divisor,
            rate_control,
        )?,
        _ => {
            writer.set_video_codec(codec.fourcc(), codec.fourcc(), Vec::new());
            write_intra_pictures(
                &mut stream,
                &mut writer,
                &plan,
                rate,
                width,
                height,
                timing.width as usize,
                timing.height as usize,
                divisor,
                codec,
                workers,
            )?
        }
    };
    writer.set_video_durations(&durations)?;

    let sound = write_sound(&mut writer, &input, &timing, plan.output_duration_ms)?;
    writer.finish()?;

    let bytes = std::fs::metadata(&output).map(|meta| meta.len()).unwrap_or(0);
    let duration_ms = plan.output_duration_ms;
    let bitrate_kbps = if duration_ms > 0 {
        (bytes * 8) / duration_ms
    } else {
        0
    };
    // A rate control drives the H.264 encoder. An intra-frame codec codes
    // every picture on its own, so no bitrate drives it and the report says
    // so rather than naming a control that never ran.
    let driven = !codec.is_intra();

    Ok(json!({
        "action": "render",
        "input": input.display().to_string(),
        "output": output.display().to_string(),
        "container": codec.container(),
        "codec": codec.key(),
        "codec_label": codec.label(),
        "fourcc": String::from_utf8_lossy(&codec.fourcc()),
        "bit_depth": codec.bit_depth(),
        "intra": codec.is_intra(),
        "width": width,
        "height": height,
        "frame_rate": rate.key(),
        "source_variable_frame_rate": timing.variable_frame_rate,
        "source_frames": plan.source_frames,
        "output_frames": plan.output_frames,
        "duplicated_frames": plan.duplicated_frames,
        "dropped_frames": plan.dropped_frames,
        "duration_ms": duration_ms,
        "rate_control": if driven {
            rate_control.map(|mode| mode.to_value())
        } else {
            None
        },
        "rate_control_note": if driven {
            "The encoder is driven with the bitrate the rate control names."
        } else {
            "This codec codes every picture on its own, so no bitrate drives it."
        },
        "resource_mode": mode.key(),
        "workers": workers,
        "sound": sound,
        "bytes": bytes,
        "bitrate_kbps": bitrate_kbps,
        "note": plan.note,
    }))
}

/// The pictures of an intra-frame codec, coded side by side.
///
/// Every picture of these codecs stands on its own, so the pictures are
/// coded in batches of as many as the resource mode allows and the result
/// is the same however many run at once.
#[allow(clippy::too_many_arguments)]
fn write_intra_pictures(
    stream: &mut Mp4MediaStream,
    writer: &mut Mp4Writer,
    plan: &cfr::RatePlan,
    rate: FrameRate,
    width: u32,
    height: u32,
    source_width: usize,
    source_height: usize,
    divisor: u32,
    codec: MezzanineCodec,
    workers: usize,
) -> R<Vec<u32>> {
    let mut durations = Vec::with_capacity(plan.output_frames);
    let mut cursor = 0usize;
    let mut next_rank = 0usize;

    while cursor < plan.mapping.len() {
        let mut runs: Vec<(usize, usize)> = Vec::with_capacity(workers);
        while cursor < plan.mapping.len() && runs.len() < workers {
            let rank = plan.mapping[cursor];
            let mut count = 1usize;
            while cursor + count < plan.mapping.len() && plan.mapping[cursor + count] == rank {
                count += 1;
            }
            runs.push((rank, count));
            cursor += count;
        }

        let mut frames: Vec<DecodedMp4VideoFrame> = Vec::with_capacity(runs.len());
        for &(rank, _) in &runs {
            while next_rank <= rank {
                let frame = stream.next_frame()?.ok_or_else(|| {
                    "premiere_ingest: the source holds fewer pictures than its timing table says"
                        .to_owned()
                })?;
                if next_rank == rank {
                    frames.push(frame);
                }
                next_rank += 1;
            }
        }

        let coded = code_intra_batch(
            codec,
            width,
            height,
            source_width,
            source_height,
            &frames,
            divisor,
            workers,
        )?;
        for ((_, count), bytes) in runs.iter().zip(coded.iter()) {
            for _ in 0..*count {
                writer.write_video_sample(bytes, true)?;
                durations.push(rate.den);
            }
        }
    }
    Ok(durations)
}

/// Code a batch of pictures with an intra-frame codec.
#[allow(clippy::too_many_arguments)]
fn code_intra_batch(
    codec: MezzanineCodec,
    width: u32,
    height: u32,
    source_width: usize,
    source_height: usize,
    frames: &[DecodedMp4VideoFrame],
    divisor: u32,
    workers: usize,
) -> R<Vec<Vec<u8>>> {
    let mut results: Vec<Vec<u8>> = vec![Vec::new(); frames.len()];
    if frames.is_empty() {
        return Ok(results);
    }
    let lanes = workers.clamp(1, frames.len());
    if lanes == 1 {
        let mut encoder = IntraEncoder::new(codec, width, height)?;
        for (index, frame) in frames.iter().enumerate() {
            let planes = Planes::of(frame, source_width, source_height, divisor);
            results[index] = encoder.encode(&planes)?;
        }
        return Ok(results);
    }

    let mut batches: Vec<Vec<usize>> = vec![Vec::new(); lanes];
    for (index, _) in frames.iter().enumerate() {
        batches[index % lanes].push(index);
    }
    let mut failure: Option<String> = None;
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(lanes);
        for batch in batches {
            handles.push(scope.spawn(move || {
                let mut encoder = IntraEncoder::new(codec, width, height)?;
                let mut coded = Vec::with_capacity(batch.len());
                for index in batch {
                    let planes = Planes::of(&frames[index], source_width, source_height, divisor);
                    coded.push((index, encoder.encode(&planes)?));
                }
                Ok::<Vec<(usize, Vec<u8>)>, String>(coded)
            }));
        }
        for handle in handles {
            match handle.join() {
                Ok(Ok(coded)) => {
                    for (index, bytes) in coded {
                        results[index] = bytes;
                    }
                }
                Ok(Err(problem)) => failure = Some(problem),
                Err(_) => {
                    failure = Some(
                        "premiere_ingest: a picture coder stopped before it finished".to_owned(),
                    )
                }
            }
            if failure.is_some() {
                break;
            }
        }
    });
    if let Some(problem) = failure {
        return Err(problem);
    }
    Ok(results)
}

/// The picture coder of the intra-frame mezzanine codecs.
enum IntraEncoder {
    /// A ProRes 422 profile.
    ProRes(ProResEncoder),
    /// A DNxHR profile and whether it keeps ten bit samples.
    Dnxhr {
        /// The coder.
        encoder: DnxhrEncoder,
        /// True when the profile keeps ten bit samples.
        ten_bit: bool,
    },
}

impl IntraEncoder {
    /// Build the coder for one picture size and codec.
    fn new(codec: MezzanineCodec, width: u32, height: u32) -> R<Self> {
        match codec {
            MezzanineCodec::ProRes(profile) => {
                Ok(Self::ProRes(ProResEncoder::new(
                    width as usize,
                    height as usize,
                    profile,
                )))
            }
            MezzanineCodec::Dnxhr(profile) => Ok(Self::Dnxhr {
                encoder: DnxhrEncoder::new(width as usize, height as usize, profile)?,
                ten_bit: profile.bit_depth() > 8,
            }),
            MezzanineCodec::H264 => {
                Err("premiere_ingest: H.264 is not an intra-frame codec".to_owned())
            }
        }
    }

    /// Code one picture.
    fn encode(&mut self, planes: &Planes<'_>) -> R<Vec<u8>> {
        match self {
            Self::ProRes(encoder) => Ok(encoder.encode_yuv420p(&planes.y, &planes.u, &planes.v)),
            Self::Dnxhr { encoder, ten_bit } => {
                if *ten_bit {
                    let wide = planes.widen();
                    let (cb, cr) = wide.chroma_422();
                    encoder.encode_422_10bit(&wide.y, &cb, &cr)
                } else {
                    let (cb, cr) = planes.chroma_422();
                    encoder.encode_422_8bit(&planes.y, &cb, &cr)
                }
            }
        }
    }
}

/// The planes of one picture.
///
/// The planes are borrowed from the decoded picture when the write keeps the
/// picture's own size, and held separately when the picture is made smaller.
struct Planes<'a> {
    /// The luma plane.
    y: Cow<'a, [u8]>,
    /// The blue chroma plane.
    u: Cow<'a, [u8]>,
    /// The red chroma plane.
    v: Cow<'a, [u8]>,
    /// The luma width.
    width: usize,
    /// The luma height.
    height: usize,
}

impl<'a> Planes<'a> {
    /// The planes of a decoded picture, scaled down when the write asks for it.
    fn of(
        frame: &'a DecodedMp4VideoFrame,
        source_width: usize,
        source_height: usize,
        divisor: u32,
    ) -> Planes<'a> {
        if divisor <= 1 {
            return Planes {
                y: Cow::Borrowed(&frame.y),
                u: Cow::Borrowed(&frame.u),
                v: Cow::Borrowed(&frame.v),
                width: source_width,
                height: source_height,
            };
        }
        let width = (source_width / divisor as usize) & !1usize;
        let height = (source_height / divisor as usize) & !1usize;
        Planes {
            y: Cow::Owned(downscale(
                &frame.y,
                source_width,
                source_height,
                width,
                height,
                divisor as usize,
            )),
            u: Cow::Owned(downscale(
                &frame.u,
                source_width / 2,
                source_height / 2,
                width / 2,
                height / 2,
                divisor as usize,
            )),
            v: Cow::Owned(downscale(
                &frame.v,
                source_width / 2,
                source_height / 2,
                width / 2,
                height / 2,
                divisor as usize,
            )),
            width,
            height,
        }
    }

    /// The chroma planes in the 4:2:2 shape the mezzanine codecs keep.
    ///
    /// A 4:2:0 picture holds one chroma row for every two luma rows, and the
    /// mezzanine codecs keep that row for both of them.
    fn chroma_422(&self) -> (Vec<u8>, Vec<u8>) {
        let chroma_width = self.width / 2;
        let mut cb = Vec::with_capacity(chroma_width * self.height);
        let mut cr = Vec::with_capacity(chroma_width * self.height);
        for row in 0..self.height {
            let source = (row / 2) * chroma_width;
            cb.extend_from_slice(&self.u[source..source + chroma_width]);
            cr.extend_from_slice(&self.v[source..source + chroma_width]);
        }
        (cb, cr)
    }

    /// The planes as ten bit samples.
    fn widen(&self) -> WidePlanes {
        WidePlanes {
            y: widen_plane(&self.y),
            u: widen_plane(&self.u),
            v: widen_plane(&self.v),
            width: self.width,
            height: self.height,
        }
    }
}

/// The planes of one picture in ten bit samples.
struct WidePlanes {
    /// The luma plane.
    y: Vec<u16>,
    /// The blue chroma plane.
    u: Vec<u16>,
    /// The red chroma plane.
    v: Vec<u16>,
    /// The luma width.
    width: usize,
    /// The luma height.
    height: usize,
}

impl WidePlanes {
    /// The chroma planes in the 4:2:2 shape the mezzanine codecs keep.
    fn chroma_422(&self) -> (Vec<u16>, Vec<u16>) {
        let chroma_width = self.width / 2;
        let mut cb = Vec::with_capacity(chroma_width * self.height);
        let mut cr = Vec::with_capacity(chroma_width * self.height);
        for row in 0..self.height {
            let source = (row / 2) * chroma_width;
            cb.extend_from_slice(&self.u[source..source + chroma_width]);
            cr.extend_from_slice(&self.v[source..source + chroma_width]);
        }
        (cb, cr)
    }
}

/// One eight bit plane as ten bit samples.
fn widen_plane(plane: &[u8]) -> Vec<u16> {
    plane
        .iter()
        .map(|value| (u16::from(*value) << 2) | (u16::from(*value) >> 6))
        .collect()
}

/// Average a block of pixels down to one.
///
/// The block average keeps the picture's colours when the size changes,
/// which a nearest-neighbour copy would not.
fn downscale(
    source: &[u8],
    source_width: usize,
    source_height: usize,
    width: usize,
    height: usize,
    divisor: usize,
) -> Vec<u8> {
    let mut out = vec![0u8; width * height];
    for row in 0..height {
        for column in 0..width {
            let mut sum = 0u32;
            let mut count = 0u32;
            for line in 0..divisor {
                let source_row = row * divisor + line;
                if source_row >= source_height {
                    break;
                }
                for step in 0..divisor {
                    let source_column = column * divisor + step;
                    if source_column >= source_width {
                        break;
                    }
                    sum += u32::from(source[source_row * source_width + source_column]);
                    count += 1;
                }
            }
            out[row * width + column] = if count == 0 {
                0
            } else {
                (sum / count) as u8
            };
        }
    }
    out
}

/// The pictures of the H.264 codec, coded in order.
///
/// The two-pass rate control measures every picture in a first pass and
/// spends the bitrate where the picture needs it in the second.
#[allow(clippy::too_many_arguments)]
fn write_h264_pictures(
    input: &Path,
    stream: &mut Mp4MediaStream,
    writer: &mut Mp4Writer,
    plan: &cfr::RatePlan,
    rate: FrameRate,
    width: u32,
    height: u32,
    source_width: usize,
    source_height: usize,
    divisor: u32,
    rate_control: Option<RateControl>,
) -> R<Vec<u32>> {
    let target_kbps = rate_control
        .and_then(|mode| mode.target_bitrate())
        .unwrap_or(DEFAULT_BITRATE_KBPS);
    let max_kbps = rate_control.and_then(|mode| mode.max_bitrate());

    let mut config = H264EncoderConfig::new(width as usize, height as usize, rate.num, target_kbps);
    config.max_bitrate_kbps = max_kbps;
    config.keyframe_interval = rate.num;
    config.b_frames = 0;
    if let Some(mode) = rate_control {
        config.rate_control = mode.to_encoder_mode();
    }
    let qp_min = config.qp_min;
    let qp_max = config.qp_max;
    let mut encoder = RealH264Encoder::with_config(config);

    if let Some(RateControl::Vbr2Pass { .. }) = rate_control {
        // The measurement pass reads the source on its own stream, so the
        // pictures the encoding pass codes are still there to be coded.
        let mut measure_stream = open_mp4_video_stream(input)?;
        let stats = measure_pass(
            &mut measure_stream,
            plan,
            width,
            height,
            source_width,
            source_height,
            divisor,
            rate,
        )?;
        let frame_plan = h264::solve_two_pass_plan(
            &stats,
            rate.as_f64(),
            target_kbps,
            max_kbps,
            None,
            qp_min,
            qp_max,
        );
        encoder.set_two_pass_plan(frame_plan);
    }
    writer.set_video_codec(*b"avc1", *b"avcC", encoder.avcc_record());

    let topology = ComputeTopology::discover(
        crate::media_pipeline::types::MemoryPolicy::Standard,
        false,
    );
    let mut durations = Vec::with_capacity(plan.output_frames);
    let mut cursor = 0usize;
    let mut next_rank = 0usize;
    let mut held: Option<DecodedMp4VideoFrame> = None;
    let mut pts_us = 0u64;

    while cursor < plan.mapping.len() {
        let rank = plan.mapping[cursor];
        let mut count = 1usize;
        while cursor + count < plan.mapping.len() && plan.mapping[cursor + count] == rank {
            count += 1;
        }
        cursor += count;

        while next_rank <= rank {
            let frame = stream.next_frame()?.ok_or_else(|| {
                "premiere_ingest: the source holds fewer pictures than its timing table says".to_owned()
            })?;
            held = Some(frame);
            next_rank += 1;
        }
        let frame = held
            .as_ref()
            .ok_or_else(|| "premiere_ingest: the source ran out of pictures".to_owned())?;
        let planes = Planes::of(frame, source_width, source_height, divisor);
        // The lock holds one source picture for several output pictures. Each
        // output picture is coded on its own, so the file carries the locked
        // picture count and the rate control spends its bitrate over the
        // locked duration.
        for _ in 0..count {
            let (coded, _receipt) =
                encoder.encode_yuv420p(&topology, &planes.y, &planes.u, &planes.v, pts_us, false);
            writer.write_video_sample(&coded.avcc_sample, coded.keyframe)?;
            durations.push(rate.den);
            pts_us += 1_000_000 * u64::from(rate.den) / u64::from(rate.num);
        }
    }
    Ok(durations)
}

/// Measure every picture of the locked file for the two-pass rate control.
#[allow(clippy::too_many_arguments)]
fn measure_pass(
    stream: &mut Mp4MediaStream,
    plan: &cfr::RatePlan,
    width: u32,
    height: u32,
    source_width: usize,
    source_height: usize,
    divisor: u32,
    rate: FrameRate,
) -> R<Vec<h264::Pass1FrameStat>> {
    let mut stats = Vec::with_capacity(plan.output_frames);
    let mut next_rank = 0usize;
    let mut previous: Option<Vec<u8>> = None;
    let mut current: Option<Vec<u8>> = None;
    let mut pts_us = 0u64;
    let keyframe_interval = rate.num;

    for (index, &rank) in plan.mapping.iter().enumerate() {
        while next_rank <= rank {
            let frame = stream.next_frame()?.ok_or_else(|| {
                "premiere_ingest: the source holds fewer pictures than its timing table says".to_owned()
            })?;
            current = Some(Planes::of(&frame, source_width, source_height, divisor).y.to_vec());
            next_rank += 1;
        }
        let luma = current
            .as_ref()
            .ok_or_else(|| "premiere_ingest: the source ran out of pictures".to_owned())?;
        // The reference is the picture the encoder held before this one, so a
        // picture the lock repeats is measured against itself and carries no
        // new detail.
        let stat = h264::analyze_frame_pass1(
            luma,
            previous.as_deref(),
            width as usize,
            height as usize,
            index as u64,
            pts_us,
            index as u32 % keyframe_interval == 0,
            index as u32 % keyframe_interval,
            keyframe_interval,
            true,
        );
        previous = Some(luma.clone());
        stats.push(stat);
        pts_us += 1_000_000 * u64::from(rate.den) / u64::from(rate.num);
    }
    Ok(stats)
}

/// Write the sound of the mezzanine, lined up with the picture.
///
/// The sound starts where the first picture starts and runs for as long as
/// the picture does.
fn write_sound(
    writer: &mut Mp4Writer,
    input: &Path,
    timing: &cfr::SourceTiming,
    duration_ms: u64,
) -> R<Value> {
    let tracks = super::stems::decode_tracks(input)?;
    let Some(track) = tracks.into_iter().find(|track| track.channels > 0) else {
        return Ok(json!({ "tracks": 0, "note": "The source holds no sound." }));
    };
    let sample_rate = track.sample_rate.max(1);
    let channels = track.channels.max(1) as usize;
    let samples_per_channel = (duration_ms * u64::from(sample_rate) / 1_000) as usize;
    let offset_ms = track.start_delay_ms as i64 - timing.start_delay_ms as i64;

    let aligned = track.on_picture_timeline(offset_ms, samples_per_channel);
    let spec = AudioTrackSpec::pcm(
        &track.name,
        track.language_code(),
        sample_rate,
        channels as u16,
        PcmDepth::Bits16,
    );
    let index = writer.add_audio(spec);
    writer.set_audio_frame_samples(index, 1);

    let mut written = 0usize;
    let mut chunk: Vec<u8> = Vec::with_capacity(4096 * channels * 2);
    for sample in aligned {
        let value = (sample.clamp(-1.0, 1.0) * 32_767.0) as i16;
        chunk.extend_from_slice(&value.to_be_bytes());
        if chunk.len() >= 4096 * channels * 2 {
            writer.write_audio_sample_with_duration(index, &chunk, 4096)?;
            written += 4096;
            chunk.clear();
        }
    }
    if !chunk.is_empty() {
        let samples = chunk.len() / (channels * 2);
        writer.write_audio_sample_with_duration(index, &chunk, samples as u32)?;
        written += samples;
    }

    Ok(json!({
        "tracks": 1,
        "name": track.name,
        "codec": track.codec,
        "sample_rate": sample_rate,
        "channels": channels,
        "samples": written,
        "start_delay_ms": timing.start_delay_ms,
        "note": "The sound starts with the first picture and runs for as long as the picture does.",
    }))
}
