//! The mezzanine the ingest pre-work writes.
//!
//! A mezzanine is the copy an editing session cuts from: every picture is
//! coded on its own, the picture times are constant, and the sound sits
//! exactly where the picture it belongs to sits.

use serde_json::{json, Value};
use std::borrow::Cow;
use std::fs::File;
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};

use crate::disc_mastering::aac_dec::{video_stream, DecodedMp4VideoFrame, Mp4MediaStream};
use crate::media_pipeline::compute::ComputeTopology;
use crate::media_pipeline::h264::{self, H264EncoderConfig, RealH264Encoder};
use crate::media_pipeline::mp4::{
    open_unique_scratch_file, read_tracks, Mp4Brand, Mp4Track, Mp4Writer,
};
use crate::media_pipeline::prores::{ProResEncoder, ProResProfile};
use crate::media_pipeline::types::{MediaTags, MemoryPolicy};
use crate::memory_budget::{BudgetPolicy, ResourceMode};

use super::cfr::{self, FrameRate};
use super::dnxhr::DnxhrEncoder;
use super::legacy_source::{detect_ingest_kind, IngestSourceKind, LegacyIndex, LegacyVideoStream};
use super::mkv_source::{MkvIndex, MkvVideoStream};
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
    let workers = super::resolve_worker_count(mode, request.workers);
    let mkv_limit = super::resolve_mkv_metadata_limit(mode, request.mkv_metadata_limit_bytes);
    let policy = crate::memory_budget::system_policy_for(mode);

    let kind = detect_ingest_kind(&input)?;
    // Phase 1: lightweight container index and timing analysis (no full video
    // decoding or picture buffer allocation yet).
    let (timing, prepared) = match kind {
        IngestSourceKind::Mp4 => {
            let mut tracks = read_tracks(&input)?;
            let (timing, timeline) = cfr::analyze_mp4(&input, &tracks)?;
            let index = tracks
                .iter()
                .position(Mp4Track::is_video)
                .ok_or("Missing picture track")?;
            let video_track = tracks.remove(index);
            (
                timing,
                PreparedSource::Mp4 {
                    video_track,
                    audio_tracks: tracks,
                    timeline,
                },
            )
        }
        IngestSourceKind::Matroska => {
            let index = MkvIndex::open_with_limit(&input, mkv_limit)?;
            let timing = cfr::analyze_matroska_index(&input, &index)?;
            (timing, PreparedSource::Matroska { index })
        }
        legacy => {
            let index = LegacyIndex::open(&input, legacy)?;
            let timing = index.timing();
            (timing, PreparedSource::Legacy { index })
        }
    };

    let rate = match request.frame_rate.as_deref() {
        Some(raw) => cfr::resolve_rate(raw)?,
        None => timing.nominal_rate,
    };
    let plan = cfr::plan_constant_rate(&timing, rate)?;
    let stems = if request.output_dir.is_some() {
        Some((
            super::stems::output_directory(request, &input)?,
            super::stems::resolve_layout(request.stem_layout.as_deref())?
                .unwrap_or(super::stems::StemLayout::Track),
        ))
    } else {
        None
    };
    distinct_paths(&input, &output)?;
    let primary_divisor = options.scale_divisor.max(1);
    let width = (timing.width / primary_divisor) & !1;
    let height = (timing.height / primary_divisor) & !1;
    if width < 16 || height < 16 {
        return Err("premiere_ingest: the picture is too small for this scale".into());
    }
    let linked_spec = if let Some(path) = request.proxy_output.as_deref() {
        let path = Path::new(path);
        distinct_paths(&input, path)?;
        distinct_paths(&output, path)?;
        let scale = super::proxy::resolve_scale(request.proxy_scale.as_deref())?.unwrap_or(4);
        let pw = (timing.width / scale.max(1)) & !1;
        let ph = (timing.height / scale.max(1)) & !1;
        if pw < 16 || ph < 16 {
            return Err("premiere_ingest: the picture is too small for this scale".into());
        }
        Some((path.to_path_buf(), scale))
    } else {
        None
    };

    // Phase 2: reserve the video frame budget BEFORE opening the video decoder
    // stream or allocating picture/encoder buffers (YOLO lifts all caps).
    let source_size = (timing.width as usize, timing.height as usize);
    let unique_runs = plan.mapping.chunk_by(|a, b| a == b).count().max(1);
    let effective_workers = workers.clamp(1, unique_runs);
    let (batch_frames, _video_lease) = negotiate_video_batch_reservation(
        &policy,
        source_size,
        (width as usize, height as usize),
        effective_workers,
    )?;
    let active_workers = batch_frames.clamp(1, effective_workers);

    // Phase 3: open streaming video decoder, create output renditions, and
    // stream-encode bounded batches.
    let mut source = prepared.open_stream(&input)?;
    let mut primary = Rendition::new(&output, &timing, rate, codec, primary_divisor, mode)?;
    let mut linked = if let Some((path, scale)) = linked_spec.as_ref() {
        Some(Rendition::new(
            path,
            &timing,
            rate,
            MezzanineCodec::ProRes(ProResProfile::Proxy),
            *scale,
            mode,
        )?)
    } else {
        None
    };

    let mut avc = if codec == MezzanineCodec::H264 {
        Some(Avc::new(&mut primary, &output, rate, rate_control, mode)?)
    } else {
        None
    };
    for_each_batch(&mut source, &plan, batch_frames, |frames, runs| {
        if let Some(proxy) = &mut linked {
            proxy.write_intra(source_size, frames, runs, active_workers)?;
        }
        if let Some(avc) = &mut avc {
            for (frame, &(_, count)) in frames.iter().zip(runs) {
                let planes = Planes::of(frame, source_size.0, source_size.1, primary.divisor);
                avc.push(&mut primary.writer, &planes, count)?;
            }
        } else {
            primary.write_intra(source_size, frames, runs, active_workers)?;
        }
        Ok(())
    })?;
    drop(_video_lease);
    if let Some(avc) = avc {
        avc.finish(&mut primary.writer, &plan)?;
    }
    let mut movies = vec![&mut primary.writer];
    if let Some(proxy) = &mut linked {
        movies.push(&mut proxy.writer);
    }
    let stem_target = stems
        .as_ref()
        .map(|(path, layout)| (path.as_path(), *layout));
    let (sound, stem_report) = match source {
        OpenedSource::Mp4 {
            stream,
            audio_tracks,
        } => super::stems::write_tracks_with_policy(
            stream.into_file(),
            &input,
            &audio_tracks,
            &timing,
            rate,
            &plan,
            &policy,
            &mut movies,
            stem_target,
        )?,
        OpenedSource::Matroska { stream, index } => super::stems::write_mkv_tracks_with_policy(
            stream.into_file(),
            &input,
            &index,
            &timing,
            rate,
            &plan,
            &policy,
            &mut movies,
            stem_target,
        )?,
        OpenedSource::Legacy { stream, index } => super::stems::write_legacy_tracks_with_policy(
            stream.into_file(),
            &input,
            &index,
            &timing,
            rate,
            &plan,
            &policy,
            &mut movies,
            stem_target,
        )?,
    };
    let durations = vec![rate.den; plan.output_frames];
    primary.writer.set_video_durations(&durations)?;
    let proxy_report = if let Some(mut proxy) = linked {
        proxy.writer.set_video_durations(&durations)?;
        proxy.writer.finish()?;
        let proxy_path_str = request
            .proxy_output
            .as_deref()
            .ok_or_else(|| "premiere_ingest: missing proxy_output path".to_owned())?;
        let proxy_bytes = verified_output_bytes(Path::new(proxy_path_str), "proxy output")?;
        json!({
            "action": "proxy",
            "output": proxy_path_str,
            "codec": proxy.codec.key(),
            "proxy_scale": super::proxy::scale_name(proxy.divisor),
            "width": proxy.width,
            "height": proxy.height,
            "frame_rate": rate.key(),
            "output_frames": plan.output_frames,
            "duration_ms": plan.output_duration_ms,
            "bytes": proxy_bytes,
            "sound": sound,
            "relink": { "master": output, "matches_master_timecode": true },
        })
    } else {
        Value::Null
    };
    primary.writer.finish()?;

    let bytes = verified_output_bytes(&output, "output")?;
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
        "workers": active_workers,
        "sound": sound,
        "proxy": proxy_report,
        "stems": stem_report,
        "bytes": bytes,
        "bitrate_kbps": bitrate_kbps,
        "note": plan.note,
    }))
}

/// Verify that a finished output file exists on disk and is non-empty,
/// returning its exact byte size instead of silently reporting zero on error.
pub fn verified_output_bytes(path: &Path, label: &str) -> R<u64> {
    let meta = std::fs::metadata(path).map_err(|e| {
        format!(
            "premiere_ingest: cannot verify {label} {} after finish: {e}",
            path.display()
        )
    })?;
    let bytes = meta.len();
    if bytes == 0 {
        return Err(format!(
            "premiere_ingest: {label} {} is empty after finish",
            path.display()
        ));
    }
    Ok(bytes)
}

fn distinct_paths(first: &Path, second: &Path) -> R<()> {
    let resolve = |path: &Path| -> R<PathBuf> {
        if path.as_os_str().is_empty() || path.is_dir() {
            return Err("premiere_ingest: expected a file path".into());
        }
        path.canonicalize()
            .or_else(|_| std::path::absolute(path))
            .map_err(|e| e.to_string())
    };
    let a = resolve(first)?;
    let b = resolve(second)?;
    if a == b
        || (cfg!(windows)
            && a.to_string_lossy()
                .eq_ignore_ascii_case(&b.to_string_lossy()))
    {
        return Err("premiere_ingest: source and rendition paths must be distinct".into());
    }
    Ok(())
}

struct Rendition {
    writer: Mp4Writer,
    codec: MezzanineCodec,
    width: u32,
    height: u32,
    divisor: u32,
}

impl Rendition {
    fn new(
        path: &Path,
        timing: &cfr::SourceTiming,
        rate: FrameRate,
        codec: MezzanineCodec,
        divisor: u32,
        mode: ResourceMode,
    ) -> R<Self> {
        let divisor = divisor.max(1);
        let width = (timing.width / divisor) & !1;
        let height = (timing.height / divisor) & !1;
        if width < 16 || height < 16 {
            return Err("premiere_ingest: the picture is too small for this scale".into());
        }
        let mut writer = Mp4Writer::create(
            path,
            width,
            height,
            rate.rounded_fps(),
            &MediaTags::default(),
            &[],
        )?;
        writer.set_yolo(mode.is_yolo())?;
        writer.set_brand(Mp4Brand::QuickTime);
        writer.set_picture_rate(rate.num, rate.den)?;
        if codec.is_intra() {
            writer.set_video_codec(codec.fourcc(), codec.fourcc(), Vec::new());
        }
        Ok(Self {
            writer,
            codec,
            width,
            height,
            divisor,
        })
    }

    fn write_intra(
        &mut self,
        source: (usize, usize),
        frames: &[DecodedMp4VideoFrame],
        runs: &[(usize, usize)],
        workers: usize,
    ) -> R<()> {
        let coded = code_intra_batch(
            self.codec,
            self.width,
            self.height,
            source.0,
            source.1,
            frames,
            self.divisor,
            workers,
        )?;
        for ((_, count), bytes) in runs.iter().zip(&coded) {
            for _ in 0..*count {
                self.writer.write_video_sample(bytes, true)?;
            }
        }
        Ok(())
    }
}

enum PreparedSource {
    Mp4 {
        video_track: Mp4Track,
        audio_tracks: Vec<Mp4Track>,
        timeline: crate::media_pipeline::mp4::PresentationTimeline,
    },
    Matroska {
        index: MkvIndex,
    },
    Legacy {
        index: LegacyIndex,
    },
}

impl PreparedSource {
    fn open_stream(self, input: &Path) -> R<OpenedSource> {
        match self {
            Self::Mp4 {
                video_track,
                audio_tracks,
                timeline,
            } => {
                let file = File::open(input)
                    .map_err(|e| format!("Cannot open {}: {e}", input.display()))?;
                let stream = video_stream(input, file, video_track, timeline, None)?;
                Ok(OpenedSource::Mp4 {
                    stream,
                    audio_tracks,
                })
            }
            Self::Matroska { index } => {
                let stream = MkvVideoStream::open(input, &index)?;
                Ok(OpenedSource::Matroska { stream, index })
            }
            Self::Legacy { index } => {
                let stream = LegacyVideoStream::open(input, &index)?;
                Ok(OpenedSource::Legacy { stream, index })
            }
        }
    }
}

enum OpenedSource {
    Mp4 {
        stream: Mp4MediaStream,
        audio_tracks: Vec<Mp4Track>,
    },
    Matroska {
        stream: MkvVideoStream,
        index: MkvIndex,
    },
    Legacy {
        stream: LegacyVideoStream,
        index: LegacyIndex,
    },
}

impl OpenedSource {
    fn next_frame(&mut self) -> R<Option<DecodedMp4VideoFrame>> {
        match self {
            Self::Mp4 { stream, .. } => stream.next_frame(),
            Self::Matroska { stream, .. } => stream.next_frame(),
            Self::Legacy { stream, .. } => stream.next_frame(),
        }
    }
}

fn negotiate_video_batch_reservation(
    policy: &BudgetPolicy,
    source_size: (usize, usize),
    output_size: (usize, usize),
    workers: usize,
) -> R<(usize, Option<crate::memory_budget::DispatchLease>)> {
    let workers = workers.max(1);
    let src_bytes = (source_size.0 as u64)
        .saturating_mul(source_size.1 as u64)
        .saturating_mul(3)
        / 2;
    let out_bytes = (output_size.0 as u64)
        .saturating_mul(output_size.1 as u64)
        .saturating_mul(4);
    let per_frame = src_bytes.saturating_add(out_bytes).max(1);
    if policy.mode.is_yolo() {
        return Ok((workers, None));
    }
    let mut batch = workers;
    loop {
        let needed = per_frame.saturating_mul(batch as u64);
        match super::stems::reserve_for_policy(policy, needed, "video frame batch") {
            Ok(lease) => return Ok((batch, lease)),
            Err(err) => {
                if batch <= 1 {
                    return Err(err);
                }
                batch = (batch / 2).max(1);
            }
        }
    }
}

/// Decode each source picture once, including when several locked output
/// frames share it. Only one worker batch of decoded frames is retained.
fn for_each_batch(
    stream: &mut OpenedSource,
    plan: &cfr::RatePlan,
    workers: usize,
    mut emit: impl FnMut(&[DecodedMp4VideoFrame], &[(usize, usize)]) -> R<()>,
) -> R<()> {
    let mut cursor = 0usize;
    let mut next_rank = 0usize;

    while cursor < plan.mapping.len() {
        let remaining = plan.mapping.len().saturating_sub(cursor);
        let batch_cap = workers.clamp(1, remaining);
        let mut runs: Vec<(usize, usize)> = Vec::with_capacity(batch_cap);
        while cursor < plan.mapping.len() && runs.len() < batch_cap {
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

        emit(&frames, &runs)?;
    }
    Ok(())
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
            MezzanineCodec::ProRes(profile) => Ok(Self::ProRes(ProResEncoder::new(
                width as usize,
                height as usize,
                profile,
            ))),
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
            out[row * width + column] = if count == 0 { 0 } else { (sum / count) as u8 };
        }
    }
    out
}

/// Only two-pass AVC needs replay. Keep one copy per selected source
/// picture on disk, so the second pass never reopens the source decoder.
struct Replay {
    file: File,
    path: PathBuf,
    stats: Vec<h264::Pass1FrameStat>,
    previous: Option<Vec<u8>>,
    since_idr: u32,
    target: u32,
    maximum: Option<u32>,
    qp: (u8, u8),
}

impl Drop for Replay {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

struct Avc {
    encoder: RealH264Encoder,
    topology: ComputeTopology,
    rate: FrameRate,
    keyframe_interval: u32,
    width: usize,
    height: usize,
    encoded: u64,
    replay: Option<Replay>,
}

impl Avc {
    fn new(
        output: &mut Rendition,
        path: &Path,
        rate: FrameRate,
        mode: Option<RateControl>,
        resource_mode: ResourceMode,
    ) -> R<Self> {
        let target = mode
            .and_then(|rc| rc.target_bitrate())
            .unwrap_or(DEFAULT_BITRATE_KBPS);
        let maximum = mode.and_then(|rc| rc.max_bitrate());
        let (width, height) = (output.width as usize, output.height as usize);
        let keyframe_interval = rate.rounded_fps();
        let mut config = H264EncoderConfig::new_rational(width, height, rate.num, rate.den, target);
        config.max_bitrate_kbps = maximum;
        config.keyframe_interval = keyframe_interval;
        config.b_frames = 0;
        if let Some(rc) = mode {
            config.rate_control = rc.to_encoder_mode();
        }
        let replay = if matches!(mode, Some(RateControl::Vbr2Pass { .. })) {
            let (path, file) = open_unique_scratch_file(path, "yuv")?;
            Some(Replay {
                path,
                file,
                stats: Vec::new(),
                previous: None,
                since_idr: 0,
                target,
                maximum,
                qp: (config.qp_min, config.qp_max),
            })
        } else {
            None
        };
        let encoder = RealH264Encoder::with_config(config);
        output
            .writer
            .set_video_codec(*b"avc1", *b"avcC", encoder.avcc_record());
        let mem_policy = match resource_mode {
            ResourceMode::Standard => MemoryPolicy::Standard,
            ResourceMode::Performance => MemoryPolicy::Performance,
            ResourceMode::Yolo => MemoryPolicy::Yolo,
        };
        Ok(Self {
            encoder,
            width,
            height,
            rate,
            keyframe_interval,
            replay,
            encoded: 0,
            topology: ComputeTopology::discover(mem_policy, false),
        })
    }

    fn pts(rate: FrameRate, index: u64) -> u64 {
        (u128::from(index) * 1_000_000 * u128::from(rate.den) / u128::from(rate.num)) as u64
    }

    fn push(&mut self, writer: &mut Mp4Writer, planes: &Planes<'_>, count: usize) -> R<()> {
        if let Some(replay) = &mut self.replay {
            for plane in [&planes.y, &planes.u, &planes.v] {
                replay
                    .file
                    .write_all(plane)
                    .map_err(|e| format!("Cannot cache AVC frame: {e}"))?;
            }
            for repeat in 0..count {
                let index = replay.stats.len() as u64;
                let interval = self.keyframe_interval;
                let previous = if repeat == 0 {
                    replay.previous.as_deref()
                } else {
                    Some(planes.y.as_ref())
                };
                let stat = h264::analyze_frame_pass1(
                    &planes.y,
                    previous,
                    self.width,
                    self.height,
                    index,
                    Self::pts(self.rate, index),
                    index == 0,
                    replay.since_idr,
                    interval,
                    true,
                );
                replay.since_idr = if stat.is_keyframe {
                    1
                } else {
                    replay.since_idr.saturating_add(1)
                };
                replay.stats.push(stat);
            }
            replay.previous = Some(planes.y.to_vec());
        } else {
            for _ in 0..count {
                let (coded, _) = self.encoder.try_encode_yuv420p(
                    &self.topology,
                    &planes.y,
                    &planes.u,
                    &planes.v,
                    Self::pts(self.rate, self.encoded),
                    false,
                )?;
                writer.write_video_sample(&coded.avcc_sample, coded.keyframe)?;
                self.encoded += 1;
            }
        }
        Ok(())
    }

    fn finish(mut self, writer: &mut Mp4Writer, plan: &cfr::RatePlan) -> R<()> {
        let Some(mut replay) = self.replay.take() else {
            return Ok(());
        };
        self.encoder.set_two_pass_plan(h264::solve_two_pass_plan(
            &replay.stats,
            self.rate.as_f64(),
            replay.target,
            replay.maximum,
            None,
            replay.qp.0,
            replay.qp.1,
        ));
        replay.file.flush().map_err(|e| e.to_string())?;
        let mut reader = BufReader::new(File::open(&replay.path).map_err(|e| e.to_string())?);
        let pixels = self.width * self.height;
        let mut buf = vec![0; pixels + pixels / 2];
        for run in plan.mapping.chunk_by(|a, b| a == b) {
            reader
                .read_exact(&mut buf)
                .map_err(|e| format!("Cannot replay AVC frame: {e}"))?;
            let (y, uv) = buf.split_at(pixels);
            let (u, v) = uv.split_at(pixels / 4);
            let planes = Planes {
                y: Cow::Borrowed(y),
                u: Cow::Borrowed(u),
                v: Cow::Borrowed(v),
                width: self.width,
                height: self.height,
            };
            self.push(writer, &planes, run.len())?;
        }
        Ok(())
    }
}
