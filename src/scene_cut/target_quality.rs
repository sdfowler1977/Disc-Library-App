//! Scene-adaptive H.264. Each quantizer starts with an independent IDR.
//! Decode the exact samples competing for publication. Neither quality nor
//! compressed length is assumed monotonic in the quantizer.
use super::*;
use crate::media_pipeline::{
    color, compute,
    h264::{self, BaselineH264Decoder, H264EncoderConfig, RateControlMode, RealH264Encoder},
    quality,
};
use crate::memory_budget::reserve_host_chunk;
use serde::Deserialize;
use std::io::{BufReader, BufWriter, Read};

#[derive(Default)]
pub(crate) struct Progress {
    pub cancel: AtomicBool,
    completed: AtomicU64,
    total: AtomicU64,
}

impl Progress {
    pub fn status(&self) -> String {
        let total = self.total.load(Ordering::Relaxed);
        let done = self.completed.load(Ordering::Relaxed);
        if self.cancel.load(Ordering::Acquire) {
            "Cancelling encode…".into()
        } else if total == 0 {
            "Detecting scenes…".into()
        } else if done == total {
            "Finishing MP4…".into()
        } else {
            format!("Scene search   {:.1}%", 100.0 * done as f64 / total as f64)
        }
    }
}

#[derive(Clone, Copy, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Shortfall {
    Fail,
    Report,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Options {
    target_quality: f64,
    min_qp: u8,
    max_qp: u8,
    qp_step: u8,
    keyframe_interval: u32,
    audio_kbps: u32,
    shortfall: Shortfall,
    workers: usize,
    max_frames: u64,
    histogram_bins: u64,
    block_size: u64,
    block_delta: u64,
    block_change_percent: u64,
    adaptive_window: u64,
    cut_margin_percent: u64,
    cut_gap_frames: u64,
    hard_cut_percent: u64,
}

impl Options {
    fn parse(fields: &Map<String, Value>) -> R<Self> {
        let mut merged: Map<String, Value> =
            serde_json::from_str(crate::settings_registry::TARGET_QUALITY_DEFAULTS_JSON)
                .map_err(|e| e.to_string())?;
        merged.extend(fields.clone());
        let config: Self = serde_json::from_value(Value::Object(merged))
            .map_err(|e| format!("Invalid target quality setting: {e}"))?;
        if !(0.0..=100.0).contains(&config.target_quality) {
            return Err("target_quality must be between 0 and 100".into());
        }
        if config.min_qp > config.max_qp || config.max_qp > 51 {
            return Err("H.264 requires 0 <= min_qp <= max_qp <= 51".into());
        }
        if !(1..=51).contains(&config.qp_step) {
            return Err("qp_step must be between 1 and 51".into());
        }
        if config.keyframe_interval == 0 || config.audio_kbps == 0 {
            return Err("keyframe_interval and audio_kbps must be positive".into());
        }
        if config.hard_cut_percent > 100 || config.adaptive_window < MIN_ADAPTIVE_HISTORY as u64 {
            return Err(format!("hard_cut_percent must be 0–100 and adaptive_window at least {MIN_ADAPTIVE_HISTORY}"));
        }
        config.detector(None)?;
        Ok(config)
    }

    fn detector<'a>(&self, cancel: Option<&'a AtomicBool>) -> R<Settings<'a>> {
        let fields = json!({
            "workers": self.workers, "max_frames": self.max_frames,
            "histogram_bins": self.histogram_bins, "block_size": self.block_size,
            "block_delta": self.block_delta, "block_change_percent": self.block_change_percent,
            "adaptive_window": self.adaptive_window, "cut_margin_percent": self.cut_margin_percent,
            "cut_gap_frames": self.cut_gap_frames,
        });
        let mut scan = settings_from(fields.as_object().unwrap(), false)?;
        scan.cancel = cancel;
        scan.hard_cut_percent = self.hard_cut_percent;
        Ok(scan)
    }

    fn quantizers(&self) -> Vec<u8> {
        let mut qps: Vec<_> = (self.min_qp..=self.max_qp)
            .step_by(self.qp_step.into())
            .collect();
        if qps.last() != Some(&self.max_qp) {
            qps.push(self.max_qp);
        }
        qps
    }
}

pub(crate) fn validate_defaults(fields: &Map<String, Value>) -> R<()> {
    Options::parse(fields).map(|_| ())
}

/// A file that belongs solely to this operation. Creation is exclusive and
/// cleanup follows ownership, including failed searches and cancellation.
struct Scratch(PathBuf);
impl Scratch {
    fn new(parent: &Path, role: &str) -> R<(Self, fs::File)> {
        let (path, file) = create_unique_sibling_file(parent, "quality", role)?;
        Ok((Self(path), file))
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[derive(Debug, Clone, Copy)]
struct Measurement {
    qp: u8,
    bytes: u64,
    keyframes: u64,
    sum: f64,
    minimum: f64,
    worst_frame: usize,
    missed: usize,
}

impl Measurement {
    fn cost(&self) -> u64 {
        self.bytes + 4 * self.keyframes // Each sync sample adds an MP4 table entry.
    }

    fn better_than(&self, other: &Self) -> bool {
        match (self.missed == 0, other.missed == 0) {
            (true, false) => true,
            (false, true) => false,
            (false, false) if self.minimum != other.minimum => self.minimum > other.minimum,
            _ => self
                .cost()
                .cmp(&other.cost())
                .then_with(|| other.minimum.total_cmp(&self.minimum))
                .then_with(|| other.sum.total_cmp(&self.sum))
                .then_with(|| self.qp.cmp(&other.qp))
                .is_lt(),
        }
    }
}

struct Candidate {
    measurement: Measurement,
    packets: Scratch,
    avcc: Vec<u8>,
}

struct Search<'a> {
    progress: Option<&'a Progress>,
    config: H264EncoderConfig,
    topology: compute::ComputeTopology,
    cancel: Option<&'a AtomicBool>,
    source: &'a Path,
    span: std::ops::Range<usize>,
    options: &'a Options,
}

fn io_error(e: std::io::Error) -> String {
    format!("Scene storage: {e}")
}

impl Search<'_> {
    fn encode(&self, qp: u8, passing_cost: &AtomicU64) -> R<Option<Candidate>> {
        check_cancel(self.cancel)?;
        let mut config = self.config.clone();
        config.rate_control = RateControlMode::Cqp { qp };
        config.qp_min = qp;
        config.qp_max = qp;
        let (w, h) = (config.width, config.height);
        let (num, den) = config.resolved_frame_rate();
        let matrix = u16::from(config.matrix_coefficients.unwrap_or(6));
        let full = config.full_range;
        let mut encoder = RealH264Encoder::with_config(config);
        let mut decoder = BaselineH264Decoder::from_avcc(&encoder.avcc_record())?;
        let mut input = BufReader::new(fs::File::open(self.source).map_err(io_error)?);
        let (packets, file) = Scratch::new(self.source.parent().unwrap(), "samples")?;
        let mut out = BufWriter::new(file);
        let mut m = Measurement {
            qp,
            bytes: 0,
            keyframes: 0,
            sum: 0.0,
            minimum: 100.0,
            worst_frame: self.span.start,
            missed: 0,
        };
        let mut y = vec![0u8; w * h];
        let mut u = vec![0u8; w * h / 4];
        let mut v = vec![0u8; w * h / 4];
        for (local, index) in self.span.clone().enumerate() {
            check_cancel(self.cancel)?;
            for plane in [&mut y, &mut u, &mut v] {
                input.read_exact(plane).map_err(io_error)?;
            }
            let pts = (local as u128 * 1_000_000 * u128::from(den) / u128::from(num)) as u64;
            let (sample, _) =
                encoder.try_encode_yuv420p(&self.topology, &y, &u, &v, pts, local == 0)?;
            if encoder.last_encoded_qp() != qp || (local == 0 && !sample.keyframe) {
                return Err(format!(
                    "Unexpected encoder parameters at frame {index}, QP {qp}"
                ));
            }
            let payload = h264::strip_non_playback_sei(&sample.avcc_sample);
            h264::verify_avcc_sample_clean(&payload)?;
            let decoded = decoder
                .decode_avcc_sample(&payload)
                .map_err(|e| format!("Frame {index}, QP {qp}: {e}"))?;
            if (decoded.width, decoded.height) != (w, h) {
                return Err(format!("Unexpected decoded size at frame {index}"));
            }
            let original = color::yuv420p_matrix_to_rgb24(&y, &u, &v, w, h, matrix, full)?;
            let result = color::yuv420p_matrix_to_rgb24(
                &decoded.y, &decoded.u, &decoded.v, w, h, matrix, full,
            )?;
            let score = quality::perceptual_rgb24(&original, &result, w, h)?;
            if score < m.minimum {
                m.minimum = score;
                m.worst_frame = index;
            }
            m.sum += score;
            m.missed += usize::from(score < self.options.target_quality);
            m.bytes += payload.len() as u64;
            m.keyframes += u64::from(sample.keyframe);
            // Once a complete passing encode exists, neither a missed frame
            // nor an already larger prefix can ever beat it. A stale bound
            // only does extra work. Preserve ties for the quality comparison.
            let bound = passing_cost.load(Ordering::Relaxed);
            if bound != u64::MAX && (m.missed != 0 || m.cost() > bound) {
                if let Some(progress) = self.progress {
                    progress
                        .completed
                        .fetch_add((self.span.end - index) as u64, Ordering::Relaxed);
                }
                return Ok(None);
            }
            let size =
                u32::try_from(payload.len()).map_err(|_| "Picture exceeds the MP4 sample size")?;
            out.write_all(&size.to_le_bytes()).map_err(io_error)?;
            out.write_all(&[u8::from(sample.keyframe)])
                .map_err(io_error)?;
            out.write_all(&payload).map_err(io_error)?;
            if let Some(progress) = self.progress {
                progress.completed.fetch_add(1, Ordering::Relaxed);
            }
        }
        out.flush().map_err(io_error)?;
        Ok(Some(Candidate {
            measurement: m,
            packets,
            avcc: encoder.avcc_record(),
        }))
    }

    fn run(&self, writer: &mut Mp4Writer) -> R<(Measurement, usize)> {
        let qps = self.options.quantizers();
        let explicit = self.options.workers != 0;
        let requested = if explicit {
            self.options.workers.min(qps.len())
        } else {
            self.topology.resolve_workers(0, qps.len())
        };
        // Six XYB planes, integrals and products, RGB conversion, decoder
        // references and packet scratch, in addition to encoder workspace.
        let pixels = self.config.width as u64 * self.config.height as u64;
        let workspace = RealH264Encoder::streaming_working_bytes(&self.config, &self.topology)?
            .checked_add(pixels * 160 + 2 * 8192)
            .ok_or("Worker memory size overflow")?;
        let preferred = workspace
            .checked_mul(requested as u64)
            .ok_or("Search memory size overflow")?;
        let (_lease, grant) = reserve_host_chunk(
            preferred,
            if explicit { preferred } else { workspace },
            workspace,
            0,
        )?;
        let best: Mutex<Option<Candidate>> = Mutex::new(None);
        let passing_cost = AtomicU64::new(u64::MAX);
        let (results, receipt) = compute::parallel_map_workers(
            &self.topology,
            "scene_quantizers",
            (grant / workspace) as usize,
            explicit,
            &qps,
            |&qp| -> R<()> {
                let Some(candidate) = self.encode(qp, &passing_cost)? else {
                    return Ok(());
                };
                let mut slot = best
                    .lock()
                    .map_err(|_| "The scene search was interrupted")?;
                if slot
                    .as_ref()
                    .is_none_or(|old| candidate.measurement.better_than(&old.measurement))
                {
                    if candidate.measurement.missed == 0 {
                        passing_cost.store(candidate.measurement.cost(), Ordering::Relaxed);
                    }
                    *slot = Some(candidate);
                }
                Ok(())
            },
        );
        for outcome in results {
            outcome?;
        }
        if explicit && receipt.threads != requested {
            return Err(format!(
                "Requested {requested} search workers, available {}",
                receipt.threads
            ));
        }
        let winner = best
            .into_inner()
            .map_err(|_| "The search was interrupted")?
            .ok_or("No quantizers were evaluated")?;
        let m = winner.measurement;
        if m.missed > 0 && self.options.shortfall == Shortfall::Fail {
            return Err(format!("Scene {}..{} below target {} at {} frames. Best minimum {} at frame {} (QP {}, {} video bytes). No output published.",
                self.span.start,self.span.end,self.options.target_quality,m.missed,m.minimum,m.worst_frame,m.qp,m.bytes));
        }
        writer.set_video_config(winner.avcc);
        let mut packets = BufReader::new(fs::File::open(&winner.packets.0).map_err(io_error)?);
        let mut payload = Vec::new();
        for _ in self.span.clone() {
            check_cancel(self.cancel)?;
            let mut header = [0; 5];
            packets.read_exact(&mut header).map_err(io_error)?;
            let size = u32::from_le_bytes(header[..4].try_into().unwrap()) as usize;
            payload.resize(size, 0);
            packets.read_exact(&mut payload).map_err(io_error)?;
            writer.write_video_sample(&payload, header[4] != 0)?;
        }
        Ok((m, receipt.threads))
    }
}

pub(super) struct Session<'a> {
    color: Option<(u8, u8, u8, bool)>,
    progress: Option<&'a Progress>,
    scan: &'a Scan,
    options: &'a Options,
    cancel: Option<&'a AtomicBool>,
    spool: BufWriter<fs::File>,
    path: Scratch,
    scenes: Vec<Value>,
    total: f64,
    minimum: f64,
    missed: usize,
    video_bytes: u64,
    workers: usize,
}

impl Session<'_> {
    pub(super) fn push(
        &mut self,
        index: usize,
        pic: &Yuv420Picture,
        writer: &mut Mp4Writer,
    ) -> R<()> {
        check_cancel(self.cancel)?;
        let chapter = self
            .scan
            .chapters
            .get(self.scenes.len())
            .ok_or("Unexpected scene")?;
        let pixels = pic
            .width
            .checked_mul(pic.height)
            .ok_or("Picture size overflow")?;
        if pic.y.len() != pixels || pic.u.len() != pixels / 4 || pic.v.len() != pixels / 4 {
            return Err(format!("Incomplete picture at frame {index}"));
        }
        for plane in [&pic.y, &pic.u, &pic.v] {
            self.spool.write_all(plane).map_err(io_error)?;
        }
        if (index + 1) as u64 != chapter.end {
            return Ok(());
        }
        self.spool.flush().map_err(io_error)?;
        let fps = self.scan.timing.fps;
        let mut config = H264EncoderConfig::new_rational(
            pic.width,
            pic.height,
            u32::try_from(fps.num()).map_err(|_| "Invalid frame rate")?,
            u32::try_from(fps.den()).map_err(|_| "Invalid frame rate")?,
            0,
        );
        config.rate_control = RateControlMode::Cqp {
            qp: self.options.min_qp,
        };
        config.keyframe_interval = self.options.keyframe_interval;
        if let Some((p, t, m, full)) = self.color {
            config.color_primaries = Some(p);
            config.transfer_characteristics = Some(t);
            config.matrix_coefficients = Some(m);
            config.full_range = full;
            writer.set_color_info(p.into(), t.into(), m.into(), full);
        }
        let mut topology = crate::media_pipeline::active_topology(false);
        // Parallelism is across encodes. Keep identical slice partitioning
        // for every worker count and avoid nested motion-search workers.
        topology.default_workers = 1;
        let search = Search {
            progress: self.progress,
            span: chapter.start as usize..chapter.end as usize,
            config,
            topology,
            source: &self.path.0,
            cancel: self.cancel,
            options: self.options,
        };
        let (m, workers) = search.run(writer)?;
        self.workers = self.workers.max(workers);
        self.minimum = self.minimum.min(m.minimum);
        self.total += m.sum;
        self.missed += m.missed;
        self.video_bytes += m.bytes;
        self.scenes.push(json!({
            "scene":chapter.index+1, "start_frame":chapter.start, "end_frame":chapter.end,
            "frames":chapter.end-chapter.start, "qp":m.qp, "video_bytes":m.bytes,
            "minimum_quality":m.minimum, "mean_quality":m.sum/(chapter.end-chapter.start) as f64,
            "worst_frame":m.worst_frame, "missed_frames":m.missed,"target_met":m.missed==0,
        }));
        use std::io::Seek;
        self.spool.rewind().map_err(io_error)?;
        self.spool.get_ref().set_len(0).map_err(io_error)?;
        Ok(())
    }
}

pub(crate) fn operation(input: &Value, cancel: Option<&AtomicBool>) -> R<Value> {
    encode(input, cancel, None)
}

pub(crate) fn encode(
    input: &Value,
    cancel: Option<&AtomicBool>,
    progress: Option<&Progress>,
) -> R<Value> {
    check_cancel(cancel)?;
    let mut fields = input
        .as_object()
        .ok_or("Expected a target quality request")?
        .clone();
    if fields.remove("action").is_some_and(|v| v != "encode") {
        return Err("Expected the encode action".into());
    }
    let source = field_path(&fields, "source", true)?.unwrap();
    let output = field_path(&fields, "output", true)?.unwrap();
    let overwrite = field_bool(&fields, "overwrite", false)?;
    for field in ["source", "output", "overwrite"] {
        fields.remove(field);
    }
    let options = Options::parse(&fields)?;
    refuse_parent_traversal(&output, "output")?;
    if !output
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("mp4"))
    {
        return Err("Choose an MP4 output file".into());
    }
    if source == output || disc_os_ffi::fs::same_file_identity(&source, &output) {
        return Err("The output must be different from the source".into());
    }
    check_targets_writable(std::slice::from_ref(&output), overwrite)?;
    if output.exists() && !output.is_file() {
        return Err("The output must be a regular file".into());
    }
    let mut detector = options.detector(cancel)?;
    detector.source = source.clone();
    let probe = probe_source(&source)?;
    // These codecs supply YUV planes directly. The RGB paths instead use
    // the matrix of rgb24_to_yuv420p when preparing the encoder input.
    let color = match &probe {
        Probed::Mp4 { tracks, .. } => tracks
            .iter()
            .find(|t| t.is_video())
            .filter(|t| {
                matches!(
                    t.codec.as_str(),
                    "avc1"
                        | "avc3"
                        | "hvc1"
                        | "hev1"
                        | "apcn"
                        | "apch"
                        | "apcs"
                        | "apco"
                        | "ap4h"
                        | "ap4x"
                )
            })
            .and_then(|t| {
                Some((
                    t.color_primaries?,
                    t.transfer_characteristics?,
                    t.matrix_coefficients?,
                    t.full_range.unwrap_or(false),
                ))
            }),
        _ => None,
    };
    let input_bytes = fs::metadata(&source).map_err(io_error)?.len();
    let scan = run_scan(probe, &detector)?;
    if let Some(progress) = progress {
        progress.total.store(
            scan.frames * options.quantizers().len() as u64,
            Ordering::Relaxed,
        );
    }
    check_cancel(cancel)?;
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent).map_err(io_error)?;
    let (stage, file) = Scratch::new(parent, "movie")?;
    let (path, raw) = Scratch::new(parent, "frames")?;
    let session = Session {
        color,
        progress,
        scan: &scan,
        options: &options,
        cancel,
        spool: BufWriter::new(raw),
        path,
        scenes: Vec::new(),
        total: 0.0,
        minimum: 100.0,
        missed: 0,
        video_bytes: 0,
        workers: 0,
    };
    let plan = CutPlan {
        index: 1,
        name: target_display(&output),
        target: output.clone(),
        staging: stage.0.clone(),
        staging_file: RefCell::new(Some(file)),
        start: 0,
        end: usize::try_from(scan.frames).map_err(|_| "Frame count exceeds address space")?,
        markers: Vec::new(),
        video: VideoPlan::Target(RefCell::new(session)),
    };
    reencode_plans_budgeted(&source, &scan, &[&plan], options.audio_kbps)?;
    let VideoPlan::Target(session) = plan.video else {
        unreachable!()
    };
    let session = session.into_inner();
    let tracks = mp4::read_tracks(&stage.0)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("No encoded video")?;
    if video.sizes.len() as u64 != scan.frames
        || session.scenes.len() != scan.chapters.len()
        || video.sizes.iter().map(|&n| u64::from(n)).sum::<u64>() != session.video_bytes
    {
        return Err("The completed movie does not match the measured scenes".into());
    }
    let bytes = fs::metadata(&stage.0).map_err(io_error)?.len();
    let warning = (session.missed > 0).then(|| {
        format!(
            "{} frames below target {}. Minimum measured quality {}.",
            session.missed, options.target_quality, session.minimum
        )
    });
    let report = json!({
        "operation":"target_quality_encoding","action":"encode",
        "source":source,"output":output,"source_bytes":input_bytes,"output_bytes":bytes,
        "video_bytes":session.video_bytes,"codec":"H.264","audio_tracks":tracks.iter().filter(|t|&t.handler==b"soun").count(),
        "width":video.width, "height":video.height, "frames":scan.frames,
        "metric":"Multiscale XYB structure and detail", "reference":"8-bit 4:2:0 encoder input",
        "target_quality":options.target_quality, "target_met":session.missed==0,"warning":warning,
        "minimum_quality":session.minimum,"mean_quality":session.total/scan.frames as f64,
        "missed_frames":session.missed,"scene_count":session.scenes.len(),"scenes":session.scenes,
        "quantizers":options.quantizers(),"workers_requested":options.workers,"workers":session.workers,
        "settings":fields,
    });
    check_cancel(cancel)?;
    if overwrite {
        fs::rename(&stage.0, &output).map_err(|e| format!("Could not publish the MP4: {e}"))?;
    } else {
        disc_os_ffi::fs::atomic_move_no_replace(&stage.0, &output).map_err(io_error)?;
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_quality_search_includes_endpoints_and_validates_ranges() {
        let parse = |value: Value| Options::parse(value.as_object().unwrap());
        assert_eq!(
            parse(json!({})).unwrap().quantizers(),
            (0..=51).collect::<Vec<_>>()
        );
        assert_eq!(
            parse(json!({"min_qp":7,"max_qp":18,"qp_step":4}))
                .unwrap()
                .quantizers(),
            [7, 11, 15, 18]
        );
        assert_eq!(
            parse(json!({"min_qp":51,"max_qp":51}))
                .unwrap()
                .quantizers(),
            [51]
        );
        for bad in [
            json!({"target_quality":100.001}),
            json!({"target_quality":-0.1}),
            json!({"min_qp":51,"max_qp":50}),
            json!({"qp_step":0}),
            json!({"keyframe_interval":0}),
            json!({"histogram_bins":257}),
            json!({"shortfall":"ignore"}),
            json!({"source":"saved"}),
        ] {
            assert!(parse(bad.clone()).is_err(), "{bad}");
        }
        let explicit = crate::memory_budget::host_cpu_cores() + 7;
        let opts = parse(json!({"workers":explicit})).unwrap();
        assert_eq!(worker_count(opts.detector(None).unwrap().workers), explicit);
    }

    #[test]
    fn target_quality_worst_frame_takes_precedence_over_size_and_mean() {
        let good = Measurement {
            qp: 18,
            bytes: 900,
            keyframes: 1,
            sum: 182.0,
            minimum: 90.0,
            worst_frame: 0,
            missed: 0,
        };
        let tiny = Measurement {
            qp: 46,
            bytes: 100,
            sum: 189.0,
            minimum: 89.0,
            missed: 1,
            ..good
        };
        let closer = Measurement {
            qp: 45,
            bytes: 800,
            minimum: 89.5,
            ..tiny
        };
        assert!(good.better_than(&tiny));
        assert!(!tiny.better_than(&good));
        assert!(closer.better_than(&tiny));
        assert!(Measurement {
            bytes: 899,
            qp: 17,
            ..good
        }
        .better_than(&good));
        assert!(!Measurement {
            bytes: 899,
            keyframes: 2,
            ..good
        }
        .better_than(&good));
        assert!(!good.better_than(&good));
    }

    #[test]
    fn target_quality_cancel_is_local_and_never_publishes() {
        let cancelled = AtomicBool::new(true);
        assert!(operation(&json!({}), Some(&cancelled))
            .unwrap_err()
            .contains("cancelled"));
        assert!(check_cancel(None).is_ok());
    }
}
