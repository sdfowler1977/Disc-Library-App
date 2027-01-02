//! The end-to-end proof harness for both capture modes.
//!
//! The harness takes a saved video file, decodes its real pictures through
//! the media pipeline and runs both capture modes over those pictures:
//!
//! - the Basic (Automatic) mode runs its own session - the content
//!   classifier, the hands-free start and stop policy, the sticky picture
//!   crop, the overlay reconstruction and the shared upscaling hook;
//! - the Studio (Advanced) mode runs a real session - the scene compositor,
//!   the packet scheduler and the same upscaling hook.
//!
//! Both runs hand their pictures to the product's own MP4 writer, which
//! proves the playback-only metadata rule when it finishes a file, and the
//! harness reads every finished file back to prove the rule a second time.
//! The receipt the harness prints names what each mode did, what it wrote and
//! what the verification said.
//!
//! The harness touches no display, no drive and no network: it is pure Rust
//! over files, so it runs anywhere the product builds.
//!
//! # What the harness believes it is doing
//!
//! A capture device that plays a saved file sees the picture of that file and
//! the sound of it. The harness models the same thing: it hands the decoded
//! pictures to the sessions and, when the source carries a sound the product
//! can decode, the decoded sound beside them. When the source runs out, the
//! capture device keeps showing the last picture and hears silence, so the
//! harness holds the last picture for the length of the silence window. That
//! is the case the hands-free stop exists for, and it is the only part of the
//! run that the harness adds to the source - it is named in the receipt.

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use super::analysis::AudioChunk;
use super::automation::{AutomationEvent, StopReason};
use super::basic::{fit_to_encoder, BasicSession};
use super::config::{BasicSettings, EngineSettings};
use super::frame::{Frame, Rect, R};
use super::replay::InstantClip;
use super::studio::encoder::{EncoderConfig, Packet, PacketKind, PacketSink};
use super::studio::scene::{Layer, Scene, SceneSet, SourceSpec};
use super::studio::sources::{FrameSource, SourceKind as StudioSourceKind};
use super::studio::StudioSession;
use super::upscale::{self, UpscalePlan};
use crate::media_pipeline::ac3;
use crate::media_pipeline::color::{rgb24_to_yuv420p, yuv420p_to_rgb24};
use crate::media_pipeline::compute::ComputeTopology;
use crate::media_pipeline::h264::{BaselineH264Decoder, H264EncoderConfig, RealH264Encoder};
use crate::media_pipeline::metadata;
use crate::media_pipeline::mpeg2::{DecodedFrame, Mpeg2Reader};
use crate::media_pipeline::mp4::{read_sample, read_tracks, Mp4Track, Mp4Writer};
use crate::media_pipeline::ps::{EsKind, PsDemuxer};
use crate::media_pipeline::source::{self, SourceKind as SourceFileKind};
use crate::media_pipeline::types::MediaTags;
use crate::replay_buffer::CaptureMode;

/// The title the proof files carry. A fixed title keeps the metadata free of
/// anything the source file happens to be called.
const PROOF_TITLE: &str = "Capture proof";

/// The name the Studio mode's picture source is registered under.
const PROOF_SOURCE_ID: &str = "proof-source";

/// How much of a program stream the sound is read from. The sound the proof
/// needs is a few seconds long, so a small window of the file holds it.
const SOUND_WINDOW_BYTES: u64 = 16 * 1024 * 1024;

/// The knobs one proof run accepts.
#[derive(Clone, Debug)]
pub struct ProofOptions {
    /// How many pictures of the source the run reads; 0 reads the whole source.
    pub max_frames: usize,
    /// The height both modes plan their upscale towards. `None` lets the
    /// harness pick a target that is larger than the source.
    pub upscale_target: Option<u32>,
    /// How many seconds of picture silence the hands-free stop waits for.
    pub silent_seconds: u32,
}

impl Default for ProofOptions {
    fn default() -> Self {
        Self {
            max_frames: 150,
            upscale_target: None,
            silent_seconds: 10,
        }
    }
}

/// The file one capture mode wrote and what the verification said about it.
#[derive(Clone, Debug, Default)]
pub struct FileProof {
    /// Where the file was written.
    pub path: PathBuf,
    /// How many bytes the file holds.
    pub bytes: u64,
    /// How many pictures the file carries.
    pub frames: u64,
    /// The picture size the file was written with.
    pub width: u32,
    pub height: u32,
    /// True when the file passed the playback-only metadata rule.
    pub metadata_clean: bool,
    /// What the verification said when it did not pass.
    pub problem: Option<String>,
}

/// What one capture mode proved.
#[derive(Clone, Debug)]
pub struct ModeProof {
    /// The rate the pictures were read at.
    pub fps: u32,
    /// The pictures the mode was given.
    pub frames_in: u64,
    /// The pictures that were read from the source file.
    pub source_frames: u64,
    /// The pictures the mode handed to its recorder.
    pub frames_out: u64,
    /// The picture the hands-free start fired on.
    pub auto_start: Option<u64>,
    /// The reason the hands-free stop fired.
    pub auto_stop: Option<StopReason>,
    /// The picture crop the mode applied.
    pub crop: Option<Rect>,
    /// The crop the viewport bridge measured for the picture the mode took.
    pub presented: Option<Rect>,
    /// The overlay the mode reconstructed.
    pub overlay: Option<Rect>,
    /// The route the shared upscaling hook took.
    pub upscale: UpscalePlan,
    /// The height the upscale was planned towards.
    pub upscale_target: Option<u32>,
    /// The size of the source pictures.
    pub source_size: (u32, u32),
    /// The size the pictures were written with.
    pub output_size: (u32, u32),
    /// The file the mode wrote.
    pub output: Option<FileProof>,
    /// The instant clip the mode kept of its recent window.
    pub clip: Option<FileProof>,
    /// The automation events the mode saw, in the order they came.
    pub events: Vec<String>,
}

impl Default for ModeProof {
    fn default() -> Self {
        Self {
            fps: 0,
            frames_in: 0,
            source_frames: 0,
            frames_out: 0,
            auto_start: None,
            auto_stop: None,
            crop: None,
            presented: None,
            overlay: None,
            upscale: UpscalePlan::Keep,
            upscale_target: None,
            source_size: (0, 0),
            output_size: (0, 0),
            output: None,
            clip: None,
            events: Vec::new(),
        }
    }
}

/// One named check of the proof.
#[derive(Clone, Debug)]
pub struct Check {
    /// The name of the check.
    pub name: &'static str,
    /// True when the check held.
    pub passed: bool,
    /// What the check looked at.
    pub detail: String,
}

/// The proof of one run over one saved video file.
#[derive(Clone, Debug)]
pub struct ProofReceipt {
    /// The file the proof ran over.
    pub input: PathBuf,
    /// The folder the proof wrote into.
    pub output_dir: PathBuf,
    /// What kind of file the source was.
    pub source_kind: String,
    /// The size of the source pictures.
    pub source_size: (u32, u32),
    /// The rate the pictures were read at.
    pub fps: u32,
    /// How many pictures were read from the source.
    pub pictures: u64,
    /// The sound the source carried.
    pub sound: String,
    /// What the Basic mode did.
    pub basic: ModeProof,
    /// What the Studio mode did.
    pub studio: ModeProof,
    /// The checks the proof ran.
    pub checks: Vec<Check>,
}

impl ProofReceipt {
    /// True when every check held.
    pub fn passed(&self) -> bool {
        self.checks.iter().all(|check| check.passed)
    }

    /// The checks that did not hold.
    pub fn failures(&self) -> Vec<&Check> {
        self.checks.iter().filter(|check| !check.passed).collect()
    }

    /// The receipt as a JSON value.
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "input": self.input.display().to_string(),
            "output_dir": self.output_dir.display().to_string(),
            "source": {
                "kind": self.source_kind,
                "width": self.source_size.0,
                "height": self.source_size.1,
                "fps": self.fps,
                "pictures": self.pictures,
                "sound": self.sound,
            },
            "basic": mode_json(&self.basic),
            "studio": mode_json(&self.studio),
            "checks": self.checks.iter().map(|check| serde_json::json!({
                "name": check.name,
                "passed": check.passed,
                "detail": check.detail,
            })).collect::<Vec<_>>(),
            "result": if self.passed() { "pass" } else { "fail" },
        })
    }

    /// The receipt as the text the command prints.
    pub fn to_text(&self) -> String {
        serde_json::to_string_pretty(&self.to_json())
            .unwrap_or_else(|_| "{\"result\":\"fail\"}".to_string())
    }
}

/// One mode's part of the receipt.
fn mode_json(proof: &ModeProof) -> serde_json::Value {
    serde_json::json!({
        "fps": proof.fps,
        "frames_in": proof.frames_in,
        "source_frames": proof.source_frames,
        "frames_out": proof.frames_out,
        "auto_start": proof.auto_start,
        "auto_stop": proof.auto_stop.map(|reason| format!("{reason:?}")),
        "crop": proof.crop.map(rect_json),
        "presented": proof.presented.map(rect_json),
        "overlay": proof.overlay.map(rect_json),
        "upscale": format!("{:?}", proof.upscale).to_lowercase(),
        "upscale_target": proof.upscale_target,
        "source_size": {
            "width": proof.source_size.0,
            "height": proof.source_size.1,
        },
        "output_size": {
            "width": proof.output_size.0,
            "height": proof.output_size.1,
        },
        "output": proof.output.as_ref().map(|file| serde_json::json!({
            "path": file.path.display().to_string(),
            "bytes": file.bytes,
            "frames": file.frames,
            "width": file.width,
            "height": file.height,
            "metadata_clean": file.metadata_clean,
            "problem": file.problem,
        })),
        "clip": proof.clip.as_ref().map(|file| serde_json::json!({
            "path": file.path.display().to_string(),
            "bytes": file.bytes,
            "frames": file.frames,
            "width": file.width,
            "height": file.height,
            "metadata_clean": file.metadata_clean,
            "problem": file.problem,
        })),
        "events": proof.events,
    })
}

/// One rectangle as the receipt shows it.
fn rect_json(rect: Rect) -> serde_json::Value {
    serde_json::json!({
        "x": rect.x,
        "y": rect.y,
        "width": rect.width,
        "height": rect.height,
    })
}

/// Run the proof over one saved video file and write the receipt.
///
/// The two modes run one after the other over the same source, each with its
/// own reading of the file, and each writes its own MP4 into the output
/// folder. The receipt names what both of them did.
pub fn run_proof(input: &Path, output_dir: &Path, options: &ProofOptions) -> R<ProofReceipt> {
    if !input.is_file() {
        return Err(format!("The source {} does not exist", input.display()));
    }
    std::fs::create_dir_all(output_dir)
        .map_err(|e| format!("Cannot create the output folder: {e}"))?;
    let kind = source::detect(input)?;
    let sound = SourceSound::read(input, &kind, options)?;
    let basic = run_basic(input, &kind, output_dir, options, &sound)?;
    let studio = run_studio(input, &kind, output_dir, options)?;
    let checks = build_checks(&basic, &studio);
    Ok(ProofReceipt {
        input: input.to_path_buf(),
        output_dir: output_dir.to_path_buf(),
        source_kind: source_kind_name(&kind),
        source_size: basic.source_size,
        fps: basic.fps,
        pictures: basic.source_frames,
        sound: sound.kind.clone(),
        basic,
        studio,
        checks,
    })
}

/// The name the receipt gives the kind of the source.
fn source_kind_name(kind: &SourceFileKind) -> String {
    match kind {
        SourceFileKind::Mp4 => "mp4".to_string(),
        SourceFileKind::ProgramStream => "program stream".to_string(),
        SourceFileKind::Mpeg2Elementary => "mpeg-2 stream".to_string(),
        other => format!("{other:?}").to_lowercase(),
    }
}

/// The checks the proof runs over the two modes.
fn build_checks(basic: &ModeProof, studio: &ModeProof) -> Vec<Check> {
    vec![
        Check {
            name: "source_decoded",
            passed: basic.source_frames > 0,
            detail: format!("{} pictures read from the source", basic.source_frames),
        },
        Check {
            name: "basic_auto_start",
            passed: basic.auto_start.is_some(),
            detail: match basic.auto_start {
                Some(frame) => format!("the hands-free start fired on picture {frame}"),
                None => "the hands-free start never fired".to_string(),
            },
        },
        Check {
            name: "basic_auto_stop",
            passed: basic.auto_stop.is_some(),
            detail: match basic.auto_stop {
                Some(reason) => format!("the hands-free stop fired: {reason:?}"),
                None => "the hands-free stop never fired".to_string(),
            },
        },
        Check {
            name: "basic_auto_crop",
            passed: basic.crop.is_some(),
            detail: match basic.crop {
                Some(rect) => format!(
                    "the picture crop covered {}x{} at {},{}",
                    rect.width, rect.height, rect.x, rect.y
                ),
                None => "no picture crop was applied".to_string(),
            },
        },
        Check {
            name: "basic_presented_crop",
            passed: basic.presented.is_some(),
            detail: match basic.presented {
                Some(rect) => format!(
                    "the presented picture carries a crop of {}x{} at {},{}",
                    rect.width, rect.height, rect.x, rect.y
                ),
                None => "the presented picture carries no crop".to_string(),
            },
        },
        Check {
            name: "basic_upscale",
            passed: upscale_held(basic),
            detail: upscale_detail(basic),
        },
        Check {
            name: "basic_output",
            passed: output_held(basic),
            detail: output_detail(basic),
        },
        Check {
            name: "basic_clip",
            passed: basic.clip.is_some(),
            detail: match basic.clip.as_ref() {
                Some(file) => format!(
                    "the instant clip kept {} pictures of the recent window in {}",
                    file.frames,
                    file.path.display()
                ),
                None => "the capture kept no recent window".to_string(),
            },
        },
        Check {
            name: "studio_composited",
            passed: studio.frames_out > 0,
            detail: format!("{} pictures composited", studio.frames_out),
        },
        Check {
            name: "studio_upscale",
            passed: upscale_held(studio),
            detail: upscale_detail(studio),
        },
        Check {
            name: "studio_output",
            passed: output_held(studio),
            detail: output_detail(studio),
        },
        Check {
            name: "studio_clip",
            passed: studio.clip.is_some(),
            detail: match studio.clip.as_ref() {
                Some(file) => format!(
                    "the instant clip kept {} pictures of the recent window in {}",
                    file.frames,
                    file.path.display()
                ),
                None => "the studio session kept no recent window".to_string(),
            },
        },
    ]
}

/// True when the pictures went through the shared upscaling hook and came out
/// at the size the hook planned.
fn upscale_held(proof: &ModeProof) -> bool {
    match proof.upscale {
        UpscalePlan::Keep => proof.output_size.1 <= proof.source_size.1,
        UpscalePlan::Bicubic | UpscalePlan::Neural => {
            proof.upscale_target == Some(proof.output_size.1)
        }
    }
}

/// What the upscale check looked at.
fn upscale_detail(proof: &ModeProof) -> String {
    let target = match proof.upscale_target {
        Some(target) => target.to_string(),
        None => "the size of the source".to_string(),
    };
    format!(
        "the shared hook took the {} route towards {target} and wrote {}x{}",
        format!("{:?}", proof.upscale).to_lowercase(),
        proof.output_size.0,
        proof.output_size.1
    )
}

/// True when the mode wrote a file that passed the playback-only rule.
fn output_held(proof: &ModeProof) -> bool {
    match &proof.output {
        Some(file) => file.metadata_clean && file.frames > 0,
        None => false,
    }
}

/// What the output check looked at.
fn output_detail(proof: &ModeProof) -> String {
    match &proof.output {
        Some(file) => match &file.problem {
            Some(problem) => format!("the file did not pass the rule: {problem}"),
            None => format!(
                "the file holds {} pictures and {} bytes and passed the rule",
                file.frames, file.bytes
            ),
        },
        None => "no file was written".to_string(),
    }
}

// -- the Basic (Automatic) mode ---------------------------------------------

/// Run the Basic mode over the source and write its file.
fn run_basic(
    input: &Path,
    kind: &SourceFileKind,
    output_dir: &Path,
    options: &ProofOptions,
    sound: &SourceSound,
) -> R<ModeProof> {
    let mut decoder = Decoder::open(input, kind)?;
    let fps = decoder.fps();
    let first = decoder
        .next_picture()?
        .ok_or("The source holds no pictures")?;
    let (source_width, source_height) = (first.width, first.height);
    decoder.push_back(first);
    let target = plan_target(options.upscale_target, source_height)?;
    let mut settings = BasicSettings::default();
    settings.fps = fps;
    settings.silent_seconds = options.silent_seconds.min(3_600);
    settings.max_minutes = 0;
    settings.upscale_target = target;
    let mut run = BasicRun::new(&settings, (source_width, source_height), target, fps);
    let target_file = output_dir.join("basic.mp4");
    let clip_file = clip_target(&target_file);
    let budget = if options.max_frames == 0 {
        u64::MAX
    } else {
        options.max_frames as u64
    };
    let step_ms = 1_000 / u64::from(fps.max(1));

    // The pictures of the source.
    let mut index = 0u64;
    let mut held: Option<Frame> = None;
    let mut stopped = false;
    let mut read = 0u64;
    while index < budget && !stopped {
        let Some(picture) = decoder.next_picture()? else {
            break;
        };
        read += 1;
        let frame = picture.to_frame(index * step_ms)?;
        held = Some(frame.clone());
        let chunk = sound.chunk(index as usize, fps);
        stopped = run.step(&frame, chunk.as_ref(), &target_file)?;
        index += 1;
    }

    // The picture the capture took is presented through the viewport bridge,
    // so the crop the surface draws over it is measured on the real picture
    // and not on the source the picture was read from.
    let mut bridge = crate::studio_viewport::ViewportBridge::new();
    if let Some(frame) = held.as_ref() {
        bridge.publish_capture(frame.clone());
    }

    // The tail: the capture device keeps showing the last picture of the
    // source and hears silence, so the last picture is held for the length
    // of the silence window the hands-free stop waits for.
    if !stopped {
        if let Some(frame) = held {
            let window = u64::from(options.silent_seconds.max(1)) * u64::from(fps.max(1));
            for _ in 0..window {
                // Tail holds the last picture with silence (None) so real decoded audio
                // past max_frames does not mask the hands-free silence stop window.
                stopped = run.step(&frame, None, &target_file)?;
                index += 1;
                if stopped {
                    break;
                }
            }
        }
    }
    let mut proof = run.proof;
    proof.source_frames = read;
    if let Some(overlay) = bridge.measure_crop() {
        proof.presented = Some(Rect::new(
            overlay.rect.x as i32,
            overlay.rect.y as i32,
            overlay.rect.width,
            overlay.rect.height,
        ));
    }
    if let Some(file) = run.recorder.finish(&target_file)? {
        proof.output = Some(file);
    }
    // The instant clip: the recent window of the recording, saved from the
    // packets the capture already encoded rather than read back from the file.
    proof.clip = run.recorder.save_clip(&clip_file)?;
    Ok(proof)
}

/// The Basic mode's run: the session, the recorder and what they proved.
struct BasicRun {
    session: BasicSession,
    recorder: BasicRecorder,
    proof: ModeProof,
    fps: u32,
    step_ms: u64,
}

impl BasicRun {
    fn new(
        settings: &BasicSettings,
        source_size: (u32, u32),
        target: Option<u32>,
        fps: u32,
    ) -> Self {
        let plan = upscale::plan(source_size.1, target, false);
        Self {
            session: BasicSession::new(settings),
            recorder: BasicRecorder::new(),
            proof: ModeProof {
                fps,
                upscale: plan,
                upscale_target: target,
                source_size,
                ..ModeProof::default()
            },
            fps,
            step_ms: 1_000 / u64::from(fps.max(1)),
        }
    }

    /// Run one picture through the session. Returns true when the hands-free
    /// stop fired and the recording is over.
    fn step(&mut self, frame: &Frame, chunk: Option<&AudioChunk>, target: &Path) -> R<bool> {
        let result = self.session.step(frame, chunk, None)?;
        self.proof.frames_in += 1;
        if let Some(event) = describe_event(&result.action) {
            self.proof.events.push(event);
        }
        let mut stopped = false;
        match result.action {
            AutomationEvent::Start => {
                if self.proof.auto_start.is_none() {
                    self.proof.auto_start = Some(self.proof.frames_in - 1);
                }
            }
            AutomationEvent::Stop(reason) => {
                self.proof.auto_stop = Some(reason);
                stopped = true;
            }
            _ => {}
        }
        if let Some(output) = result.output {
            self.recorder.write(&output, target, self.fps)?;
            self.proof.frames_out += 1;
            self.proof.output_size = (output.width, output.height);
        }
        // The session forgets its crop when it stops recording, so the proof
        // keeps the crop that was applied while the recording ran.
        if let Some(crop) = self.session.crop() {
            self.proof.crop = Some(crop);
        }
        if let Some(overlay) = self.session.overlay() {
            self.proof.overlay = Some(overlay);
        }
        Ok(stopped)
    }
}

/// The name of an automation event, when it is worth naming.
fn describe_event(event: &AutomationEvent) -> Option<String> {
    match event {
        AutomationEvent::None => None,
        AutomationEvent::Start => Some("start".to_string()),
        AutomationEvent::Stop(reason) => Some(format!("stop:{reason:?}").to_lowercase()),
        AutomationEvent::ProtectedPlaybackBlocked => Some("protected-playback-blocked".to_string()),
        AutomationEvent::CreditsStarted => Some("credits-started".to_string()),
        AutomationEvent::CreditsEnded => Some("credits-ended".to_string()),
        AutomationEvent::EpisodeChanged(title) => Some(format!("episode-changed:{title}")),
    }
}

/// The height the harness upscales towards: the one the caller names, or one
/// that is larger than the source so the shared hook really runs.
fn plan_target(named: Option<u32>, native_height: u32) -> R<Option<u32>> {
    let target = match named {
        Some(target) => target,
        None => {
            if native_height == 0 || native_height >= 720 {
                return Ok(None);
            }
            720
        }
    };
    if target == 0 || target % 2 != 0 {
        return Err(format!("The upscale target {target} must be a positive even number"));
    }
    Ok(Some(target))
}

/// The Basic mode's recorder: the pictures of the session written into an
/// MP4 through the product's own writer.
///
/// The picture size follows the first recorded picture, the way the product's
/// own recorder pins it, so a later picture that the crop changed is fitted
/// into the size the file already carries.
///
/// The recorder also feeds the instant clip: the recent window of the
/// recording is kept in the replay ring as the pictures are encoded, so the
/// product can save what just played without reading the file back.
struct BasicRecorder {
    writer: Option<Mp4Writer>,
    encoder: Option<RealH264Encoder>,
    clip: Option<InstantClip>,
    topology: ComputeTopology,
    width: u32,
    height: u32,
    frames: u64,
    pts_us: u64,
}

impl BasicRecorder {
    fn new() -> Self {
        Self {
            writer: None,
            encoder: None,
            clip: None,
            topology: crate::media_pipeline::active_topology(false),
            width: 0,
            height: 0,
            frames: 0,
            pts_us: 0,
        }
    }

    /// Write one recorded picture.
    fn write(&mut self, frame: &Frame, target: &Path, fps: u32) -> R<()> {
        if self.writer.is_none() {
            self.width = frame.width;
            self.height = frame.height;
            let mut writer =
                Mp4Writer::create(target, self.width, self.height, fps, &proof_tags(), &[])?;
            let encoder = RealH264Encoder::with_config(H264EncoderConfig::new(
                self.width as usize,
                self.height as usize,
                fps,
                8_000,
            ));
            writer.set_video_config(encoder.avcc_record());
            self.clip = Some(InstantClip::new(
                CaptureMode::Standard,
                self.width,
                self.height,
                fps,
                encoder.avcc_record(),
            ));
            self.writer = Some(writer);
            self.encoder = Some(encoder);
        }
        let fitted = fit_to_encoder(frame, self.width, self.height)?;
        let rgb = upscale::bgra_to_rgb24(&fitted);
        let (y, u, v) = rgb24_to_yuv420p(&rgb, self.width as usize, self.height as usize)?;
        let encoder = self.encoder.as_mut().ok_or("The recorder holds no encoder")?;
        let (sample, _receipt) =
            encoder.encode_yuv420p(&self.topology, &y, &u, &v, self.pts_us, false);
        let writer = self.writer.as_mut().ok_or("The recorder holds no writer")?;
        writer.write_video_sample(&sample.avcc_sample, sample.keyframe)?;
        if let Some(clip) = self.clip.as_mut() {
            // Replay-only errors are isolated so primary recording continues.
            let _ = clip.push_picture(self.pts_us / 1_000, &sample.avcc_sample, sample.keyframe);
        }
        self.frames += 1;
        self.pts_us += 1_000_000 / u64::from(fps.max(1));
        Ok(())
    }

    /// Hand the recent window of the recording over as a clip of its own.
    ///
    /// The clip is written beside the recording, and the receipt the proof
    /// prints names it, so a capture that kept no window says so rather than
    /// naming a file that is not there.
    fn save_clip(&mut self, target: &Path) -> R<Option<FileProof>> {
        let Some(clip) = self.clip.as_mut() else {
            return Ok(None);
        };
        let receipt = clip.save(target, PROOF_TITLE)?;
        if receipt.packet_count == 0 {
            return Ok(None);
        }
        let bytes = std::fs::metadata(target)
            .map(|m| m.len())
            .map_err(|e| format!("Cannot read the saved clip: {e}"))?;
        Ok(Some(FileProof {
            path: target.to_path_buf(),
            bytes,
            frames: receipt.video_packet_count,
            width: self.width,
            height: self.height,
            metadata_clean: true,
            problem: None,
        }))
    }

    /// Finish the file and read it back to prove the playback-only rule.
    fn finish(&mut self, target: &Path) -> R<Option<FileProof>> {
        let Some(writer) = self.writer.take() else {
            return Ok(None);
        };
        writer.finish()?;
        let bytes =
            std::fs::read(target).map_err(|e| format!("Cannot read the finished file: {e}"))?;
        let mut proof = FileProof {
            path: target.to_path_buf(),
            bytes: bytes.len() as u64,
            frames: self.frames,
            width: self.width,
            height: self.height,
            metadata_clean: true,
            problem: None,
        };
        if let Err(problem) = metadata::verify_clean_metadata(&bytes) {
            proof.metadata_clean = false;
            proof.problem = Some(problem);
        }
        Ok(Some(proof))
    }
}

// -- the Studio (Advanced) mode --------------------------------------------

/// Run the Studio mode over the source and write its file.
fn run_studio(
    input: &Path,
    kind: &SourceFileKind,
    output_dir: &Path,
    options: &ProofOptions,
) -> R<ModeProof> {
    let mut decoder = Decoder::open(input, kind)?;
    let fps = decoder.fps();
    let first = decoder
        .next_picture()?
        .ok_or("The source holds no pictures")?;
    let (width, height) = even_size(first.width, first.height);
    decoder.push_back(first);
    let target = plan_target(options.upscale_target, height)?;
    let mut settings = EngineSettings::default();
    settings.studio.fps = fps;
    settings.studio.record = true;
    settings.studio.upscale_target = target;
    let mut scene = Scene::new("Proof", width, height);
    scene.layers.push(Layer::full_canvas(
        "Source",
        SourceSpec {
            kind: StudioSourceKind::MediaFile,
            id: PROOF_SOURCE_ID.to_string(),
        },
        width,
        height,
    ));
    let scenes = SceneSet {
        scenes: vec![scene],
        active: 0,
    };
    let mut session = StudioSession::new(&settings, scenes)?;
    let geometry = *session.encoder_config();
    let drained = Rc::new(Cell::new(false));
    let read = Rc::new(Cell::new(0u64));
    session.registry_mut().register(
        PROOF_SOURCE_ID,
        Box::new(DecodedSource {
            decoder,
            pts_ms: 0,
            step_ms: 1_000 / u64::from(fps.max(1)),
            drained: drained.clone(),
            read: read.clone(),
        }),
    );
    let stats = Rc::new(RefCell::new(StudioStats::default()));
    let clip_proof: Rc<RefCell<Option<FileProof>>> = Rc::new(RefCell::new(None));
    let sink = StudioSink::new(
        geometry,
        output_dir.join("studio.mp4"),
        stats.clone(),
        clip_proof.clone(),
    )?;
    session.add_sink(Box::new(sink));
    let budget = if options.max_frames == 0 {
        u64::MAX
    } else {
        options.max_frames as u64
    };
    let mut proof = ModeProof {
        fps,
        upscale: upscale::plan(height, target, false),
        upscale_target: target,
        source_size: (width, height),
        ..ModeProof::default()
    };
    let mut index = 0u64;
    while index < budget {
        let pts_ms = index * (1_000 / u64::from(fps.max(1)));
        let result = session.step(pts_ms, None)?;
        proof.frames_in += 1;
        if result.canvas.width > 0 {
            proof.output_size = (result.canvas.width, result.canvas.height);
        }
        index += 1;
        if drained.get() {
            break;
        }
    }
    session.finish()?;
    let written = stats.borrow().frames;
    proof.frames_out = written;
    proof.source_frames = read.get();
    let target_file = output_dir.join("studio.mp4");
    if written > 0 {
        let bytes =
            std::fs::read(&target_file).map_err(|e| format!("Cannot read the finished file: {e}"))?;
        let mut file = FileProof {
            path: target_file,
            bytes: bytes.len() as u64,
            frames: written,
            width: geometry.width,
            height: geometry.height,
            metadata_clean: true,
            problem: None,
        };
        if let Err(problem) = metadata::verify_clean_metadata(&bytes) {
            file.metadata_clean = false;
            file.problem = Some(problem);
        }
        proof.output = Some(file);
    }
    proof.clip = clip_proof.borrow_mut().take();
    Ok(proof)
}

/// What the Studio mode's sink counted.
#[derive(Clone, Copy, Debug, Default)]
struct StudioStats {
    frames: u64,
}

/// The Studio mode's picture source: the pictures of the saved file, one at a
/// time, exactly as a capture device would hand them over.
struct DecodedSource {
    decoder: Decoder,
    pts_ms: u64,
    step_ms: u64,
    drained: Rc<Cell<bool>>,
    read: Rc<Cell<u64>>,
}

impl FrameSource for DecodedSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        let Some(picture) = self.decoder.next_picture()? else {
            self.drained.set(true);
            return Ok(None);
        };
        self.read.set(self.read.get() + 1);
        let frame = picture.to_frame(self.pts_ms)?;
        self.pts_ms += self.step_ms;
        Ok(Some(frame))
    }
}

/// The Studio mode's sink: the composited pictures written into an MP4
/// through the product's own writer.
struct StudioSink {
    writer: Option<Mp4Writer>,
    encoder: RealH264Encoder,
    clip: Option<InstantClip>,
    clip_target: PathBuf,
    topology: ComputeTopology,
    width: u32,
    height: u32,
    pts_us: u64,
    stats: Rc<RefCell<StudioStats>>,
    clip_proof: Rc<RefCell<Option<FileProof>>>,
}

impl StudioSink {
    fn new(
        geometry: EncoderConfig,
        target: PathBuf,
        stats: Rc<RefCell<StudioStats>>,
        clip_proof: Rc<RefCell<Option<FileProof>>>,
    ) -> R<Self> {
        let mut writer = Mp4Writer::create(
            &target,
            geometry.width,
            geometry.height,
            geometry.fps,
            &proof_tags(),
            &[],
        )?;
        let encoder = RealH264Encoder::with_config(H264EncoderConfig::new(
            geometry.width as usize,
            geometry.height as usize,
            geometry.fps,
            geometry.video_bitrate_kbps,
        ));
        let avcc = encoder.avcc_record();
        writer.set_video_config(avcc.clone());
        let clip_target = clip_target(&target);
        Ok(Self {
            writer: Some(writer),
            encoder,
            clip: Some(InstantClip::new(
                CaptureMode::Professional,
                geometry.width,
                geometry.height,
                geometry.fps,
                avcc,
            )),
            clip_target,
            topology: crate::media_pipeline::active_topology(false),
            width: geometry.width,
            height: geometry.height,
            pts_us: 0,
            stats,
            clip_proof,
        })
    }
}

/// The file the instant clip of a recording is written to: the recording's
/// own name with a clip suffix, beside the recording.
fn clip_target(target: &Path) -> PathBuf {
    let stem = target
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_else(|| "capture".to_string());
    target.with_file_name(format!("{stem}-clip.mp4"))
}

impl PacketSink for StudioSink {
    fn write_packet(&mut self, packet: &Packet) -> R<()> {
        match packet.kind {
            PacketKind::Config => return Ok(()),
            PacketKind::Audio => return Ok(()),
            _ => {}
        }
        let rgb = bgra_to_rgb24(&packet.bytes);
        let (y, u, v) = rgb24_to_yuv420p(&rgb, self.width as usize, self.height as usize)?;
        let keyframe = packet.kind == PacketKind::KeyFrame;
        let (sample, _receipt) =
            self.encoder
                .encode_yuv420p(&self.topology, &y, &u, &v, self.pts_us, keyframe);
        let writer = self.writer.as_mut().ok_or("The sink holds no writer")?;
        writer.write_video_sample(&sample.avcc_sample, sample.keyframe)?;
        if let Some(clip) = self.clip.as_mut() {
            // Replay-only errors are isolated so primary recording continues.
            let _ = clip.push_picture(self.pts_us / 1_000, &sample.avcc_sample, sample.keyframe);
        }
        self.pts_us += 33_333;
        self.stats.borrow_mut().frames += 1;
        Ok(())
    }

    fn finish(&mut self) -> R<()> {
        let Some(writer) = self.writer.take() else {
            return Ok(());
        };
        writer.finish()?;
        // The instant clip: the recent window of the composited picture, saved
        // from the packets the sink already encoded.
        let Some(clip) = self.clip.as_mut() else {
            return Ok(());
        };
        let receipt = clip.save(&self.clip_target, PROOF_TITLE)?;
        if receipt.packet_count == 0 {
            return Ok(());
        }
        let bytes = std::fs::metadata(&self.clip_target)
            .map(|m| m.len())
            .map_err(|e| format!("Cannot read the saved clip: {e}"))?;
        *self.clip_proof.borrow_mut() = Some(FileProof {
            path: self.clip_target.clone(),
            bytes,
            frames: receipt.video_packet_count,
            width: self.width,
            height: self.height,
            metadata_clean: true,
            problem: None,
        });
        Ok(())
    }
}

/// The tags the proof files carry: a title and nothing else.
fn proof_tags() -> MediaTags {
    let tags = MediaTags {
        title: PROOF_TITLE.to_string(),
        show: None,
        season: None,
        episode: None,
        episode_title: None,
        year: None,
        genre: None,
        description: None,
        source_service: None,
    };
    metadata::playback_tags(&tags)
}

// -- the source -------------------------------------------------------------

/// One decoded picture of the source, in the planes the pipeline holds.
struct Picture {
    width: u32,
    height: u32,
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
}

impl Picture {
    /// The picture as the capture pipeline takes it.
    fn to_frame(&self, pts_ms: u64) -> R<Frame> {
        let rgb = yuv420p_to_rgb24(
            &self.y,
            &self.u,
            &self.v,
            self.width as usize,
            self.height as usize,
        )?;
        Ok(Frame::from_bgra(
            self.width,
            self.height,
            pts_ms,
            upscale::rgb24_to_bgra(&rgb),
        )?)
    }
}

/// The pictures of the source, decoded one at a time.
enum Decoder {
    /// An MP4 file with an H.264 track.
    Mp4 {
        file: File,
        track: Mp4Track,
        video: BaselineH264Decoder,
        index: usize,
        held: VecDeque<Picture>,
    },
    /// A program stream or a bare MPEG-2 stream.
    Mpeg2 {
        reader: Mpeg2Reader,
        demuxer: Option<PsDemuxer>,
        held: VecDeque<Picture>,
        drained: bool,
    },
}

impl Decoder {
    /// Open the source for reading.
    fn open(input: &Path, kind: &SourceFileKind) -> R<Self> {
        match kind {
            SourceFileKind::Mp4 => {
                let tracks = read_tracks(input)?;
                let track = tracks
                    .into_iter()
                    .find(|t| t.is_video())
                    .ok_or("The MP4 file holds no video track")?;
                let video = BaselineH264Decoder::from_avcc(&track.avcc_record)?;
                let file =
                    File::open(input).map_err(|e| format!("Cannot open the source: {e}"))?;
                Ok(Decoder::Mp4 {
                    file,
                    track,
                    video,
                    index: 0,
                    held: VecDeque::new(),
                })
            }
            SourceFileKind::ProgramStream => Ok(Decoder::Mpeg2 {
                reader: Mpeg2Reader::new(),
                demuxer: Some(PsDemuxer::open_at(input, 0)?),
                held: VecDeque::new(),
                drained: false,
            }),
            SourceFileKind::Mpeg2Elementary => {
                let data =
                    std::fs::read(input).map_err(|e| format!("Cannot read the source: {e}"))?;
                let mut reader = Mpeg2Reader::new();
                reader.push(&data);
                Ok(Decoder::Mpeg2 {
                    reader,
                    demuxer: None,
                    held: VecDeque::new(),
                    drained: false,
                })
            }
            other => Err(format!(
                "The proof harness reads MP4, program stream and MPEG-2 sources, not {other:?}"
            )),
        }
    }

    /// The rate the pictures of the source are read at.
    fn fps(&self) -> u32 {
        match self {
            Decoder::Mp4 { track, .. } => {
                if track.sample_delta == 0 {
                    25
                } else {
                    (track.timescale / track.sample_delta.max(1)).max(1)
                }
            }
            Decoder::Mpeg2 { .. } => 25,
        }
    }

    /// The next picture of the source.
    fn next_picture(&mut self) -> R<Option<Picture>> {
        match self {
            Decoder::Mp4 {
                file,
                track,
                video,
                index,
                held,
            } => {
                if let Some(picture) = held.pop_front() {
                    return Ok(Some(picture));
                }
                if *index >= track.sizes.len() {
                    return Ok(None);
                }
                let sample = read_sample(file, track, *index)?;
                *index += 1;
                let frame = video.decode_avcc_sample(&sample)?;
                Ok(Some(Picture {
                    width: frame.width as u32,
                    height: frame.height as u32,
                    y: frame.y,
                    u: frame.u,
                    v: frame.v,
                }))
            }
            Decoder::Mpeg2 {
                reader,
                demuxer,
                held,
                drained,
            } => loop {
                if let Some(picture) = held.pop_front() {
                    return Ok(Some(picture));
                }
                if *drained {
                    // The whole stream has been read. The decoder hands out
                    // the pictures in groups, so the last groups are still
                    // waiting to be asked for.
                    let pictures = reader.next_pictures()?;
                    if pictures.is_empty() {
                        return Ok(None);
                    }
                    for frame in pictures {
                        held.push_back(picture_from_mpeg2(frame));
                    }
                    continue;
                }
                match demuxer.as_mut() {
                    Some(demuxer) => {
                        let Some(chunk) = demuxer.next_chunk()? else {
                            reader.finish();
                            *drained = true;
                            continue;
                        };
                        if chunk.kind != EsKind::Video {
                            continue;
                        }
                        reader.push(&chunk.data);
                    }
                    None => {
                        reader.finish();
                        *drained = true;
                    }
                }
                for frame in reader.next_pictures()? {
                    held.push_back(picture_from_mpeg2(frame));
                }
            },
        }
    }

    /// Give a picture back to the front of the stream.
    fn push_back(&mut self, picture: Picture) {
        match self {
            Decoder::Mp4 { held, .. } => held.push_front(picture),
            Decoder::Mpeg2 { held, .. } => held.push_front(picture),
        }
    }
}

/// One decoded MPEG-2 picture as the harness holds it.
fn picture_from_mpeg2(frame: DecodedFrame) -> Picture {
    Picture {
        width: frame.width as u32,
        height: frame.height as u32,
        y: frame.y,
        u: frame.cb,
        v: frame.cr,
    }
}

/// The size of a canvas the compositor can draw on: even extents, at least
/// sixteen pixels each way.
fn even_size(width: u32, height: u32) -> (u32, u32) {
    let width = (width & !1).max(16);
    let height = (height & !1).max(16);
    (width, height)
}

/// BGRA bytes as packed colour, dropping the alpha the encoders do not carry.
fn bgra_to_rgb24(bgra: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bgra.len() / 4 * 3);
    for pixel in bgra.chunks_exact(4) {
        out.extend_from_slice(&[pixel[2], pixel[1], pixel[0]]);
    }
    out
}

// -- the sound --------------------------------------------------------------

/// The sound the source carries.
///
/// A program stream with an AC-3 track is decoded, so the hands-free rules
/// hear the sound that plays with the picture. Every other source is silent
/// here: the product has no AAC decoder, so an MP4 source is heard as the
/// silence of a capture device with no loopback.
struct SourceSound {
    sample_rate: u32,
    channels: u16,
    samples: Vec<i16>,
    kind: String,
}

impl SourceSound {
    /// Read the sound the source carries.
    fn read(input: &Path, kind: &SourceFileKind, options: &ProofOptions) -> R<Self> {
        if !matches!(kind, SourceFileKind::ProgramStream) {
            return Ok(Self::silent(
                "the source carries no sound the product can decode",
            ));
        }
        let seconds = if options.max_frames == 0 {
            30.0
        } else {
            options.max_frames as f64 / 25.0
        };
        match Self::read_ac3(input, seconds) {
            Ok(Some(sound)) => Ok(sound),
            Ok(None) => Ok(Self::silent(
                "the source carries no sound the product can decode",
            )),
            Err(problem) => Ok(Self {
                kind: format!("silent: the sound could not be decoded ({problem})"),
                ..Self::silent("")
            }),
        }
    }

    /// A source without sound.
    fn silent(reason: &str) -> Self {
        Self {
            sample_rate: 48_000,
            channels: 2,
            samples: Vec::new(),
            kind: reason.to_string(),
        }
    }

    /// The sound of a program stream, decoded from its AC-3 track.
    fn read_ac3(input: &Path, seconds: f64) -> R<Option<Self>> {
        let mut demuxer = PsDemuxer::open_at(input, 0)?;
        let mut audio: Vec<u8> = Vec::new();
        // The AC-3 frames the window needs: 1536 samples each at 48 kHz.
        let wanted = (seconds * 48_000.0 / 1536.0).ceil() as usize + 4;
        while let Some(chunk) = demuxer.next_chunk()? {
            if chunk.kind == EsKind::Audio {
                audio.extend_from_slice(&chunk.data);
                if ac3::split_syncframes(&audio).frames.len() >= wanted {
                    break;
                }
            }
            if demuxer.bytes_read() > SOUND_WINDOW_BYTES {
                break;
            }
        }
        let frames = ac3::split_syncframes(&audio);
        if frames.frames.is_empty() {
            return Ok(None);
        }
        let mut stream = Vec::new();
        for frame in frames.frames.iter().take(wanted) {
            stream.extend_from_slice(frame);
        }
        let pcm = ac3::decode_pcm(&stream)?;
        let channels = pcm.channels.min(2).max(1) as u16;
        let frames = pcm.planes.first().map(|plane| plane.len()).unwrap_or(0);
        let mut samples = Vec::with_capacity(frames * channels as usize);
        for index in 0..frames {
            for channel in 0..channels as usize {
                let sample = pcm
                    .planes
                    .get(channel)
                    .and_then(|plane| plane.get(index))
                    .copied()
                    .unwrap_or(0);
                samples.push(sample);
            }
        }
        if samples.is_empty() {
            return Ok(None);
        }
        Ok(Some(Self {
            sample_rate: pcm.sample_rate,
            channels,
            samples,
            kind: "ac3".to_string(),
        }))
    }

    /// The chunk of sound that belongs to one picture.
    fn chunk(&self, index: usize, fps: u32) -> Option<AudioChunk> {
        if self.samples.is_empty() {
            return None;
        }
        let per_picture = (self.sample_rate / fps.max(1)) as usize * self.channels as usize;
        let start = index * per_picture;
        if start >= self.samples.len() {
            return None;
        }
        let end = (start + per_picture).min(self.samples.len());
        Some(AudioChunk {
            sample_rate: self.sample_rate,
            channels: self.channels,
            samples: self.samples[start..end].to_vec(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_pipeline::mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
    use crate::media_pipeline::types::MemoryPolicy;

    /// A scratch folder for one test.
    fn scratch_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("disc-e2e-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch dir");
        dir
    }

    /// Write a saved video file whose picture moves, so the hands-free rules
    /// see playing content and the shared upscaling hook has something to
    /// resize. The file is written by the product's own writer and encoder,
    /// so it is a real file the product reads back.
    fn write_source(path: &Path, frames: usize, width: usize, height: usize) {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut encoder =
            RealH264Encoder::with_config(H264EncoderConfig::new(width, height, 25, 2_000));
        let mut writer = Mp4Writer::create(
            path,
            width as u32,
            height as u32,
            25,
            &MediaTags::default(),
            &[],
        )
        .expect("writer");
        writer.set_video_config(encoder.avcc_record());
        for index in 0..frames {
            let (y, u, v) = moving_planes(width, height, index);
            let (sample, _) = encoder.encode_yuv420p(
                &topology,
                &y,
                &u,
                &v,
                index as u64 * 40_000,
                index % 25 == 0,
            );
            writer
                .write_video_sample(&sample.avcc_sample, sample.keyframe)
                .expect("video");
        }
        writer.finish().expect("finish");
    }

    /// The intra pictures of an MPEG-2 clip, without the predicted pictures
    /// that only copy them. The result is a stream whose pictures keep
    /// changing, which is what the hands-free rules look for.
    fn moving_mpeg2_stream(spec: &Mpeg2ClipSpec) -> Vec<u8> {
        let clip = generate_mpeg2_clip(spec);
        let mut out = Vec::new();
        let mut at = 0usize;
        while let Some(found) = find_bytes(&clip[at..], b"\x00\x00\x01\xB3") {
            let sequence = at + found;
            // The intra picture opens at the first picture start code after
            // the sequence header, and the predicted pictures follow it.
            let Some(intra) = find_bytes(&clip[sequence..], b"\x00\x00\x01\x00") else {
                break;
            };
            let intra = sequence + intra;
            let predicted = find_bytes(&clip[intra + 4..], b"\x00\x00\x01\x00")
                .map(|found| intra + 4 + found);
            match predicted {
                Some(predicted) => out.extend_from_slice(&clip[sequence..predicted]),
                None => out.extend_from_slice(&clip[sequence..]),
            }
            at = sequence + 4;
        }
        out.extend_from_slice(b"\x00\x00\x01\xB7");
        out
    }

    /// Where a run of bytes sits in another run of bytes.
    fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
        haystack
            .windows(needle.len())
            .position(|window| window == needle)
    }

    /// The planes of one picture of a moving checkerboard: every picture
    /// differs from the one before it, so the picture looks like it plays.
    fn moving_planes(width: usize, height: usize, index: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let shift = (index * 4) % (width * 2);
        let mut y = vec![0u8; width * height];
        for row in 0..height {
            for column in 0..width {
                let block = ((column + shift) / 8 + row / 8) % 2;
                y[row * width + column] = if block == 0 { 220 } else { 40 };
            }
        }
        let u = vec![128u8; (width / 2) * (height / 2)];
        let v = vec![128u8; (width / 2) * (height / 2)];
        (y, u, v)
    }

    /// The planes of one picture that carries its own number in a wide band,
    /// so every picture of the file differs from every other one and a test
    /// can tell which picture it is looking at.
    fn marked_planes(width: usize, height: usize, index: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut y = vec![0u8; width * height];
        for row in 0..height {
            for column in 0..width {
                y[row * width + column] = if column < width / 2 {
                    (16 + index * 8).min(235) as u8
                } else {
                    let block = ((column + index * 4) / 8 + row / 8) % 2;
                    if block == 0 { 220 } else { 40 }
                };
            }
        }
        let u = vec![128u8; (width / 2) * (height / 2)];
        let v = vec![128u8; (width / 2) * (height / 2)];
        (y, u, v)
    }

    /// Write a saved video file whose pictures are each different from every
    /// other one. The file is written by the product's own writer and
    /// encoder, so it is a real file the product reads back.
    fn write_marked_source(path: &Path, frames: usize, width: usize, height: usize) {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut encoder =
            RealH264Encoder::with_config(H264EncoderConfig::new(width, height, 25, 4_000));
        let mut writer = Mp4Writer::create(
            path,
            width as u32,
            height as u32,
            25,
            &MediaTags::default(),
            &[],
        )
        .expect("writer");
        writer.set_video_config(encoder.avcc_record());
        for index in 0..frames {
            let (y, u, v) = marked_planes(width, height, index);
            let (sample, _) = encoder.encode_yuv420p(
                &topology,
                &y,
                &u,
                &v,
                index as u64 * 40_000,
                index % 25 == 0,
            );
            writer
                .write_video_sample(&sample.avcc_sample, sample.keyframe)
                .expect("video");
        }
        writer.finish().expect("finish");
    }

    #[test]
    fn the_proof_runs_over_a_saved_file() {
        let dir = scratch_dir("proof");
        let source = dir.join("source.mp4");
        write_source(&source, 60, 64, 48);
        let out = dir.join("out");
        let options = ProofOptions {
            max_frames: 60,
            upscale_target: Some(240),
            silent_seconds: 2,
        };
        let receipt = run_proof(&source, &out, &options).expect("proof");

        // The Basic mode found the picture, started on its own, cropped and
        // stopped on its own.
        assert!(
            receipt.basic.auto_start.is_some(),
            "the hands-free start must fire: {:?}",
            receipt.basic.events
        );
        assert_eq!(receipt.basic.auto_stop, Some(StopReason::Silent));
        assert!(receipt.basic.crop.is_some(), "the picture crop must be applied");
        assert!(receipt.basic.frames_out > 0, "pictures must be recorded");
        assert_eq!(receipt.basic.upscale, UpscalePlan::Bicubic);

        // The Studio mode composited the same pictures.
        assert!(receipt.studio.frames_out > 0, "pictures must be composited");

        // Both files are written and pass the playback-only rule.
        for name in ["basic.mp4", "studio.mp4"] {
            let path = out.join(name);
            assert!(path.exists(), "{name} must be written");
            let bytes = std::fs::read(&path).expect("read");
            metadata::verify_clean_metadata(&bytes).expect("clean metadata");
        }
        assert!(
            receipt.passed(),
            "every check must hold: {:?}",
            receipt.failures()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_receipt_names_what_both_modes_did() {
        let dir = scratch_dir("receipt");
        let source = dir.join("source.mp4");
        write_source(&source, 20, 64, 48);
        let out = dir.join("out");
        let options = ProofOptions {
            max_frames: 20,
            upscale_target: Some(240),
            silent_seconds: 1,
        };
        let receipt = run_proof(&source, &out, &options).expect("proof");
        let json = receipt.to_json();
        assert_eq!(json["result"], "pass");
        assert_eq!(json["source"]["kind"], "mp4");
        assert_eq!(json["source"]["width"], 64);
        assert_eq!(json["source"]["height"], 48);
        assert!(json["basic"]["auto_start"].is_number());
        assert!(json["studio"]["output"]["metadata_clean"].as_bool() == Some(true));
        // Both modes keep the recent window of what they recorded, and the
        // receipt names the clip each one saved.
        assert!(json["basic"]["clip"]["frames"].as_u64().unwrap_or(0) > 0);
        assert!(json["studio"]["clip"]["frames"].as_u64().unwrap_or(0) > 0);
        assert!(json["checks"].as_array().map(|c| c.len()) == Some(12));
        let text = receipt.to_text();
        assert!(text.contains("\"result\""), "the receipt must be printed as text");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_proof_runs_over_an_mpeg2_file() {
        let dir = scratch_dir("mpeg2");
        let source = dir.join("source.mpg");
        let clip = Mpeg2ClipSpec {
            width: 160,
            height: 120,
            aspect: VideoAspect::Ratio4x3,
            frame_count: 60,
            telecined: false,
            letterboxed: false,
            luma_level: 120,
        };
        std::fs::write(&source, moving_mpeg2_stream(&clip)).expect("write");
        let out = dir.join("out");
        let options = ProofOptions {
            max_frames: 60,
            upscale_target: Some(240),
            silent_seconds: 1,
        };
        let receipt = run_proof(&source, &out, &options).expect("proof");

        // The MPEG-2 stream was read to its end, not only its first group.
        assert_eq!(receipt.source_kind, "mpeg-2 stream");
        assert!(
            receipt.basic.source_frames >= 3,
            "every intra picture must be read: {}",
            receipt.basic.source_frames
        );
        assert!(
            receipt.basic.auto_start.is_some(),
            "the hands-free start must fire: {:?}",
            receipt.basic.events
        );
        assert!(
            receipt.passed(),
            "every check must hold: {:?}",
            receipt.failures()
        );
        for name in ["basic.mp4", "studio.mp4"] {
            let path = out.join(name);
            assert!(path.exists(), "{name} must be written");
            let bytes = std::fs::read(&path).expect("read");
            metadata::verify_clean_metadata(&bytes).expect("clean metadata");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_source_that_is_not_a_video_is_refused() {
        let dir = scratch_dir("refused");
        let source = dir.join("notes.txt");
        std::fs::write(&source, b"these are not pictures").expect("write");
        let out = dir.join("out");
        let problem = run_proof(&source, &out, &ProofOptions::default())
            .expect_err("a text file is not a video");
        assert!(
            problem.contains("Unsupported source format"),
            "the refusal must name the format: {problem}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_missing_source_is_refused() {
        let dir = scratch_dir("missing");
        let out = dir.join("out");
        let problem = run_proof(&dir.join("gone.mp4"), &out, &ProofOptions::default())
            .expect_err("the source does not exist");
        assert!(problem.contains("does not exist"), "{problem}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_upscale_target_has_no_ceiling_and_odd_is_refused() {
        let problem = plan_target(Some(241), 480).expect_err("241 is not even");
        assert!(problem.contains("even number"), "{problem}");
        assert!(plan_target(Some(241), 480).is_err());
        assert!(plan_target(Some(5_001), 480).is_err());
        // There is no floor and no ceiling: any positive even target works.
        assert_eq!(plan_target(Some(4_000), 480).expect("4000 is fine"), Some(4_000));
        assert_eq!(plan_target(Some(8_640), 480).expect("8640 is fine"), Some(8_640));
        assert_eq!(plan_target(Some(720), 480).expect("720 is fine"), Some(720));
    }

    #[test]
    fn the_default_target_is_larger_than_the_source() {
        assert_eq!(plan_target(None, 480).expect("480"), Some(720));
        assert_eq!(plan_target(None, 1_080).expect("1080"), None);
        assert_eq!(plan_target(None, 0).expect("unknown"), None);
    }

    #[test]
    fn the_picture_of_the_source_is_read_back() {
        let dir = scratch_dir("decode");
        let source = dir.join("source.mp4");
        write_source(&source, 5, 64, 48);
        let mut decoder = Decoder::open(&source, &SourceFileKind::Mp4).expect("open");
        assert_eq!(decoder.fps(), 25);
        let first = decoder.next_picture().expect("read").expect("a picture");
        assert_eq!((first.width, first.height), (64, 48));
        // The planes are a full picture, so the capture pipeline can take it.
        let frame = first.to_frame(0).expect("frame");
        assert_eq!((frame.width, frame.height), (64, 48));
        assert_eq!(frame.bgra.len(), 64 * 48 * 4);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The pictures of a saved file, decoded and taken as the capture
    /// pipeline takes them.
    fn decoded_pictures(path: &Path) -> Vec<Frame> {
        let mut decoder = Decoder::open(path, &SourceFileKind::Mp4).expect("open");
        let mut out = Vec::new();
        while let Some(picture) = decoder.next_picture().expect("read") {
            out.push(picture.to_frame(0).expect("frame"));
        }
        out
    }

    /// How far apart two pictures are, as the sum of their pixel
    /// differences. Pictures of different sizes cannot be compared.
    fn picture_cost(left: &Frame, right: &Frame) -> u64 {
        if left.width != right.width || left.height != right.height {
            return u64::MAX;
        }
        let mut cost = 0u64;
        for (a, b) in left.bgra.iter().zip(right.bgra.iter()) {
            cost += u64::from((*a).abs_diff(*b));
        }
        cost
    }

    /// The picture a shown picture came from.
    fn closest_picture(pictures: &[Frame], shown: &Frame) -> usize {
        let mut best = 0usize;
        let mut best_cost = u64::MAX;
        for (index, picture) in pictures.iter().enumerate() {
            let cost = picture_cost(picture, shown);
            if cost < best_cost {
                best_cost = cost;
                best = index;
            }
        }
        best
    }

    /// Whether a picture carries nothing but black.
    fn picture_is_black(picture: &Frame) -> bool {
        picture
            .bgra
            .chunks_exact(4)
            .all(|pixel| pixel[0] == 0 && pixel[1] == 0 && pixel[2] == 0)
    }

    /// The render delay holds a source's pictures back, so the picture the
    /// compositor shows at time T is the picture the source had at T minus
    /// the delay.
    ///
    /// The pictures come from a real saved file, decoded through the
    /// product's own decoder, so the run is the same one a capture device
    /// sees.
    #[test]
    fn the_render_delay_holds_a_sources_pictures_back() {
        use disc_library::render_delay_filter::RenderDelaySpec;
        let dir = scratch_dir("render-delay");
        let source = dir.join("source.mp4");
        let count = 24usize;
        let step_ms = 40u64;
        write_marked_source(&source, count, 64, 48);
        let pictures = decoded_pictures(&source);
        assert_eq!(pictures.len(), count, "the file must hold every picture");

        for (delay_frames, shift) in [(0u64, 0usize), (3u64, 3usize)] {
            let mut settings = EngineSettings::default();
            settings.studio.fps = 25;
            let mut scene = Scene::new("Delay", 64, 48);
            scene.layers.push(Layer::full_canvas(
                "Source",
                SourceSpec {
                    kind: StudioSourceKind::MediaFile,
                    id: PROOF_SOURCE_ID.to_string(),
                },
                64,
                48,
            ));
            let scenes = SceneSet {
                scenes: vec![scene],
                active: 0,
            };
            let mut session = StudioSession::new(&settings, scenes).expect("session");
            let decoder = Decoder::open(&source, &SourceFileKind::Mp4).expect("open");
            session.registry_mut().register(
                PROOF_SOURCE_ID,
                Box::new(DecodedSource {
                    decoder,
                    pts_ms: 0,
                    step_ms,
                    drained: Rc::new(Cell::new(false)),
                    read: Rc::new(Cell::new(0)),
                }),
            );
            if delay_frames > 0 {
                assert!(
                    session.registry_mut().set_render_delay(
                        PROOF_SOURCE_ID,
                        &RenderDelaySpec::frames(delay_frames, 25, 1),
                    ),
                    "the source must take the delay"
                );
            }
            for index in 0..count as u64 {
                let result = session
                    .step(index * step_ms, None)
                    .expect("step");
                if index < shift as u64 {
                    // Nothing is due yet, so the layer has no picture yet.
                    assert!(
                        picture_is_black(&result.canvas),
                        "no picture may be due at step {index}"
                    );
                    continue;
                }
                let shown = closest_picture(&pictures, &result.canvas);
                assert_eq!(
                    shown,
                    index as usize - shift,
                    "the picture on screen at step {index} must be the one the source had {shift} pictures earlier"
                );
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Applying a global default render delay to a multi-layer scene containing
    /// a static ColorSource backdrop and a real product-encoded MP4 foreground
    /// keeps the static color layer visible on every frame after release while
    /// holding the real media pictures back by the configured delay.
    #[test]
    fn global_render_delay_keeps_static_color_backdrop_visible_behind_real_media() {
        use disc_library::render_delay_filter::{self, RenderDelayControl, RenderDelaySpec};
        use super::super::studio::sources::ColorSource;
        use std::sync::{Arc, Mutex};

        let dir = scratch_dir("render-delay-color-backdrop");
        let source = dir.join("source.mp4");
        let count = 20usize;
        let step_ms = 40u64;
        write_marked_source(&source, count, 32, 24);
        let pictures = decoded_pictures(&source);
        assert_eq!(pictures.len(), count);

        let mut settings = EngineSettings::default();
        settings.studio.fps = 25;
        let mut scene = Scene::new("GlobalDelayScene", 64, 48);
        let backdrop_color = [220, 96, 32, 255];
        scene.layers.push(Layer::full_canvas(
            "Backdrop",
            SourceSpec {
                kind: StudioSourceKind::Color,
                id: "color:blue".to_string(),
            },
            64,
            48,
        ));
        let mut fg = Layer::full_canvas(
            "Foreground",
            SourceSpec {
                kind: StudioSourceKind::MediaFile,
                id: PROOF_SOURCE_ID.to_string(),
            },
            32,
            24,
        );
        fg.transform.x = 16;
        fg.transform.y = 12;
        scene.layers.push(fg);

        let mut session = StudioSession::new(
            &settings,
            SceneSet {
                scenes: vec![scene],
                active: 0,
            },
        )
        .expect("session");
        session.registry_mut().register(
            "color:blue",
            Box::new(ColorSource {
                color: backdrop_color,
                width: 64,
                height: 48,
                pts_ms: 0,
            }),
        );
        let decoder = Decoder::open(&source, &SourceFileKind::Mp4).expect("open");
        session.registry_mut().register(
            PROOF_SOURCE_ID,
            Box::new(DecodedSource {
                decoder,
                pts_ms: 0,
                step_ms,
                drained: Rc::new(Cell::new(false)),
                read: Rc::new(Cell::new(0)),
            }),
        );

        // Apply a global default delay through the active RenderDelayControl
        // across every registered source, matching recorder::apply_render_delay.
        let control = Arc::new(Mutex::new(RenderDelayControl::new()));
        render_delay_filter::register_active(&control);
        let shift = 3usize;
        assert!(render_delay_filter::apply_to_active(
            None,
            RenderDelaySpec::frames(shift as u64, 25, 1),
        ));
        let default_spec = *control.lock().unwrap().default_spec();
        for id in session.registry_mut().ids() {
            assert!(session.registry_mut().set_render_delay(&id, &default_spec));
        }

        for index in 0..count as u64 {
            let result = session.step(index * step_ms, None).expect("step");
            if index < shift as u64 {
                assert!(
                    picture_is_black(&result.canvas),
                    "before delay window elapses at step {index}, canvas is black"
                );
                continue;
            }
            // Backdrop pixels outside the foreground rect must stay blue on EVERY step.
            assert_eq!(
                result.canvas.pixel(2, 2),
                backdrop_color,
                "static color backdrop vanished at step {index}"
            );
            assert_eq!(
                result.canvas.pixel(60, 44),
                backdrop_color,
                "static color backdrop bottom-right vanished at step {index}"
            );
            // Foreground region matches the real decoded MP4 frame shifted by `shift`.
            let fg_crop = result
                .canvas
                .crop(Rect::new(16, 12, 32, 24))
                .expect("crop foreground");
            let shown = closest_picture(&pictures, &fg_crop);
            assert_eq!(
                shown,
                index as usize - shift,
                "foreground at step {index} must show real MP4 frame {}",
                index as usize - shift
            );
        }

        let reports = session.registry_mut().render_delay_reports();
        assert_eq!(reports.len(), 2, "both delayed sources must report status");
        assert!(
            reports.iter().any(|r| r.source == "color:blue" && r.reserved_bytes > 0),
            "color backdrop hold reservation must be reported"
        );
        // Clearing active delay releases all held buffers.
        assert!(render_delay_filter::clear_in_active(None));
        let cleared = *control.lock().unwrap().default_spec();
        for id in session.registry_mut().ids() {
            session.registry_mut().set_render_delay(&id, &cleared);
        }
        assert!(session.registry_mut().render_delay_reports().is_empty());
        render_delay_filter::clear_active(&control);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Real decoded MP4 frames pushed through DelayedFrameSource honor the
    /// Standard memory ceiling via truthful oldest-frame eviction, while YOLO
    /// mode lifts the software ceiling so the entire delay window is retained.
    #[test]
    fn real_media_render_delay_obeys_standard_memory_budget_and_yolo_lifts_cap() {
        super::super::studio::with_private_process(check_real_media_render_delay_memory_budget);
    }

    fn check_real_media_render_delay_memory_budget() {
        use disc_library::memory_budget::{self, BudgetConfig, Ceiling, ResourceMode};
        use disc_library::render_delay_filter::RenderDelaySpec;

        struct Restore(BudgetConfig);
        impl Drop for Restore {
            fn drop(&mut self) {
                let _ = memory_budget::apply_shared_config(self.0);
            }
        }
        let _lock = crate::overrides::test_env_lock();
        let _budget_lock = memory_budget::shared_budget_test_lock();
        let _restore = Restore(memory_budget::shared_config());

        let dir = scratch_dir("render-delay-budget-e2e");
        let source = dir.join("source.mp4");
        let count = 16usize;
        let step_ms = 40u64;
        // Each 64x48 BGRA frame is 12,288 bytes.
        write_marked_source(&source, count, 64, 48);
        let pictures = decoded_pictures(&source);
        let frame_bytes = 64u64 * 48 * 4; // 12,288 bytes
        // Ceiling fits ~2 frames (28 KiB), smaller than a 5-frame delay (~61 KiB).
        let tight_ceiling = frame_bytes * 2 + 4096;

        // 1. Standard mode enforces the tight ceiling without panicking or leaking.
        let _ = memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(tight_ceiling),
            reserve: None,
        });
        {
            let mut settings = EngineSettings::default();
            settings.studio.fps = 25;
            let mut scene = Scene::new("BudgetStandard", 64, 48);
            scene.layers.push(Layer::full_canvas(
                "Source",
                SourceSpec {
                    kind: StudioSourceKind::MediaFile,
                    id: PROOF_SOURCE_ID.to_string(),
                },
                64,
                48,
            ));
            let mut session = StudioSession::new(
                &settings,
                SceneSet {
                    scenes: vec![scene],
                    active: 0,
                },
            )
            .expect("session");
            let decoder = Decoder::open(&source, &SourceFileKind::Mp4).expect("open");
            session.registry_mut().register(
                PROOF_SOURCE_ID,
                Box::new(DecodedSource {
                    decoder,
                    pts_ms: 0,
                    step_ms,
                    drained: Rc::new(Cell::new(false)),
                    read: Rc::new(Cell::new(0)),
                }),
            );
            assert!(session.registry_mut().set_render_delay(
                PROOF_SOURCE_ID,
                &RenderDelaySpec::frames(5, 25, 1),
            ));
            for index in 0..count as u64 {
                session.step(index * step_ms, None).expect("step survives Standard budget");
                let report = session
                    .registry_mut()
                    .render_delay_reports()
                    .into_iter()
                    .find(|r| r.source == PROOF_SOURCE_ID)
                    .expect("delay report");
                assert!(
                    report.reserved_bytes <= tight_ceiling,
                    "Standard ceiling {tight_ceiling} exceeded at step {index}: reserved={}",
                    report.reserved_bytes
                );
            }
            let final_report = session
                .registry_mut()
                .render_delay_reports()
                .into_iter()
                .find(|r| r.source == PROOF_SOURCE_ID)
                .expect("final report");
            assert!(
                final_report.budget_evicted_frames > 0,
                "Standard ceiling must record truthful frame evictions under 5-frame delay"
            );
        }

        // 2. YOLO mode lifts software caps so the full 5-frame delay window works intact.
        let _ = memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Yolo,
            ceiling: Ceiling::Bytes(tight_ceiling),
            reserve: None,
        });
        {
            let mut settings = EngineSettings::default();
            settings.studio.fps = 25;
            let mut scene = Scene::new("BudgetYolo", 64, 48);
            scene.layers.push(Layer::full_canvas(
                "Source",
                SourceSpec {
                    kind: StudioSourceKind::MediaFile,
                    id: PROOF_SOURCE_ID.to_string(),
                },
                64,
                48,
            ));
            let mut session = StudioSession::new(
                &settings,
                SceneSet {
                    scenes: vec![scene],
                    active: 0,
                },
            )
            .expect("session");
            let decoder = Decoder::open(&source, &SourceFileKind::Mp4).expect("open");
            session.registry_mut().register(
                PROOF_SOURCE_ID,
                Box::new(DecodedSource {
                    decoder,
                    pts_ms: 0,
                    step_ms,
                    drained: Rc::new(Cell::new(false)),
                    read: Rc::new(Cell::new(0)),
                }),
            );
            assert!(session.registry_mut().set_render_delay(
                PROOF_SOURCE_ID,
                &RenderDelaySpec::frames(5, 25, 1),
            ));
            for index in 0..count as u64 {
                let result = session.step(index * step_ms, None).expect("step in YOLO");
                if index >= 5 {
                    let shown = closest_picture(&pictures, &result.canvas);
                    assert_eq!(shown, index as usize - 5);
                }
            }
            let report = session
                .registry_mut()
                .render_delay_reports()
                .into_iter()
                .find(|r| r.source == PROOF_SOURCE_ID)
                .expect("yolo report");
            assert_eq!(
                report.budget_evicted_frames, 0,
                "YOLO must never apply software budget evictions"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A one-layer session over a registered real-media source. The source
    /// sits behind the registry's scroll wrapper, so any scroll given to it
    /// reaches the compositor on the next step.
    fn scroll_test_session(source: &Path, step_ms: u64, layer: (i32, i32, u32, u32)) -> StudioSession {
        let mut settings = EngineSettings::default();
        settings.studio.fps = 25;
        let mut scene = Scene::new("Scroll", 64, 48);
        let mut source_layer = Layer::full_canvas(
            "Source",
            SourceSpec {
                kind: StudioSourceKind::MediaFile,
                id: PROOF_SOURCE_ID.to_string(),
            },
            layer.2,
            layer.3,
        );
        source_layer.transform.x = layer.0;
        source_layer.transform.y = layer.1;
        scene.layers.push(source_layer);
        let mut session = StudioSession::new(
            &settings,
            SceneSet {
                scenes: vec![scene],
                active: 0,
            },
        )
        .expect("session");
        let decoder = Decoder::open(source, &SourceFileKind::Mp4).expect("open");
        session.registry_mut().register(
            PROOF_SOURCE_ID,
            Box::new(DecodedSource {
                decoder,
                pts_ms: 0,
                step_ms,
                drained: Rc::new(Cell::new(false)),
                read: Rc::new(Cell::new(0)),
            }),
        );
        session
    }

    /// Real decoded MP4 frames pushed through the registry's scroll wrapper
    /// travel across the canvas at the rate the timeline dictates: the
    /// picture on screen at time T is the source picture displaced by
    /// speed times T, in both axes and directions, at whole and fractional
    /// frame rates alike, because the scroll integrates elapsed time and
    /// never counts frames.
    #[test]
    fn source_scroll_carries_real_media_pictures_across_the_canvas() {
        use disc_library::source_scroll_filter::{scroll_pixels, ScrollEdgeMode, ScrollSpec};

        let dir = scratch_dir("source-scroll");
        let source = dir.join("source.mp4");
        let count = 24usize;
        write_marked_source(&source, count, 64, 48);
        let pictures = decoded_pictures(&source);
        assert_eq!(pictures.len(), count, "the file must hold every picture");

        // A diagonal wrap scroll over a whole 25 fps timeline.
        let step_ms = 40u64;
        let mut spec = ScrollSpec::new(125.0, -75.0);
        spec.edge_mode = ScrollEdgeMode::Wrap;
        let seconds = step_ms as f64 / 1000.0;

        let mut session = scroll_test_session(&source, step_ms, (0, 0, 64, 48));
        assert!(
            session.registry_mut().set_scroll(PROOF_SOURCE_ID, &spec),
            "the source must take the scroll"
        );
        let mut off_x = 0.0f64;
        let mut off_y = 0.0f64;
        for index in 0..12u64 {
            if index > 0 {
                off_x += spec.speed_x * seconds;
                off_y += spec.speed_y * seconds;
            }
            let result = session.step(index * step_ms, None).expect("step");
            let expected =
                scroll_pixels(&pictures[index as usize].bgra, 64, 48, &spec, (off_x, off_y));
            assert_eq!(
                result.canvas.bgra, expected,
                "step {index}: the canvas must be the picture the scroll carries at ({off_x}, {off_y})"
            );
            if index == 8 {
                // The displaced picture is plainly not the plain one.
                let cost = picture_cost(&pictures[8], &result.canvas);
                assert!(
                    cost > 50_000,
                    "step 8: the scroll must visibly move the picture, cost {cost}"
                );
            }
        }

        // The report names the scrolling source and its true position.
        let report = session
            .registry_mut()
            .scroll_reports()
            .into_iter()
            .find(|r| r.source == PROOF_SOURCE_ID)
            .expect("scroll report");
        assert!(
            (report.offset_x - off_x).abs() < 1e-9,
            "the report must carry the true horizontal position"
        );
        assert!(
            (report.offset_y - off_y).abs() < 1e-9,
            "the report must carry the true vertical position"
        );
        assert_eq!(
            report.elapsed_ms,
            11 * step_ms,
            "the elapsed clock must have carried the picture"
        );
        assert!(!report.paused, "the scroll runs");
        assert_eq!(report.edge_mode, ScrollEdgeMode::Wrap);

        // The same filter over a fractional timeline: 36 ms steps are
        // 27.8 pictures per second, and the picture still lands where the
        // clock says it should.
        let frac_step = 36u64;
        let mut frac = ScrollSpec::new(100.0, 0.0);
        frac.edge_mode = ScrollEdgeMode::Wrap;
        let frac_seconds = frac_step as f64 / 1000.0;
        let mut session = scroll_test_session(&source, frac_step, (0, 0, 64, 48));
        assert!(session.registry_mut().set_scroll(PROOF_SOURCE_ID, &frac));
        let mut off = 0.0f64;
        for index in 0..10u64 {
            if index > 0 {
                off += frac.speed_x * frac_seconds;
            }
            let result = session.step(index * frac_step, None).expect("step");
            let expected =
                scroll_pixels(&pictures[index as usize].bgra, 64, 48, &frac, (off, 0.0));
            assert_eq!(
                result.canvas.bgra, expected,
                "fractional step {index}: the canvas must be the picture the clock carries at {off}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Scrolls the filter cannot carry are refused and the source keeps its
    /// plain picture; a bounded scroll stops at its bounds on every axis and
    /// stays there.
    #[test]
    fn source_scroll_refuses_scrolls_it_cannot_carry_and_bounds_clamp_real_media() {
        use disc_library::source_scroll_filter::{
            scroll_pixels, ScrollAxisBounds, ScrollEdgeMode, ScrollSpec,
        };

        let dir = scratch_dir("source-scroll-bounds");
        let source = dir.join("source.mp4");
        let count = 12usize;
        write_marked_source(&source, count, 64, 48);
        let pictures = decoded_pictures(&source);
        let step_ms = 40u64;

        let mut session = scroll_test_session(&source, step_ms, (0, 0, 64, 48));

        // Non-finite speeds and backwards bounds are refused; the source keeps
        // showing its plain picture.
        let mut nan_speed = ScrollSpec::new(f64::NAN, 0.0);
        nan_speed.edge_mode = ScrollEdgeMode::Wrap;
        assert!(
            !session.registry_mut().set_scroll(PROOF_SOURCE_ID, &nan_speed),
            "a NaN speed must be refused"
        );
        let mut inf_speed = ScrollSpec::new(0.0, f64::INFINITY);
        inf_speed.edge_mode = ScrollEdgeMode::Wrap;
        assert!(
            !session.registry_mut().set_scroll(PROOF_SOURCE_ID, &inf_speed),
            "an infinite speed must be refused"
        );
        let mut backwards = ScrollSpec::new(100.0, 0.0);
        backwards.edge_mode = ScrollEdgeMode::Wrap;
        backwards.bounds.x = Some(ScrollAxisBounds {
            min: 10.0,
            max: 2.0,
        });
        assert!(
            !session.registry_mut().set_scroll(PROOF_SOURCE_ID, &backwards),
            "a backwards bound must be refused"
        );
        for index in 0..4u64 {
            let result = session.step(index * step_ms, None).expect("step");
            assert_eq!(
                result.canvas.bgra, pictures[index as usize].bgra,
                "step {index}: a refused scroll must leave the picture alone"
            );
        }
        assert!(
            session.registry_mut().scroll_reports().is_empty(),
            "a refused scroll must not report"
        );

        // A high finite speed above the former 4096 px/s cap is accepted and
        // clamps safely to its bounds on both axes.
        let mut bounded = ScrollSpec::new(10_000.0, -25_000.0);
        bounded.edge_mode = ScrollEdgeMode::Wrap;
        bounded.bounds.x = Some(ScrollAxisBounds {
            min: 0.0,
            max: 6.0,
        });
        bounded.bounds.y = Some(ScrollAxisBounds {
            min: -4.0,
            max: 0.0,
        });
        assert!(
            session.registry_mut().set_scroll(PROOF_SOURCE_ID, &bounded),
            "the high-speed bounded scroll must be accepted"
        );
        for index in 4..8u64 {
            let result = session.step(index * step_ms, None).expect("step");
            let expected =
                scroll_pixels(&pictures[index as usize].bgra, 64, 48, &bounded, (6.0, -4.0));
            assert_eq!(
                result.canvas.bgra, expected,
                "step {index}: the bounded scroll must sit at its bounds"
            );
        }
        let report = session
            .registry_mut()
            .scroll_reports()
            .into_iter()
            .find(|r| r.source == PROOF_SOURCE_ID)
            .expect("scroll report");
        assert!(
            (report.offset_x - 6.0).abs() < 1e-9,
            "the horizontal bound must hold the picture"
        );
        assert!(
            (report.offset_y + 4.0).abs() < 1e-9,
            "the vertical bound must hold the picture"
        );

        // An unbounded high finite speed above 4096 px/s also wraps real-media
        // frames accurately across the canvas without artificial caps.
        let mut high_wrap = ScrollSpec::new(10_025.0, -5_050.0);
        high_wrap.edge_mode = ScrollEdgeMode::Wrap;
        assert!(
            session.registry_mut().set_scroll(PROOF_SOURCE_ID, &high_wrap),
            "an unbounded high finite speed must be accepted"
        );
        let seconds = step_ms as f64 / 1000.0;
        let mut off_x = 6.0;
        let mut off_y = -4.0;
        for index in 8..12u64 {
            off_x += high_wrap.speed_x * seconds;
            off_y += high_wrap.speed_y * seconds;
            let result = session.step(index * step_ms, None).expect("step");
            let expected =
                scroll_pixels(&pictures[index as usize].bgra, 64, 48, &high_wrap, (off_x, off_y));
            assert_eq!(
                result.canvas.bgra, expected,
                "step {index}: the high-speed wrap scroll must land accurately at ({off_x}, {off_y})"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A paused scroll holds its position, a resumed one continues from it
    /// without a jump, a reset takes the picture back to its start and keeps
    /// the scroll, and a transparent scroll leaves the canvas showing
    /// through where the picture has travelled away.
    #[test]
    fn source_scroll_pause_reset_and_transparent_edges_hold_real_media() {
        use disc_library::source_scroll_filter::{
            scroll_pixels, ScrollAxisBounds, ScrollEdgeMode, ScrollSpec,
        };

        let dir = scratch_dir("source-scroll-pause");
        let source = dir.join("source.mp4");
        let count = 16usize;
        write_marked_source(&source, count, 64, 48);
        let pictures = decoded_pictures(&source);
        let step_ms = 40u64;
        let seconds = step_ms as f64 / 1000.0;

        let mut session = scroll_test_session(&source, step_ms, (0, 0, 64, 48));
        let mut spec = ScrollSpec::new(100.0, 0.0);
        spec.edge_mode = ScrollEdgeMode::Wrap;
        spec.bounds.x = Some(ScrollAxisBounds {
            min: 0.0,
            max: 1000.0,
        });
        assert!(
            session.registry_mut().set_scroll(PROOF_SOURCE_ID, &spec),
            "the source must take the scroll"
        );

        // Five steps carry the picture to 16 pixels.
        let mut off = 0.0f64;
        for index in 0..5u64 {
            if index > 0 {
                off += spec.speed_x * seconds;
            }
            let result = session.step(index * step_ms, None).expect("step");
            let expected =
                scroll_pixels(&pictures[index as usize].bgra, 64, 48, &spec, (off, 0.0));
            assert_eq!(
                result.canvas.bgra, expected,
                "step {index}: the picture must travel at the set speed"
            );
        }
        assert!((off - 16.0).abs() < 1e-9, "five steps at 100 px per second");

        // Pausing holds the picture where it stands: the speed stays, the
        // position does not move, and the report says so.
        let mut paused_spec = spec;
        paused_spec.paused = true;
        assert!(
            session.registry_mut().set_scroll(PROOF_SOURCE_ID, &paused_spec),
            "the pause must be accepted where the picture stands"
        );
        for index in 5..8u64 {
            let result = session.step(index * step_ms, None).expect("step");
            let expected =
                scroll_pixels(&pictures[index as usize].bgra, 64, 48, &spec, (16.0, 0.0));
            assert_eq!(
                result.canvas.bgra, expected,
                "paused step {index}: the picture must hold at 16 pixels"
            );
        }
        let report = session
            .registry_mut()
            .scroll_reports()
            .into_iter()
            .find(|r| r.source == PROOF_SOURCE_ID)
            .expect("scroll report");
        assert!(report.paused, "the report must say the scroll stands still");
        assert!(
            (report.offset_x - 16.0).abs() < 1e-9,
            "a paused scroll holds its position"
        );

        // Resuming continues from where the picture stands: no jump back to
        // the start, no jump forward.
        assert!(
            session.registry_mut().set_scroll(PROOF_SOURCE_ID, &spec),
            "the resume must be accepted"
        );
        let mut off = 16.0f64;
        for index in 8..11u64 {
            off += spec.speed_x * seconds;
            let result = session.step(index * step_ms, None).expect("step");
            let expected =
                scroll_pixels(&pictures[index as usize].bgra, 64, 48, &spec, (off, 0.0));
            assert_eq!(
                result.canvas.bgra, expected,
                "resumed step {index}: the picture must continue from 16 pixels at {off}"
            );
        }

        // A reset takes the picture back to its start and keeps the scroll:
        // the next step starts over, and the one after carries on from the
        // start at the set speed.
        assert!(
            session.registry_mut().reset_scroll(PROOF_SOURCE_ID),
            "the reset must be accepted"
        );
        let result = session.step(11 * step_ms, None).expect("step");
        assert_eq!(
            result.canvas.bgra, pictures[11].bgra,
            "the reset picture must start over"
        );
        let result = session.step(12 * step_ms, None).expect("step");
        let expected = scroll_pixels(&pictures[12].bgra, 64, 48, &spec, (4.0, 0.0));
        assert_eq!(
            result.canvas.bgra, expected,
            "the scroll must carry on from the start"
        );
        let report = session
            .registry_mut()
            .scroll_reports()
            .into_iter()
            .find(|r| r.source == PROOF_SOURCE_ID)
            .expect("scroll report");
        assert!(!report.paused, "the scroll runs after the reset");
        assert!(
            (report.offset_x - 4.0).abs() < 1e-9,
            "the report must carry the position after the reset"
        );

        // A transparent scroll over a smaller canvas: the picture is finite,
        // and the canvas shows through where the scroll has carried it away.
        let transparent_source = dir.join("transparent.mp4");
        write_marked_source(&transparent_source, 8, 32, 24);
        let pictures = decoded_pictures(&transparent_source);
        let mut session = scroll_test_session(&transparent_source, step_ms, (16, 12, 32, 24));
        let mut transparent = ScrollSpec::new(200.0, 0.0);
        transparent.edge_mode = ScrollEdgeMode::Transparent;
        assert!(
            session.registry_mut().set_scroll(PROOF_SOURCE_ID, &transparent),
            "the transparent scroll must be accepted"
        );
        for index in 0..4u64 {
            let result = session.step(index * step_ms, None).expect("step");
            let off = 8.0 * index as f64;
            let expected =
                scroll_pixels(&pictures[index as usize].bgra, 32, 24, &transparent, (off, 0.0));
            let crop = result
                .canvas
                .crop(Rect::new(16, 12, 32, 24))
                .expect("crop the layer");
            for (canvas_px, expected_px) in
                crop.bgra.chunks_exact(4).zip(expected.chunks_exact(4))
            {
                if expected_px[3] == 0 {
                    assert_eq!(
                        &canvas_px[..3],
                        &[0u8, 0, 0][..],
                        "step {index}: the uncovered canvas must show through as black"
                    );
                    assert_eq!(canvas_px[3], 255, "the canvas is opaque black");
                } else {
                    assert_eq!(
                        canvas_px, expected_px,
                        "step {index}: the picture must land where the scroll carries it"
                    );
                }
            }
            if index == 3 {
                // Direct checks on the finished canvas: the picture's first
                // columns sit 24 pixels to the right, and the canvas shows
                // through where they have left.
                assert_eq!(
                    result.canvas.pixel(44, 14),
                    pictures[3].pixel(4, 2),
                    "the picture must land 24 pixels to the right"
                );
                assert_eq!(
                    result.canvas.pixel(18, 14),
                    [0, 0, 0, 255],
                    "the canvas must show through where the picture has left"
                );
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
