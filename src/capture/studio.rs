//! The Studio mode: scenes, sources, effects, encoding and outputs wired
//! into one testable pipeline.
//!
//! [`StudioSession`] owns the scene collection, the source registry, the
//! packet scheduler and the output sinks. Its `step` method is pure and
//! injectable - given a presentation timestamp and an optional audio chunk it
//! renders the active scene through every registered source, applies the
//! camera and microphone effects, runs the shared upscaling hook and
//! schedules the resulting packets to every sink - so the whole studio story
//! is testable against mock frames without a camera, a capture card or a
//! display.
//!
//! The module tree underneath is the white-room rebuild:
//!
//! - `sources`    what a layer can read: screen, window, a game window,
//!                camera, microphone, media, SDI or colour - plus the mock
//!                and registry seams;
//! - `filters`    chroma key, colour correction and fit/fill geometry;
//! - `scene`      scenes, layers and their persisted collection;
//! - `compositor` the bottom-to-top layer renderer;
//! - `encoder`    codec configuration and the packet schedule;
//! - `stream`     RTMP, RTMPS and SRT output connections;
//! - `sdi`        timecode and key/fill for the SDI devices the drivers report;
//! - `effects`    hardware-agnostic camera and microphone effects;
//! - `recorder`   the recording host that drives a session against real
//!                hardware: the display grab, the audio loopback, the
//!                recording file and the streaming connection.

#[path = "studio/browser_engine.rs"]
pub mod browser_engine;
#[path = "studio/sources.rs"]
pub mod sources;
#[path = "studio/scene_sources.rs"]
pub mod scene_sources;
#[path = "studio/filters.rs"]
pub mod filters;
#[path = "studio/scene.rs"]
pub mod scene;
pub type PreparedTransition = std::sync::Arc<disc_library::scene_transitions::Transition>;
#[path = "studio/compositor.rs"]
pub mod compositor;
#[path = "studio/encoder.rs"]
pub mod encoder;
#[path = "studio/stream.rs"]
pub mod stream;
#[path = "studio/webrtc.rs"]
pub mod webrtc;
#[path = "studio/whep.rs"]
pub mod whep;
#[path = "studio/whip.rs"]
pub mod whip;
#[path = "studio/sdi.rs"]
pub mod sdi;
#[path = "studio/effects.rs"]
pub mod effects;
#[path = "studio/recorder.rs"]
pub mod recorder;

// Packet sinks encode synchronously on the studio worker. Attribute the
// conversion time inside nested output wrappers to the current video step.
thread_local! {
    static VIDEO_ENCODE_TIME: std::cell::Cell<std::time::Duration> =
        const { std::cell::Cell::new(std::time::Duration::ZERO) };
}

fn add_video_encode_time(duration: std::time::Duration) {
    VIDEO_ENCODE_TIME.with(|elapsed| elapsed.set(elapsed.get() + duration));
}
#[path = "studio/program_camera.rs"]
pub mod program_camera;
#[path = "studio/guidance.rs"]
pub mod guidance;
#[cfg(windows)]
#[path = "studio/deck.rs"]
pub(crate) mod deck;

use super::ai;
use super::analysis::AudioChunk;
use super::basic::{FrameRing, RING_WAIT};
use super::config::EngineSettings;
use super::frame::{Frame, R};
use super::upscale;
use crate::hw_encoder_tuning::CodecAdjustment;
use crate::sr_engine::SrModel;
use std::collections::HashMap;

use compositor::render_scene;
use encoder::{audio_packet_bytes, EncoderConfig, EncoderProfile, Packet, Packetizer, PacketKind, PacketSink};
use effects::{apply_camera_effects, apply_mic_effects, CameraEffects, MicEffects};
use scene::{SceneSet, SourceSpec};
use sdi::{SdiSurface, Timecode};
use sources::{ColorSource, SourceKind, SourceRegistry};

/// The key frame cadence of a session: two seconds, the distance a decoder
/// should ever be from a resynchronisation point.
const KEY_INTERVAL_SECONDS: u32 = 2;

/// How many times in a row a source may fail before the session reports the
/// loss. A source that fails once may have been busy; one that keeps failing
/// across every attempt has lost its device.
const SOURCE_LOST_ATTEMPTS: u32 = 5;

/// What one session step produced: the composited canvas, the video packet
/// kind it scheduled and how many packets reached the sinks.
pub struct StudioStepResult {
    policy: std::sync::Arc<crate::private_data_redaction::Policy>,
    pub canvas: Frame,
    pub video_kind: PacketKind,
    pub audio_scheduled: bool,
    pub packets_sent: usize,
    /// Milliseconds the picture pipeline (scene render, transitions,
    /// filters, scaling and the overlay composite) took for this step.
    pub render_ms: f64,
    /// Milliseconds the codec conversion of the picture took for this step.
    pub encoder_ms: f64,
    /// Milliseconds the sink packet writes took for this step.
    pub write_ms: f64,
}

/// Active program transition blending an outgoing scene into the active scene.
#[derive(Clone, Debug)]
pub struct ActiveTransition {
    pub from_scene: usize,
    pub effect: PreparedTransition,
    pub start_pts_ms: u64,
    /// Stable source-id -> mixer track ID mapping across the union of current
    /// and outgoing-only scene sources for the duration of this transition.
    pub source_tracks: std::collections::BTreeMap<String, u64>,
    /// Next unused mixer track ID for any source that appears mid-transition.
    pub next_track_id: u64,
}

impl ActiveTransition {
    /// Return the stable mixer track ID for `source_id`, allocating the next
    /// unused track ID if the source was not present when the transition began.
    pub fn track_id_for(&mut self, source_id: &str) -> u64 {
        if let Some(&track_id) = self.source_tracks.get(source_id) {
            return track_id;
        }
        let assigned = self.next_track_id;
        self.next_track_id += 1;
        self.source_tracks.insert(source_id.to_owned(), assigned);
        assigned
    }
}

/// Real frame-level video restoration, analog TBC/deinterlace, and canvas scaling
/// configured from `studio.json` (`vhs.*` and `video.*`).
#[derive(Clone, Debug)]
pub struct StudioVideoProcessing {
    pub deinterlace_mode: String,
    pub tbc_enabled: bool,
    pub tbc_line_lock: String,
    pub dropout_concealment: bool,
    pub chroma_shift_x: i32,
    pub chroma_shift_y: i32,
    pub restore_preset: String,
    pub filter_preset: String,
    pub overlay_lower_third: String,
    pub output_size: Option<(u32, u32)>,
    pub scaling_mode: String,
    pub downscale_filter: String,
}

impl Default for StudioVideoProcessing {
    fn default() -> Self {
        Self {
            deinterlace_mode: "auto".into(),
            tbc_enabled: false,
            tbc_line_lock: "standard".into(),
            dropout_concealment: true,
            chroma_shift_x: 0,
            chroma_shift_y: 0,
            restore_preset: "none".into(),
            filter_preset: "none".into(),
            overlay_lower_third: String::new(),
            output_size: None,
            scaling_mode: "stretch".into(),
            downscale_filter: "lanczos".into(),
        }
    }
}

/// Complete planned output scaling geometry distinguishing aspect-preserving
/// `fit`, aspect-preserving cover + center-crop `fill`, `upscale`, `source`,
/// and non-uniform `stretch`.
///
/// Encoded frame extents are aligned to multiples of 2 (YUV 4:2:0 2x2 chroma
/// subsampling) and bounded below by 16 pixels (one 16x16 luma macroblock per
/// ITU-T H.264 clause 6.2 / 7.4.2.1.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannedScaleGeometry {
    /// Final encoded frame width (even, >= 16 per ITU-T H.264 clause 6.2 macroblock size).
    pub output_width: u32,
    /// Final encoded frame height (even, >= 16 per ITU-T H.264 clause 6.2 macroblock size).
    pub output_height: u32,
    /// Intermediate aspect-preserving resize width before center-cropping (`fill`),
    /// equal to `output_width` for non-cropping modes.
    pub scaled_width: u32,
    /// Intermediate aspect-preserving resize height before center-cropping (`fill`),
    /// equal to `output_height` for non-cropping modes.
    pub scaled_height: u32,
    /// Horizontal center-crop offset inside `(scaled_width, scaled_height)`.
    pub crop_x: u32,
    /// Vertical center-crop offset inside `(scaled_width, scaled_height)`.
    pub crop_y: u32,
    /// True when the planned transform preserves source aspect ratio.
    pub preserves_aspect_ratio: bool,
}

/// Plan complete output scaling and optional center-crop geometry for
/// `(src_w, src_h)` targeting `(target_w, target_h)` under `scaling_mode`.
///
/// Output extents enforce even alignment (YUV 4:2:0 2x2 chroma blocks) and a
/// 16-pixel minimum (one 16x16 luma macroblock per ITU-T H.264 clause 6.2 /
/// 7.4.2.1.1).
pub fn plan_scale_geometry(
    src_w: u32,
    src_h: u32,
    target_w: u32,
    target_h: u32,
    scaling_mode: &str,
) -> PlannedScaleGeometry {
    // ITU-T H.264 clause 6.2 / 7.4.2.1.1: 16x16 luma macroblock minimum and
    // even alignment for 4:2:0 chroma subsampling.
    let even = |v: u32| (v.max(16) / 2) * 2;
    let mode = scaling_mode.trim().to_ascii_lowercase();
    if mode == "source" || target_w == 0 || target_h == 0 {
        let (w, h) = (even(src_w), even(src_h));
        return PlannedScaleGeometry {
            output_width: w,
            output_height: h,
            scaled_width: w,
            scaled_height: h,
            crop_x: 0,
            crop_y: 0,
            preserves_aspect_ratio: true,
        };
    }
    match mode.as_str() {
        "fit" => {
            let sx = f64::from(target_w) / f64::from(src_w.max(1));
            let sy = f64::from(target_h) / f64::from(src_h.max(1));
            let scale = sx.min(sy);
            // ITU-T H.264 clause 6.2 / 7.4.2.1.1: >= 16 px macroblock, even alignment.
            let w = (((f64::from(src_w) * scale) * 0.5).round() as u32 * 2).max(16);
            let h = (((f64::from(src_h) * scale) * 0.5).round() as u32 * 2).max(16);
            PlannedScaleGeometry {
                output_width: w,
                output_height: h,
                scaled_width: w,
                scaled_height: h,
                crop_x: 0,
                crop_y: 0,
                preserves_aspect_ratio: true,
            }
        }
        "fill" => {
            let dst_w = even(target_w);
            let dst_h = even(target_h);
            let sx = f64::from(dst_w) / f64::from(src_w.max(1));
            let sy = f64::from(dst_h) / f64::from(src_h.max(1));
            let (scaled_w, scaled_h) = if sx >= sy {
                let ch = ((f64::from(src_h) * sx).round() as u32).max(dst_h);
                (dst_w, ch)
            } else {
                let cw = ((f64::from(src_w) * sy).round() as u32).max(dst_w);
                (cw, dst_h)
            };
            PlannedScaleGeometry {
                output_width: dst_w,
                output_height: dst_h,
                scaled_width: scaled_w,
                scaled_height: scaled_h,
                crop_x: (scaled_w.saturating_sub(dst_w)) / 2,
                crop_y: (scaled_h.saturating_sub(dst_h)) / 2,
                preserves_aspect_ratio: true,
            }
        }
        "upscale" => {
            if src_h >= target_h && src_w >= target_w {
                let (w, h) = (even(src_w), even(src_h));
                PlannedScaleGeometry {
                    output_width: w,
                    output_height: h,
                    scaled_width: w,
                    scaled_height: h,
                    crop_x: 0,
                    crop_y: 0,
                    preserves_aspect_ratio: true,
                }
            } else {
                let (w, h) = (even(target_w), even(target_h));
                PlannedScaleGeometry {
                    output_width: w,
                    output_height: h,
                    scaled_width: w,
                    scaled_height: h,
                    crop_x: 0,
                    crop_y: 0,
                    preserves_aspect_ratio: u64::from(w) * u64::from(src_h)
                        == u64::from(h) * u64::from(src_w),
                }
            }
        }
        // "stretch" and any unrecognized mode
        _ => {
            let (w, h) = (even(target_w), even(target_h));
            PlannedScaleGeometry {
                output_width: w,
                output_height: h,
                scaled_width: w,
                scaled_height: h,
                crop_x: 0,
                crop_y: 0,
                preserves_aspect_ratio: u64::from(w) * u64::from(src_h)
                    == u64::from(h) * u64::from(src_w),
            }
        }
    }
}

impl StudioVideoProcessing {
    pub fn planned_scale_geometry(&self, src_w: u32, src_h: u32) -> Option<PlannedScaleGeometry> {
        let (target_w, target_h) = self.output_size?;
        Some(plan_scale_geometry(
            src_w,
            src_h,
            target_w,
            target_h,
            &self.scaling_mode,
        ))
    }

    pub fn planned_output_size(&self, src_w: u32, src_h: u32) -> Option<(u32, u32)> {
        self.planned_scale_geometry(src_w, src_h)
            .map(|plan| (plan.output_width, plan.output_height))
    }

    pub fn from_registry(reg: &disc_library::settings_registry::SettingsRegistry) -> Self {
        use disc_library::settings_registry::Origin;
        let is_explicit = |k: &str| -> bool {
            reg.get_with_origin(k).is_ok_and(|(_, o)| {
                matches!(o, Origin::UserOverride | Origin::Profile | Origin::CliOrServeSession)
            })
        };
        let output_size = if is_explicit("video.output_width") || is_explicit("video.output_height") {
            let ow = reg.get_int("video.output_width").unwrap_or(0);
            let oh = reg.get_int("video.output_height").unwrap_or(0);
            if ow >= 16 && oh >= 16 && ow % 2 == 0 && oh % 2 == 0 {
                Some((ow as u32, oh as u32))
            } else {
                None
            }
        } else {
            None
        };
        Self {
            deinterlace_mode: reg.get_text("vhs.deinterlace_mode").unwrap_or_else(|_| "auto".into()),
            tbc_enabled: reg.get_bool("vhs.tbc_enabled").unwrap_or(false),
            tbc_line_lock: reg.get_text("vhs.tbc_line_lock").unwrap_or_else(|_| "standard".into()),
            dropout_concealment: reg.get_bool("vhs.dropout_concealment").unwrap_or(true),
            chroma_shift_x: reg.get_int("vhs.chroma_shift_x").unwrap_or(0).clamp(-32, 32) as i32,
            chroma_shift_y: reg.get_int("vhs.chroma_shift_y").unwrap_or(0).clamp(-32, 32) as i32,
            restore_preset: reg.get_text("vhs.restore_preset").unwrap_or_else(|_| "none".into()),
            filter_preset: reg.get_text("video.filter_preset").unwrap_or_else(|_| "none".into()),
            overlay_lower_third: reg.get_text("video.overlay_lower_third").unwrap_or_default(),
            output_size,
            scaling_mode: reg.get_text("video.scaling_mode").unwrap_or_else(|_| "stretch".into()),
            downscale_filter: reg.get_text("video.downscale_filter").unwrap_or_else(|_| "lanczos".into()),
        }
    }
}

/// The Studio mode session: the persisted settings, the scene collection,
/// the source registry, the packet scheduler and the output sinks. Pure and
/// injectable - no FFI beyond the SDI capability probe - so the whole studio
/// pipeline is testable against mock frames.
pub struct StudioSession {
    crop: Option<super::frame::Rect>,
    settings: EngineSettings,
    scenes: SceneSet,
    registry: SourceRegistry,
    packetizer: Packetizer,
    encoder: EncoderConfig,
    sinks: Vec<Box<dyn PacketSink>>,
    camera_fx: CameraEffects,
    mic_fx: MicEffects,
    live_vsr: upscale::LiveVsrUpscaler,
    sdi: std::sync::OnceLock<SdiSurface>,
    sdi_telemetry: Vec<std::sync::Arc<std::sync::Mutex<sdi::SdiLiveTelemetry>>>,
    frames: u64,
    pictures: FrameRing,
    source_failures: HashMap<String, u32>,
    active_transition: Option<ActiveTransition>,
    last_audio_pts: u64,
    video_processing: StudioVideoProcessing,
    prev_processed_frame: Option<Frame>,
    previous_protection: Option<std::sync::Arc<crate::private_data_redaction::Policy>>,
    cached_lower_third: Option<(String, u32, u32, disc_library::motion_graphics::Surface)>,
}

/// The encoder geometry: the scene canvas, or the shared upscale plan's
/// output when the settings ask for a larger frame. Both modes derive their
/// output geometry through this same plan.
fn output_geometry(width: u32, height: u32, target: Option<u32>) -> R<(u32, u32)> {
    match upscale::plan_dimensions(width, height, target)? {
        Some((w, h)) => Ok((w, h)),
        None => Ok((width, height)),
    }
}

impl StudioSession {
    /// Build a session from the persisted settings and a scene collection.
    /// The encoder geometry follows the active scene's canvas, upscaled
    /// through the shared plan when the settings ask for one.
    pub fn new(settings: &EngineSettings, scenes: SceneSet) -> R<Self> {
        settings.validate()?;
        scenes.validate()?;
        let scene = scenes
            .active_scene()
            .ok_or("The scene set holds no active scene")?;
        let (width, height) =
            output_geometry(scene.width, scene.height, settings.studio.upscale_target)?;
        let encoder = EncoderConfig::from_settings(&settings.studio, width, height)?;
        let packetizer = Packetizer::new(encoder, KEY_INTERVAL_SECONDS)?;
        // Device discovery can open every camera on the host. A file or
        // compositor-only session must be able to publish its first picture
        // without waiting for unrelated capture drivers.
        let sdi = std::sync::OnceLock::new();
        Ok(Self {
            crop: None,
            settings: settings.clone(),
            scenes,
            registry: SourceRegistry::new(),
            packetizer,
            encoder,
            sinks: Vec::new(),
            camera_fx: CameraEffects::default(),
            mic_fx: MicEffects::default(),
            live_vsr: upscale::LiveVsrUpscaler::from_runtime(None),
            sdi,
            sdi_telemetry: Vec::new(),
            frames: 0,
            pictures: FrameRing::new(super::basic::CAPTURE_RING_SLOTS),
            source_failures: HashMap::new(),
            active_transition: None,
            last_audio_pts: 0,
            video_processing: StudioVideoProcessing::default(),
            prev_processed_frame: None,
            previous_protection: None,
            cached_lower_third: None,
        })
    }

    /// Build a session from a pre-adjusted scene collection while applying
    /// active `studio.json` video processing and explicit output scaling.
    pub fn load_with_scenes(settings: &EngineSettings, scenes: SceneSet) -> R<Self> {
        let mut session = Self::new(settings, scenes)?;
        if let Ok(reg) = crate::engine_cli::runtime_settings() {
            let proc = StudioVideoProcessing::from_registry(&reg);
            let key_interval_secs = reg
                .get_int("output.keyframe_interval_sec")
                .ok()
                .and_then(|v| u32::try_from(v).ok())
                .filter(|&v| v > 0)
                .unwrap_or(KEY_INTERVAL_SECONDS);
            let (base_w, base_h) = session
                .scenes
                .active_scene()
                .map(|s| (s.width, s.height))
                .unwrap_or((session.encoder.width, session.encoder.height));
            if let Some((ow, oh)) = proc.planned_output_size(base_w, base_h) {
                if let Ok(enc) = EncoderConfig::from_settings(&settings.studio, ow, oh) {
                    if let Ok(pkt) = Packetizer::new(enc, key_interval_secs) {
                        session.encoder = enc;
                        session.packetizer = pkt;
                    }
                }
            } else if key_interval_secs != KEY_INTERVAL_SECONDS {
                if let Ok(pkt) = Packetizer::new(session.encoder, key_interval_secs) {
                    session.packetizer = pkt;
                }
            }
            session.video_processing = proc;
        }
        Ok(session)
    }

    /// The production entry: load the persisted scene collection - a fresh set
    /// when the file is missing, the file's real error when it is broken - and
    /// build the session from the persisted settings and active `studio.json`
    /// processing.
    pub fn load(settings: &EngineSettings) -> R<Self> {
        let scenes = SceneSet::load_or_default()?;
        Self::load_with_scenes(settings, scenes)
    }

    /// Media has already been validated and decoded before the live scene changes.
    pub fn begin_transition(&mut self, from_scene: usize, effect: PreparedTransition, pts_ms: u64) {
        self.active_transition = (effect.duration_of() != 0 && from_scene != self.scenes.active)
            .then(|| {
                let mut transition = ActiveTransition {
                    from_scene,
                    effect,
                    start_pts_ms: pts_ms,
                    source_tracks: std::collections::BTreeMap::new(),
                    next_track_id: recorder::FIRST_SCENE_SOURCE_TRACK_ID,
                };
                let current = recorder::audio_sources(&self.scenes);
                let previous = recorder::scene_audio_inputs(self.scenes.scenes.get(from_scene));
                for id in current.iter().chain(previous.iter()) {
                    transition.track_id_for(id);
                }
                transition
            });
    }

    /// Render any scene by index (`0..scenes.len()`) through the live source registry.
    pub fn render_scene_frame(&mut self, scene_idx: usize, pts_ms: u64) -> R<Frame> {
        let scene = self
            .scenes
            .scenes
            .get(scene_idx)
            .ok_or("Scene index out of range")?;
        let sources = &mut self.registry;
        let failures = &mut self.source_failures;
        let camera_fx = &self.camera_fx;
        let apply_camera = self.settings.studio.camera_effects;
        let mut resolve = move |spec: &SourceSpec| -> R<Option<Frame>> {
            let Some(source) = sources.get_mut(&spec.id) else {
                return Ok(None);
            };
            let frame = match source.read_frame_at(pts_ms) {
                Ok(frame) => {
                    failures.remove(&spec.id);
                    frame
                }
                Err(fault) => {
                    let seen = failures.entry(spec.id.clone()).or_insert(0);
                    *seen += 1;
                    if *seen > SOURCE_LOST_ATTEMPTS {
                        return Err(fault);
                    }
                    return Ok(None);
                }
            };
            let Some(mut frame) = frame else {
                return Ok(None);
            };
            if apply_camera && spec.kind == SourceKind::Camera {
                apply_camera_effects(&mut frame, camera_fx);
            }
            Ok(Some(frame))
        };
        render_scene(scene, pts_ms, &mut resolve)
    }

    pub fn settings(&self) -> &EngineSettings {
        &self.settings
    }

    pub fn scenes(&self) -> &SceneSet {
        &self.scenes
    }

    pub fn scenes_mut(&mut self) -> &mut SceneSet {
        &mut self.scenes
    }

    pub fn in_transition(&self) -> bool {
        self.active_transition.is_some()
    }

    pub fn registry_mut(&mut self) -> &mut SourceRegistry {
        &mut self.registry
    }

    pub fn encoder_config(&self) -> &EncoderConfig {
        &self.encoder
    }

    /// The profile the platform's writer really took.
    ///
    /// A writer that cannot take the negotiated profile falls back to the
    /// baseline codec at eight bits. The receipt then names the codec and
    /// the picture format that were really used, and the change is recorded
    /// so nothing is given up quietly.
    pub fn set_encoder_profile(
        &mut self,
        profile: EncoderProfile,
        change: Option<CodecAdjustment>,
    ) -> R<()> {
        self.encoder.profile = profile;
        if let Some(change) = change {
            self.encoder.changes.push(change)?;
        }
        Ok(())
    }

    /// The probed SDI surface and the device the settings selected.
    pub fn sdi(&self) -> &SdiSurface {
        self.sdi
            .get_or_init(|| SdiSurface::probe(&self.settings.studio.sdi_device))
    }

    /// Attach a live SDI source telemetry handle so `timecode_at` and status
    /// queries reflect the active SDI stream's decoded SMPTE timecode.
    pub fn track_sdi_telemetry(
        &mut self,
        telemetry: std::sync::Arc<std::sync::Mutex<sdi::SdiLiveTelemetry>>,
    ) {
        self.sdi_telemetry.push(telemetry);
    }

    /// Latest SMPTE timecode decoded from an active registered SDI source.
    pub fn live_sdi_timecode(&self) -> Option<Timecode> {
        self.sdi_telemetry.iter().rev().find_map(|tel| {
            tel.lock().ok().and_then(|t| t.latest_timecode)
        })
    }

    /// How many steps this session has rendered.
    pub fn frames(&self) -> u64 {
        self.frames
    }

    pub fn video_processing_mut(&mut self) -> &mut StudioVideoProcessing {
        &mut self.video_processing
    }

    pub fn camera_effects(&self) -> &CameraEffects {
        &self.camera_fx
    }

    pub fn mic_effects(&self) -> &MicEffects {
        &self.mic_fx
    }

    /// Install new camera effects. Invalid parameters are refused before
    /// they land.
    pub fn set_camera_effects(&mut self, fx: CameraEffects) -> R<()> {
        fx.validate()?;
        self.camera_fx = fx;
        Ok(())
    }

    /// Install new microphone effects. Invalid parameters are refused before
    /// they land.
    pub fn set_mic_effects(&mut self, fx: MicEffects) -> R<()> {
        fx.validate()?;
        self.mic_fx = fx;
        Ok(())
    }

    /// Install the super-resolution model the shared live VSR hook uses -
    /// the exact same unified VSR runtime Basic Mode and Disc/File use.
    pub fn set_model(&mut self, model: Option<SrModel>) {
        self.live_vsr.set_model(model);
    }

    /// Attach an output: a recording file, a stream connection or a test
    /// collector. Every sink is wrapped in `CaptionBurnInPacketSink` so active
    /// live captions burn into outgoing capture packets before encoding.
    pub fn add_sink(&mut self, sink: Box<dyn PacketSink>) {
        let wrapped = crate::caption_burn_in::CaptionBurnInPacketSink::live(
            sink,
            self.encoder.width,
            self.encoder.height,
            None,
        );
        self.sinks.push(Box::new(wrapped));
    }

    /// Attach a sink that already manages its own `CaptionBurnInPacketSink`
    /// stage (for example a recording sink wrapped inside `PausingSink` and
    /// `AdGateSink` with its finalized recording output path).
    pub fn add_sink_raw(&mut self, sink: Box<dyn PacketSink>) {
        self.sinks.push(sink);
    }

    /// The SMPTE timecode one presentation timestamp stands on, at the
    /// session's capture rate. Drop-frame is used when the settings enable
    /// SDI timecode and a timecode-carrying device is present; otherwise the
    /// label is non-drop.
    pub fn timecode_at(&self, pts_ms: u64) -> R<Timecode> {
        if self.settings.studio.sdi_timecode {
            if let Some(live) = self.live_sdi_timecode() {
                return Ok(live);
            }
        }
        let fps = self.settings.studio.fps;
        let frames = pts_ms.saturating_mul(u64::from(fps)) / 1_000;
        let frames = i64::try_from(frames).unwrap_or(i64::MAX);
        let drop_frame = self.settings.studio.sdi_timecode && self.sdi().timecode_available();
        Timecode::from_frames(frames, fps, drop_frame)
    }

    /// Ask the assist the settings configure to tune the camera and
    /// microphone effects. With AI off - or the backend unreachable - the
    /// effects keep their current values: AI assists, it never gates.
    pub fn tune_effects(&mut self, task: &str, context: &str) -> R<ai::Suggestion> {
        let assist = ai::assist_for(self.settings.ai_enabled);
        self.tune_effects_with(&*assist, task, context)
    }

    /// The injectable seam of [`StudioSession::tune_effects`]: apply one
    /// assist's suggestion to the effect parameters.
    pub fn tune_effects_with(
        &mut self,
        assist: &dyn ai::Assist,
        task: &str,
        context: &str,
    ) -> R<ai::Suggestion> {
        effects::suggest_effects(assist, &mut self.camera_fx, &mut self.mic_fx, task, context)
    }

    /// Run one session step: render the active scene through every
    /// registered source, apply the camera and microphone effects, run the
    /// shared upscaling hook, schedule the packets and hand them to every
    /// sink. `pts_ms` must only advance; the packetizer enforces it. A layer
    /// whose source is not registered, or has no frame ready, is skipped -
    /// never fatal.
    pub fn step(&mut self, pts_ms: u64, audio: Option<&AudioChunk>) -> R<StudioStepResult> {
        self.step_with_audio_pts_and_stems(pts_ms, audio.map(|chunk| (pts_ms, chunk)), &[])
    }

    /// Render the active scene at `pts_ms` while stamping any scheduled audio
    /// block at its own latency-compensated `audio_pts_ms`.
    pub fn step_with_audio_pts(
        &mut self,
        pts_ms: u64,
        audio: Option<(u64, &AudioChunk)>,
    ) -> R<StudioStepResult> {
        self.step_with_audio_pts_and_stems(pts_ms, audio, &[])
    }

    pub(crate) fn step_with_stems(
        &mut self,
        pts_ms: u64,
        audio: Option<&AudioChunk>,
        stems: &[&[f32]],
    ) -> R<StudioStepResult> {
        self.step_with_audio_pts_and_stems(pts_ms, audio.map(|chunk| (pts_ms, chunk)), stems)
    }

    fn step_with_audio_pts_and_stems(
        &mut self,
        pts_ms: u64,
        audio: Option<(u64, &AudioChunk)>,
        stems: &[&[f32]],
    ) -> R<StudioStepResult> {
        if self.scenes.active_scene().is_none() {
            return Err("The scene set holds no active scene".into());
        }
        let render_started = std::time::Instant::now();
        let active_idx = self.scenes.active;
        let policy = crate::private_data_redaction::live()?;
        if policy.enabled && self.previous_protection.as_ref().is_none_or(|old| !std::sync::Arc::ptr_eq(old, &policy)) {
            self.prev_processed_frame = None;
        }
        self.previous_protection = Some(policy.clone());
        let mut canvas = self.render_scene_frame(active_idx, pts_ms)?;

        if let Some(tr) = self.active_transition.clone() {
            let elapsed = pts_ms.saturating_sub(tr.start_pts_ms);
            if elapsed < tr.effect.duration_of() {
                let outgoing = self.render_scene_frame(tr.from_scene, pts_ms)?;
                canvas = blend_transition_frames(&outgoing, &canvas, &tr.effect, elapsed)?;
            } else {
                self.active_transition = None;
            }
        }

        if let Some(rect) = self.crop {
            canvas = canvas.crop(rect)?;
        }
        // Apply live VHS / TBC / deinterlace / chroma-shift / restoration filter chain.
        apply_studio_video_filters(&mut canvas, &self.video_processing, self.prev_processed_frame.as_ref());

        // Apply live 16-bit broadcast video filter grade (`disc_library::video_filters::FilterChain`).
        apply_broadcast_filter_preset(&mut canvas, &self.video_processing.filter_preset);

        // Apply explicit output canvas scaling (`video.output_width` x `video.output_height` + `video.scaling_mode` + `video.downscale_filter`)
        // or the shared unified multi-architecture Live VSR hook.
        let mut canvas = if let Some(plan) =
            self.video_processing.planned_scale_geometry(canvas.width, canvas.height)
        {
            if plan.output_width != canvas.width
                || plan.output_height != canvas.height
                || plan.scaled_width != plan.output_width
                || plan.scaled_height != plan.output_height
            {
                scale_bgra_frame_with_plan(
                    &canvas,
                    plan,
                    &self.video_processing.downscale_filter,
                )?
            } else {
                canvas
            }
        } else {
            match upscale::plan_dimensions(
                canvas.width,
                canvas.height,
                self.settings.studio.upscale_target,
            )? {
                Some(_) => self
                    .live_vsr
                    .upscale_frame(&canvas, self.settings.studio.upscale_target)?,
                None => canvas,
            }
        };

        // Composite live programmatic 16-bit motion-graphics lower-third overlay at final output resolution.
        let overlay_text = self.video_processing.overlay_lower_third.trim().to_owned();
        if !overlay_text.is_empty() {
            let need_rebuild = !matches!(
                &self.cached_lower_third,
                Some((t, w, h, _)) if t == &overlay_text && *w == canvas.width && *h == canvas.height
            );
            if need_rebuild {
                if let Ok(surf) = render_lower_third_surface(&overlay_text, canvas.width, canvas.height) {
                    self.cached_lower_third = Some((overlay_text, canvas.width, canvas.height, surf));
                }
            }
            if let Some((_, _, _, ref surf)) = self.cached_lower_third {
                composite_motion_surface_bgra(&mut canvas, surf);
            }
        }
        // Cover text introduced after composition before the ring or any sink sees it.
        if self.active_transition.is_some() || !self.video_processing.overlay_lower_third.trim().is_empty() {
            policy.source_text(&mut canvas)?;
        }
        self.prev_processed_frame = Some(canvas.clone());

        let render_ms = render_started.elapsed().as_secs_f64() * 1000.0;
        let kind = self.packetizer.next_video(pts_ms)?;
        // The picture bytes come from the ring. The buffer is handed to the
        // packet and taken back once the sinks have written it, so a step
        // does not allocate a fresh full size buffer every time. The output
        // sinks perform the actual codec conversion after packet assembly.
        let mut lease = self
            .pictures
            .lease_free(RING_WAIT)
            .ok_or("The picture ring holds no free buffer")?;
        let mut video = Packet {
            kind,
            pts_ms,
            // The codec's bytes ride here. On platforms with an OS encoder
            // the codec fills them in; the packet format is codec-agnostic
            // either way, and the raw picture is the honest payload until
            // then. The config packet announces the codec and carries no
            // picture.
            bytes: if kind == PacketKind::Config {
                Vec::new()
            } else {
                lease.copy_from(canvas.width, canvas.height, canvas.pts_ms, &canvas.bgra);
                lease.take_bytes().ok_or("The picture buffer is gone")?
            },
        };
        VIDEO_ENCODE_TIME.with(|time| time.set(std::time::Duration::ZERO));
        let write_started = std::time::Instant::now();
        let mut sent = 0;
        let mut first_err: Option<String> = None;
        for sink in self.sinks.iter_mut() {
            match sink.write_packet(&video) {
                Ok(()) => sent += 1,
                Err(err) if first_err.is_none() => first_err = Some(err),
                Err(_) => {}
            }
        }
        let dispatch = write_started.elapsed();
        let conversion = VIDEO_ENCODE_TIME.with(|time| time.take());
        let encoder_ms = conversion.as_secs_f64() * 1000.0;
        let write_ms = dispatch.saturating_sub(conversion).as_secs_f64() * 1000.0;
        // The picture buffer goes back into the ring once the sinks have
        // written the packet, even if a sink failed, so the ring never leaks
        // buffers.
        if kind != PacketKind::Config {
            let returned = std::mem::take(&mut video.bytes);
            lease.set_bytes(canvas.width, canvas.height, canvas.pts_ms, returned)?;
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        // Mirror active live captions onto the returned preview / virtual-camera
        // canvas after packet sinks (which burn via `CaptionBurnInPacketSink`)
        // have received the clean composited frame, without double-counting.
        crate::caption_burn_in::burn_active_live_preview_frame(&mut canvas, pts_ms)?;

        let mut audio_scheduled = false;
        if let Some((audio_pts_ms, chunk)) = audio {
            sent += self.flush_audio_with_stems(audio_pts_ms, chunk, stems)?;
            audio_scheduled = true;
        }
        self.frames += 1;
        Ok(StudioStepResult {
            policy,
            canvas,
            video_kind: kind,
            audio_scheduled,
            packets_sent: sent,
            render_ms,
            encoder_ms,
            write_ms,
        })
    }

    /// Schedule and emit a standalone audio block (used both during `step` and
    /// when draining buffered lookahead DSP frames before `finish()`).
    pub fn flush_audio(&mut self, audio_pts_ms: u64, chunk: &AudioChunk) -> R<usize> {
        self.flush_audio_with_stems(audio_pts_ms, chunk, &[])
    }

    fn flush_audio_with_stems(
        &mut self,
        audio_pts_ms: u64,
        chunk: &AudioChunk,
        stems: &[&[f32]],
    ) -> R<usize> {
        if chunk.samples.is_empty() {
            return Ok(0);
        }
        let mut chunk = chunk.clone();
        if self.settings.studio.mic_effects {
            apply_mic_effects(&mut chunk.samples, &self.mic_fx);
        }
        let monotonic_pts = match self.packetizer.last_audio_pts() {
            Some(prev) if audio_pts_ms <= prev => prev.saturating_add(1),
            _ => audio_pts_ms,
        };
        self.packetizer.next_audio(monotonic_pts)?;
        let packet = Packet {
            kind: PacketKind::Audio,
            pts_ms: monotonic_pts,
            bytes: audio_packet_bytes(&chunk),
        };
        let mut sent = 0;
        let mut first_err: Option<String> = None;
        for sink in self.sinks.iter_mut() {
            let result = if stems.is_empty() {
                sink.write_packet(&packet)
            } else {
                sink.write_bundle(&packet, stems)
            };
            match result {
                Ok(()) => sent += 1,
                Err(err) if first_err.is_none() => first_err = Some(err),
                Err(_) => {}
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(sent)
    }

    /// Flush and close every sink. Idempotent.
    pub fn finish(&mut self) -> R<()> {
        let mut first_err: Option<String> = None;
        for sink in self.sinks.iter_mut() {
            if let Err(err) = sink.finish() {
                if first_err.is_none() {
                    first_err = Some(err);
                }
            }
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
}

/// A static colour backdrop for a session: the layer id every scene starts
/// from, so an empty scene still renders instead of failing.
pub fn backdrop_source(color: [u8; 4], width: u32, height: u32) -> ColorSource {
    ColorSource {
        color,
        width,
        height,
        pts_ms: 0,
    }
}

fn bgra_to_rgba_bytes(bgra: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bgra.len());
    for px in bgra.chunks_exact(4) {
        out.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
    }
    out
}

fn rgba_to_bgra_bytes(rgba: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rgba.len());
    for px in rgba.chunks_exact(4) {
        out.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
    }
    out
}

pub fn blend_transition_frames(
    outgoing: &Frame,
    incoming: &Frame,
    transition: &disc_library::scene_transitions::Transition,
    elapsed_ms: u64,
) -> R<Frame> {
    let (w, h) = (incoming.width, incoming.height);
    let resized;
    let from = if (outgoing.width, outgoing.height) == (w, h) {
        outgoing
    } else {
        resized = resize_bgra_frame(outgoing, w, h, "bilinear")?;
        &resized
    };
    let data = transition.render_bgra(w, h, &from.bgra, &incoming.bgra, elapsed_ms)?;
    Frame::from_bgra(w, h, incoming.pts_ms, data)
}

/// Apply a named 16-bit broadcast grade via `disc_library::video_filters::FilterChain`.
pub fn apply_broadcast_filter_preset(frame: &mut Frame, preset: &str) {
    use disc_library::video_filters::{
        ColorCorrectionSettings, Effect, FilterChain, Frame16, SharpenSettings,
    };
    let mut chain = FilterChain::new();
    match preset.trim().to_ascii_lowercase().as_str() {
        "" | "none" => return,
        "cinema_warm" => {
            if let Ok(cc) = ColorCorrectionSettings::new(1.04, 1.12, -0.02, 1.10, -4.0, 1.0) {
                chain.push(Effect::ColorCorrection(cc));
            }
            if let Ok(sh) = SharpenSettings::new(0.22, 1, 0.02) {
                chain.push(Effect::Sharpen(sh));
            }
        }
        "broadcast_crisp" => {
            if let Ok(cc) = ColorCorrectionSettings::new(1.0, 1.08, 0.01, 1.06, 0.0, 1.0) {
                chain.push(Effect::ColorCorrection(cc));
            }
            if let Ok(sh) = SharpenSettings::new(0.38, 1, 0.015) {
                chain.push(Effect::Sharpen(sh));
            }
        }
        "noir" => {
            if let Ok(cc) = ColorCorrectionSettings::new(0.95, 1.28, -0.04, 0.0, 0.0, 1.0) {
                chain.push(Effect::ColorCorrection(cc));
            }
            if let Ok(sh) = SharpenSettings::new(0.30, 1, 0.02) {
                chain.push(Effect::Sharpen(sh));
            }
        }
        "hdr_punch" => {
            if let Ok(cc) = ColorCorrectionSettings::new(1.06, 1.18, 0.02, 1.24, 0.0, 1.0) {
                chain.push(Effect::ColorCorrection(cc));
            }
            if let Ok(sh) = SharpenSettings::new(0.32, 1, 0.01) {
                chain.push(Effect::Sharpen(sh));
            }
        }
        "vintage_film" => {
            if let Ok(cc) = ColorCorrectionSettings::new(1.10, 0.94, 0.03, 0.80, -8.0, 1.0) {
                chain.push(Effect::ColorCorrection(cc));
            }
        }
        _ => return,
    }
    if chain.is_empty() {
        return;
    }
    let rgba = bgra_to_rgba_bytes(&frame.bgra);
    if let Ok(mut f16) = Frame16::from_rgba8(frame.width, frame.height, &rgba) {
        if chain.apply(&mut f16).is_ok() {
            frame.bgra = rgba_to_bgra_bytes(&f16.to_rgba8());
        }
    }
}

/// Render a 16-bit premultiplied analytic broadcast lower-third banner using
/// `disc_library::motion_graphics` (`"Headline | Subtitle"` or `"Headline"`).
pub fn render_lower_third_surface(
    text: &str,
    width: u32,
    height: u32,
) -> R<disc_library::motion_graphics::Surface> {
    use disc_library::motion_graphics::{
        Color, FontBook, Layer, Paint, Rect, RenderOptions, ShapeLayer, ShapeSpec, Template,
        TextAlignment, TextBaseline, TextLayer, TextLayout,
    };
    if width < 32 || height < 32 {
        return Err("Canvas too small for motion graphics lower-third".into());
    }
    let (headline, subtitle) = match text.split_once('|') {
        Some((h, s)) => (h.trim(), s.trim()),
        None => (text.trim(), ""),
    };
    let w = f64::from(width);
    let h = f64::from(height);
    let margin_x = (w * 0.04).clamp(10.0, 72.0);
    let margin_y = (h * 0.06).clamp(8.0, 64.0);
    let box_h = (h * (if subtitle.is_empty() { 0.09 } else { 0.13 })).clamp(24.0, 148.0);
    let box_w = (w * 0.48).clamp(80.0, w - margin_x * 2.0);
    let box_y = (h - margin_y - box_h).max(4.0);
    let accent_w = (w * 0.006).clamp(3.0, 8.0);
    let radius = (box_h * 0.14).clamp(3.0, 14.0);

    let plate = ShapeSpec::RoundedRectangle {
        rect: Rect::new(margin_x, box_y, box_w, box_h),
        radius,
    };
    let accent = ShapeSpec::Rectangle(Rect::new(margin_x, box_y, accent_w, box_h));
    let head_size = (box_h * if subtitle.is_empty() { 0.44 } else { 0.36 }).clamp(10.0, 44.0);
    let head_scale = head_size / 7.0;

    let mut layers = vec![
        Layer::Shape(ShapeLayer {
            shape: plate,
            fill: Some(Paint::Solid(Color::bytes(14, 22, 34, 216))),
            stroke: None,
            shadow: None,
            opacity: 1.0,
        }),
        Layer::Shape(ShapeLayer {
            shape: accent,
            fill: Some(Paint::Solid(Color::bytes(38, 206, 226, 255))),
            stroke: None,
            shadow: None,
            opacity: 1.0,
        }),
        Layer::Text(TextLayer {
            text: headline.to_owned(),
            font: "default".into(),
            area: Rect::new(
                margin_x + accent_w + 12.0,
                box_y + box_h * if subtitle.is_empty() { 0.24 } else { 0.14 },
                (box_w - accent_w - 20.0).max(16.0),
                box_h * 0.55,
            ),
            layout: TextLayout::new(
                TextAlignment::Left,
                TextBaseline::Top,
                head_scale,
                head_scale,
                head_size * 1.2,
            ),
            color: Color::bytes(246, 250, 255, 255),
            opacity: 1.0,
        }),
    ];
    if !subtitle.is_empty() {
        let sub_size = (head_size * 0.68).clamp(8.0, 28.0);
        let sub_scale = sub_size / 7.0;
        layers.push(Layer::Text(TextLayer {
            text: subtitle.to_owned(),
            font: "default".into(),
            area: Rect::new(
                margin_x + accent_w + 12.0,
                box_y + box_h * 0.56,
                (box_w - accent_w - 20.0).max(16.0),
                box_h * 0.38,
            ),
            layout: TextLayout::new(
                TextAlignment::Left,
                TextBaseline::Top,
                sub_scale,
                sub_scale,
                sub_size * 1.2,
            ),
            color: Color::bytes(150, 228, 240, 240),
            opacity: 1.0,
        }));
    }
    let template = Template {
        name: "live_lower_third".into(),
        width,
        height,
        parameters: Default::default(),
        layers,
    };
    disc_library::motion_graphics::render_template(
        &template,
        &FontBook::new(),
        &RenderOptions::new(0.35, 0.35)?,
        &Default::default(),
    )
}

/// Blend a premultiplied 16-bit `motion_graphics::Surface` directly over a BGRA frame.
pub fn composite_motion_surface_bgra(
    frame: &mut Frame,
    surface: &disc_library::motion_graphics::Surface,
) {
    if surface.width() != frame.width || surface.height() != frame.height {
        return;
    }
    for (dst, src) in frame.bgra.chunks_exact_mut(4).zip(surface.pixels()) {
        let a = u32::from(src.a);
        if a == 0 {
            continue;
        }
        let inv_a = 65_535 - a;
        let b = (u32::from(src.b) + (u32::from(dst[0]) * 257 * inv_a + 32_767) / 65_535).min(65_535);
        let g = (u32::from(src.g) + (u32::from(dst[1]) * 257 * inv_a + 32_767) / 65_535).min(65_535);
        let r = (u32::from(src.r) + (u32::from(dst[2]) * 257 * inv_a + 32_767) / 65_535).min(65_535);
        dst[0] = (b / 257) as u8;
        dst[1] = (g / 257) as u8;
        dst[2] = (r / 257) as u8;
    }
}

fn apply_studio_video_filters(
    frame: &mut Frame,
    proc: &StudioVideoProcessing,
    prev: Option<&Frame>,
) {
    let w = frame.width as usize;
    let h = frame.height as usize;
    if w < 4 || h < 4 {
        return;
    }

    // 1. Analog Time Base Corrector (line phase alignment + dropout spike concealment).
    if proc.tbc_enabled && proc.tbc_line_lock != "off" {
        let src = frame.bgra.clone();
        let max_shift: isize = if proc.tbc_line_lock == "aggressive" { 6 } else { 3 };
        // Compute reference vertical centroid column from median row luminance center.
        let mut ref_sum = 0.0f64;
        for y in 0..h {
            let mut weighted = 0u64;
            let mut total = 1u64;
            for x in 0..w {
                let p = (y * w + x) * 4;
                let lum = u64::from(src[p]) + u64::from(src[p + 1]) * 2 + u64::from(src[p + 2]);
                weighted += lum * (x as u64);
                total += lum;
            }
            ref_sum += weighted as f64 / total as f64;
        }
        let target_cx = ref_sum / (h as f64);
        for y in 0..h {
            let mut weighted = 0u64;
            let mut total = 1u64;
            for x in 0..w {
                let p = (y * w + x) * 4;
                let lum = u64::from(src[p]) + u64::from(src[p + 1]) * 2 + u64::from(src[p + 2]);
                weighted += lum * (x as u64);
                total += lum;
            }
            let row_cx = weighted as f64 / total as f64;
            let shift = ((row_cx - target_cx).round() as isize).clamp(-max_shift, max_shift);
            if shift != 0 {
                for x in 0..w {
                    let sx = (x as isize + shift).clamp(0, (w - 1) as isize) as usize;
                    let dst_p = (y * w + x) * 4;
                    let src_p = (y * w + sx) * 4;
                    frame.bgra[dst_p..dst_p + 4].copy_from_slice(&src[src_p..src_p + 4]);
                }
            }
        }
        if proc.dropout_concealment && h >= 3 {
            let cur = frame.bgra.clone();
            for y in 1..(h - 1) {
                for x in 0..w {
                    let p = (y * w + x) * 4;
                    let pu = ((y - 1) * w + x) * 4;
                    let pd = ((y + 1) * w + x) * 4;
                    let l_cur = i32::from(cur[p]) + i32::from(cur[p + 1]) * 2 + i32::from(cur[p + 2]);
                    let l_up = i32::from(cur[pu]) + i32::from(cur[pu + 1]) * 2 + i32::from(cur[pu + 2]);
                    let l_dn = i32::from(cur[pd]) + i32::from(cur[pd + 1]) * 2 + i32::from(cur[pd + 2]);
                    // White/black RF tape dropout spike isolated to a single scanline: conceal from vertical neighbors.
                    if (l_cur - l_up).abs() > 360 && (l_cur - l_dn).abs() > 360 && (l_up - l_dn).abs() < 120 {
                        for c in 0..3 {
                            frame.bgra[p + c] = ((u16::from(cur[pu + c]) + u16::from(cur[pd + c])) / 2) as u8;
                        }
                    }
                }
            }
        }
    }

    // 2. Field deinterlacing (`bob`, `yadif`, `ivtc`).
    match proc.deinterlace_mode.as_str() {
        "bob" => {
            let src = frame.bgra.clone();
            for y in (1..h).step_by(2) {
                let y0 = y - 1;
                let y1 = (y + 1).min(h - 1);
                for x in 0..w {
                    let p = (y * w + x) * 4;
                    let p0 = (y0 * w + x) * 4;
                    let p1 = (y1 * w + x) * 4;
                    for c in 0..3 {
                        frame.bgra[p + c] = ((u16::from(src[p0 + c]) + u16::from(src[p1 + c])) / 2) as u8;
                    }
                }
            }
        }
        "yadif" => {
            let src = frame.bgra.clone();
            let prev_bgra = prev
                .filter(|pf| pf.width == frame.width && pf.height == frame.height)
                .map(|pf| pf.bgra.as_slice());
            for y in (1..h - 1).step_by(2) {
                for x in 1..(w - 1) {
                    let p = (y * w + x) * 4;
                    let pu = ((y - 1) * w + x) * 4;
                    let pd = ((y + 1) * w + x) * 4;
                    for c in 0..3 {
                        let spatial = (u16::from(src[pu + c]) + u16::from(src[pd + c])) / 2;
                        if let Some(pb) = prev_bgra {
                            let diff = (i32::from(pb[p + c]) - i32::from(src[p + c])).abs();
                            if diff < 16 {
                                frame.bgra[p + c] = ((u16::from(src[p + c]) + spatial) / 2) as u8;
                            } else {
                                frame.bgra[p + c] = spatial as u8;
                            }
                        } else {
                            frame.bgra[p + c] = spatial as u8;
                        }
                    }
                }
            }
        }
        "ivtc" => {
            // Adaptive comb detection: de-comb only pixels showing interline combing > threshold.
            let src = frame.bgra.clone();
            for y in 1..(h - 1) {
                for x in 0..w {
                    let p = (y * w + x) * 4;
                    let pu = ((y - 1) * w + x) * 4;
                    let pd = ((y + 1) * w + x) * 4;
                    let comb = (i32::from(src[pu + 1]) - i32::from(src[p + 1]))
                        * (i32::from(src[pd + 1]) - i32::from(src[p + 1]));
                    if comb > 900 {
                        for c in 0..3 {
                            frame.bgra[p + c] =
                                ((u16::from(src[pu + c]) + u16::from(src[pd + c])) / 2) as u8;
                        }
                    }
                }
            }
        }
        _ => {}
    }

    // 3. Analog chroma delay / shift (`vhs.chroma_shift_x`, `vhs.chroma_shift_y`).
    if proc.chroma_shift_x != 0 || proc.chroma_shift_y != 0 {
        let src = frame.bgra.clone();
        for y in 0..h {
            let sy = (y as i32 - proc.chroma_shift_y).clamp(0, (h - 1) as i32) as usize;
            for x in 0..w {
                let sx = (x as i32 - proc.chroma_shift_x).clamp(0, (w - 1) as i32) as usize;
                let p = (y * w + x) * 4;
                let sp = (sy * w + sx) * 4;
                // Keep Y luma at (x, y) while taking Cb/Cr color difference from (sx, sy).
                let b0 = f32::from(src[p]);
                let g0 = f32::from(src[p + 1]);
                let r0 = f32::from(src[p + 2]);
                let y_here = 0.2126 * r0 + 0.7152 * g0 + 0.0722 * b0;

                let bs = f32::from(src[sp]);
                let gs = f32::from(src[sp + 1]);
                let rs = f32::from(src[sp + 2]);
                let y_shifted = 0.2126 * rs + 0.7152 * gs + 0.0722 * bs;
                let dr = rs - y_shifted;
                let dg = gs - y_shifted;
                let db = bs - y_shifted;

                frame.bgra[p] = (y_here + db).round().clamp(0.0, 255.0) as u8;
                frame.bgra[p + 1] = (y_here + dg).round().clamp(0.0, 255.0) as u8;
                frame.bgra[p + 2] = (y_here + dr).round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    // 4. Media restoration preset (`clean_dvd`, `noisy_dvd`, `vhs_home`, `vhs_ep_lp`, `film_grain`, `animation`).
    let (denoise_mix, sharpen_gain): (f32, f32) = match proc.restore_preset.as_str() {
        "clean_dvd" => (0.15, 0.25),
        "noisy_dvd" => (0.40, 0.20),
        "vhs_home" => (0.55, 0.30),
        "vhs_ep_lp" => (0.72, 0.22),
        "film_grain" => (0.10, 0.18),
        "animation" => (0.35, 0.45),
        _ => (0.0, 0.0),
    };
    if denoise_mix > 0.0 || sharpen_gain > 0.0 {
        let src = frame.bgra.clone();
        for y in 1..(h - 1) {
            for x in 1..(w - 1) {
                let p = (y * w + x) * 4;
                for c in 0..3 {
                    let center = f32::from(src[p + c]);
                    let sum = f32::from(src[((y - 1) * w + x) * 4 + c])
                        + f32::from(src[((y + 1) * w + x) * 4 + c])
                        + f32::from(src[(y * w + x - 1) * 4 + c])
                        + f32::from(src[(y * w + x + 1) * 4 + c]);
                    let avg = sum * 0.25;
                    let diff = (center - avg).abs();
                    let smoothed = if diff < 36.0 {
                        center * (1.0 - denoise_mix) + avg * denoise_mix
                    } else {
                        center
                    };
                    let detail = center - avg;
                    let out = if diff >= 12.0 {
                        smoothed + detail * sharpen_gain
                    } else {
                        smoothed
                    };
                    frame.bgra[p + c] = out.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
}

fn lanczos3(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 1e-9 {
        1.0
    } else if ax >= 3.0 {
        0.0
    } else {
        let pix = std::f64::consts::PI * ax;
        let pix3 = pix / 3.0;
        (pix.sin() / pix) * (pix3.sin() / pix3)
    }
}

fn catmull_rom(x: f64) -> f64 {
    let ax = x.abs();
    if ax <= 1.0 {
        1.5 * ax * ax * ax - 2.5 * ax * ax + 1.0
    } else if ax < 2.0 {
        -0.5 * ax * ax * ax + 2.5 * ax * ax - 4.0 * ax + 2.0
    } else {
        0.0
    }
}

/// Resize a BGRA frame using `bilinear`, `area`, `bicubic`, or `lanczos`.
pub fn resize_bgra_frame(src: &Frame, dst_w: u32, dst_h: u32, filter: &str) -> R<Frame> {
    let sw = src.width as usize;
    let sh = src.height as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    if dw == 0 || dh == 0 {
        return Err("Target dimensions must be positive".into());
    }
    let mut out = vec![255u8; dw * dh * 4];
    let sx_scale = sw as f64 / dw as f64;
    let sy_scale = sh as f64 / dh as f64;

    match filter {
        "area" => {
            for dy in 0..dh {
                let y0 = ((dy as f64 * sy_scale).floor() as usize).min(sh - 1);
                let y1 = (((dy + 1) as f64 * sy_scale).ceil() as usize).clamp(y0 + 1, sh);
                for dx in 0..dw {
                    let x0 = ((dx as f64 * sx_scale).floor() as usize).min(sw - 1);
                    let x1 = (((dx + 1) as f64 * sx_scale).ceil() as usize).clamp(x0 + 1, sw);
                    let mut sums = [0u64; 4];
                    let count = ((y1 - y0) * (x1 - x0)).max(1) as u64;
                    for sy in y0..y1 {
                        for sx in x0..x1 {
                            let p = (sy * sw + sx) * 4;
                            for c in 0..4 {
                                sums[c] += u64::from(src.bgra[p + c]);
                            }
                        }
                    }
                    let dp = (dy * dw + dx) * 4;
                    for c in 0..4 {
                        out[dp + c] = (sums[c] / count) as u8;
                    }
                }
            }
        }
        "bilinear" => {
            for dy in 0..dh {
                let fy = ((dy as f64 + 0.5) * sy_scale - 0.5).clamp(0.0, (sh - 1) as f64);
                let y0 = fy.floor() as usize;
                let y1 = (y0 + 1).min(sh - 1);
                let wy = fy - y0 as f64;
                for dx in 0..dw {
                    let fx = ((dx as f64 + 0.5) * sx_scale - 0.5).clamp(0.0, (sw - 1) as f64);
                    let x0 = fx.floor() as usize;
                    let x1 = (x0 + 1).min(sw - 1);
                    let wx = fx - x0 as f64;
                    let dp = (dy * dw + dx) * 4;
                    for c in 0..4 {
                        let v00 = f64::from(src.bgra[(y0 * sw + x0) * 4 + c]);
                        let v01 = f64::from(src.bgra[(y0 * sw + x1) * 4 + c]);
                        let v10 = f64::from(src.bgra[(y1 * sw + x0) * 4 + c]);
                        let v11 = f64::from(src.bgra[(y1 * sw + x1) * 4 + c]);
                        let top = v00 * (1.0 - wx) + v01 * wx;
                        let bot = v10 * (1.0 - wx) + v11 * wx;
                        out[dp + c] = (top * (1.0 - wy) + bot * wy).round().clamp(0.0, 255.0) as u8;
                    }
                }
            }
        }
        mode => {
            let radius: isize = if mode == "bicubic" { 2 } else { 3 };
            for dy in 0..dh {
                let cy = (dy as f64 + 0.5) * sy_scale - 0.5;
                let iy = cy.floor() as isize;
                for dx in 0..dw {
                    let cx = (dx as f64 + 0.5) * sx_scale - 0.5;
                    let ix = cx.floor() as isize;
                    let mut acc = [0.0f64; 3];
                    let mut wsum = 0.0f64;
                    for ky in (iy - radius + 1)..=(iy + radius) {
                        let wy = if mode == "bicubic" {
                            catmull_rom(cy - ky as f64)
                        } else {
                            lanczos3(cy - ky as f64)
                        };
                        let sy = ky.clamp(0, (sh - 1) as isize) as usize;
                        for kx in (ix - radius + 1)..=(ix + radius) {
                            let wx = if mode == "bicubic" {
                                catmull_rom(cx - kx as f64)
                            } else {
                                lanczos3(cx - kx as f64)
                            };
                            let w = wx * wy;
                            let sx = kx.clamp(0, (sw - 1) as isize) as usize;
                            let p = (sy * sw + sx) * 4;
                            acc[0] += f64::from(src.bgra[p]) * w;
                            acc[1] += f64::from(src.bgra[p + 1]) * w;
                            acc[2] += f64::from(src.bgra[p + 2]) * w;
                            wsum += w;
                        }
                    }
                    let dp = (dy * dw + dx) * 4;
                    let norm = if wsum.abs() > 1e-9 { 1.0 / wsum } else { 1.0 };
                    for c in 0..3 {
                        out[dp + c] = (acc[c] * norm).round().clamp(0.0, 255.0) as u8;
                    }
                    out[dp + 3] = 255;
                }
            }
        }
    }
    Frame::from_bgra(dst_w, dst_h, src.pts_ms, out)
}

/// Resize (and for `fill`, aspect-preservingly scale then center-crop) a BGRA
/// frame according to `plan` and resampling `filter`.
pub fn scale_bgra_frame_with_plan(
    src: &Frame,
    plan: PlannedScaleGeometry,
    filter: &str,
) -> R<Frame> {
    if src.width == plan.output_width
        && src.height == plan.output_height
        && plan.scaled_width == plan.output_width
        && plan.scaled_height == plan.output_height
        && plan.crop_x == 0
        && plan.crop_y == 0
    {
        return Ok(src.clone());
    }
    let resized = if src.width == plan.scaled_width && src.height == plan.scaled_height {
        src.clone()
    } else {
        resize_bgra_frame(src, plan.scaled_width, plan.scaled_height, filter)?
    };
    if plan.scaled_width == plan.output_width
        && plan.scaled_height == plan.output_height
        && plan.crop_x == 0
        && plan.crop_y == 0
    {
        return Ok(resized);
    }
    resized.crop(super::frame::Rect::new(
        plan.crop_x as i32,
        plan.crop_y as i32,
        plan.output_width,
        plan.output_height,
    ))
}

/// Convenience wrapper planning and executing `scaling_mode` (`source`, `fit`,
/// `fill`, `stretch`, `upscale`) on a BGRA frame.
pub fn scale_bgra_frame_with_mode(
    src: &Frame,
    target_w: u32,
    target_h: u32,
    scaling_mode: &str,
    filter: &str,
) -> R<Frame> {
    let plan = plan_scale_geometry(src.width, src.height, target_w, target_h, scaling_mode);
    scale_bgra_frame_with_plan(src, plan, filter)
}

// Device selection, the data directory and scheduler counters are
// process-wide. Run only their owners in a fresh process so the suite
// remains parallel and each owner still drives the real shared state.
#[cfg(test)]
pub(super) fn with_private_process(check: fn()) {
    let thread = std::thread::current();
    let name = thread.name().expect("studio test name");
    if std::env::args_os().skip(1).eq(["--exact", name]) {
        return check();
    }
    let result = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", name])
        .output()
        .expect("run with private studio state");
    let stdout = String::from_utf8_lossy(&result.stdout);
    assert!(
        result.status.success() && stdout.contains("1 passed"),
        "{name}: {stdout}\n{}",
        String::from_utf8_lossy(&result.stderr)
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    };

    /// A sink that keeps its packets behind a shared handle, so a test can
    /// inspect what the session sent after the session owns the sink.
    struct SharedSink {
        packets: Arc<Mutex<Vec<Packet>>>,
        finished: Arc<AtomicBool>,
    }

    impl SharedSink {
        fn new() -> (Self, Arc<Mutex<Vec<Packet>>>, Arc<AtomicBool>) {
            let packets = Arc::new(Mutex::new(Vec::new()));
            let finished = Arc::new(AtomicBool::new(false));
            (
                Self {
                    packets: packets.clone(),
                    finished: finished.clone(),
                },
                packets,
                finished,
            )
        }
    }

    impl PacketSink for SharedSink {
        fn write_packet(&mut self, packet: &Packet) -> R<()> {
            self.packets.lock().unwrap().push(packet.clone());
            Ok(())
        }

        fn finish(&mut self) -> R<()> {
            self.finished.store(true, Ordering::SeqCst);
            Ok(())
        }
    }

    struct FixedAssist(ai::Suggestion);
    impl ai::Assist for FixedAssist {
        fn suggest(&self, _prompt: &str) -> R<ai::Suggestion> {
            Ok(self.0)
        }
    }

    fn studio_scene() -> SceneSet {
        let mut scene = scene::Scene::new("Studio", 64, 64);
        scene.layers.push(scene::Layer::full_canvas(
            "Backdrop",
            SourceSpec {
                kind: SourceKind::Color,
                id: "backdrop".into(),
            },
            64,
            64,
        ));
        SceneSet {
            scenes: vec![scene],
            active: 0,
        }
    }

    #[test]
    fn private_data_redaction_precedes_preview_record_and_stream() {
        super::with_private_process(check_redaction_order);
    }

    fn check_redaction_order() {
        let dir = crate::overrides::TestDataDir::new("redaction-studio");
        let mut session = StudioSession::new(&EngineSettings::default(), studio_scene()).unwrap();
        let original = [17, 88, 205, 255];
        session.registry_mut().register("backdrop", Box::new(backdrop_source(original, 64, 64)));
        let (record, recorded, _) = SharedSink::new();
        let (stream, streamed, _) = SharedSink::new();
        session.add_sink(Box::new(record));
        session.add_sink_raw(Box::new(stream));
        assert_eq!(session.step(0, None).unwrap().canvas.pixel(10, 10), original);
        let name = crate::private_data_redaction::NAME;
        use disc_library::settings_registry::{SettingValue, SettingsRegistry};
        let mut settings = SettingsRegistry::new();
        settings.set_user(name, SettingValue::Text(r##"{"enabled":true,
            "protected_windows":["backdrop"],"color":"#123456","workers":2}"##.into())).unwrap();
        let path = dir.path.join("studio.json");
        settings.save_file(&path).unwrap();
        let step = session.step(33, None).unwrap();
        assert_eq!(step.canvas.pixel(10, 10), [0x56, 0x34, 0x12, 255]);
        for sink in [recorded, streamed] {
            let packets = sink.lock().unwrap();
            let key = packets.iter().find(|p| p.kind == PacketKind::KeyFrame).unwrap();
            assert_eq!(key.bytes, step.canvas.bgra);
            assert_eq!(key.pts_ms, 33);
        }
        settings.set_user(name, SettingValue::Text(r#"{"enabled":false}"#.into())).unwrap();
        settings.save_file(&path).unwrap();
        assert_eq!(session.step(66, None).unwrap().canvas.pixel(10, 10), original);
        session.finish().unwrap();
    }

    #[test]
    fn the_session_renders_and_packetises_every_step() {
        let scenes = studio_scene();
        let mut session = StudioSession::new(&EngineSettings::default(), scenes).unwrap();
        session.registry_mut().register(
            "backdrop",
            Box::new(backdrop_source([9, 8, 7, 255], 64, 64)),
        );
        let (sink, shared, finished) = SharedSink::new();
        session.add_sink(Box::new(sink));

        let result = session.step(0, None).unwrap();
        assert_eq!(result.video_kind, PacketKind::Config);
        assert_eq!(result.canvas.pixel(0, 0), [9, 8, 7, 255]);
        assert!(!result.audio_scheduled);
        let result = session.step(33, None).unwrap();
        assert_eq!(result.video_kind, PacketKind::KeyFrame);
        let result = session.step(66, None).unwrap();
        assert_eq!(result.video_kind, PacketKind::DeltaFrame);
        assert_eq!(session.frames(), 3);
        assert!(
            session.sdi.get().is_none(),
            "color frames must reach the sink independently of SDI discovery"
        );

        let packets = shared.lock().unwrap();
        assert_eq!(packets.len(), 3);
        assert_eq!(packets[0].kind, PacketKind::Config);
        assert!(packets[0].bytes.is_empty(), "the config packet carries no picture");
        assert_eq!(packets[1].kind, PacketKind::KeyFrame);
        assert_eq!(packets[1].pts_ms, 33);
        assert_eq!(packets[1].bytes.len(), 64 * 64 * 4);
        assert_eq!(packets[2].kind, PacketKind::DeltaFrame);
        assert_eq!(packets[2].pts_ms, 66);
        // Timestamps must only advance.
        assert!(session.step(33, None).is_err());
        drop(packets);
        assert!(!finished.load(Ordering::SeqCst));
        session.finish().unwrap();
        assert!(finished.load(Ordering::SeqCst));
        // Finishing twice is harmless.
        session.finish().unwrap();
    }

    #[test]
    fn camera_effects_reach_camera_layers_only_when_enabled() {
        let mut scene = scene::Scene::new("Studio", 64, 64);
        scene.layers.push(scene::Layer::full_canvas(
            "Camera",
            SourceSpec {
                kind: SourceKind::Camera,
                id: "camera:0".into(),
            },
            64,
            64,
        ));
        let scenes = SceneSet {
            scenes: vec![scene],
            active: 0,
        };
        let mut cam_frame = Frame::solid([0, 200, 0, 255], 64, 64, 0);
        for y in 24..40 {
            for x in 24..40 {
                cam_frame.set_pixel(x, y, [220, 30, 30, 255]);
            }
        }

        // Effects switched off: the raw camera picture reaches the canvas.
        let mut settings = EngineSettings::default();
        settings.studio.camera_effects = false;
        let mut session = StudioSession::new(&settings, scenes.clone()).unwrap();
        session
            .registry_mut()
            .register(
                "camera:0",
                Box::new(sources::MockFrameSource::new("cam", vec![cam_frame.clone()])),
            );
        let result = session.step(0, None).unwrap();
        assert_eq!(result.canvas.pixel(0, 0), [0, 200, 0, 255], "off keeps the wall");

        // Effects switched on with background removal: the wall is swapped
        // and the subject survives.
        settings.studio.camera_effects = true;
        let mut session = StudioSession::new(&settings, scenes).unwrap();
        session
            .set_camera_effects(CameraEffects {
                background_removal: true,
                ..CameraEffects::default()
            })
            .unwrap();
        session
            .registry_mut()
            .register(
                "camera:0",
                Box::new(sources::MockFrameSource::new("cam", vec![cam_frame])),
            );
        let result = session.step(0, None).unwrap();
        assert_eq!(result.canvas.pixel(0, 0), effects::STUDIO_BACKDROP);
        assert_eq!(result.canvas.pixel(32, 32), [220, 30, 30, 255]);
    }

    #[test]
    fn mic_effects_process_the_audio_packets_when_enabled() {
        let scenes = studio_scene();
        let chunk = AudioChunk {
            sample_rate: 48_000,
            channels: 2,
            samples: vec![100, 10_000],
        };

        // On: the gate mutes the quiet sample, the loud one survives.
        let mut settings = EngineSettings::default();
        settings.studio.mic_effects = true;
        let mut session = StudioSession::new(&settings, scenes.clone()).unwrap();
        session
            .registry_mut()
            .register("backdrop", Box::new(backdrop_source([0, 0, 0, 255], 64, 64)));
        session.set_mic_effects(MicEffects::default()).unwrap();
        let (sink, shared, _) = SharedSink::new();
        session.add_sink(Box::new(sink));
        let result = session.step(0, Some(&chunk)).unwrap();
        assert!(result.audio_scheduled);
        let audio = shared
            .lock()
            .unwrap()
            .iter()
            .find(|p| p.kind == PacketKind::Audio)
            .cloned()
            .expect("an audio packet");
        let samples: Vec<i16> = audio
            .bytes
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(samples, vec![0, 10_000]);

        // Off: the same chunk passes through raw.
        settings.studio.mic_effects = false;
        let mut session = StudioSession::new(&settings, scenes).unwrap();
        session
            .registry_mut()
            .register("backdrop", Box::new(backdrop_source([0, 0, 0, 255], 64, 64)));
        let (sink, shared, _) = SharedSink::new();
        session.add_sink(Box::new(sink));
        session.step(0, Some(&chunk)).unwrap();
        let audio = shared
            .lock()
            .unwrap()
            .iter()
            .find(|p| p.kind == PacketKind::Audio)
            .cloned()
            .expect("an audio packet");
        let samples: Vec<i16> = audio
            .bytes
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(samples, vec![100, 10_000]);
    }

    #[test]
    fn the_shared_upscaling_hook_drives_the_output_geometry() {
        let scenes = studio_scene();
        let mut settings = EngineSettings::default();
        settings.studio.upscale_target = Some(240);
        let mut session = StudioSession::new(&settings, scenes).unwrap();
        assert_eq!(
            (session.encoder_config().width, session.encoder_config().height),
            (240, 240),
            "the encoder follows the shared upscale plan"
        );
        session
            .registry_mut()
            .register("backdrop", Box::new(backdrop_source([9, 8, 7, 255], 64, 64)));
        let result = session.step(0, None).unwrap();
        assert_eq!((result.canvas.width, result.canvas.height), (240, 240));
        assert_eq!(result.canvas.pixel(120, 120), [9, 8, 7, 255]);
    }

    #[test]
    fn effect_tuning_follows_the_ai_switch() {
        let scenes = SceneSet::default_set();
        let mut settings = EngineSettings::default();
        settings.ai_enabled = false;
        let mut session = StudioSession::new(&settings, scenes).unwrap();
        // AI off: nothing is proposed and nothing changes.
        assert_eq!(session.tune_effects("tune", "ctx").unwrap(), ai::Suggestion::None);
        assert_eq!(session.camera_effects(), &CameraEffects::default());
        assert_eq!(session.mic_effects(), &MicEffects::default());
        // An assist that proposes still reaches the effects.
        let suggestion = session
            .tune_effects_with(&FixedAssist(ai::Suggestion::SetMicGainDb(60)), "tune", "ctx")
            .unwrap();
        assert_eq!(suggestion, ai::Suggestion::SetMicGainDb(60));
        assert_eq!(session.mic_effects().gain_db_tenths, 60);
        // Invalid parameters are refused before they land.
        assert!(session
            .set_camera_effects(CameraEffects {
                exposure: 9.0,
                ..CameraEffects::default()
            })
            .is_err());
        assert_eq!(session.camera_effects().exposure, 1.0);
    }

    #[test]
    fn timecode_follows_the_capture_rate() {
        let scenes = SceneSet::default_set();
        let mut settings = EngineSettings::default();
        // Non-drop regardless of the hardware present.
        settings.studio.sdi_timecode = false;
        let session = StudioSession::new(&settings, scenes).unwrap();
        let tc = session.timecode_at(0).unwrap();
        assert_eq!(tc.format(), "00:00:00.00");
        let tc = session.timecode_at(1_000).unwrap();
        assert_eq!(tc.format(), "00:00:01.00");
        assert_eq!(tc.to_frames(30).unwrap(), 30);
        let tc = session.timecode_at(3_661_000).unwrap();
        assert_eq!(tc.format(), "01:01:01.00");
        assert!(session.sdi.get().is_none());
        let devices = session.sdi();
        assert!(std::ptr::eq(devices, session.sdi.get().unwrap()));
    }

    #[test]
    fn session_construction_refuses_bad_inputs() {
        let mut settings = EngineSettings::default();
        settings.studio.fps = 0;
        assert!(StudioSession::new(&settings, SceneSet::default_set()).is_err());
        // Any positive rate works: the old 5..=60 ceiling is gone, so the
        // rates it refused - 4 fps - and the ones beyond it - 240 fps - are
        // admitted with no product ceiling.
        settings.studio.fps = 4;
        assert!(StudioSession::new(&settings, SceneSet::default_set()).is_ok());
        settings.studio.fps = 240;
        assert!(StudioSession::new(&settings, SceneSet::default_set()).is_ok());
        settings.studio.fps = 30;
        let mut scenes = SceneSet::default_set();
        scenes.scenes[0].width = 1_921;
        assert!(StudioSession::new(&settings, scenes).is_err());
        // An empty scene set is refused too.
        assert!(StudioSession::new(
            &settings,
            SceneSet {
                scenes: Vec::new(),
                active: 0
            }
        )
        .is_err());
    }

    /// A source that loses its device: it fails for a while and then comes
    /// back.
    struct FlakySource {
        failures: u32,
        color: [u8; 4],
    }

    impl sources::FrameSource for FlakySource {
        fn read_frame(&mut self) -> R<Option<Frame>> {
            if self.failures > 0 {
                self.failures -= 1;
                return Err("The capture device is gone".into());
            }
            Ok(Some(Frame::solid(self.color, 64, 64, 0)))
        }
    }

    #[test]
    fn a_source_that_loses_its_device_is_skipped_until_it_comes_back() {
        let scenes = studio_scene();
        let mut session = StudioSession::new(&EngineSettings::default(), scenes).unwrap();
        session.registry_mut().register(
            "backdrop",
            Box::new(FlakySource {
                failures: 1,
                color: [9, 8, 7, 255],
            }),
        );
        // The step skips the layer that lost its device instead of failing.
        let result = session.step(0, None).unwrap();
        assert_eq!(result.video_kind, PacketKind::Config);
        // The source comes back and the layer returns with it.
        let result = session.step(33, None).unwrap();
        assert_eq!(result.canvas.pixel(0, 0), [9, 8, 7, 255]);
    }

    #[test]
    fn a_source_that_keeps_failing_is_reported() {
        let scenes = studio_scene();
        let mut session = StudioSession::new(&EngineSettings::default(), scenes).unwrap();
        session.registry_mut().register(
            "backdrop",
            Box::new(FlakySource {
                failures: 100,
                color: [9, 8, 7, 255],
            }),
        );
        // The attempts before the last one skip the layer.
        for step in 0..SOURCE_LOST_ATTEMPTS {
            assert!(session.step(u64::from(step) * 33, None).is_ok());
        }
        // The attempt after that reports the loss.
        let fault = match session.step(u64::from(SOURCE_LOST_ATTEMPTS) * 33, None) {
            Ok(_) => panic!("the loss is reported"),
            Err(fault) => fault,
        };
        assert!(fault.contains("device"), "the loss is named: {fault}");
    }

    #[test]
    fn the_picture_buffer_goes_back_into_the_ring() {
        let scenes = studio_scene();
        let mut session = StudioSession::new(&EngineSettings::default(), scenes).unwrap();
        session.registry_mut().register(
            "backdrop",
            Box::new(backdrop_source([9, 8, 7, 255], 64, 64)),
        );
        session.step(0, None).unwrap();
        session.step(33, None).unwrap();
        // The buffer the packet carried is back in the ring, so the next
        // step draws on the same memory instead of a fresh one.
        let lease = session
            .pictures
            .lease_free(std::time::Duration::from_millis(50))
            .expect("a picture buffer is free");
        let frame = lease.frame().expect("the buffer carries the last picture");
        assert_eq!((frame.width, frame.height), (64, 64));
        assert_eq!(frame.bgra.len(), 64 * 64 * 4);
        assert_eq!(frame.pixel(0, 0), [9, 8, 7, 255]);
    }

    #[test]
    fn the_load_entry_builds_a_session_from_the_data_folder() {
        // Whatever the data folder holds, the session builds: either the
        // persisted collection or the fresh fallback.
        let session = StudioSession::load(&EngineSettings::default()).unwrap();
        assert!(session.scenes().validate().is_ok());
        assert!(session.scenes().active_scene().is_some());
    }

    #[test]
    fn live_16bit_broadcast_filter_preset_and_motion_graphics_lower_third_render_onto_program() {
        let mut settings = EngineSettings::default();
        settings.studio.upscale_target = None;
        let mut scenes = SceneSet::default_set();
        scenes.scenes[0].width = 160;
        scenes.scenes[0].height = 96;
        scenes.scenes[0].layers.push(scene::Layer::full_canvas(
            "Backdrop",
            SourceSpec {
                kind: SourceKind::Color,
                id: "bg".into(),
            },
            160,
            96,
        ));
        let mut session = StudioSession::new(&settings, scenes).unwrap();
        session
            .registry_mut()
            .register("bg", Box::new(backdrop_source([40, 120, 200, 255], 160, 96)));
        session.video_processing_mut().filter_preset = "noir".into();
        session.video_processing_mut().overlay_lower_third = "LIVE BROADCAST | Disc Library Studio".into();

        let step = session.step(0, None).unwrap();
        let top = step.canvas.pixel(4, 4);
        assert!(
            top[0].abs_diff(top[1]) <= 2 && top[1].abs_diff(top[2]) <= 2,
            "noir FilterChain must desaturate color backdrop, got {top:?}"
        );
        let mut cyan_accent_pixels = 0usize;
        for y in 64..94 {
            for x in 4..40 {
                let px = step.canvas.pixel(x, y);
                if px[0] > 160 && px[1] > 150 && px[2] < 100 {
                    cyan_accent_pixels += 1;
                }
            }
        }
        assert!(
            cyan_accent_pixels > 16,
            "motion_graphics lower-third cyan accent bar must composite onto program canvas, got {cyan_accent_pixels} px"
        );
    }

    #[test]
    fn studio_video_processing_fill_preserves_aspect_and_crops_unlike_stretch() {
        // 96x64 (3:2) source with left 16px red, middle 64px green, right 16px blue.
        let mut src = Frame::new(96, 64, 0);
        for y in 0..64u32 {
            for x in 0..96u32 {
                let bgra = if x < 16 {
                    [0, 0, 255, 255]
                } else if x < 80 {
                    [0, 255, 0, 255]
                } else {
                    [255, 0, 0, 255]
                };
                src.set_pixel(x, y, bgra);
            }
        }

        let mut proc_fill = StudioVideoProcessing::default();
        proc_fill.output_size = Some((64, 64));
        proc_fill.scaling_mode = "fill".into();
        let fill_plan = proc_fill.planned_scale_geometry(96, 64).unwrap();
        assert_eq!((fill_plan.output_width, fill_plan.output_height), (64, 64));
        assert_eq!((fill_plan.scaled_width, fill_plan.scaled_height), (96, 64));
        assert_eq!((fill_plan.crop_x, fill_plan.crop_y), (16, 0));
        assert!(fill_plan.preserves_aspect_ratio);

        let filled = scale_bgra_frame_with_plan(&src, fill_plan, "lanczos").unwrap();
        assert_eq!(filled.pixel(2, 32), [0, 255, 0, 255]);
        assert_eq!(filled.pixel(61, 32), [0, 255, 0, 255]);

        let mut proc_stretch = StudioVideoProcessing::default();
        proc_stretch.output_size = Some((64, 64));
        proc_stretch.scaling_mode = "stretch".into();
        let stretch_plan = proc_stretch.planned_scale_geometry(96, 64).unwrap();
        assert_eq!((stretch_plan.crop_x, stretch_plan.crop_y), (0, 0));
        assert!(!stretch_plan.preserves_aspect_ratio);

        let stretched = scale_bgra_frame_with_plan(&src, stretch_plan, "lanczos").unwrap();
        assert!(stretched.pixel(2, 32)[2] > 200);
        assert!(stretched.pixel(61, 32)[0] > 200);
    }
}
