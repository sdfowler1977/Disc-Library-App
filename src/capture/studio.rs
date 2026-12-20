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
//! - `sources`    what a layer can read: screen, window, camera, microphone,
//!                media, SDI or colour - plus the mock and registry seams;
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

#[path = "studio/sources.rs"]
pub mod sources;
#[path = "studio/filters.rs"]
pub mod filters;
#[path = "studio/scene.rs"]
pub mod scene;
#[path = "studio/compositor.rs"]
pub mod compositor;
#[path = "studio/encoder.rs"]
pub mod encoder;
#[path = "studio/stream.rs"]
pub mod stream;
#[path = "studio/sdi.rs"]
pub mod sdi;
#[path = "studio/effects.rs"]
pub mod effects;
#[path = "studio/recorder.rs"]
pub mod recorder;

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
    pub canvas: Frame,
    pub video_kind: PacketKind,
    pub audio_scheduled: bool,
    pub packets_sent: usize,
}

/// The Studio mode session: the persisted settings, the scene collection,
/// the source registry, the packet scheduler and the output sinks. Pure and
/// injectable - no FFI beyond the SDI capability probe - so the whole studio
/// pipeline is testable against mock frames.
pub struct StudioSession {
    settings: EngineSettings,
    scenes: SceneSet,
    registry: SourceRegistry,
    packetizer: Packetizer,
    encoder: EncoderConfig,
    sinks: Vec<Box<dyn PacketSink>>,
    camera_fx: CameraEffects,
    mic_fx: MicEffects,
    model: Option<SrModel>,
    sdi: SdiSurface,
    frames: u64,
    /// The picture buffers the video packets draw from. The session hands a
    /// buffer to the packet and takes it back once the sinks have written
    /// it, so a step does not allocate a fresh full size buffer every time.
    pictures: FrameRing,
    /// How many times in a row each source failed to deliver a picture. A
    /// source that fails once may have been busy; one that keeps failing has
    /// lost its device.
    source_failures: HashMap<String, u32>,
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
        let sdi = SdiSurface::probe(&settings.studio.sdi_device);
        Ok(Self {
            settings: settings.clone(),
            scenes,
            registry: SourceRegistry::new(),
            packetizer,
            encoder,
            sinks: Vec::new(),
            camera_fx: CameraEffects::default(),
            mic_fx: MicEffects::default(),
            model: None,
            sdi,
            frames: 0,
            pictures: FrameRing::new(super::basic::CAPTURE_RING_SLOTS),
            source_failures: HashMap::new(),
        })
    }

    /// The production entry: load the persisted scene collection - falling
    /// back to a fresh set when the file is missing or broken - and build the
    /// session from the persisted settings.
    pub fn load(settings: &EngineSettings) -> R<Self> {
        let scenes = SceneSet::load().unwrap_or_else(|_| SceneSet::default_set());
        Self::new(settings, scenes)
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
        &self.sdi
    }

    /// How many steps this session has rendered.
    pub fn frames(&self) -> u64 {
        self.frames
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

    /// Install the super-resolution model the shared upscaling hook uses -
    /// the same model slot the Basic mode feeds.
    pub fn set_model(&mut self, model: Option<SrModel>) {
        self.model = model;
    }

    /// Attach an output: a recording file, a stream connection or a test
    /// collector. Every sink receives every packet the session schedules.
    pub fn add_sink(&mut self, sink: Box<dyn PacketSink>) {
        self.sinks.push(sink);
    }

    /// The SMPTE timecode one presentation timestamp stands on, at the
    /// session's capture rate. Drop-frame is used when the settings enable
    /// SDI timecode and a timecode-carrying device is present; otherwise the
    /// label is non-drop.
    pub fn timecode_at(&self, pts_ms: u64) -> R<Timecode> {
        let fps = self.settings.studio.fps;
        let frames = pts_ms.saturating_mul(u64::from(fps)) / 1_000;
        let frames = i64::try_from(frames).unwrap_or(i64::MAX);
        let drop_frame = self.settings.studio.sdi_timecode && self.sdi.timecode_available();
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
        let scene = self
            .scenes
            .active_scene()
            .ok_or("The scene set holds no active scene")?;
        // Disjoint field borrows: the resolver reads the registry and the
        // camera parameters while the compositor draws the scene.
        let sources = &mut self.registry;
        let failures = &mut self.source_failures;
        let camera_fx = &self.camera_fx;
        let apply_camera = self.settings.studio.camera_effects;
        let mut resolve = move |spec: &SourceSpec| -> R<Option<Frame>> {
            let Some(source) = sources.get_mut(&spec.id) else {
                return Ok(None);
            };
            // A source that lost its device is skipped, not fatal: the layer
            // comes back when the device does. A source that keeps failing
            // across every attempt is gone, and the step says so.
            let frame = match source.read_frame() {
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
        let canvas = render_scene(scene, pts_ms, &mut resolve)?;
        // The shared upscaling hook: the identical path the Basic mode runs,
        // so a recording and a stream of one scene agree. A canvas that
        // needs no upscale is the canvas itself, so it is handed on as it
        // stands instead of being copied.
        let canvas = match upscale::plan_dimensions(
            canvas.width,
            canvas.height,
            self.settings.studio.upscale_target,
        )? {
            Some(_) => upscale::upscale_frame(
                &canvas,
                self.settings.studio.upscale_target,
                self.model.as_ref(),
            )?,
            None => canvas,
        };

        let kind = self.packetizer.next_video(pts_ms)?;
        // The picture bytes come from the ring. The buffer is handed to the
        // packet and taken back once the sinks have written it, so a step
        // does not allocate a fresh full size buffer every time.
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
        let mut sent = 0;
        for sink in self.sinks.iter_mut() {
            sink.write_packet(&video)?;
            sent += 1;
        }
        // The picture buffer goes back into the ring once the sinks have
        // written the packet, so the next step draws on the same buffer.
        if kind != PacketKind::Config {
            let returned = std::mem::take(&mut video.bytes);
            lease.set_bytes(canvas.width, canvas.height, canvas.pts_ms, returned)?;
        }

        let mut audio_scheduled = false;
        if let Some(chunk) = audio {
            let mut chunk = chunk.clone();
            if self.settings.studio.mic_effects {
                apply_mic_effects(&mut chunk.samples, &self.mic_fx);
            }
            self.packetizer.next_audio(pts_ms)?;
            let packet = Packet {
                kind: PacketKind::Audio,
                pts_ms,
                bytes: audio_packet_bytes(&chunk),
            };
            for sink in self.sinks.iter_mut() {
                sink.write_packet(&packet)?;
                sent += 1;
            }
            audio_scheduled = true;
        }
        self.frames += 1;
        Ok(StudioStepResult {
            canvas,
            video_kind: kind,
            audio_scheduled,
            packets_sent: sent,
        })
    }

    /// Flush and close every sink. Idempotent.
    pub fn finish(&mut self) -> R<()> {
        for sink in self.sinks.iter_mut() {
            sink.finish()?;
        }
        Ok(())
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
}
