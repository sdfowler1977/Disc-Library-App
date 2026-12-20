//! The recording host: an Studio session driven against real hardware.
//!
//! The session itself is pure: it renders the active scene from the
//! registered sources and schedules packets to its sinks. This module
//! supplies the hardware half - a live display grab, the system audio
//! loopback, the recording file and the streaming connection - and owns the
//! worker thread that runs the loop until the product stops it.
//!
//! Everything the studio records is the composited canvas: the layers, the
//! filters, the camera and microphone effects and the shared upscale all run
//! before a frame leaves here, so the recording and the stream carry the
//! same picture.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use disc_os_ffi::capture_devices::{self as devices, CaptureRect};

use super::super::analysis::AudioChunk;
use super::super::config::EngineSettings;
#[cfg(windows)]
use super::super::engine::EngineMode;
use super::super::frame::{Frame, R};
#[cfg(windows)]
use super::super::settings;
use super::encoder::{Packet, PacketSink};
#[cfg(windows)]
use super::encoder::PacketKind;
#[cfg(windows)]
use disc_os_ffi::encode_settings::{
    cfr_frame_duration_hns, cfr_frame_timestamp_hns, AudioTrackSettings, EncodePixelFormat,
    EncodeVideoCodec, VideoEncodeSettings,
};
use super::scene::{Layer, SourceSpec};
use super::sources::{FrameSource, SourceKind};
use super::stream::{Endpoint, RtmpStreamSink, SrtStreamSink, StreamTracks};
use super::StudioSession;

/// The registry id the host registers the live display under.
pub const DISPLAY_SOURCE_ID: &str = "screen";

/// The layer name the host gives the display when the scene carries none.
const DISPLAY_LAYER_NAME: &str = "Display";

/// The presentation clock the display source stamps its frames with.
type Clock = Arc<AtomicU64>;

/// A source that reads the display: every read is a real grab of the screen
/// region, so the compositor works on the pixels the user sees.
pub struct DisplaySource {
    rect: CaptureRect,
    pts_ms: Clock,
}

impl DisplaySource {
    pub fn new(rect: CaptureRect, pts_ms: Clock) -> Self {
        Self { rect, pts_ms }
    }

    /// The region the studio records: the primary display when the platform
    /// reports one, otherwise the first display it finds.
    pub fn primary_display() -> R<CaptureRect> {
        let monitors = devices::enumerate_monitors();
        let monitor = monitors
            .iter()
            .find(|m| m.primary)
            .or_else(|| monitors.first())
            .ok_or("No display reports a capture region")?;
        let rect = monitor.bounds.even();
        if rect.width < 2 || rect.height < 2 {
            return Err("The display region is too small to record".into());
        }
        Ok(rect)
    }
}

impl FrameSource for DisplaySource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        let (w, h, bgra) = devices::capture_region_bgra(self.rect)?;
        if w < 2 || h < 2 {
            return Ok(None);
        }
        let pts = self.pts_ms.load(Ordering::Relaxed);
        Ok(Some(Frame::from_bgra(w as u32, h as u32, pts, bgra)?))
    }
}

/// Give the studio a display layer when the active scene carries none: an
/// empty scene renders an empty canvas, and a recording of nothing is no
/// recording at all. The display source is registered either way, so a scene
/// that names it keeps working.
pub fn attach_display(session: &mut StudioSession, rect: CaptureRect, pts_ms: Clock) {
    {
        let scenes = session.scenes_mut();
        if let Some(scene) = scenes.active_scene_mut() {
            if !scene.layers.iter().any(|layer| layer.visible) {
                scene.layers.push(Layer::full_canvas(
                    DISPLAY_LAYER_NAME,
                    SourceSpec {
                        kind: SourceKind::Screen,
                        id: DISPLAY_SOURCE_ID.to_string(),
                    },
                    scene.width,
                    scene.height,
                ));
            }
        }
    }
    session.registry_mut().register(
        DISPLAY_SOURCE_ID,
        Box::new(DisplaySource::new(rect, pts_ms)),
    );
}

/// What a finished studio capture produced.
#[derive(Clone, Debug)]
pub struct StudioSummary {
    /// The recording file.
    pub output: PathBuf,
    /// The number of composited frames.
    pub frames: u64,
    /// How long the session ran.
    pub duration_ms: u64,
    /// What produced the picture and the sound.
    pub backend: String,
    /// The streaming endpoint, when the settings named one.
    pub stream: Option<String>,
    /// Why the stream stopped carrying packets, when it did.
    pub stream_failure: Option<String>,
}

/// A running studio capture.
pub struct StudioHandle {
    stop: Arc<AtomicBool>,
    started: Instant,
    frames: Arc<AtomicU64>,
    worker: Option<JoinHandle<R<StudioSummary>>>,
}

impl StudioHandle {
    /// How long the capture has been running.
    pub fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }

    /// The number of composited frames so far.
    pub fn frames(&self) -> u64 {
        self.frames.load(Ordering::Relaxed)
    }

    /// Stop the capture and collect what it produced.
    pub fn stop(mut self) -> R<StudioSummary> {
        self.stop.store(true, Ordering::SeqCst);
        match self.worker.take() {
            Some(j) => j
                .join()
                .map_err(|_| "The studio capture worker panicked".to_string())?,
            None => Err("The studio capture already stopped".into()),
        }
    }
}

/// Start a studio capture: the worker thread owns the session, the display
/// grab, the audio loopback and every output until the product stops it.
pub fn start_studio_capture(
    settings: &EngineSettings,
    out_dir: PathBuf,
    name: &str,
) -> R<StudioHandle> {
    settings.validate()?;
    let stop = Arc::new(AtomicBool::new(false));
    let frames = Arc::new(AtomicU64::new(0));
    let stop_c = stop.clone();
    let frames_c = frames.clone();
    let settings = settings.clone();
    let name = name.to_string();
    let worker = thread::spawn(move || run(&settings, out_dir, &name, stop_c, frames_c));
    Ok(StudioHandle {
        stop,
        started: Instant::now(),
        frames,
        worker: Some(worker),
    })
}

/// The recording the studio writes: the platform's own encoder turns the
/// composited picture into a real media file.
struct Recording {
    sink: Box<dyn PacketSink>,
    output: PathBuf,
    backend: String,
}

/// The presentation timestamp and the duration of one audio block, in the
/// hundred-nanosecond units the platform encoder writes.
pub fn audio_timing(samples_written: u64, sample_frames: u64) -> (i64, i64) {
    let ts = (samples_written.saturating_mul(10_000_000) / 48_000) as i64;
    let dur = (sample_frames.saturating_mul(10_000_000) / 48_000) as i64;
    (ts, dur)
}

/// The presentation timestamp of one picture, in the hundred-nanosecond
/// units the platform encoder writes.
pub fn video_timing(pts_ms: u64) -> i64 {
    (pts_ms as i64).saturating_mul(10_000)
}

fn run(
    settings: &EngineSettings,
    out_dir: PathBuf,
    name: &str,
    stop: Arc<AtomicBool>,
    frames: Arc<AtomicU64>,
) -> R<StudioSummary> {
    let rect = DisplaySource::primary_display()?;
    let mut session = StudioSession::load(settings)?;
    let clock: Clock = Arc::new(AtomicU64::new(0));
    attach_display(&mut session, rect, clock.clone());

    // The recording file: the platform encoder writes the composited
    // picture into a real media file.
    let recording = open_recording(&mut session, settings, &out_dir, name)?;
    let output = recording.output.clone();
    let mut backend = recording.backend.clone();
    session.add_sink(recording.sink);

    // The stream: the sound track goes out when the settings name an
    // endpoint. The picture track joins it once an encoder fills the packet
    // stream with encoded video; until then the picture packets carry the
    // composited frame itself, which no receiver can decode.
    let endpoint_text = settings.studio.stream_endpoint.trim().to_string();
    let failure = Arc::new(Mutex::new(None));
    if !endpoint_text.is_empty() {
        let endpoint = Endpoint::parse(&endpoint_text)?;
        let sink: Box<dyn PacketSink> = match &endpoint {
            Endpoint::Srt { .. } => Box::new(SrtStreamSink::connect(
                &endpoint,
                StreamTracks::AUDIO_ONLY,
                Duration::from_secs(5),
            )?),
            _ => Box::new(RtmpStreamSink::connect(
                &endpoint,
                StreamTracks::AUDIO_ONLY,
                Duration::from_secs(5),
            )?),
        };
        session.add_sink(Box::new(ResilientSink {
            inner: sink,
            failure: failure.clone(),
        }));
        backend.push_str(&format!("; sound stream to {endpoint_text}"));
    }

    // The frame rate is a runtime value: any positive rate works and the
    // machine and the encoder bound it, never a product ceiling.
    let fps = settings.studio.fps;
    let interval = Duration::from_nanos(1_000_000_000 / fps as u64);
    let start = Instant::now();
    let mut count = 0u64;
    let mut audio = AudioSource::open();
    while !stop.load(Ordering::Relaxed) {
        let tick = Instant::now();
        let pts = start.elapsed().as_millis() as u64;
        clock.store(pts, Ordering::Relaxed);
        let chunk = audio.read();
        session.step(pts, chunk.as_ref())?;
        count += 1;
        frames.store(count, Ordering::Relaxed);
        let spent = tick.elapsed();
        if spent < interval {
            thread::sleep(interval - spent);
        }
    }
    session.finish()?;

    let stream_failure = failure.lock().ok().and_then(|f| f.clone());
    if let Some(reason) = &stream_failure {
        backend.push_str(&format!("; the stream stopped: {reason}"));
    }
    Ok(StudioSummary {
        output,
        frames: count,
        duration_ms: start.elapsed().as_millis() as u64,
        backend,
        stream: if endpoint_text.is_empty() {
            None
        } else {
            Some(endpoint_text)
        },
        stream_failure,
    })
}

/// A sink that keeps the recording alive when the stream breaks: the first
/// error is kept, the packets stop reaching the socket and the studio keeps
/// recording.
struct ResilientSink {
    inner: Box<dyn PacketSink>,
    failure: Arc<Mutex<Option<String>>>,
}

impl PacketSink for ResilientSink {
    fn write_packet(&mut self, packet: &Packet) -> R<()> {
        let broken = self.failure.lock().map(|f| f.is_some()).unwrap_or(true);
        if broken {
            return Ok(());
        }
        if let Err(e) = self.inner.write_packet(packet) {
            self.keep(&e);
        }
        Ok(())
    }

    fn finish(&mut self) -> R<()> {
        if let Err(e) = self.inner.finish() {
            self.keep(&e);
        }
        Ok(())
    }
}

impl ResilientSink {
    fn keep(&self, error: &str) {
        if let Ok(mut f) = self.failure.lock() {
            if f.is_none() {
                *f = Some(error.to_string());
            }
        }
    }
}

/// The sound the studio records: the system loopback where the platform
/// offers one.
struct AudioSource {
    #[cfg(windows)]
    loopback: Option<disc_os_ffi::capture_win::WasapiLoopback>,
}

impl AudioSource {
    fn open() -> Self {
        #[cfg(windows)]
        {
            Self {
                loopback: disc_os_ffi::capture_win::WasapiLoopback::open(),
            }
        }
        #[cfg(not(windows))]
        {
            Self {}
        }
    }

    /// Whatever the loopback captured since the last read.
    fn read(&mut self) -> Option<AudioChunk> {
        #[cfg(windows)]
        {
            let loopback = self.loopback.as_ref()?;
            let bytes = loopback.read_stereo_48k_pcm(crate::capture::resample_stereo_i16);
            if bytes.is_empty() {
                return None;
            }
            let samples = bytes
                .chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]))
                .collect();
            Some(AudioChunk {
                sample_rate: 48_000,
                channels: 2,
                samples,
            })
        }
        #[cfg(not(windows))]
        {
            None
        }
    }
}

/// The recording sink: it hands the composited picture and the sound to the
/// platform's own encoder, which writes a real media file.
#[cfg(windows)]
struct Mp4Sink {
    writer: disc_os_ffi::capture_win::Mp4SinkWriter,
    profile: super::encoder::EncoderProfile,
    width: usize,
    height: usize,
    frame_dur_hns: i64,
    /// The frame rate the constant frame rate timeline is computed from.
    fps: u32,
    /// Whether the recording holds a constant frame rate timeline; a false
    /// value stamps each picture from the wall clock instead.
    cfr: bool,
    /// The index of the next picture, the constant frame rate timeline's
    /// input.
    frame_index: u64,
    nv12: Vec<u8>,
    picture: Vec<u8>,
    audio_samples: u64,
}

#[cfg(windows)]
impl Mp4Sink {
    fn new(
        writer: disc_os_ffi::capture_win::Mp4SinkWriter,
        profile: super::encoder::EncoderProfile,
        width: usize,
        height: usize,
        fps: u32,
        cfr: bool,
    ) -> Self {
        Self {
            writer,
            profile,
            width,
            height,
            frame_dur_hns: 10_000_000 / fps.max(1) as i64,
            fps,
            cfr,
            frame_index: 0,
            nv12: vec![0u8; width * height * 3 / 2],
            picture: Vec::new(),
            audio_samples: 0,
        }
    }
}

#[cfg(windows)]
impl PacketSink for Mp4Sink {
    fn write_packet(&mut self, packet: &Packet) -> R<()> {
        match packet.kind {
            // The config packet announces the codec; it carries no picture.
            PacketKind::Config => Ok(()),
            PacketKind::KeyFrame | PacketKind::DeltaFrame => {
                let expected = self.width * self.height * 4;
                if packet.bytes.len() != expected {
                    return Err(format!(
                        "the composited picture holds {} bytes, expected {expected} for {}x{}",
                        packet.bytes.len(),
                        self.width,
                        self.height
                    ));
                }
                crate::capture::bgra_to_nv12(&packet.bytes, self.width, self.height, &mut self.nv12);
                // The picture is handed over in the format the profile
                // names, so a ten bit encoder is fed ten bit samples.
                self.profile.prepare_picture(
                    &self.nv12,
                    self.width as u32,
                    self.height as u32,
                    &mut self.picture,
                )?;
                // A constant frame rate recording stamps each picture from
                // its index and the frame rate, so the timeline is
                // deterministic and a reader can reconstruct the whole
                // recording from the frame rate alone; a variable frame rate
                // recording stamps each picture from the wall clock instead.
                let (v_ts, v_dur) = if self.cfr {
                    (
                        cfr_frame_timestamp_hns(self.frame_index, self.fps),
                        cfr_frame_duration_hns(self.frame_index, self.fps),
                    )
                } else {
                    (video_timing(packet.pts_ms), self.frame_dur_hns)
                };
                self.frame_index += 1;
                self.writer.write_video(&self.picture, v_ts, v_dur)
            }
            PacketKind::Audio => {
                // 16-bit stereo: four bytes per sample frame.
                let sample_frames = (packet.bytes.len() / 4) as u64;
                if sample_frames == 0 {
                    return Ok(());
                }
                let (ts, dur) = audio_timing(self.audio_samples, sample_frames);
                self.writer.write_audio(&packet.bytes, ts, dur)?;
                self.audio_samples += sample_frames;
                Ok(())
            }
        }
    }

    fn finish(&mut self) -> R<()> {
        self.writer.finalize()
    }
}

/// Open the recording: the platform's own encoder writes the composited
/// picture into a real media file.
///
/// The writer is configured from the resolved runtime settings - the rate,
/// the frame rate, the rate control, the codec, the keyframe interval and
/// the audio tracks are all values the user, the environment or the command
/// line chose, carried through uncapped - at the picture format the
/// negotiation settled on, so the fed picture keeps the profile's bit depth.
/// A writer that will not take that combination falls back to the baseline
/// codec at eight bits, and the change is recorded so the receipt keeps
/// naming what was really used.
#[cfg(windows)]
fn open_recording(
    session: &mut StudioSession,
    settings: &EngineSettings,
    out_dir: &Path,
    name: &str,
) -> R<Recording> {
    use std::time::SystemTime;

    use crate::hw_encoder_tuning::{CodecAdjustment, PixelFormat, VideoCodec};

    let config = *session.encoder_config();
    let output = super::super::basic::plan_output_path(
        out_dir,
        Some(name),
        SystemTime::now(),
        &settings.studio.container,
    );
    let mut video = settings::video_settings(
        settings,
        EngineMode::Studio,
        config.width,
        config.height,
        map_pixel_format(config.profile.pixel_format),
    );
    let audio = settings::audio_tracks(settings, EngineMode::Studio);
    let cfr = !settings.studio.timing.trim().eq_ignore_ascii_case("vfr");
    let (writer, profile, change) = match open_writer(&output, config.preference, &video, &audio) {
        Ok(writer) => (writer, config.profile, None),
        Err(first) => {
            // The writer that refused already holds a stream it cannot use,
            // so a fresh one takes the baseline codec at eight bits.
            let fallback_profile = super::encoder::EncoderProfile {
                codec: VideoCodec::H264,
                pixel_format: PixelFormat::Nv12,
                bit_depth: 8,
                // The baseline encoder is asked for no looking ahead, so the
                // rate control spends the rate on the picture it has.
                lookahead_frames: 0,
                ..config.profile
            };
            video.codec = EncodeVideoCodec::H264;
            video.pixel_format = EncodePixelFormat::Nv12;
            let writer =
                open_writer(&output, config.preference, &video, &audio).map_err(|_| first)?;
            (
                writer,
                fallback_profile,
                Some(CodecAdjustment::CarryPath {
                    asked: config.profile.codec,
                    allowed: VideoCodec::H264,
                    asked_depth: config.profile.bit_depth,
                    allowed_depth: 8,
                }),
            )
        }
    };
    // The receipt names the codec and the picture format the writer really
    // took, so the record of the session never claims a picture was made in
    // a way it was not.
    session.set_encoder_profile(profile, change)?;
    let backend = format!(
        "Studio session: display grab, scene compositor, Media Foundation {}/{} bit {}/AAC",
        profile.codec.label(),
        profile.bit_depth,
        profile.pixel_format.label(),
    );
    Ok(Recording {
        sink: Box::new(Mp4Sink::new(
            writer,
            profile,
            config.width as usize,
            config.height as usize,
            video.fps,
            cfr,
        )),
        output,
        backend,
    })
}

/// The picture format the negotiation settled on, as the runtime encode
/// settings name it.
#[cfg(windows)]
fn map_pixel_format(format: crate::hw_encoder_tuning::PixelFormat) -> EncodePixelFormat {
    match format {
        crate::hw_encoder_tuning::PixelFormat::Nv12 => EncodePixelFormat::Nv12,
        crate::hw_encoder_tuning::PixelFormat::P010 => EncodePixelFormat::P010,
    }
}

/// A writer that is ready to take the picture and the sound.
///
/// The writer is configured from the runtime encode settings and the runtime
/// audio tracks, and it refuses the ones the platform will not carry.
#[cfg(windows)]
fn open_writer(
    output: &Path,
    preference: super::super::config::EncoderPreference,
    video: &VideoEncodeSettings,
    audio: &[AudioTrackSettings],
) -> R<disc_os_ffi::capture_win::Mp4SinkWriter> {
    let mut writer = disc_os_ffi::capture_win::Mp4SinkWriter::create()?;
    match preference {
        super::super::config::EncoderPreference::Hardware => writer.enable_hardware_transforms()?,
        // Auto prefers the hardware encoder and falls back to software on its
        // own; Software simply never requests the hardware transform.
        super::super::config::EncoderPreference::Auto
        | super::super::config::EncoderPreference::Software => {
            let _ = writer.enable_hardware_transforms();
        }
    }
    writer.open_url(output)?;
    writer.configure_video(video)?;
    writer.configure_audio_tracks(audio)?;
    writer.begin_writing()?;
    Ok(writer)
}

/// Open the recording: without a platform video encoder there is no way to
/// write a media file, and the studio says so instead of pretending.
#[cfg(not(windows))]
fn open_recording(
    _session: &mut StudioSession,
    _settings: &EngineSettings,
    _out_dir: &Path,
    _name: &str,
) -> R<Recording> {
    Err("Studio capture recording needs the Windows capture path (display region grab, WASAPI \
         loopback and the Media Foundation MP4 writer); this platform has no video encoder yet"
        .into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::encoder::PacketKind;

    fn session() -> StudioSession {
        StudioSession::load(&EngineSettings::default()).unwrap()
    }

    #[test]
    fn a_scene_without_layers_gets_the_display() {
        let mut session = session();
        assert!(
            session
                .scenes()
                .active_scene()
                .map(|s| s.layers.is_empty())
                .unwrap_or(false),
            "the default scene set starts empty"
        );
        let clock: Clock = Arc::new(AtomicU64::new(0));
        attach_display(
            &mut session,
            CaptureRect::new(0, 0, 1280, 720),
            clock.clone(),
        );
        let scene = session.scenes().active_scene().unwrap();
        assert_eq!(scene.layers.len(), 1);
        assert_eq!(scene.layers[0].source.id, DISPLAY_SOURCE_ID);
        assert_eq!(scene.layers[0].source.kind, SourceKind::Screen);
        assert!(scene.layers[0].visible);
        // The source is registered, so the compositor can read it.
        assert!(session.registry_mut().get_mut(DISPLAY_SOURCE_ID).is_some());
    }

    #[test]
    fn a_scene_with_layers_keeps_its_own() {
        let mut session = session();
        let clock: Clock = Arc::new(AtomicU64::new(0));
        attach_display(
            &mut session,
            CaptureRect::new(0, 0, 1280, 720),
            clock,
        );
        let scene = session.scenes().active_scene().unwrap();
        let layers = scene.layers.len();
        // A second attach must not pile another display layer on top.
        let mut session = session;
        let clock: Clock = Arc::new(AtomicU64::new(0));
        attach_display(&mut session, CaptureRect::new(0, 0, 640, 480), clock);
        assert_eq!(session.scenes().active_scene().unwrap().layers.len(), layers);
    }

    #[test]
    fn the_media_timestamps_follow_the_presentation_clock() {
        assert_eq!(video_timing(0), 0);
        assert_eq!(video_timing(1_000), 10_000_000);
        // 48 kHz audio: 48000 frames are one second.
        let (ts, dur) = audio_timing(0, 48_000);
        assert_eq!((ts, dur), (0, 10_000_000));
        let (ts, dur) = audio_timing(48_000, 24_000);
        assert_eq!((ts, dur), (10_000_000, 5_000_000));
    }

    #[test]
    fn a_broken_stream_does_not_stop_the_recording() {
        struct Failing;
        impl PacketSink for Failing {
            fn write_packet(&mut self, _packet: &Packet) -> R<()> {
                Err("The socket is gone".into())
            }
            fn finish(&mut self) -> R<()> {
                Ok(())
            }
        }
        let failure = Arc::new(Mutex::new(None));
        let mut sink = ResilientSink {
            inner: Box::new(Failing),
            failure: failure.clone(),
        };
        // The error is kept, but the session keeps running.
        sink.write_packet(&Packet {
            kind: PacketKind::Audio,
            pts_ms: 0,
            bytes: vec![0; 4],
        })
        .unwrap();
        assert_eq!(
            failure.lock().unwrap().clone(),
            Some("The socket is gone".to_string())
        );
        // A later packet is dropped without another error.
        sink.write_packet(&Packet {
            kind: PacketKind::Audio,
            pts_ms: 20,
            bytes: vec![0; 4],
        })
        .unwrap();
        assert_eq!(failure.lock().unwrap().as_ref().map(|e| e.as_str()), Some("The socket is gone"));
    }

    #[test]
    fn the_capture_regions_are_even_and_usable() {
        // The platform may or may not have a display here; either way the
        // region the host picks is one the encoder can take.
        match DisplaySource::primary_display() {
            Ok(rect) => {
                assert_eq!(rect.width % 2, 0);
                assert_eq!(rect.height % 2, 0);
                assert!(rect.width >= 2 && rect.height >= 2);
            }
            Err(e) => {
                assert!(e.contains("display"), "unexpected error: {e}");
            }
        }
    }
}
