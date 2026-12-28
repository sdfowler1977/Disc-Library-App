//! Source selection and input measurements for the Studio recording host.
use super::{output_geometry, EncoderConfig, Packetizer, StudioSession, KEY_INTERVAL_SECONDS};
use crate::hw_encoder_tuning::{PictureFormat, QualityLadder, RateStep};
use crate::screen_capture::{
    analysis::{analyze_frame, trim_region, AudioChunk, VisualKind},
    automation::AutomationPolicy,
    config::{EngineSettings, GuidedInput, MonitorFocus},
    frame::{Frame, Rect, R},
};
use disc_os_ffi::capture_devices::{self as devices, WindowInfo};

/// Foreground identity beats title hints. The desktop shell and our own
/// controls must never win because they happen to occupy more pixels.
fn preferred_window<'a>(
    windows: &'a [WindowInfo],
    foreground: &str,
    tape: bool,
) -> Option<&'a WindowInfo> {
    windows
        .iter()
        .filter_map(|w| {
            let title = w.title.trim().to_lowercase();
            if !w.visible
                || w.pid == std::process::id()
                || w.bounds.width < 160
                || w.bounds.height < 90
                || title.is_empty()
                || matches!(
                    title.as_str(),
                    "program manager"
                        | "task switching"
                        | "desktop"
                        | "click to do"
                        | "task manager"
                )
            {
                return None;
            }
            let deck = [
                "vhs",
                "vcr",
                "analog capture",
                "video capture",
                "tape deck",
                "digitizer",
            ]
            .iter()
            .any(|hint| title.contains(hint));
            if tape && !deck {
                return None;
            }
            let playing = [
                "game",
                "podcast",
                "stream",
                "player",
                "playing",
                "browser",
                "live",
                "video",
                "watch",
                "youtube",
                "twitch",
                "chrome",
                "firefox",
                "microsoft edge",
                "steam",
            ]
            .iter()
            .any(|hint| title.contains(hint));
            Some((
                (
                    w.title == foreground,
                    playing,
                    u64::from(w.bounds.width) * u64::from(w.bounds.height),
                ),
                w,
            ))
        })
        .max_by_key(|(rank, _)| *rank)
        .map(|(_, w)| w)
}

pub fn window(tape: bool) -> Option<u64> {
    let foreground = devices::active_window_info()
        .map(|v| v.0)
        .unwrap_or_default();
    preferred_window(&devices::enumerate_windows(), &foreground, tape).map(|w| w.id)
}

pub(super) fn select_display(settings: &mut EngineSettings) {
    if settings.automation.grab && matches!(settings.guided, None | Some(GuidedInput::Screen)) {
        settings.basic.focus = window(false)
            .map(MonitorFocus::Window)
            .unwrap_or(MonitorFocus::Primary);
        settings.basic.capture_region = None;
        settings.basic.region_mode = "manual".into();
    }
}

/// Use a short window of observations, so a repeated frame between two
/// updates (e.g. 24 fps playback on a 60 Hz display) does not reset the start.
#[derive(Default)]
pub(super) struct Probe {
    previous: Option<Frame>,
    observations: std::collections::VecDeque<(u64, Rect)>,
}

impl Probe {
    pub(super) fn observe(
        &mut self,
        settings: &EngineSettings,
        frame: Frame,
        sound: bool,
    ) -> Option<Rect> {
        let analysis = analyze_frame(&frame, self.previous.as_ref(), None);
        let active = sound || (analysis.visual != VisualKind::Black && analysis.motion_energy >= 2);
        let now = frame.pts_ms;
        let full = Rect::new(0, 0, frame.width, frame.height);
        let region = if settings.automation.crop && analysis.visual != VisualKind::Black {
            trim_region(
                &frame,
                full,
                settings.basic.black_luma,
                settings.basic.min_area_fraction,
            )
            .unwrap_or(full)
        } else {
            full
        };
        let interval = self
            .previous
            .as_ref()
            .map_or(0, |p| now.saturating_sub(p.pts_ms));
        self.previous = Some(frame);
        let gap = (3000 / settings.studio.fps.max(1) as u64)
            .max(500)
            .max(interval.saturating_mul(3));
        if settings.automation.start {
            self.observations
                .retain(|(pts, _)| now.saturating_sub(*pts) <= gap);
            if !active {
                return None;
            }
        }
        self.observations.push_back((now, region));
        let needed = AutomationPolicy::from_basic(&settings.basic).start_streak as usize;
        if self.observations.len() < needed {
            return None;
        }
        // Union the active areas. Trim only edges black in every sample,
        // expanding odd extents into a bar instead of clipping picture data.
        let mut x = region.x;
        let mut y = region.y;
        let mut right = x + region.width as i32;
        let mut bottom = y + region.height as i32;
        for (_, r) in &self.observations {
            x = x.min(r.x);
            y = y.min(r.y);
            right = right.max(r.x + r.width as i32);
            bottom = bottom.max(r.y + r.height as i32);
        }
        let width = (((right - x) as u32 + 1) & !1).min(full.width & !1);
        let height = (((bottom - y) as u32 + 1) & !1).min(full.height & !1);
        Some(Rect::new(
            x.min((full.width - width) as i32),
            y.min((full.height - height) as i32),
            width,
            height,
        ))
    }
}

impl StudioSession {
    /// Resolve the recording geometry before any writer, replay or stream
    /// sees a packet. All sinks must share the same exact dimensions.
    pub(super) fn apply_guidance(
        &mut self,
        settings: &mut EngineSettings,
        crop: Option<Rect>,
        key_seconds: u32,
    ) -> R<()> {
        let scene = self.scenes.active_scene().ok_or("No active scene")?;
        let full = Rect::new(0, 0, scene.width, scene.height);
        self.crop = crop.filter(|r| *r != full);
        let picture = self.crop.unwrap_or(full);
        let auto = &settings.automation;
        if settings.guided.as_ref().is_some_and(GuidedInput::is_tape) {
            self.video_processing.tbc_enabled = true;
            self.video_processing.tbc_line_lock = "standard".into();
            self.video_processing.deinterlace_mode = "yadif".into();
            self.video_processing.dropout_concealment = true;
        }
        if auto.upscale {
            let floor = settings
                .studio
                .upscale_target
                .unwrap_or(0)
                .max(settings.studio.output_height)
                .max(1080);
            settings.studio.upscale_target = Some(floor);
            self.video_processing.output_size = None;
        }
        let (width, height) = match self.video_processing.output_size {
            Some(size) => size,
            None => output_geometry(
                picture.width,
                picture.height,
                settings.studio.upscale_target,
            )?,
        };
        if auto.calculate {
            let format = PictureFormat::new(width, height, settings.studio.fps);
            settings.studio.video_bitrate_kbps = QualityLadder::default()
                .target_bitrate_kbps(RateStep::Maximum, format)
                .max(1500);
            settings.studio.audio_bitrate_kbps = 320;
            for track in &mut settings.studio.audio_tracks {
                if track.codec.eq_ignore_ascii_case("aac") {
                    track.bitrate_kbps = track.bitrate_kbps.max(320);
                }
            }
        }
        self.settings = settings.clone();
        self.encoder = EncoderConfig::from_settings(&settings.studio, width, height)?;
        self.packetizer = Packetizer::new(
            self.encoder,
            if key_seconds == 0 {
                KEY_INTERVAL_SECONDS
            } else {
                key_seconds
            },
        )?;
        Ok(())
    }
}

/// Independent, linked-stereo gain envelopes. Silence never drives the gain
/// up. Attenuation is fast and recovery gradual to avoid pumping over speech.
#[derive(Default)]
pub(super) struct Level {
    gain: Option<f64>,
}

impl Level {
    pub(super) fn balance(&mut self, chunk: &mut AudioChunk, target_db: f64) {
        let db = f64::from(chunk.rms_dbfs_tenths()) / 10.0;
        if db < -48.0 || chunk.channels == 0 || chunk.sample_rate == 0 {
            return;
        }
        let peak = chunk
            .samples
            .iter()
            .map(|s| s.unsigned_abs())
            .max()
            .unwrap_or(0)
            .max(1);
        let limit = 30000.0 / f64::from(peak);
        let target = 10.0f64.powf((target_db - db) / 20.0).min(8.0).min(limit);
        let mut gain = self.gain.unwrap_or(target).min(limit);
        let tau = if target < gain { 0.015 } else { 0.45 };
        let alpha = 1.0 - (-1.0 / (tau * f64::from(chunk.sample_rate))).exp();
        for frame in chunk.samples.chunks_mut(chunk.channels as usize) {
            gain += (target - gain) * alpha;
            for sample in frame {
                *sample = (f64::from(*sample) * gain).round() as i16;
            }
        }
        self.gain = Some(gain);
    }

    /// Floating-point counterpart to [`Level::balance`] for mixer-scale
    /// (`[-32768.0, 32768.0]`) `f64` buffers, preserving full 24-bit+ precision.
    pub(super) fn balance_f64(
        &mut self,
        samples: &mut [f64],
        channels: u16,
        sample_rate: u32,
        target_db: f64,
    ) {
        if samples.is_empty() || channels == 0 || sample_rate == 0 {
            return;
        }
        let sum_sq: f64 = samples.iter().map(|&s| s * s).sum();
        let rms = (sum_sq / samples.len() as f64).sqrt();
        if rms < 0.5 {
            return;
        }
        let db = 20.0 * (rms / 32768.0).log10();
        if db < -48.0 {
            return;
        }
        let peak = samples
            .iter()
            .fold(0.0f64, |m, &s| m.max(s.abs()))
            .max(1.0);
        let limit = 30000.0 / peak;
        let target = 10.0f64.powf((target_db - db) / 20.0).min(8.0).min(limit);
        let mut gain = self.gain.unwrap_or(target).min(limit);
        let tau = if target < gain { 0.015 } else { 0.45 };
        let alpha = 1.0 - (-1.0 / (tau * f64::from(sample_rate))).exp();
        for frame in samples.chunks_mut(channels as usize) {
            gain += (target - gain) * alpha;
            for sample in frame {
                *sample *= gain;
            }
        }
        self.gain = Some(gain);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::screen_capture::studio::SceneSet;

    #[test]
    fn guided_source_excludes_own_hidden_and_small_windows() {
        let window = |id, title: &str| WindowInfo {
            id,
            title: title.to_owned(),
            pid: 0,
            bounds: devices::CaptureRect::new(0, 0, 640, 480),
            visible: true,
            monitor_index: Some(0),
        };
        let windows = [
            WindowInfo {
                pid: std::process::id(),
                ..window(1, "Recording")
            },
            WindowInfo {
                visible: false,
                ..window(2, "Game")
            },
            window(3, "Live podcast"),
            window(4, "Racing"),
            window(5, "VHS preview"),
            WindowInfo {
                bounds: devices::CaptureRect::new(5, 5, 12, 12),
                ..window(6, "Game")
            },
        ];
        assert_eq!(preferred_window(&windows, "Racing", false).unwrap().id, 4);
        assert_eq!(
            preferred_window(&windows, "Recording", false).unwrap().id,
            3
        );
        assert_eq!(preferred_window(&windows, "Racing", true).unwrap().id, 5);
        assert!(preferred_window(&windows[..2], "Game", false).is_none());
    }

    #[test]
    fn guided_probe_waits_for_motion_or_sound_and_preserves_each_edge() {
        let mut settings = EngineSettings::default();
        settings.automation.start = true;
        settings.automation.crop = true;
        for (l, t, r, b) in [
            (8, 0, 0, 0),
            (0, 6, 0, 0),
            (0, 0, 4, 0),
            (0, 0, 0, 8),
            (8, 4, 6, 2),
        ] {
            let mut probe = Probe::default();
            let picture = |i: u64, value: u8| {
                let mut f = Frame::solid([0, 0, 0, 255], 64, 48, i * 33);
                for y in t..48 - b {
                    for x in l..64 - r {
                        f.set_pixel(x, y, [value, value, value, 255]);
                    }
                }
                f
            };
            for i in 0..8 {
                assert!(probe.observe(&settings, picture(i, 80), false).is_none());
            }
            assert!(probe.observe(&settings, picture(8, 120), false).is_none());
            assert!(probe.observe(&settings, picture(9, 80), false).is_none());
            assert_eq!(
                probe.observe(&settings, picture(10, 120), false),
                Some(Rect::new(l as i32, t as i32, 64 - l - r, 48 - t - b))
            );
        }
        let mut probe = Probe::default();
        for i in 0..3 {
            let f = Frame::solid([0, 0, 0, 255], 64, 48, i * 40);
            assert_eq!(probe.observe(&settings, f, true).is_some(), i == 2);
        }
    }

    #[test]
    fn guided_professional_automation_preserves_manual_settings_and_resolution_floor() {
        use crate::settings_registry::{Mode, SettingValue, SettingsRegistry};
        let mut registry = SettingsRegistry::new();
        registry.set_mode(Mode::Professional);
        registry
            .set_user("cap.pro.video_kbps", SettingValue::Int(13137))
            .unwrap();
        registry
            .set_user("capture.auto_upscale", SettingValue::Bool(true))
            .unwrap();
        let mut settings = EngineSettings::default();
        crate::screen_capture::settings::apply_studio(&mut settings, &registry).unwrap();
        let mut scenes = SceneSet::default_set();
        super::super::recorder::resize_active_scene_canvas(&mut scenes, 3840, 2160);
        let mut session = StudioSession::new(&settings, scenes).unwrap();
        session.apply_guidance(&mut settings, None, 2).unwrap();
        assert_eq!(session.encoder_config().height, 2160);
        assert_eq!(settings.studio.video_bitrate_kbps, 13137);
        assert!(!settings.automation.start);
        settings.automation.calculate = true;
        session
            .apply_guidance(&mut settings, Some(Rect::new(0, 0, 640, 480)), 2)
            .unwrap();
        assert_eq!(
            (
                session.encoder_config().width,
                session.encoder_config().height
            ),
            (1440, 1080)
        );
        assert!(settings.studio.video_bitrate_kbps > 13137);
        assert_eq!(settings.studio.audio_bitrate_kbps, 320);
        let tracks = crate::screen_capture::settings::audio_tracks(
            &settings,
            crate::screen_capture::engine::EngineMode::Studio,
        );
        assert_eq!(tracks[0].bitrate_bps, 320_000);
    }
}
