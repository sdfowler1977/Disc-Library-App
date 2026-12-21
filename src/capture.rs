// Stream capture: DXGI Desktop Duplication (D3D11) + WASAPI Audio Loopback
// + Windows Media Foundation H.264/AAC MP4 SinkWriter with QPC wall-clock A/V sync.

use crate::disc::R;
use crate::recording_pause::{PauseController, PauseStatus};
use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

#[cfg(windows)]
use disc_os_ffi::encode_settings::{
    cfr_frame_duration_hns, cfr_frame_timestamp_hns, AudioTrackSettings, VideoEncodeSettings,
};

#[derive(Clone, Debug)]
pub struct CaptureSource {
    pub id: String,
    pub label: String,
    pub hwnd: isize,
}

pub struct CaptureHandle {
    stop: Arc<AtomicBool>,
    started: Instant,
    frames: Arc<AtomicU64>,
    pause: Arc<Mutex<PauseController>>,
    _output: PathBuf,
    worker: Option<JoinHandle<R<CaptureSummary>>>,
}

#[derive(Clone, Debug)]
pub struct CaptureSummary {
    pub output: PathBuf,
    pub frames: u64,
    pub duration_ms: u64,
    pub backend: String,
}

impl CaptureHandle {
    pub fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }
    pub fn frames(&self) -> u64 {
        self.frames.load(Ordering::Relaxed)
    }
    pub fn pause_controller(&self) -> Arc<Mutex<PauseController>> {
        self.pause.clone()
    }
    pub fn pause_status(&self) -> R<PauseStatus> {
        self.pause
            .lock()
            .map_err(|_| "The recording pause lock failed".to_string())
            .map(|controller| controller.status())
    }
    pub fn stop(mut self) -> R<CaptureSummary> {
        crate::recording_pause::clear_active(&self.pause);
        self.stop.store(true, Ordering::SeqCst);
        match self.worker.take() {
            Some(j) => j.join().map_err(|_| "Capture worker panicked".to_string())?,
            None => Err("Capture already stopped".into()),
        }
    }
}

/// The capture modes the product offers on the capture page.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CaptureMode {
    /// The direct capture of the selected source.
    Window,
    /// The hands-free recording mode of the capture engine.
    Automatic,
    /// The studio session mode of the capture engine.
    Studio,
}

impl CaptureMode {
    /// The label the mode row shows.
    pub fn label(self) -> &'static str {
        match self {
            CaptureMode::Window => "Window",
            CaptureMode::Automatic => "Automatic",
            CaptureMode::Studio => "Studio",
        }
    }

    /// Every mode, in the order the mode row shows them.
    pub fn all() -> [CaptureMode; 3] {
        [
            CaptureMode::Window,
            CaptureMode::Automatic,
            CaptureMode::Studio,
        ]
    }

    /// The capture engine mode this product mode runs, when it runs one.
    pub fn engine_mode(self) -> Option<crate::screen_capture::engine::EngineMode> {
        match self {
            CaptureMode::Window => None,
            CaptureMode::Automatic => Some(crate::screen_capture::engine::EngineMode::Basic),
            CaptureMode::Studio => Some(crate::screen_capture::engine::EngineMode::Studio),
        }
    }
}

/// A capture the product is running: the direct capture of a source or one
/// of the capture engine's modes.
pub enum ActiveCapture {
    /// The direct capture of the selected source.
    Window(CaptureHandle),
    /// One of the capture engine's modes.
    Engine(crate::screen_capture::engine::CaptureHandle),
}

impl ActiveCapture {
    /// The number of frames captured so far.
    pub fn frames(&self) -> u64 {
        match self {
            ActiveCapture::Window(handle) => handle.frames(),
            ActiveCapture::Engine(handle) => handle.frames(),
        }
    }

    /// How long the capture has been running.
    pub fn elapsed(&self) -> Duration {
        match self {
            ActiveCapture::Window(handle) => handle.elapsed(),
            ActiveCapture::Engine(handle) => handle.elapsed(),
        }
    }

    /// The pause controller shared with this capture's recording sink.
    pub fn pause_controller(&self) -> Arc<Mutex<PauseController>> {
        match self {
            ActiveCapture::Window(handle) => handle.pause_controller(),
            ActiveCapture::Engine(handle) => handle.pause_controller(),
        }
    }

    /// The current pause state and timing.
    pub fn pause_status(&self) -> R<PauseStatus> {
        match self {
            ActiveCapture::Window(handle) => handle.pause_status(),
            ActiveCapture::Engine(handle) => handle.pause_status(),
        }
    }
}

fn wait_until_active(
    pause: &Arc<Mutex<PauseController>>,
    target_ns: u128,
    stop: &AtomicBool,
) -> bool {
    loop {
        if stop.load(Ordering::Relaxed) {
            return true;
        }
        let (paused, now_ns) = match pause.lock() {
            Ok(controller) => (
                controller.is_paused(),
                controller.recorded_duration().as_nanos(),
            ),
            Err(_) => (false, 0),
        };
        if paused {
            thread::sleep(Duration::from_millis(5));
            continue;
        }
        if now_ns >= target_ns {
            return false;
        }
        let wait = (target_ns - now_ns).min(5_000_000).max(200_000) as u64;
        thread::sleep(Duration::from_nanos(wait));
    }
}

fn pause_snapshot(pause: &Arc<Mutex<PauseController>>) -> (bool, bool, Duration) {
    match pause.lock() {
        Ok(mut controller) => {
            let paused = controller.is_paused();
            let resume_key = if paused { false } else { controller.take_resume_keyframe() };
            (paused, resume_key, controller.recorded_duration())
        }
        Err(_) => (false, false, Duration::ZERO),
    }
}

/// Convert BGRA8888 (top-down, w*h*4) to NV12 (Y plane w*h + interleaved UV plane w*h/2).
pub fn bgra_to_nv12(bgra: &[u8], w: usize, h: usize, nv12: &mut [u8]) {
    let y_len = w * h;
    let (y_plane, uv_plane) = nv12.split_at_mut(y_len);
    for y in 0..h {
        let row = y * w * 4;
        let y_row = y * w;
        for x in 0..w {
            let p = row + x * 4;
            let b = bgra[p] as i32;
            let g = bgra[p + 1] as i32;
            let r = bgra[p + 2] as i32;
            let yy = ((66 * r + 129 * g + 25 * b + 128) >> 8) + 16;
            y_plane[y_row + x] = yy.clamp(16, 235) as u8;
        }
        if y % 2 == 0 {
            let uv_row = (y / 2) * w;
            let row2 = (y + 1).min(h - 1) * w * 4;
            for x in (0..w).step_by(2) {
                let p00 = row + x * 4;
                let p01 = row + (x + 1).min(w - 1) * 4;
                let p10 = row2 + x * 4;
                let p11 = row2 + (x + 1).min(w - 1) * 4;
                let b = (bgra[p00] as i32 + bgra[p01] as i32 + bgra[p10] as i32 + bgra[p11] as i32) >> 2;
                let g = (bgra[p00 + 1] as i32 + bgra[p01 + 1] as i32 + bgra[p10 + 1] as i32 + bgra[p11 + 1] as i32) >> 2;
                let r = (bgra[p00 + 2] as i32 + bgra[p01 + 2] as i32 + bgra[p10 + 2] as i32 + bgra[p11 + 2] as i32) >> 2;
                let u = ((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128;
                let v = ((112 * r - 94 * g - 18 * b + 128) >> 8) + 128;
                uv_plane[uv_row + x] = u.clamp(16, 240) as u8;
                uv_plane[uv_row + x + 1] = v.clamp(16, 240) as u8;
            }
        }
    }
}

/// Linearly resample interleaved 16-bit stereo PCM from src_rate Hz to dst_rate Hz.
pub fn resample_stereo_i16(src: &[i16], src_rate: u32, dst_rate: u32) -> Vec<i16> {
    if src.len() < 2 || src_rate == 0 || dst_rate == 0 || src_rate == dst_rate {
        return src.to_vec();
    }
    let src_frames = src.len() / 2;
    let dst_frames = (((src_frames as u64) * (dst_rate as u64) + (src_rate as u64 / 2))
        / (src_rate as u64))
        .max(1) as usize;
    let mut out = Vec::with_capacity(dst_frames * 2);
    let ratio = src_rate as f64 / dst_rate as f64;
    for i in 0..dst_frames {
        let pos = i as f64 * ratio;
        let idx = (pos as usize).min(src_frames - 1);
        let next = (idx + 1).min(src_frames - 1);
        let frac = pos - idx as f64;
        let l = src[idx * 2] as f64 * (1.0 - frac) + src[next * 2] as f64 * frac;
        let r = src[idx * 2 + 1] as f64 * (1.0 - frac) + src[next * 2 + 1] as f64 * frac;
        out.push(l.round().clamp(i16::MIN as f64, i16::MAX as f64) as i16);
        out.push(r.round().clamp(i16::MIN as f64, i16::MAX as f64) as i16);
    }
    out
}

/// Convert QPC tick delta to Media Foundation 100-nanosecond (HNS) units.
#[cfg(test)]
pub fn qpc_delta_to_hns(delta_ticks: i64, freq: i64) -> i64 {
    if delta_ticks <= 0 || freq <= 0 {
        return 0;
    }
    ((delta_ticks as i128 * 10_000_000) / (freq as i128)) as i64
}

#[cfg(not(windows))]
pub fn list_sources() -> Vec<CaptureSource> {
    let monitors = disc_os_ffi::capture_devices::enumerate_monitors();
    if monitors.is_empty() {
        return vec![CaptureSource {
            id: "screen:0".into(),
            label: "Primary Display".into(),
            hwnd: 0,
        }];
    }
    monitors
        .into_iter()
        .map(|m| CaptureSource {
            id: format!("screen:{}", m.index),
            label: m.name,
            hwnd: m.index as isize,
        })
        .collect()
}

fn cfr_slot_time_ns(slot: u64, fps_num: u128, fps_den: u128) -> u128 {
    (u128::from(slot) * 1_000_000_000 * fps_den) / fps_num
}

fn cfr_elapsed_slots(elapsed_ns: u128, fps_num: u128, fps_den: u128) -> u64 {
    ((elapsed_ns * fps_num) / (1_000_000_000 * fps_den)) as u64
}

fn cfr_final_frame_target(elapsed_ns: u128, fps_num: u128, fps_den: u128) -> u64 {
    let denom = 1_000_000_000 * fps_den;
    ((elapsed_ns * fps_num + denom / 2) / denom).max(1) as u64
}

#[cfg(not(windows))]
pub fn start_capture_with_container(
    source: &CaptureSource,
    out: PathBuf,
    video: disc_os_ffi::encode_settings::VideoEncodeSettings,
    audio: Vec<disc_os_ffi::encode_settings::AudioTrackSettings>,
    cfr: bool,
    container: crate::container_recording::RecordingContainer,
    registry: Option<&disc_library::settings_registry::SettingsRegistry>,
) -> R<CaptureHandle> {
    use disc_os_ffi::capture_devices as cd;
    #[cfg(target_os = "linux")]
    let (mut x11_session, rect) = {
        let _display_idx = source.hwnd.max(0) as usize;
        let session = cd::X11CaptureSession::open()?;
        let rect = session.bounds().even();
        (session, rect)
    };
    #[cfg(not(target_os = "linux"))]
    let rect = {
        let monitors = cd::enumerate_monitors();
        if monitors.is_empty() {
            return Err(
                "No X11 display is available for screen capture on Linux (set DISPLAY or run under Xvfb)"
                    .into(),
            );
        }
        let idx = (source.hwnd.max(0) as usize).min(monitors.len() - 1);
        monitors[idx].bounds.even()
    };
    if rect.width < 16 || rect.height < 16 {
        return Err(format!(
            "Display region {}x{} is too small to record",
            rect.width, rect.height
        ));
    }
    let w = rect.width as usize;
    let h = rect.height as usize;
    let fps = video.fps.max(1);
    let kbps = (video.bitrate_bps / 1_000).max(64) as u32;
    let audio_fmt = audio.first().map(|a| (a.sample_rate.max(8_000), (a.channels as usize).clamp(1, 6)));
    let mut opts = crate::container_recording::ContainerEncodeOptions::basic_default(
        container,
        w,
        h,
        (fps, 1),
        kbps,
        audio_fmt,
    );
    if let Some(reg) = registry {
        opts.apply_registry(reg)?;
    }
    opts.container = container;
    opts.cfr = cfr;
    opts.video_codec = crate::container_recording::RecordingVideoCodec::parse(video.codec.as_str())?;
    opts.rate_control = video.rate_control.as_str().to_owned();
    if video.keyframe_interval_frames > 0 {
        opts.keyframe_interval_frames = video.keyframe_interval_frames;
    }
    let (fps_num, fps_den) = (u128::from(opts.fps.0.max(1)), u128::from(opts.fps.1.max(1)));

    let out_c = crate::container_recording::with_container_extension(&out, container);
    let mut sink = crate::container_recording::ContainerMediaSink::create(&out_c, opts)?;

    let stop = Arc::new(AtomicBool::new(false));
    let frames = Arc::new(AtomicU64::new(0));
    let pause = Arc::new(Mutex::new(PauseController::new()));
    let stop_c = stop.clone();
    let frames_c = frames.clone();
    let pause_c = pause.clone();
    let out_worker = out_c.clone();

    let worker = thread::spawn(move || -> R<CaptureSummary> {
        let start_time = Instant::now();
        let min_frame_us = ((1_000_000 * fps_den) / fps_num).max(1_000) as u64;
        let min_frame_ns = ((1_000_000_000 * fps_den) / fps_num).max(1_000_000);
        let mut count = 0u64;
        let mut audio_emitted = 0u64;
        let (a_rate, a_ch) = audio_fmt.unwrap_or((0, 0));

        let mut grab_fitted = |pts_ms: u64| -> R<Vec<u8>> {
            #[cfg(target_os = "linux")]
            let (gw, gh, bgra) = x11_session.capture_region_bgra(rect)?;
            #[cfg(not(target_os = "linux"))]
            let (gw, gh, bgra) = cd::capture_region_bgra(rect)?;
            if gw == w && gh == h {
                Ok(bgra)
            } else {
                let frame = crate::screen_capture::frame::Frame::from_bgra(
                    gw as u32,
                    gh as u32,
                    pts_ms,
                    bgra,
                )?;
                let fitted = crate::screen_capture::basic::fit_to_encoder(&frame, w as u32, h as u32)?;
                Ok(fitted.bgra)
            }
        };

        let emit_audio_to = |sink: &mut crate::container_recording::ContainerMediaSink,
                             audio_emitted: &mut u64,
                             target_frames: u64| -> R<()> {
            if a_rate > 0 && a_ch > 0 && target_frames > *audio_emitted {
                let delta = (target_frames - *audio_emitted) as usize;
                let silence = vec![0.0f32; delta * a_ch];
                sink.push_audio(&silence)?;
                *audio_emitted = target_frames;
            }
            Ok(())
        };

        if cfr {
            while !stop_c.load(Ordering::Relaxed) {
                if count > 0 {
                    let next_ns = cfr_slot_time_ns(count, fps_num, fps_den);
                    if wait_until_active(&pause_c, next_ns, &stop_c) {
                        break;
                    }
                }
                let (paused, resume_key, active) = pause_snapshot(&pause_c);
                if paused {
                    thread::sleep(Duration::from_millis(5));
                    continue;
                }
                if resume_key {
                    sink.request_keyframe();
                }
                let capture_elapsed = active;
                if count > 0 {
                    let slots_before = cfr_elapsed_slots(capture_elapsed.as_nanos(), fps_num, fps_den);
                    while count < slots_before {
                        sink.push_duplicate_frame()?;
                        count += 1;
                        frames_c.store(count, Ordering::Relaxed);
                    }
                }
                let bgra = grab_fitted(capture_elapsed.as_millis() as u64)?;
                sink.push_bgra(&bgra)?;
                count += 1;
                frames_c.store(count, Ordering::Relaxed);

                let target_audio = ((u128::from(count) * u128::from(a_rate) * fps_den) / fps_num) as u64;
                emit_audio_to(&mut sink, &mut audio_emitted, target_audio)?;
            }

            let final_elapsed = pause_c
                .lock()
                .map(|controller| controller.recorded_duration())
                .unwrap_or_default();
            if count == 0 {
                let bgra = grab_fitted(0)?;
                sink.push_bgra(&bgra)?;
                count = 1;
                frames_c.store(1, Ordering::Relaxed);
            }
            let final_target = cfr_final_frame_target(final_elapsed.as_nanos(), fps_num, fps_den);
            while count < final_target {
                sink.push_duplicate_frame()?;
                count += 1;
                frames_c.store(count, Ordering::Relaxed);
            }
            let target_audio = ((u128::from(count) * u128::from(a_rate) * fps_den) / fps_num) as u64;
            emit_audio_to(&mut sink, &mut audio_emitted, target_audio)?;
        } else {
            let mut pending: Option<(Vec<u8>, u64)> = None;
            let mut last_capture_ns: u128 = 0;

            while !stop_c.load(Ordering::Relaxed) {
                if pending.is_some()
                    && wait_until_active(&pause_c, last_capture_ns + min_frame_ns, &stop_c)
                {
                    break;
                }
                let (paused, resume_key, active) = pause_snapshot(&pause_c);
                if paused {
                    thread::sleep(Duration::from_millis(5));
                    continue;
                }
                if resume_key {
                    sink.request_keyframe();
                }
                let elapsed = active;
                let capture_pts_us = if pending.is_none() {
                    0
                } else {
                    elapsed.as_micros() as u64
                };
                last_capture_ns = elapsed.as_nanos();
                let bgra = grab_fitted(elapsed.as_millis() as u64)?;
                if let Some((prev_bgra, prev_pts_us)) = pending.replace((bgra, capture_pts_us)) {
                    let dur_us = capture_pts_us.saturating_sub(prev_pts_us).max(1_000);
                    sink.push_bgra_vfr(&prev_bgra, prev_pts_us, dur_us)?;
                    count += 1;
                    frames_c.store(count, Ordering::Relaxed);
                    let target_audio =
                        (u128::from(prev_pts_us.saturating_add(dur_us)) * u128::from(a_rate) / 1_000_000) as u64;
                    emit_audio_to(&mut sink, &mut audio_emitted, target_audio)?;
                }
            }

            let end_us = pause_c
                .lock()
                .map(|controller| controller.recorded_duration().as_micros() as u64)
                .unwrap_or_else(|_| start_time.elapsed().as_micros() as u64);
            if pending.is_none() {
                let bgra = grab_fitted(0)?;
                pending = Some((bgra, 0));
            }
            if let Some((last_bgra, last_pts_us)) = pending {
                let dur_us = end_us.saturating_sub(last_pts_us).max(min_frame_us);
                sink.push_bgra_vfr(&last_bgra, last_pts_us, dur_us)?;
                count += 1;
                frames_c.store(count, Ordering::Relaxed);
                let target_audio =
                    (u128::from(last_pts_us.saturating_add(dur_us)) * u128::from(a_rate) / 1_000_000) as u64;
                emit_audio_to(&mut sink, &mut audio_emitted, target_audio)?;
            }
        }

        sink.finish()?;
        let duration_ms = pause_c
            .lock()
            .map(|controller| controller.recorded_duration().as_millis() as u64)
            .unwrap_or_else(|_| start_time.elapsed().as_millis() as u64);
        Ok(CaptureSummary {
            output: out_worker,
            frames: count,
            duration_ms,
            backend: format!("X11 Display Capture + Owned Rust {}", container.label()),
        })
    });

    let handle = CaptureHandle {
        stop,
        started: Instant::now(),
        frames,
        pause,
        _output: out_c,
        worker: Some(worker),
    };
    crate::recording_pause::register_active(&handle.pause);
    Ok(handle)
}

#[cfg(windows)]
pub fn list_sources() -> Vec<CaptureSource> {
    disc_os_ffi::capture_win::list_sources()
        .into_iter()
        .map(|s| CaptureSource { id: s.id, label: s.label, hwnd: s.hwnd })
        .collect()
}
#[cfg(windows)]
fn tag_captured_mp4(path: &std::path::Path) {
    let _ = crate::mp4_mux::tag_mp4_audio_tracks(
        path,
        &[crate::mp4_mux::AudioTrackTag {
            language_iso639_2: "eng".into(),
            is_default: true,
            alternate_group: 1,
        }],
    );
}

/// Start a direct capture of one source, configured from the runtime encode
/// settings and the runtime audio tracks.
///
/// The picture size follows the source; the rate, the frame rate, the rate
/// control, the codec, the keyframe interval and the audio tracks are the
/// runtime settings, carried through uncapped. A constant frame rate
/// recording stamps each picture from its index and the frame rate; a
/// variable frame rate recording stamps each picture as it arrives.
#[cfg(windows)]
pub fn start_capture_with_container(
    source: &CaptureSource,
    out: PathBuf,
    video: VideoEncodeSettings,
    audio: Vec<AudioTrackSettings>,
    cfr: bool,
    container: crate::container_recording::RecordingContainer,
    registry: Option<&disc_library::settings_registry::SettingsRegistry>,
) -> R<CaptureHandle> {
    use disc_os_ffi::capture_win as ffi;
    let out = crate::container_recording::with_container_extension(&out, container);
    if container != crate::container_recording::RecordingContainer::Mp4 {
        let hwnd = source.hwnd;
        let (raw_w, raw_h) = ffi::source_dimensions(hwnd);
        let w = ((raw_w as usize) & !1).max(16);
        let h = ((raw_h as usize) & !1).max(16);
        let fps = video.fps.max(1);
        let kbps = (video.bitrate_bps / 1_000).max(64) as u32;
        let a_fmt = audio
            .first()
            .map(|a| (a.sample_rate.max(8_000), (a.channels as usize).clamp(1, 6)));
        let mut opts = crate::container_recording::ContainerEncodeOptions::basic_default(
            container,
            w,
            h,
            (fps, 1),
            kbps,
            a_fmt,
        );
        if let Some(reg) = registry {
            opts.apply_registry(reg)?;
        }
        opts.container = container;
        opts.cfr = cfr;
        let (fps_num, fps_den) = (u128::from(opts.fps.0.max(1)), u128::from(opts.fps.1.max(1)));
        let mut sink = crate::container_recording::ContainerMediaSink::create(&out, opts)?;
        let stop = Arc::new(AtomicBool::new(false));
        let frames = Arc::new(AtomicU64::new(0));
        let pause = Arc::new(Mutex::new(PauseController::new()));
        let stop_c = stop.clone();
        let frames_c = frames.clone();
        let pause_c = pause.clone();
        let out_c = out.clone();
        let worker = thread::spawn(move || -> R<CaptureSummary> {
            let wasapi = ffi::WasapiLoopback::open();
            let mut bgra = vec![0u8; w * h * 4];
            let min_frame_us = ((1_000_000 * fps_den) / fps_num).max(1_000) as u64;
            let min_frame_ns = ((1_000_000_000 * fps_den) / fps_num).max(1_000_000);
            let start_time = Instant::now();
            let mut v_idx = 0u64;
            if cfr {
                while !stop_c.load(Ordering::Relaxed) {
                    if v_idx > 0 {
                        let next_ns = cfr_slot_time_ns(v_idx, fps_num, fps_den);
                        if wait_until_active(&pause_c, next_ns, &stop_c) {
                            break;
                        }
                    }
                    let (paused, resume_key, active) = pause_snapshot(&pause_c);
                    if paused {
                        if let Some(ref wa) = wasapi {
                            let _ = wa.read_stereo_48k_pcm(resample_stereo_i16);
                        }
                        thread::sleep(Duration::from_millis(5));
                        continue;
                    }
                    if resume_key {
                        sink.request_keyframe();
                    }
                    let capture_elapsed = active;
                    if v_idx > 0 {
                        let slots_before =
                            cfr_elapsed_slots(capture_elapsed.as_nanos(), fps_num, fps_den);
                        while v_idx < slots_before {
                            sink.push_duplicate_frame()?;
                            v_idx += 1;
                            frames_c.store(v_idx, Ordering::Relaxed);
                        }
                    }
                    ffi::capture_window_bgra(hwnd, w as i32, h as i32, &mut bgra)?;
                    sink.push_bgra(&bgra)?;
                    if let Some(ref wa) = wasapi {
                        let pcm = wa.read_stereo_48k_pcm(resample_stereo_i16);
                        if !pcm.is_empty() {
                            sink.push_audio_i16_le(&pcm)?;
                        }
                    }
                    v_idx += 1;
                    frames_c.store(v_idx, Ordering::Relaxed);
                }
                let final_elapsed = pause_c
                    .lock()
                    .map(|controller| controller.recorded_duration())
                    .unwrap_or_default();
                if v_idx == 0 {
                    ffi::capture_window_bgra(hwnd, w as i32, h as i32, &mut bgra)?;
                    sink.push_bgra(&bgra)?;
                    v_idx = 1;
                    frames_c.store(1, Ordering::Relaxed);
                }
                let final_target = cfr_final_frame_target(final_elapsed.as_nanos(), fps_num, fps_den);
                while v_idx < final_target {
                    sink.push_duplicate_frame()?;
                    v_idx += 1;
                    frames_c.store(v_idx, Ordering::Relaxed);
                }
            } else {
                let mut pending: Option<(Vec<u8>, u64)> = None;
                let mut last_capture_ns: u128 = 0;
                while !stop_c.load(Ordering::Relaxed) {
                    if pending.is_some()
                        && wait_until_active(&pause_c, last_capture_ns + min_frame_ns, &stop_c)
                    {
                        break;
                    }
                    let (paused, resume_key, active) = pause_snapshot(&pause_c);
                    if paused {
                        if let Some(ref wa) = wasapi {
                            let _ = wa.read_stereo_48k_pcm(resample_stereo_i16);
                        }
                        thread::sleep(Duration::from_millis(5));
                        continue;
                    }
                    if resume_key {
                        sink.request_keyframe();
                    }
                    let elapsed = active;
                    let capture_pts_us = if pending.is_none() {
                        0
                    } else {
                        elapsed.as_micros() as u64
                    };
                    last_capture_ns = elapsed.as_nanos();
                    ffi::capture_window_bgra(hwnd, w as i32, h as i32, &mut bgra)?;
                    if let Some(ref wa) = wasapi {
                        let pcm = wa.read_stereo_48k_pcm(resample_stereo_i16);
                        if !pcm.is_empty() {
                            sink.push_audio_i16_le(&pcm)?;
                        }
                    }
                    if let Some((prev_bgra, prev_pts_us)) =
                        pending.replace((bgra.clone(), capture_pts_us))
                    {
                        let dur_us = capture_pts_us.saturating_sub(prev_pts_us).max(1_000);
                        sink.push_bgra_vfr(&prev_bgra, prev_pts_us, dur_us)?;
                        v_idx += 1;
                        frames_c.store(v_idx, Ordering::Relaxed);
                    }
                }
                let end_us = pause_c
                    .lock()
                    .map(|controller| controller.recorded_duration().as_micros() as u64)
                    .unwrap_or_else(|_| start_time.elapsed().as_micros() as u64);
                if pending.is_none() {
                    ffi::capture_window_bgra(hwnd, w as i32, h as i32, &mut bgra)?;
                    pending = Some((bgra.clone(), 0));
                }
                if let Some((last_bgra, last_pts_us)) = pending {
                    let dur_us = end_us.saturating_sub(last_pts_us).max(min_frame_us);
                    sink.push_bgra_vfr(&last_bgra, last_pts_us, dur_us)?;
                    v_idx += 1;
                    frames_c.store(v_idx, Ordering::Relaxed);
                }
            }
            sink.finish()?;
            let duration_ms = pause_c
                .lock()
                .map(|controller| controller.recorded_duration().as_millis() as u64)
                .unwrap_or_else(|_| start_time.elapsed().as_millis() as u64);
            Ok(CaptureSummary {
                output: out_c,
                frames: v_idx,
                duration_ms,
                backend: format!("Win32 Capture + WASAPI + Owned Rust {}", container.label()),
            })
        });
        let handle = CaptureHandle {
            stop,
            started: Instant::now(),
            frames,
            pause,
            _output: out,
            worker: Some(worker),
        };
        crate::recording_pause::register_active(&handle.pause);
        return Ok(handle);
    }
    let hwnd = source.hwnd;
    let (raw_w, raw_h) = ffi::source_dimensions(hwnd);
    let w = (raw_w as usize) & !1;
    let h = (raw_h as usize) & !1;
    let mut video = video;
    video.width = w as u32;
    video.height = h as u32;
    let fps = video.fps;

    let stop = Arc::new(AtomicBool::new(false));
    let frames = Arc::new(AtomicU64::new(0));
    let pause = Arc::new(Mutex::new(PauseController::new()));
    let stop_c = stop.clone();
    let frames_c = frames.clone();
    let pause_c = pause.clone();
    let out_c = out.clone();

    let inner = thread::spawn(move || -> R<ffi::CaptureSummary> {
        let _mf = ffi::MfSession::start()?;

        // Use real DXGI Desktop Duplication for monitor capture (hwnd == 0).
        // Use PrintWindow only when the user specifically picked a single window (hwnd != 0).
        let mut dxgi = if hwnd == 0 {
            ffi::DxgiDuplicator::open().ok()
        } else {
            None
        };
        let backend = if dxgi.is_some() {
            "DXGI Desktop Duplication (D3D11) + WASAPI Loopback + Media Foundation H.264/AAC"
        } else if hwnd != 0 {
            "Win32 Window Capture + WASAPI Loopback + Media Foundation H.264/AAC"
        } else {
            "Win32 Display Capture + WASAPI Loopback + Media Foundation H.264/AAC"
        };

        let wasapi = ffi::WasapiLoopback::open();

        // Create Media Foundation MP4 SinkWriter
        let mut sink = ffi::Mp4SinkWriter::create()?;
        sink.enable_hardware_transforms()?;
        sink.open_url(&out_c)?;

        // The encoder is configured from the runtime settings: the rate, the
        // frame rate, the rate control, the codec, the keyframe interval and
        // the audio tracks are all values the user, the environment or the
        // command line chose, carried through uncapped.
        sink.configure_video(&video)?;
        sink.configure_audio_tracks(&audio)?;
        sink.begin_writing()?;

        let mut bgra = vec![0u8; w * h * 4];
        let mut nv12 = vec![0u8; w * h * 3 / 2];
        let frame_dur_hns: i64 = video.frame_duration_hns();
        let frame_interval = Duration::from_nanos(1_000_000_000 / fps as u64);
        let timeout_ms = (1000 / fps).clamp(8, 33);
        let start_time = Instant::now();
        let mut v_idx: u64 = 0;
        let mut last_v_ts: i64 = -1;
        let mut audio_samples_written: u64 = 0;
        let mut have_frame = false;

        // Prime first frame via DXGI before loop so static screens still produce a real frame immediately
        if let Some(ref mut d) = dxgi {
            if let Ok(true) = d.acquire_bgra(100, w, h, &mut bgra) {
                have_frame = true;
            }
        }

        while !stop_c.load(Ordering::Relaxed) {
            let tick = Instant::now();

            if let Some(ref mut d) = dxgi {
                match d.acquire_bgra(timeout_ms, w, h, &mut bgra) {
                    Ok(true) => {
                        have_frame = true;
                    }
                    Ok(false) => {
                        // Screen unchanged during timeout — reuse last DXGI frame if we have one,
                        // or grab one initial frame if desktop has not presented yet.
                        if !have_frame {
                            let _ = ffi::capture_window_bgra(0, w as i32, h as i32, &mut bgra);
                            have_frame = true;
                        }
                    }
                    Err(e) if e == "DXGI_ACCESS_LOST" => {
                        dxgi = ffi::DxgiDuplicator::open().ok();
                    }
                    Err(_) => {}
                }
            } else {
                ffi::capture_window_bgra(hwnd, w as i32, h as i32, &mut bgra)?;
            }

            let (paused, _resume_key, active) = pause_snapshot(&pause_c);
            if !paused {
                // A constant frame rate recording stamps each picture from its
                // index and the frame rate, so the timeline is deterministic and
                // a reader can reconstruct the whole recording from the frame
                // rate alone; a variable frame rate recording stamps each picture
                // from the active wall clock instead.
                let now_hns = (active.as_nanos() / 100) as i64;
                let (v_ts, v_dur) = if cfr {
                    (
                        cfr_frame_timestamp_hns(v_idx, fps),
                        cfr_frame_duration_hns(v_idx, fps),
                    )
                } else {
                    let ts = if v_idx == 0 {
                        0
                    } else {
                        now_hns.max(last_v_ts + 1)
                    };
                    last_v_ts = ts;
                    (ts, frame_dur_hns)
                };

                bgra_to_nv12(&bgra, w, h, &mut nv12);
                sink.write_video(&nv12, v_ts, v_dur)?;

                // Drain WASAPI loopback audio (resampled to 48 kHz stereo i16) and keep locked to the active clock.
                let mut pcm = if let Some(ref wa) = wasapi {
                    wa.read_stereo_48k_pcm(resample_stereo_i16)
                } else {
                    Vec::new()
                };
                let target_samples = ((now_hns.max(0) as u64 + frame_dur_hns as u64) * 48000) / 10_000_000;
                if pcm.is_empty() && audio_samples_written < target_samples {
                    let missing = (target_samples - audio_samples_written).min(48000 / 2) as usize;
                    if missing > 0 {
                        pcm = vec![0u8; missing * 4];
                    }
                }
                if !pcm.is_empty() {
                    let sample_frames = (pcm.len() / 4) as u64;
                    let a_ts = (audio_samples_written * 10_000_000 / 48000) as i64;
                    let a_dur = (sample_frames * 10_000_000 / 48000) as i64;
                    sink.write_audio(&pcm, a_ts, a_dur)?;
                    audio_samples_written += sample_frames;
                }

                v_idx += 1;
                frames_c.store(v_idx, Ordering::Relaxed);
            } else if let Some(ref wa) = wasapi {
                let _ = wa.read_stereo_48k_pcm(resample_stereo_i16);
            }
            let spent = tick.elapsed();
            if spent < frame_interval {
                thread::sleep(frame_interval - spent);
            }
        }

        sink.finalize()?;
        // Tag audio track with ISO 639-2 language code via mp4_mux
        tag_captured_mp4(&out_c);
        let duration_ms = pause_c
            .lock()
            .map(|controller| controller.recorded_duration().as_millis() as u64)
            .unwrap_or_else(|_| start_time.elapsed().as_millis() as u64);
        Ok(ffi::CaptureSummary {
            output: out_c,
            frames: v_idx,
            duration_ms,
            backend: backend.into(),
        })
    });
    let worker = thread::spawn(move || -> R<CaptureSummary> {
        let res = ffi::join_worker(Some(inner))?;
        Ok(CaptureSummary {
            output: res.output,
            frames: res.frames,
            duration_ms: res.duration_ms,
            backend: res.backend,
        })
    });
    let handle = CaptureHandle { stop, started: Instant::now(), frames, pause, _output: out, worker: Some(worker) };
    crate::recording_pause::register_active(&handle.pause);
    Ok(handle)
}



#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bgra_to_nv12_converts_pure_colors() {
        let mut bgra = vec![0u8; 4 * 4 * 4];
        for px in bgra.chunks_exact_mut(4) {
            px[0] = 255;
            px[1] = 255;
            px[2] = 255;
            px[3] = 255;
        }
        let mut nv12 = vec![0u8; 4 * 4 * 3 / 2];
        bgra_to_nv12(&bgra, 4, 4, &mut nv12);
        assert!(nv12[..16].iter().all(|&y| y == 235));
        assert!(nv12[16..].iter().all(|&uv| uv == 128));
    }

    #[test]
    fn resample_stereo_i16_scales_44100_to_48000() {
        // 1 second of 44.1 kHz stereo ramp
        let mut src = Vec::with_capacity(44100 * 2);
        for i in 0..44100 {
            let v = ((i as i32 * 30000 / 44100) - 15000) as i16;
            src.push(v);
            src.push(-v);
        }
        let dst = resample_stereo_i16(&src, 44100, 48000);
        assert_eq!(dst.len(), 48000 * 2);
        // Endpoints and midpoint preserve polarity and magnitude
        assert!((dst[0] - src[0]).abs() <= 2);
        assert!((dst[1] - src[1]).abs() <= 2);
        assert!((dst[dst.len() - 2] - src[src.len() - 2]).abs() <= 10);
    }

    #[test]
    fn qpc_delta_to_hns_exact_wall_clock() {
        assert_eq!(qpc_delta_to_hns(10_000_000, 10_000_000), 10_000_000);
        assert_eq!(qpc_delta_to_hns(30_000_000, 10_000_000), 30_000_000);
        assert_eq!(qpc_delta_to_hns(0, 10_000_000), 0);
    }
}
