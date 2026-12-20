// Stream capture: DXGI Desktop Duplication (D3D11) + WASAPI Audio Loopback
// + Windows Media Foundation H.264/AAC MP4 SinkWriter with QPC wall-clock A/V sync.

use crate::disc::R;
use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc,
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
    pub fn stop(mut self) -> R<CaptureSummary> {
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
pub fn qpc_delta_to_hns(delta_ticks: i64, freq: i64) -> i64 {
    if delta_ticks <= 0 || freq <= 0 {
        return 0;
    }
    ((delta_ticks as i128 * 10_000_000) / (freq as i128)) as i64
}

#[cfg(not(windows))]
pub fn list_sources() -> Vec<CaptureSource> {
    vec![CaptureSource {
        id: "screen:0".into(),
        label: "Primary Display".into(),
        hwnd: 0,
    }]
}

#[cfg(not(windows))]
pub fn start_capture_with(
    _source: &CaptureSource,
    _out: PathBuf,
    _video: disc_os_ffi::encode_settings::VideoEncodeSettings,
    _audio: Vec<disc_os_ffi::encode_settings::AudioTrackSettings>,
    _cfr: bool,
) -> R<CaptureHandle> {
    Err("DXGI/WASAPI stream capture requires Windows".into())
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
pub fn start_capture_with(
    source: &CaptureSource,
    out: PathBuf,
    video: VideoEncodeSettings,
    audio: Vec<AudioTrackSettings>,
    cfr: bool,
) -> R<CaptureHandle> {
    use disc_os_ffi::capture_win as ffi;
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
    let stop_c = stop.clone();
    let frames_c = frames.clone();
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
        let freq = ffi::qpc_freq();
        let qpc_start = ffi::qpc_now();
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

            // A constant frame rate recording stamps each picture from its
            // index and the frame rate, so the timeline is deterministic and
            // a reader can reconstruct the whole recording from the frame
            // rate alone; a variable frame rate recording stamps each picture
            // from the wall clock instead.
            let now_hns = qpc_delta_to_hns(ffi::qpc_now() - qpc_start, freq);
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

            // Drain WASAPI loopback audio (resampled to 48 kHz stereo i16) and keep locked to QPC wall-clock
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
            let spent = tick.elapsed();
            if spent < frame_interval {
                thread::sleep(frame_interval - spent);
            }
        }

        sink.finalize()?;
        // Tag audio track with ISO 639-2 language code via mp4_mux
        tag_captured_mp4(&out_c);
        Ok(ffi::CaptureSummary {
            output: out_c,
            frames: v_idx,
            duration_ms: start_time.elapsed().as_millis() as u64,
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
    Ok(CaptureHandle { stop, started: Instant::now(), frames, _output: out, worker: Some(worker) })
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
