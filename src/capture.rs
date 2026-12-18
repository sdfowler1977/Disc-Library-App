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
pub fn start_capture(_source: &CaptureSource, _out: PathBuf, _fps: u32) -> R<CaptureHandle> {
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
#[cfg(windows)]
pub fn start_capture(source: &CaptureSource, out: PathBuf, fps: u32) -> R<CaptureHandle> {
    let s = disc_os_ffi::capture_win::CaptureSource {
        id: source.id.clone(),
        label: source.label.clone(),
        hwnd: source.hwnd,
    };
    let h = disc_os_ffi::capture_win::start_capture(
        &s,
        out,
        fps,
        bgra_to_nv12,
        resample_stereo_i16,
        qpc_delta_to_hns,
        tag_captured_mp4,
    )?;
    let stop = h.stop.clone();
    let started = h.started;
    let frames = h.frames.clone();
    let _output = h._output.clone();
    let inner = h.worker;
    let worker = thread::spawn(move || -> R<CaptureSummary> {
        let res = match inner {
            Some(j) => j.join().map_err(|_| "Capture worker panicked".to_string())??,
            None => return Err("Capture already stopped".into()),
        };
        Ok(CaptureSummary {
            output: res.output,
            frames: res.frames,
            duration_ms: res.duration_ms,
            backend: res.backend,
        })
    });
    Ok(CaptureHandle { stop, started, frames, _output, worker: Some(worker) })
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
