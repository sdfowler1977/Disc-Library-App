//! Audio visualization movies. Each video frame is drawn from the decoded
//! samples of one sound file: a waveform band, spectrum bars, a circular
//! spectrum and a scrolling spectrogram. The source sound is written into the
//! container at its own depth, so playback keeps the original quality, and the
//! picture clock keeps sound and picture aligned.

use crate::{
    audio_mastering::Soundtrack,
    media_pipeline::{
        self,
        compute::ComputeTopology,
        h264::{H264EncoderConfig, RateControlMode, RealH264Encoder},
        mp4::{self, AudioTrackSpec, Mp4Writer, PcmDepth},
        rdd36::{Rdd36Encoder, Rdd36Profile},
        types::MemoryPolicy,
        MediaTags,
    },
    scene_transitions::Picture,
    settings_registry::{audio_visualization_settings, validate_descriptor_value, SettingValue},
};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::{
    borrow::Cow,
    collections::VecDeque,
    fs,
    path::{Path, PathBuf},
};

type R<T> = Result<T, String>;

/// The number of spectrum bars drawn across the middle band.
const BARS: usize = 64;
/// The number of spectrogram columns kept for the scrolling display.
const SPEC_COLS: usize = 4096;
/// The number of frequency bands each spectrogram column carries.
const SPEC_BINS: usize = 192;
/// Spectrogram columns per second of sound.
const COLS_PER_SEC: u64 = 25;
/// The lowest frequency the logarithmic frequency scale starts from, in hertz.
const LOG_F0: f64 = 30.0;

fn default_rdd36_profile() -> String {
    "hq".into()
}

fn default_h264_rate_control() -> String {
    "crf".into()
}

fn default_h264_crf() -> u32 {
    18
}

fn default_audio_track_mode() -> String {
    "select".into()
}

fn default_audio_track() -> u32 {
    1
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Options {
    width: u32,
    height: u32,
    fps: u32,
    denominator: u32,
    fft_size: u64,
    smoothing: f64,
    frequency_scale: String,
    colors: String,
    show_title: bool,
    title: String,
    codec: String,
    container: String,
    #[serde(default = "default_rdd36_profile")]
    rdd36_profile: String,
    #[serde(default = "default_h264_rate_control")]
    h264_rate_control: String,
    #[serde(default = "default_h264_crf")]
    h264_crf: u32,
    #[serde(default)]
    h264_bitrate_kbps: u32,
    #[serde(default = "default_audio_track_mode")]
    audio_track_mode: String,
    #[serde(default = "default_audio_track")]
    audio_track: u32,
    #[serde(default)]
    workers: u32,
}

/// Resident working bytes needed for an FFT of length `n` (`hann`, `smoothed`,
/// `scratch_re`, and `scratch_im` in `f64`).
pub(crate) fn fft_working_bytes(n: u64) -> R<u64> {
    n.checked_mul(28)
        .ok_or_else(|| "FFT size working memory overflows addressable memory".into())
}

fn try_vec<T: Clone>(len: usize, value: T, label: &str) -> R<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| format!("Insufficient memory to allocate {label}"))?;
    out.resize(len, value);
    Ok(out)
}

/// A saved operation can tune the render but never select files or redirect a
/// save.
pub(crate) fn validate_options(values: &Map<String, Value>) -> R<()> {
    let descriptors = audio_visualization_settings();
    for (key, value) in values {
        let d = descriptors
            .iter()
            .find(|d| d.key.strip_prefix("audio_visualization.") == Some(key))
            .ok_or_else(|| format!("Unknown audio visualization option {key}"))?;
        let typed = SettingValue::from_json(value, d.kind).map_err(|e| format!("{key}: {e}"))?;
        validate_descriptor_value(d, &typed).map_err(|e| format!("{key}: {e}"))?;
    }
    Ok(())
}

fn extension(path: &Path) -> String {
    path.extension()
        .and_then(|v| v.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
}

/// The named colour schemes a visualization can be drawn with.
struct Palette {
    background: [u8; 3],
    waveform: [u8; 3],
    bars: [u8; 3],
    circular: [u8; 3],
    title: [u8; 3],
    spectrogram: [[u8; 3]; 4],
}

fn palette(name: &str) -> R<Palette> {
    Ok(match name {
        "default" => Palette {
            background: [11, 13, 17],
            waveform: [74, 222, 255],
            bars: [89, 204, 255],
            circular: [158, 120, 255],
            title: [242, 245, 250],
            spectrogram: [
                [2, 3, 5],
                [13, 46, 107],
                [26, 166, 217],
                [235, 250, 255],
            ],
        },
        "ember" => Palette {
            background: [17, 10, 8],
            waveform: [255, 176, 97],
            bars: [255, 122, 69],
            circular: [255, 84, 112],
            title: [252, 240, 232],
            spectrogram: [
                [5, 3, 2],
                [122, 44, 10],
                [255, 140, 66],
                [255, 244, 214],
            ],
        },
        "ocean" => Palette {
            background: [7, 13, 17],
            waveform: [94, 234, 212],
            bars: [56, 189, 248],
            circular: [125, 211, 252],
            title: [232, 246, 250],
            spectrogram: [
                [2, 5, 7],
                [12, 74, 110],
                [56, 189, 248],
                [224, 242, 254],
            ],
        },
        "mono" => Palette {
            background: [12, 12, 12],
            waveform: [235, 235, 235],
            bars: [200, 200, 200],
            circular: [235, 235, 235],
            title: [245, 245, 245],
            spectrogram: [
                [3, 3, 3],
                [80, 80, 80],
                [170, 170, 170],
                [250, 250, 250],
            ],
        },
        other => {
            return Err(format!(
                "Unknown color scheme \"{other}\". Use default, ember, ocean or mono"
            ))
        }
    })
}

fn pack(color: [u8; 3]) -> u32 {
    (u32::from(color[0]) << 16) | (u32::from(color[1]) << 8) | u32::from(color[2])
}

/// Build the 256 entry colour map the spectrogram is painted from.
fn colormap_lut(stops: &[[u8; 3]; 4]) -> Vec<[u8; 3]> {
    (0..256u32)
        .map(|i| {
            let t = i as f32 / 255.0 * (stops.len() - 1) as f32;
            let seg = (t as usize).min(stops.len() - 2);
            let f = t - seg as f32;
            let mix = |a: u8, b: u8| a as f32 + (b as f32 - a as f32) * f;
            [
                mix(stops[seg][0], stops[seg + 1][0]).round() as u8,
                mix(stops[seg][1], stops[seg + 1][1]).round() as u8,
                mix(stops[seg][2], stops[seg + 1][2]).round() as u8,
            ]
        })
        .collect()
}

/// Blend one palette colour into a pixel by `amount` (zero keeps the pixel,
/// one replaces it).
#[inline]
fn blend(dst: u32, color: [u8; 3], amount: f32) -> u32 {
    let a = amount.clamp(0.0, 1.0);
    let dr = ((dst >> 16) & 0xff) as f32;
    let dg = ((dst >> 8) & 0xff) as f32;
    let db = (dst & 0xff) as f32;
    let r = dr + (color[0] as f32 - dr) * a;
    let g = dg + (color[1] as f32 - dg) * a;
    let b = db + (color[2] as f32 - db) * a;
    ((r.round().clamp(0.0, 255.0)) as u32) << 16
        | ((g.round().clamp(0.0, 255.0)) as u32) << 8
        | ((b.round().clamp(0.0, 255.0)) as u32)
}

/// An iterative radix two fast Fourier transform, in place.
fn fft(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two());
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let half = len / 2;
        let step = -2.0 * std::f64::consts::PI / len as f64;
        let (wr, wi) = (step.cos(), step.sin());
        for base in (0..n).step_by(len) {
            let mut cr = 1.0;
            let mut ci = 0.0;
            for k in 0..half {
                let a = base + k;
                let b = a + half;
                let tre = re[b] * cr - im[b] * ci;
                let tim = re[b] * ci + im[b] * cr;
                re[b] = re[a] - tre;
                im[b] = im[a] - tim;
                re[a] += tre;
                im[a] += tim;
                let ncr = cr * wr - ci * wi;
                ci = cr * wi + ci * wr;
                cr = ncr;
            }
        }
        len <<= 1;
    }
}

/// The periodic Hann window of `n` samples.
fn hann_window(n: usize) -> R<Vec<f64>> {
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|_| "Insufficient memory to allocate FFT window".to_string())?;
    for i in 0..n {
        out.push(0.5 * (1.0 - (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos()));
    }
    Ok(out)
}

/// The frequency each of `count` bars listens to, as a window of FFT bins.
///
/// A linear scale spreads the bars evenly across the spectrum. A logarithmic
/// scale spreads them evenly across pitch, which is how music is heard.
fn bar_windows(count: usize, bins: usize, n: usize, rate: u32, log_scale: bool) -> Vec<Vec<usize>> {
    let nyquist = rate as f64 / 2.0;
    (0..count)
        .map(|k| {
            let center = if log_scale {
                let f = LOG_F0 * (nyquist / LOG_F0).powf(k as f64 / (count - 1).max(1) as f64);
                ((f * n as f64 / rate as f64).round() as usize).clamp(1, bins - 1)
            } else {
                (k * (bins - 1) / (count - 1).max(1)).min(bins - 1)
            };
            let lo = center.saturating_sub(1);
            let hi = (center + 1).min(bins - 1);
            (lo..=hi).collect()
        })
        .collect()
}

/// The FFT bin each of `count` spectrogram bands listens to.
fn spectrogram_bins(count: usize, bins: usize, n: usize, rate: u32, log_scale: bool) -> Vec<usize> {
    let nyquist = rate as f64 / 2.0;
    (0..count)
        .map(|j| {
            if log_scale {
                let f = LOG_F0 * (nyquist / LOG_F0).powf(j as f64 / (count - 1).max(1) as f64);
                ((f * n as f64 / rate as f64).round() as usize).clamp(0, bins - 1)
            } else {
                (j * bins / count).min(bins - 1)
            }
        })
        .collect()
}

/// The carried analysis state: the window, the smoothed spectrum and the
/// frequency maps. One of these lives for the whole export.
struct Spectrum {
    n: usize,
    bins: usize,
    hann: Vec<f64>,
    smoothed: Vec<f64>,
    alpha: f64,
    primed: bool,
    bar_windows: Vec<Vec<usize>>,
    spec_bins: Vec<usize>,
    scratch_re: Vec<f64>,
    scratch_im: Vec<f64>,
}

#[derive(Clone, Copy)]
enum AudioSamples<'a> {
    F32(&'a [f32]),
    F64(&'a [f64]),
}

impl<'a> AudioSamples<'a> {
    #[inline]
    fn get(self, index: usize) -> f64 {
        match self {
            Self::F32(s) => f64::from(s[index]),
            Self::F64(s) => s[index],
        }
    }
}

impl Spectrum {
    fn new(opt: &Options, rate: u32, topo: &ComputeTopology) -> R<Spectrum> {
        if opt.fft_size < 64 || !opt.fft_size.is_power_of_two() {
            return Err("Choose an FFT size that is a power of two of at least 64".into());
        }
        let fft_bytes = fft_working_bytes(opt.fft_size)?;
        if !topo.memory.allows(fft_bytes) {
            return Err(format!(
                "FFT size {} requires {} bytes, exceeding active memory budget ceiling of {} bytes",
                opt.fft_size, fft_bytes, topo.memory.resident_ceiling_bytes
            ));
        }
        let n = usize::try_from(opt.fft_size)
            .map_err(|_| "FFT size exceeds addressable memory".to_string())?;
        let log_scale = opt.frequency_scale == "log";
        Ok(Spectrum {
            n,
            bins: n / 2,
            hann: hann_window(n)?,
            smoothed: try_vec(n / 2, 0.0, "FFT spectrum history")?,
            alpha: opt.smoothing,
            primed: false,
            bar_windows: bar_windows(BARS, n / 2, n, rate, log_scale),
            spec_bins: spectrogram_bins(SPEC_BINS, n / 2, n, rate, log_scale),
            scratch_re: try_vec(n, 0.0, "FFT real buffer")?,
            scratch_im: try_vec(n, 0.0, "FFT imaginary buffer")?,
        })
    }

    /// Analyse one frame of sound and return its waveform envelope, its bar
    /// values and its spectrogram column.
    fn frame(
        &mut self,
        samples: AudioSamples<'_>,
        ch: usize,
        total: usize,
        start: usize,
        end: usize,
        w: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut env = vec![0f32; w];
        let mut bars = vec![0f32; BARS];
        let mut col = vec![0f32; SPEC_BINS];

        // The waveform envelope is the peak level of each column of the frame.
        let seg = end.saturating_sub(start);
        if seg > 0 {
            for x in 0..w {
                let a = start + (x as u128 * seg as u128 / w as u128) as usize;
                let b = start + ((x + 1) as u128 * seg as u128 / w as u128) as usize;
                let b = b.max(a + 1).min(start + seg);
                let mut peak = 0f32;
                for at in a..b {
                    let base = at * ch;
                    match samples {
                        AudioSamples::F32(s) => {
                            let mut sum = 0f32;
                            for c in 0..ch {
                                sum += s[base + c];
                            }
                            peak = peak.max((sum / ch as f32).abs());
                        }
                        AudioSamples::F64(s) => {
                            let mut sum = 0f64;
                            for c in 0..ch {
                                sum += s[base + c];
                            }
                            peak = peak.max(((sum / ch as f64).abs()) as f32);
                        }
                    }
                }
                env[x] = peak.min(1.0);
            }
        }

        // The spectrum window mixes the channels and applies the Hann window.
        let (n, bins) = (self.n, self.bins);
        for j in 0..n {
            let at = start + j;
            self.scratch_re[j] = if at < total {
                let base = at * ch;
                let mut sum = 0f64;
                for c in 0..ch {
                    sum += samples.get(base + c);
                }
                sum / ch as f64
            } else {
                0.0
            };
            self.scratch_im[j] = 0.0;
        }
        for j in 0..n {
            self.scratch_re[j] *= self.hann[j];
        }
        fft(&mut self.scratch_re, &mut self.scratch_im);
        // Two over the length compensates the transform and the window, so a
        // full scale sine reads one.
        let norm = 4.0 / n as f64;
        for b in 0..bins {
            let mag = ((self.scratch_re[b] * self.scratch_re[b]
                + self.scratch_im[b] * self.scratch_im[b])
                .sqrt()
                * norm)
                .clamp(0.0, 1.0);
            if self.primed {
                self.smoothed[b] = self.alpha * self.smoothed[b] + (1.0 - self.alpha) * mag;
            } else {
                self.smoothed[b] = mag;
            }
        }
        self.primed = true;

        // The bars and the spectrogram column read the smoothed spectrum. The
        // square root lifts the low bands so music is visible across its range.
        for k in 0..BARS {
            let peak = self.bar_windows[k]
                .iter()
                .map(|&b| self.smoothed[b])
                .fold(0f64, f64::max);
            bars[k] = (peak as f32).sqrt();
        }
        for j in 0..SPEC_BINS {
            col[j] = (self.smoothed[self.spec_bins[j]] as f32).sqrt();
        }
        (env, bars, col)
    }
}

/// The fixed zones of one visualization frame.
struct Layout {
    title_h: u32,
    wave_y1: u32,
    wave_cy: f32,
    wave_half: f32,
    mid_y1: u32,
    cx: u32,
    cy: f32,
    r_out: u32,
    r_in: u32,
    bar_x0: u32,
    bar_x1: u32,
    bar_top: u32,
    bar_bottom: u32,
    bar_max_h: u32,
    title_text: String,
    title_px: i32,
}

fn layout(opt: &Options, w: u32, h: u32, source: &Path) -> Layout {
    let title_h = if opt.show_title {
        (h / 14).clamp(20, 72).min(h / 2)
    } else {
        0
    };
    let rem = h - title_h;
    let wave_min = 8.min(rem / 3).max(1);
    let wave_h = (rem * 32 / 100).max(wave_min).min(rem);
    let after_wave = rem - wave_h;
    let mid_min = 8.min(after_wave / 2).max(1);
    let mid_h = (after_wave * 40 / 100).max(mid_min).min(after_wave);
    let wave_y1 = title_h + wave_h;
    let mid_y1 = wave_y1 + mid_h;
    let title_text = if opt.show_title {
        if !opt.title.trim().is_empty() {
            opt.title.trim().to_string()
        } else {
            Path::new(source)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("Audio")
                .to_string()
        }
    } else {
        String::new()
    };
    let bar_bottom = mid_y1.saturating_sub(4.min(mid_h.saturating_sub(1)));
    let bar_max_h = mid_h
        .saturating_sub(12)
        .max(1)
        .min(bar_bottom.saturating_sub(wave_y1).max(1));
    let bar_x0 = (w * 52 / 100).min(w.saturating_sub(16));
    let bar_x1 = w.saturating_sub(6).max(bar_x0);
    Layout {
        title_h,
        wave_cy: (title_h + wave_y1) as f32 / 2.0,
        wave_half: (wave_h as f32 / 2.0 - 2.0).max(1.0),
        wave_y1,
        mid_y1,
        cx: w / 4,
        cy: (wave_y1 + mid_y1) as f32 / 2.0,
        r_out: ((mid_h / 2).saturating_sub(6)).min(w / 6).max(4),
        r_in: (((mid_h / 2).saturating_sub(6)).min(w / 6).max(4) * 3 / 10).max(2),
        bar_x0,
        bar_x1,
        bar_bottom,
        bar_max_h,
        bar_top: bar_bottom.saturating_sub(bar_max_h).max(wave_y1),
        title_text,
        title_px: ((title_h / 2).max(12).min(title_h.max(9))) as i32,
    }
}

/// Sample one picture across the whole frame, centred and cover scaled, into
/// the `0x00RRGGBB` buffer the visualization draws into.
fn cover_buffer(src: &Picture, w: u32, h: u32, workers: usize) -> Vec<u32> {
    let sw = src.width() as usize;
    let sh = src.height() as usize;
    let scale = (w as f64 / sw as f64).max(h as f64 / sh as f64);
    let origin_x = (sw as f64 * scale - w as f64) / 2.0;
    let origin_y = (sh as f64 * scale - h as f64) / 2.0;
    let pixels = src.samples();
    let pitch = sw * 4;
    let mut out = vec![0u32; w as usize * h as usize];
    crate::projector_window::run_row_bands(&mut out, w as usize, h as usize, workers, |start, band| {
        for (local, row) in band.chunks_exact_mut(w as usize).enumerate() {
            let sy = ((start + local) as f64 + origin_y) / scale;
            let y0 = (sy.floor() as usize).min(sh - 1);
            let y1 = (y0 + 1).min(sh - 1);
            let fy = (sy - sy.floor()) as f32;
            for (x, px) in row.iter_mut().enumerate() {
                let sx = (x as f64 + origin_x) / scale;
                let x0 = (sx.floor() as usize).min(sw - 1);
                let x1 = (x0 + 1).min(sw - 1);
                let fx = (sx - sx.floor()) as f32;
                let weights = [
                    (1.0 - fx) * (1.0 - fy),
                    fx * (1.0 - fy),
                    (1.0 - fx) * fy,
                    fx * fy,
                ];
                let offsets = [
                    y0 * pitch + x0 * 4,
                    y0 * pitch + x1 * 4,
                    y1 * pitch + x0 * 4,
                    y1 * pitch + x1 * 4,
                ];
                let mut r = 0f32;
                let mut g = 0f32;
                let mut b = 0f32;
                for (weight, offset) in weights.iter().zip(offsets) {
                    r += pixels[offset] as f32 * weight;
                    g += pixels[offset + 1] as f32 * weight;
                    b += pixels[offset + 2] as f32 * weight;
                }
                *px = ((r / 257.0).round() as u32) << 16
                    | ((g / 257.0).round() as u32) << 8
                    | ((b / 257.0).round() as u32);
            }
        }
    });
    out
}

/// Paint one visualization frame into the `0x00RRGGBB` buffer.
fn render_frame(
    buf: &mut [u32],
    w: u32,
    h: u32,
    env: &[f32],
    bars: &[f32],
    history: &VecDeque<Vec<f32>>,
    spec_right: &[u32],
    spec_row: &[u32],
    lut: &[[u8; 3]],
    pal: &Palette,
    lay: &Layout,
    workers: usize,
) {
    let title_packed = pack(pal.title);
    crate::projector_window::run_row_bands(buf, w as usize, h as usize, workers, |start, band| {
        for (local, row) in band.chunks_exact_mut(w as usize).enumerate() {
            let y = (start + local) as u32;
            if y < lay.title_h {
                continue;
            }
            if y < lay.wave_y1 {
                // The waveform: a filled envelope around the band centre.
                let dy = (y as f32 - lay.wave_cy).abs();
                for (x, px) in row.iter_mut().enumerate() {
                    let reach = env[x] * lay.wave_half;
                    if dy <= reach {
                        let t = dy / (reach + 0.001);
                        *px = blend(*px, pal.waveform, 0.92 * (1.0 - 0.55 * t));
                    }
                }
            } else if y < lay.mid_y1 {
                // The circular spectrum, drawn radially around its centre.
                let dy = y as f32 - lay.cy;
                let r_out = lay.r_out as f32;
                let r_in = lay.r_in as f32;
                if dy.abs() <= r_out {
                    let dx_max = (r_out * r_out - dy * dy).max(0.0).sqrt();
                    let x_lo = ((lay.cx as f32 - dx_max).floor().max(0.0)) as usize;
                    let x_hi = ((lay.cx as f32 + dx_max).ceil().min((w - 1) as f32)) as usize;
                    for x in x_lo..=x_hi {
                        let dx = x as f32 - lay.cx as f32;
                        let r2 = dx * dx + dy * dy;
                        if r2 > r_out * r_out {
                            continue;
                        }
                        let r = r2.sqrt();
                        let angle = (dy.atan2(dx) + std::f32::consts::TAU) % std::f32::consts::TAU;
                        let k = ((angle / std::f32::consts::TAU) * BARS as f32) as usize;
                        let mag = bars[k.min(BARS - 1)];
                        let r_edge = r_in + mag * (r_out - r_in);
                        if r <= r_edge {
                            let depth = ((r - r_in) / (r_edge - r_in + 0.001)).clamp(0.0, 1.0);
                            let amount = (0.3 + 0.65 * mag * (1.0 - 0.45 * depth)).min(1.0);
                            row[x] = blend(row[x], pal.circular, amount);
                        } else if (r - r_in).abs() < 1.0 {
                            row[x] = blend(row[x], pal.circular, 0.22);
                        }
                    }
                }
                // The spectrum bars, rising from the bottom of the band.
                if y >= lay.bar_top && y <= lay.bar_bottom {
                    let span = (lay.bar_x1 - lay.bar_x0 + 1).max(1);
                    for x in lay.bar_x0..=lay.bar_x1 {
                        let k = (((x - lay.bar_x0) as u64 * BARS as u64) / span as u64)
                            .min(BARS as u64 - 1) as usize;
                        let mag = bars[k];
                        let hgt = mag * lay.bar_max_h as f32;
                        if hgt < 1.0 {
                            continue;
                        }
                        let top = lay.bar_bottom as f32 - hgt;
                        let yy = y as f32;
                        if yy >= top {
                            let depth = ((yy - top) / hgt).clamp(0.0, 1.0);
                            row[x as usize] = blend(row[x as usize], pal.bars, 0.5 + 0.5 * (1.0 - depth));
                        }
                    }
                }
            } else {
                // The scrolling spectrogram: time runs to the left, pitch runs
                // up, and the newest column sits at the right edge.
                let j = spec_row[(y - lay.mid_y1) as usize] as usize;
                for (x, px) in row.iter_mut().enumerate() {
                    let idx = spec_right[x] as usize;
                    let color = history
                        .len()
                        .checked_sub(idx + 1)
                        .and_then(|k| history.get(k))
                        .map(|col| {
                            let v = col[j].clamp(0.0, 1.0);
                            let t = (v.sqrt() * 255.0) as usize;
                            lut[t.min(255)]
                        })
                        .unwrap_or(lut[0]);
                    *px = pack(color);
                }
            }
        }
    });
    if lay.title_h > 0 && !lay.title_text.is_empty() {
        let pad_x = (w / 8).min(8);
        disc_library::ui_font::draw_text(
            buf,
            w as i32,
            h as i32,
            pad_x as i32,
            0,
            w.saturating_sub(pad_x * 2) as i32,
            lay.title_h as i32,
            &lay.title_text,
            lay.title_px,
            true,
            title_packed,
            1,
        );
    }
}

// BT.709 studio range. Average chroma before quantization.
fn planes<T: Copy + Send + Default>(
    p: &Picture,
    workers: usize,
    rows: usize,
    quantize: fn(f64) -> T,
) -> (Vec<T>, Vec<T>, Vec<T>) {
    let w = p.width() as usize;
    let h = p.height() as usize;
    let mut y = vec![T::default(); w * h];
    let mut u = vec![T::default(); w * h / 2 / rows];
    let mut v = vec![T::default(); u.len()];
    let band = (h / rows).div_ceil(workers.max(1)).max(1);
    let samples = p.samples();
    std::thread::scope(|scope| {
        for (((src, ys), us), vs) in samples
            .chunks(4 * w * rows * band)
            .zip(y.chunks_mut(w * rows * band))
            .zip(u.chunks_mut(w / 2 * band))
            .zip(v.chunks_mut(w / 2 * band))
        {
            scope.spawn(move || {
                for (j, (cb, cr)) in us.iter_mut().zip(vs).enumerate() {
                    let base = j / (w / 2) * rows * w + j % (w / 2) * 2;
                    let (mut blue, mut red) = (0., 0.);
                    for r in 0..rows {
                        for i in base + r * w..base + r * w + 2 {
                            let rgb = &src[4 * i..4 * i + 3];
                            let luma = 0.2126 * rgb[0] as f64
                                + 0.7152 * rgb[1] as f64
                                + 0.0722 * rgb[2] as f64;
                            ys[i] = quantize(16. + 219. * luma / 65535.);
                            blue += rgb[2] as f64 - luma;
                            red += rgb[0] as f64 - luma;
                        }
                    }
                    let scale = 112. / (65535. * (2 * rows) as f64);
                    *cb = quantize(128. + scale * blue / 0.9278);
                    *cr = quantize(128. + scale * red / 0.7874);
                }
            });
        }
    });
    (y, u, v)
}

fn planes_420(p: &Picture, workers: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    planes(p, workers, 2, |v| v.round() as u8)
}
fn planes_422(p: &Picture, workers: usize) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
    planes(p, workers, 1, |v| (4. * v).round() as u16)
}

impl Options {
    fn format(&self, output: &Path) -> R<bool> {
        let ext = extension(output);
        if !matches!(ext.as_str(), "mp4" | "mov")
            || (self.container != "auto" && self.container != ext)
        {
            return Err("Choose a .mp4 or .mov filename matching the movie container".into());
        }
        if self.codec == "rdd36" && ext != "mov" {
            return Err("Choose a .mov file for RDD 36 encoding".into());
        }
        Ok(ext == "mov" && self.codec != "h264")
    }

    fn rdd36_profile(&self) -> R<Rdd36Profile> {
        match self.rdd36_profile.as_str() {
            "proxy" => Ok(Rdd36Profile::Proxy),
            "lt" => Ok(Rdd36Profile::Lt),
            "standard" => Ok(Rdd36Profile::Standard),
            "hq" => Ok(Rdd36Profile::Hq),
            "4444" => Ok(Rdd36Profile::Yuv4444),
            "4444_xq" => Ok(Rdd36Profile::Yuv4444Xq),
            other => Err(format!(
                "Unknown RDD 36 profile \"{other}\". Use proxy, lt, standard, hq, 4444 or 4444_xq"
            )),
        }
    }

    fn h264_rate_control(&self) -> R<RateControlMode> {
        let crf = u8::try_from(self.h264_crf)
            .ok()
            .filter(|&v| v <= 51)
            .ok_or("Set H.264 CRF / QP from 0 to 51")?;
        match self.h264_rate_control.as_str() {
            "crf" => Ok(RateControlMode::Crf { crf }),
            "cqp" => Ok(RateControlMode::Cqp { qp: crf }),
            "vbr" => Ok(RateControlMode::Vbr),
            "cbr" => Ok(RateControlMode::Cbr),
            "lossless" => Ok(RateControlMode::Lossless),
            other => Err(format!(
                "Unknown H.264 rate control \"{other}\". Use crf, cqp, vbr, cbr or lossless"
            )),
        }
    }

    fn resolve_workers(&self, topo: &ComputeTopology, rows: usize) -> usize {
        if self.workers > 0 {
            // Honor explicit user-requested worker counts without clamping (R16).
            self.workers as usize
        } else {
            match topo.memory.policy {
                MemoryPolicy::Standard => topo.resolve_workers(0, rows).max(1),
                MemoryPolicy::Performance | MemoryPolicy::Yolo => topo.cpu_cores.max(1),
            }
        }
    }

    fn dimensions(&self) -> R<(u32, u32)> {
        let (w, h) = (self.width, self.height);
        if (w, h) == (0, 0) {
            return Ok((1920, 1080));
        }
        if [w, h].iter().any(|v| !(16..=65534).contains(v) || v % 2 != 0) {
            return Err(
                "Set both movie dimensions to even values from 16 to 65534, or both to 0 for Auto"
                    .into(),
            );
        }
        Ok((w, h))
    }

    fn timeline(&self, total: usize, rate: u32) -> R<u32> {
        if self.fps == 0 || self.denominator == 0 {
            return Err("Frame rate numerator and denominator must be larger than zero".into());
        }
        let frames = (u128::from(total as u64) * u128::from(self.fps)
            + u128::from(rate) * u128::from(self.denominator) - 1)
            / (u128::from(rate) * u128::from(self.denominator));
        u32::try_from(frames.max(1)).map_err(|_| "The sound is too long for the picture clock".into())
    }

    fn ticks(&self, frames: u32, rate: u32) -> u64 {
        ((u128::from(frames) * u128::from(self.denominator) * u128::from(rate)
            + u128::from(self.fps) / 2)
            / u128::from(self.fps)) as u64
    }
}

struct PartialMovie(PathBuf);
impl Drop for PartialMovie {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

enum Encoder {
    Avc(Box<RealH264Encoder>),
    Intra(Rdd36Encoder),
}

/// The sample at which picture `index` begins on the source audio clock.
fn frame_start(index: u32, rate: u32, fps: u32, den: u32, total: usize) -> usize {
    let at = (u128::from(index) * u128::from(rate) * u128::from(den) + u128::from(fps) / 2)
        / u128::from(fps);
    at.min(total as u128) as usize
}

/// Check whether every sample round-trips bit-for-bit through 16-bit integer PCM.
fn fits_pcm16(samples: &[f32]) -> bool {
    samples.iter().all(|&s| {
        let rt = f32::from(PcmDepth::Bits16.quantize(s) as i16) / 32768.0;
        rt.to_bits() == s.to_bits()
    })
}

/// Check whether every sample round-trips bit-for-bit through 24-bit integer PCM.
fn fits_pcm24(samples: &[f32]) -> bool {
    samples.iter().all(|&s| {
        let rt = (f64::from(PcmDepth::Bits24.quantize(s)) / 8_388_608.0) as f32;
        rt.to_bits() == s.to_bits()
    })
}

/// Choose the lossless PCM track encoding that preserves every source sample bit-for-bit.
fn select_pcm_depth(
    source_pcm_bits: Option<u16>,
    source_pcm_float: bool,
    has_f64_samples: bool,
    samples: &[f32],
) -> PcmDepth {
    if has_f64_samples || (source_pcm_float && source_pcm_bits == Some(64)) {
        PcmDepth::Float64
    } else if source_pcm_float {
        PcmDepth::Float32
    } else if source_pcm_bits == Some(16) && fits_pcm16(samples) {
        PcmDepth::Bits16
    } else if source_pcm_bits.map_or(true, |b| b <= 24) && fits_pcm24(samples) {
        PcmDepth::Bits24
    } else {
        PcmDepth::Float32
    }
}

fn pcm_codec_name(depth: PcmDepth) -> &'static str {
    match depth {
        PcmDepth::Bits16 => "sowt",
        PcmDepth::Bits24 => "in24",
        PcmDepth::Bits32 => "in32",
        PcmDepth::Float32 => "fl32",
        PcmDepth::Float64 => "fl64",
    }
}

fn validate_soundtrack(audio: &Soundtrack) -> R<()> {
    let ch = audio.channels;
    if ch == 0
        || audio.samples.is_empty()
        || audio.samples.len() % ch != 0
        || audio.sample_rate == 0
        || audio.samples.iter().any(|s| !s.is_finite())
        || audio.source_f64_samples.as_ref().is_some_and(|s| {
            s.len() != audio.samples.len() || s.iter().any(|v| !v.is_finite())
        })
    {
        return Err("The sound file contains no usable audio".into());
    }
    Ok(())
}

/// Read one sample from `audio` at `(frame, channel)` in full `f64` precision.
#[inline]
fn track_sample_f64(audio: &Soundtrack, frame: usize, channel: usize) -> f64 {
    let idx = frame * audio.channels + channel;
    match audio.source_f64_samples.as_deref() {
        Some(s) => s[idx],
        None => f64::from(audio.samples[idx]),
    }
}

/// Resample one channel at fractional source frame position `pos` using
/// Catmull-Rom cubic interpolation in `f64` precision.
#[inline]
fn sample_track_interpolated(
    audio: &Soundtrack,
    frames: usize,
    channel: usize,
    pos: f64,
) -> f64 {
    if frames == 0 || pos < 0.0 || pos >= frames as f64 {
        return 0.0;
    }
    let i1 = pos.floor() as usize;
    let frac = pos - i1 as f64;
    if frac == 0.0 {
        return track_sample_f64(audio, i1, channel);
    }
    let i0 = i1.saturating_sub(1);
    let i2 = (i1 + 1).min(frames - 1);
    let i3 = (i1 + 2).min(frames - 1);
    let p0 = track_sample_f64(audio, i0, channel);
    let p1 = track_sample_f64(audio, i1, channel);
    let p2 = track_sample_f64(audio, i2, channel);
    let p3 = track_sample_f64(audio, i3, channel);
    let t = frac;
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
}

/// Select one track or mix all decoded tracks in `f64` precision.
fn prepare_audio<'a>(
    tracks: &'a [Soundtrack],
    opt: &Options,
    topo: &ComputeTopology,
) -> R<(Cow<'a, Soundtrack>, u32)> {
    if tracks.is_empty() {
        return Err("The sound file contains no usable audio".into());
    }
    match opt.audio_track_mode.as_str() {
        "select" => {
            let idx = usize::try_from(opt.audio_track)
                .ok()
                .and_then(|v| v.checked_sub(1))
                .ok_or("Choose a 1-based audio track index of at least 1")?;
            let chosen = tracks.get(idx).ok_or_else(|| {
                format!(
                    "Audio track {} is out of range (source has {} audio track{})",
                    opt.audio_track,
                    tracks.len(),
                    if tracks.len() == 1 { "" } else { "s" }
                )
            })?;
            validate_soundtrack(chosen)?;
            Ok((Cow::Borrowed(chosen), opt.audio_track))
        }
        "mix" => {
            if tracks.len() == 1 {
                validate_soundtrack(&tracks[0])?;
                return Ok((Cow::Borrowed(&tracks[0]), 1));
            }
            for tr in tracks {
                validate_soundtrack(tr)?;
            }
            let target_rate = tracks.iter().map(|t| t.sample_rate).max().unwrap_or(48_000);
            let target_channels = tracks.iter().map(|t| t.channels).max().unwrap_or(2);
            let mut target_frames = 0usize;
            for tr in tracks {
                let src_frames = tr.samples.len() / tr.channels;
                let scaled = ((src_frames as u128) * u128::from(target_rate))
                    .div_ceil(u128::from(tr.sample_rate));
                let scaled = usize::try_from(scaled)
                    .map_err(|_| "Combined multi-track sound exceeds addressable memory")?;
                target_frames = target_frames.max(scaled);
            }
            let total_samples = target_frames
                .checked_mul(target_channels)
                .ok_or("Combined multi-track sound exceeds addressable memory")?;
            let any_f64 = tracks.iter().any(|t| {
                t.source_f64_samples.is_some()
                    || (t.source_pcm_float && t.source_pcm_bits == Some(64))
            });
            let any_float = any_f64 || tracks.iter().any(|t| t.source_pcm_float);
            let mix_bytes = (total_samples as u64)
                .checked_mul(12)
                .ok_or("Combined multi-track sound memory overflows addressable memory")?;
            if !topo.memory.allows(mix_bytes) {
                return Err(format!(
                    "Multi-track audio mix requires {mix_bytes} bytes, exceeding active memory budget ceiling of {} bytes",
                    topo.memory.resident_ceiling_bytes
                ));
            }

            let mut mixed_f64 = try_vec(total_samples, 0.0f64, "multi-track mix buffer")?;
            let gain = 1.0 / tracks.len() as f64;
            for tr in tracks {
                let src_frames = tr.samples.len() / tr.channels;
                let src_ch = tr.channels;
                let same_rate = tr.sample_rate == target_rate;
                let rate_ratio = f64::from(tr.sample_rate) / f64::from(target_rate);
                for f in 0..target_frames {
                    let dst_base = f * target_channels;
                    if same_rate {
                        if f >= src_frames {
                            break;
                        }
                        if src_ch == 1 {
                            let s = track_sample_f64(tr, f, 0) * gain;
                            for c in 0..target_channels {
                                mixed_f64[dst_base + c] += s;
                            }
                        } else {
                            let copy_ch = src_ch.min(target_channels);
                            for c in 0..copy_ch {
                                mixed_f64[dst_base + c] += track_sample_f64(tr, f, c) * gain;
                            }
                        }
                    } else {
                        let pos = f as f64 * rate_ratio;
                        if pos >= src_frames as f64 {
                            break;
                        }
                        if src_ch == 1 {
                            let s = sample_track_interpolated(tr, src_frames, 0, pos) * gain;
                            for c in 0..target_channels {
                                mixed_f64[dst_base + c] += s;
                            }
                        } else {
                            let copy_ch = src_ch.min(target_channels);
                            for c in 0..copy_ch {
                                mixed_f64[dst_base + c] +=
                                    sample_track_interpolated(tr, src_frames, c, pos) * gain;
                            }
                        }
                    }
                }
            }

            let mut mixed_f32 = Vec::new();
            mixed_f32
                .try_reserve_exact(total_samples)
                .map_err(|_| "Insufficient memory to allocate mixed audio buffer".to_string())?;
            for &s in &mixed_f64 {
                mixed_f32.push(s as f32);
            }
            let mut out = Soundtrack::new(target_rate, target_channels, mixed_f32);
            out.source_pcm_float = any_float;
            if any_f64 {
                out.source_pcm_bits = Some(64);
                out.source_f64_samples = Some(mixed_f64);
            } else if any_float {
                out.source_pcm_bits = Some(32);
            }
            out.language = *b"und";
            out.name = "Mix".into();
            Ok((Cow::Owned(out), 0))
        }
        other => Err(format!(
            "Unknown audio track mode \"{other}\". Use select or mix"
        )),
    }
}

pub(crate) fn operation(input: &Value) -> R<Value> {
    let mut fields = input
        .as_object()
        .ok_or("Expected an audio visualization request")?
        .clone();
    let output = PathBuf::from(
        fields
            .remove("output")
            .and_then(|v| v.as_str().map(str::to_owned))
            .ok_or("Choose an output movie file")?,
    );
    let source = PathBuf::from(
        fields
            .remove("source")
            .and_then(|v| v.as_str().map(str::to_owned))
            .ok_or("Choose a sound file")?,
    );
    let background = fields
        .remove("background")
        .map(|v| serde_json::from_value::<PathBuf>(v).map_err(|_| "Choose a background image"))
        .transpose()?;
    validate_options(&fields)?;
    let opt: Options = serde_json::from_value(Value::Object(fields)).map_err(|e| e.to_string())?;
    let high = opt.format(&output)?;
    let rdd36_profile = opt.rdd36_profile()?;
    let h264_rate_control = opt.h264_rate_control()?;
    if fs::symlink_metadata(&output).is_ok() {
        return Err(format!("{} already exists", output.display()));
    }

    let media = crate::audio_io::read_media(&source)
        .map_err(|e| format!("{}: {e}", source.display()))?;
    let source_audio_tracks = media.audio.len();
    let topo = media_pipeline::active_topology(false);
    let (prepared_audio, selected_audio_track) = prepare_audio(&media.audio, &opt, &topo)?;
    let audio: &Soundtrack = &prepared_audio;
    let ch = audio.channels;
    let rate = audio.sample_rate;
    let total = audio.samples.len() / ch;
    let frames = opt.timeline(total, rate)?;
    let (w, h) = opt.dimensions()?;
    let pal = palette(&opt.colors)?;

    let pixels = u64::from(w) * u64::from(h);
    let frame_bytes = pixels
        .checked_mul(48)
        .ok_or("Movie dimensions overflow addressable memory")?;
    let fft_bytes = fft_working_bytes(opt.fft_size)?;
    let required_bytes = frame_bytes
        .checked_add(fft_bytes)
        .ok_or("Visualization working memory overflows addressable memory")?;
    if !topo.memory.allows(required_bytes) {
        return Err(format!(
            "Insufficient memory for the selected movie dimensions and FFT size (needs {required_bytes} bytes, ceiling {} bytes)",
            topo.memory.resident_ceiling_bytes
        ));
    }
    let workers = opt.resolve_workers(&topo, h as usize);

    let background_picture = if let Some(path) = &background {
        let data = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Some(
            crate::output_projector::still_picture(path, &data)
                .map_err(|e| format!("{}: {e}", path.display()))?,
        )
    } else {
        None
    };
    let base = match &background_picture {
        Some(picture) => cover_buffer(picture, w, h, workers),
        None => try_vec(pixels as usize, pack(pal.background), "frame background buffer")?,
    };

    let lay = layout(&opt, w, h, &source);
    let spec_h = (h - lay.mid_y1) as usize;
    let spec_right: Vec<u32> = (0..w)
        .map(|x| (((w - 1 - x) as u64) * SPEC_COLS as u64 / w as u64) as u32)
        .collect();
    let spec_row: Vec<u32> = (0..spec_h)
        .map(|local| (((spec_h - 1 - local) as u64 * SPEC_BINS as u64) / spec_h as u64) as u32)
        .collect();
    let lut = colormap_lut(&pal.spectrogram);
    let mut spectrum = Spectrum::new(&opt, rate, &topo)?;

    // The spectrogram scrolls at a fixed column rate, independent of the frame
    // rate, so its time axis matches the sound it shows.
    let samples_per_col = (u64::from(rate) / COLS_PER_SEC).max(1);
    let mut history: VecDeque<Vec<f32>> = VecDeque::new();
    let mut shown: u64 = 0;

    let rounded = ((u64::from(opt.fps) + u64::from(opt.denominator) / 2)
        / u64::from(opt.denominator))
        .max(1) as u32;
    let container = extension(&output);
    let (staged, file) = mp4::open_unique_scratch_file(&output, &container)?;
    let staged = PartialMovie(staged);
    let mut writer =
        Mp4Writer::create_with_file(&staged.0, file, w, h, rounded, &MediaTags::default(), &[])?;
    writer.set_picture_rate(opt.fps, opt.denominator)?;
    writer.set_color_info(1, 1, 1, false);

    // Preserve the soundtrack bit-for-bit: keep 16-bit integer sources at 16
    // bits (`sowt`), 24-bit-compatible integer sources at 24 bits (`in24`),
    // Float32 sources as 32-bit IEEE float (`fl32`), and Float64 sources as
    // 64-bit IEEE float (`fl64`).
    let depth = select_pcm_depth(
        audio.source_pcm_bits,
        audio.source_pcm_float,
        audio.source_f64_samples.is_some(),
        &audio.samples,
    );
    let audio_codec = pcm_codec_name(depth);
    let track_name = if audio.name.trim().is_empty() {
        "Sound"
    } else {
        audio.name.as_str()
    };
    let track_lang = if audio.language == [0, 0, 0] {
        *b"und"
    } else {
        audio.language
    };
    let audio_index = writer.add_audio(AudioTrackSpec::pcm(
        track_name,
        track_lang,
        rate,
        ch as u16,
        depth,
    ));
    if depth == PcmDepth::Float64 {
        if let Some(ref f64_samples) = audio.source_f64_samples {
            writer.write_pcm_samples_f64(audio_index, f64_samples)?;
        } else {
            writer.write_pcm_samples(audio_index, &audio.samples)?;
        }
    } else {
        writer.write_pcm_samples(audio_index, &audio.samples)?;
    }

    let analysis_samples = match audio.source_f64_samples.as_deref() {
        Some(f64_samples) => AudioSamples::F64(f64_samples),
        None => AudioSamples::F32(&audio.samples),
    };

    let width = w as usize;
    let height = h as usize;
    let rdd36_fourcc = rdd36_profile.fourcc();
    let expected_video_fourcc = if high {
        std::str::from_utf8(&rdd36_fourcc).unwrap_or("apch")
    } else {
        "avc1"
    };
    let effective_h264_bitrate = if opt.h264_bitrate_kbps > 0 {
        opt.h264_bitrate_kbps
    } else {
        (u128::from(pixels) * u128::from(rounded) / 4000)
            .clamp(800, u128::from(u32::MAX)) as u32
    };
    let mut encoder = if high {
        let enc = Rdd36Encoder::new(width, height, rdd36_profile)
            .with_fps((opt.fps, opt.denominator));
        writer.set_video_codec(enc.fourcc(), [0; 4], Vec::new());
        Encoder::Intra(enc)
    } else {
        let mut cfg = H264EncoderConfig::new_rational(
            width,
            height,
            opt.fps,
            opt.denominator,
            effective_h264_bitrate,
        );
        cfg.rate_control = h264_rate_control;
        match h264_rate_control {
            RateControlMode::Crf { .. } | RateControlMode::Cqp { .. } => {
                cfg.qp_min = 0;
                cfg.qp_max = 51;
            }
            RateControlMode::Lossless => {
                cfg.qp_min = 0;
            }
            _ => {}
        }
        cfg.color_primaries = Some(1);
        cfg.transfer_characteristics = Some(1);
        cfg.matrix_coefficients = Some(1);
        let enc = RealH264Encoder::with_config(cfg);
        writer.set_video_config(enc.avcc_record());
        Encoder::Avc(Box::new(enc))
    };

    let mut buf = base.clone();
    let mut rgba = try_vec(pixels as usize * 4, 0u16, "frame RGBA buffer")?;
    for index in 0..frames {
        let start = frame_start(index, rate, opt.fps, opt.denominator, total);
        let end = frame_start(index + 1, rate, opt.fps, opt.denominator, total);
        let (env, bars, col) = spectrum.frame(analysis_samples, ch, total, start, end, width);

        let target = (start as u64) / samples_per_col;
        let cap = target.min(shown + 1024);
        while shown < cap {
            history.push_back(col.clone());
            if history.len() > SPEC_COLS {
                history.pop_front();
            }
            shown += 1;
        }

        buf.copy_from_slice(&base);
        render_frame(
            &mut buf,
            w,
            h,
            &env,
            &bars,
            &history,
            &spec_right,
            &spec_row,
            &lut,
            &pal,
            &lay,
            workers,
        );
        for (i, p) in buf.iter().enumerate() {
            rgba[i * 4] = (((p >> 16) & 0xff) as u16) * 257;
            rgba[i * 4 + 1] = (((p >> 8) & 0xff) as u16) * 257;
            rgba[i * 4 + 2] = ((p & 0xff) as u16) * 257;
            rgba[i * 4 + 3] = 0xffff;
        }
        let picture = Picture::new(w, h, rgba)?;
        rgba = try_vec(pixels as usize * 4, 0u16, "frame RGBA buffer")?;
        match &mut encoder {
            Encoder::Avc(enc) => {
                let (y, u, v) = planes_420(&picture, workers);
                let (sample, _) =
                    enc.encode_yuv420p(&topo, &y, &u, &v, opt.ticks(index, 1_000_000), index == 0);
                writer.write_video_sample(&sample.avcc_sample, sample.keyframe)?;
            }
            Encoder::Intra(enc) => {
                let sample = if enc.profile.is_444() {
                    let pixels_16: Vec<[u16; 4]> = picture
                        .samples()
                        .chunks_exact(4)
                        .map(|c| [c[0], c[1], c[2], c[3]])
                        .collect();
                    enc.encode_rgba16_with_alpha_type(&pixels_16, 0)?
                } else {
                    let (y, u, v) = planes_422(&picture, workers);
                    enc.encode_yuv422p10(&y, &u, &v)?
                };
                writer.write_video_sample(&sample, true)?;
            }
        }
    }

    writer.finish()?;
    let tracks = mp4::read_tracks(&staged.0)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("Missing movie picture track")?;
    if video.codec != expected_video_fourcc
        || video.width != w
        || video.height != h
        || video.sizes.len() != frames as usize
        || video.sizes.contains(&0)
        || video.timescale != opt.fps
        || video.duration_ticks != u64::from(frames) * u64::from(opt.denominator)
        || video.sample_durations.iter().any(|&d| d != opt.denominator)
    {
        return Err("Movie picture timing or dimensions changed during export".into());
    }
    let sound = tracks
        .iter()
        .find(|t| t.is_audio())
        .ok_or("Missing movie soundtrack")?;
    if sound.codec != audio_codec
        || sound.sample_rate != rate
        || sound.channels != ch as u16
        || sound.sizes.is_empty()
        || sound.sizes.contains(&0)
        || sound.timescale != rate
        || sound.duration_ticks != total as u64
        || sound.media_start != 0
    {
        return Err("Incomplete movie soundtrack".into());
    }
    // Sound and picture stay aligned: the picture clock rounds the sound up to
    // whole frames, so the two durations may differ by less than one frame.
    let video_us = u128::from(frames) * u128::from(opt.denominator) * 1_000_000 / u128::from(opt.fps);
    let audio_us = u128::from(total as u64) * 1_000_000 / u128::from(rate);
    let frame_us = u128::from(opt.denominator) * 1_000_000 / u128::from(opt.fps);
    if video_us + frame_us + 1 < audio_us || video_us > audio_us + frame_us + 1 {
        return Err("Movie sound and picture drifted apart during export".into());
    }

    let bytes = fs::metadata(&staged.0).map_err(|e| e.to_string())?.len();
    crate::queue::publish(&staged.0, &output)?;
    let bit_depth = if high {
        if rdd36_profile.is_444() {
            12
        } else {
            10
        }
    } else {
        8
    };
    Ok(json!({
        "output":output,"source":source,"frames":frames,"width":w,"height":h,
        "fps":opt.fps,"denominator":opt.denominator,"duration_ms":opt.ticks(frames,1000),
        "codec":if high {"rdd36"} else {"h264"},"bit_depth":bit_depth,
        "rdd36_profile":rdd36_profile.rdd36_key(),
        "h264_rate_control":opt.h264_rate_control,
        "h264_crf":opt.h264_crf,
        "h264_bitrate_kbps":effective_h264_bitrate,
        "container":container,"sample_rate":rate,"channels":ch,
        "audio_samples":total,"audio_track":audio_codec,
        "audio_track_mode":opt.audio_track_mode,
        "selected_audio_track":selected_audio_track,
        "source_audio_tracks":source_audio_tracks,
        "fft_size":opt.fft_size,"frequency_scale":opt.frequency_scale,"colors":opt.colors,
        "background":background.is_some(),"bytes":bytes,"workers":workers}))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_options() -> Options {
        Options {
            width: 64,
            height: 16,
            fps: 30,
            denominator: 1,
            fft_size: 2048,
            smoothing: 0.6,
            frequency_scale: "log".into(),
            colors: "default".into(),
            show_title: true,
            title: "Test".into(),
            codec: "auto".into(),
            container: "auto".into(),
            rdd36_profile: "hq".into(),
            h264_rate_control: "crf".into(),
            h264_crf: 18,
            h264_bitrate_kbps: 0,
            audio_track_mode: "select".into(),
            audio_track: 1,
            workers: 0,
        }
    }

    #[test]
    fn minimum_and_extreme_layouts_stay_within_frame_bounds() {
        let mut opt = test_options();
        let source = Path::new("tone.wav");
        for show_title in [true, false] {
            opt.show_title = show_title;
            for (w, h) in [
                (16, 16),
                (64, 16),
                (16, 64),
                (64, 24),
                (64, 32),
                (64, 48),
                (1920, 1080),
                (65534, 65534),
            ] {
                let lay = layout(&opt, w, h, source);
                assert!(
                    lay.title_h <= lay.wave_y1 && lay.wave_y1 <= lay.mid_y1 && lay.mid_y1 <= h,
                    "{w}x{h} title={show_title}: {} {} {}",
                    lay.title_h,
                    lay.wave_y1,
                    lay.mid_y1
                );
                assert!(
                    lay.bar_x0 <= lay.bar_x1 && lay.bar_x1 < w,
                    "{w}x{h}: bars {}..={}",
                    lay.bar_x0,
                    lay.bar_x1
                );
                assert!(
                    lay.wave_y1 <= lay.bar_top
                        && lay.bar_top <= lay.bar_bottom
                        && lay.bar_bottom <= lay.mid_y1,
                    "{w}x{h}: bar y {}..={} in {}..{}",
                    lay.bar_top,
                    lay.bar_bottom,
                    lay.wave_y1,
                    lay.mid_y1
                );
            }
        }
    }

    #[test]
    fn timeline_accepts_high_and_fractional_frame_rates_without_cap() {
        let mut opt = test_options();
        opt.fps = 300;
        opt.denominator = 1;
        assert_eq!(opt.timeline(44_100, 44_100).unwrap(), 300);

        opt.fps = 1000;
        opt.denominator = 1;
        assert_eq!(opt.timeline(4_410, 44_100).unwrap(), 100);

        opt.fps = 30_000;
        opt.denominator = 1_001;
        assert_eq!(opt.timeline(44_100, 44_100).unwrap(), 30);

        opt.fps = 1;
        opt.denominator = 2;
        assert_eq!(opt.timeline(44_100, 44_100).unwrap(), 1);

        opt.fps = 0;
        opt.denominator = 1;
        assert!(opt.timeline(44_100, 44_100).is_err());

        opt.fps = 30;
        opt.denominator = 0;
        assert!(opt.timeline(44_100, 44_100).is_err());
    }

    #[test]
    fn select_pcm_depth_preserves_float32_float64_and_exact_integer_samples() {
        let pcm16: Vec<f32> = [-32768i16, -1, 0, 1, 32767]
            .into_iter()
            .map(|v| f32::from(v) / 32768.0)
            .collect();
        assert_eq!(
            select_pcm_depth(Some(16), false, false, &pcm16),
            PcmDepth::Bits16
        );
        assert_eq!(
            select_pcm_depth(None, false, false, &pcm16),
            PcmDepth::Bits24
        );

        // A Float32 source always keeps Float32 even on simple sample values.
        assert_eq!(
            select_pcm_depth(Some(32), true, false, &pcm16),
            PcmDepth::Float32
        );
        assert_eq!(
            select_pcm_depth(None, true, false, &pcm16),
            PcmDepth::Float32
        );

        // A Float64 source always keeps Float64 even on simple sample values.
        assert_eq!(
            select_pcm_depth(Some(64), true, true, &pcm16),
            PcmDepth::Float64
        );
        assert_eq!(
            select_pcm_depth(Some(64), true, false, &pcm16),
            PcmDepth::Float64
        );
        assert_eq!(
            select_pcm_depth(None, false, true, &pcm16),
            PcmDepth::Float64
        );
        assert_eq!(pcm_codec_name(PcmDepth::Float64), "fl64");

        // Non-24-bit-grid values (float precision, headroom > 1.0, -0.0) stay Float32.
        for sample in [0.12345679f32, 1.25f32, -1.5f32, 1.0e-9f32, -0.0f32] {
            assert_eq!(
                select_pcm_depth(None, false, false, &[sample]),
                PcmDepth::Float32,
                "sample {sample:?} must stay Float32"
            );
        }
    }

    #[test]
    fn codec_options_use_neutral_rdd36_and_preserve_mov_capability() {
        let mut opt = test_options();
        opt.codec = "rdd36".into();
        assert_eq!(opt.format(Path::new("out.mov")).unwrap(), true);
        let err = opt.format(Path::new("out.mp4")).unwrap_err();
        assert_eq!(err, "Choose a .mov file for RDD 36 encoding");

        opt.codec = "auto".into();
        assert_eq!(opt.format(Path::new("out.mov")).unwrap(), true);
        assert_eq!(opt.format(Path::new("out.mp4")).unwrap(), false);

        opt.codec = "h264".into();
        assert_eq!(opt.format(Path::new("out.mov")).unwrap(), false);
        assert_eq!(opt.format(Path::new("out.mp4")).unwrap(), false);

        let mut valid = Map::new();
        valid.insert("codec".into(), json!("rdd36"));
        assert!(validate_options(&valid).is_ok());

        let mut rejected = Map::new();
        rejected.insert("codec".into(), json!("unknown_codec"));
        assert!(validate_options(&rejected).is_err());
    }

    #[test]
    fn fft_size_has_no_fixed_65536_ceiling_and_honors_memory_budget() {
        let mut valid = Map::new();
        valid.insert("fft_size".into(), json!(131_072));
        assert!(validate_options(&valid).is_ok());

        let mut larger = Map::new();
        larger.insert("fft_size".into(), json!(262_144));
        assert!(validate_options(&larger).is_ok());

        for bad in [32u64, 65, 100_000] {
            let mut m = Map::new();
            m.insert("fft_size".into(), json!(bad));
            assert!(validate_options(&m).is_err(), "fft_size={bad} should be rejected");
        }

        let mut opt = test_options();
        opt.fft_size = 131_072;

        // Fits in an ordinary 32 GiB Standard budget.
        let standard_ok = ComputeTopology::discover_with_memory(
            32 * 1024 * 1024 * 1024,
            None,
            MemoryPolicy::Standard,
            false,
        );
        let spec = Spectrum::new(&opt, 48_000, &standard_ok)
            .expect("131072-point FFT fits in 32 GiB Standard budget");
        assert_eq!(spec.n, 131_072);

        // Refused when working memory exceeds an explicit tight Standard ceiling.
        let tight = ComputeTopology::discover_with_memory(
            32 * 1024 * 1024 * 1024,
            Some(2 * 1024 * 1024),
            MemoryPolicy::Standard,
            false,
        );
        let err = Spectrum::new(&opt, 48_000, &tight)
            .err()
            .expect("131072-point FFT (~3.67 MiB) must be refused under 2 MiB ceiling");
        assert!(err.contains("memory budget ceiling"), "{err}");

        // YOLO mode lifts software budget caps.
        let yolo = ComputeTopology::discover_with_memory(
            32 * 1024 * 1024 * 1024,
            Some(2 * 1024 * 1024),
            MemoryPolicy::Yolo,
            false,
        );
        let spec_yolo = Spectrum::new(&opt, 48_000, &yolo)
            .expect("YOLO mode lifts software FFT budget ceiling");
        assert_eq!(spec_yolo.n, 131_072);
    }

    #[test]
    fn rdd36_profile_h264_rate_control_and_workers_are_configurable_without_clamping() {
        let mut opt = test_options();
        for (name, expected_fourcc) in [
            ("proxy", *b"apco"),
            ("lt", *b"apcs"),
            ("standard", *b"apcn"),
            ("hq", *b"apch"),
            ("4444", *b"ap4h"),
            ("4444_xq", *b"ap4x"),
        ] {
            opt.rdd36_profile = name.into();
            assert_eq!(opt.rdd36_profile().unwrap().fourcc(), expected_fourcc);
        }

        for (mode, crf, expected) in [
            ("crf", 24, RateControlMode::Crf { crf: 24 }),
            ("cqp", 16, RateControlMode::Cqp { qp: 16 }),
            ("vbr", 18, RateControlMode::Vbr),
            ("cbr", 18, RateControlMode::Cbr),
            ("lossless", 0, RateControlMode::Lossless),
        ] {
            opt.h264_rate_control = mode.into();
            opt.h264_crf = crf;
            assert_eq!(opt.h264_rate_control().unwrap(), expected);
        }

        // Explicit user-requested workers are honored without clamping to cpu_cores.
        let std_topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let yolo_topo = ComputeTopology::discover(MemoryPolicy::Yolo, false);
        let explicit = (std_topo.cpu_cores as u32).saturating_mul(3).saturating_add(5);
        opt.workers = explicit;
        assert_eq!(opt.resolve_workers(&std_topo, 16), explicit as usize);
        assert_eq!(opt.resolve_workers(&yolo_topo, 16), explicit as usize);

        // YOLO with automatic workers (0) uses all available CPU cores.
        opt.workers = 0;
        assert_eq!(opt.resolve_workers(&yolo_topo, 1080), yolo_topo.cpu_cores.max(1));
    }

    #[test]
    fn multi_track_select_and_mix_preserve_precision_and_reject_out_of_range() {
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let track1 = Soundtrack::new(44_100, 1, vec![0.5, -0.5, 0.25, -0.25]);
        let f64_samples = vec![
            0.12345678901234566f64,
            -0.23456789012345678f64,
            0.34567890123456789f64,
            -0.45678901234567890f64,
        ];
        let mut track2 = Soundtrack::new(
            48_000,
            2,
            f64_samples.iter().map(|&v| v as f32).collect(),
        );
        track2.source_pcm_float = true;
        track2.source_pcm_bits = Some(64);
        track2.source_f64_samples = Some(f64_samples.clone());
        let tracks = vec![track1, track2];

        let mut opt = test_options();
        opt.audio_track_mode = "select".into();
        opt.audio_track = 1;
        let (sel1, idx1) = prepare_audio(&tracks, &opt, &topo).unwrap();
        assert_eq!(idx1, 1);
        assert_eq!(sel1.sample_rate, 44_100);
        assert_eq!(sel1.channels, 1);

        opt.audio_track = 2;
        let (sel2, idx2) = prepare_audio(&tracks, &opt, &topo).unwrap();
        assert_eq!(idx2, 2);
        assert_eq!(sel2.sample_rate, 48_000);
        assert_eq!(sel2.channels, 2);
        assert_eq!(sel2.source_f64_samples.as_deref(), Some(f64_samples.as_slice()));

        opt.audio_track = 3;
        let err = prepare_audio(&tracks, &opt, &topo).unwrap_err();
        assert!(err.contains("out of range") && err.contains("2 audio tracks"), "{err}");

        opt.audio_track_mode = "mix".into();
        let (mixed, idx_mix) = prepare_audio(&tracks, &opt, &topo).unwrap();
        assert_eq!(idx_mix, 0);
        assert_eq!(mixed.sample_rate, 48_000);
        assert_eq!(mixed.channels, 2);
        let mixed_f64 = mixed
            .source_f64_samples
            .as_deref()
            .expect("mixing a Float64 track preserves Float64 precision");
        assert!(mixed_f64.len() >= 4);
        // Frame 0: average of track1[0]=0.5 (mono -> L&R) and track2[0]=(L, R).
        assert!((mixed_f64[0] - (0.5 + f64_samples[0]) * 0.5).abs() < 1e-12);
        assert!((mixed_f64[1] - (0.5 + f64_samples[1]) * 0.5).abs() < 1e-12);
    }
}