//! Audio visualization movies. Each video frame is drawn from the decoded
//! samples of one sound file: a waveform band, spectrum bars, a circular
//! spectrum and a scrolling spectrogram. The source sound is written into the
//! container at its own depth, so playback keeps the original quality, and the
//! picture clock keeps sound and picture aligned.

use crate::{
    media_pipeline::{
        self,
        h264::{H264EncoderConfig, RateControlMode, RealH264Encoder},
        mp4::{self, AudioTrackSpec, Mp4Writer, PcmDepth},
        rdd36::{Rdd36Encoder, Rdd36Profile},
        MediaTags,
    },
    scene_transitions::Picture,
    settings_registry::{audio_visualization_settings, validate_descriptor_value, SettingValue},
};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::{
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

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Options {
    width: u32,
    height: u32,
    fps: u32,
    denominator: u32,
    fft_size: u32,
    smoothing: f64,
    frequency_scale: String,
    colors: String,
    show_title: bool,
    title: String,
    codec: String,
    container: String,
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
fn hann_window(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| {
            0.5 * (1.0 - (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos())
        })
        .collect()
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
    fn new(opt: &Options, rate: u32) -> R<Spectrum> {
        let n = opt.fft_size as usize;
        if n < 64 || n > 65536 || !n.is_power_of_two() {
            return Err("Choose an FFT size that is a power of two from 64 to 65536".into());
        }
        let log_scale = opt.frequency_scale == "log";
        Ok(Spectrum {
            n,
            bins: n / 2,
            hann: hann_window(n),
            smoothed: vec![0.0; n / 2],
            alpha: opt.smoothing,
            primed: false,
            bar_windows: bar_windows(BARS, n / 2, n, rate, log_scale),
            spec_bins: spectrogram_bins(SPEC_BINS, n / 2, n, rate, log_scale),
            scratch_re: vec![0.0; n],
            scratch_im: vec![0.0; n],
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
    let band = (h / rows).div_ceil(workers);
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
            return Err("Choose a .mov file for 10-bit RDD 36 encoding".into());
        }
        Ok(ext == "mov" && self.codec != "h264")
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
        PcmDepth::Float32 => "fl32",
        PcmDepth::Float64 => "fl64",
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
    if fs::symlink_metadata(&output).is_ok() {
        return Err(format!("{} already exists", output.display()));
    }

    let media = crate::audio_io::read_media(&source)
        .map_err(|e| format!("{}: {e}", source.display()))?;
    if media.audio.len() != 1 {
        return Err("Choose a sound file with one audio track".into());
    }
    let audio = &media.audio[0];
    let ch = audio.channels;
    let rate = audio.sample_rate;
    if ch == 0
        || audio.samples.is_empty()
        || audio.samples.len() % ch != 0
        || rate == 0
        || audio.samples.iter().any(|s| !s.is_finite())
        || audio.source_f64_samples.as_ref().is_some_and(|s| {
            s.len() != audio.samples.len() || s.iter().any(|v| !v.is_finite())
        })
    {
        return Err("The sound file contains no usable audio".into());
    }
    let total = audio.samples.len() / ch;
    let frames = opt.timeline(total, rate)?;
    let (w, h) = opt.dimensions()?;
    let pal = palette(&opt.colors)?;

    let topo = media_pipeline::active_topology(false);
    let pixels = u64::from(w) * u64::from(h);
    if !topo.memory.allows(pixels * 48) {
        return Err("Insufficient memory for the selected movie dimensions".into());
    }
    let workers = topo.active_workers(h as usize);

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
        None => vec![pack(pal.background); pixels as usize],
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
    let mut spectrum = Spectrum::new(&opt, rate)?;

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
    let audio_index = writer.add_audio(AudioTrackSpec::pcm(
        "Sound",
        *b"und",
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
    let mut encoder = if high {
        let enc = Rdd36Encoder::new(width, height, Rdd36Profile::Hq);
        writer.set_video_codec(enc.fourcc(), [0; 4], Vec::new());
        Encoder::Intra(enc)
    } else {
        let bitrate = (u128::from(pixels) * u128::from(rounded) / 4000)
            .clamp(800, u128::from(u32::MAX)) as u32;
        let mut cfg =
            H264EncoderConfig::new_rational(width, height, opt.fps, opt.denominator, bitrate);
        cfg.rate_control = RateControlMode::Crf { crf: 18 };
        cfg.color_primaries = Some(1);
        cfg.transfer_characteristics = Some(1);
        cfg.matrix_coefficients = Some(1);
        let enc = RealH264Encoder::with_config(cfg);
        writer.set_video_config(enc.avcc_record());
        Encoder::Avc(Box::new(enc))
    };

    let mut buf = base.clone();
    let mut rgba = vec![0u16; pixels as usize * 4];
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
        rgba = vec![0u16; pixels as usize * 4];
        match &mut encoder {
            Encoder::Avc(enc) => {
                let (y, u, v) = planes_420(&picture, workers);
                let (sample, _) =
                    enc.encode_yuv420p(&topo, &y, &u, &v, opt.ticks(index, 1_000_000), index == 0);
                writer.write_video_sample(&sample.avcc_sample, sample.keyframe)?;
            }
            Encoder::Intra(enc) => {
                let (y, u, v) = planes_422(&picture, workers);
                let sample = enc.encode_yuv422p10(&y, &u, &v)?;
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
    if video.codec != if high { "apch" } else { "avc1" }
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
    Ok(json!({
        "output":output,"source":source,"frames":frames,"width":w,"height":h,
        "fps":opt.fps,"denominator":opt.denominator,"duration_ms":opt.ticks(frames,1000),
        "codec":if high {"rdd36"} else {"h264"},"bit_depth":if high {10} else {8},
        "container":container,"sample_rate":rate,"channels":ch,
        "audio_samples":total,"audio_track":audio_codec,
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
        assert_eq!(err, "Choose a .mov file for 10-bit RDD 36 encoding");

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
}