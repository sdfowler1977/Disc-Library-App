//! Independent playable H.264/AAC MP4 fixtures exercising varied non-product
//! fonts (vector serif, vector sans-serif, bold condensed, CRT 5x7 dot-matrix,
//! slanted gapped 7-segment, black-outlined overlays) and real-world video
//! degradations (interlaced field combing, Gaussian optical blur, bilinear
//! downscale/upscale, sky-to-shadow gradients, lossy H.264 YUV 4:2:0 coding,
//! and an unstamped false-positive rejection clip).
use disc_library::media_pipeline::{
    aac::AacEncoder,
    compute::ComputeTopology,
    h264::{H264EncoderConfig, RateControlMode, RealH264Encoder},
    mp4::{AudioTrackSpec, Mp4Writer},
    types::{MarkerKind, MarkerSpan, MediaTags, MemoryPolicy},
};
use std::f32::consts::PI;
use std::path::Path;

pub const STRESS_W: usize = 384;
pub const STRESS_H: usize = 144;

#[derive(Clone, Copy)]
enum Stroke {
    Seg(f32, f32, f32, f32),
    Arc(f32, f32, f32, f32, f32, f32),
    Dot(f32, f32, f32),
}

fn outline(ch: char, serif: bool) -> Vec<Stroke> {
    use Stroke::{Arc, Dot, Seg};
    let mut s = match ch {
        '0' => vec![Arc(0.32, 0.50, 0.25, 0.45, 0.0, 360.0)],
        '1' => {
            let mut v = vec![Seg(0.36, 0.05, 0.36, 0.95), Seg(0.16, 0.22, 0.36, 0.05)];
            if serif {
                v.push(Seg(0.14, 0.95, 0.58, 0.95));
            }
            v
        }
        '2' => vec![
            Arc(0.33, 0.28, 0.24, 0.23, 190.0, 385.0),
            Seg(0.55, 0.36, 0.09, 0.95),
            Seg(0.09, 0.95, 0.59, 0.95),
        ],
        '3' => vec![
            Arc(0.32, 0.27, 0.24, 0.22, 210.0, 450.0),
            Arc(0.32, 0.72, 0.26, 0.23, -90.0, 155.0),
        ],
        '4' => vec![
            Seg(0.47, 0.05, 0.47, 0.95),
            Seg(0.47, 0.05, 0.07, 0.65),
            Seg(0.07, 0.65, 0.61, 0.65),
        ],
        '5' => vec![
            Seg(0.54, 0.05, 0.13, 0.05),
            Seg(0.13, 0.05, 0.11, 0.46),
            Seg(0.11, 0.46, 0.34, 0.44),
            Arc(0.33, 0.69, 0.25, 0.26, -85.0, 165.0),
        ],
        '6' => vec![
            Arc(0.34, 0.50, 0.25, 0.45, 110.0, 325.0),
            Arc(0.34, 0.69, 0.25, 0.26, 0.0, 360.0),
        ],
        '7' => vec![Seg(0.08, 0.05, 0.58, 0.05), Seg(0.58, 0.05, 0.22, 0.95)],
        '8' => vec![
            Arc(0.33, 0.27, 0.22, 0.22, 0.0, 360.0),
            Arc(0.33, 0.72, 0.25, 0.23, 0.0, 360.0),
        ],
        '9' => vec![
            Arc(0.33, 0.30, 0.24, 0.25, 0.0, 360.0),
            Arc(0.33, 0.50, 0.25, 0.45, -70.0, 145.0),
        ],
        'A' => vec![
            Seg(0.34, 0.05, 0.06, 0.95),
            Seg(0.34, 0.05, 0.62, 0.95),
            Seg(0.16, 0.64, 0.52, 0.64),
        ],
        'J' => vec![
            Seg(0.48, 0.05, 0.48, 0.72),
            Arc(0.28, 0.72, 0.20, 0.23, 0.0, 175.0),
        ],
        'N' => vec![
            Seg(0.10, 0.95, 0.10, 0.05),
            Seg(0.10, 0.05, 0.56, 0.95),
            Seg(0.56, 0.95, 0.56, 0.05),
        ],
        '/' => vec![Seg(0.46, 0.04, 0.10, 0.96)],
        '-' => vec![Seg(0.10, 0.52, 0.48, 0.52)],
        '.' => vec![Dot(0.20, 0.88, 0.09)],
        '\'' => vec![Seg(0.20, 0.05, 0.18, 0.30)],
        ':' => vec![Dot(0.20, 0.32, 0.085), Dot(0.20, 0.76, 0.085)],
        _ => Vec::new(),
    };
    if serif {
        match ch {
            'A' => {
                s.push(Seg(0.00, 0.95, 0.16, 0.95));
                s.push(Seg(0.52, 0.95, 0.68, 0.95));
            }
            'N' => {
                s.push(Seg(0.02, 0.05, 0.16, 0.05));
                s.push(Seg(0.02, 0.95, 0.16, 0.95));
            }
            '7' => s.push(Seg(0.08, 0.05, 0.08, 0.18)),
            _ => {}
        }
    }
    s
}

fn seg_dist(px: f32, py: f32, x0: f32, y0: f32, x1: f32, y1: f32) -> f32 {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let l2 = dx * dx + dy * dy;
    if l2 <= 1e-8 {
        return ((px - x0).powi(2) + (py - y0).powi(2)).sqrt();
    }
    let t = (((px - x0) * dx + (py - y0) * dy) / l2).clamp(0.0, 1.0);
    ((px - (x0 + t * dx)).powi(2) + (py - (y0 + t * dy)).powi(2)).sqrt()
}

#[allow(clippy::too_many_arguments)]
fn draw_vector(
    rgb: &mut [u8],
    w: usize,
    h: usize,
    text: &str,
    x0: f32,
    y0: f32,
    height: f32,
    width_scale: f32,
    stroke_r: f32,
    serif: bool,
    tracking: f32,
    fg: [u8; 3],
    outline_px: f32,
    outline_rgb: Option<[u8; 3]>,
) {
    let mut pen = x0;
    for ch in text.chars() {
        if ch == ' ' {
            pen += height * width_scale * 0.45;
            continue;
        }
        let mut segs = Vec::new();
        let mut dots = Vec::new();
        let xform = |ux: f32, uy: f32| (pen + ux * width_scale * height, y0 + uy * height);
        for st in outline(ch, serif) {
            match st {
                Stroke::Seg(a, b, c, d) => {
                    let (p0, p1) = (xform(a, b), xform(c, d));
                    segs.push((p0.0, p0.1, p1.0, p1.1));
                }
                Stroke::Arc(cx, cy, rx, ry, d0, d1) => {
                    let steps = 16usize;
                    let a0 = d0 * PI / 180.0;
                    let mut prev = xform(cx + rx * a0.cos(), cy + ry * a0.sin());
                    for k in 1..=steps {
                        let deg = d0 + (d1 - d0) * (k as f32 / steps as f32);
                        let rad = deg * PI / 180.0;
                        let cur = xform(cx + rx * rad.cos(), cy + ry * rad.sin());
                        segs.push((prev.0, prev.1, cur.0, cur.1));
                        prev = cur;
                    }
                }
                Stroke::Dot(cx, cy, r) => {
                    let (px, py) = xform(cx, cy);
                    dots.push((px, py, r * height));
                }
            }
        }
        let sr = (stroke_r * height).max(0.9);
        let tr = sr + outline_px + 1.5;
        let adv = match ch {
            '.' | '\'' | ':' => 0.36,
            '/' => 0.52,
            _ => 0.68,
        };
        let bx0 = (pen - tr).floor().max(0.0) as usize;
        let bx1 = (pen + adv * width_scale * height + tr).ceil().min(w as f32) as usize;
        let by0 = (y0 - tr).floor().max(0.0) as usize;
        let by1 = (y0 + height + tr).ceil().min(h as f32) as usize;
        for py in by0..by1 {
            for px in bx0..bx1 {
                let (fx, fy) = (px as f32 + 0.5, py as f32 + 0.5);
                let mut d_min = f32::INFINITY;
                for &(ax, ay, bx, by) in &segs {
                    d_min = d_min.min(seg_dist(fx, fy, ax, ay, bx, by));
                }
                for &(cx, cy, r) in &dots {
                    d_min = d_min.min(((fx - cx).powi(2) + (fy - cy).powi(2)).sqrt() - r + sr);
                }
                let p = (py * w + px) * 3;
                if let Some(ol) = outline_rgb {
                    if outline_px > 0.0 {
                        let a = (sr + outline_px + 0.6 - d_min).clamp(0.0, 1.0);
                        if a > 0.0 {
                            for c in 0..3 {
                                rgb[p + c] =
                                    (rgb[p + c] as f32 * (1.0 - a) + ol[c] as f32 * a).round() as u8;
                            }
                        }
                    }
                }
                let a = (sr + 0.55 - d_min).clamp(0.0, 1.0);
                if a > 0.0 {
                    for c in 0..3 {
                        rgb[p + c] =
                            (rgb[p + c] as f32 * (1.0 - a) + fg[c] as f32 * a).round() as u8;
                    }
                }
            }
        }
        pen += (adv * width_scale + tracking) * height;
    }
}

/// Independent 5x7 dot-matrix patterns (digits + `/`) with real 1px air gaps.
fn dot_matrix_cols(ch: char) -> [u8; 5] {
    match ch {
        '0' => [0x3E, 0x51, 0x49, 0x45, 0x3E],
        '1' => [0x00, 0x42, 0x7F, 0x40, 0x00],
        '3' => [0x22, 0x41, 0x49, 0x49, 0x36],
        '4' => [0x18, 0x14, 0x12, 0x7F, 0x10],
        '8' => [0x36, 0x49, 0x49, 0x49, 0x36],
        '9' => [0x06, 0x49, 0x49, 0x29, 0x1E],
        '/' => [0x20, 0x10, 0x08, 0x04, 0x02],
        _ => [0; 5],
    }
}

fn draw_dot_matrix(rgb: &mut [u8], w: usize, h: usize, text: &str, x0: usize, y0: usize, fg: [u8; 3]) {
    let mut pen = x0;
    for ch in text.chars() {
        let cols = dot_matrix_cols(ch);
        for (cx, &col) in cols.iter().enumerate() {
            for cy in 0..7 {
                if col & (1 << cy) == 0 {
                    continue;
                }
                for dy in 0..2 {
                    for dx in 0..2 {
                        let px = pen + cx * 3 + dx;
                        let py = y0 + cy * 3 + dy;
                        if px < w && py < h {
                            let p = (py * w + px) * 3;
                            rgb[p..p + 3].copy_from_slice(&fg);
                        }
                    }
                }
            }
        }
        pen += 19;
    }
}

fn draw_slanted_7seg(rgb: &mut [u8], w: usize, h: usize, text: &str, x0: usize, y0: usize, fg: [u8; 3]) {
    let masks = [63u8, 6, 91, 79, 102, 109, 125, 7, 127, 111];
    let (gw, gh, thick, mid, slant) = (12usize, 22usize, 2usize, 11usize, 0.16f32);
    let mut pen = x0;
    for ch in text.chars() {
        if ch == ':' {
            for dy in [6usize, 15] {
                let shift = ((gh - 1 - dy) as f32 * slant).round() as usize;
                for y in 0..3 {
                    for x in 0..3 {
                        let (px, py) = (pen + shift + x, y0 + dy + y);
                        if px < w && py < h {
                            let p = (py * w + px) * 3;
                            rgb[p..p + 3].copy_from_slice(&fg);
                        }
                    }
                }
            }
            pen += 10;
            continue;
        }
        if let Some(d) = ch.to_digit(10) {
            let mask = masks[d as usize];
            for py in 0..gh {
                let shift = ((gh - 1 - py) as f32 * slant).round() as usize;
                for px in 0..gw {
                    let hit = ((mask & 1 != 0) && py < thick && px >= 1 && px + 1 < gw)
                        || ((mask & 8 != 0) && py + thick >= gh && px >= 1 && px + 1 < gw)
                        || ((mask & 64 != 0) && py.abs_diff(mid) < 1 && px >= 1 && px + 1 < gw)
                        || ((mask & 32 != 0) && px < thick && py >= 1 && py + 1 < mid)
                        || ((mask & 2 != 0) && px + thick >= gw && py >= 1 && py + 1 < mid)
                        || ((mask & 16 != 0) && px < thick && py > mid && py + 1 < gh)
                        || ((mask & 4 != 0) && px + thick >= gw && py > mid && py + 1 < gh);
                    if hit {
                        let (rx, ry) = (pen + px + shift, y0 + py);
                        if rx < w && ry < h {
                            let p = (ry * w + rx) * 3;
                            rgb[p..p + 3].copy_from_slice(&fg);
                        }
                    }
                }
            }
            pen += 19;
        }
    }
}

fn blur_rgb(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut tmp = vec![0u8; src.len()];
    for y in 0..h {
        for x in 0..w {
            let xm1 = x.saturating_sub(1);
            let xp1 = (x + 1).min(w - 1);
            for c in 0..3 {
                let v = src[(y * w + xm1) * 3 + c] as u16
                    + 2 * src[(y * w + x) * 3 + c] as u16
                    + src[(y * w + xp1) * 3 + c] as u16;
                tmp[(y * w + x) * 3 + c] = ((v + 2) >> 2) as u8;
            }
        }
    }
    let mut out = vec![0u8; src.len()];
    for y in 0..h {
        let ym1 = y.saturating_sub(1);
        let yp1 = (y + 1).min(h - 1);
        for x in 0..w {
            for c in 0..3 {
                let v = tmp[(ym1 * w + x) * 3 + c] as u16
                    + 2 * tmp[(y * w + x) * 3 + c] as u16
                    + tmp[(yp1 * w + x) * 3 + c] as u16;
                out[(y * w + x) * 3 + c] = ((v + 2) >> 2) as u8;
            }
        }
    }
    out
}

fn resample_rgb(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut out = vec![0u8; dw * dh * 3];
    for y in 0..dh {
        let sy = (y as f32 + 0.5) * sh as f32 / dh as f32 - 0.5;
        let y0 = sy.floor().clamp(0.0, (sh - 1) as f32) as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let fy = (sy - y0 as f32).clamp(0.0, 1.0);
        for x in 0..dw {
            let sx = (x as f32 + 0.5) * sw as f32 / dw as f32 - 0.5;
            let x0 = sx.floor().clamp(0.0, (sw - 1) as f32) as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let fx = (sx - x0 as f32).clamp(0.0, 1.0);
            for c in 0..3 {
                let v00 = src[(y0 * sw + x0) * 3 + c] as f32;
                let v10 = src[(y0 * sw + x1) * 3 + c] as f32;
                let v01 = src[(y1 * sw + x0) * 3 + c] as f32;
                let v11 = src[(y1 * sw + x1) * 3 + c] as f32;
                let top = v00 * (1.0 - fx) + v10 * fx;
                let bot = v01 * (1.0 - fx) + v11 * fx;
                out[(y * dw + x) * 3 + c] = (top * (1.0 - fy) + bot * fy).round() as u8;
            }
        }
    }
    out
}

fn rgb_to_yuv420(rgb: &[u8], w: usize, h: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut y_plane = vec![0u8; w * h];
    let mut u_plane = vec![128u8; (w / 2) * (h / 2)];
    let mut v_plane = vec![128u8; (w / 2) * (h / 2)];
    for y in 0..h {
        for x in 0..w {
            let p = (y * w + x) * 3;
            let (r, g, b) = (rgb[p] as f32, rgb[p + 1] as f32, rgb[p + 2] as f32);
            y_plane[y * w + x] = (0.299 * r + 0.587 * g + 0.114 * b).round().clamp(0.0, 255.0) as u8;
        }
    }
    for cy in 0..h / 2 {
        for cx in 0..w / 2 {
            let mut rs = 0f32;
            let mut gs = 0f32;
            let mut bs = 0f32;
            for dy in 0..2 {
                for dx in 0..2 {
                    let p = ((cy * 2 + dy) * w + (cx * 2 + dx)) * 3;
                    rs += rgb[p] as f32;
                    gs += rgb[p + 1] as f32;
                    bs += rgb[p + 2] as f32;
                }
            }
            let (r, g, b) = (rs * 0.25, gs * 0.25, bs * 0.25);
            u_plane[cy * (w / 2) + cx] =
                (128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b).round().clamp(0.0, 255.0) as u8;
            v_plane[cy * (w / 2) + cx] =
                (128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b).round().clamp(0.0, 255.0) as u8;
        }
    }
    (y_plane, u_plane, v_plane)
}

fn encode_mp4(path: &Path, frames: &[Vec<u8>], qp: u8, title: &str) {
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut cfg = H264EncoderConfig::new(STRESS_W, STRESS_H, 25, 1800);
    cfg.rate_control = RateControlMode::Cqp { qp };
    cfg.keyframe_interval = 4;
    cfg.b_frames = 0;
    let mut encoder = RealH264Encoder::with_config(cfg);
    let mut writer = Mp4Writer::create(
        path,
        STRESS_W as u32,
        STRESS_H as u32,
        25,
        &MediaTags {
            title: title.into(),
            ..MediaTags::default()
        },
        &[MarkerSpan {
            kind: MarkerKind::Chapter,
            start_ms: 0,
            end_ms: (frames.len() as u64) * 40,
            label: "Tape start".into(),
        }],
    )
    .unwrap();
    writer.set_video_config(encoder.avcc_record());
    let aac = AacEncoder::new(48000, 2, 128);
    let audio = writer.add_audio(AudioTrackSpec::aac(
        "Camera",
        *b"eng",
        aac.sample_rate,
        aac.channels,
        aac.audio_specific_config(),
    ));
    for (idx, rgb) in frames.iter().enumerate() {
        let (y, u, v) = rgb_to_yuv420(rgb, STRESS_W, STRESS_H);
        let mut coded =
            encoder.encode_picture(&topology, &y, &u, &v, idx as u64 * 40_000, idx % 4 == 0);
        coded.append(&mut encoder.flush_pictures(&topology));
        for (sample, _) in coded {
            writer
                .write_video_sample_at(&sample.avcc_sample, sample.keyframe, 0)
                .unwrap();
        }
    }
    let pcm = (0..18 * 1024)
        .flat_map(|n| {
            let s = ((n as f32 * 0.04).sin() * 7000.0) as i16;
            [s, -s]
        })
        .collect::<Vec<_>>();
    for block in aac.encode_pcm(&pcm, 0) {
        writer.write_audio_sample(audio, &block.data).unwrap();
    }
    writer.finish().unwrap();
}

fn bg_frame(frame: usize, sky_to_shadow: bool) -> Vec<u8> {
    let mut rgb = vec![0u8; STRESS_W * STRESS_H * 3];
    for y in 0..STRESS_H {
        for x in 0..STRESS_W {
            let p = (y * STRESS_W + x) * 3;
            if sky_to_shadow {
                let t = x as f32 / STRESS_W as f32;
                let base = (224.0 * (1.0 - t) + 24.0 * t) as i32 + ((y + frame * 3) % 12) as i32;
                rgb[p] = (base - 6).clamp(12, 238) as u8;
                rgb[p + 1] = base.clamp(14, 240) as u8;
                rgb[p + 2] = (base + 10).clamp(16, 244) as u8;
            } else {
                rgb[p] = (32 + ((x + frame * 7) % 44) + (y / 6)).min(112) as u8;
                rgb[p + 1] = (38 + ((x * 2 + y + frame * 5) % 38)).min(115) as u8;
                rgb[p + 2] = (44 + ((x + y * 2 + frame * 9) % 32)).min(118) as u8;
            }
        }
    }
    rgb
}

/// Real lossy H.264/AAC MP4 combining four distinct non-product camcorder
/// overlays and real video degradations:
/// - Frames 0..3: Outlined vector serif over sky-to-shadow gradient (`JAN. 18 '92`, `14:25:08`)
/// - Frames 3..6: Interlaced combed fields shifted 3px (`1997-06-15`, `11:20:43`)
/// - Frames 6..9: Gaussian-blurred + bilinearly rescaled bold condensed (`2001-04-23`)
/// - Frames 9..12: CRT 5x7 dot-matrix (`03/14/1998`) + slanted 7-segment (`18:42:09`)
pub fn varied_degraded_movie(path: &Path) {
    let mut frames = Vec::with_capacity(12);
    for frame in 0..12 {
        let rgb = if frame < 3 {
            let mut f = bg_frame(frame, true);
            draw_vector(
                &mut f,
                STRESS_W,
                STRESS_H,
                "JAN. 18 '92",
                48.0,
                34.0,
                24.0,
                1.0,
                0.064,
                true,
                0.18,
                [248, 246, 238],
                2.0,
                Some([12, 12, 12]),
            );
            draw_vector(
                &mut f,
                STRESS_W,
                STRESS_H,
                "14:25:08",
                76.0,
                84.0,
                24.0,
                1.0,
                0.064,
                false,
                0.18,
                [248, 246, 238],
                2.0,
                Some([12, 12, 12]),
            );
            f
        } else if frame < 6 {
            let mut fa = bg_frame(frame, false);
            let mut fb = bg_frame(frame + 3, false);
            draw_vector(
                &mut fa,
                STRESS_W,
                STRESS_H,
                "1997-06-15",
                48.0,
                36.0,
                24.0,
                1.0,
                0.068,
                false,
                0.15,
                [244, 244, 244],
                0.0,
                None,
            );
            draw_vector(
                &mut fb,
                STRESS_W,
                STRESS_H,
                "1997-06-15",
                51.0,
                36.0,
                24.0,
                1.0,
                0.068,
                false,
                0.15,
                [244, 244, 244],
                0.0,
                None,
            );
            draw_vector(
                &mut fa,
                STRESS_W,
                STRESS_H,
                "11:20:43",
                68.0,
                84.0,
                24.0,
                1.0,
                0.068,
                false,
                0.15,
                [244, 244, 244],
                0.0,
                None,
            );
            draw_vector(
                &mut fb,
                STRESS_W,
                STRESS_H,
                "11:20:43",
                71.0,
                84.0,
                24.0,
                1.0,
                0.068,
                false,
                0.15,
                [244, 244, 244],
                0.0,
                None,
            );
            let mut woven = vec![0u8; STRESS_W * STRESS_H * 3];
            for y in 0..STRESS_H {
                let src = if y % 2 == 0 { &fa } else { &fb };
                let s = y * STRESS_W * 3;
                woven[s..s + STRESS_W * 3].copy_from_slice(&src[s..s + STRESS_W * 3]);
            }
            woven
        } else if frame < 9 {
            let mut f = bg_frame(frame, false);
            draw_vector(
                &mut f,
                STRESS_W,
                STRESS_H,
                "2001-04-23",
                62.0,
                56.0,
                26.0,
                0.76,
                0.078,
                false,
                0.15,
                [246, 246, 246],
                0.0,
                None,
            );
            let blurred = blur_rgb(&f, STRESS_W, STRESS_H);
            let small = resample_rgb(
                &blurred,
                STRESS_W,
                STRESS_H,
                (STRESS_W * 70) / 100,
                (STRESS_H * 70) / 100,
            );
            resample_rgb(
                &small,
                (STRESS_W * 70) / 100,
                (STRESS_H * 70) / 100,
                STRESS_W,
                STRESS_H,
            )
        } else {
            let mut f = bg_frame(frame, false);
            draw_dot_matrix(&mut f, STRESS_W, STRESS_H, "03/14/1998", 54, 34, [246, 236, 170]);
            draw_slanted_7seg(&mut f, STRESS_W, STRESS_H, "18:42:09", 84, 86, [245, 195, 40]);
            f
        };
        frames.push(rgb);
    }
    encode_mp4(path, &frames, 18, "Archival reel");
}

/// Playable H.264 MP4 containing high-contrast unstamped patterns (picket
/// fences, checkerboard, foliage noise, gradients, and an invalid leap date
/// `02/29/1999`) to verify 0% false-positive rate end-to-end.
pub fn unstamped_noise_movie(path: &Path) {
    let mut frames = Vec::with_capacity(8);
    for frame in 0..8 {
        let mut rgb = vec![0u8; STRESS_W * STRESS_H * 3];
        for y in 0..STRESS_H {
            for x in 0..STRESS_W {
                let p = (y * STRESS_W + x) * 3;
                let v = match frame % 4 {
                    0 => if ((x + frame * 2) / 6) % 2 == 0 { 220 } else { 28 },
                    1 => if ((x / 8) + (y / 8)) % 2 == 0 { 212 } else { 36 },
                    2 => ((x * 37 + y * 53 + frame * 29 + (x ^ y) * 19) % 235) as u8,
                    _ => ((x * 240 / STRESS_W).min(240)) as u8,
                };
                rgb[p..p + 3].copy_from_slice(&[v, v, v]);
            }
        }
        if frame >= 4 && frame < 6 {
            draw_vector(
                &mut rgb,
                STRESS_W,
                STRESS_H,
                "02/29/1999",
                60.0,
                56.0,
                22.0,
                1.0,
                0.068,
                false,
                0.15,
                [244, 244, 244],
                0.0,
                None,
            );
        }
        frames.push(rgb);
    }
    encode_mp4(path, &frames, 18, "Unstamped reel");
}
