//! Repeatable speed and quality benchmark for the in-process H.264 encoder.
//!
//! Encodes a deterministic synthetic clip (textured pan, moving object, film
//! grain, smooth gradient), decodes the result with the in-process decoder and
//! reports encode speed, bitrate and decoded PSNR against the source.
//!
//! ```sh
//! cargo run --release --example h264_bench -- [width] [height] [frames] [mode] [value]
//! # mode: crf <n> | cqp <n> | vbr <kbps>
//! ```

use disc_library::media_pipeline::compute::ComputeTopology;
use disc_library::media_pipeline::h264::{
    BaselineH264Decoder, H264EncoderConfig, RateControlMode, RealH264Encoder,
};
use disc_library::media_pipeline::types::MemoryPolicy;
use std::time::Instant;

fn hash(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

/// Smooth value noise in [0, 1].
fn value_noise(x: f32, y: f32, seed: u32) -> f32 {
    let xi = x.floor() as i32;
    let yi = y.floor() as i32;
    let fx = x - xi as f32;
    let fy = y - yi as f32;
    let g = |ix: i32, iy: i32| {
        (hash((ix as u32).wrapping_mul(73_856_093) ^ (iy as u32).wrapping_mul(19_349_663) ^ seed)
            & 0xffff) as f32
            / 65535.0
    };
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let sy = fy * fy * (3.0 - 2.0 * fy);
    let a = g(xi, yi) + (g(xi + 1, yi) - g(xi, yi)) * sx;
    let b = g(xi, yi + 1) + (g(xi + 1, yi + 1) - g(xi, yi + 1)) * sx;
    a + (b - a) * sy
}

fn scene_luma(x: f32, y: f32) -> f32 {
    let mut v = 0.0;
    let mut amp = 0.5;
    let mut freq = 1.0 / 96.0;
    for o in 0..5 {
        v += amp * value_noise(x * freq, y * freq, 0x9e37 + o);
        amp *= 0.5;
        freq *= 2.0;
    }
    // Hard edges (bricks / text-like structure).
    let bx = ((x / 64.0).floor() as i32 + (y / 32.0).floor() as i32) & 1;
    v = v * 0.8 + 0.12 * bx as f32;
    v.clamp(0.0, 1.0)
}

struct Frame {
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
}

fn make_frame(w: usize, h: usize, t: usize) -> Frame {
    let mut y = vec![0u8; w * h];
    let (cw, ch) = (w / 2, h / 2);
    let mut u = vec![0u8; cw * ch];
    let mut v = vec![0u8; cw * ch];
    // Sub-pixel camera pan.
    let pan_x = t as f32 * 2.37;
    let pan_y = t as f32 * 0.91;
    // Moving disc.
    let ox = (w as f32 * 0.25) + t as f32 * 7.3;
    let oy = h as f32 * 0.5 + (t as f32 * 0.21).sin() * h as f32 * 0.2;
    let r = h as f32 * 0.12;
    for j in 0..h {
        for i in 0..w {
            let fx = i as f32;
            let fy = j as f32;
            let mut l = if j < h / 6 {
                // Smooth gradient sky (banding test).
                0.55 + 0.25 * fy / (h as f32 / 6.0)
            } else {
                scene_luma(fx + pan_x, fy + pan_y)
            };
            let dx = fx - ox;
            let dy = fy - oy;
            if dx * dx + dy * dy < r * r {
                l = 0.85 - 0.3 * value_noise(dx / 12.0, dy / 12.0, 7);
            }
            let grain = ((hash((t * w * h + j * w + i) as u32) & 0xff) as f32 - 127.5) / 127.5;
            let s = 16.0 + 219.0 * l + grain * 2.0;
            y[j * w + i] = s.round().clamp(0.0, 255.0) as u8;
        }
    }
    for j in 0..ch {
        for i in 0..cw {
            let fx = (i * 2) as f32 + pan_x;
            let fy = (j * 2) as f32 + pan_y;
            let cu = 128.0 + 40.0 * (value_noise(fx / 200.0, fy / 200.0, 11) - 0.5);
            let cv = 128.0 + 40.0 * (value_noise(fx / 170.0, fy / 230.0, 13) - 0.5);
            u[j * cw + i] = cu.round() as u8;
            v[j * cw + i] = cv.round() as u8;
        }
    }
    Frame { y, u, v }
}

fn fingerprint(y: &[u8], u: &[u8], v: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in y.iter().chain(u).chain(v) {
        h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn psnr(a: &[u8], b: &[u8]) -> f64 {
    let mse: f64 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| {
            let d = x as f64 - y as f64;
            d * d
        })
        .sum::<f64>()
        / a.len() as f64;
    if mse <= 1e-10 {
        99.0
    } else {
        10.0 * (255.0 * 255.0 / mse).log10()
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let w: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(1280);
    let h: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(720);
    let n: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(60);
    let mode = args.get(4).map(String::as_str).unwrap_or("crf");
    let value: u32 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(23);
    let fps = 30u32;

    eprintln!("generating {n} frames {w}x{h} ...");
    let frames: Vec<Frame> = (0..n).map(|t| make_frame(w, h, t)).collect();

    let mut cfg = H264EncoderConfig::new(w, h, fps, 4000);
    match mode {
        "cqp" => cfg.rate_control = RateControlMode::Cqp { qp: value as u8 },
        "vbr" => {
            cfg.rate_control = RateControlMode::Vbr;
            cfg.bitrate_kbps = value;
        }
        _ => cfg.rate_control = RateControlMode::Crf { crf: value as u8 },
    }
    let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut enc = RealH264Encoder::with_config(cfg);
    let avcc = enc.avcc_record();

    let mut secs = 0.0f64;
    let mut samples = Vec::with_capacity(n);
    let mut recons: Vec<u64> = Vec::with_capacity(n);
    let mut recon0: Vec<u8> = Vec::new();
    for (i, f) in frames.iter().enumerate() {
        let t0 = Instant::now();
        let (cf, _) = enc.encode_yuv420p(&topo, &f.y, &f.u, &f.v, i as u64 * 33_333, false);
        secs += t0.elapsed().as_secs_f64();
        samples.push(cf);
        let (ry, ru, rv) = enc.recon_planes();
        recons.push(fingerprint(ry, ru, rv));
        if i == 0 {
            recon0 = ry.to_vec();
        }
    }

    let bytes: usize = samples.iter().map(|s| s.avcc_sample.len()).sum();
    let kbps = bytes as f64 * 8.0 / (n as f64 / fps as f64) / 1000.0;

    let mut dec = BaselineH264Decoder::from_avcc(&avcc).expect("avcC");
    let (mut py, mut pu, mut pv) = (0.0, 0.0, 0.0);
    let mut drift = 0usize;
    for ((s, f), fp) in samples.iter().zip(&frames).zip(&recons) {
        let d = dec.decode_avcc_sample(&s.avcc_sample).expect("decode");
        if fingerprint(&d.y, &d.u, &d.v) != *fp {
            if drift == 0 {
                eprintln!(
                    "first drift: decoded plane sizes {} {} {} (expected {} {})",
                    d.y.len(),
                    d.u.len(),
                    d.v.len(),
                    w * h,
                    (w / 2) * (h / 2)
                );
                if d.y.len() == recon0.len() {
                    if let Some(p) = d.y.iter().zip(&recon0).position(|(a, b)| a != b) {
                        eprintln!("first luma mismatch at x {} y {} (frame 0 compare)", p % w, p / w);
                    }
                }
            }
            drift += 1;
        }
        py += psnr(&d.y, &f.y);
        pu += psnr(&d.u, &f.u);
        pv += psnr(&d.v, &f.v);
    }
    let nf = n as f64;
    let (py, pu, pv) = (py / nf, pu / nf, pv / nf);
    let weighted = (6.0 * py + pu + pv) / 8.0;
    let skip: usize = samples.iter().map(|s| s.skipped_macroblocks).sum();
    let intra: usize = samples.iter().map(|s| s.intra_macroblocks).sum();
    let inter: usize = samples.iter().map(|s| s.inter_macroblocks).sum();
    println!(
        "{w}x{h} {n}f {mode} {value}: {:.2} fps | {:.0} kbps | PSNR Y {:.3} U {:.3} V {:.3} W {:.3} dB | MB skip/intra/inter {skip}/{intra}/{inter} | drift {drift}",
        nf / secs,
        kbps,
        py,
        pu,
        pv,
        weighted
    );
}
