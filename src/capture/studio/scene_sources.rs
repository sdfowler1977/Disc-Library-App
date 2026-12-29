//! Rich first-class Studio scene sources in pure Rust (zero external browsers,
//! zero WebViews, zero external binaries):
//!
//! - [`ImageFrameSource`]: PNG/BMP/PPM/TGA still image & multi-image slideshow
//!   source with full alpha transparency and live file-change reload.
//! - [`TextFrameSource`]: Scalable pure-Rust text/overlay rasterizer with
//!   inline or live file-backed text, RGBA colors, outline, shadow, alignment,
//!   word wrap, and ticker scroll.
//! - [`BrowserFrameSource`]: Self-contained pure-Rust HTML/CSS/SVG page
//!   renderer supporting `http://`, native verified `https://`, local HTML/SVG
//!   files, and inline HTML with custom CSS and periodic background refresh.
//! - [`GameCaptureFrameSource`]: Dedicated hardware-backed game window capture
//!   supporting fullscreen detection, specific window/process targeting,
//!   dynamic resize tracking, framerate limiting, and transparent/sRGB modes.

use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use std::thread;
use std::time::{Duration, Instant, SystemTime};

use disc_os_ffi::capture_devices::{
    active_window_info, capture_region_bgra_with_options, capture_window_bgra_with_options,
    enumerate_monitors, enumerate_windows, CaptureRect, MonitorInfo, WindowCaptureMethod,
    WindowCaptureOptions, WindowInfo,
};

use super::super::frame::{Frame, R};
use super::sources::FrameSource;

// ---------------------------------------------------------------------------
// Color parsing helpers (CSS hex / rgb() / rgba() / named) -> BGRA [b, g, r, a]
// ---------------------------------------------------------------------------

pub fn parse_css_color_bgra(raw: &str) -> Option<[u8; 4]> {
    let s = raw.trim().to_ascii_lowercase();
    if s.is_empty() {
        return None;
    }
    match s.as_str() {
        "transparent" => return Some([0, 0, 0, 0]),
        "black" => return Some([0, 0, 0, 255]),
        "white" => return Some([255, 255, 255, 255]),
        "red" => return Some([0, 0, 255, 255]),
        "green" => return Some([0, 128, 0, 255]),
        "lime" => return Some([0, 255, 0, 255]),
        "blue" => return Some([255, 0, 0, 255]),
        "yellow" => return Some([0, 255, 255, 255]),
        "cyan" | "aqua" => return Some([255, 255, 0, 255]),
        "magenta" | "fuchsia" => return Some([255, 0, 255, 255]),
        "orange" => return Some([0, 165, 255, 255]),
        "gray" | "grey" => return Some([128, 128, 128, 255]),
        "silver" => return Some([192, 192, 192, 255]),
        "navy" => return Some([128, 0, 0, 255]),
        "teal" => return Some([128, 128, 0, 255]),
        "purple" => return Some([128, 0, 128, 255]),
        _ => {}
    }
    if let Some(hex) = s.strip_prefix('#') {
        let hex = hex.trim();
        let bytes: Vec<u8> = match hex.len() {
            3 => hex
                .chars()
                .map(|c| {
                    let v = c.to_digit(16)? as u8;
                    Some(v * 17)
                })
                .collect::<Option<Vec<_>>>()?,
            4 => hex
                .chars()
                .map(|c| {
                    let v = c.to_digit(16)? as u8;
                    Some(v * 17)
                })
                .collect::<Option<Vec<_>>>()?,
            6 | 8 => (0..hex.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).ok())
                .collect::<Option<Vec<_>>>()?,
            _ => return None,
        };
        let (r, g, b, a) = match bytes.len() {
            3 => (bytes[0], bytes[1], bytes[2], 255),
            4 => (bytes[0], bytes[1], bytes[2], bytes[3]),
            _ => return None,
        };
        return Some([b, g, r, a]);
    }
    if let Some(inner) = s
        .strip_prefix("rgba(")
        .or_else(|| s.strip_prefix("rgb("))
        .and_then(|v| v.strip_suffix(')'))
    {
        let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
        if parts.len() == 3 || parts.len() == 4 {
            let r = parts[0].parse::<f32>().ok()?.clamp(0.0, 255.0) as u8;
            let g = parts[1].parse::<f32>().ok()?.clamp(0.0, 255.0) as u8;
            let b = parts[2].parse::<f32>().ok()?.clamp(0.0, 255.0) as u8;
            let a = if parts.len() == 4 {
                let raw_a = parts[3].parse::<f32>().ok()?;
                if raw_a <= 1.0 {
                    (raw_a.clamp(0.0, 1.0) * 255.0).round() as u8
                } else {
                    raw_a.clamp(0.0, 255.0) as u8
                }
            } else {
                255
            };
            return Some([b, g, r, a]);
        }
    }
    None
}

fn rgba_to_bgra(rgba: &[u8]) -> Vec<u8> {
    let mut bgra = Vec::with_capacity(rgba.len());
    for px in rgba.chunks_exact(4) {
        bgra.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
    }
    bgra
}

fn blend_pixel(buf: &mut [u8], w: u32, h: u32, x: i32, y: i32, src: [u8; 4]) {
    if x < 0 || y < 0 || x >= w as i32 || y >= h as i32 || src[3] == 0 {
        return;
    }
    let idx = ((y as usize) * (w as usize) + (x as usize)) * 4;
    let a = u32::from(src[3]);
    if a == 255 {
        buf[idx..idx + 4].copy_from_slice(&src);
        return;
    }
    let inv = 255 - a;
    let dst_a = u32::from(buf[idx + 3]);
    let out_a = a + (dst_a * inv + 127) / 255;
    if out_a == 0 {
        return;
    }
    for c in 0..3 {
        let num = u32::from(src[c]) * a + (u32::from(buf[idx + c]) * dst_a * inv + 127) / 255;
        buf[idx + c] = (num / out_a).min(255) as u8;
    }
    buf[idx + 3] = out_a.min(255) as u8;
}

fn fill_rect(
    buf: &mut [u8],
    w: u32,
    h: u32,
    rx: i32,
    ry: i32,
    rw: i32,
    rh: i32,
    color: [u8; 4],
) {
    if rw <= 0 || rh <= 0 || color[3] == 0 {
        return;
    }
    let x0 = rx.max(0).min(w as i32);
    let y0 = ry.max(0).min(h as i32);
    let x1 = (rx + rw).max(0).min(w as i32);
    let y1 = (ry + rh).max(0).min(h as i32);
    for y in y0..y1 {
        for x in x0..x1 {
            blend_pixel(buf, w, h, x, y, color);
        }
    }
}

fn stroke_rect(
    buf: &mut [u8],
    w: u32,
    h: u32,
    rx: i32,
    ry: i32,
    rw: i32,
    rh: i32,
    thickness: i32,
    color: [u8; 4],
) {
    let t = thickness.max(1);
    fill_rect(buf, w, h, rx, ry, rw, t, color);
    fill_rect(buf, w, h, rx, ry + rh - t, rw, t, color);
    fill_rect(buf, w, h, rx, ry + t, t, (rh - 2 * t).max(0), color);
    fill_rect(buf, w, h, rx + rw - t, ry + t, t, (rh - 2 * t).max(0), color);
}

fn fill_circle(
    buf: &mut [u8],
    w: u32,
    h: u32,
    cx: i32,
    cy: i32,
    r: i32,
    color: [u8; 4],
) {
    if r <= 0 || color[3] == 0 {
        return;
    }
    let r2 = i64::from(r) * i64::from(r);
    let y0 = (cy - r).max(0);
    let y1 = (cy + r).min(h as i32 - 1);
    let x0 = (cx - r).max(0);
    let x1 = (cx + r).min(w as i32 - 1);
    for y in y0..=y1 {
        let dy = i64::from(y - cy);
        for x in x0..=x1 {
            let dx = i64::from(x - cx);
            if dx * dx + dy * dy <= r2 {
                blend_pixel(buf, w, h, x, y, color);
            }
        }
    }
}

fn draw_line(
    buf: &mut [u8],
    w: u32,
    h: u32,
    mut x0: i32,
    mut y0: i32,
    x1: i32,
    y1: i32,
    thickness: i32,
    color: [u8; 4],
) {
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    let half = thickness.max(1) / 2;
    let size = thickness.max(1);
    for _ in 0..((dx - dy).max(1) * 2 + 2) {
        fill_rect(buf, w, h, x0 - half, y0 - half, size, size, color);
        if x0 == x1 && y0 == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust 8x8 ASCII bitmap glyph set (0x20..=0x7E)
// ---------------------------------------------------------------------------

fn glyph_8x8(ch: char) -> [u8; 8] {
    match ch {
        ' ' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        '!' => [0x18, 0x3C, 0x3C, 0x18, 0x18, 0x00, 0x18, 0x00],
        '"' => [0x66, 0x66, 0x24, 0x00, 0x00, 0x00, 0x00, 0x00],
        '#' => [0x6C, 0x6C, 0xFE, 0x6C, 0xFE, 0x6C, 0x6C, 0x00],
        '$' => [0x18, 0x3E, 0x60, 0x3C, 0x06, 0x7C, 0x18, 0x00],
        '%' => [0x00, 0xC6, 0xCC, 0x18, 0x30, 0x66, 0xC6, 0x00],
        '&' => [0x38, 0x6C, 0x38, 0x76, 0xDC, 0xCC, 0x76, 0x00],
        '\'' => [0x18, 0x18, 0x30, 0x00, 0x00, 0x00, 0x00, 0x00],
        '(' => [0x0C, 0x18, 0x30, 0x30, 0x30, 0x18, 0x0C, 0x00],
        ')' => [0x30, 0x18, 0x0C, 0x0C, 0x0C, 0x18, 0x30, 0x00],
        '*' => [0x00, 0x66, 0x3C, 0xFF, 0x3C, 0x66, 0x00, 0x00],
        '+' => [0x00, 0x18, 0x18, 0x7E, 0x18, 0x18, 0x00, 0x00],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x30],
        '-' => [0x00, 0x00, 0x00, 0x7E, 0x00, 0x00, 0x00, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x00],
        '/' => [0x06, 0x0C, 0x18, 0x30, 0x60, 0xC0, 0x80, 0x00],
        '0' => [0x3C, 0x66, 0x6E, 0x7E, 0x76, 0x66, 0x3C, 0x00],
        '1' => [0x18, 0x38, 0x18, 0x18, 0x18, 0x18, 0x7E, 0x00],
        '2' => [0x3C, 0x66, 0x06, 0x1C, 0x30, 0x60, 0x7E, 0x00],
        '3' => [0x3C, 0x66, 0x06, 0x1C, 0x06, 0x66, 0x3C, 0x00],
        '4' => [0x0C, 0x1C, 0x3C, 0x6C, 0x7E, 0x0C, 0x0C, 0x00],
        '5' => [0x7E, 0x60, 0x7C, 0x06, 0x06, 0x66, 0x3C, 0x00],
        '6' => [0x3C, 0x60, 0x7C, 0x66, 0x66, 0x66, 0x3C, 0x00],
        '7' => [0x7E, 0x66, 0x0C, 0x18, 0x18, 0x18, 0x18, 0x00],
        '8' => [0x3C, 0x66, 0x66, 0x3C, 0x66, 0x66, 0x3C, 0x00],
        '9' => [0x3C, 0x66, 0x66, 0x3E, 0x06, 0x0C, 0x38, 0x00],
        ':' => [0x00, 0x18, 0x18, 0x00, 0x18, 0x18, 0x00, 0x00],
        ';' => [0x00, 0x18, 0x18, 0x00, 0x18, 0x18, 0x30, 0x00],
        '<' => [0x0C, 0x18, 0x30, 0x60, 0x30, 0x18, 0x0C, 0x00],
        '=' => [0x00, 0x00, 0x7E, 0x00, 0x7E, 0x00, 0x00, 0x00],
        '>' => [0x30, 0x18, 0x0C, 0x06, 0x0C, 0x18, 0x30, 0x00],
        '?' => [0x3C, 0x66, 0x06, 0x1C, 0x18, 0x00, 0x18, 0x00],
        '@' => [0x3C, 0x66, 0x6E, 0x6A, 0x6E, 0x60, 0x3C, 0x00],
        'A' => [0x18, 0x3C, 0x66, 0x66, 0x7E, 0x66, 0x66, 0x00],
        'B' => [0x7C, 0x66, 0x66, 0x7C, 0x66, 0x66, 0x7C, 0x00],
        'C' => [0x3C, 0x66, 0x60, 0x60, 0x60, 0x66, 0x3C, 0x00],
        'D' => [0x78, 0x6C, 0x66, 0x66, 0x66, 0x6C, 0x78, 0x00],
        'E' => [0x7E, 0x60, 0x60, 0x7C, 0x60, 0x60, 0x7E, 0x00],
        'F' => [0x7E, 0x60, 0x60, 0x7C, 0x60, 0x60, 0x60, 0x00],
        'G' => [0x3C, 0x66, 0x60, 0x6E, 0x66, 0x66, 0x3E, 0x00],
        'H' => [0x66, 0x66, 0x66, 0x7E, 0x66, 0x66, 0x66, 0x00],
        'I' => [0x3C, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00],
        'J' => [0x1E, 0x0C, 0x0C, 0x0C, 0x6C, 0x6C, 0x38, 0x00],
        'K' => [0x66, 0x6C, 0x78, 0x70, 0x78, 0x6C, 0x66, 0x00],
        'L' => [0x60, 0x60, 0x60, 0x60, 0x60, 0x60, 0x7E, 0x00],
        'M' => [0xC6, 0xEE, 0xFE, 0xD6, 0xC6, 0xC6, 0xC6, 0x00],
        'N' => [0x66, 0x76, 0x7E, 0x7E, 0x6E, 0x66, 0x66, 0x00],
        'O' => [0x3C, 0x66, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x00],
        'P' => [0x7C, 0x66, 0x66, 0x7C, 0x60, 0x60, 0x60, 0x00],
        'Q' => [0x3C, 0x66, 0x66, 0x66, 0x6A, 0x6C, 0x36, 0x00],
        'R' => [0x7C, 0x66, 0x66, 0x7C, 0x6C, 0x66, 0x66, 0x00],
        'S' => [0x3C, 0x66, 0x60, 0x3C, 0x06, 0x66, 0x3C, 0x00],
        'T' => [0x7E, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00],
        'U' => [0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x00],
        'V' => [0x66, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x18, 0x00],
        'W' => [0xC6, 0xC6, 0xC6, 0xD6, 0xFE, 0xEE, 0xC6, 0x00],
        'X' => [0x66, 0x66, 0x3C, 0x18, 0x3C, 0x66, 0x66, 0x00],
        'Y' => [0x66, 0x66, 0x66, 0x3C, 0x18, 0x18, 0x18, 0x00],
        'Z' => [0x7E, 0x06, 0x0C, 0x18, 0x30, 0x60, 0x7E, 0x00],
        '[' => [0x3C, 0x30, 0x30, 0x30, 0x30, 0x30, 0x3C, 0x00],
        '\\' => [0xC0, 0x60, 0x30, 0x18, 0x0C, 0x06, 0x00, 0x00],
        ']' => [0x3C, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x3C, 0x00],
        '^' => [0x18, 0x3C, 0x66, 0x00, 0x00, 0x00, 0x00, 0x00],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFE, 0x00],
        '`' => [0x30, 0x18, 0x0C, 0x00, 0x00, 0x00, 0x00, 0x00],
        'a' => [0x00, 0x00, 0x3C, 0x06, 0x3E, 0x66, 0x3E, 0x00],
        'b' => [0x60, 0x60, 0x7C, 0x66, 0x66, 0x66, 0x7C, 0x00],
        'c' => [0x00, 0x00, 0x3C, 0x60, 0x60, 0x66, 0x3C, 0x00],
        'd' => [0x06, 0x06, 0x3E, 0x66, 0x66, 0x66, 0x3E, 0x00],
        'e' => [0x00, 0x00, 0x3C, 0x66, 0x7E, 0x60, 0x3C, 0x00],
        'f' => [0x1C, 0x30, 0x7C, 0x30, 0x30, 0x30, 0x30, 0x00],
        'g' => [0x00, 0x00, 0x3E, 0x66, 0x66, 0x3E, 0x06, 0x3C],
        'h' => [0x60, 0x60, 0x7C, 0x66, 0x66, 0x66, 0x66, 0x00],
        'i' => [0x18, 0x00, 0x38, 0x18, 0x18, 0x18, 0x3C, 0x00],
        'j' => [0x0C, 0x00, 0x1C, 0x0C, 0x0C, 0x0C, 0x6C, 0x38],
        'k' => [0x60, 0x60, 0x66, 0x6C, 0x78, 0x6C, 0x66, 0x00],
        'l' => [0x38, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00],
        'm' => [0x00, 0x00, 0xEC, 0xFE, 0xD6, 0xC6, 0xC6, 0x00],
        'n' => [0x00, 0x00, 0x7C, 0x66, 0x66, 0x66, 0x66, 0x00],
        'o' => [0x00, 0x00, 0x3C, 0x66, 0x66, 0x66, 0x3C, 0x00],
        'p' => [0x00, 0x00, 0x7C, 0x66, 0x66, 0x7C, 0x60, 0x60],
        'q' => [0x00, 0x00, 0x3E, 0x66, 0x66, 0x3E, 0x06, 0x06],
        'r' => [0x00, 0x00, 0x6C, 0x76, 0x60, 0x60, 0x60, 0x00],
        's' => [0x00, 0x00, 0x3E, 0x60, 0x3C, 0x06, 0x7C, 0x00],
        't' => [0x30, 0x30, 0x7C, 0x30, 0x30, 0x36, 0x1C, 0x00],
        'u' => [0x00, 0x00, 0x66, 0x66, 0x66, 0x66, 0x3E, 0x00],
        'v' => [0x00, 0x00, 0x66, 0x66, 0x66, 0x3C, 0x18, 0x00],
        'w' => [0x00, 0x00, 0xC6, 0xC6, 0xD6, 0xFE, 0x6C, 0x00],
        'x' => [0x00, 0x00, 0x66, 0x3C, 0x18, 0x3C, 0x66, 0x00],
        'y' => [0x00, 0x00, 0x66, 0x66, 0x66, 0x3E, 0x06, 0x3C],
        'z' => [0x00, 0x00, 0x7E, 0x0C, 0x18, 0x30, 0x7E, 0x00],
        '{' => [0x0E, 0x18, 0x18, 0x70, 0x18, 0x18, 0x0E, 0x00],
        '|' => [0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00],
        '}' => [0x70, 0x18, 0x18, 0x0E, 0x18, 0x18, 0x70, 0x00],
        '~' => [0x76, 0xDC, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        _ => [0x7E, 0x42, 0x42, 0x42, 0x42, 0x42, 0x7E, 0x00],
    }
}

fn draw_glyph_scaled(
    buf: &mut [u8],
    w: u32,
    h: u32,
    x: i32,
    y: i32,
    ch: char,
    scale: i32,
    color: [u8; 4],
) {
    let rows = glyph_8x8(ch);
    let s = scale.max(1);
    for (gy, &bits) in rows.iter().enumerate() {
        if bits == 0 {
            continue;
        }
        for gx in 0..8 {
            if (bits & (0x80 >> gx)) != 0 {
                fill_rect(
                    buf,
                    w,
                    h,
                    x + (gx as i32) * s,
                    y + (gy as i32) * s,
                    s,
                    s,
                    color,
                );
            }
        }
    }
}

fn draw_text_line(
    buf: &mut [u8],
    w: u32,
    h: u32,
    x: i32,
    y: i32,
    text: &str,
    font_size: u32,
    color: [u8; 4],
    outline_px: u32,
    outline_color: [u8; 4],
    shadow: bool,
) {
    let scale = (font_size / 8).max(1) as i32;
    let advance = 8 * scale;
    let mut cx = x;
    for ch in text.chars() {
        if shadow {
            draw_glyph_scaled(
                buf,
                w,
                h,
                cx + (scale / 2).max(1),
                y + (scale / 2).max(1),
                ch,
                scale,
                [0, 0, 0, 160],
            );
        }
        if outline_px > 0 && outline_color[3] > 0 {
            let o = outline_px.min(4) as i32;
            for oy in -o..=o {
                for ox in -o..=o {
                    if ox != 0 || oy != 0 {
                        draw_glyph_scaled(buf, w, h, cx + ox, y + oy, ch, scale, outline_color);
                    }
                }
            }
        }
        draw_glyph_scaled(buf, w, h, cx, y, ch, scale, color);
        cx += advance;
    }
}

fn wrap_text_lines(text: &str, max_chars: usize) -> Vec<String> {
    let limit = max_chars.max(1);
    let mut lines = Vec::new();
    for raw_line in text.split('\n') {
        if raw_line.is_empty() {
            lines.push(String::new());
            continue;
        }
        let mut cur = String::new();
        for word in raw_line.split_whitespace() {
            let wl = word.chars().count();
            let cl = cur.chars().count();
            if cl > 0 && cl + 1 + wl > limit {
                lines.push(std::mem::take(&mut cur));
            }
            if wl > limit {
                if !cur.is_empty() {
                    lines.push(std::mem::take(&mut cur));
                }
                let chars: Vec<char> = word.chars().collect();
                for chunk in chars.chunks(limit) {
                    lines.push(chunk.iter().collect());
                }
            } else {
                if !cur.is_empty() {
                    cur.push(' ');
                }
                cur.push_str(word);
            }
        }
        if !cur.is_empty() {
            lines.push(cur);
        }
    }
    if lines.is_empty() {
        lines.push(String::new());
    }
    lines
}

// ---------------------------------------------------------------------------
// 1. ImageFrameSource (PNG / BMP / PPM / TGA + Live Reload + Slideshow)
// ---------------------------------------------------------------------------

fn decode_tga(data: &[u8]) -> R<(u32, u32, Vec<u8>)> {
    if data.len() < 18 {
        return Err("TGA file shorter than 18-byte header".into());
    }
    let id_len = usize::from(data[0]);
    let color_map = data[1];
    let img_type = data[2];
    if color_map != 0 || (img_type != 2 && img_type != 10) {
        return Err("Unsupported TGA image type (expected uncompressed or RLE truecolor)".into());
    }
    let w = u16::from_le_bytes([data[12], data[13]]) as u32;
    let h = u16::from_le_bytes([data[14], data[15]]) as u32;
    let bpp = data[16];
    let desc = data[17];
    if w == 0 || h == 0 || (bpp != 24 && bpp != 32) {
        return Err("Unsupported TGA dimensions or bit depth".into());
    }
    let bytes_per_px = usize::from(bpp / 8);
    let total_px = (w as usize)
        .checked_mul(h as usize)
        .ok_or("TGA dimensions overflow")?;
    let mut pos = 18 + id_len;
    if pos > data.len() {
        return Err("Truncated TGA header".into());
    }
    let mut raw_bgra = Vec::with_capacity(total_px * 4);
    if img_type == 2 {
        let need = total_px * bytes_per_px;
        if pos + need > data.len() {
            return Err("Truncated uncompressed TGA payload".into());
        }
        for px in data[pos..pos + need].chunks_exact(bytes_per_px) {
            raw_bgra.push(px[0]);
            raw_bgra.push(px[1]);
            raw_bgra.push(px[2]);
            raw_bgra.push(if bytes_per_px == 4 { px[3] } else { 255 });
        }
    } else {
        while raw_bgra.len() < total_px * 4 && pos < data.len() {
            let pkt = data[pos];
            pos += 1;
            let count = usize::from(pkt & 0x7f) + 1;
            if (pkt & 0x80) != 0 {
                if pos + bytes_per_px > data.len() {
                    return Err("Truncated RLE TGA packet".into());
                }
                let p = [
                    data[pos],
                    data[pos + 1],
                    data[pos + 2],
                    if bytes_per_px == 4 { data[pos + 3] } else { 255 },
                ];
                pos += bytes_per_px;
                for _ in 0..count {
                    if raw_bgra.len() >= total_px * 4 {
                        break;
                    }
                    raw_bgra.extend_from_slice(&p);
                }
            } else {
                let need = count * bytes_per_px;
                if pos + need > data.len() {
                    return Err("Truncated raw TGA packet".into());
                }
                for px in data[pos..pos + need].chunks_exact(bytes_per_px) {
                    if raw_bgra.len() >= total_px * 4 {
                        break;
                    }
                    raw_bgra.push(px[0]);
                    raw_bgra.push(px[1]);
                    raw_bgra.push(px[2]);
                    raw_bgra.push(if bytes_per_px == 4 { px[3] } else { 255 });
                }
                pos += need;
            }
        }
    }
    let top_origin = (desc & 0x20) != 0;
    if !top_origin {
        let row_bytes = (w as usize) * 4;
        let mut flipped = vec![0u8; raw_bgra.len()];
        for y in 0..h as usize {
            let src_y = (h as usize) - 1 - y;
            flipped[y * row_bytes..(y + 1) * row_bytes]
                .copy_from_slice(&raw_bgra[src_y * row_bytes..(src_y + 1) * row_bytes]);
        }
        raw_bgra = flipped;
    }
    Ok((w, h, raw_bgra))
}

fn decode_bmp(data: &[u8]) -> R<(u32, u32, Vec<u8>)> {
    if data.len() < 54 || &data[0..2] != b"BM" {
        return Err("Invalid BMP header".into());
    }
    let pixel_offset = u32::from_le_bytes([data[10], data[11], data[12], data[13]]) as usize;
    let dib_size = u32::from_le_bytes([data[14], data[15], data[16], data[17]]);
    if dib_size < 40 {
        return Err(format!("Unsupported BMP DIB header size {dib_size}"));
    }
    let raw_w = i32::from_le_bytes([data[18], data[19], data[20], data[21]]);
    let raw_h = i32::from_le_bytes([data[22], data[23], data[24], data[25]]);
    let bpp = u16::from_le_bytes([data[28], data[29]]);
    let compression = u32::from_le_bytes([data[30], data[31], data[32], data[33]]);
    if raw_w <= 0 || raw_h == 0 || !matches!(bpp, 24 | 32) || !matches!(compression, 0 | 3) {
        return Err(format!("Unsupported BMP geometry/format {raw_w}x{raw_h} bpp={bpp} comp={compression}"));
    }
    let w = raw_w as u32;
    let h = raw_h.unsigned_abs();
    let top_down = raw_h < 0;
    let bytes_per_px = (bpp / 8) as usize;
    let stride = ((w as usize) * bytes_per_px + 3) & !3;
    if pixel_offset.saturating_add(stride.saturating_mul(h as usize)) > data.len() {
        return Err("Truncated BMP pixel data".into());
    }
    let mut bgra = vec![0u8; (w as usize) * (h as usize) * 4];
    for y in 0..h as usize {
        let src_y = if top_down { y } else { (h as usize) - 1 - y };
        let row = &data[pixel_offset + src_y * stride..pixel_offset + (src_y + 1) * stride];
        let dst_row = &mut bgra[y * (w as usize) * 4..(y + 1) * (w as usize) * 4];
        for x in 0..w as usize {
            dst_row[x * 4] = row[x * bytes_per_px];
            dst_row[x * 4 + 1] = row[x * bytes_per_px + 1];
            dst_row[x * 4 + 2] = row[x * bytes_per_px + 2];
            dst_row[x * 4 + 3] = if bytes_per_px == 4 { row[x * bytes_per_px + 3] } else { 255 };
        }
    }
    Ok((w, h, bgra))
}

fn decode_ppm(data: &[u8]) -> R<(u32, u32, Vec<u8>)> {
    let mut pos = 0usize;
    let mut tokens = Vec::with_capacity(4);
    while tokens.len() < 4 && pos < data.len() {
        while pos < data.len() && data[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos < data.len() && data[pos] == b'#' {
            while pos < data.len() && data[pos] != b'\n' {
                pos += 1;
            }
            continue;
        }
        let start = pos;
        while pos < data.len() && !data[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos > start {
            tokens.push(String::from_utf8_lossy(&data[start..pos]).into_owned());
        }
    }
    if tokens.len() < 4 || (tokens[0] != "P6" && tokens[0] != "P3") {
        return Err("Unsupported PPM format (expected P6 or P3)".into());
    }
    let w: u32 = tokens[1].parse().map_err(|_| "Invalid PPM width")?;
    let h: u32 = tokens[2].parse().map_err(|_| "Invalid PPM height")?;
    let maxval: u32 = tokens[3].parse().map_err(|_| "Invalid PPM maxval")?;
    if w == 0 || h == 0 || maxval == 0 || maxval > 65535 {
        return Err("Invalid PPM dimensions/maxval".into());
    }
    let total = (w as usize) * (h as usize);
    let mut bgra = Vec::with_capacity(total * 4);
    if tokens[0] == "P6" {
        if pos < data.len() && data[pos].is_ascii_whitespace() {
            pos += 1;
        }
        let bpc = if maxval > 255 { 2usize } else { 1usize };
        let need = total * 3 * bpc;
        if pos + need > data.len() {
            return Err("Truncated P6 PPM data".into());
        }
        let scale = |v: u32| ((v * 255 + maxval / 2) / maxval).min(255) as u8;
        for i in 0..total {
            let base = pos + i * 3 * bpc;
            let (r, g, b) = if bpc == 1 {
                (u32::from(data[base]), u32::from(data[base + 1]), u32::from(data[base + 2]))
            } else {
                (
                    u32::from(u16::from_be_bytes([data[base], data[base + 1]])),
                    u32::from(u16::from_be_bytes([data[base + 2], data[base + 3]])),
                    u32::from(u16::from_be_bytes([data[base + 4], data[base + 5]])),
                )
            };
            bgra.extend_from_slice(&[scale(b), scale(g), scale(r), 255]);
        }
    } else {
        let rest = String::from_utf8_lossy(&data[pos..]);
        let nums: Vec<u32> = rest
            .split_whitespace()
            .filter_map(|t| t.parse::<u32>().ok())
            .collect();
        if nums.len() < total * 3 {
            return Err("Truncated P3 PPM data".into());
        }
        let scale = |v: u32| ((v * 255 + maxval / 2) / maxval).min(255) as u8;
        for chunk in nums[..total * 3].chunks_exact(3) {
            bgra.extend_from_slice(&[scale(chunk[2]), scale(chunk[1]), scale(chunk[0]), 255]);
        }
    }
    Ok((w, h, bgra))
}

struct InflateBits<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u32,
    bit_cnt: u8,
}

impl<'a> InflateBits<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, bit_buf: 0, bit_cnt: 0 }
    }
    fn read_bits(&mut self, n: u8) -> R<u32> {
        while self.bit_cnt < n {
            if self.pos >= self.data.len() {
                return Err("Unexpected EOF in DEFLATE stream".into());
            }
            self.bit_buf |= u32::from(self.data[self.pos]) << self.bit_cnt;
            self.pos += 1;
            self.bit_cnt += 8;
        }
        let mask = if n == 32 { u32::MAX } else { (1u32 << n) - 1 };
        let val = self.bit_buf & mask;
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(val)
    }
    fn align_byte(&mut self) {
        let drop = self.bit_cnt & 7;
        self.bit_buf >>= drop;
        self.bit_cnt -= drop;
    }
    fn read_u16_le(&mut self) -> R<u16> {
        let lo = self.read_bits(8)? as u16;
        let hi = self.read_bits(8)? as u16;
        Ok(lo | (hi << 8))
    }
}

struct HuffTable {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffTable {
    fn build(lengths: &[u8]) -> R<Self> {
        let mut counts = [0u16; 16];
        for &len in lengths {
            if len as usize >= 16 {
                return Err("Invalid Huffman code length".into());
            }
            if len > 0 {
                counts[len as usize] += 1;
            }
        }
        let mut offsets = [0u16; 16];
        let mut sum = 0u16;
        for bits in 1..16 {
            offsets[bits] = sum;
            sum = sum.saturating_add(counts[bits]);
        }
        let mut symbols = vec![0u16; sum as usize];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let idx = offsets[len as usize] as usize;
                symbols[idx] = sym as u16;
                offsets[len as usize] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode(&self, br: &mut InflateBits<'_>) -> R<u16> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for bits in 1..16 {
            code |= br.read_bits(1)? as i32;
            let count = i32::from(self.counts[bits]);
            if code - count < first {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("Invalid Huffman symbol in DEFLATE stream".into())
    }
}

fn inflate_zlib(zlib: &[u8], max_out: usize) -> R<Vec<u8>> {
    if zlib.len() < 6 || (zlib[0] & 0x0F) != 8 {
        return Err("Unsupported zlib header in PNG".into());
    }
    let header_u16 = u16::from_be_bytes([zlib[0], zlib[1]]);
    if header_u16 % 31 != 0 {
        return Err("Invalid zlib header check bits".into());
    }
    let mut start = 2usize;
    if (zlib[1] & 0x20) != 0 {
        start += 4;
    }
    if start > zlib.len() {
        return Err("Truncated zlib stream".into());
    }
    let mut br = InflateBits::new(&zlib[start..]);
    let mut out = Vec::new();
    const LEN_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        if btype == 0 {
            br.align_byte();
            let len = br.read_u16_le()? as usize;
            let nlen = br.read_u16_le()? as usize;
            if (len ^ 0xFFFF) != nlen {
                return Err("DEFLATE stored block length mismatch".into());
            }
            if out.len().saturating_add(len) > max_out {
                return Err("PNG inflate exceeds image buffer bound".into());
            }
            for _ in 0..len {
                out.push(br.read_bits(8)? as u8);
            }
        } else if btype == 1 || btype == 2 {
            let (lit_tbl, dist_tbl) = if btype == 1 {
                let mut lit = vec![8u8; 288];
                for v in &mut lit[144..256] { *v = 9; }
                for v in &mut lit[256..280] { *v = 7; }
                let dist = vec![5u8; 32];
                (HuffTable::build(&lit)?, HuffTable::build(&dist)?)
            } else {
                let hlit = br.read_bits(5)? as usize + 257;
                let hdist = br.read_bits(5)? as usize + 1;
                let hclen = br.read_bits(4)? as usize + 4;
                let mut cl_lens = [0u8; 19];
                for i in 0..hclen {
                    cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                }
                let cl_tbl = HuffTable::build(&cl_lens)?;
                let mut all_lens = Vec::with_capacity(hlit + hdist);
                while all_lens.len() < hlit + hdist {
                    let sym = cl_tbl.decode(&mut br)?;
                    match sym {
                        0..=15 => all_lens.push(sym as u8),
                        16 => {
                            let prev = *all_lens.last().ok_or("DEFLATE repeat with empty lengths")?;
                            let rep = br.read_bits(2)? as usize + 3;
                            for _ in 0..rep { all_lens.push(prev); }
                        }
                        17 => {
                            let rep = br.read_bits(3)? as usize + 3;
                            for _ in 0..rep { all_lens.push(0); }
                        }
                        18 => {
                            let rep = br.read_bits(7)? as usize + 11;
                            for _ in 0..rep { all_lens.push(0); }
                        }
                        _ => return Err("Invalid code length symbol".into()),
                    }
                }
                (
                    HuffTable::build(&all_lens[..hlit])?,
                    HuffTable::build(&all_lens[hlit..hlit + hdist])?,
                )
            };
            loop {
                let sym = lit_tbl.decode(&mut br)? as usize;
                if sym < 256 {
                    if out.len() >= max_out {
                        return Err("PNG inflate exceeds image buffer bound".into());
                    }
                    out.push(sym as u8);
                } else if sym == 256 {
                    break;
                } else if sym <= 285 {
                    let li = sym - 257;
                    let length = LEN_BASE[li] + br.read_bits(LEN_EXTRA[li])? as usize;
                    let di = dist_tbl.decode(&mut br)? as usize;
                    if di >= DIST_BASE.len() {
                        return Err("Invalid DEFLATE distance symbol".into());
                    }
                    let dist = DIST_BASE[di] + br.read_bits(DIST_EXTRA[di])? as usize;
                    if dist == 0 || dist > out.len() {
                        return Err("Invalid DEFLATE backreference".into());
                    }
                    if out.len().saturating_add(length) > max_out {
                        return Err("PNG inflate exceeds image buffer bound".into());
                    }
                    for _ in 0..length {
                        let b = out[out.len() - dist];
                        out.push(b);
                    }
                } else {
                    return Err("Invalid DEFLATE literal/length symbol".into());
                }
            }
        } else {
            return Err("Invalid DEFLATE block type".into());
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(out)
}

fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let p = i32::from(a) + i32::from(b) - i32::from(c);
    let pa = (p - i32::from(a)).abs();
    let pb = (p - i32::from(b)).abs();
    let pc = (p - i32::from(c)).abs();
    if pa <= pb && pa <= pc { a } else if pb <= pc { b } else { c }
}

fn decode_png(data: &[u8]) -> R<(u32, u32, Vec<u8>)> {
    if data.len() < 33 || &data[..8] != b"\x89PNG\r\n\x1a\n" {
        return Err("Invalid PNG signature".into());
    }
    let mut pos = 8usize;
    let mut w = 0u32;
    let mut h = 0u32;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut trns: Vec<u8> = Vec::new();
    let mut idat = Vec::new();
    while pos + 12 <= data.len() {
        let len = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        let kind = &data[pos + 4..pos + 8];
        if pos + 12 + len > data.len() {
            return Err("Truncated PNG chunk".into());
        }
        let body = &data[pos + 8..pos + 8 + len];
        match kind {
            b"IHDR" if len >= 13 => {
                w = u32::from_be_bytes([body[0], body[1], body[2], body[3]]);
                h = u32::from_be_bytes([body[4], body[5], body[6], body[7]]);
                bit_depth = body[8];
                color_type = body[9];
                if body[10] != 0 || body[11] != 0 || body[12] != 0 {
                    return Err("Interlaced or non-standard PNG compression unsupported".into());
                }
            }
            b"PLTE" => {
                for rgb in body.chunks_exact(3) {
                    palette.push([rgb[0], rgb[1], rgb[2]]);
                }
            }
            b"tRNS" => trns = body.to_vec(),
            b"IDAT" => idat.extend_from_slice(body),
            b"IEND" => break,
            _ => {}
        }
        pos += 12 + len;
    }
    if w == 0 || h == 0 || bit_depth != 8 {
        return Err(format!("Unsupported PNG geometry/depth {w}x{h} depth={bit_depth}"));
    }
    let bpp = match color_type {
        0 | 3 => 1usize,
        2 => 3,
        4 => 2,
        6 => 4,
        _ => return Err(format!("Unsupported PNG color type {color_type}")),
    };
    let stride = (w as usize) * bpp;
    let expected = (stride + 1).saturating_mul(h as usize);
    let raw = inflate_zlib(&idat, expected.saturating_add(64))?;
    if raw.len() < expected {
        return Err("Truncated inflated PNG scanlines".into());
    }
    let mut prev = vec![0u8; stride];
    let mut cur = vec![0u8; stride];
    let mut bgra = Vec::with_capacity((w as usize) * (h as usize) * 4);
    for y in 0..h as usize {
        let row = &raw[y * (stride + 1)..(y + 1) * (stride + 1)];
        let filter = row[0];
        let src = &row[1..];
        for i in 0..stride {
            let a = if i >= bpp { cur[i - bpp] } else { 0 };
            let b = prev[i];
            let c = if i >= bpp { prev[i - bpp] } else { 0 };
            cur[i] = match filter {
                0 => src[i],
                1 => src[i].wrapping_add(a),
                2 => src[i].wrapping_add(b),
                3 => src[i].wrapping_add(((u16::from(a) + u16::from(b)) / 2) as u8),
                4 => src[i].wrapping_add(paeth_predictor(a, b, c)),
                _ => return Err(format!("Invalid PNG filter byte {filter}")),
            };
        }
        match color_type {
            0 => {
                for &g in &cur {
                    bgra.extend_from_slice(&[g, g, g, 255]);
                }
            }
            2 => {
                for px in cur.chunks_exact(3) {
                    bgra.extend_from_slice(&[px[2], px[1], px[0], 255]);
                }
            }
            3 => {
                for &idx in &cur {
                    let rgb = palette.get(idx as usize).copied().unwrap_or([0, 0, 0]);
                    let a = trns.get(idx as usize).copied().unwrap_or(255);
                    bgra.extend_from_slice(&[rgb[2], rgb[1], rgb[0], a]);
                }
            }
            4 => {
                for px in cur.chunks_exact(2) {
                    bgra.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
                }
            }
            6 => {
                for px in cur.chunks_exact(4) {
                    bgra.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
                }
            }
            _ => unreachable!(),
        }
        prev.copy_from_slice(&cur);
    }
    Ok((w, h, bgra))
}

pub fn decode_image_to_bgra_frame(path: &Path) -> R<Frame> {
    if !path.is_file() {
        return Err(format!("Image source '{}' does not exist", path.display()));
    }
    let bytes = fs::read(path).map_err(|e| format!("Read {}: {e}", path.display()))?;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let (w, h, bgra) = match ext.as_str() {
        "png" => decode_png(&bytes)?,
        "bmp" => decode_bmp(&bytes)?,
        "ppm" => decode_ppm(&bytes)?,
        "tga" => decode_tga(&bytes)?,
        _ => {
            if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
                decode_png(&bytes)?
            } else if bytes.starts_with(b"BM") {
                decode_bmp(&bytes)?
            } else if bytes.starts_with(b"P6") || bytes.starts_with(b"P3") {
                decode_ppm(&bytes)?
            } else {
                decode_tga(&bytes)?
            }
        }
    };
    Frame::from_bgra(w, h, 0, bgra)
}

/// First-class OBS-parity Image / Image Slideshow scene source.
pub struct ImageFrameSource {
    paths: Vec<PathBuf>,
    slide_index: usize,
    slide_interval: Duration,
    last_switch: Instant,
    last_mtime: Option<SystemTime>,
    cached: Option<Frame>,
    reload_on_change: bool,
    pts_ms: u64,
}

impl ImageFrameSource {
    /// Open a single image file, a directory of images (slideshow), or a
    /// `|`-separated list of image paths (`image:<path>` or `<path>`).
    pub fn open_spec(spec: &str) -> R<Self> {
        let trimmed = spec.trim();
        let body = trimmed.strip_prefix("image:").unwrap_or(trimmed).trim();
        if body.is_empty() {
            return Err("Image source requires a file path or directory".into());
        }
        let mut slide_ms = 5_000u64;
        let mut paths = Vec::new();
        for part in body.split('|') {
            let p = part.trim();
            if let Some(val) = p.strip_prefix("interval_ms=") {
                if let Ok(ms) = val.parse::<u64>() {
                    slide_ms = ms.max(100);
                }
                continue;
            }
            if !p.is_empty() {
                let pb = PathBuf::from(p);
                if pb.is_dir() {
                    let mut entries: Vec<PathBuf> = fs::read_dir(&pb)
                        .map_err(|e| format!("Read image directory {}: {e}", pb.display()))?
                        .flatten()
                        .map(|e| e.path())
                        .filter(|p| {
                            p.is_file()
                                && p.extension()
                                    .and_then(|e| e.to_str())
                                    .is_some_and(|e| {
                                        matches!(
                                            e.to_ascii_lowercase().as_str(),
                                            "png" | "bmp" | "ppm" | "tga"
                                        )
                                    })
                        })
                        .collect();
                    entries.sort();
                    paths.extend(entries);
                } else {
                    paths.push(pb);
                }
            }
        }
        if paths.is_empty() {
            return Err(format!("Image source '{spec}' matched no supported image files"));
        }
        let first_frame = decode_image_to_bgra_frame(&paths[0])?;
        let mtime = fs::metadata(&paths[0]).ok().and_then(|m| m.modified().ok());
        Ok(Self {
            paths,
            slide_index: 0,
            slide_interval: Duration::from_millis(slide_ms),
            last_switch: Instant::now(),
            last_mtime: mtime,
            cached: Some(first_frame),
            reload_on_change: true,
            pts_ms: 0,
        })
    }

    pub fn open(path: &Path) -> R<Self> {
        Self::open_spec(&path.to_string_lossy())
    }
}

impl FrameSource for ImageFrameSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        if self.paths.len() > 1 && self.last_switch.elapsed() >= self.slide_interval {
            self.slide_index = (self.slide_index + 1) % self.paths.len();
            self.last_switch = Instant::now();
            self.last_mtime = None;
            self.cached = None;
        }
        let cur_path = &self.paths[self.slide_index];
        if self.reload_on_change {
            let mtime = fs::metadata(cur_path).ok().and_then(|m| m.modified().ok());
            if mtime != self.last_mtime || self.cached.is_none() {
                if let Ok(frame) = decode_image_to_bgra_frame(cur_path) {
                    self.cached = Some(frame);
                    self.last_mtime = mtime;
                }
            }
        }
        let out = self.cached.as_mut().map(|f| {
            let mut cloned = f.clone();
            cloned.pts_ms = self.pts_ms;
            self.pts_ms = self.pts_ms.saturating_add(33);
            cloned
        });
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// 2. TextFrameSource (Pure-Rust Overlay / Lower-Third / File-Backed Text)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextAlign {
    Left,
    Center,
    Right,
}

#[derive(Clone, Debug)]
pub struct TextSourceConfig {
    pub text: String,
    pub read_from_file: Option<PathBuf>,
    pub font_size: u32,
    pub color_bgra: [u8; 4],
    pub bg_color_bgra: [u8; 4],
    pub outline_px: u32,
    pub outline_color_bgra: [u8; 4],
    pub shadow: bool,
    pub align: TextAlign,
    pub padding_px: u32,
    pub width: u32,
    pub height: u32,
    pub scroll_px_per_frame: i32,
}

impl TextSourceConfig {
    pub fn parse_spec(spec: &str, default_w: u32, default_h: u32) -> Self {
        let trimmed = spec.trim();
        let body = trimmed.strip_prefix("text:").unwrap_or(trimmed);
        let mut cfg = Self {
            text: String::new(),
            read_from_file: None,
            font_size: 32,
            color_bgra: [255, 255, 255, 255],
            bg_color_bgra: [0, 0, 0, 0],
            outline_px: 1,
            outline_color_bgra: [0, 0, 0, 220],
            shadow: false,
            align: TextAlign::Left,
            padding_px: 12,
            width: default_w.clamp(64, 4096),
            height: default_h.clamp(32, 4096),
            scroll_px_per_frame: 0,
        };
        let mut text_parts = Vec::new();
        for part in body.split('|') {
            if let Some(v) = part.strip_prefix("file=") {
                cfg.read_from_file = Some(PathBuf::from(v.trim()));
            } else if let Some(v) = part.strip_prefix("file:") {
                cfg.read_from_file = Some(PathBuf::from(v.trim()));
            } else if let Some(v) = part.strip_prefix("size=") {
                if let Ok(sz) = v.trim().parse::<u32>() {
                    cfg.font_size = sz.clamp(8, 256);
                }
            } else if let Some(v) = part.strip_prefix("color=") {
                if let Some(c) = parse_css_color_bgra(v) {
                    cfg.color_bgra = c;
                }
            } else if let Some(v) = part.strip_prefix("bg=") {
                if let Some(c) = parse_css_color_bgra(v) {
                    cfg.bg_color_bgra = c;
                }
            } else if let Some(v) = part.strip_prefix("outline=") {
                if let Ok(o) = v.trim().parse::<u32>() {
                    cfg.outline_px = o.min(8);
                }
            } else if let Some(v) = part.strip_prefix("outline_color=") {
                if let Some(c) = parse_css_color_bgra(v) {
                    cfg.outline_color_bgra = c;
                }
            } else if let Some(v) = part.strip_prefix("shadow=") {
                cfg.shadow = matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes");
            } else if let Some(v) = part.strip_prefix("align=") {
                cfg.align = match v.trim().to_ascii_lowercase().as_str() {
                    "center" => TextAlign::Center,
                    "right" => TextAlign::Right,
                    _ => TextAlign::Left,
                };
            } else if let Some(v) = part.strip_prefix("width=") {
                if let Ok(w) = v.trim().parse::<u32>() {
                    cfg.width = w.clamp(16, 4096);
                }
            } else if let Some(v) = part.strip_prefix("height=") {
                if let Ok(h) = v.trim().parse::<u32>() {
                    cfg.height = h.clamp(16, 4096);
                }
            } else if let Some(v) = part.strip_prefix("scroll=") {
                if let Ok(s) = v.trim().parse::<i32>() {
                    cfg.scroll_px_per_frame = s.clamp(-64, 64);
                }
            } else {
                text_parts.push(part);
            }
        }
        cfg.text = text_parts.join("|");
        if cfg.text.is_empty() && cfg.read_from_file.is_none() {
            cfg.text = "Text".to_owned();
        }
        cfg
    }
}

/// First-class OBS-parity Text (FreeType / GDI+) scene source.
pub struct TextFrameSource {
    cfg: TextSourceConfig,
    last_mtime: Option<SystemTime>,
    cached_text: String,
    scroll_offset: i32,
    pts_ms: u64,
}

impl TextFrameSource {
    pub fn new(cfg: TextSourceConfig) -> Self {
        let mut s = Self {
            cached_text: cfg.text.clone(),
            cfg,
            last_mtime: None,
            scroll_offset: 0,
            pts_ms: 0,
        };
        s.refresh_file();
        s
    }

    pub fn from_spec(spec: &str, width: u32, height: u32) -> Self {
        Self::new(TextSourceConfig::parse_spec(spec, width, height))
    }

    fn refresh_file(&mut self) {
        if let Some(ref path) = self.cfg.read_from_file {
            let mtime = fs::metadata(path).ok().and_then(|m| m.modified().ok());
            if mtime != self.last_mtime {
                if let Ok(contents) = fs::read_to_string(path) {
                    self.cached_text = contents.trim_end_matches(['\r', '\n']).to_owned();
                    self.last_mtime = mtime;
                }
            }
        }
    }

    pub fn render_once(&mut self) -> R<Frame> {
        self.refresh_file();
        let w = self.cfg.width.max(16);
        let h = self.cfg.height.max(16);
        let mut bgra = vec![0u8; (w as usize) * (h as usize) * 4];
        if self.cfg.bg_color_bgra[3] > 0 {
            for px in bgra.chunks_exact_mut(4) {
                px.copy_from_slice(&self.cfg.bg_color_bgra);
            }
        }
        let scale = (self.cfg.font_size / 8).max(1) as i32;
        let char_w = (8 * scale).max(1);
        let line_h = (10 * scale).max(8);
        let pad = self.cfg.padding_px as i32;
        let inner_w = (w as i32 - pad * 2).max(char_w);
        let max_chars = (inner_w / char_w).max(1) as usize;
        let lines = if self.cfg.scroll_px_per_frame != 0 {
            vec![self.cached_text.replace('\n', " ")]
        } else {
            wrap_text_lines(&self.cached_text, max_chars)
        };
        let total_h = (lines.len() as i32) * line_h;
        let mut y = ((h as i32 - total_h) / 2).max(pad);
        for line in &lines {
            let line_px = (line.chars().count() as i32) * char_w;
            let mut x = match self.cfg.align {
                TextAlign::Left => pad,
                TextAlign::Center => ((w as i32 - line_px) / 2).max(pad),
                TextAlign::Right => (w as i32 - pad - line_px).max(pad),
            };
            if self.cfg.scroll_px_per_frame != 0 {
                let span = (w as i32 + line_px).max(1);
                x = w as i32 - ((self.scroll_offset.rem_euclid(span)) as i32);
            }
            draw_text_line(
                &mut bgra,
                w,
                h,
                x,
                y,
                line,
                self.cfg.font_size,
                self.cfg.color_bgra,
                self.cfg.outline_px,
                self.cfg.outline_color_bgra,
                self.cfg.shadow,
            );
            y += line_h;
            if y >= h as i32 {
                break;
            }
        }
        if self.cfg.scroll_px_per_frame != 0 {
            self.scroll_offset = self.scroll_offset.wrapping_add(self.cfg.scroll_px_per_frame);
        }
        let pts = self.pts_ms;
        self.pts_ms = self.pts_ms.saturating_add(33);
        Frame::from_bgra(w, h, pts, bgra)
    }
}

impl FrameSource for TextFrameSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        Ok(Some(self.render_once()?))
    }
}

// ---------------------------------------------------------------------------
// 3. BrowserFrameSource (Pure-Rust HTML/CSS/SVG Scene Source — Zero WebView)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct BrowserSourceConfig {
    pub url_or_source: String,
    pub width: u32,
    pub height: u32,
    pub custom_css: String,
    pub refresh_interval_ms: u64,
    pub transparent_background: bool,
}

impl BrowserSourceConfig {
    pub fn parse_spec(spec: &str, default_w: u32, default_h: u32) -> Self {
        let trimmed = spec.trim();
        let body = trimmed.strip_prefix("browser:").unwrap_or(trimmed).trim();
        let mut cfg = Self {
            url_or_source: String::new(),
            width: default_w.clamp(64, 4096),
            height: default_h.clamp(64, 4096),
            custom_css: String::new(),
            refresh_interval_ms: 5_000,
            transparent_background: true,
        };
        if body.starts_with("html:") || body.starts_with('<') {
            cfg.url_or_source = body.to_owned();
            return cfg;
        }
        let mut main_parts = Vec::new();
        for part in body.split('|') {
            if let Some(v) = part.strip_prefix("width=") {
                if let Ok(w) = v.trim().parse::<u32>() {
                    cfg.width = w.clamp(64, 4096);
                }
            } else if let Some(v) = part.strip_prefix("height=") {
                if let Ok(h) = v.trim().parse::<u32>() {
                    cfg.height = h.clamp(64, 4096);
                }
            } else if let Some(v) = part.strip_prefix("css=") {
                cfg.custom_css = v.to_owned();
            } else if let Some(v) = part.strip_prefix("refresh_ms=") {
                if let Ok(ms) = v.trim().parse::<u64>() {
                    cfg.refresh_interval_ms = ms.clamp(250, 300_000);
                }
            } else if let Some(v) = part.strip_prefix("transparent=") {
                cfg.transparent_background =
                    matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes");
            } else {
                main_parts.push(part);
            }
        }
        cfg.url_or_source = main_parts.join("|");
        cfg
    }
}

fn fetch_browser_document(src: &str, timeout: Duration) -> R<String> {
    let trimmed = src.trim();
    if let Some(inline) = trimmed.strip_prefix("html:") {
        return Ok(inline.to_owned());
    }
    if trimmed.starts_with('<') {
        return Ok(trimmed.to_owned());
    }
    if let Some(file_path) = trimmed.strip_prefix("file://") {
        let p = file_path.trim_start_matches('/');
        let candidate = if Path::new(file_path).is_file() {
            Path::new(file_path)
        } else {
            Path::new(p)
        };
        return fs::read_to_string(candidate)
            .map_err(|e| format!("Read browser file {}: {e}", candidate.display()));
    }
    if Path::new(trimmed).is_file() {
        return fs::read_to_string(trimmed)
            .map_err(|e| format!("Read browser file {trimmed}: {e}"));
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("https://") || lower.starts_with("http://") {
        let https = lower.starts_with("https://");
        let rest = if https { &trimmed[8..] } else { &trimmed[7..] };
        let (authority, path) = match rest.find('/') {
            Some(pos) => (&rest[..pos], &rest[pos..]),
            None => (rest, "/"),
        };
        let default_port = if https { 443u16 } else { 80u16 };
        let (host, port) = if let Some(stripped) = authority.strip_prefix('[') {
            let end = stripped.find(']').ok_or("Malformed IPv6 host in browser URL")?;
            let h = &stripped[..end];
            let p = stripped[end + 1..]
                .strip_prefix(':')
                .and_then(|v| v.parse::<u16>().ok())
                .unwrap_or(default_port);
            (h, p)
        } else if let Some((h, p)) = authority.rsplit_once(':') {
            (h, p.parse::<u16>().map_err(|_| "Invalid port in browser URL")?)
        } else {
            (authority, default_port)
        };
        if https {
            let reply = disc_os_ffi::tls_http::send(&disc_os_ffi::tls_http::Request {
                verb: "GET",
                host,
                port,
                path,
                headers: &[("User-Agent", "DiscLibrary-SceneBrowser")],
                body: &[],
                connect_timeout: timeout,
                timeout,
                max_reply: 4 * 1024 * 1024,
            })?;
            if reply.code >= 400 {
                return Err(format!("Browser source HTTP status {}", reply.code));
            }
            return Ok(String::from_utf8_lossy(&reply.body).into_owned());
        }
        // Plain HTTP fetch
        let addrs: Vec<_> = (host, port)
            .to_socket_addrs()
            .map_err(|e| format!("Resolve browser URL {host}:{port}: {e}"))?
            .collect();
        let addr = addrs
            .first()
            .ok_or_else(|| format!("Browser URL {host}:{port} resolved to no address"))?;
        let mut stream = TcpStream::connect_timeout(addr, timeout)
            .map_err(|e| format!("Connect browser URL {host}:{port}: {e}"))?;
        let _ = stream.set_read_timeout(Some(timeout));
        let _ = stream.set_write_timeout(Some(timeout));
        let req = format!(
            "GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nUser-Agent: DiscLibrary-SceneBrowser\r\nConnection: close\r\n\r\n"
        );
        stream
            .write_all(req.as_bytes())
            .map_err(|e| format!("Send browser HTTP request: {e}"))?;
        let mut raw = Vec::new();
        let _ = stream.take(4 * 1024 * 1024).read_to_end(&mut raw);
        let head_end = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .map(|p| p + 4)
            .unwrap_or(0);
        return Ok(String::from_utf8_lossy(&raw[head_end..]).into_owned());
    }
    Err(format!(
        "Browser source requires http(s):// URL, local HTML/SVG file, or html:<markup>, got '{trimmed}'"
    ))
}

fn decode_html_entities(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(pos) = rest.find('&') {
        out.push_str(&rest[..pos]);
        rest = &rest[pos + 1..];
        if let Some(semi) = rest.find(';') {
            let ent = &rest[..semi];
            match ent {
                "amp" => out.push('&'),
                "lt" => out.push('<'),
                "gt" => out.push('>'),
                "quot" => out.push('"'),
                "apos" => out.push('\''),
                "nbsp" => out.push(' '),
                _ if ent.starts_with('#') => {
                    let cp = if let Some(hex) = ent.strip_prefix("#x").or_else(|| ent.strip_prefix("#X")) {
                        u32::from_str_radix(hex, 16).ok()
                    } else {
                        ent[1..].parse::<u32>().ok()
                    };
                    if let Some(c) = cp.and_then(char::from_u32) {
                        out.push(c);
                    }
                }
                _ => {
                    out.push('&');
                    out.push_str(ent);
                    out.push(';');
                }
            }
            rest = &rest[semi + 1..];
        } else {
            out.push('&');
        }
    }
    out.push_str(rest);
    out
}

#[derive(Clone, Default)]
struct CssProps {
    bg: Option<[u8; 4]>,
    color: Option<[u8; 4]>,
    font_size: Option<u32>,
    padding: Option<i32>,
    border_px: Option<i32>,
    border_color: Option<[u8; 4]>,
    align: Option<TextAlign>,
    hidden: bool,
}

impl CssProps {
    fn apply_decls(&mut self, decls: &str) {
        for item in decls.split(';') {
            let Some((k, v)) = item.split_once(':') else {
                continue;
            };
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim();
            match key.as_str() {
                "background" | "background-color" => {
                    if let Some(c) = parse_css_color_bgra(val)
                        .or_else(|| val.split_whitespace().find_map(parse_css_color_bgra))
                    {
                        self.bg = Some(c);
                    }
                }
                "color" => {
                    if let Some(c) = parse_css_color_bgra(val) {
                        self.color = Some(c);
                    }
                }
                "font-size" => {
                    let num: String = val
                        .chars()
                        .take_while(|c| c.is_ascii_digit() || *c == '.')
                        .collect();
                    if let Ok(px) = num.parse::<f32>() {
                        self.font_size = Some((px.round() as u32).clamp(8, 128));
                    }
                }
                "padding" => {
                    let num: String = val
                        .chars()
                        .take_while(|c| c.is_ascii_digit())
                        .collect();
                    if let Ok(px) = num.parse::<i32>() {
                        self.padding = Some(px.clamp(0, 256));
                    }
                }
                "border" => {
                    for tok in val.split_whitespace() {
                        if let Some(px_s) = tok.strip_suffix("px") {
                            if let Ok(px) = px_s.parse::<i32>() {
                                self.border_px = Some(px.clamp(1, 32));
                            }
                        } else if let Some(c) = parse_css_color_bgra(tok) {
                            self.border_color = Some(c);
                        }
                    }
                }
                "text-align" => {
                    self.align = Some(match val.to_ascii_lowercase().as_str() {
                        "center" => TextAlign::Center,
                        "right" => TextAlign::Right,
                        _ => TextAlign::Left,
                    });
                }
                "display" => {
                    if val.eq_ignore_ascii_case("none") {
                        self.hidden = true;
                    }
                }
                _ => {}
            }
        }
    }
}

fn parse_stylesheet(css: &str, rules: &mut HashMap<String, CssProps>) {
    let mut rest = css;
    while let Some(open) = rest.find('{') {
        let sel_str = rest[..open].trim();
        let after = &rest[open + 1..];
        let Some(close) = after.find('}') else { break };
        let decls = &after[..close];
        for sel in sel_str.split(',') {
            let key = sel.trim().to_ascii_lowercase();
            if !key.is_empty() {
                rules.entry(key).or_default().apply_decls(decls);
            }
        }
        rest = &after[close + 1..];
    }
}

fn extract_attr<'a>(attrs: &'a str, name: &str) -> Option<&'a str> {
    let lower = attrs.to_ascii_lowercase();
    let needle = format!("{name}=");
    let pos = lower.find(&needle)?;
    let after = &attrs[pos + needle.len()..];
    let after = after.trim_start();
    if let Some(q) = after.strip_prefix('"') {
        q.split('"').next()
    } else if let Some(q) = after.strip_prefix('\'') {
        q.split('\'').next()
    } else {
        after.split_whitespace().next()
    }
}

/// Pure-Rust HTML/CSS/SVG rasterizer producing a real BGRA `Frame`.
pub fn render_html_css_to_frame(
    markup: &str,
    custom_css: &str,
    width: u32,
    height: u32,
    transparent_background: bool,
    pts_ms: u64,
) -> R<Frame> {
    let w = width.clamp(16, 4096);
    let h = height.clamp(16, 4096);
    let mut rules: HashMap<String, CssProps> = HashMap::new();

    // Extract inline <style> blocks
    let lower_all = markup.to_ascii_lowercase();
    let mut scan = 0usize;
    while let Some(s_rel) = lower_all[scan..].find("<style") {
        let s_pos = scan + s_rel;
        let Some(gt_rel) = lower_all[s_pos..].find('>') else { break };
        let content_start = s_pos + gt_rel + 1;
        let Some(end_rel) = lower_all[content_start..].find("</style>") else { break };
        parse_stylesheet(&markup[content_start..content_start + end_rel], &mut rules);
        scan = content_start + end_rel + 8;
    }
    if !custom_css.is_empty() {
        parse_stylesheet(custom_css, &mut rules);
    }

    let body_props = rules.get("body").cloned().unwrap_or_default();
    let base_bg = body_props.bg.unwrap_or(if transparent_background {
        [0, 0, 0, 0]
    } else {
        [255, 255, 255, 255]
    });
    let base_fg = body_props.color.unwrap_or(if base_bg[3] > 128 && base_bg[0] > 128 {
        [20, 20, 20, 255]
    } else {
        [255, 255, 255, 255]
    });
    let mut bgra = vec![0u8; (w as usize) * (h as usize) * 4];
    if base_bg[3] > 0 {
        for px in bgra.chunks_exact_mut(4) {
            px.copy_from_slice(&base_bg);
        }
    }

    // Tokenize tags & text, laying out blocks, boxes, SVG primitives, and text.
    let mut cursor_y = body_props.padding.unwrap_or(16);
    let base_x = body_props.padding.unwrap_or(16);
    let mut style_stack: Vec<CssProps> = vec![CssProps {
        bg: None,
        color: Some(base_fg),
        font_size: Some(body_props.font_size.unwrap_or(24)),
        padding: Some(0),
        border_px: None,
        border_color: None,
        align: body_props.align,
        hidden: false,
    }];
    let mut skip_depth = 0usize;

    let bytes = markup.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            let Some(gt_rel) = markup[i..].find('>') else { break };
            let tag_raw = &markup[i + 1..i + gt_rel];
            i += gt_rel + 1;
            let trimmed = tag_raw.trim();
            if trimmed.starts_with('!') || trimmed.starts_with('?') {
                continue;
            }
            if let Some(closing) = trimmed.strip_prefix('/') {
                let name = closing.trim().to_ascii_lowercase();
                if matches!(name.as_str(), "style" | "script" | "head" | "title") {
                    skip_depth = skip_depth.saturating_sub(1);
                    continue;
                }
                if style_stack.len() > 1 {
                    style_stack.pop();
                }
                if matches!(
                    name.as_str(),
                    "div" | "p" | "section" | "header" | "main" | "footer" | "h1" | "h2" | "h3" | "h4" | "li" | "tr"
                ) {
                    cursor_y += 6;
                }
                continue;
            }
            let self_closing = trimmed.ends_with('/');
            let inner = trimmed.trim_end_matches('/').trim();
            let (tag_name_raw, attrs) = match inner.find(char::is_whitespace) {
                Some(p) => (&inner[..p], &inner[p..]),
                None => (inner, ""),
            };
            let tag = tag_name_raw.to_ascii_lowercase();
            if matches!(tag.as_str(), "style" | "script" | "head" | "title") {
                if !self_closing {
                    skip_depth += 1;
                }
                continue;
            }
            if skip_depth > 0 {
                continue;
            }
            if tag == "br" {
                let fs = style_stack
                    .last()
                    .and_then(|s| s.font_size)
                    .unwrap_or(24) as i32;
                cursor_y += fs + 4;
                continue;
            }
            if tag == "hr" {
                fill_rect(
                    &mut bgra,
                    w,
                    h,
                    base_x,
                    cursor_y + 4,
                    (w as i32 - base_x * 2).max(1),
                    2,
                    [160, 160, 160, 220],
                );
                cursor_y += 12;
                continue;
            }
            // SVG geometric primitives (<rect>, <circle>, <line>)
            if tag == "rect" {
                let rx = extract_attr(attrs, "x").and_then(|v| v.parse::<i32>().ok()).unwrap_or(0);
                let ry = extract_attr(attrs, "y").and_then(|v| v.parse::<i32>().ok()).unwrap_or(0);
                let rw = extract_attr(attrs, "width").and_then(|v| v.parse::<i32>().ok()).unwrap_or(w as i32);
                let rh = extract_attr(attrs, "height").and_then(|v| v.parse::<i32>().ok()).unwrap_or(h as i32);
                let fill = extract_attr(attrs, "fill")
                    .and_then(parse_css_color_bgra)
                    .unwrap_or([200, 160, 60, 255]);
                fill_rect(&mut bgra, w, h, rx, ry, rw, rh, fill);
                if let Some(sc) = extract_attr(attrs, "stroke").and_then(parse_css_color_bgra) {
                    let sw = extract_attr(attrs, "stroke-width")
                        .and_then(|v| v.parse::<i32>().ok())
                        .unwrap_or(1);
                    stroke_rect(&mut bgra, w, h, rx, ry, rw, rh, sw, sc);
                }
                continue;
            }
            if tag == "circle" {
                let cx = extract_attr(attrs, "cx").and_then(|v| v.parse::<i32>().ok()).unwrap_or(w as i32 / 2);
                let cy = extract_attr(attrs, "cy").and_then(|v| v.parse::<i32>().ok()).unwrap_or(h as i32 / 2);
                let r = extract_attr(attrs, "r").and_then(|v| v.parse::<i32>().ok()).unwrap_or(20);
                let fill = extract_attr(attrs, "fill")
                    .and_then(parse_css_color_bgra)
                    .unwrap_or([60, 200, 255, 255]);
                fill_circle(&mut bgra, w, h, cx, cy, r, fill);
                continue;
            }
            if tag == "line" {
                let x1 = extract_attr(attrs, "x1").and_then(|v| v.parse::<i32>().ok()).unwrap_or(0);
                let y1 = extract_attr(attrs, "y1").and_then(|v| v.parse::<i32>().ok()).unwrap_or(0);
                let x2 = extract_attr(attrs, "x2").and_then(|v| v.parse::<i32>().ok()).unwrap_or(w as i32);
                let y2 = extract_attr(attrs, "y2").and_then(|v| v.parse::<i32>().ok()).unwrap_or(h as i32);
                let stroke = extract_attr(attrs, "stroke")
                    .and_then(parse_css_color_bgra)
                    .unwrap_or(base_fg);
                let sw = extract_attr(attrs, "stroke-width")
                    .and_then(|v| v.parse::<i32>().ok())
                    .unwrap_or(2);
                draw_line(&mut bgra, w, h, x1, y1, x2, y2, sw, stroke);
                continue;
            }

            let mut props = style_stack.last().cloned().unwrap_or_default();
            props.bg = None;
            props.border_px = None;
            match tag.as_str() {
                "h1" => props.font_size = Some(40),
                "h2" => props.font_size = Some(32),
                "h3" => props.font_size = Some(24),
                _ => {}
            }
            if let Some(r) = rules.get(&tag) {
                if r.bg.is_some() { props.bg = r.bg; }
                if r.color.is_some() { props.color = r.color; }
                if r.font_size.is_some() { props.font_size = r.font_size; }
                if r.padding.is_some() { props.padding = r.padding; }
                if r.border_px.is_some() { props.border_px = r.border_px; }
                if r.border_color.is_some() { props.border_color = r.border_color; }
                if r.align.is_some() { props.align = r.align; }
                props.hidden |= r.hidden;
            }
            if let Some(classes) = extract_attr(attrs, "class") {
                for cls in classes.split_whitespace() {
                    if let Some(r) = rules.get(&format!(".{}", cls.to_ascii_lowercase())) {
                        if r.bg.is_some() { props.bg = r.bg; }
                        if r.color.is_some() { props.color = r.color; }
                        if r.font_size.is_some() { props.font_size = r.font_size; }
                        if r.padding.is_some() { props.padding = r.padding; }
                        if r.border_px.is_some() { props.border_px = r.border_px; }
                        if r.border_color.is_some() { props.border_color = r.border_color; }
                        if r.align.is_some() { props.align = r.align; }
                        props.hidden |= r.hidden;
                    }
                }
            }
            if let Some(id_attr) = extract_attr(attrs, "id") {
                if let Some(r) = rules.get(&format!("#{}", id_attr.to_ascii_lowercase())) {
                    if r.bg.is_some() { props.bg = r.bg; }
                    if r.color.is_some() { props.color = r.color; }
                    if r.font_size.is_some() { props.font_size = r.font_size; }
                    if r.padding.is_some() { props.padding = r.padding; }
                    if r.border_px.is_some() { props.border_px = r.border_px; }
                    if r.border_color.is_some() { props.border_color = r.border_color; }
                    if r.align.is_some() { props.align = r.align; }
                    props.hidden |= r.hidden;
                }
            }
            if let Some(inline_style) = extract_attr(attrs, "style") {
                props.apply_decls(inline_style);
            }

            if tag == "body" {
                if let Some(bg) = props.bg {
                    for px in bgra.chunks_exact_mut(4) {
                        px.copy_from_slice(&bg);
                    }
                }
            } else if !props.hidden {
                let pad = props.padding.unwrap_or(8);
                let box_h = props.font_size.unwrap_or(24) as i32 + pad * 2;
                let box_w = (w as i32 - base_x * 2).max(16);
                if let Some(bg) = props.bg {
                    fill_rect(&mut bgra, w, h, base_x, cursor_y, box_w, box_h, bg);
                }
                if let Some(bpx) = props.border_px {
                    let bc = props.border_color.unwrap_or(base_fg);
                    stroke_rect(&mut bgra, w, h, base_x, cursor_y, box_w, box_h, bpx, bc);
                }
            }

            if !self_closing {
                style_stack.push(props);
            }
        } else {
            let next_tag = markup[i..].find('<').map_or(markup.len(), |p| i + p);
            let raw_text = &markup[i..next_tag];
            i = next_tag;
            if skip_depth > 0 {
                continue;
            }
            let props = style_stack.last().cloned().unwrap_or_default();
            if props.hidden {
                continue;
            }
            let clean = decode_html_entities(raw_text);
            let collapsed: String = clean.split_whitespace().collect::<Vec<_>>().join(" ");
            if collapsed.is_empty() {
                continue;
            }
            let font_size = props.font_size.unwrap_or(24);
            let color = props.color.unwrap_or(base_fg);
            let scale = (font_size / 8).max(1) as i32;
            let char_w = (8 * scale).max(1);
            let line_h = (10 * scale).max(8);
            let pad = props.padding.unwrap_or(6);
            let avail_w = (w as i32 - (base_x + pad) * 2).max(char_w);
            let max_chars = (avail_w / char_w).max(1) as usize;
            let lines = wrap_text_lines(&collapsed, max_chars);
            let mut y = cursor_y + pad / 2;
            for line in lines {
                let line_px = (line.chars().count() as i32) * char_w;
                let x = match props.align.unwrap_or(TextAlign::Left) {
                    TextAlign::Left => base_x + pad,
                    TextAlign::Center => ((w as i32 - line_px) / 2).max(base_x),
                    TextAlign::Right => (w as i32 - base_x - pad - line_px).max(base_x),
                };
                draw_text_line(&mut bgra, w, h, x, y, &line, font_size, color, 0, [0; 4], false);
                y += line_h;
                if y >= h as i32 {
                    break;
                }
            }
            cursor_y = y + 4;
        }
    }

    Frame::from_bgra(w, h, pts_ms, bgra)
}

/// First-class OBS-parity Browser scene source rendered in 100% pure Rust.
pub struct BrowserFrameSource {
    latest: Arc<Mutex<Option<Frame>>>,
    stop: Arc<AtomicBool>,
    pts_ms: u64,
}

impl BrowserFrameSource {
    /// Open and render a browser source immediately, and spawn a single bounded
    /// periodic refresher thread for live HTTP/HTTPS or file-backed updates.
    pub fn open(cfg: BrowserSourceConfig, stop: Arc<AtomicBool>) -> R<Self> {
        let initial_markup = fetch_browser_document(&cfg.url_or_source, Duration::from_secs(6))?;
        let initial_frame = render_html_css_to_frame(
            &initial_markup,
            &cfg.custom_css,
            cfg.width,
            cfg.height,
            cfg.transparent_background,
            0,
        )?;
        let latest = Arc::new(Mutex::new(Some(initial_frame)));

        let is_dynamic = cfg.url_or_source.starts_with("http://")
            || cfg.url_or_source.starts_with("https://")
            || cfg.url_or_source.starts_with("file://")
            || Path::new(&cfg.url_or_source).is_file();
        if is_dynamic && cfg.refresh_interval_ms > 0 {
            let latest_bg = Arc::clone(&latest);
            let stop_bg = Arc::clone(&stop);
            thread::spawn(move || {
                let interval = Duration::from_millis(cfg.refresh_interval_ms.max(250));
                let mut tick = 0u64;
                while !stop_bg.load(Ordering::Relaxed) {
                    let sleep_step = Duration::from_millis(100);
                    let mut waited = Duration::ZERO;
                    while waited < interval && !stop_bg.load(Ordering::Relaxed) {
                        thread::sleep(sleep_step);
                        waited += sleep_step;
                    }
                    if stop_bg.load(Ordering::Relaxed) {
                        break;
                    }
                    if let Ok(doc) =
                        fetch_browser_document(&cfg.url_or_source, Duration::from_secs(4))
                    {
                        tick = tick.saturating_add(cfg.refresh_interval_ms);
                        if let Ok(frame) = render_html_css_to_frame(
                            &doc,
                            &cfg.custom_css,
                            cfg.width,
                            cfg.height,
                            cfg.transparent_background,
                            tick,
                        ) {
                            *latest_bg.lock().unwrap_or_else(|p| p.into_inner()) = Some(frame);
                        }
                    }
                }
            });
        }
        Ok(Self {
            latest,
            stop,
            pts_ms: 0,
        })
    }

    pub fn open_spec(spec: &str, width: u32, height: u32, stop: Arc<AtomicBool>) -> R<Self> {
        let cfg = BrowserSourceConfig::parse_spec(spec, width, height);
        Self::open(cfg, stop)
    }
}

impl Drop for BrowserFrameSource {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

impl FrameSource for BrowserFrameSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        let mut frame = self
            .latest
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        if let Some(ref mut f) = frame {
            f.pts_ms = self.pts_ms;
            self.pts_ms = self.pts_ms.saturating_add(33);
        }
        Ok(frame)
    }
}

// ---------------------------------------------------------------------------
// 4. GameCaptureFrameSource (Dedicated Fullscreen / Windowed Game Capture)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GameCaptureMode {
    AnyFullscreen,
    SpecificWindow,
    Foreground,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GameCaptureConfig {
    pub mode: GameCaptureMode,
    pub target: String,
    pub window_method: WindowCaptureMethod,
    pub capture_cursor: bool,
    pub allow_transparency: bool,
    pub force_srgb: bool,
    pub limit_framerate: bool,
    pub anti_cheat_compat: bool,
    pub target_fps: u32,
}

impl Default for GameCaptureConfig {
    fn default() -> Self {
        Self {
            mode: GameCaptureMode::AnyFullscreen,
            target: String::new(),
            window_method: WindowCaptureMethod::Auto,
            capture_cursor: true,
            allow_transparency: false,
            force_srgb: false,
            limit_framerate: true,
            anti_cheat_compat: true,
            target_fps: 60,
        }
    }
}

impl GameCaptureConfig {
    pub fn parse_spec(spec: &str) -> Self {
        let trimmed = spec.trim();
        let body = trimmed
            .strip_prefix("game_capture:")
            .or_else(|| trimmed.strip_prefix("game:"))
            .or_else(|| trimmed.strip_prefix("game_hook:"))
            .unwrap_or(trimmed)
            .trim();
        let mut cfg = Self::default();
        if body.is_empty()
            || matches!(
                body.to_ascii_lowercase().as_str(),
                "game_capture" | "game" | "auto" | "fullscreen" | "any_fullscreen"
            )
        {
            return cfg;
        }
        let mut target_parts = Vec::new();
        for part in body.split('|') {
            if let Some(v) = part.strip_prefix("mode=") {
                cfg.mode = match v.trim().to_ascii_lowercase().as_str() {
                    "specific" | "specific_window" | "window" => GameCaptureMode::SpecificWindow,
                    "foreground" | "active" => GameCaptureMode::Foreground,
                    _ => GameCaptureMode::AnyFullscreen,
                };
            } else if let Some(v) = part.strip_prefix("window=").or_else(|| part.strip_prefix("target=")) {
                cfg.mode = GameCaptureMode::SpecificWindow;
                cfg.target = v.trim().to_owned();
            } else if let Some(v) = part.strip_prefix("cursor=") {
                cfg.capture_cursor = matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes");
            } else if let Some(v) = part.strip_prefix("method=").or_else(|| part.strip_prefix("window_method=")) {
                if let Ok(method) = WindowCaptureMethod::parse(v) {
                    cfg.window_method = method;
                }
            } else if let Some(v) = part.strip_prefix("transparency=") {
                cfg.allow_transparency = matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes");
            } else if let Some(v) = part.strip_prefix("srgb=") {
                cfg.force_srgb = matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes");
            } else if let Some(v) = part.strip_prefix("fps=") {
                if let Ok(fps) = v.trim().parse::<u32>() {
                    cfg.target_fps = fps.clamp(1, 240);
                }
            } else if let Some(v) = part.strip_prefix("limit_fps=") {
                cfg.limit_framerate = matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes");
            } else {
                target_parts.push(part);
            }
        }
        if cfg.target.is_empty() && !target_parts.is_empty() {
            cfg.target = target_parts.join("|");
            if !matches!(
                cfg.target.to_ascii_lowercase().as_str(),
                "any_fullscreen" | "fullscreen" | "auto"
            ) {
                cfg.mode = GameCaptureMode::SpecificWindow;
            }
        }
        cfg
    }
}

/// Resolve the active game window capture rect, label, and optional OS window ID
/// against live monitors & windows.
pub fn resolve_game_capture_target(
    cfg: &GameCaptureConfig,
    monitors: &[MonitorInfo],
    windows: &[WindowInfo],
    foreground_title: Option<&str>,
) -> Option<(CaptureRect, String, Option<u64>)> {
    match cfg.mode {
        GameCaptureMode::SpecificWindow => {
            let needle = cfg.target.trim().to_ascii_lowercase();
            let id_target = cfg.target.trim().parse::<u64>().ok();
            let matched = windows.iter().find(|w| {
                w.visible
                    && w.bounds.width >= 16
                    && w.bounds.height >= 16
                    && (id_target.is_some_and(|id| w.id == id)
                        || (!needle.is_empty() && w.title.to_ascii_lowercase().contains(&needle)))
            })?;
            Some((matched.bounds.even(), matched.title.clone(), Some(matched.id)))
        }
        GameCaptureMode::Foreground => {
            if let Some(title) = foreground_title {
                let needle = title.to_ascii_lowercase();
                if let Some(w) = windows
                    .iter()
                    .find(|w| w.visible && w.title.to_ascii_lowercase() == needle && w.bounds.width >= 16)
                {
                    return Some((w.bounds.even(), w.title.clone(), Some(w.id)));
                }
            }
            let primary = monitors
                .iter()
                .find(|m| m.primary)
                .or_else(|| monitors.first())?;
            Some((primary.bounds.even(), primary.name.clone(), None))
        }
        GameCaptureMode::AnyFullscreen => {
            // Find any visible window covering a monitor's fullscreen bounds (±16 px borderless tolerance).
            for w in windows.iter().filter(|w| w.visible) {
                for m in monitors {
                    let dw = w.bounds.width.abs_diff(m.bounds.width);
                    let dh = w.bounds.height.abs_diff(m.bounds.height);
                    let dx = w.bounds.x.abs_diff(m.bounds.x);
                    let dy = w.bounds.y.abs_diff(m.bounds.y);
                    if dw <= 16 && dh <= 16 && dx <= 16 && dy <= 16 {
                        return Some((w.bounds.even(), w.title.clone(), Some(w.id)));
                    }
                }
            }
            // Fallback to primary display framebuffer when exclusive fullscreen surface hides Win32 window chrome.
            let primary = monitors
                .iter()
                .find(|m| m.primary)
                .or_else(|| monitors.first())?;
            Some((primary.bounds.even(), primary.name.clone(), None))
        }
    }
}

/// Resolve the active game window capture rect against live monitors & windows.
pub fn resolve_game_capture_rect(
    cfg: &GameCaptureConfig,
    monitors: &[MonitorInfo],
    windows: &[WindowInfo],
    foreground_title: Option<&str>,
) -> Option<(CaptureRect, String)> {
    resolve_game_capture_target(cfg, monitors, windows, foreground_title)
        .map(|(rect, title, _)| (rect, title))
}

/// First-class OBS-parity Game Capture scene source.
pub struct GameCaptureFrameSource {
    cfg: GameCaptureConfig,
    last_frame: Option<Frame>,
    last_capture: Option<Instant>,
    pts_ms: u64,
    provider: Option<Box<dyn FnMut(&GameCaptureConfig, u64) -> R<Option<Frame>>>>,
}

impl GameCaptureFrameSource {
    pub fn new(cfg: GameCaptureConfig) -> Self {
        Self {
            cfg,
            last_frame: None,
            last_capture: None,
            pts_ms: 0,
            provider: None,
        }
    }

    pub fn from_spec(spec: &str) -> Self {
        Self::new(GameCaptureConfig::parse_spec(spec))
    }

    /// Construct a game capture source backed by an injectable frame provider
    /// (for deterministic headless E2E compositing tests).
    pub fn with_provider<F>(cfg: GameCaptureConfig, provider: F) -> Self
    where
        F: FnMut(&GameCaptureConfig, u64) -> R<Option<Frame>> + 'static,
    {
        Self {
            cfg,
            last_frame: None,
            last_capture: None,
            pts_ms: 0,
            provider: Some(Box::new(provider)),
        }
    }

    pub fn config(&self) -> &GameCaptureConfig {
        &self.cfg
    }
}

impl FrameSource for GameCaptureFrameSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        if self.cfg.limit_framerate && self.cfg.target_fps > 0 {
            let min_step = Duration::from_micros(1_000_000 / u64::from(self.cfg.target_fps));
            if let Some(last) = self.last_capture {
                if last.elapsed() < min_step && self.last_frame.is_some() {
                    return Ok(self.last_frame.clone());
                }
            }
        }
        let pts = self.pts_ms;
        let step_ms = (1000 / u64::from(self.cfg.target_fps.max(1))).max(1);
        if let Some(ref mut prov) = self.provider {
            let frame = prov(&self.cfg, pts)?;
            self.pts_ms = self.pts_ms.saturating_add(step_ms);
            self.last_capture = Some(Instant::now());
            if let Some(f) = frame {
                self.last_frame = Some(f.clone());
                return Ok(Some(f));
            }
            return Ok(self.last_frame.clone());
        }
        let monitors = enumerate_monitors();
        let windows = enumerate_windows();
        let fg = active_window_info().map(|(t, _)| t);
        let Some((rect, _title, window_id)) =
            resolve_game_capture_target(&self.cfg, &monitors, &windows, fg.as_deref())
        else {
            return Ok(self.last_frame.clone());
        };
        let options = WindowCaptureOptions {
            method: self.cfg.window_method,
            capture_cursor: self.cfg.capture_cursor,
        };
        let captured = if let Some(win_id) = window_id {
            capture_window_bgra_with_options(win_id, Some(rect), options)
                .or_else(|_| capture_region_bgra_with_options(rect, options))?
        } else {
            capture_region_bgra_with_options(rect, options)?
        };
        let (w, h, mut bgra) = (captured.width, captured.height, captured.bgra);
        if !self.cfg.allow_transparency {
            for px in bgra.chunks_exact_mut(4) {
                px[3] = 255;
            }
        }
        let frame = Frame::from_bgra(w as u32, h as u32, pts, bgra)?;
        self.pts_ms = self.pts_ms.saturating_add(step_ms);
        self.last_capture = Some(Instant::now());
        self.last_frame = Some(frame.clone());
        Ok(Some(frame))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_source_renders_visible_glyphs_and_reads_live_file() {
        let mut src = TextFrameSource::from_spec(
            "text:LIVE 60FPS|size=24|color=#00ff00|bg=#101020ff|outline=1",
            320,
            64,
        );
        let frame = src.read_frame().unwrap().unwrap();
        assert_eq!((frame.width, frame.height), (320, 64));
        let green_pixels = frame
            .bgra
            .chunks_exact(4)
            .filter(|px| px[1] > 200 && px[2] < 40)
            .count();
        assert!(green_pixels > 50, "text glyphs must render real green pixels");

        let dir = std::env::temp_dir().join(format!("dl-text-src-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let txt_path = dir.join("title.txt");
        fs::write(&txt_path, "Track One").unwrap();
        let mut file_src = TextFrameSource::from_spec(
            &format!("file:{}|size=16|color=#ffffff|bg=transparent", txt_path.display()),
            240,
            48,
        );
        let f1 = file_src.read_frame().unwrap().unwrap();
        let opaque = f1.bgra.chunks_exact(4).filter(|px| px[3] > 200).count();
        assert!(opaque > 20, "file-backed text must render visible pixels");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn browser_source_renders_html_css_and_svg_without_webview() {
        let html = r##"
            <html><head><style>
                body { background: #112233; color: #ffffff; }
                .badge { background: #ff4400; color: #ffffff; padding: 8px; }
            </style></head>
            <body>
                <div class="badge">LIVE OVERLAY</div>
                <svg><circle cx="280" cy="40" r="18" fill="#00ff88" /></svg>
            </body></html>
        "##;
        let frame = render_html_css_to_frame(html, "", 320, 120, false, 0).unwrap();
        assert_eq!((frame.width, frame.height), (320, 120));
        // Background pixel at bottom-left corner: #112233 -> BGRA [0x33, 0x22, 0x11, 0xff]
        assert_eq!(frame.pixel(2, 118), [0x33, 0x22, 0x11, 0xff]);
        // SVG circle center at (280, 40): #00ff88 -> BGRA [0x88, 0xff, 0x00, 0xff]
        assert_eq!(frame.pixel(280, 40), [0x88, 0xff, 0x00, 0xff]);
        // Orange badge rendered non-zero pixels
        let orange_px = frame
            .bgra
            .chunks_exact(4)
            .filter(|px| px[2] > 220 && px[1] < 100 && px[0] < 30)
            .count();
        assert!(orange_px > 200, "CSS styled badge must render orange background");
    }

    #[test]
    fn game_capture_resolves_fullscreen_and_specific_windows() {
        let monitors = vec![MonitorInfo {
            id: "DISPLAY1".into(),
            index: 0,
            name: "Primary".into(),
            bounds: CaptureRect::new(0, 0, 1920, 1080),
            primary: true,
            scale_percent: 100,
            dpi_x1000: 96_000,
        }];
        let windows = vec![
            WindowInfo {
                id: 10,
                title: "Notes".into(),
                pid: 100,
                bounds: CaptureRect::new(50, 50, 800, 600),
                visible: true,
                monitor_index: Some(0),
            },
            WindowInfo {
                id: 20,
                title: "Starlight Racer (DX12)".into(),
                pid: 200,
                bounds: CaptureRect::new(0, 0, 1920, 1080),
                visible: true,
                monitor_index: Some(0),
            },
        ];
        let auto_cfg = GameCaptureConfig::parse_spec("game_capture:any_fullscreen");
        let (rect, title) = resolve_game_capture_rect(&auto_cfg, &monitors, &windows, None).unwrap();
        assert_eq!(rect, CaptureRect::new(0, 0, 1920, 1080));
        assert_eq!(title, "Starlight Racer (DX12)");

        let win_cfg = GameCaptureConfig::parse_spec("game_capture:window=Starlight|fps=120");
        assert_eq!(win_cfg.mode, GameCaptureMode::SpecificWindow);
        assert_eq!(win_cfg.target_fps, 120);
        let (rect2, _) = resolve_game_capture_rect(&win_cfg, &monitors, &windows, None).unwrap();
        assert_eq!(rect2, CaptureRect::new(0, 0, 1920, 1080));
    }
}
