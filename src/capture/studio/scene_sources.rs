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

use std::collections::{HashMap, HashSet};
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
// Color parsing helpers (CSS hex / rgb() / rgba() / hsl() / named) -> BGRA
// ---------------------------------------------------------------------------

pub fn parse_css_color_bgra(raw: &str) -> Option<[u8; 4]> {
    let trimmed = raw
        .trim()
        .strip_suffix("!important")
        .or_else(|| raw.trim().strip_suffix("!IMPORTANT"))
        .unwrap_or(raw)
        .trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(c) = crate::web_page::parse_color(trimmed) {
        return Some(c.to_bgra());
    }
    let s = trimmed.to_ascii_lowercase();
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

fn fill_rect(buf: &mut [u8], w: u32, h: u32, rx: i32, ry: i32, rw: i32, rh: i32, color: [u8; 4]) {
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
    fill_rect(
        buf,
        w,
        h,
        rx + rw - t,
        ry + t,
        t,
        (rh - 2 * t).max(0),
        color,
    );
}

fn fill_circle(buf: &mut [u8], w: u32, h: u32, cx: i32, cy: i32, r: i32, color: [u8; 4]) {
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
                    if bytes_per_px == 4 {
                        data[pos + 3]
                    } else {
                        255
                    },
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
        return Err(format!(
            "Unsupported BMP geometry/format {raw_w}x{raw_h} bpp={bpp} comp={compression}"
        ));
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
            dst_row[x * 4 + 3] = if bytes_per_px == 4 {
                row[x * bytes_per_px + 3]
            } else {
                255
            };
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
                (
                    u32::from(data[base]),
                    u32::from(data[base + 1]),
                    u32::from(data[base + 2]),
                )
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
        Self {
            data,
            pos: 0,
            bit_buf: 0,
            bit_cnt: 0,
        }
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
                for v in &mut lit[144..256] {
                    *v = 9;
                }
                for v in &mut lit[256..280] {
                    *v = 7;
                }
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
                            let prev =
                                *all_lens.last().ok_or("DEFLATE repeat with empty lengths")?;
                            let rep = br.read_bits(2)? as usize + 3;
                            for _ in 0..rep {
                                all_lens.push(prev);
                            }
                        }
                        17 => {
                            let rep = br.read_bits(3)? as usize + 3;
                            for _ in 0..rep {
                                all_lens.push(0);
                            }
                        }
                        18 => {
                            let rep = br.read_bits(7)? as usize + 11;
                            for _ in 0..rep {
                                all_lens.push(0);
                            }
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
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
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
        let len =
            u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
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
        return Err(format!(
            "Unsupported PNG geometry/depth {w}x{h} depth={bit_depth}"
        ));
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
                                && p.extension().and_then(|e| e.to_str()).is_some_and(|e| {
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
            return Err(format!(
                "Image source '{spec}' matched no supported image files"
            ));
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
            self.scroll_offset = self
                .scroll_offset
                .wrapping_add(self.cfg.scroll_px_per_frame);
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
// 3. BrowserFrameSource (Pure-Rust HTML/CSS/SVG/Image Scene Source — Zero WebView)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct BrowserSourceConfig {
    pub url_or_source: String,
    pub width: u32,
    pub height: u32,
    pub custom_css: String,
    pub refresh_interval_ms: u64,
    pub transparent_background: bool,
    pub fetch_timeout_ms: u64,
    pub max_http_bytes: usize,
    pub max_input_bytes: usize,
}

impl Default for BrowserSourceConfig {
    fn default() -> Self {
        Self {
            url_or_source: String::new(),
            width: 1280,
            height: 720,
            custom_css: String::new(),
            refresh_interval_ms: 5_000,
            transparent_background: true,
            fetch_timeout_ms: 0,
            max_http_bytes: 0,
            max_input_bytes: 0,
        }
    }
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
            fetch_timeout_ms: 0,
            max_http_bytes: 0,
            max_input_bytes: 0,
        };
        if body.starts_with('{') {
            if let Ok(serde_json::Value::Object(map)) =
                serde_json::from_str::<serde_json::Value>(body)
            {
                let is_local = map
                    .get("is_local_file")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false);
                let pick_str = |keys: &[&str]| -> Option<String> {
                    keys.iter().find_map(|k| {
                        map.get(*k)
                            .and_then(serde_json::Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(ToOwned::to_owned)
                    })
                };
                if let Some(src) = if is_local {
                    pick_str(&["local_file", "file", "path", "url", "source"])
                } else {
                    pick_str(&["url", "source", "local_file", "file", "path"])
                } {
                    cfg.url_or_source = src;
                }
                if let Some(w) = map.get("width").and_then(serde_json::Value::as_u64) {
                    cfg.width = (w as u32).clamp(64, 4096);
                }
                if let Some(h) = map.get("height").and_then(serde_json::Value::as_u64) {
                    cfg.height = (h as u32).clamp(64, 4096);
                }
                if let Some(css) = pick_str(&["css", "custom_css", "stylesheet"]) {
                    cfg.custom_css = css;
                }
                if let Some(ms) = map
                    .get("refresh_ms")
                    .or_else(|| map.get("refresh_interval_ms"))
                    .and_then(serde_json::Value::as_u64)
                {
                    cfg.refresh_interval_ms = if ms == 0 { 0 } else { ms.clamp(250, 300_000) };
                }
                if let Some(t) = map
                    .get("transparent")
                    .or_else(|| map.get("transparent_background"))
                    .and_then(serde_json::Value::as_bool)
                {
                    cfg.transparent_background = t;
                }
                if let Some(ms) = map
                    .get("fetch_timeout_ms")
                    .and_then(serde_json::Value::as_u64)
                {
                    cfg.fetch_timeout_ms = ms;
                }
                if let Some(b) = map
                    .get("max_http_bytes")
                    .and_then(serde_json::Value::as_u64)
                {
                    cfg.max_http_bytes = usize::try_from(b).unwrap_or(usize::MAX);
                }
                if let Some(b) = map
                    .get("max_input_bytes")
                    .and_then(serde_json::Value::as_u64)
                {
                    cfg.max_input_bytes = usize::try_from(b).unwrap_or(usize::MAX);
                }
                return cfg;
            }
        }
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
                    cfg.refresh_interval_ms = if ms == 0 { 0 } else { ms.clamp(250, 300_000) };
                }
            } else if let Some(v) = part.strip_prefix("transparent=") {
                cfg.transparent_background =
                    matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes");
            } else if let Some(v) = part.strip_prefix("fetch_timeout_ms=") {
                if let Ok(ms) = v.trim().parse::<u64>() {
                    cfg.fetch_timeout_ms = ms;
                }
            } else if let Some(v) = part.strip_prefix("max_http_bytes=") {
                if let Ok(b) = v.trim().parse::<usize>() {
                    cfg.max_http_bytes = b;
                }
            } else if let Some(v) = part.strip_prefix("max_input_bytes=") {
                if let Ok(b) = v.trim().parse::<usize>() {
                    cfg.max_input_bytes = b;
                }
            } else {
                main_parts.push(part);
            }
        }
        cfg.url_or_source = main_parts.join("|");
        cfg
    }
}

#[derive(Clone, Copy, Debug)]
struct BrowserResourceLimits {
    timeout: Option<Duration>,
    max_http_bytes: usize,
    max_input_bytes: usize,
}

impl Default for BrowserResourceLimits {
    fn default() -> Self {
        Self::from_config(None)
    }
}

impl BrowserResourceLimits {
    fn from_config(cfg: Option<&BrowserSourceConfig>) -> Self {
        let policy = crate::memory_budget::shared_system_policy();
        let runtime_reg = crate::engine_cli::runtime_settings().ok();
        let reg_u64 = |key: &str| -> u64 {
            runtime_reg
                .as_ref()
                .and_then(|r| r.get_with_origin(key).ok())
                .and_then(|(v, _)| match v {
                    crate::settings_registry::SettingValue::Int(n) if n > 0 => Some(n as u64),
                    _ => None,
                })
                .unwrap_or(0)
        };
        let mut req = crate::web_page::WebPageRequest::default();
        req.fetch_timeout_ms = cfg
            .map(|c| c.fetch_timeout_ms)
            .filter(|v| *v > 0)
            .unwrap_or_else(|| reg_u64("web_page.fetch_timeout_ms"));
        req.max_http_bytes = cfg
            .map(|c| c.max_http_bytes as u64)
            .filter(|v| *v > 0)
            .unwrap_or_else(|| reg_u64("web_page.max_http_bytes"));
        req.max_input_bytes = cfg
            .map(|c| c.max_input_bytes as u64)
            .filter(|v| *v > 0)
            .unwrap_or_else(|| reg_u64("web_page.max_input_bytes"));
        let eff = crate::web_page::effective_resource_limits(&req, &policy);
        Self {
            timeout: eff.fetch_timeout,
            max_http_bytes: eff.max_http_bytes.unwrap_or(usize::MAX),
            max_input_bytes: eff.max_input_bytes.unwrap_or(usize::MAX),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BrowserHttpUrl {
    pub https: bool,
    pub host: String,
    pub port: u16,
    pub path: String,
}

impl BrowserHttpUrl {
    fn host_header(&self) -> String {
        let is_default = (!self.https && self.port == 80) || (self.https && self.port == 443);
        let formatted_host = if self.host.contains(':') && !self.host.starts_with('[') {
            format!("[{}]", self.host)
        } else {
            self.host.clone()
        };
        if is_default {
            formatted_host
        } else {
            format!("{formatted_host}:{}", self.port)
        }
    }
}

pub(crate) fn parse_browser_http_url(raw: &str) -> R<BrowserHttpUrl> {
    let trimmed = raw.trim();
    if trimmed.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err("Browser URL contains invalid whitespace or control characters".into());
    }
    let lower = trimmed.to_ascii_lowercase();
    let https = if lower.starts_with("https://") {
        true
    } else if lower.starts_with("http://") {
        false
    } else {
        return Err(format!("Unsupported browser URL scheme: '{trimmed}'"));
    };
    let rest = if https { &trimmed[8..] } else { &trimmed[7..] };
    let without_frag = rest.split('#').next().unwrap_or(rest);
    let (authority, path) = match without_frag.find(['/', '?']) {
        Some(pos) if without_frag.as_bytes()[pos] == b'/' => {
            (&without_frag[..pos], without_frag[pos..].to_owned())
        }
        Some(pos) => (&without_frag[..pos], format!("/{}", &without_frag[pos..])),
        None => (without_frag, "/".to_owned()),
    };
    if authority.is_empty() {
        return Err(format!("Browser URL missing host: '{trimmed}'"));
    }
    let default_port = if https { 443u16 } else { 80u16 };
    let (host, port) = if let Some(stripped) = authority.strip_prefix('[') {
        let end = stripped
            .find(']')
            .ok_or("Malformed IPv6 host in browser URL")?;
        let h = &stripped[..end];
        let after = &stripped[end + 1..];
        let p = if after.is_empty() {
            default_port
        } else if let Some(port_str) = after.strip_prefix(':') {
            port_str
                .parse::<u16>()
                .map_err(|_| "Invalid port in browser URL")?
        } else {
            return Err("Malformed IPv6 authority in browser URL".into());
        };
        (h.to_owned(), p)
    } else if let Some((h, p)) = authority.rsplit_once(':') {
        let port = p
            .parse::<u16>()
            .map_err(|_| "Invalid port in browser URL")?;
        (h.to_owned(), port)
    } else {
        (authority.to_owned(), default_port)
    };
    if host.is_empty() || host.contains(['@', '?', '#']) {
        return Err(format!("Invalid host in browser URL: '{trimmed}'"));
    }
    if port == 0 {
        return Err("Invalid port 0 in browser URL".into());
    }
    Ok(BrowserHttpUrl {
        https,
        host,
        port,
        path,
    })
}

pub(crate) fn decode_http_chunked_body(raw: &[u8], max_bytes: usize) -> R<Vec<u8>> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < raw.len() {
        let rel_end = raw[i..]
            .windows(2)
            .position(|w| w == b"\r\n")
            .ok_or("Malformed HTTP chunked response: missing chunk size terminator")?;
        let size_line = std::str::from_utf8(&raw[i..i + rel_end])
            .map_err(|_| "Invalid UTF-8 in HTTP chunk size")?
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        if size_line.is_empty() {
            return Err("Empty HTTP chunk size".into());
        }
        let size = usize::from_str_radix(size_line, 16)
            .map_err(|_| format!("Invalid HTTP chunk size: {size_line:?}"))?;
        i += rel_end + 2;
        if size == 0 {
            // Optional trailer headers terminated by an empty CRLF line.
            if raw.get(i..i + 2) == Some(b"\r\n") {
                return Ok(out);
            }
            let mut cursor = i;
            while cursor < raw.len() {
                let line_end = raw[cursor..]
                    .windows(2)
                    .position(|w| w == b"\r\n")
                    .ok_or("Malformed HTTP chunked trailer terminator")?;
                if line_end == 0 {
                    return Ok(out);
                }
                cursor += line_end + 2;
            }
            return Err("Incomplete HTTP chunked trailer".into());
        }
        if out.len().saturating_add(size) > max_bytes {
            return Err("Browser HTTP chunked response exceeded size limit".into());
        }
        let data_end = i.checked_add(size).ok_or("HTTP chunk size overflow")?;
        if data_end + 2 > raw.len() || &raw[data_end..data_end + 2] != b"\r\n" {
            return Err("Truncated HTTP chunked response body".into());
        }
        out.extend_from_slice(&raw[i..data_end]);
        i = data_end + 2;
    }
    Err("Incomplete HTTP chunked response: missing zero-length terminating chunk".into())
}

pub(crate) fn parse_http_response(
    raw: &[u8],
    max_bytes: usize,
) -> R<(u16, Vec<(String, String)>, Vec<u8>)> {
    let sep = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or("Malformed browser HTTP response: missing header terminator")?;
    let head_text =
        std::str::from_utf8(&raw[..sep]).map_err(|_| "Malformed browser HTTP response headers")?;
    let mut lines = head_text.split("\r\n");
    let status_line = lines.next().ok_or("Empty browser HTTP status line")?;
    let mut parts = status_line.split_whitespace();
    let proto = parts.next().ok_or("Missing HTTP version in status line")?;
    if !proto.to_ascii_uppercase().starts_with("HTTP/") {
        return Err(format!("Invalid browser HTTP status line: {status_line}"));
    }
    let code = parts
        .next()
        .and_then(|s| s.parse::<u16>().ok())
        .filter(|c| (100..=599).contains(c))
        .ok_or_else(|| format!("Invalid browser HTTP status code in: {status_line}"))?;

    let mut headers = Vec::new();
    let mut chunked = false;
    let mut content_length: Option<usize> = None;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_owned();
            let val = v.trim().to_owned();
            if key.eq_ignore_ascii_case("transfer-encoding")
                && val
                    .split(',')
                    .any(|tok| tok.trim().eq_ignore_ascii_case("chunked"))
            {
                chunked = true;
            }
            if key.eq_ignore_ascii_case("content-length") {
                let parsed_len = val
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid HTTP Content-Length: {val:?}"))?;
                content_length = Some(parsed_len);
            }
            headers.push((key, val));
        }
    }

    let body_raw = &raw[sep + 4..];
    let body = if chunked {
        decode_http_chunked_body(body_raw, max_bytes)?
    } else if let Some(expected) = content_length {
        if expected > max_bytes {
            return Err("Browser HTTP response exceeded size limit".into());
        }
        if body_raw.len() < expected {
            return Err("Truncated browser HTTP response body".into());
        }
        body_raw[..expected].to_vec()
    } else {
        if body_raw.len() > max_bytes {
            return Err("Browser HTTP response exceeded size limit".into());
        }
        body_raw.to_vec()
    };
    Ok((code, headers, body))
}

#[derive(Clone, Debug)]
struct FetchedBrowserResource {
    bytes: Vec<u8>,
    base_url: Option<String>,
    content_type: Option<String>,
}

fn percent_decode_bytes(raw: &str) -> Vec<u8> {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hi = (bytes[i + 1] as char).to_digit(16);
            let lo = (bytes[i + 2] as char).to_digit(16);
            if let (Some(h), Some(l)) = (hi, lo) {
                out.push(((h << 4) | l) as u8);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    out
}

fn decode_data_url(url: &str, max_bytes: usize) -> R<FetchedBrowserResource> {
    let rest = url.get(5..).ok_or("Invalid data URL")?;
    let (meta, payload) = rest
        .split_once(',')
        .ok_or("Data URL missing comma separator")?;
    let is_base64 = meta
        .split(';')
        .any(|p| p.trim().eq_ignore_ascii_case("base64"));
    let content_type = meta
        .split(';')
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let bytes = if is_base64 {
        const TABLE: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = Vec::new();
        let mut acc = 0u32;
        let mut bits = 0u32;
        for b in payload.bytes() {
            if b.is_ascii_whitespace() {
                continue;
            }
            if b == b'=' {
                break;
            }
            let val = TABLE
                .iter()
                .position(|&c| c == b)
                .ok_or("Invalid base64 byte in data URL")? as u32;
            acc = (acc << 6) | val;
            bits += 6;
            if bits >= 8 {
                bits -= 8;
                if out.len() >= max_bytes {
                    return Err("Data URL exceeded size limit".into());
                }
                out.push(((acc >> bits) & 0xff) as u8);
            }
        }
        out
    } else {
        let decoded = percent_decode_bytes(payload);
        if decoded.len() > max_bytes {
            return Err("Data URL exceeded size limit".into());
        }
        decoded
    };
    Ok(FetchedBrowserResource {
        bytes,
        base_url: None,
        content_type,
    })
}

fn decode_file_url_path(raw: &str) -> PathBuf {
    let stripped = raw
        .strip_prefix("file://localhost")
        .or_else(|| raw.strip_prefix("file://"))
        .unwrap_or(raw);
    let without_q = stripped.split(['?', '#']).next().unwrap_or(stripped);
    let decoded = String::from_utf8_lossy(&percent_decode_bytes(without_q)).into_owned();
    let candidate = PathBuf::from(&decoded);
    if candidate.is_file() {
        return candidate;
    }
    let trimmed_leading = decoded.trim_start_matches('/');
    if cfg!(windows) && trimmed_leading.as_bytes().get(1) == Some(&b':') {
        return PathBuf::from(trimmed_leading);
    }
    let alt = PathBuf::from(trimmed_leading);
    if alt.is_file() {
        alt
    } else {
        candidate
    }
}

fn read_local_bounded(path: &Path, max_bytes: usize) -> R<Vec<u8>> {
    let file =
        fs::File::open(path).map_err(|e| format!("Read browser file {}: {e}", path.display()))?;
    if max_bytes < usize::MAX {
        if let Ok(meta) = file.metadata() {
            if meta.len() > max_bytes as u64 {
                return Err(format!(
                    "Browser file {} exceeds active byte limit ({max_bytes} bytes)",
                    path.display()
                ));
            }
        }
        let mut out = Vec::new();
        let take_limit = (max_bytes as u64).saturating_add(1);
        file.take(take_limit)
            .read_to_end(&mut out)
            .map_err(|e| format!("Read browser file {}: {e}", path.display()))?;
        if out.len() > max_bytes {
            return Err(format!(
                "Browser file {} exceeds active byte limit ({max_bytes} bytes)",
                path.display()
            ));
        }
        Ok(out)
    } else {
        let mut file = file;
        let mut out = Vec::new();
        file.read_to_end(&mut out)
            .map_err(|e| format!("Read browser file {}: {e}", path.display()))?;
        Ok(out)
    }
}

fn fetch_browser_resource(src: &str, limits: BrowserResourceLimits) -> R<FetchedBrowserResource> {
    let trimmed = src.trim();
    if let Some(inline) = trimmed.strip_prefix("html:") {
        return Ok(FetchedBrowserResource {
            bytes: inline.as_bytes().to_vec(),
            base_url: None,
            content_type: Some("text/html".into()),
        });
    }
    if trimmed.starts_with('<') {
        return Ok(FetchedBrowserResource {
            bytes: trimmed.as_bytes().to_vec(),
            base_url: None,
            content_type: Some("text/html".into()),
        });
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("data:") {
        return decode_data_url(trimmed, limits.max_input_bytes);
    }
    if lower.starts_with("file://") {
        let path = decode_file_url_path(trimmed);
        let bytes = read_local_bounded(&path, limits.max_input_bytes)?;
        return Ok(FetchedBrowserResource {
            bytes,
            base_url: Some(path.display().to_string()),
            content_type: None,
        });
    }
    if Path::new(trimmed).is_file() {
        let bytes = read_local_bounded(Path::new(trimmed), limits.max_input_bytes)?;
        return Ok(FetchedBrowserResource {
            bytes,
            base_url: Some(trimmed.to_owned()),
            content_type: None,
        });
    }
    if lower.starts_with("https://") || lower.starts_with("http://") {
        let mut current = trimmed.to_owned();
        let mut visited = HashSet::new();
        let connect_timeout = limits.timeout.unwrap_or_else(|| Duration::from_secs(30));
        for _hop in 0..8 {
            if !visited.insert(current.clone()) {
                return Err(format!("Browser source redirect loop at '{current}'"));
            }
            let parsed = parse_browser_http_url(&current)?;
            let (code, headers, body) = if parsed.https {
                let reply = disc_os_ffi::tls_http::send(&disc_os_ffi::tls_http::Request {
                    verb: "GET",
                    host: &parsed.host,
                    port: parsed.port,
                    path: &parsed.path,
                    headers: &[("User-Agent", "DiscLibrary-SceneBrowser")],
                    body: &[],
                    connect_timeout,
                    timeout: connect_timeout,
                    max_reply: limits.max_http_bytes,
                })?;
                (reply.code, reply.headers, reply.body)
            } else {
                let addrs: Vec<_> = (parsed.host.as_str(), parsed.port)
                    .to_socket_addrs()
                    .map_err(|e| {
                        format!("Resolve browser URL {}:{}: {e}", parsed.host, parsed.port)
                    })?
                    .collect();
                let addr = addrs.first().ok_or_else(|| {
                    format!(
                        "Browser URL {}:{} resolved to no address",
                        parsed.host, parsed.port
                    )
                })?;
                let mut stream =
                    TcpStream::connect_timeout(addr, connect_timeout).map_err(|e| {
                        format!("Connect browser URL {}:{}: {e}", parsed.host, parsed.port)
                    })?;
                let _ = stream.set_read_timeout(limits.timeout);
                let _ = stream.set_write_timeout(limits.timeout);
                let req = format!(
                    "GET {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: DiscLibrary-SceneBrowser\r\nAccept: */*\r\nConnection: close\r\n\r\n",
                    parsed.path,
                    parsed.host_header()
                );
                stream
                    .write_all(req.as_bytes())
                    .map_err(|e| format!("Send browser HTTP request: {e}"))?;
                let mut raw = Vec::new();
                let read_cap = limits.max_http_bytes.saturating_add(65_536);
                let mut buf = [0u8; 8192];
                loop {
                    match stream.read(&mut buf) {
                        Ok(0) => break,
                        Ok(n) => {
                            if raw.len().saturating_add(n) > read_cap {
                                return Err("Browser HTTP response exceeded size limit".into());
                            }
                            raw.extend_from_slice(&buf[..n]);
                        }
                        Err(e) => return Err(format!("Read browser HTTP response: {e}")),
                    }
                }
                parse_http_response(&raw, limits.max_http_bytes)?
            };

            if matches!(code, 301 | 302 | 303 | 307 | 308) {
                let loc = headers
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case("location"))
                    .map(|(_, v)| v.trim())
                    .filter(|v| !v.is_empty())
                    .ok_or_else(|| format!("Browser source HTTP {code} missing Location header"))?;
                let loc_lower = loc.to_ascii_lowercase();
                if loc.contains("://")
                    && !loc_lower.starts_with("http://")
                    && !loc_lower.starts_with("https://")
                {
                    return Err(format!(
                        "Browser source redirect to unsupported scheme: {loc}"
                    ));
                }
                current = crate::stream_ingest::resolve_url(&current, loc)?;
                continue;
            }
            if !(200..300).contains(&code) {
                return Err(format!("Browser source HTTP status {code}"));
            }
            let content_type = headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("content-type"))
                .map(|(_, v)| v.clone());
            return Ok(FetchedBrowserResource {
                bytes: body,
                base_url: Some(current),
                content_type,
            });
        }
        return Err("Browser source exceeded redirect limit".into());
    }
    Err(format!(
        "Browser source requires http(s):// URL, local HTML/SVG/image file, data: URL, or html:<markup>, got '{trimmed}'"
    ))
}

#[allow(dead_code)]
fn fetch_browser_document(src: &str, timeout: Duration) -> R<String> {
    let mut limits = BrowserResourceLimits::default();
    limits.timeout = Some(timeout);
    let res = fetch_browser_resource(src, limits)?;
    Ok(String::from_utf8_lossy(&res.bytes).into_owned())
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
                    let cp = if let Some(hex) =
                        ent.strip_prefix("#x").or_else(|| ent.strip_prefix("#X"))
                    {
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

fn is_remote_url(s: &str) -> bool {
    let lower = s.trim().to_ascii_lowercase();
    lower.starts_with("http://") || lower.starts_with("https://")
}

fn resolve_browser_subresource(base: Option<&str>, reference: &str) -> Option<String> {
    let cleaned = reference
        .trim()
        .trim_matches(|c| c == '"' || c == '\'')
        .trim();
    if cleaned.is_empty() {
        return None;
    }
    let lower = cleaned.to_ascii_lowercase();
    if lower.starts_with("data:") {
        return Some(cleaned.to_owned());
    }
    if lower.starts_with("http://") || lower.starts_with("https://") {
        return Some(cleaned.to_owned());
    }
    if cleaned.starts_with("//") {
        let scheme = base
            .and_then(|b| b.split_once("://").map(|(s, _)| s.to_ascii_lowercase()))
            .filter(|s| s == "http" || s == "https")
            .unwrap_or_else(|| "https".to_owned());
        return Some(format!("{scheme}:{cleaned}"));
    }
    if let Some(base_str) = base {
        let b = base_str.trim();
        if is_remote_url(b) {
            // Remote HTTP/HTTPS pages must never resolve to local filesystem paths.
            if lower.starts_with("file://") {
                return None;
            }
            return crate::stream_ingest::resolve_url(b, cleaned).ok();
        }
        if lower.starts_with("file://") {
            return Some(cleaned.to_owned());
        }
        let local_ref = cleaned.split(['?', '#']).next().unwrap_or(cleaned);
        let ref_path = Path::new(local_ref);
        if ref_path.is_absolute() {
            return Some(local_ref.to_owned());
        }
        let base_path = if b.to_ascii_lowercase().starts_with("file://") {
            decode_file_url_path(b)
        } else {
            PathBuf::from(b)
        };
        let dir = if base_path.is_dir() {
            base_path
        } else {
            base_path
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from("."))
        };
        return Some(dir.join(local_ref).display().to_string());
    }
    if lower.starts_with("file://") || Path::new(cleaned).is_file() {
        return Some(cleaned.to_owned());
    }
    None
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CssPosition {
    Static,
    Relative,
    Absolute,
    Fixed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ObjectFit {
    Fill,
    Contain,
    Cover,
    None,
    ScaleDown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BgRepeat {
    Repeat,
    RepeatX,
    RepeatY,
    NoRepeat,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum BgSize {
    Auto,
    Cover,
    Contain,
    Explicit(Option<CssLen>, Option<CssLen>),
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum CssLen {
    Px(f32),
    Percent(f32),
    Vw(f32),
    Vh(f32),
    Auto,
}

impl CssLen {
    fn parse(raw: &str, font_size: f32) -> Option<Self> {
        let s = strip_css_important(raw).trim().to_ascii_lowercase();
        if s.is_empty() {
            return None;
        }
        if s == "auto" {
            return Some(CssLen::Auto);
        }
        if let Some(v) = s.strip_suffix("px") {
            return v.trim().parse::<f32>().ok().map(CssLen::Px);
        }
        if let Some(v) = s.strip_suffix("pt") {
            return v
                .trim()
                .parse::<f32>()
                .ok()
                .map(|pt| CssLen::Px(pt * (96.0 / 72.0)));
        }
        if let Some(v) = s.strip_suffix("rem") {
            return v.trim().parse::<f32>().ok().map(|r| CssLen::Px(r * 16.0));
        }
        if let Some(v) = s.strip_suffix("em") {
            return v
                .trim()
                .parse::<f32>()
                .ok()
                .map(|e| CssLen::Px(e * font_size));
        }
        if let Some(v) = s.strip_suffix('%') {
            return v.trim().parse::<f32>().ok().map(CssLen::Percent);
        }
        if let Some(v) = s.strip_suffix("vw") {
            return v.trim().parse::<f32>().ok().map(CssLen::Vw);
        }
        if let Some(v) = s.strip_suffix("vh") {
            return v.trim().parse::<f32>().ok().map(CssLen::Vh);
        }
        s.parse::<f32>().ok().map(CssLen::Px)
    }

    fn resolve(self, reference: f32, vw: f32, vh: f32) -> Option<i32> {
        match self {
            CssLen::Px(v) => Some(v.round() as i32),
            CssLen::Percent(p) => Some((reference * p / 100.0).round() as i32),
            CssLen::Vw(p) => Some((vw * p / 100.0).round() as i32),
            CssLen::Vh(p) => Some((vh * p / 100.0).round() as i32),
            CssLen::Auto => None,
        }
    }
}

#[derive(Clone, Debug)]
struct LinearGradientSpec {
    angle_deg: f32,
    stops: Vec<[u8; 4]>,
}

#[derive(Clone, Default)]
struct CssProps {
    bg: Option<[u8; 4]>,
    bg_image: Option<(String, Option<String>)>,
    bg_gradient: Option<LinearGradientSpec>,
    bg_size: Option<BgSize>,
    bg_repeat: Option<BgRepeat>,
    color: Option<[u8; 4]>,
    font_size: Option<u32>,
    padding_top: Option<i32>,
    padding_right: Option<i32>,
    padding_bottom: Option<i32>,
    padding_left: Option<i32>,
    margin_top: Option<i32>,
    margin_right: Option<CssLen>,
    margin_bottom: Option<i32>,
    margin_left: Option<CssLen>,
    width: Option<CssLen>,
    height: Option<CssLen>,
    max_width: Option<CssLen>,
    max_height: Option<CssLen>,
    border_px: Option<i32>,
    border_color: Option<[u8; 4]>,
    border_radius: Option<i32>,
    align: Option<TextAlign>,
    position: Option<CssPosition>,
    left: Option<CssLen>,
    top: Option<CssLen>,
    right: Option<CssLen>,
    bottom: Option<CssLen>,
    opacity: Option<f32>,
    object_fit: Option<ObjectFit>,
    hidden: bool,
    invisible: bool,
    custom_vars: HashMap<String, String>,
}

fn strip_css_important(raw: &str) -> &str {
    let t = raw.trim();
    if let Some(pos) = t.to_ascii_lowercase().rfind("!important") {
        t[..pos].trim()
    } else {
        t
    }
}

fn resolve_css_vars(raw: &str, vars: &HashMap<String, String>) -> String {
    if !raw.contains("var(") {
        return raw.to_owned();
    }
    let mut result = raw.to_owned();
    for _ in 0..8 {
        let Some(start) = result.find("var(") else {
            break;
        };
        let bytes = result.as_bytes();
        let mut depth = 0usize;
        let mut end = None;
        for (idx, &b) in bytes[start + 3..].iter().enumerate() {
            match b {
                b'(' => depth += 1,
                b')' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        end = Some(start + 3 + idx);
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(close) = end else { break };
        let inner = &result[start + 4..close];
        let (var_name, fallback) = match inner.split_once(',') {
            Some((n, fb)) => (n.trim(), Some(fb.trim())),
            None => (inner.trim(), None),
        };
        let replacement = vars
            .get(var_name)
            .map(String::as_str)
            .or(fallback)
            .unwrap_or("")
            .to_owned();
        result.replace_range(start..=close, &replacement);
    }
    result
}

fn extract_css_url(raw: &str) -> Option<String> {
    let lower = raw.to_ascii_lowercase();
    let start = lower.find("url(")?;
    let after = &raw[start + 4..];
    let after = after.trim_start();
    if let Some(quoted) = after.strip_prefix('"') {
        let end = quoted.find('"')?;
        Some(quoted[..end].trim().to_owned())
    } else if let Some(quoted) = after.strip_prefix('\'') {
        let end = quoted.find('\'')?;
        Some(quoted[..end].trim().to_owned())
    } else {
        let end = after.find(')')?;
        Some(after[..end].trim().to_owned())
    }
}

fn split_top_level_commas(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (idx, ch) in s.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                parts.push(s[start..idx].trim());
                start = idx + 1;
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        parts.push(tail);
    }
    parts
}

fn parse_linear_gradient(raw: &str) -> Option<LinearGradientSpec> {
    let lower = raw.to_ascii_lowercase();
    let start = lower.find("linear-gradient(")?;
    let after = &raw[start + 16..];
    let mut depth = 1usize;
    let mut end = None;
    for (idx, ch) in after.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    end = Some(idx);
                    break;
                }
            }
            _ => {}
        }
    }
    let inner = &after[..end?];
    let parts = split_top_level_commas(inner);
    if parts.len() < 2 {
        return None;
    }
    let mut angle_deg = 180.0f32;
    let mut color_start = 0usize;
    let first_lower = parts[0].trim().to_ascii_lowercase();
    if let Some(deg_s) = first_lower.strip_suffix("deg") {
        if let Ok(d) = deg_s.trim().parse::<f32>() {
            angle_deg = d;
            color_start = 1;
        }
    } else if first_lower.starts_with("to ") {
        angle_deg = match first_lower.as_str() {
            "to top" => 0.0,
            "to right" => 90.0,
            "to bottom" => 180.0,
            "to left" => 270.0,
            "to top right" | "to right top" => 45.0,
            "to bottom right" | "to right bottom" => 135.0,
            "to bottom left" | "to left bottom" => 225.0,
            "to top left" | "to left top" => 315.0,
            _ => 180.0,
        };
        color_start = 1;
    }
    let mut stops = Vec::new();
    for part in &parts[color_start..] {
        let color = parse_css_color_bgra(part)
            .or_else(|| part.split_whitespace().find_map(parse_css_color_bgra));
        if let Some(c) = color {
            stops.push(c);
        }
    }
    if stops.len() >= 2 {
        Some(LinearGradientSpec { angle_deg, stops })
    } else {
        None
    }
}

fn split_css_declarations(decls: &str) -> Vec<(&str, &str)> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut depth = 0usize;
    let mut quote: Option<u8> = None;
    let bytes = decls.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = quote {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' | b'\'' => quote = Some(b),
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            b';' if depth == 0 => {
                let slice = decls[start..i].trim();
                if let Some((k, v)) = slice.split_once(':') {
                    out.push((k.trim(), v.trim()));
                }
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    let tail = decls[start..].trim();
    if let Some((k, v)) = tail.split_once(':') {
        out.push((k.trim(), v.trim()));
    }
    out
}

impl CssProps {
    fn apply_decls(
        &mut self,
        decls: &str,
        origin_base: Option<&str>,
        vars: &HashMap<String, String>,
    ) {
        let mut local_vars = vars.clone();
        for (raw_k, raw_v) in split_css_declarations(decls) {
            if raw_k.starts_with("--") {
                let val = strip_css_important(raw_v).to_owned();
                local_vars.insert(raw_k.to_owned(), val.clone());
                self.custom_vars.insert(raw_k.to_owned(), val);
            }
        }
        let cur_fs = self.font_size.unwrap_or(16) as f32;
        for (raw_k, raw_v) in split_css_declarations(decls) {
            if raw_k.starts_with("--") {
                continue;
            }
            let key = raw_k.to_ascii_lowercase();
            let resolved_v = resolve_css_vars(strip_css_important(raw_v), &local_vars);
            let val = resolved_v.trim();
            if val.is_empty() {
                continue;
            }
            match key.as_str() {
                "background" => {
                    if let Some(url) = extract_css_url(val) {
                        self.bg_image = Some((url, origin_base.map(ToOwned::to_owned)));
                        self.bg_gradient = None;
                    } else if let Some(grad) = parse_linear_gradient(val) {
                        self.bg_gradient = Some(grad);
                        self.bg_image = None;
                    }
                    if let Some(c) = parse_css_color_bgra(val)
                        .or_else(|| val.split_whitespace().find_map(parse_css_color_bgra))
                    {
                        self.bg = Some(c);
                    }
                    let lower = val.to_ascii_lowercase();
                    if lower.contains("no-repeat") {
                        self.bg_repeat = Some(BgRepeat::NoRepeat);
                    } else if lower.contains("repeat-x") {
                        self.bg_repeat = Some(BgRepeat::RepeatX);
                    } else if lower.contains("repeat-y") {
                        self.bg_repeat = Some(BgRepeat::RepeatY);
                    }
                    if lower.contains("cover") {
                        self.bg_size = Some(BgSize::Cover);
                    } else if lower.contains("contain") {
                        self.bg_size = Some(BgSize::Contain);
                    }
                }
                "background-color" => {
                    if let Some(c) = parse_css_color_bgra(val) {
                        self.bg = Some(c);
                    }
                }
                "background-image" => {
                    if val.eq_ignore_ascii_case("none") {
                        self.bg_image = None;
                        self.bg_gradient = None;
                    } else if let Some(url) = extract_css_url(val) {
                        self.bg_image = Some((url, origin_base.map(ToOwned::to_owned)));
                        self.bg_gradient = None;
                    } else if let Some(grad) = parse_linear_gradient(val) {
                        self.bg_gradient = Some(grad);
                        self.bg_image = None;
                    }
                }
                "background-size" => {
                    let lower = val.to_ascii_lowercase();
                    if lower == "cover" {
                        self.bg_size = Some(BgSize::Cover);
                    } else if lower == "contain" {
                        self.bg_size = Some(BgSize::Contain);
                    } else if lower == "auto" {
                        self.bg_size = Some(BgSize::Auto);
                    } else {
                        let toks: Vec<&str> = lower.split_whitespace().collect();
                        let w_len = toks.first().and_then(|t| CssLen::parse(t, cur_fs));
                        let h_len = toks.get(1).and_then(|t| CssLen::parse(t, cur_fs));
                        if w_len.is_some() || h_len.is_some() {
                            self.bg_size = Some(BgSize::Explicit(w_len, h_len));
                        }
                    }
                }
                "background-repeat" => {
                    self.bg_repeat = Some(match val.to_ascii_lowercase().as_str() {
                        "no-repeat" => BgRepeat::NoRepeat,
                        "repeat-x" => BgRepeat::RepeatX,
                        "repeat-y" => BgRepeat::RepeatY,
                        _ => BgRepeat::Repeat,
                    });
                }
                "color" => {
                    if let Some(c) = parse_css_color_bgra(val) {
                        self.color = Some(c);
                    }
                }
                "font-size" => {
                    if let Some(CssLen::Px(px)) = CssLen::parse(val, cur_fs) {
                        self.font_size = Some((px.round() as u32).clamp(8, 128));
                    }
                }
                "padding" => {
                    let nums: Vec<i32> = val
                        .split_whitespace()
                        .filter_map(|tok| match CssLen::parse(tok, cur_fs) {
                            Some(CssLen::Px(px)) => Some((px.round() as i32).clamp(0, 512)),
                            _ => None,
                        })
                        .collect();
                    match nums.as_slice() {
                        [a] => {
                            self.padding_top = Some(*a);
                            self.padding_right = Some(*a);
                            self.padding_bottom = Some(*a);
                            self.padding_left = Some(*a);
                        }
                        [v, h] => {
                            self.padding_top = Some(*v);
                            self.padding_bottom = Some(*v);
                            self.padding_right = Some(*h);
                            self.padding_left = Some(*h);
                        }
                        [t, h, b] => {
                            self.padding_top = Some(*t);
                            self.padding_right = Some(*h);
                            self.padding_left = Some(*h);
                            self.padding_bottom = Some(*b);
                        }
                        [t, r, b, l, ..] => {
                            self.padding_top = Some(*t);
                            self.padding_right = Some(*r);
                            self.padding_bottom = Some(*b);
                            self.padding_left = Some(*l);
                        }
                        _ => {}
                    }
                }
                "padding-top" => {
                    if let Some(CssLen::Px(px)) = CssLen::parse(val, cur_fs) {
                        self.padding_top = Some((px.round() as i32).clamp(0, 512));
                    }
                }
                "padding-right" => {
                    if let Some(CssLen::Px(px)) = CssLen::parse(val, cur_fs) {
                        self.padding_right = Some((px.round() as i32).clamp(0, 512));
                    }
                }
                "padding-bottom" => {
                    if let Some(CssLen::Px(px)) = CssLen::parse(val, cur_fs) {
                        self.padding_bottom = Some((px.round() as i32).clamp(0, 512));
                    }
                }
                "padding-left" => {
                    if let Some(CssLen::Px(px)) = CssLen::parse(val, cur_fs) {
                        self.padding_left = Some((px.round() as i32).clamp(0, 512));
                    }
                }
                "margin" => {
                    let toks: Vec<CssLen> = val
                        .split_whitespace()
                        .filter_map(|tok| CssLen::parse(tok, cur_fs))
                        .collect();
                    let as_i32 = |len: CssLen| match len {
                        CssLen::Px(px) => Some((px.round() as i32).clamp(-512, 512)),
                        _ => None,
                    };
                    match toks.as_slice() {
                        [a] => {
                            self.margin_top = as_i32(*a);
                            self.margin_bottom = as_i32(*a);
                            self.margin_right = Some(*a);
                            self.margin_left = Some(*a);
                        }
                        [v, h] => {
                            self.margin_top = as_i32(*v);
                            self.margin_bottom = as_i32(*v);
                            self.margin_right = Some(*h);
                            self.margin_left = Some(*h);
                        }
                        [t, h, b] => {
                            self.margin_top = as_i32(*t);
                            self.margin_right = Some(*h);
                            self.margin_left = Some(*h);
                            self.margin_bottom = as_i32(*b);
                        }
                        [t, r, b, l, ..] => {
                            self.margin_top = as_i32(*t);
                            self.margin_right = Some(*r);
                            self.margin_bottom = as_i32(*b);
                            self.margin_left = Some(*l);
                        }
                        _ => {}
                    }
                }
                "margin-top" => {
                    if let Some(CssLen::Px(px)) = CssLen::parse(val, cur_fs) {
                        self.margin_top = Some((px.round() as i32).clamp(-512, 512));
                    }
                }
                "margin-bottom" => {
                    if let Some(CssLen::Px(px)) = CssLen::parse(val, cur_fs) {
                        self.margin_bottom = Some((px.round() as i32).clamp(-512, 512));
                    }
                }
                "margin-left" => {
                    if let Some(len) = CssLen::parse(val, cur_fs) {
                        self.margin_left = Some(len);
                    }
                }
                "margin-right" => {
                    if let Some(len) = CssLen::parse(val, cur_fs) {
                        self.margin_right = Some(len);
                    }
                }
                "width" => {
                    if let Some(len) = CssLen::parse(val, cur_fs) {
                        self.width = Some(len);
                    }
                }
                "height" => {
                    if let Some(len) = CssLen::parse(val, cur_fs) {
                        self.height = Some(len);
                    }
                }
                "max-width" => {
                    if let Some(len) = CssLen::parse(val, cur_fs) {
                        self.max_width = Some(len);
                    }
                }
                "max-height" => {
                    if let Some(len) = CssLen::parse(val, cur_fs) {
                        self.max_height = Some(len);
                    }
                }
                "border" => {
                    if val.eq_ignore_ascii_case("none") || val == "0" {
                        self.border_px = Some(0);
                    } else {
                        for tok in val.split_whitespace() {
                            if let Some(px_s) = tok.strip_suffix("px") {
                                if let Ok(px) = px_s.parse::<f32>() {
                                    self.border_px = Some((px.round() as i32).clamp(1, 32));
                                }
                            } else if let Some(c) = parse_css_color_bgra(tok) {
                                self.border_color = Some(c);
                            }
                        }
                    }
                }
                "border-width" => {
                    if let Some(CssLen::Px(px)) = CssLen::parse(val, cur_fs) {
                        self.border_px = Some((px.round() as i32).clamp(0, 32));
                    }
                }
                "border-color" => {
                    if let Some(c) = parse_css_color_bgra(val) {
                        self.border_color = Some(c);
                    }
                }
                "border-radius" => {
                    if let Some(CssLen::Px(px)) = val
                        .split_whitespace()
                        .next()
                        .and_then(|t| CssLen::parse(t, cur_fs))
                    {
                        self.border_radius = Some((px.round() as i32).clamp(0, 256));
                    }
                }
                "text-align" => {
                    self.align = Some(match val.to_ascii_lowercase().as_str() {
                        "center" => TextAlign::Center,
                        "right" => TextAlign::Right,
                        _ => TextAlign::Left,
                    });
                }
                "position" => {
                    self.position = Some(match val.to_ascii_lowercase().as_str() {
                        "absolute" => CssPosition::Absolute,
                        "fixed" => CssPosition::Fixed,
                        "relative" => CssPosition::Relative,
                        _ => CssPosition::Static,
                    });
                }
                "left" => {
                    if let Some(len) = CssLen::parse(val, cur_fs) {
                        self.left = Some(len);
                    }
                }
                "top" => {
                    if let Some(len) = CssLen::parse(val, cur_fs) {
                        self.top = Some(len);
                    }
                }
                "right" => {
                    if let Some(len) = CssLen::parse(val, cur_fs) {
                        self.right = Some(len);
                    }
                }
                "bottom" => {
                    if let Some(len) = CssLen::parse(val, cur_fs) {
                        self.bottom = Some(len);
                    }
                }
                "opacity" => {
                    if let Ok(op) = val.parse::<f32>() {
                        self.opacity = Some(op.clamp(0.0, 1.0));
                    }
                }
                "object-fit" => {
                    self.object_fit = Some(match val.to_ascii_lowercase().as_str() {
                        "contain" => ObjectFit::Contain,
                        "cover" => ObjectFit::Cover,
                        "none" => ObjectFit::None,
                        "scale-down" => ObjectFit::ScaleDown,
                        _ => ObjectFit::Fill,
                    });
                }
                "display" => {
                    self.hidden = val.eq_ignore_ascii_case("none");
                }
                "visibility" => {
                    self.invisible =
                        val.eq_ignore_ascii_case("hidden") || val.eq_ignore_ascii_case("collapse");
                }
                _ => {}
            }
        }
    }

    fn pad_top(&self, fallback: i32) -> i32 {
        self.padding_top.unwrap_or(fallback)
    }

    fn pad_left(&self, fallback: i32) -> i32 {
        self.padding_left.unwrap_or(fallback)
    }

    fn pad_right(&self, fallback: i32) -> i32 {
        self.padding_right.unwrap_or(fallback)
    }

    fn pad_bottom(&self, fallback: i32) -> i32 {
        self.padding_bottom.unwrap_or(fallback)
    }
}

#[derive(Clone, Debug)]
struct SimpleSelector {
    tag: Option<String>,
    id: Option<String>,
    classes: Vec<String>,
    attrs: Vec<(String, Option<String>)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Combinator {
    Descendant,
    Child,
}

#[derive(Clone, Debug)]
struct CssSelector {
    parts: Vec<(Option<Combinator>, SimpleSelector)>,
    specificity: (u32, u32, u32),
}

#[derive(Clone, Debug)]
struct CssRule {
    selector: CssSelector,
    decls: String,
    origin_base: Option<String>,
    order: usize,
}

#[derive(Clone, Debug)]
struct ElemIdentity {
    tag: String,
    id: Option<String>,
    classes: Vec<String>,
    attrs: Vec<(String, String)>,
}

fn parse_simple_selector(raw: &str) -> Option<SimpleSelector> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let mut sel = SimpleSelector {
        tag: None,
        id: None,
        classes: Vec::new(),
        attrs: Vec::new(),
    };
    if s == "*" || s.eq_ignore_ascii_case(":root") {
        if s.eq_ignore_ascii_case(":root") {
            sel.tag = Some(":root".to_owned());
        }
        return Some(sel);
    }
    let bytes = s.as_bytes();
    let mut i = 0usize;
    // Optional leading tag name
    if i < bytes.len() && !matches!(bytes[i], b'.' | b'#' | b'[' | b':') {
        let start = i;
        while i < bytes.len() && !matches!(bytes[i], b'.' | b'#' | b'[' | b':') {
            i += 1;
        }
        let tag = s[start..i].trim().to_ascii_lowercase();
        if !tag.is_empty() && tag != "*" {
            sel.tag = Some(tag);
        }
    }
    while i < bytes.len() {
        match bytes[i] {
            b'.' => {
                i += 1;
                let start = i;
                while i < bytes.len() && !matches!(bytes[i], b'.' | b'#' | b'[' | b':') {
                    i += 1;
                }
                let cls = s[start..i].trim().to_ascii_lowercase();
                if !cls.is_empty() {
                    sel.classes.push(cls);
                }
            }
            b'#' => {
                i += 1;
                let start = i;
                while i < bytes.len() && !matches!(bytes[i], b'.' | b'#' | b'[' | b':') {
                    i += 1;
                }
                let id = s[start..i].trim().to_ascii_lowercase();
                if !id.is_empty() {
                    sel.id = Some(id);
                }
            }
            b'[' => {
                i += 1;
                let start = i;
                while i < bytes.len() && bytes[i] != b']' {
                    i += 1;
                }
                let inside = s[start..i].trim();
                if i < bytes.len() && bytes[i] == b']' {
                    i += 1;
                }
                if let Some((k, v)) = inside.split_once('=') {
                    let key = k
                        .trim_end_matches(['~', '|', '^', '$', '*'])
                        .trim()
                        .to_ascii_lowercase();
                    let val = v.trim().trim_matches(|c| c == '"' || c == '\'').to_owned();
                    if !key.is_empty() {
                        sel.attrs.push((key, Some(val)));
                    }
                } else if !inside.is_empty() {
                    sel.attrs.push((inside.to_ascii_lowercase(), None));
                }
            }
            b':' => {
                // Skip pseudo-class/element suffix gracefully (keep base match for :root, skip :hover/:active/:before/:after)
                let pseudo = s[i..].to_ascii_lowercase();
                if pseudo.starts_with(":before")
                    || pseudo.starts_with("::before")
                    || pseudo.starts_with(":after")
                    || pseudo.starts_with("::after")
                    || pseudo.starts_with(":hover")
                    || pseudo.starts_with(":active")
                    || pseudo.starts_with(":focus")
                {
                    return None;
                }
                break;
            }
            _ => i += 1,
        }
    }
    Some(sel)
}

fn parse_css_selector(raw: &str) -> Option<CssSelector> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    // Tokenize into simple selectors separated by whitespace or '>'
    let mut parts: Vec<(Option<Combinator>, SimpleSelector)> = Vec::new();
    let mut pending_comb: Option<Combinator> = None;
    let mut buf = String::new();
    let mut in_brackets = false;
    let mut quote: Option<char> = None;
    let flush = |buf: &mut String,
                 pending: &mut Option<Combinator>,
                 parts: &mut Vec<(Option<Combinator>, SimpleSelector)>|
     -> bool {
        let token = buf.trim().to_owned();
        buf.clear();
        if token.is_empty() {
            return true;
        }
        let Some(simple) = parse_simple_selector(&token) else {
            return false;
        };
        let comb = if parts.is_empty() {
            None
        } else {
            Some(pending.unwrap_or(Combinator::Descendant))
        };
        parts.push((comb, simple));
        *pending = None;
        true
    };
    for ch in trimmed.chars() {
        if let Some(q) = quote {
            buf.push(ch);
            if ch == q {
                quote = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' => {
                quote = Some(ch);
                buf.push(ch);
            }
            '[' => {
                in_brackets = true;
                buf.push(ch);
            }
            ']' => {
                in_brackets = false;
                buf.push(ch);
            }
            '>' if !in_brackets => {
                if !flush(&mut buf, &mut pending_comb, &mut parts) {
                    return None;
                }
                pending_comb = Some(Combinator::Child);
            }
            '+' | '~' if !in_brackets => {
                // Unsupported sibling combinators: skip rule safely rather than mis-matching.
                return None;
            }
            c if c.is_whitespace() && !in_brackets => {
                if !flush(&mut buf, &mut pending_comb, &mut parts) {
                    return None;
                }
            }
            _ => buf.push(ch),
        }
    }
    if !flush(&mut buf, &mut pending_comb, &mut parts) || parts.is_empty() {
        return None;
    }
    let mut ids = 0u32;
    let mut classes = 0u32;
    let mut tags = 0u32;
    for (_, s) in &parts {
        if s.id.is_some() {
            ids += 1;
        }
        classes += (s.classes.len() + s.attrs.len()) as u32;
        if s.tag.is_some() {
            tags += 1;
        }
    }
    Some(CssSelector {
        parts,
        specificity: (ids, classes, tags),
    })
}

fn simple_matches(sel: &SimpleSelector, elem: &ElemIdentity) -> bool {
    if let Some(ref tag) = sel.tag {
        if tag == ":root" {
            if elem.tag != "html" && elem.tag != ":root" {
                return false;
            }
        } else if elem.tag != *tag {
            return false;
        }
    }
    if let Some(ref id) = sel.id {
        if elem.id.as_deref() != Some(id.as_str()) {
            return false;
        }
    }
    for cls in &sel.classes {
        if !elem.classes.iter().any(|c| c == cls) {
            return false;
        }
    }
    for (k, expected) in &sel.attrs {
        let matched = elem.attrs.iter().any(|(ak, av)| {
            ak == k
                && match expected {
                    Some(v) => av == v,
                    None => true,
                }
        });
        if !matched {
            return false;
        }
    }
    true
}

fn selector_matches(sel: &CssSelector, chain: &[ElemIdentity]) -> bool {
    let Some(last_elem) = chain.last() else {
        return false;
    };
    let mut part_idx = sel.parts.len() - 1;
    if !simple_matches(&sel.parts[part_idx].1, last_elem) {
        return false;
    }
    let mut elem_idx = chain.len() - 1;
    while part_idx > 0 {
        let comb = sel.parts[part_idx].0.unwrap_or(Combinator::Descendant);
        part_idx -= 1;
        let target_sel = &sel.parts[part_idx].1;
        match comb {
            Combinator::Child => {
                if elem_idx == 0 {
                    return false;
                }
                elem_idx -= 1;
                if !simple_matches(target_sel, &chain[elem_idx]) {
                    return false;
                }
            }
            Combinator::Descendant => {
                let mut found = false;
                while elem_idx > 0 {
                    elem_idx -= 1;
                    if simple_matches(target_sel, &chain[elem_idx]) {
                        found = true;
                        break;
                    }
                }
                if !found {
                    return false;
                }
            }
        }
    }
    true
}

fn strip_css_comments(css: &str) -> String {
    let mut out = String::with_capacity(css.len());
    let bytes = css.as_bytes();
    let mut i = 0usize;
    let mut quote: Option<u8> = None;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = quote {
            out.push(b as char);
            if b == b'\\' && i + 1 < bytes.len() {
                i += 1;
                out.push(bytes[i] as char);
            } else if b == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        if b == b'"' || b == b'\'' {
            quote = Some(b);
            out.push(b as char);
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            out.push(' ');
            continue;
        }
        // Advance one UTF-8 char
        let ch = css[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn eval_media_query(query: &str, vw: u32, vh: u32) -> bool {
    let q = query.trim().to_ascii_lowercase();
    if q.is_empty() || q == "all" || q == "screen" {
        return true;
    }
    if q == "print" {
        return false;
    }
    for cond in q.split("and") {
        let c = cond.trim();
        if c.is_empty() || c == "all" || c == "screen" || c == "only screen" {
            continue;
        }
        if c == "print" || c == "not screen" || c == "not all" {
            return false;
        }
        if let Some(inner) = c.strip_prefix('(').and_then(|s| s.strip_suffix(')')) {
            if let Some((k, v)) = inner.split_once(':') {
                let key = k.trim();
                let val_px = CssLen::parse(v.trim(), 16.0).and_then(|l| match l {
                    CssLen::Px(px) => Some(px),
                    _ => None,
                });
                if let Some(px) = val_px {
                    match key {
                        "min-width" if (vw as f32) < px => return false,
                        "max-width" if (vw as f32) > px => return false,
                        "min-height" if (vh as f32) < px => return false,
                        "max-height" if (vh as f32) > px => return false,
                        _ => {}
                    }
                }
            }
        }
    }
    true
}

fn find_matching_brace(s: &str, open_idx: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut depth = 0usize;
    let mut quote: Option<u8> = None;
    let mut i = open_idx;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = quote {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' | b'\'' => quote = Some(b),
            b'{' => depth += 1,
            b'}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

struct ResourceLoader {
    limits: BrowserResourceLimits,
    cache: HashMap<String, Option<FetchedBrowserResource>>,
}

impl ResourceLoader {
    fn new(limits: BrowserResourceLimits) -> Self {
        Self {
            limits,
            cache: HashMap::new(),
        }
    }

    fn fetch_resolved(
        &mut self,
        base: Option<&str>,
        reference: &str,
    ) -> Option<FetchedBrowserResource> {
        let resolved = resolve_browser_subresource(base, reference)?;
        if let Some(cached) = self.cache.get(&resolved) {
            return cached.clone();
        }
        let fetched = fetch_browser_resource(&resolved, self.limits).ok();
        self.cache.insert(resolved, fetched.clone());
        fetched
    }
}

#[allow(clippy::too_many_arguments)]
fn parse_stylesheet_rules(
    css: &str,
    origin_base: Option<&str>,
    vw: u32,
    vh: u32,
    rules: &mut Vec<CssRule>,
    next_order: &mut usize,
    loader: &mut ResourceLoader,
    visited_imports: &mut HashSet<String>,
    depth: usize,
) {
    if depth > 8 {
        return;
    }
    let clean = strip_css_comments(css);
    let bytes = clean.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        if bytes[i] == b'@' {
            // Find either ';' or '{' at top level
            let start = i;
            let mut quote: Option<u8> = None;
            let mut end_semi = None;
            let mut end_brace = None;
            while i < bytes.len() {
                let b = bytes[i];
                if let Some(q) = quote {
                    if b == b'\\' && i + 1 < bytes.len() {
                        i += 2;
                        continue;
                    }
                    if b == q {
                        quote = None;
                    }
                    i += 1;
                    continue;
                }
                match b {
                    b'"' | b'\'' => quote = Some(b),
                    b';' => {
                        end_semi = Some(i);
                        break;
                    }
                    b'{' => {
                        end_brace = Some(i);
                        break;
                    }
                    _ => {}
                }
                i += 1;
            }
            if let Some(semi) = end_semi {
                let stmt = clean[start..semi].trim();
                i = semi + 1;
                let lower_stmt = stmt.to_ascii_lowercase();
                if lower_stmt.starts_with("@import") {
                    let rest = stmt[7..].trim();
                    let import_href = extract_css_url(rest).or_else(|| {
                        if let Some(q) = rest.strip_prefix('"') {
                            q.split('"').next().map(ToOwned::to_owned)
                        } else if let Some(q) = rest.strip_prefix('\'') {
                            q.split('\'').next().map(ToOwned::to_owned)
                        } else {
                            None
                        }
                    });
                    if let Some(href) = import_href {
                        if let Some(resolved) = resolve_browser_subresource(origin_base, &href) {
                            if visited_imports.insert(resolved.clone()) {
                                if let Some(fetched) = loader.fetch_resolved(origin_base, &href) {
                                    let imported_css =
                                        String::from_utf8_lossy(&fetched.bytes).into_owned();
                                    let child_base =
                                        fetched.base_url.as_deref().or(Some(resolved.as_str()));
                                    parse_stylesheet_rules(
                                        &imported_css,
                                        child_base,
                                        vw,
                                        vh,
                                        rules,
                                        next_order,
                                        loader,
                                        visited_imports,
                                        depth + 1,
                                    );
                                }
                            }
                        }
                    }
                }
                continue;
            }
            if let Some(open) = end_brace {
                let prelude = clean[start..open].trim();
                let Some(close) = find_matching_brace(&clean, open) else {
                    break;
                };
                let body = &clean[open + 1..close];
                i = close + 1;
                let lower_p = prelude.to_ascii_lowercase();
                if let Some(query) = lower_p.strip_prefix("@media") {
                    if eval_media_query(query, vw, vh) {
                        parse_stylesheet_rules(
                            body,
                            origin_base,
                            vw,
                            vh,
                            rules,
                            next_order,
                            loader,
                            visited_imports,
                            depth + 1,
                        );
                    }
                } else if lower_p.starts_with("@supports") || lower_p.starts_with("@layer") {
                    parse_stylesheet_rules(
                        body,
                        origin_base,
                        vw,
                        vh,
                        rules,
                        next_order,
                        loader,
                        visited_imports,
                        depth + 1,
                    );
                }
                continue;
            }
            break;
        }

        let Some(open_rel) = clean[i..].find('{') else {
            break;
        };
        let open = i + open_rel;
        let sel_group = clean[i..open].trim();
        let Some(close) = find_matching_brace(&clean, open) else {
            break;
        };
        let decls = clean[open + 1..close].trim();
        i = close + 1;
        if sel_group.is_empty() || decls.is_empty() {
            continue;
        }
        for sel_raw in split_top_level_commas(sel_group) {
            if let Some(selector) = parse_css_selector(sel_raw) {
                let order = *next_order;
                *next_order += 1;
                rules.push(CssRule {
                    selector,
                    decls: decls.to_owned(),
                    origin_base: origin_base.map(ToOwned::to_owned),
                    order,
                });
            }
        }
    }
}

fn parse_html_attrs(attrs: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let bytes = attrs.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] == b'/' {
            break;
        }
        let name_start = i;
        while i < bytes.len()
            && !bytes[i].is_ascii_whitespace()
            && bytes[i] != b'='
            && bytes[i] != b'/'
        {
            i += 1;
        }
        let name = attrs[name_start..i].to_ascii_lowercase();
        if name.is_empty() {
            i += 1;
            continue;
        }
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b'=' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            let val = if i < bytes.len() && (bytes[i] == b'"' || bytes[i] == b'\'') {
                let q = bytes[i];
                i += 1;
                let v_start = i;
                while i < bytes.len() && bytes[i] != q {
                    i += 1;
                }
                let slice = &attrs[v_start..i];
                if i < bytes.len() && bytes[i] == q {
                    i += 1;
                }
                decode_html_entities(slice)
            } else {
                let v_start = i;
                while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
                decode_html_entities(&attrs[v_start..i])
            };
            out.push((name, val));
        } else {
            out.push((name, String::new()));
        }
    }
    out
}

fn find_attr_value<'a>(attrs: &'a [(String, String)], name: &str) -> Option<&'a str> {
    attrs
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(name))
        .map(|(_, v)| v.as_str())
}

fn extract_attr<'a>(attrs: &'a str, name: &str) -> Option<&'a str> {
    let bytes = attrs.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] == b'/' {
            break;
        }
        let name_start = i;
        while i < bytes.len()
            && !bytes[i].is_ascii_whitespace()
            && bytes[i] != b'='
            && bytes[i] != b'/'
        {
            i += 1;
        }
        let key = &attrs[name_start..i];
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let mut val_slice: Option<&'a str> = None;
        if i < bytes.len() && bytes[i] == b'=' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i < bytes.len() && (bytes[i] == b'"' || bytes[i] == b'\'') {
                let q = bytes[i];
                i += 1;
                let v_start = i;
                while i < bytes.len() && bytes[i] != q {
                    i += 1;
                }
                val_slice = Some(&attrs[v_start..i]);
                if i < bytes.len() && bytes[i] == q {
                    i += 1;
                }
            } else {
                let v_start = i;
                while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
                val_slice = Some(&attrs[v_start..i]);
            }
        }
        if key.eq_ignore_ascii_case(name) {
            return val_slice;
        }
    }
    None
}

fn find_tag_close(markup: &str, start: usize) -> Option<usize> {
    let bytes = markup.as_bytes();
    let mut i = start;
    let mut quote: Option<u8> = None;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = quote {
            if b == q {
                quote = None;
            }
        } else if b == b'"' || b == b'\'' {
            quote = Some(b);
        } else if b == b'>' {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn is_inside_rounded_rect(x: i32, y: i32, rx: i32, ry: i32, rw: i32, rh: i32, radius: i32) -> bool {
    if radius <= 0 {
        return true;
    }
    let r = radius.min(rw / 2).min(rh / 2);
    if r <= 0 {
        return true;
    }
    let lx = x - rx;
    let ly = y - ry;
    let cx = if lx < r {
        r - 1
    } else if lx >= rw - r {
        rw - r
    } else {
        return true;
    };
    let cy = if ly < r {
        r - 1
    } else if ly >= rh - r {
        rh - r
    } else {
        return true;
    };
    let dx = i64::from(lx - cx);
    let dy = i64::from(ly - cy);
    let r64 = i64::from(r);
    dx * dx + dy * dy <= r64 * r64
}

fn fill_rounded_rect(
    buf: &mut [u8],
    w: u32,
    h: u32,
    rx: i32,
    ry: i32,
    rw: i32,
    rh: i32,
    radius: i32,
    color: [u8; 4],
) {
    if rw <= 0 || rh <= 0 || color[3] == 0 {
        return;
    }
    if radius <= 0 {
        fill_rect(buf, w, h, rx, ry, rw, rh, color);
        return;
    }
    let x0 = rx.max(0).min(w as i32);
    let y0 = ry.max(0).min(h as i32);
    let x1 = (rx + rw).max(0).min(w as i32);
    let y1 = (ry + rh).max(0).min(h as i32);
    for y in y0..y1 {
        for x in x0..x1 {
            if is_inside_rounded_rect(x, y, rx, ry, rw, rh, radius) {
                blend_pixel(buf, w, h, x, y, color);
            }
        }
    }
}

fn fill_linear_gradient(
    buf: &mut [u8],
    w: u32,
    h: u32,
    rx: i32,
    ry: i32,
    rw: i32,
    rh: i32,
    radius: i32,
    grad: &LinearGradientSpec,
    opacity: f32,
) {
    if rw <= 0 || rh <= 0 || grad.stops.len() < 2 {
        return;
    }
    let rad = grad.angle_deg.to_radians();
    let dx = rad.sin();
    let dy = -rad.cos();
    let x0 = rx.max(0).min(w as i32);
    let y0 = ry.max(0).min(h as i32);
    let x1 = (rx + rw).max(0).min(w as i32);
    let y1 = (ry + rh).max(0).min(h as i32);
    let half_w = (rw as f32) * 0.5;
    let half_h = (rh as f32) * 0.5;
    let proj_max = (half_w * dx.abs() + half_h * dy.abs()).max(1.0);
    let n = grad.stops.len() - 1;
    for y in y0..y1 {
        let ny = (y - ry) as f32 - half_h;
        for x in x0..x1 {
            if radius > 0 && !is_inside_rounded_rect(x, y, rx, ry, rw, rh, radius) {
                continue;
            }
            let nx = (x - rx) as f32 - half_w;
            let t = ((nx * dx + ny * dy) / (2.0 * proj_max) + 0.5).clamp(0.0, 1.0);
            let scaled = t * (n as f32);
            let idx = (scaled.floor() as usize).min(n - 1);
            let frac = (scaled - idx as f32).clamp(0.0, 1.0);
            let a = grad.stops[idx];
            let b = grad.stops[idx + 1];
            let mut px = [0u8; 4];
            for c in 0..4 {
                px[c] = (f32::from(a[c]) + (f32::from(b[c]) - f32::from(a[c])) * frac)
                    .round()
                    .clamp(0.0, 255.0) as u8;
            }
            px[3] = (f32::from(px[3]) * opacity).round().clamp(0.0, 255.0) as u8;
            blend_pixel(buf, w, h, x, y, px);
        }
    }
}

fn sample_picture_bilinear(pic: &crate::web_page::Picture, u: f32, v: f32) -> [u8; 4] {
    if pic.width == 0 || pic.height == 0 {
        return [0, 0, 0, 0];
    }
    let sx = (u * pic.width as f32 - 0.5).clamp(0.0, (pic.width - 1) as f32);
    let sy = (v * pic.height as f32 - 0.5).clamp(0.0, (pic.height - 1) as f32);
    let x0 = sx.floor() as u32;
    let y0 = sy.floor() as u32;
    let x1 = (x0 + 1).min(pic.width - 1);
    let y1 = (y0 + 1).min(pic.height - 1);
    let fx = sx - x0 as f32;
    let fy = sy - y0 as f32;
    let c00 = pic.sample(x0, y0).to_bgra();
    let c10 = pic.sample(x1, y0).to_bgra();
    let c01 = pic.sample(x0, y1).to_bgra();
    let c11 = pic.sample(x1, y1).to_bgra();
    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;
    let mut out = [0u8; 4];
    for c in 0..4 {
        let val = f32::from(c00[c]) * w00
            + f32::from(c10[c]) * w10
            + f32::from(c01[c]) * w01
            + f32::from(c11[c]) * w11;
        out[c] = val.round().clamp(0.0, 255.0) as u8;
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn blit_picture_bgra(
    buf: &mut [u8],
    w: u32,
    h: u32,
    pic: &crate::web_page::Picture,
    rx: i32,
    ry: i32,
    rw: i32,
    rh: i32,
    fit: ObjectFit,
    radius: i32,
    opacity: f32,
) {
    if rw <= 0 || rh <= 0 || pic.width == 0 || pic.height == 0 || opacity <= 0.0 {
        return;
    }
    let nat_w = pic.width as f32;
    let nat_h = pic.height as f32;
    let dst_w = rw as f32;
    let dst_h = rh as f32;
    let effective_fit = match fit {
        ObjectFit::ScaleDown => {
            if nat_w <= dst_w && nat_h <= dst_h {
                ObjectFit::None
            } else {
                ObjectFit::Contain
            }
        }
        other => other,
    };

    let (draw_x, draw_y, draw_w, draw_h, crop_u0, crop_v0, crop_uw, crop_vh) = match effective_fit {
        ObjectFit::Fill => (
            rx as f32, ry as f32, dst_w, dst_h, 0.0f32, 0.0f32, 1.0f32, 1.0f32,
        ),
        ObjectFit::Contain => {
            let scale = (dst_w / nat_w).min(dst_h / nat_h);
            let dw = (nat_w * scale).max(1.0);
            let dh = (nat_h * scale).max(1.0);
            (
                rx as f32 + (dst_w - dw) * 0.5,
                ry as f32 + (dst_h - dh) * 0.5,
                dw,
                dh,
                0.0,
                0.0,
                1.0,
                1.0,
            )
        }
        ObjectFit::Cover => {
            let scale = (dst_w / nat_w).max(dst_h / nat_h);
            let vis_w = (dst_w / scale) / nat_w;
            let vis_h = (dst_h / scale) / nat_h;
            (
                rx as f32,
                ry as f32,
                dst_w,
                dst_h,
                (1.0 - vis_w) * 0.5,
                (1.0 - vis_h) * 0.5,
                vis_w,
                vis_h,
            )
        }
        ObjectFit::None => (
            rx as f32 + (dst_w - nat_w) * 0.5,
            ry as f32 + (dst_h - nat_h) * 0.5,
            nat_w,
            nat_h,
            0.0,
            0.0,
            1.0,
            1.0,
        ),
        ObjectFit::ScaleDown => unreachable!(),
    };

    let clip_x0 = rx.max(0).min(w as i32);
    let clip_y0 = ry.max(0).min(h as i32);
    let clip_x1 = (rx + rw).max(0).min(w as i32);
    let clip_y1 = (ry + rh).max(0).min(h as i32);

    let x0 = (draw_x.floor() as i32).max(clip_x0);
    let y0 = (draw_y.floor() as i32).max(clip_y0);
    let x1 = ((draw_x + draw_w).ceil() as i32).min(clip_x1);
    let y1 = ((draw_y + draw_h).ceil() as i32).min(clip_y1);

    for y in y0..y1 {
        let v = crop_v0 + (((y as f32 + 0.5) - draw_y) / draw_h).clamp(0.0, 1.0) * crop_vh;
        for x in x0..x1 {
            if radius > 0 && !is_inside_rounded_rect(x, y, rx, ry, rw, rh, radius) {
                continue;
            }
            let u = crop_u0 + (((x as f32 + 0.5) - draw_x) / draw_w).clamp(0.0, 1.0) * crop_uw;
            let mut px = sample_picture_bilinear(pic, u, v);
            if opacity < 0.999 {
                px[3] = (f32::from(px[3]) * opacity).round().clamp(0.0, 255.0) as u8;
            }
            blend_pixel(buf, w, h, x, y, px);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_background_image(
    buf: &mut [u8],
    w: u32,
    h: u32,
    pic: &crate::web_page::Picture,
    rx: i32,
    ry: i32,
    rw: i32,
    rh: i32,
    size: BgSize,
    repeat: BgRepeat,
    radius: i32,
    opacity: f32,
) {
    if rw <= 0 || rh <= 0 || pic.width == 0 || pic.height == 0 {
        return;
    }
    match size {
        BgSize::Cover => {
            blit_picture_bgra(
                buf,
                w,
                h,
                pic,
                rx,
                ry,
                rw,
                rh,
                ObjectFit::Cover,
                radius,
                opacity,
            );
        }
        BgSize::Contain => {
            blit_picture_bgra(
                buf,
                w,
                h,
                pic,
                rx,
                ry,
                rw,
                rh,
                ObjectFit::Contain,
                radius,
                opacity,
            );
        }
        BgSize::Explicit(opt_w, opt_h) => {
            let tw = opt_w
                .and_then(|l| l.resolve(rw as f32, w as f32, h as f32))
                .unwrap_or(pic.width as i32)
                .max(1);
            let th = opt_h
                .and_then(|l| l.resolve(rh as f32, w as f32, h as f32))
                .unwrap_or(pic.height as i32)
                .max(1);
            paint_tiled_picture(
                buf, w, h, pic, rx, ry, rw, rh, tw, th, repeat, radius, opacity,
            );
        }
        BgSize::Auto => {
            let tw = pic.width as i32;
            let th = pic.height as i32;
            paint_tiled_picture(
                buf, w, h, pic, rx, ry, rw, rh, tw, th, repeat, radius, opacity,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_tiled_picture(
    buf: &mut [u8],
    w: u32,
    h: u32,
    pic: &crate::web_page::Picture,
    rx: i32,
    ry: i32,
    rw: i32,
    rh: i32,
    tile_w: i32,
    tile_h: i32,
    repeat: BgRepeat,
    radius: i32,
    opacity: f32,
) {
    let x0 = rx.max(0).min(w as i32);
    let y0 = ry.max(0).min(h as i32);
    let x1 = (rx + rw).max(0).min(w as i32);
    let y1 = (ry + rh).max(0).min(h as i32);
    let tw = tile_w.max(1);
    let th = tile_h.max(1);
    for y in y0..y1 {
        let ly = y - ry;
        if matches!(repeat, BgRepeat::NoRepeat | BgRepeat::RepeatX) && ly >= th {
            continue;
        }
        let ty = ly.rem_euclid(th);
        let v = (ty as f32 + 0.5) / (th as f32);
        for x in x0..x1 {
            if radius > 0 && !is_inside_rounded_rect(x, y, rx, ry, rw, rh, radius) {
                continue;
            }
            let lx = x - rx;
            if matches!(repeat, BgRepeat::NoRepeat | BgRepeat::RepeatY) && lx >= tw {
                continue;
            }
            let tx = lx.rem_euclid(tw);
            let u = (tx as f32 + 0.5) / (tw as f32);
            let mut px = sample_picture_bilinear(pic, u, v);
            if opacity < 0.999 {
                px[3] = (f32::from(px[3]) * opacity).round().clamp(0.0, 255.0) as u8;
            }
            blend_pixel(buf, w, h, x, y, px);
        }
    }
}

fn looks_like_binary_image(bytes: &[u8], content_type: Option<&str>) -> bool {
    if let Some(ct) = content_type {
        let lower = ct.to_ascii_lowercase();
        if lower.starts_with("image/") && !lower.contains("svg") {
            return true;
        }
    }
    bytes.starts_with(b"\x89PNG\r\n\x1a\n")
        || bytes.starts_with(&[0xff, 0xd8, 0xff])
        || bytes.starts_with(b"GIF87a")
        || bytes.starts_with(b"GIF89a")
        || bytes.starts_with(b"BM")
        || (bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP")
        || (bytes.len() >= 12
            && &bytes[4..8] == b"ftyp"
            && (&bytes[8..12] == b"avif" || &bytes[8..12] == b"avis" || &bytes[8..12] == b"mif1"))
}

fn collect_document_stylesheets(
    markup: &str,
    base_source: Option<&str>,
    custom_css: &str,
    vw: u32,
    vh: u32,
    loader: &mut ResourceLoader,
) -> (Option<String>, Vec<CssRule>) {
    let mut effective_base = base_source.map(ToOwned::to_owned);
    let mut rules: Vec<CssRule> = Vec::new();
    let mut next_order = 0usize;
    let mut visited_imports = HashSet::new();

    // First pass: find optional <base href="...">
    let bytes = markup.as_bytes();
    let mut scan = 0usize;
    while scan < bytes.len() {
        if bytes[scan] != b'<' {
            scan += 1;
            continue;
        }
        let Some(gt) = find_tag_close(markup, scan + 1) else {
            break;
        };
        let tag_raw = markup[scan + 1..gt].trim();
        scan = gt + 1;
        if tag_raw.starts_with('!') || tag_raw.starts_with('?') || tag_raw.starts_with('/') {
            continue;
        }
        let inner = tag_raw.trim_end_matches('/').trim();
        let (tag_name, attrs_raw) = match inner.find(char::is_whitespace) {
            Some(p) => (&inner[..p], &inner[p..]),
            None => (inner, ""),
        };
        if tag_name.eq_ignore_ascii_case("base") {
            let attrs = parse_html_attrs(attrs_raw);
            if let Some(href) = find_attr_value(&attrs, "href") {
                if let Some(resolved) = resolve_browser_subresource(effective_base.as_deref(), href)
                {
                    effective_base = Some(resolved);
                    break;
                }
            }
        }
    }

    // Second pass: collect <style> blocks and <link rel="stylesheet" href="..."> in document order.
    let lower_all = markup.to_ascii_lowercase();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] != b'<' {
            i += 1;
            continue;
        }
        if markup[i..].starts_with("<!--") {
            if let Some(end) = markup[i + 4..].find("-->") {
                i = i + 4 + end + 3;
                continue;
            }
            break;
        }
        let Some(gt) = find_tag_close(markup, i + 1) else {
            break;
        };
        let tag_raw = markup[i + 1..gt].trim();
        i = gt + 1;
        if tag_raw.starts_with('!') || tag_raw.starts_with('?') || tag_raw.starts_with('/') {
            continue;
        }
        let self_closing = tag_raw.ends_with('/');
        let inner = tag_raw.trim_end_matches('/').trim();
        let (tag_name_raw, attrs_raw) = match inner.find(char::is_whitespace) {
            Some(p) => (&inner[..p], &inner[p..]),
            None => (inner, ""),
        };
        let tag = tag_name_raw.to_ascii_lowercase();
        if tag == "style" && !self_closing {
            if let Some(end_rel) = lower_all[i..].find("</style>") {
                let css_block = &markup[i..i + end_rel];
                parse_stylesheet_rules(
                    css_block,
                    effective_base.as_deref(),
                    vw,
                    vh,
                    &mut rules,
                    &mut next_order,
                    loader,
                    &mut visited_imports,
                    0,
                );
                i += end_rel + 8;
            }
        } else if tag == "link" {
            let attrs = parse_html_attrs(attrs_raw);
            let is_stylesheet = find_attr_value(&attrs, "rel").is_some_and(|rel| {
                rel.split_whitespace()
                    .any(|tok| tok.eq_ignore_ascii_case("stylesheet"))
            });
            if is_stylesheet {
                if let Some(href) = find_attr_value(&attrs, "href") {
                    let media_ok = find_attr_value(&attrs, "media")
                        .map(|m| eval_media_query(m, vw, vh))
                        .unwrap_or(true);
                    if media_ok {
                        if let Some(fetched) =
                            loader.fetch_resolved(effective_base.as_deref(), href)
                        {
                            let css_text = String::from_utf8_lossy(&fetched.bytes).into_owned();
                            let sheet_base =
                                fetched.base_url.as_deref().or(effective_base.as_deref());
                            parse_stylesheet_rules(
                                &css_text,
                                sheet_base,
                                vw,
                                vh,
                                &mut rules,
                                &mut next_order,
                                loader,
                                &mut visited_imports,
                                0,
                            );
                        }
                    }
                }
            }
        }
    }

    if !custom_css.trim().is_empty() {
        parse_stylesheet_rules(
            custom_css,
            effective_base.as_deref(),
            vw,
            vh,
            &mut rules,
            &mut next_order,
            loader,
            &mut visited_imports,
            0,
        );
    }

    (effective_base, rules)
}

fn compute_element_props(
    chain: &[ElemIdentity],
    inherited: &CssProps,
    rules: &[CssRule],
    inline_style: Option<&str>,
    doc_base: Option<&str>,
) -> CssProps {
    let mut matched: Vec<&CssRule> = rules
        .iter()
        .filter(|r| selector_matches(&r.selector, chain))
        .collect();
    matched.sort_by_key(|r| (r.selector.specificity, r.order));

    let mut props = CssProps {
        color: inherited.color,
        font_size: inherited.font_size,
        align: inherited.align,
        hidden: inherited.hidden,
        invisible: inherited.invisible,
        custom_vars: inherited.custom_vars.clone(),
        ..Default::default()
    };
    if let Some(last) = chain.last() {
        match last.tag.as_str() {
            "h1" => props.font_size = Some(40),
            "h2" => props.font_size = Some(32),
            "h3" => props.font_size = Some(24),
            _ => {}
        }
    }
    let mut vars = props.custom_vars.clone();
    for rule in &matched {
        props.apply_decls(&rule.decls, rule.origin_base.as_deref(), &vars);
        vars.extend(props.custom_vars.clone());
    }
    if let Some(style) = inline_style {
        props.apply_decls(style, doc_base, &vars);
    }
    props
}

fn paint_box_background_and_border(
    bgra: &mut [u8],
    w: u32,
    h: u32,
    rx: i32,
    ry: i32,
    rw: i32,
    rh: i32,
    props: &CssProps,
    fallback_border_color: [u8; 4],
    loader: &mut ResourceLoader,
    doc_base: Option<&str>,
) {
    let radius = props.border_radius.unwrap_or(0);
    let opacity = props.opacity.unwrap_or(1.0);
    if let Some(mut bg) = props.bg {
        if opacity < 0.999 {
            bg[3] = (f32::from(bg[3]) * opacity).round().clamp(0.0, 255.0) as u8;
        }
        fill_rounded_rect(bgra, w, h, rx, ry, rw, rh, radius, bg);
    }
    if let Some(ref grad) = props.bg_gradient {
        fill_linear_gradient(bgra, w, h, rx, ry, rw, rh, radius, grad, opacity);
    }
    if let Some((ref img_url, ref origin)) = props.bg_image {
        let base = origin.as_deref().or(doc_base);
        if let Some(fetched) = loader.fetch_resolved(base, img_url) {
            if let Ok(pic) = crate::web_page::decode_picture(&fetched.bytes) {
                paint_background_image(
                    bgra,
                    w,
                    h,
                    &pic,
                    rx,
                    ry,
                    rw,
                    rh,
                    props.bg_size.unwrap_or(BgSize::Auto),
                    props.bg_repeat.unwrap_or(BgRepeat::Repeat),
                    radius,
                    opacity,
                );
            }
        }
    }
    if let Some(bpx) = props.border_px.filter(|&b| b > 0) {
        let mut bc = props.border_color.unwrap_or(fallback_border_color);
        if opacity < 0.999 {
            bc[3] = (f32::from(bc[3]) * opacity).round().clamp(0.0, 255.0) as u8;
        }
        stroke_rect(bgra, w, h, rx, ry, rw, rh, bpx, bc);
    }
}

fn render_browser_resource_to_frame(
    resource: &FetchedBrowserResource,
    custom_css: &str,
    width: u32,
    height: u32,
    transparent_background: bool,
    pts_ms: u64,
    limits: BrowserResourceLimits,
) -> R<Frame> {
    let w = width.clamp(16, 4096);
    let h = height.clamp(16, 4096);
    if looks_like_binary_image(&resource.bytes, resource.content_type.as_deref()) {
        let pic = crate::web_page::decode_picture(&resource.bytes)?;
        let mut bgra = vec![0u8; (w as usize) * (h as usize) * 4];
        if !transparent_background {
            for px in bgra.chunks_exact_mut(4) {
                px.copy_from_slice(&[255, 255, 255, 255]);
            }
        }
        blit_picture_bgra(
            &mut bgra,
            w,
            h,
            &pic,
            0,
            0,
            w as i32,
            h as i32,
            ObjectFit::Contain,
            0,
            1.0,
        );
        return Frame::from_bgra(w, h, pts_ms, bgra);
    }
    let markup = String::from_utf8_lossy(&resource.bytes);
    render_html_css_to_frame_inner(
        &markup,
        resource.base_url.as_deref(),
        custom_css,
        w,
        h,
        transparent_background,
        pts_ms,
        limits,
    )
}

/// Pure-Rust HTML/CSS/SVG/Image rasterizer with external stylesheet and image
/// resolution against `base_source`, producing a real BGRA `Frame`.
pub fn render_html_css_to_frame_with_base(
    markup: &str,
    base_source: Option<&str>,
    custom_css: &str,
    width: u32,
    height: u32,
    transparent_background: bool,
    pts_ms: u64,
) -> R<Frame> {
    render_html_css_to_frame_inner(
        markup,
        base_source,
        custom_css,
        width,
        height,
        transparent_background,
        pts_ms,
        BrowserResourceLimits::default(),
    )
}

/// Pure-Rust HTML/CSS/SVG/Image rasterizer producing a real BGRA `Frame`.
pub fn render_html_css_to_frame(
    markup: &str,
    custom_css: &str,
    width: u32,
    height: u32,
    transparent_background: bool,
    pts_ms: u64,
) -> R<Frame> {
    render_html_css_to_frame_with_base(
        markup,
        None,
        custom_css,
        width,
        height,
        transparent_background,
        pts_ms,
    )
}

#[allow(clippy::too_many_arguments)]
fn render_html_css_to_frame_inner(
    markup: &str,
    base_source: Option<&str>,
    custom_css: &str,
    width: u32,
    height: u32,
    transparent_background: bool,
    pts_ms: u64,
    limits: BrowserResourceLimits,
) -> R<Frame> {
    let w = width.clamp(16, 4096);
    let h = height.clamp(16, 4096);
    let mut loader = ResourceLoader::new(limits);

    let trimmed_markup = markup.trim();
    if trimmed_markup
        .get(..4)
        .is_some_and(|p| p.eq_ignore_ascii_case("<svg"))
        && !trimmed_markup.to_ascii_lowercase().contains("<html")
        && !trimmed_markup.to_ascii_lowercase().contains("<body")
    {
        if let Ok(pic) = crate::web_page::decode_svg(trimmed_markup.as_bytes()) {
            let mut bgra = vec![0u8; (w as usize) * (h as usize) * 4];
            if !transparent_background {
                for px in bgra.chunks_exact_mut(4) {
                    px.copy_from_slice(&[255, 255, 255, 255]);
                }
            }
            blit_picture_bgra(
                &mut bgra,
                w,
                h,
                &pic,
                0,
                0,
                w as i32,
                h as i32,
                ObjectFit::Contain,
                0,
                1.0,
            );
            return Frame::from_bgra(w, h, pts_ms, bgra);
        }
    }

    let (effective_base, rules) =
        collect_document_stylesheets(markup, base_source, custom_css, w, h, &mut loader);

    let root_elem = ElemIdentity {
        tag: "html".to_owned(),
        id: None,
        classes: Vec::new(),
        attrs: Vec::new(),
    };
    let root_props = compute_element_props(
        std::slice::from_ref(&root_elem),
        &CssProps::default(),
        &rules,
        None,
        effective_base.as_deref(),
    );
    let body_elem = ElemIdentity {
        tag: "body".to_owned(),
        id: None,
        classes: Vec::new(),
        attrs: Vec::new(),
    };
    let body_chain = vec![root_elem.clone(), body_elem];
    let body_props = compute_element_props(
        &body_chain,
        &root_props,
        &rules,
        None,
        effective_base.as_deref(),
    );

    let base_bg = body_props
        .bg
        .or(root_props.bg)
        .unwrap_or(if transparent_background {
            [0, 0, 0, 0]
        } else {
            [255, 255, 255, 255]
        });
    let base_fg =
        body_props
            .color
            .or(root_props.color)
            .unwrap_or(if base_bg[3] > 128 && base_bg[0] > 128 {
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
    // Paint body or root background-image / gradient immediately so even fragments without explicit <body> receive stylesheet backgrounds.
    let canvas_bg_props = if body_props.bg_image.is_some() || body_props.bg_gradient.is_some() {
        &body_props
    } else {
        &root_props
    };
    if let Some(ref grad) = canvas_bg_props.bg_gradient {
        fill_linear_gradient(
            &mut bgra,
            w,
            h,
            0,
            0,
            w as i32,
            h as i32,
            0,
            grad,
            canvas_bg_props.opacity.unwrap_or(1.0),
        );
    }
    if let Some((ref img_url, ref origin)) = canvas_bg_props.bg_image {
        let base = origin.as_deref().or(effective_base.as_deref());
        if let Some(fetched) = loader.fetch_resolved(base, img_url) {
            if let Ok(pic) = crate::web_page::decode_picture(&fetched.bytes) {
                paint_background_image(
                    &mut bgra,
                    w,
                    h,
                    &pic,
                    0,
                    0,
                    w as i32,
                    h as i32,
                    canvas_bg_props.bg_size.unwrap_or(BgSize::Auto),
                    canvas_bg_props.bg_repeat.unwrap_or(BgRepeat::Repeat),
                    0,
                    canvas_bg_props.opacity.unwrap_or(1.0),
                );
            }
        }
    }

    let mut cursor_y = body_props.pad_top(16);
    let base_x = body_props.pad_left(16);
    let base_right = body_props.pad_right(16);
    let mut style_stack: Vec<CssProps> = vec![CssProps {
        bg: None,
        color: Some(base_fg),
        font_size: Some(body_props.font_size.unwrap_or(24)),
        padding_top: Some(0),
        padding_right: Some(0),
        padding_bottom: Some(0),
        padding_left: Some(0),
        align: body_props.align,
        custom_vars: body_props.custom_vars.clone(),
        ..Default::default()
    }];
    let mut elem_stack: Vec<ElemIdentity> = vec![root_elem];
    let mut skip_depth = 0usize;

    let bytes = markup.as_bytes();
    let lower_all = markup.to_ascii_lowercase();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            if markup[i..].starts_with("<!--") {
                if let Some(end) = markup[i + 4..].find("-->") {
                    i = i + 4 + end + 3;
                    continue;
                }
                break;
            }
            let Some(gt) = find_tag_close(markup, i + 1) else {
                break;
            };
            let tag_start = i;
            let tag_raw = &markup[i + 1..gt];
            i = gt + 1;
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
                if elem_stack.len() > 1 {
                    elem_stack.pop();
                }
                if matches!(
                    name.as_str(),
                    "div"
                        | "p"
                        | "section"
                        | "header"
                        | "main"
                        | "footer"
                        | "h1"
                        | "h2"
                        | "h3"
                        | "h4"
                        | "li"
                        | "tr"
                ) {
                    cursor_y += 6;
                }
                continue;
            }
            let self_closing = trimmed.ends_with('/');
            let inner = trimmed.trim_end_matches('/').trim();
            let (tag_name_raw, attrs_raw) = match inner.find(char::is_whitespace) {
                Some(p) => (&inner[..p], &inner[p..]),
                None => (inner, ""),
            };
            let tag = tag_name_raw.to_ascii_lowercase();
            let is_void = self_closing
                || matches!(
                    tag.as_str(),
                    "area"
                        | "base"
                        | "br"
                        | "col"
                        | "embed"
                        | "hr"
                        | "img"
                        | "input"
                        | "link"
                        | "meta"
                        | "param"
                        | "source"
                        | "track"
                        | "wbr"
                );
            if matches!(tag.as_str(), "style" | "script" | "head" | "title") {
                if !self_closing {
                    skip_depth += 1;
                }
                continue;
            }
            if skip_depth > 0 {
                continue;
            }
            if matches!(tag.as_str(), "link" | "meta" | "base") {
                continue;
            }
            if tag == "br" {
                let fs = style_stack.last().and_then(|s| s.font_size).unwrap_or(24) as i32;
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
                    (w as i32 - base_x - base_right).max(1),
                    2,
                    [160, 160, 160, 220],
                );
                cursor_y += 12;
                continue;
            }

            let parsed_attrs = parse_html_attrs(attrs_raw);
            let elem_id = find_attr_value(&parsed_attrs, "id").map(|s| s.to_ascii_lowercase());
            let elem_classes: Vec<String> = find_attr_value(&parsed_attrs, "class")
                .map(|c| {
                    c.split_whitespace()
                        .map(|tok| tok.to_ascii_lowercase())
                        .collect()
                })
                .unwrap_or_default();
            let identity = ElemIdentity {
                tag: tag.clone(),
                id: elem_id,
                classes: elem_classes,
                attrs: parsed_attrs.clone(),
            };
            let mut candidate_chain = elem_stack.clone();
            candidate_chain.push(identity.clone());
            let inherited = style_stack.last().cloned().unwrap_or_default();
            let inline_style = find_attr_value(&parsed_attrs, "style");
            let props = compute_element_props(
                &candidate_chain,
                &inherited,
                &rules,
                inline_style,
                effective_base.as_deref(),
            );

            // Inline <svg>: if sized or carrying rich SVG elements, render via pure-Rust SVG engine;
            // otherwise let unsized <svg><circle .../></svg> fall through to direct viewport primitives.
            if tag == "svg" && !self_closing {
                if let Some(end_rel) = lower_all[i..].find("</svg>") {
                    let svg_end = i + end_rel + 6;
                    let svg_block = &markup[tag_start..svg_end];
                    let svg_inner_lower = &lower_all[i..i + end_rel];
                    let has_explicit_box = find_attr_value(&parsed_attrs, "width").is_some()
                        || find_attr_value(&parsed_attrs, "height").is_some()
                        || find_attr_value(&parsed_attrs, "viewbox").is_some()
                        || props.width.is_some()
                        || props.height.is_some();
                    let has_rich_svg = svg_inner_lower.contains("<path")
                        || svg_inner_lower.contains("<polygon")
                        || svg_inner_lower.contains("<polyline")
                        || svg_inner_lower.contains("<ellipse")
                        || svg_inner_lower.contains("<lineargradient")
                        || svg_inner_lower.contains("<radialgradient");
                    if (has_explicit_box || has_rich_svg) && !props.hidden && !props.invisible {
                        if let Ok(pic) = crate::web_page::decode_svg(svg_block.as_bytes()) {
                            let avail_w = (w as i32 - base_x - base_right).max(1);
                            let attr_w = find_attr_value(&parsed_attrs, "width")
                                .and_then(|v| CssLen::parse(v, 16.0))
                                .and_then(|l| l.resolve(avail_w as f32, w as f32, h as f32));
                            let attr_h = find_attr_value(&parsed_attrs, "height")
                                .and_then(|v| CssLen::parse(v, 16.0))
                                .and_then(|l| l.resolve(h as f32, w as f32, h as f32));
                            let css_w = props
                                .width
                                .and_then(|l| l.resolve(avail_w as f32, w as f32, h as f32));
                            let css_h = props
                                .height
                                .and_then(|l| l.resolve(h as f32, w as f32, h as f32));
                            let rw = css_w.or(attr_w).unwrap_or(pic.width as i32).max(1);
                            let rh = css_h.or(attr_h).unwrap_or(pic.height as i32).max(1);
                            let positioned = matches!(
                                props.position,
                                Some(CssPosition::Absolute | CssPosition::Fixed)
                            );
                            let (rx, ry) = resolve_box_origin(
                                &props, positioned, base_x, base_right, cursor_y, rw, rh, w as i32,
                                h as i32,
                            );
                            blit_picture_bgra(
                                &mut bgra,
                                w,
                                h,
                                &pic,
                                rx,
                                ry,
                                rw,
                                rh,
                                props.object_fit.unwrap_or(ObjectFit::Contain),
                                props.border_radius.unwrap_or(0),
                                props.opacity.unwrap_or(1.0),
                            );
                            if !positioned {
                                cursor_y = ry + rh + props.margin_bottom.unwrap_or(4);
                            }
                            i = svg_end;
                            continue;
                        }
                    }
                }
            }

            // SVG geometric primitives (<rect>, <circle>, <line>) for direct viewport overlays
            if tag == "rect" {
                let rx = extract_attr(attrs_raw, "x")
                    .and_then(|v| v.parse::<i32>().ok())
                    .unwrap_or(0);
                let ry = extract_attr(attrs_raw, "y")
                    .and_then(|v| v.parse::<i32>().ok())
                    .unwrap_or(0);
                let rw = extract_attr(attrs_raw, "width")
                    .and_then(|v| v.parse::<i32>().ok())
                    .unwrap_or(w as i32);
                let rh = extract_attr(attrs_raw, "height")
                    .and_then(|v| v.parse::<i32>().ok())
                    .unwrap_or(h as i32);
                let fill = extract_attr(attrs_raw, "fill")
                    .and_then(parse_css_color_bgra)
                    .unwrap_or([200, 160, 60, 255]);
                fill_rect(&mut bgra, w, h, rx, ry, rw, rh, fill);
                if let Some(sc) = extract_attr(attrs_raw, "stroke").and_then(parse_css_color_bgra) {
                    let sw = extract_attr(attrs_raw, "stroke-width")
                        .and_then(|v| v.parse::<i32>().ok())
                        .unwrap_or(1);
                    stroke_rect(&mut bgra, w, h, rx, ry, rw, rh, sw, sc);
                }
                continue;
            }
            if tag == "circle" {
                let cx = extract_attr(attrs_raw, "cx")
                    .and_then(|v| v.parse::<i32>().ok())
                    .unwrap_or(w as i32 / 2);
                let cy = extract_attr(attrs_raw, "cy")
                    .and_then(|v| v.parse::<i32>().ok())
                    .unwrap_or(h as i32 / 2);
                let r = extract_attr(attrs_raw, "r")
                    .and_then(|v| v.parse::<i32>().ok())
                    .unwrap_or(20);
                let fill = extract_attr(attrs_raw, "fill")
                    .and_then(parse_css_color_bgra)
                    .unwrap_or([60, 200, 255, 255]);
                fill_circle(&mut bgra, w, h, cx, cy, r, fill);
                continue;
            }
            if tag == "line" {
                let x1 = extract_attr(attrs_raw, "x1")
                    .and_then(|v| v.parse::<i32>().ok())
                    .unwrap_or(0);
                let y1 = extract_attr(attrs_raw, "y1")
                    .and_then(|v| v.parse::<i32>().ok())
                    .unwrap_or(0);
                let x2 = extract_attr(attrs_raw, "x2")
                    .and_then(|v| v.parse::<i32>().ok())
                    .unwrap_or(w as i32);
                let y2 = extract_attr(attrs_raw, "y2")
                    .and_then(|v| v.parse::<i32>().ok())
                    .unwrap_or(h as i32);
                let stroke = extract_attr(attrs_raw, "stroke")
                    .and_then(parse_css_color_bgra)
                    .unwrap_or(base_fg);
                let sw = extract_attr(attrs_raw, "stroke-width")
                    .and_then(|v| v.parse::<i32>().ok())
                    .unwrap_or(2);
                draw_line(&mut bgra, w, h, x1, y1, x2, y2, sw, stroke);
                continue;
            }

            // <img> element: fetch & decode PNG/BMP/JPEG/GIF/WebP/AVIF/SVG and composite cleanly.
            if tag == "img" {
                if !props.hidden && !props.invisible {
                    if let Some(src) = find_attr_value(&parsed_attrs, "src") {
                        let fetched = loader.fetch_resolved(effective_base.as_deref(), src);
                        let decoded = fetched
                            .as_ref()
                            .and_then(|res| crate::web_page::decode_picture(&res.bytes).ok());
                        if let Some(pic) = decoded {
                            let avail_w = (w as i32 - base_x - base_right).max(1);
                            let attr_w = find_attr_value(&parsed_attrs, "width")
                                .and_then(|v| CssLen::parse(v, 16.0))
                                .and_then(|l| l.resolve(avail_w as f32, w as f32, h as f32));
                            let attr_h = find_attr_value(&parsed_attrs, "height")
                                .and_then(|v| CssLen::parse(v, 16.0))
                                .and_then(|l| l.resolve(h as f32, w as f32, h as f32));
                            let css_w = props
                                .width
                                .and_then(|l| l.resolve(avail_w as f32, w as f32, h as f32));
                            let css_h = props
                                .height
                                .and_then(|l| l.resolve(h as f32, w as f32, h as f32));
                            let spec_w = css_w.or(attr_w);
                            let spec_h = css_h.or(attr_h);
                            let nat_w = pic.width.max(1) as f32;
                            let nat_h = pic.height.max(1) as f32;
                            let (mut rw, mut rh) = match (spec_w, spec_h) {
                                (Some(rw), Some(rh)) => (rw.max(1), rh.max(1)),
                                (Some(rw), None) => (
                                    rw.max(1),
                                    ((rw as f32) * (nat_h / nat_w)).round().max(1.0) as i32,
                                ),
                                (None, Some(rh)) => (
                                    ((rh as f32) * (nat_w / nat_h)).round().max(1.0) as i32,
                                    rh.max(1),
                                ),
                                (None, None) => (pic.width as i32, pic.height as i32),
                            };
                            if let Some(max_w) = props
                                .max_width
                                .and_then(|l| l.resolve(avail_w as f32, w as f32, h as f32))
                                .filter(|&v| v > 0 && rw > v)
                            {
                                let scale = max_w as f32 / rw as f32;
                                rw = max_w;
                                if spec_h.is_none() {
                                    rh = ((rh as f32) * scale).round().max(1.0) as i32;
                                }
                            }
                            if let Some(max_h) = props
                                .max_height
                                .and_then(|l| l.resolve(h as f32, w as f32, h as f32))
                                .filter(|&v| v > 0 && rh > v)
                            {
                                let scale = max_h as f32 / rh as f32;
                                rh = max_h;
                                if spec_w.is_none() {
                                    rw = ((rw as f32) * scale).round().max(1.0) as i32;
                                }
                            }
                            let positioned = matches!(
                                props.position,
                                Some(CssPosition::Absolute | CssPosition::Fixed)
                            );
                            let (rx, ry) = resolve_box_origin(
                                &props, positioned, base_x, base_right, cursor_y, rw, rh, w as i32,
                                h as i32,
                            );
                            if props.bg.is_some()
                                || props.bg_gradient.is_some()
                                || props.border_px.is_some()
                            {
                                paint_box_background_and_border(
                                    &mut bgra,
                                    w,
                                    h,
                                    rx,
                                    ry,
                                    rw,
                                    rh,
                                    &props,
                                    base_fg,
                                    &mut loader,
                                    effective_base.as_deref(),
                                );
                            }
                            blit_picture_bgra(
                                &mut bgra,
                                w,
                                h,
                                &pic,
                                rx,
                                ry,
                                rw,
                                rh,
                                props.object_fit.unwrap_or(ObjectFit::Fill),
                                props.border_radius.unwrap_or(0),
                                props.opacity.unwrap_or(1.0),
                            );
                            if !positioned {
                                cursor_y = ry + rh + props.margin_bottom.unwrap_or(6);
                            }
                        } else if let Some(alt) = find_attr_value(&parsed_attrs, "alt") {
                            let alt_trimmed = alt.trim();
                            if !alt_trimmed.is_empty() {
                                let fs = props.font_size.unwrap_or(16);
                                draw_text_line(
                                    &mut bgra,
                                    w,
                                    h,
                                    base_x,
                                    cursor_y,
                                    alt_trimmed,
                                    fs,
                                    props.color.unwrap_or(base_fg),
                                    0,
                                    [0; 4],
                                    false,
                                );
                                cursor_y += fs as i32 + 6;
                            }
                        }
                    }
                }
                continue;
            }

            if tag == "body" {
                if let Some(bg) = props.bg {
                    for px in bgra.chunks_exact_mut(4) {
                        px.copy_from_slice(&bg);
                    }
                }
                if props.bg_gradient.is_some() || props.bg_image.is_some() {
                    paint_box_background_and_border(
                        &mut bgra,
                        w,
                        h,
                        0,
                        0,
                        w as i32,
                        h as i32,
                        &props,
                        base_fg,
                        &mut loader,
                        effective_base.as_deref(),
                    );
                }
            } else if !props.hidden
                && !props.invisible
                && (props.bg.is_some()
                    || props.bg_image.is_some()
                    || props.bg_gradient.is_some()
                    || props.border_px.is_some_and(|b| b > 0))
            {
                let pad_t = props.pad_top(8);
                let pad_b = props.pad_bottom(8);
                let avail_w = (w as i32 - base_x - base_right).max(16);
                let box_w = props
                    .width
                    .and_then(|l| l.resolve(avail_w as f32, w as f32, h as f32))
                    .unwrap_or(avail_w)
                    .max(1);
                let default_h = props.font_size.unwrap_or(24) as i32 + pad_t + pad_b;
                let box_h = props
                    .height
                    .and_then(|l| l.resolve(h as f32, w as f32, h as f32))
                    .unwrap_or(default_h)
                    .max(1);
                let positioned = matches!(
                    props.position,
                    Some(CssPosition::Absolute | CssPosition::Fixed)
                );
                let (rx, ry) = resolve_box_origin(
                    &props, positioned, base_x, base_right, cursor_y, box_w, box_h, w as i32,
                    h as i32,
                );
                paint_box_background_and_border(
                    &mut bgra,
                    w,
                    h,
                    rx,
                    ry,
                    box_w,
                    box_h,
                    &props,
                    base_fg,
                    &mut loader,
                    effective_base.as_deref(),
                );
                if !positioned && props.height.is_some() {
                    cursor_y = ry + box_h + props.margin_bottom.unwrap_or(4);
                }
            }

            if !is_void {
                style_stack.push(props);
                elem_stack.push(identity);
            }
        } else {
            let next_tag = markup[i..].find('<').map_or(markup.len(), |p| i + p);
            let raw_text = &markup[i..next_tag];
            i = next_tag;
            if skip_depth > 0 {
                continue;
            }
            let props = style_stack.last().cloned().unwrap_or_default();
            if props.hidden || props.invisible {
                continue;
            }
            let clean = decode_html_entities(raw_text);
            let collapsed: String = clean.split_whitespace().collect::<Vec<_>>().join(" ");
            if collapsed.is_empty() {
                continue;
            }
            let font_size = props.font_size.unwrap_or(24);
            let mut color = props.color.unwrap_or(base_fg);
            let opacity = props.opacity.unwrap_or(1.0);
            if opacity < 0.999 {
                color[3] = (f32::from(color[3]) * opacity).round().clamp(0.0, 255.0) as u8;
            }
            let scale = (font_size / 8).max(1) as i32;
            let char_w = (8 * scale).max(1);
            let line_h = (10 * scale).max(8);
            let pad_l = props.pad_left(6);
            let pad_r = props.pad_right(6);
            let pad_t = props.pad_top(6);
            let positioned = matches!(
                props.position,
                Some(CssPosition::Absolute | CssPosition::Fixed)
            );
            let origin_x = if positioned {
                props
                    .left
                    .and_then(|l| l.resolve(w as f32, w as f32, h as f32))
                    .unwrap_or(base_x)
                    + pad_l
            } else {
                base_x + pad_l
            };
            let start_y = if positioned {
                props
                    .top
                    .and_then(|l| l.resolve(h as f32, w as f32, h as f32))
                    .unwrap_or(cursor_y)
                    + pad_t / 2
            } else {
                cursor_y + pad_t / 2
            };
            let avail_w = (w as i32 - origin_x - base_right - pad_r).max(char_w);
            let max_chars = (avail_w / char_w).max(1) as usize;
            let lines = wrap_text_lines(&collapsed, max_chars);
            let mut y = start_y;
            for line in lines {
                let line_px = (line.chars().count() as i32) * char_w;
                let x = match props.align.unwrap_or(TextAlign::Left) {
                    TextAlign::Left => origin_x,
                    TextAlign::Center => ((w as i32 - line_px) / 2).max(base_x),
                    TextAlign::Right => (w as i32 - base_right - pad_r - line_px).max(base_x),
                };
                draw_text_line(
                    &mut bgra, w, h, x, y, &line, font_size, color, 0, [0; 4], false,
                );
                y += line_h;
                if y >= h as i32 {
                    break;
                }
            }
            if !positioned {
                cursor_y = y + 4;
            }
        }
    }

    Frame::from_bgra(w, h, pts_ms, bgra)
}

#[allow(clippy::too_many_arguments)]
fn resolve_box_origin(
    props: &CssProps,
    positioned: bool,
    base_x: i32,
    base_right: i32,
    cursor_y: i32,
    box_w: i32,
    box_h: i32,
    vw: i32,
    vh: i32,
) -> (i32, i32) {
    if positioned {
        let rx = if let Some(l) = props
            .left
            .and_then(|v| v.resolve(vw as f32, vw as f32, vh as f32))
        {
            l
        } else if let Some(r) = props
            .right
            .and_then(|v| v.resolve(vw as f32, vw as f32, vh as f32))
        {
            vw - r - box_w
        } else {
            base_x
        };
        let ry = if let Some(t) = props
            .top
            .and_then(|v| v.resolve(vh as f32, vw as f32, vh as f32))
        {
            t
        } else if let Some(b) = props
            .bottom
            .and_then(|v| v.resolve(vh as f32, vw as f32, vh as f32))
        {
            vh - b - box_h
        } else {
            cursor_y
        };
        return (rx, ry);
    }
    let rx = if matches!(props.margin_left, Some(CssLen::Auto))
        && matches!(props.margin_right, Some(CssLen::Auto))
    {
        ((vw - box_w) / 2).max(0)
    } else if let Some(ml) = props
        .margin_left
        .and_then(|v| v.resolve(vw as f32, vw as f32, vh as f32))
    {
        base_x + ml
    } else {
        match props.align {
            Some(TextAlign::Center) => ((vw - box_w) / 2).max(base_x),
            Some(TextAlign::Right) => (vw - base_right - box_w).max(base_x),
            _ => base_x,
        }
    };
    let ry = cursor_y + props.margin_top.unwrap_or(0);
    let (dx, dy) = if props.position == Some(CssPosition::Relative) {
        (
            props
                .left
                .and_then(|v| v.resolve(vw as f32, vw as f32, vh as f32))
                .unwrap_or(0),
            props
                .top
                .and_then(|v| v.resolve(vh as f32, vw as f32, vh as f32))
                .unwrap_or(0),
        )
    } else {
        (0, 0)
    };
    (rx + dx, ry + dy)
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
        let limits = BrowserResourceLimits::from_config(Some(&cfg));
        let initial_resource = fetch_browser_resource(&cfg.url_or_source, limits)?;
        let initial_frame = render_browser_resource_to_frame(
            &initial_resource,
            &cfg.custom_css,
            cfg.width,
            cfg.height,
            cfg.transparent_background,
            0,
            limits,
        )?;
        let latest = Arc::new(Mutex::new(Some(initial_frame)));

        let lower = cfg.url_or_source.trim().to_ascii_lowercase();
        let is_dynamic = lower.starts_with("http://")
            || lower.starts_with("https://")
            || lower.starts_with("file://")
            || Path::new(cfg.url_or_source.trim()).is_file();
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
                    let refresh_limits = BrowserResourceLimits::from_config(Some(&cfg));
                    if let Ok(res) = fetch_browser_resource(&cfg.url_or_source, refresh_limits) {
                        tick = tick.saturating_add(cfg.refresh_interval_ms);
                        if let Ok(frame) = render_browser_resource_to_frame(
                            &res,
                            &cfg.custom_css,
                            cfg.width,
                            cfg.height,
                            cfg.transparent_background,
                            tick,
                            refresh_limits,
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
            } else if let Some(v) = part
                .strip_prefix("window=")
                .or_else(|| part.strip_prefix("target="))
            {
                cfg.mode = GameCaptureMode::SpecificWindow;
                cfg.target = v.trim().to_owned();
            } else if let Some(v) = part.strip_prefix("cursor=") {
                cfg.capture_cursor =
                    matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes");
            } else if let Some(v) = part
                .strip_prefix("method=")
                .or_else(|| part.strip_prefix("window_method="))
            {
                if let Ok(method) = WindowCaptureMethod::parse(v) {
                    cfg.window_method = method;
                }
            } else if let Some(v) = part.strip_prefix("transparency=") {
                cfg.allow_transparency =
                    matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes");
            } else if let Some(v) = part.strip_prefix("srgb=") {
                cfg.force_srgb =
                    matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes");
            } else if let Some(v) = part.strip_prefix("fps=") {
                if let Ok(fps) = v.trim().parse::<u32>() {
                    cfg.target_fps = fps.clamp(1, 240);
                }
            } else if let Some(v) = part.strip_prefix("limit_fps=") {
                cfg.limit_framerate =
                    matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes");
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
            Some((
                matched.bounds.even(),
                matched.title.clone(),
                Some(matched.id),
            ))
        }
        GameCaptureMode::Foreground => {
            if let Some(title) = foreground_title {
                let needle = title.to_ascii_lowercase();
                if let Some(w) = windows.iter().find(|w| {
                    w.visible && w.title.to_ascii_lowercase() == needle && w.bounds.width >= 16
                }) {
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
        assert!(
            green_pixels > 50,
            "text glyphs must render real green pixels"
        );

        let dir = std::env::temp_dir().join(format!("dl-text-src-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let txt_path = dir.join("title.txt");
        fs::write(&txt_path, "Track One").unwrap();
        let mut file_src = TextFrameSource::from_spec(
            &format!(
                "file:{}|size=16|color=#ffffff|bg=transparent",
                txt_path.display()
            ),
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
        assert!(
            orange_px > 200,
            "CSS styled badge must render orange background"
        );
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
        let (rect, title) =
            resolve_game_capture_rect(&auto_cfg, &monitors, &windows, None).unwrap();
        assert_eq!(rect, CaptureRect::new(0, 0, 1920, 1080));
        assert_eq!(title, "Starlight Racer (DX12)");

        let win_cfg = GameCaptureConfig::parse_spec("game_capture:window=Starlight|fps=120");
        assert_eq!(win_cfg.mode, GameCaptureMode::SpecificWindow);
        assert_eq!(win_cfg.target_fps, 120);
        let (rect2, _) = resolve_game_capture_rect(&win_cfg, &monitors, &windows, None).unwrap();
        assert_eq!(rect2, CaptureRect::new(0, 0, 1920, 1080));
    }

    fn make_solid_png(width: u32, height: u32, rgba: [u8; 4]) -> Vec<u8> {
        fn crc32(data: &[u8]) -> u32 {
            let mut crc = 0xffff_ffffu32;
            for &b in data {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0xedb8_8320 & mask);
                }
            }
            !crc
        }
        fn adler32(data: &[u8]) -> u32 {
            let mut s1 = 1u32;
            let mut s2 = 0u32;
            for &b in data {
                s1 = (s1 + u32::from(b)) % 65521;
                s2 = (s2 + s1) % 65521;
            }
            (s2 << 16) | s1
        }
        fn push_chunk(out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
            out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
            let start = out.len();
            out.extend_from_slice(tag);
            out.extend_from_slice(payload);
            let crc = crc32(&out[start..]);
            out.extend_from_slice(&crc.to_be_bytes());
        }
        let mut raw = Vec::with_capacity((height as usize) * (1 + width as usize * 4));
        for _ in 0..height {
            raw.push(0); // filter type None
            for _ in 0..width {
                raw.extend_from_slice(&rgba);
            }
        }
        // Uncompressed stored zlib stream
        let mut zlib = Vec::with_capacity(raw.len() + 16);
        zlib.push(0x78);
        zlib.push(0x01);
        let mut pos = 0usize;
        while pos < raw.len() {
            let end = (pos + 65535).min(raw.len());
            let is_last = end == raw.len();
            let len = (end - pos) as u16;
            zlib.push(if is_last { 1 } else { 0 });
            zlib.extend_from_slice(&len.to_le_bytes());
            zlib.extend_from_slice(&(!len).to_le_bytes());
            zlib.extend_from_slice(&raw[pos..end]);
            pos = end;
        }
        zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

        let mut png = Vec::new();
        png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[8, 6, 0, 0, 0]); // 8-bit RGBA
        push_chunk(&mut png, b"IHDR", &ihdr);
        push_chunk(&mut png, b"IDAT", &zlib);
        push_chunk(&mut png, b"IEND", &[]);
        png
    }

    fn encode_base64(bytes: &[u8]) -> String {
        const TABLE: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
        for chunk in bytes.chunks(3) {
            let b0 = u32::from(chunk[0]);
            let b1 = if chunk.len() > 1 {
                u32::from(chunk[1])
            } else {
                0
            };
            let b2 = if chunk.len() > 2 {
                u32::from(chunk[2])
            } else {
                0
            };
            let n = (b0 << 16) | (b1 << 8) | b2;
            out.push(TABLE[((n >> 18) & 63) as usize] as char);
            out.push(TABLE[((n >> 12) & 63) as usize] as char);
            out.push(if chunk.len() > 1 {
                TABLE[((n >> 6) & 63) as usize] as char
            } else {
                '='
            });
            out.push(if chunk.len() > 2 {
                TABLE[(n & 63) as usize] as char
            } else {
                '='
            });
        }
        out
    }

    fn encode_chunked(body: &[u8], chunk_size: usize) -> Vec<u8> {
        let mut out = Vec::new();
        let mut idx = 0usize;
        for part in body.chunks(chunk_size.max(1)) {
            if idx == 0 {
                out.extend_from_slice(format!("{:x};ext=demo\r\n", part.len()).as_bytes());
            } else {
                out.extend_from_slice(format!("{:X}\r\n", part.len()).as_bytes());
            }
            out.extend_from_slice(part);
            out.extend_from_slice(b"\r\n");
            idx += 1;
        }
        out.extend_from_slice(b"0\r\nX-Trailer: verified\r\n\r\n");
        out
    }

    #[test]
    fn browser_url_query_parsing_and_chunked_status_validation() {
        let u1 = parse_browser_http_url("https://host?x=1").unwrap();
        assert!(u1.https);
        assert_eq!(u1.host, "host");
        assert_eq!(u1.port, 443);
        assert_eq!(u1.path, "/?x=1");

        let u2 = parse_browser_http_url("https://host?x=1&next=a/b#frag").unwrap();
        assert_eq!(u2.host, "host");
        assert_eq!(u2.path, "/?x=1&next=a/b");

        let u3 = parse_browser_http_url("http://[::1]:8080?x=1#section").unwrap();
        assert!(!u3.https);
        assert_eq!(u3.host, "::1");
        assert_eq!(u3.port, 8080);
        assert_eq!(u3.path, "/?x=1");

        assert!(parse_browser_http_url("http://?x=1").is_err());
        assert!(parse_browser_http_url("http://host:0/").is_err());

        let chunked_body = encode_chunked(b"<div>Hello Chunked</div>", 7);
        let mut raw = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n".to_vec();
        raw.extend_from_slice(&chunked_body);
        let (code, _headers, body) = parse_http_response(&raw, 1024 * 1024).unwrap();
        assert_eq!(code, 200);
        assert_eq!(body, b"<div>Hello Chunked</div>");

        // Truncated chunked response and malformed responses must error honestly.
        let truncated = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n10\r\nabc";
        assert!(parse_http_response(truncated, 1024).is_err());
        assert!(parse_http_response(b"NOT_HTTP_WITHOUT_HEADERS", 1024).is_err());
    }

    #[test]
    fn browser_source_real_http_query_chunked_status_redirect_stylesheets_and_images() {
        use std::net::TcpListener;

        let bg_png = make_solid_png(16, 16, [0x10, 0x30, 0x60, 0xff]);
        let logo_png = make_solid_png(16, 16, [0xff, 0x00, 0xcc, 0xff]);
        let html = concat!(
            "<!doctype html><html><head>",
            "<link rel=\"stylesheet\" href=\"styles/main.css\">",
            "</head><body>",
            "<div class=\"hero\">LIVE</div>",
            "<img class=\"logo\" src=\"assets/logo.png\" alt=\"Logo\">",
            "</body></html>"
        )
        .as_bytes()
        .to_vec();
        let main_css = concat!(
            "/* external stylesheet with @import, CSS vars, and relative background image */\n",
            "@import url(\"tokens.css\");\n",
            "body { background-image: url(\"../assets/bg.png\"); background-size: cover; padding: 12px; }\n",
            ".hero { background-color: var(--accent); width: 160px; height: 48px; color: #ffffff; }\n",
            ".logo { position: absolute; left: 220px; top: 20px; width: 48px; height: 48px; }\n"
        )
        .as_bytes()
        .to_vec();
        let tokens_css = b":root { --accent: #ff5500; }\n".to_vec();

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback http");
        let port = listener.local_addr().unwrap().port();
        let seen_paths: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let seen_bg = Arc::clone(&seen_paths);
        let server_stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&server_stop);
        listener.set_nonblocking(true).unwrap();

        let server = thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                let Ok((mut stream, _)) = listener.accept() else {
                    thread::sleep(Duration::from_millis(5));
                    continue;
                };
                let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                let mut req_buf = [0u8; 4096];
                let n = stream.read(&mut req_buf).unwrap_or(0);
                let req_str = String::from_utf8_lossy(&req_buf[..n]);
                let target = req_str
                    .lines()
                    .next()
                    .and_then(|l| l.split_whitespace().nth(1))
                    .unwrap_or("/")
                    .to_owned();
                seen_bg.lock().unwrap().push(target.clone());

                match target.as_str() {
                    "/?theme=overlay&v=1" => {
                        let chunked = encode_chunked(&html, 19);
                        let head = "HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
                        let _ = stream.write_all(head.as_bytes());
                        let _ = stream.write_all(&chunked);
                    }
                    "/styles/main.css" => {
                        let chunked = encode_chunked(&main_css, 23);
                        let head = "HTTP/1.1 200 OK\r\nContent-Type: text/css\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
                        let _ = stream.write_all(head.as_bytes());
                        let _ = stream.write_all(&chunked);
                    }
                    "/styles/tokens.css" => {
                        let head = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/css\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            tokens_css.len()
                        );
                        let _ = stream.write_all(head.as_bytes());
                        let _ = stream.write_all(&tokens_css);
                    }
                    "/assets/bg.png" => {
                        let head = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            bg_png.len()
                        );
                        let _ = stream.write_all(head.as_bytes());
                        let _ = stream.write_all(&bg_png);
                    }
                    "/assets/logo.png" => {
                        let head = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            logo_png.len()
                        );
                        let _ = stream.write_all(head.as_bytes());
                        let _ = stream.write_all(&logo_png);
                    }
                    "/redirect-me?src=1" => {
                        let head = "HTTP/1.1 302 Found\r\nLocation: /?theme=overlay&v=1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                        let _ = stream.write_all(head.as_bytes());
                    }
                    "/missing" => {
                        let body = b"<h1>Not Found</h1>";
                        let head = format!(
                            "HTTP/1.1 404 Not Found\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(head.as_bytes());
                        let _ = stream.write_all(body);
                    }
                    "/boom" => {
                        let body = b"server error";
                        let head = format!(
                            "HTTP/1.1 500 Internal Server Error\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(head.as_bytes());
                        let _ = stream.write_all(body);
                    }
                    _ => {
                        let head = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                        let _ = stream.write_all(head.as_bytes());
                    }
                }
            }
        });

        // 1. Query-only root URL (no '/' before '?') + chunked HTML + chunked external CSS + @import + PNG bg + PNG <img>.
        let spec = format!(
            "browser:http://127.0.0.1:{port}?theme=overlay&v=1|width=320|height=120|refresh_ms=0"
        );
        let mut src =
            BrowserFrameSource::open_spec(&spec, 320, 120, Arc::new(AtomicBool::new(false)))
                .expect("query-only chunked HTTP page with stylesheet and images must open");
        let frame = src.read_frame().unwrap().unwrap();
        assert_eq!((frame.width, frame.height), (320, 120));
        // Background image from ../assets/bg.png (#103060 -> BGRA [0x60, 0x30, 0x10, 0xff])
        assert_eq!(frame.pixel(4, 114), [0x60, 0x30, 0x10, 0xff]);
        // .hero box styled via @import var(--accent) (#ff5500 -> BGRA [0x00, 0x55, 0xff, 0xff])
        assert_eq!(frame.pixel(150, 30), [0x00, 0x55, 0xff, 0xff]);
        // <img class="logo" src="assets/logo.png"> at (220..268, 20..68) (#ff00cc -> BGRA [0xcc, 0x00, 0xff, 0xff])
        assert_eq!(frame.pixel(244, 44), [0xcc, 0x00, 0xff, 0xff]);
        assert!(
            seen_paths
                .lock()
                .unwrap()
                .iter()
                .any(|p| p == "/?theme=overlay&v=1"),
            "server must receive normalized '/?theme=overlay&v=1' request target"
        );

        // 2. HTTP 302 redirect followed cleanly to the chunked overlay.
        let redir_spec = format!(
            "browser:http://127.0.0.1:{port}/redirect-me?src=1|width=320|height=120|refresh_ms=0"
        );
        let mut redir_src =
            BrowserFrameSource::open_spec(&redir_spec, 320, 120, Arc::new(AtomicBool::new(false)))
                .expect("302 redirect must succeed");
        let redir_frame = redir_src.read_frame().unwrap().unwrap();
        assert_eq!(redir_frame.pixel(244, 44), [0xcc, 0x00, 0xff, 0xff]);

        // 3. Operator custom_css overrides external stylesheet.
        let custom_spec = serde_json::json!({
            "url": format!("http://127.0.0.1:{port}?theme=overlay&v=1"),
            "width": 320,
            "height": 120,
            "css": ".hero { background-color: #00cc44; }",
            "refresh_ms": 0
        })
        .to_string();
        let mut custom_src =
            BrowserFrameSource::open_spec(&custom_spec, 320, 120, Arc::new(AtomicBool::new(false)))
                .expect("JSON spec with custom_css must open");
        let custom_frame = custom_src.read_frame().unwrap().unwrap();
        assert_eq!(custom_frame.pixel(150, 30), [0x44, 0xcc, 0x00, 0xff]);

        // 4. Plain HTTP 404 and 500 must fail honestly with status code.
        let err_404 = BrowserFrameSource::open_spec(
            &format!("browser:http://127.0.0.1:{port}/missing|refresh_ms=0"),
            320,
            120,
            Arc::new(AtomicBool::new(false)),
        )
        .err()
        .expect("HTTP 404 must fail");
        assert!(err_404.contains("404"), "{err_404}");

        let err_500 = BrowserFrameSource::open_spec(
            &format!("browser:http://127.0.0.1:{port}/boom|refresh_ms=0"),
            320,
            120,
            Arc::new(AtomicBool::new(false)),
        )
        .err()
        .expect("HTTP 500 must fail");
        assert!(err_500.contains("500"), "{err_500}");

        server_stop.store(true, Ordering::Relaxed);
        let _ = server.join();
    }

    #[test]
    fn browser_source_local_file_stylesheet_data_url_image_svg_and_standalone_png() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("tmp")
            .join(format!("scene-browser-local-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);

        let local_png = make_solid_png(24, 24, [0x22, 0xee, 0x66, 0xff]);
        let data_png = make_solid_png(16, 16, [0xee, 0xdd, 0x11, 0xff]);
        let data_uri = format!("data:image/png;base64,{}", encode_base64(&data_png));

        let png_path = dir.join("emblem.png");
        fs::write(&png_path, &local_png).unwrap();
        let css_path = dir.join("overlay.css");
        fs::write(
            &css_path,
            "body { background: #182028; padding: 10px; }\n\
             .emblem { position: absolute; left: 20px; top: 20px; width: 40px; height: 40px; }\n\
             .inline-pic { position: absolute; left: 80px; top: 20px; width: 40px; height: 40px; }\n\
             .vec { position: absolute; left: 140px; top: 20px; }\n",
        )
        .unwrap();
        let html_path = dir.join("overlay.html");
        fs::write(
            &html_path,
            format!(
                "<!doctype html><html><head><link rel=\"stylesheet\" href=\"overlay.css\"></head>\
                 <body>\
                 <img class=\"emblem\" src=\"emblem.png\">\
                 <img class=\"inline-pic\" src=\"{data_uri}\">\
                 <svg class=\"vec\" width=\"40\" height=\"40\" viewBox=\"0 0 40 40\">\
                 <rect x=\"0\" y=\"0\" width=\"40\" height=\"40\" fill=\"#3399ff\"/>\
                 </svg>\
                 </body></html>"
            ),
        )
        .unwrap();

        let obs_json_spec = serde_json::json!({
            "is_local_file": true,
            "local_file": html_path.display().to_string(),
            "width": 240,
            "height": 100,
            "refresh_ms": 0
        })
        .to_string();
        let mut src = BrowserFrameSource::open_spec(
            &obs_json_spec,
            240,
            100,
            Arc::new(AtomicBool::new(false)),
        )
        .expect("local HTML with sibling stylesheet, PNG, data URI, and SVG must open");
        let frame = src.read_frame().unwrap().unwrap();
        // Background from overlay.css (#182028 -> BGRA [0x28, 0x20, 0x18, 0xff])
        assert_eq!(frame.pixel(2, 96), [0x28, 0x20, 0x18, 0xff]);
        // Local emblem.png at (40, 40) (#22ee66 -> BGRA [0x66, 0xee, 0x22, 0xff])
        assert_eq!(frame.pixel(40, 40), [0x66, 0xee, 0x22, 0xff]);
        // Data-URI PNG at (100, 40) (#eedd11 -> BGRA [0x11, 0xdd, 0xee, 0xff])
        assert_eq!(frame.pixel(100, 40), [0x11, 0xdd, 0xee, 0xff]);
        // Sized inline SVG at (160, 40) (#3399ff -> BGRA [0xff, 0x99, 0x33, 0xff])
        assert_eq!(frame.pixel(160, 40), [0xff, 0x99, 0x33, 0xff]);

        // Standalone PNG opened directly via BrowserFrameSource
        let mut img_src = BrowserFrameSource::open_spec(
            &format!(
                "browser:{}|width=64|height=64|refresh_ms=0",
                png_path.display()
            ),
            64,
            64,
            Arc::new(AtomicBool::new(false)),
        )
        .expect("standalone PNG must open in BrowserFrameSource");
        let img_frame = img_src.read_frame().unwrap().unwrap();
        assert_eq!(img_frame.pixel(32, 32), [0x66, 0xee, 0x22, 0xff]);

        let _ = fs::remove_dir_all(&dir);
    }
}
