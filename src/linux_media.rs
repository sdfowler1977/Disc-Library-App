use crate::{
    disc::{Io, R},
    queue::Config,
};
use std::{
    io::Read,
    path::Path,
    process::{Command, Stdio},
};
#[derive(Debug, Clone, Default)]
pub struct Info {
    pub size: (u32, u32),
    pub par: (u32, u32),
    pub fps: (u32, u32),
    pub ticks: u64,
    pub video: u32,
    pub audio: u32,
}
fn geometry(i: &Info, height: u32) -> R<((u32, u32), (u32, u32), (u32, u32))> {
    let (w, h) = i.size;
    if w < 16 || h < 16 || w > 8192 || h > 4320 {
        return Err("Unsupported picture size".into());
    }
    let par = if i.par.0 == 0 || i.par.1 == 0 {
        (1, 1)
    } else {
        i.par
    };
    let mut fps = i.fps;
    if fps.1 == 0 || fps.0 as f64 / fps.1 as f64 > 120.0 || fps.0 == 0 {
        return Err("Invalid frame rate".into());
    }
    if fps.0 > 1000000 {
        fps = (
            (fps.0 as f64 / fps.1 as f64 * 10000.0).round() as u32,
            10000,
        )
    }
    if height == 0 {
        return Ok((i.size, par, fps));
    }
    let aspect = w as f64 * par.0 as f64 / h as f64 / par.1 as f64;
    if !(0.25..=4.0).contains(&aspect) {
        return Err("Invalid aspect ratio".into());
    }
    let even = |x: f64| (x * 0.5).round() as u32 * 2;
    let oh = (height as f64).min(height as f64 * 16.0 / 9.0 / aspect);
    Ok(((even(oh * aspect), even(oh)), (1, 1), fps))
}
pub fn target(i: &Info, h: u32) -> R<(u32, u32)> {
    Ok(geometry(i, h)?.0)
}
fn fraction(v: &serde_json::Value, sep: char) -> Option<(u32, u32)> {
    let (n, d) = v.as_str()?.split_once(sep)?;
    let pair = (n.parse::<u32>().ok()?, d.parse::<u32>().ok()?);
    (pair.0 > 0 && pair.1 > 0).then_some(pair)
}
pub fn probe(src: &Path) -> R<Info> {
    let out = Command::new("/usr/bin/ffprobe")
        .args([
            "-v",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            "-i",
        ])
        .arg(src)
        .output()
        .msg()?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr)
            .chars()
            .take(260)
            .collect());
    }
    let data: serde_json::Value = serde_json::from_slice(&out.stdout).map_err(|e| e.to_string())?;
    let streams = data["streams"].as_array().ok_or("Missing movie tracks")?;
    let v = streams
        .iter()
        .find(|s| s["codec_type"] == "video" && s["disposition"]["attached_pic"] != 1)
        .ok_or("Missing picture")?;
    let a = streams
        .iter()
        .find(|s| s["codec_type"] == "audio")
        .ok_or("Missing audio")?;
    let ticks = data["format"]["duration"]
        .as_str()
        .or_else(|| v["duration"].as_str())
        .and_then(|n| n.parse::<f64>().ok())
        .filter(|s| s.is_finite() && *s > 0.)
        .ok_or("Unknown movie runtime")?;
    let info = Info {
        size: (
            v["width"].as_u64().unwrap_or(0) as u32,
            v["height"].as_u64().unwrap_or(0) as u32,
        ),
        par: fraction(&v["sample_aspect_ratio"], ':').unwrap_or((1, 1)),
        fps: fraction(&v["avg_frame_rate"], '/')
            .or_else(|| fraction(&v["r_frame_rate"], '/'))
            .ok_or("Unknown picture cadence")?,
        ticks: (ticks * 1e7).round() as u64,
        video: if v["codec_name"] == "h264" {
            0x34363248
        } else {
            0
        },
        audio: if a["codec_name"] == "aac" { 0x1610 } else { 0 },
    };
    geometry(&info, 0)?;
    Ok(info)
}
pub fn encode(
    src: &Path,
    out: &Path,
    height: u32,
    hw: bool,
    detail: bool,
    quality: crate::quality::Quality,
    progress: impl FnMut(f32) -> R<()>,
) -> R<String> {
    let mut c = Config::load();
    c.height = height;
    c.quality = quality;
    c.detail = detail;
    crate::quality::encode(
        &crate::queue::program("DISC_FFMPEG")?,
        src,
        out,
        &probe(src)?,
        &c,
        hw,
        progress,
    )
}
pub fn preview(src: &Path, mut frame: impl FnMut(Vec<u32>, i64) -> bool) -> R<()> {
    let (w, h) = target(&probe(src)?, 360)?;
    let mut child = Command::new(crate::queue::program("DISC_FFMPEG")?)
        .args(["-nostdin", "-v", "error", "-i"])
        .arg(src)
        .args([
            "-t",
            "30",
            "-an",
            "-vf",
            &format!("fps=24,scale={w}:{h},setsar=1,pad=640:360:(ow-iw)/2:(oh-ih)/2"),
            "-pix_fmt",
            "bgra",
            "-f",
            "rawvideo",
            "-",
        ])
        .stdout(Stdio::piped())
        .spawn()
        .msg()?;
    let mut stdout = child.stdout.take().unwrap();
    let mut count = 0;
    loop {
        let mut raw = vec![0u8; 640 * 360 * 4];
        if stdout.read_exact(&mut raw).is_err() {
            break;
        }
        let data: Vec<u32> = raw
            .chunks_exact(4)
            .map(|b| u32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        if !frame(data, count * 1000 / 24) {
            let _ = child.kill();
            let _ = child.wait();
            return Ok(());
        }
        count += 1;
    }
    if !child.wait().msg()?.success() || count == 0 {
        return Err("Cannot decode preview".into());
    }
    Ok(())
}

/// Decoded preview audio levels (Linux preview decodes video only).
#[derive(Default)]
pub struct PreviewAudio {
    pub samples: std::sync::atomic::AtomicU64,
    pub peak: std::sync::atomic::AtomicU32,
    pub recent_peak: std::sync::atomic::AtomicU32,
    pub done: std::sync::atomic::AtomicBool,
}
impl PreviewAudio {
    pub fn db(level: u32) -> f32 {
        if level == 0 { -96.0 } else { 20.0 * (level as f32 / 32768.0).log10() }
    }
}
pub fn preview_audio(_src: &Path, _stats: &std::sync::Arc<PreviewAudio>) -> R<()> {
    Err("Preview audio decoding is not available on Linux".into())
}
