//! The scope report: the picture the scopes are measured on, the scopes
//! themselves, and the files the report is written out as.
//!
//! The report is the one place the scopes are measured and drawn, so the
//! command line, the served session and the shipped window all show the same
//! measurements of the same picture.

use std::path::Path;

use crate::color_scopes::{self, Frame, Scope, ScopeKind};
use crate::image_png;
use crate::media_pipeline::{analysis, color, mpeg2, ps::PsDemuxer, ps::EsKind, source::SourceKind};
use crate::settings_registry::{Origin, SettingValue, SettingsRegistry};

type R<T> = Result<T, String>;

/// The settings of a scope report.
#[derive(Clone, Debug)]
pub struct Settings {
    /// The scopes the report holds.
    pub kinds: Vec<ScopeKind>,
    /// The picture of the file the scopes are measured on.
    pub frame: usize,
    /// The number of cells along one edge of the vectorscope grid.
    pub cells: usize,
    /// The number of bins along one axis of the histogram.
    pub bins: usize,
    /// How many workers measure the picture at once.
    pub workers: usize,
    /// The width of a drawn scope in pixels.
    pub width: usize,
    /// The height of a drawn scope in pixels.
    pub height: usize,
}

impl Settings {
    /// The settings the scope engine runs with.
    ///
    /// The kind, the worker count, the grid size and the drawn size are read
    /// from the registry, which holds the command line, the environment, the
    /// configuration file, the choice the user made and the built-in default
    /// in that order. A worker count of zero leaves the count to the
    /// parallelism the machine offers.
    pub fn from_registry(
        registry: &SettingsRegistry,
        frame: usize,
        kinds: Option<Vec<ScopeKind>>,
    ) -> R<Settings> {
        let kinds = match kinds {
            Some(kinds) => kinds,
            None => {
                let name = registry.get_text("scope.kind").map_err(|e| e.to_string())?;
                vec![ScopeKind::parse(&name).ok_or_else(|| {
                    format!("The scope {name:?} is not one the program draws.")
                })?]
            }
        };
        let number = |key: &str| -> R<usize> {
            Ok(registry.get_int(key).map_err(|e| e.to_string())? as usize)
        };
        Ok(Settings {
            kinds,
            frame,
            cells: number("scope.cells")?,
            bins: number("scope.bins")?,
            workers: number("scope.workers")?,
            width: number("scope.width")?,
            height: number("scope.height")?,
        })
    }
}

/// One scope of a report.
#[derive(Clone, Debug)]
pub struct ScopeEntry {
    /// The scope the measurements were taken with.
    pub kind: ScopeKind,
    /// The measurements of the scope.
    pub scope: Scope,
    /// The drawn scope, as the top-down zero padded red green blue the
    /// picture writer of the product takes.
    pub pixels: Vec<u32>,
    /// The width of the drawn scope in pixels.
    pub width: usize,
    /// The height of the drawn scope in pixels.
    pub height: usize,
}

/// A report of the scopes of one picture.
#[derive(Clone, Debug)]
pub struct ScopeReport {
    /// The file the picture was read from.
    pub input: String,
    /// The picture of the file the scopes were measured on.
    pub frame: usize,
    /// How many pictures the file holds.
    pub frames: usize,
    /// The width of the picture in pixels.
    pub width: usize,
    /// The height of the picture in pixels.
    pub height: usize,
    /// The scopes of the report.
    pub scopes: Vec<ScopeEntry>,
}

/// Measures the scopes of a picture and draws them.
///
/// The picture is read with the decoders of the product: a picture file is
/// read as a picture and a movie file is decoded into the pictures it holds.
pub fn measure(path: &Path, settings: &Settings) -> R<ScopeReport> {
    let pictures = pictures(path)?;
    if pictures.is_empty() {
        return Err("The file holds no picture to measure".into());
    }
    if settings.frame >= pictures.len() {
        return Err(format!(
            "The file holds {} pictures, so there is no picture {}",
            pictures.len(),
            settings.frame
        ));
    }
    let frame = &pictures[settings.frame];
    let workers = if settings.workers == 0 {
        crate::overrides::measured_core_count() as usize
    } else {
        settings.workers
    };
    let mut scopes = Vec::new();
    for kind in &settings.kinds {
        let scope = color_scopes::measure(*kind, frame, settings.cells, settings.bins, workers)?;
        let pixels = color_scopes::render(&scope, settings.width, settings.height);
        scopes.push(ScopeEntry {
            kind: *kind,
            scope,
            pixels,
            width: settings.width,
            height: settings.height,
        });
    }
    Ok(ScopeReport {
        input: path.display().to_string(),
        frame: settings.frame,
        frames: pictures.len(),
        width: frame.width,
        height: frame.height,
        scopes,
    })
}

/// Writes a report out as the pictures and the statistics of its scopes.
///
/// Every scope is written as a picture of its own and the measurements of
/// every scope are written as one statistics file beside them. The names of
/// the files that were written are returned.
pub fn write(report: &ScopeReport, directory: &Path) -> R<Vec<String>> {
    std::fs::create_dir_all(directory)
        .map_err(|e| format!("Cannot make the output folder: {e}"))?;
    let mut written = Vec::new();
    for entry in &report.scopes {
        let name = format!("{}.png", entry.kind.id());
        let path = directory.join(&name);
        let bytes = crate::snapshot_png::encode(
            entry.width,
            entry.height,
            &entry.pixels,
            &[
                ("Scope", entry.kind.label().to_string()),
                ("Picture", report.input.clone()),
            ],
        );
        std::fs::write(&path, bytes).map_err(|e| format!("Cannot write the scope: {e}"))?;
        written.push(path.display().to_string());
    }
    let statistics = directory.join("scopes.json");
    let text = serde_json::to_string_pretty(&statistics_of(report))
        .map_err(|e| format!("Cannot write the statistics: {e}"))?;
    std::fs::write(&statistics, text).map_err(|e| format!("Cannot write the statistics: {e}"))?;
    written.push(statistics.display().to_string());
    Ok(written)
}

/// The measurements of a report, as the statistics file holds them.
pub fn statistics_of(report: &ScopeReport) -> serde_json::Value {
    let scopes: Vec<serde_json::Value> = report
        .scopes
        .iter()
        .map(|entry| {
            serde_json::json!({
                "kind": entry.kind.id(),
                "name": entry.kind.label(),
                "image": format!("{}.png", entry.kind.id()),
                "width": entry.width,
                "height": entry.height,
                "statistics": statistics_of_scope(&entry.scope),
            })
        })
        .collect();
    serde_json::json!({
        "input": report.input,
        "frame": report.frame,
        "frames": report.frames,
        "picture": {"width": report.width, "height": report.height},
        "scopes": scopes,
    })
}

/// The measurements of one scope, as the statistics file holds them.
pub fn statistics_of_scope(scope: &Scope) -> serde_json::Value {
    match scope {
        Scope::Parade(parade) => serde_json::json!({
            "channels": {
                "red": statistics_of_channel(&parade.red),
                "green": statistics_of_channel(&parade.green),
                "blue": statistics_of_channel(&parade.blue),
            }
        }),
        Scope::Waveform(waveform) => statistics_of_statistics(&waveform.statistics),
        Scope::Vectorscope(vectorscope) => serde_json::json!({
            "cells": vectorscope.cells,
            "count": vectorscope.statistics.count,
            "hue": vectorscope.statistics.hue,
            "chroma": vectorscope.statistics.chroma,
            "peak": vectorscope.statistics.peak,
            "outside": vectorscope.statistics.outside,
        }),
        Scope::Histogram(histogram) => serde_json::json!({
            "bins": histogram.bins,
            "red": histogram.red,
            "green": histogram.green,
            "blue": histogram.blue,
            "luma": histogram.luma,
        }),
    }
}

/// The measurements of one channel of a parade.
fn statistics_of_channel(channel: &color_scopes::ChannelParade) -> serde_json::Value {
    serde_json::json!({
        "count": channel.statistics.count,
        "low": channel.statistics.low,
        "high": channel.statistics.high,
        "mean": channel.statistics.mean,
        "median": channel.statistics.median,
        "below": channel.statistics.below,
        "above": channel.statistics.above,
        "columns": channel.traces.len(),
    })
}

/// The measurements of a set of samples.
fn statistics_of_statistics(statistics: &color_scopes::ScopeStatistics) -> serde_json::Value {
    serde_json::json!({
        "count": statistics.count,
        "low": statistics.low,
        "high": statistics.high,
        "mean": statistics.mean,
        "median": statistics.median,
        "below": statistics.below,
        "above": statistics.above,
    })
}

/// The frame the scope engine measures, built from a packed picture.
///
/// The picture is packed with the red channel in the first byte, which is
/// the order the decoder hands the picture over in.
pub fn frame_of_pixels(pixels: &[u32], width: usize, height: usize) -> R<Frame> {
    if width == 0 || height == 0 {
        return Err("The picture holds no pixel.".into());
    }
    if pixels.len() < width * height {
        return Err("The picture holds fewer pixels than it says.".into());
    }
    let mut red = Vec::with_capacity(width * height);
    let mut green = Vec::with_capacity(width * height);
    let mut blue = Vec::with_capacity(width * height);
    for pixel in pixels.iter().take(width * height) {
        red.push((*pixel & 0xFF) as u8);
        green.push(((*pixel >> 8) & 0xFF) as u8);
        blue.push(((*pixel >> 16) & 0xFF) as u8);
    }
    Frame::from_eight_bit(width, height, &red, &green, &blue)
}

/// The scope of a packed picture, drawn at the size the panel is.
///
/// The scope is measured by the scope engine and drawn by the renderer the
/// command line writes its pictures with, so the window shows the same
/// picture the command line writes.
pub fn scope_of_pixels(
    pixels: &[u32],
    width: usize,
    height: usize,
    kind: ScopeKind,
    cells: usize,
    bins: usize,
    workers: usize,
    out_width: usize,
    out_height: usize,
) -> R<Vec<u32>> {
    let frame = frame_of_pixels(pixels, width, height)?;
    let scope = color_scopes::measure(kind, &frame, cells, bins, workers)?;
    Ok(color_scopes::render(&scope, out_width, out_height))
}

/// The scope command line.
///
/// `--scopes <file> [--frame N] [--kind KIND] --out <folder>` measures the
/// scopes of one picture of a file, writes every scope out as a picture of
/// its own and writes the measurements out as a report beside them.
///
/// The worker count, the grid size and the drawn size are read from the
/// registry, so the command line, the served session and the window measure
/// the picture the same way.
pub fn cli(args: &[String]) -> R<String> {
    let mut source: Option<String> = None;
    let mut out: Option<String> = None;
    let mut kind: Option<String> = None;
    let mut frame: usize = 0;
    let mut workers: Option<u32> = None;
    let mut cells: Option<u32> = None;
    let mut bins: Option<u32> = None;
    let mut width: Option<u32> = None;
    let mut height: Option<u32> = None;
    let mut cursor = 0;
    while cursor < args.len() {
        let arg = args[cursor].clone();
        match arg.as_str() {
            "--frame" => frame = number(args, &mut cursor, "--frame")? as usize,
            "--kind" => kind = Some(text(args, &mut cursor, "--kind")?),
            "--out" => out = Some(text(args, &mut cursor, "--out")?),
            "--workers" => workers = Some(number(args, &mut cursor, "--workers")?),
            "--cells" => cells = Some(number(args, &mut cursor, "--cells")?),
            "--bins" => bins = Some(number(args, &mut cursor, "--bins")?),
            "--width" => width = Some(number(args, &mut cursor, "--width")?),
            "--height" => height = Some(number(args, &mut cursor, "--height")?),
            _ if arg.starts_with("--") => {
                return Err(format!("The scope command line does not know {arg:?}."))
            }
            _ => {
                if source.is_some() {
                    return Err("The scope command line takes one file.".into());
                }
                source = Some(arg);
            }
        }
        cursor += 1;
    }
    let source = source.ok_or("The scope command line needs a file to measure.")?;
    let out = out.ok_or("The scope command line needs a folder to write into.")?;

    let mut registry = SettingsRegistry::for_program(&crate::queue::home());
    let kinds = match kind.as_deref() {
        None => None,
        Some("all") => Some(ScopeKind::all().to_vec()),
        Some(name) => {
            let kind = ScopeKind::parse(name)
                .ok_or_else(|| format!("The scope {name:?} is not one the program draws."))?;
            registry
                .set(
                    "scope.kind",
                    SettingValue::Text(kind.id().to_owned()),
                    Origin::CliOrServeSession,
                )
                .map_err(|e| e.to_string())?;
            None
        }
    };
    let numbers = [
        ("scope.workers", workers),
        ("scope.cells", cells),
        ("scope.bins", bins),
        ("scope.width", width),
        ("scope.height", height),
    ];
    for (key, value) in numbers {
        if let Some(value) = value {
            registry
                .set(
                    key,
                    SettingValue::Int(value as i64),
                    Origin::CliOrServeSession,
                )
                .map_err(|e| e.to_string())?;
        }
    }

    let settings = Settings::from_registry(&registry, frame, kinds)?;
    let report = measure(Path::new(&source), &settings)?;
    let written = write(&report, Path::new(&out))?;
    let mut value = statistics_of(&report);
    value["written"] = serde_json::json!(written);
    serde_json::to_string_pretty(&value).map_err(|e| format!("Cannot write the report: {e}"))
}

/// The value a flag carries.
fn text(args: &[String], cursor: &mut usize, flag: &str) -> R<String> {
    *cursor += 1;
    args.get(*cursor)
        .cloned()
        .ok_or_else(|| format!("{flag} needs a value."))
}

/// The number a flag carries.
fn number(args: &[String], cursor: &mut usize, flag: &str) -> R<u32> {
    let raw = text(args, cursor, flag)?;
    raw.parse::<u32>()
        .map_err(|_| format!("{flag} needs a number, not {raw:?}."))
}

/// Reads the pictures a file holds.
///
/// A picture file gives one picture; a movie file is decoded into every
/// picture it holds.
pub fn pictures(path: &Path) -> R<Vec<Frame>> {
    let bytes = std::fs::read(path).map_err(|e| format!("Cannot read the file: {e}"))?;
    if image_png::is_png(&bytes) {
        let picture = image_png::read(&bytes)?;
        let frame = Frame::from_eight_bit(
            picture.width,
            picture.height,
            &picture.red,
            &picture.green,
            &picture.blue,
        )?;
        return Ok(vec![frame]);
    }
    match crate::media_pipeline::source::detect(path)? {
        SourceKind::Mp4 => mp4_pictures(path),
        SourceKind::ProgramStream => mpeg2_pictures(&program_stream_video(path)?),
        SourceKind::Mpeg2Elementary => mpeg2_pictures(&bytes),
        SourceKind::Matroska => Err("The file is a Matroska movie, which the scopes do not read".into()),
        SourceKind::Avi => Err("The file is an AVI movie, which the scopes do not read".into()),
        SourceKind::Asf => Err("The file is an advanced systems movie, which the scopes do not read".into()),
        SourceKind::Ac3Elementary => Err("The file holds sound only, which the scopes cannot measure".into()),
        SourceKind::Legacy(_) => Err("The file is an older movie, which the scopes do not read".into()),
    }
}

/// The pictures of a movie that carries H.264.
fn mp4_pictures(path: &Path) -> R<Vec<Frame>> {
    let track = analysis::decode_video(path)?;
    let mut frames = Vec::with_capacity(track.frames.len());
    for picture in &track.frames {
        let rgb = color::yuv420p_to_rgb24(
            &picture.y,
            &picture.u,
            &picture.v,
            picture.width,
            picture.height,
        )?;
        let (red, green, blue) = split(&rgb);
        frames.push(Frame::from_eight_bit(
            picture.width,
            picture.height,
            &red,
            &green,
            &blue,
        )?);
    }
    Ok(frames)
}

/// The video of a program stream, as one elementary stream.
fn program_stream_video(path: &Path) -> R<Vec<u8>> {
    let mut demuxer = PsDemuxer::open(path)?;
    let mut video = Vec::new();
    while let Some(chunk) = demuxer.next_chunk()? {
        if chunk.kind == EsKind::Video {
            video.extend_from_slice(&chunk.data);
        }
    }
    if video.is_empty() {
        return Err("The program stream holds no video".into());
    }
    Ok(video)
}

/// The pictures of an MPEG-2 elementary stream.
fn mpeg2_pictures(stream: &[u8]) -> R<Vec<Frame>> {
    let decoded = mpeg2::decode_mpeg2(stream).map_err(|e| format!("Cannot decode the movie: {e}"))?;
    let mut frames = Vec::with_capacity(decoded.len());
    for picture in &decoded {
        let rgb = color::yuv420p_to_rgb24(
            &picture.y,
            &picture.cb,
            &picture.cr,
            picture.width,
            picture.height,
        )?;
        let (red, green, blue) = split(&rgb);
        frames.push(Frame::from_eight_bit(
            picture.width,
            picture.height,
            &red,
            &green,
            &blue,
        )?);
    }
    Ok(frames)
}

/// The three channels of a packed colour picture.
fn split(rgb: &[u8]) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut red = Vec::with_capacity(rgb.len() / 3);
    let mut green = Vec::with_capacity(rgb.len() / 3);
    let mut blue = Vec::with_capacity(rgb.len() / 3);
    for pixel in rgb.chunks_exact(3) {
        red.push(pixel[0]);
        green.push(pixel[1]);
        blue.push(pixel[2]);
    }
    (red, green, blue)
}
