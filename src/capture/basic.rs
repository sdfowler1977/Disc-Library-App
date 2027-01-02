//! The Basic (Automatic) capture mode: hands-free local recording of played
//! video.
//!
//! One monitor focus choice, one DPI-aware capture geometry and one
//! frame-by-frame pipeline stand between the desktop and an MP4 file:
//!
//! - `resolve_capture_region` turns the persisted `MonitorFocus` into the
//!   virtual-screen rectangle to grab - a pinned monitor, or the union of
//!   every monitor when the focus follows the playback.
//! - `capture_dimensions` / `physical_region_dimensions` convert the grabbed
//!   bounds into physical pixels. Per-monitor DPI awareness makes the
//!   enumerated bounds physical, which is what removes the black box a scaled
//!   desktop would otherwise letterbox the capture with; where no awareness
//!   API exists the desktop scale compensates instead.
//! - `BasicSession` runs the shared automation policy, the frame classifier
//!   and the picture locator over every captured frame: auto-start on a
//!   content streak, auto-stop on picture silence, auto-crop to the located
//!   picture, overlay reconstruction through `find_overlay_region` plus
//!   `frame::inpaint_rect`, and the shared upscaling hook on the way out.
//! - `plan_output_path` names one file per recording inside the capture
//!   folder: a sanitised episode slug plus a wall-clock stamp, collision
//!   suffix included.
//!
//! The recording loop itself lives behind `start_basic_capture`: on Windows
//! it drives a GDI region grab, WASAPI loopback audio and the Media
//! Foundation MP4 writer; every other platform reports an honest capability
//! error instead of failing mid-session. The session pipeline above is pure,
//! so the whole automation story is tested against synthetic frames without
//! a display.

use std::{
    collections::VecDeque,
    env, fs,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Condvar, Mutex, MutexGuard,
    },
    thread::JoinHandle,
    time::{Duration, Instant, SystemTime},
};

use disc_os_ffi::capture_devices::{CaptureRect, MonitorInfo, WindowInfo};

use super::analysis::{analyze_frame, find_playing_content, AudioChunk, FrameAnalysis, VisualKind};
use super::automation::{
    AutomationController, AutomationEvent, AutomationPolicy, CapturePhase, StopReason,
};
use super::config::{BasicSettings, EncoderPreference, EngineSettings, MonitorFocus};
#[cfg(windows)]
use super::engine::EngineMode;
#[cfg(windows)]
use super::settings;
#[cfg(windows)]
use disc_os_ffi::encode_settings::{
    cfr_frame_duration_hns, cfr_frame_timestamp_hns, AudioTrackSettings, EncodePixelFormat,
    VideoEncodeSettings,
};
use super::frame::{self, channel_delta, Frame, Rect, R};
use super::upscale;
use crate::live_chapter_markers;
use crate::recording_pause::{PauseController, PauseStatus};
use crate::sr_engine::SrModel;

/// Smallest stationary block that counts as an overlay. A few pixels are
/// sensor noise or encoder artefacts; a logo or a subtitle fragment is not.
pub const MIN_OVERLAY_PIXELS: u64 = 16;

/// An overlay may not cover more than half the picture. Beyond that the
/// "overlay" is a frozen scene and reconstruction would erase real content.
pub const MAX_OVERLAY_FRACTION: f32 = 0.5;

/// Resolve the monitor focus choice to a monitor index. AutoDetect and All
/// return None: the engine then captures the union of the monitors in scope
/// and the motion detector decides which display carries the playback. A
/// multi-monitor set returns None as well; `resolve_capture_region` takes the
/// union of the chosen monitors itself. A window resolves to the display that
/// owns it.
pub fn resolve_focus(focus: &MonitorFocus, monitors: &[MonitorInfo]) -> R<Option<usize>> {
    if monitors.is_empty() {
        return Err("No monitors were enumerated".into());
    }
    match focus {
        MonitorFocus::AutoDetect | MonitorFocus::All => Ok(None),
        MonitorFocus::Primary => Ok(Some(
            monitors.iter().position(|m| m.primary).unwrap_or(0),
        )),
        MonitorFocus::Index(index) => {
            let i = *index as usize;
            if i < monitors.len() {
                Ok(Some(i))
            } else {
                Err(format!(
                    "Monitor {index} is not among the {} enumerated",
                    monitors.len()
                ))
            }
        }
        MonitorFocus::Set(indices) => {
            if indices.is_empty() {
                return Err("The monitor set carries no monitor".into());
            }
            if indices.len() == 1 {
                let i = indices[0] as usize;
                if i < monitors.len() {
                    return Ok(Some(i));
                }
                return Err(format!(
                    "Monitor {} is not among the {} enumerated",
                    indices[0],
                    monitors.len()
                ));
            }
            Ok(None)
        }
        MonitorFocus::DisplayId(id) => monitors
            .iter()
            .position(|m| monitor_matches_id(m, id))
            .map(Some)
            .ok_or_else(|| {
                format!(
                    "Display '{id}' is not among the {} enumerated",
                    monitors.len()
                )
            }),
        MonitorFocus::DisplayIds(ids) => {
            if ids.is_empty() {
                return Err("The monitor set carries no monitor".into());
            }
            if ids.len() == 1 {
                return monitors
                    .iter()
                    .position(|m| monitor_matches_id(m, &ids[0]))
                    .map(Some)
                    .ok_or_else(|| {
                        format!(
                            "Display '{}' is not among the {} enumerated",
                            ids[0],
                            monitors.len()
                        )
                    });
            }
            for id in ids {
                if !monitors.iter().any(|m| monitor_matches_id(m, id)) {
                    return Err(format!(
                        "Display '{id}' is not among the {} enumerated",
                        monitors.len()
                    ));
                }
            }
            Ok(None)
        }
        MonitorFocus::Window(id) => {
            let windows = disc_os_ffi::capture_devices::enumerate_windows();
            let index = windows
                .iter()
                .find(|window| window.id == *id)
                .and_then(|window| window.monitor_index)
                .ok_or_else(|| format!("Window {id} is not among the enumerated windows"))?;
            Ok(Some(index))
        }
    }
}

/// Strip an optional `monitor:` or `display:` prefix to compare stable tokens.
fn strip_monitor_prefix(s: &str) -> &str {
    let trimmed = s.trim();
    trimmed
        .strip_prefix("monitor:")
        .or_else(|| trimmed.strip_prefix("display:"))
        .unwrap_or(trimmed)
}

/// Whether `monitor` matches a stable display identifier (exact or stripped of `monitor:`/`display:`).
fn monitor_matches_id(monitor: &MonitorInfo, target: &str) -> bool {
    monitor.id == target || strip_monitor_prefix(&monitor.id) == strip_monitor_prefix(target)
}

/// The virtual-screen rectangle the Basic mode grabs for one focus choice.
/// A pinned focus resolves to that monitor's bounds; a set resolves to the
/// union of the chosen monitors; a window resolves to the window's own
/// bounds; AutoDetect and All take the union of every monitor so the detector
/// can follow playback anywhere.
pub fn resolve_capture_region(
    focus: &MonitorFocus,
    monitors: &[MonitorInfo],
) -> R<CaptureRect> {
    match focus {
        MonitorFocus::Set(indices) if indices.len() > 1 => {
            let chosen: Vec<&MonitorInfo> = monitors
                .iter()
                .filter(|monitor| indices.contains(&(monitor.index as u16)))
                .collect();
            if chosen.is_empty() {
                return Err(
                    "None of the chosen monitors is among the enumerated".to_string()
                );
            }
            Ok(union_bounds(chosen.iter().map(|monitor| &monitor.bounds)))
        }
        MonitorFocus::DisplayIds(ids) if ids.len() > 1 => {
            let mut chosen: Vec<&MonitorInfo> = Vec::with_capacity(ids.len());
            for id in ids {
                let monitor = monitors
                    .iter()
                    .find(|monitor| monitor_matches_id(monitor, id))
                    .ok_or_else(|| {
                        format!(
                            "Display '{id}' is not among the {} enumerated",
                            monitors.len()
                        )
                    })?;
                chosen.push(monitor);
            }
            Ok(union_bounds(chosen.iter().map(|monitor| &monitor.bounds)))
        }
        MonitorFocus::Window(id) => {
            let windows = disc_os_ffi::capture_devices::enumerate_windows();
            let window = windows
                .iter()
                .find(|window| window.id == *id)
                .ok_or_else(|| {
                    format!("Window {id} is not among the enumerated windows")
                })?;
            Ok(window.bounds)
        }
        _ => match resolve_focus(focus, monitors)? {
            Some(index) => {
                let b = &monitors[index].bounds;
                Ok(CaptureRect::new(b.x, b.y, b.width, b.height))
            }
            None => Ok(union_bounds(
                monitors.iter().map(|monitor| &monitor.bounds),
            )),
        },
    }
}

/// Resolve the full Basic capture rectangle using the saved `capture.source`
/// (via `settings.focus`), `capture.region` (via `settings.capture_region`),
/// and `capture.dpi_framing` (via `settings.dpi_framing`).
pub fn resolve_basic_capture_rect(
    settings: &BasicSettings,
    monitors: &[MonitorInfo],
    windows: &[WindowInfo],
    dpi_aware: bool,
) -> R<CaptureRect> {
    use disc_library::monitor_picker as picker;

    if monitors.is_empty() {
        return Err("No monitors were enumerated".into());
    }
    let picker_displays: Vec<picker::Display> = monitors
        .iter()
        .map(|monitor| {
            let scale = if settings.dpi_framing && !dpi_aware {
                monitor.scale_percent.max(1)
            } else {
                100
            };
            picker::Display {
                x: monitor.bounds.x,
                y: monitor.bounds.y,
                width: monitor.bounds.width,
                height: monitor.bounds.height,
                scale_percent: scale,
            }
        })
        .collect();
    let layout = picker::MonitorLayout::measure(&picker_displays);
    let scope = match &settings.focus {
        MonitorFocus::Window(id) => {
            let window = windows
                .iter()
                .find(|w| w.id == *id)
                .ok_or_else(|| format!("Window {id} is not among the enumerated windows"))?;
            let owner = window
                .monitor_index
                .and_then(|idx| monitors.get(idx))
                .or_else(|| {
                    disc_os_ffi::capture_devices::owning_monitor(monitors, &window.bounds)
                        .and_then(|idx| monitors.get(idx))
                });
            if settings.dpi_framing && !dpi_aware {
                if let Some(mon) = owner {
                    let s = i64::from(mon.scale_percent.max(1));
                    if s != 100 {
                        let rel_x = i64::from(window.bounds.x) - i64::from(mon.bounds.x);
                        let rel_y = i64::from(window.bounds.y) - i64::from(mon.bounds.y);
                        let wx = i64::from(mon.bounds.x) + (rel_x * s) / 100;
                        let wy = i64::from(mon.bounds.y) + (rel_y * s) / 100;
                        let ww = ((i64::from(window.bounds.width) * s) / 100).max(2) as u32;
                        let wh = ((i64::from(window.bounds.height) * s) / 100).max(2) as u32;
                        picker::Bounds {
                            x: wx as i32,
                            y: wy as i32,
                            width: ww,
                            height: wh,
                        }
                    } else {
                        picker::Bounds {
                            x: window.bounds.x,
                            y: window.bounds.y,
                            width: window.bounds.width,
                            height: window.bounds.height,
                        }
                    }
                } else {
                    picker::Bounds {
                        x: window.bounds.x,
                        y: window.bounds.y,
                        width: window.bounds.width,
                        height: window.bounds.height,
                    }
                }
            } else {
                picker::Bounds {
                    x: window.bounds.x,
                    y: window.bounds.y,
                    width: window.bounds.width,
                    height: window.bounds.height,
                }
            }
        }
        MonitorFocus::AutoDetect | MonitorFocus::All => layout.focus_scope(picker::Focus::Both)?,
        MonitorFocus::Primary => {
            let idx = monitors.iter().position(|m| m.primary).unwrap_or(0);
            layout.focus_scope(picker::Focus::Single(idx))?
        }
        MonitorFocus::Index(index) => layout.focus_scope(picker::Focus::Single(*index as usize))?,
        MonitorFocus::Set(indices) => {
            if indices.is_empty() {
                return Err("The monitor set carries no monitor".into());
            }
            let mut rects = Vec::with_capacity(indices.len());
            for &idx in indices {
                rects.push(layout.focus_scope(picker::Focus::Single(idx as usize))?);
            }
            union_picker_bounds(&rects)?
        }
        MonitorFocus::DisplayId(id) => {
            let idx = monitors
                .iter()
                .position(|m| monitor_matches_id(m, id))
                .ok_or_else(|| {
                    format!(
                        "Display '{id}' is not among the {} enumerated",
                        monitors.len()
                    )
                })?;
            layout.focus_scope(picker::Focus::Single(idx))?
        }
        MonitorFocus::DisplayIds(ids) => {
            if ids.is_empty() {
                return Err("The monitor set carries no monitor".into());
            }
            let mut rects = Vec::with_capacity(ids.len());
            for id in ids {
                let idx = monitors
                    .iter()
                    .position(|m| monitor_matches_id(m, id))
                    .ok_or_else(|| {
                        format!(
                            "Display '{id}' is not among the {} enumerated",
                            monitors.len()
                        )
                    })?;
                rects.push(layout.focus_scope(picker::Focus::Single(idx))?);
            }
            union_picker_bounds(&rects)?
        }
    };
    let grab = match settings.capture_region {
        Some((rx, ry, rw, rh)) => {
            let max_w = i64::from(scope.width);
            let max_h = i64::from(scope.height);
            let left = (i64::from(rx).clamp(0, max_w) + 1) & !1;
            let top = (i64::from(ry).clamp(0, max_h) + 1) & !1;
            let right = (i64::from(rx) + i64::from(rw)).clamp(0, max_w) & !1;
            let bottom = (i64::from(ry) + i64::from(rh)).clamp(0, max_h) & !1;
            if right <= left || bottom <= top {
                return Err("The region carries no picture".into());
            }
            CaptureRect::new(
                scope.x + left as i32,
                scope.y + top as i32,
                (right - left) as u32,
                (bottom - top) as u32,
            )
        }
        None => CaptureRect::new(scope.x, scope.y, scope.width, scope.height),
    };
    Ok(grab)
}

/// Resolved capture and output dimensions for a Basic mode recording.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BasicRecordingPlan {
    pub grab: CaptureRect,
    pub output_width: u32,
    pub output_height: u32,
}

/// Refine a base capture rectangle with AI/measured content bounds on a probe
/// BGRA frame, snapping the resulting rectangle onto the even pixel grid.
pub fn refine_ai_capture_rect(base: CaptureRect, fw: u32, fh: u32, bgra: &[u8]) -> CaptureRect {
    use disc_library::monitor_picker as picker;
    if fw < 2 || fh < 2 || bgra.len() != (fw as usize) * (fh as usize) * 4 {
        return base.even();
    }
    let luma: Vec<u8> = bgra
        .chunks_exact(4)
        .map(|px| {
            (((77 * i32::from(px[2]) + 150 * i32::from(px[1]) + 29 * i32::from(px[0])) >> 8)
                .clamp(0, 255)) as u8
        })
        .collect();
    let advisor = picker::ContentAdvisor::new(&luma, fw as usize);
    let detect_state = picker::PickerState {
        crop: None,
        assist: true,
        ..picker::PickerState::default()
    };
    if let Ok(verified) = picker::apply_crop(&detect_state, &luma, fw, fh, Some(&advisor)) {
        let candidate = CaptureRect::new(
            base.x + verified.bounds.left,
            base.y + verified.bounds.top,
            verified.bounds.width(),
            verified.bounds.height(),
        )
        .even();
        if candidate.width >= 2 && candidate.height >= 2 {
            return candidate;
        }
    }
    base.even()
}

/// Resolve the Basic mode grab rectangle (including manual crop, AI region
/// measurement via `probe`, and DPI framing) and final encoder output size.
pub fn plan_basic_recording_with_probe<F>(
    settings: &BasicSettings,
    monitors: &[MonitorInfo],
    windows: &[WindowInfo],
    dpi_aware: bool,
    mut probe: F,
) -> R<BasicRecordingPlan>
where
    F: FnMut(CaptureRect) -> R<(usize, usize, Vec<u8>)>,
{
    let mut grab = resolve_basic_capture_rect(settings, monitors, windows, dpi_aware)?.even();
    let allow_partial_clip = matches!(settings.focus, MonitorFocus::Window(_));
    if settings.capture_region.is_none() && settings.region_mode.eq_ignore_ascii_case("ai") {
        let (fw, fh, bgra) = probe(grab)?;
        disc_os_ffi::capture_devices::validate_framebuffer_coverage(grab, fw, fh, allow_partial_clip)?;
        grab = refine_ai_capture_rect(grab, fw as u32, fh as u32, &bgra);
    }
    if grab.width < 2 || grab.height < 2 {
        return Err("The display region is too small to record".into());
    }
    let (output_width, output_height) =
        match upscale::plan_dimensions(grab.width, grab.height, settings.upscale_target)? {
            Some((uw, uh)) => (uw, uh),
            None => (grab.width, grab.height),
        };
    Ok(BasicRecordingPlan {
        grab,
        output_width,
        output_height,
    })
}

fn union_picker_bounds(
    bounds: &[disc_library::monitor_picker::Bounds],
) -> R<disc_library::monitor_picker::Bounds> {
    if bounds.is_empty() {
        return Err("The selection carries no picture".into());
    }
    let left = bounds.iter().map(|b| i64::from(b.x)).min().unwrap_or(0);
    let top = bounds.iter().map(|b| i64::from(b.y)).min().unwrap_or(0);
    let right = bounds
        .iter()
        .map(|b| i64::from(b.x) + i64::from(b.width))
        .max()
        .unwrap_or(0);
    let bottom = bounds
        .iter()
        .map(|b| i64::from(b.y) + i64::from(b.height))
        .max()
        .unwrap_or(0);
    if right <= left || bottom <= top {
        return Err("The selection carries no picture".into());
    }
    Ok(disc_library::monitor_picker::Bounds {
        x: left as i32,
        y: top as i32,
        width: (right - left) as u32,
        height: (bottom - top) as u32,
    })
}

/// The smallest virtual-screen rectangle that covers every rectangle it is
/// given. An empty iterator is refused; a caller never unions nothing.
fn union_bounds<'a>(bounds: impl Iterator<Item = &'a CaptureRect>) -> CaptureRect {
    let mut min_x = i32::MAX;
    let mut min_y = i32::MAX;
    let mut max_x = i32::MIN;
    let mut max_y = i32::MIN;
    let mut count = 0usize;
    for b in bounds {
        min_x = min_x.min(b.x);
        min_y = min_y.min(b.y);
        max_x = max_x.max(b.x + b.width as i32);
        max_y = max_y.max(b.y + b.height as i32);
        count += 1;
    }
    if count == 0 {
        return CaptureRect::new(0, 0, 0, 0);
    }
    CaptureRect::new(
        min_x,
        min_y,
        (max_x - min_x) as u32,
        (max_y - min_y) as u32,
    )
}

/// Whether the bounds the desktop reports are the pixels of the display
/// they belong to.
///
/// A desktop that is per monitor aware hands the bounds of a display out in
/// the pixels of that display, so a layout of two densities has one gapless
/// picture and a capture of it carries no black padding. A desktop that
/// hands them out in the units of the screen that draws them is measured by
/// the density of each display.
pub fn display_bounds_are_physical() -> bool {
    crate::native::display_bounds_are_physical()
}

/// Physical capture size of one monitor.
///
/// A process with per-monitor DPI awareness receives physical bounds from the
/// enumeration, so the size is the bounds themselves at any scale. A process
/// without awareness receives virtualised logical bounds on a scaled desktop
/// and must scale them back up by the desktop scale - this conversion is what
/// keeps the capture free of the black box a scaled desktop letterboxes it
/// with. At 100% scaling both paths agree, so scaling off never changes the
/// result. Extents are rounded down to even for the encoder planes.
pub fn capture_dimensions(monitor: &MonitorInfo, process_is_dpi_aware: bool) -> (u32, u32) {
    let scale = if process_is_dpi_aware {
        100
    } else {
        monitor.scale_percent.max(1)
    };
    let w = monitor.bounds.width as u64 * scale as u64 / 100;
    let h = monitor.bounds.height as u64 * scale as u64 / 100;
    ((w as u32) & !1, (h as u32) & !1)
}

/// Physical capture size of a grab region, using the desktop scale of the
/// monitor the region mostly sits on when the process is not DPI aware.
pub fn physical_region_dimensions(
    region: &CaptureRect,
    monitors: &[MonitorInfo],
    process_is_dpi_aware: bool,
) -> (u32, u32) {
    let scale = if process_is_dpi_aware {
        100
    } else {
        dominant_scale(monitors, region)
    };
    let w = region.width as u64 * scale as u64 / 100;
    let h = region.height as u64 * scale as u64 / 100;
    ((w as u32) & !1, (h as u32) & !1)
}

/// The scale of the monitor with the largest overlap with `region`; 100 when
/// the region touches no known monitor.
fn dominant_scale(monitors: &[MonitorInfo], region: &CaptureRect) -> u32 {
    let region_rect =
        Rect::new(region.x, region.y, region.width, region.height);
    let mut best = (0u64, 100u32);
    for monitor in monitors {
        let m = Rect::new(
            monitor.bounds.x,
            monitor.bounds.y,
            monitor.bounds.width,
            monitor.bounds.height,
        );
        let overlap = m
            .intersection(&region_rect)
            .map(|r| r.area())
            .unwrap_or(0);
        if overlap > best.0 {
            best = (overlap, monitor.scale_percent.max(1));
        }
    }
    best.1
}

/// Locate a static overlay - a burned-in logo, a subtitle band, a player HUD -
/// inside the recorded picture: the largest connected region of pixels that
/// did not move between the frame pair. None when the picture is mostly still
/// (a frozen scene is not an overlay), when nothing is still, or when the
/// still region is too small to be one. The returned rectangle is in frame
/// coordinates and ready for `frame::inpaint_rect`.
pub fn find_overlay_region(
    cur: &Frame,
    prev: &Frame,
    region: Rect,
    motion_threshold: u8,
) -> Option<Rect> {
    if cur.width != prev.width || cur.height != prev.height {
        return None;
    }
    let region = region
        .clamp_to(&Rect::new(0, 0, cur.width, cur.height))
        .filter(|r| r.width >= 2 && r.height >= 2)?;
    let w = region.width as usize;
    let h = region.height as usize;
    let mut stationary = vec![false; w * h];
    let mut still = 0u64;
    for ry in 0..h {
        for rx in 0..w {
            let x = (region.x + rx as i32) as u32;
            let y = (region.y + ry as i32) as u32;
            let moved = channel_delta(cur.pixel(x, y), prev.pixel(x, y))
                > motion_threshold as u32;
            if !moved {
                stationary[ry * w + rx] = true;
                still += 1;
            }
        }
    }
    if still < MIN_OVERLAY_PIXELS
        || (still as f32) > region.area() as f32 * MAX_OVERLAY_FRACTION
    {
        return None;
    }
    // Largest 4-connected stationary component, flood-filled from a stack.
    let mut visited = vec![false; w * h];
    let mut best: Option<(u64, i32, i32, i32, i32)> = None;
    for seed in 0..w * h {
        if !stationary[seed] || visited[seed] {
            continue;
        }
        let mut stack = vec![seed];
        visited[seed] = true;
        let mut size = 0u64;
        let (mut min_x, mut min_y) = (i32::MAX, i32::MAX);
        let (mut max_x, mut max_y) = (i32::MIN, i32::MIN);
        while let Some(idx) = stack.pop() {
            let ry = (idx / w) as i32;
            let rx = (idx % w) as i32;
            size += 1;
            min_x = min_x.min(rx);
            min_y = min_y.min(ry);
            max_x = max_x.max(rx);
            max_y = max_y.max(ry);
            for (nx, ny) in [(rx - 1, ry), (rx + 1, ry), (rx, ry - 1), (rx, ry + 1)] {
                if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                    continue;
                }
                let nidx = (ny * w as i32 + nx) as usize;
                if stationary[nidx] && !visited[nidx] {
                    visited[nidx] = true;
                    stack.push(nidx);
                }
            }
        }
        if best.map(|(s, _, _, _, _)| size > s).unwrap_or(true) {
            best = Some((size, min_x, min_y, max_x, max_y));
        }
    }
    let (_, min_x, min_y, max_x, max_y) = best?;
    Some(Rect::new(
        region.x + min_x,
        region.y + min_y,
        (max_x - min_x + 1) as u32,
        (max_y - min_y + 1) as u32,
    ))
}

/// The number of picture buffers one capture ring holds.
///
/// The ring is bounded on purpose: a recording that runs for hours must not
/// grow a queue of pictures. Three buffers let the grab run a picture ahead
/// of the picture that is being analysed and encoded without ever holding
/// more than three full size frames.
pub const CAPTURE_RING_SLOTS: usize = 3;

/// How long one lease waits for a buffer before it gives the wait up. The
/// wait is short so a stopping recording is noticed without a delay.
pub const RING_WAIT: Duration = Duration::from_millis(100);

/// A bounded ring of capture frames.
///
/// The ring owns a fixed number of picture buffers. The producer leases a
/// free buffer, fills it and publishes it; the consumer leases a published
/// picture and hands the buffer back when the picture is done. The picture
/// travels through the ring by ownership, so the grab hands its buffer
/// straight to the analysis and the encoder instead of copying the picture
/// from one stage to the next, and the number of live buffers never grows
/// with the length of the recording.
pub struct FrameRing {
    state: Arc<Mutex<RingState>>,
    signal: Arc<Condvar>,
}

/// The books of one ring.
struct RingState {
    /// The buffer of every slot. A slot holds its buffer while it is free
    /// or published; a slot on lease holds nothing.
    slots: Vec<Option<Frame>>,
    /// The slots that are ready to be filled.
    free: Vec<usize>,
    /// The published pictures, oldest first.
    published: VecDeque<usize>,
}

impl FrameRing {
    /// A ring with `capacity` picture buffers. A capacity below one is
    /// raised to one, so the ring always holds a buffer to fill.
    pub fn new(capacity: usize) -> FrameRing {
        let capacity = capacity.max(1);
        let mut slots = Vec::with_capacity(capacity);
        let mut free = Vec::with_capacity(capacity);
        for slot in 0..capacity {
            slots.push(None);
            free.push(slot);
        }
        FrameRing {
            state: Arc::new(Mutex::new(RingState {
                slots,
                free,
                published: VecDeque::new(),
            })),
            signal: Arc::new(Condvar::new()),
        }
    }

    /// The number of buffers the ring holds.
    pub fn capacity(&self) -> usize {
        self.lock().slots.len()
    }

    /// The number of published pictures waiting to be leased.
    pub fn ready(&self) -> usize {
        self.lock().published.len()
    }

    /// The number of buffers ready to be filled.
    pub fn free(&self) -> usize {
        self.lock().free.len()
    }

    /// Lease a free buffer, waiting up to `timeout` for one to come back.
    ///
    /// None means every buffer was taken for the whole wait: each one is
    /// either being filled or waiting to be consumed.
    pub fn lease_free(&self, timeout: Duration) -> Option<FrameLease> {
        let deadline = Instant::now() + timeout;
        let mut state = self.lock();
        loop {
            if let Some(slot) = state.free.pop() {
                let frame = state.slots[slot].take();
                return Some(self.lease(slot, frame));
            }
            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            state = self.wait(state, deadline - now);
        }
    }

    /// Lease the oldest published picture, waiting up to `timeout` for one.
    pub fn lease_ready(&self, timeout: Duration) -> Option<FrameLease> {
        let deadline = Instant::now() + timeout;
        let mut state = self.lock();
        loop {
            if let Some(slot) = state.published.pop_front() {
                let frame = state.slots[slot].take();
                return Some(self.lease(slot, frame));
            }
            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            state = self.wait(state, deadline - now);
        }
    }

    /// Publish a filled buffer so that a consumer can lease it.
    ///
    /// The lease gives its picture to the ring; the ring hands the same
    /// buffer back to the producer that takes it again.
    pub fn publish(&self, mut lease: FrameLease) -> bool {
        let Some(frame) = lease.frame.take() else {
            return false;
        };
        lease.handed_over = true;
        let mut state = self.lock();
        state.slots[lease.slot] = Some(frame);
        state.published.push_back(lease.slot);
        self.signal.notify_all();
        true
    }

    /// Drop the oldest published pictures and keep the newest `keep`.
    ///
    /// A live capture that falls behind prefers the freshest picture over
    /// the oldest one it still holds.
    pub fn discard_stale(&self, keep: usize) -> usize {
        let mut state = self.lock();
        let mut dropped = 0;
        while state.published.len() > keep {
            let Some(slot) = state.published.pop_front() else {
                break;
            };
            state.slots[slot] = None;
            state.free.push(slot);
            dropped += 1;
        }
        if dropped > 0 {
            self.signal.notify_all();
        }
        dropped
    }

    fn lease(&self, slot: usize, frame: Option<Frame>) -> FrameLease {
        FrameLease {
            state: self.state.clone(),
            signal: self.signal.clone(),
            slot,
            frame,
            handed_over: false,
        }
    }

    fn lock(&self) -> MutexGuard<'_, RingState> {
        self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn wait<'a>(
        &self,
        state: MutexGuard<'a, RingState>,
        timeout: Duration,
    ) -> MutexGuard<'a, RingState> {
        match self.signal.wait_timeout(state, timeout) {
            Ok((guard, _)) => guard,
            Err(poisoned) => poisoned.into_inner().0,
        }
    }
}

/// A lease on one buffer of a capture ring.
///
/// The lease owns the buffer it holds. The producer fills it and publishes
/// it back into the ring; the consumer reads it and hands it back when the
/// picture is done. Either way the buffer travels by ownership, so the
/// picture is never copied between the grab and the encoder.
pub struct FrameLease {
    state: Arc<Mutex<RingState>>,
    signal: Arc<Condvar>,
    slot: usize,
    frame: Option<Frame>,
    handed_over: bool,
}

impl FrameLease {
    /// The picture the lease holds.
    pub fn frame(&self) -> Option<&Frame> {
        self.frame.as_ref()
    }

    /// The picture the lease holds, for the producer that fills it.
    pub fn frame_mut(&mut self) -> Option<&mut Frame> {
        self.frame.as_mut()
    }

    /// Put a picture into the lease, replacing the one it holds.
    pub fn set_frame(&mut self, frame: Frame) {
        self.frame = Some(frame);
    }

    /// Take the picture out of the lease, leaving the buffer empty.
    pub fn take_frame(&mut self) -> Option<Frame> {
        self.frame.take()
    }

    /// The bytes of the leased picture, handed over to another owner.
    ///
    /// The lease keeps the picture's size so that the buffer can come back
    /// into the ring in the same shape it left it.
    pub fn take_bytes(&mut self) -> Option<Vec<u8>> {
        self.frame.as_mut().map(|frame| std::mem::take(&mut frame.bgra))
    }

    /// Put bytes back into the lease as a picture of the given size.
    pub fn set_bytes(&mut self, width: u32, height: u32, pts_ms: u64, bytes: Vec<u8>) -> R<()> {
        self.frame = Some(Frame::from_bgra(width, height, pts_ms, bytes)?);
        Ok(())
    }

    /// Copy a picture's bytes into the lease's buffer.
    ///
    /// The buffer is reused when it already holds a picture of the same
    /// size, so a picture that is handed over every step does not allocate
    /// a fresh buffer every step.
    pub fn copy_from(&mut self, width: u32, height: u32, pts_ms: u64, bytes: &[u8]) {
        let mut frame = match self.frame.take() {
            Some(frame) if frame.width == width && frame.height == height => frame,
            _ => Frame::new(width, height, pts_ms),
        };
        if frame.bgra.len() != bytes.len() {
            frame = Frame::new(width, height, pts_ms);
        }
        frame.bgra.copy_from_slice(bytes);
        frame.pts_ms = pts_ms;
        self.frame = Some(frame);
    }
}

impl Drop for FrameLease {
    fn drop(&mut self) {
        if self.handed_over {
            return;
        }
        let frame = self.frame.take();
        let mut state = self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        state.slots[self.slot] = frame;
        state.free.push(self.slot);
        self.signal.notify_all();
    }
}

/// What one pipeline step produced: the automation decision, the frame
/// measurements, the located picture, and the frame prepared for the recorder
/// (present only while a recording is running).
pub struct BasicStepResult {
    pub action: AutomationEvent,
    pub analysis: FrameAnalysis,
    pub content: Option<(Rect, Rect)>,
    pub output: Option<Frame>,
}

/// The Basic mode session: the persisted settings, the automation policy and
/// controller, and the per-frame pipeline that turns captured frames into
/// recorded output frames. Pure and injectable - no FFI, no threads - so the
/// whole hands-free story is testable against synthetic frames.
pub struct BasicSession {
    settings: BasicSettings,
    policy: AutomationPolicy,
    controller: AutomationController,
    pending_settings: Option<BasicSettings>,
    live_vsr: upscale::LiveVsrUpscaler,
    prev: Option<Frame>,
    crop: Option<Rect>,
    overlay: Option<Rect>,
}

impl BasicSession {
    pub fn new(settings: &BasicSettings) -> Self {
        let policy = derive_policy(settings);
        let controller = AutomationController::new(policy);
        Self {
            settings: settings.clone(),
            policy,
            controller,
            pending_settings: None,
            live_vsr: upscale::LiveVsrUpscaler::from_runtime(None),
            prev: None,
            crop: None,
            overlay: None,
        }
    }

    pub fn settings(&self) -> &BasicSettings {
        &self.settings
    }

    pub fn policy(&self) -> AutomationPolicy {
        self.policy
    }

    pub fn phase(&self) -> CapturePhase {
        self.controller.phase()
    }

    /// The picture crop currently applied to the recorded output.
    pub fn crop(&self) -> Option<Rect> {
        self.crop
    }

    /// The overlay region reconstructed on the most recent recorded frame.
    pub fn overlay(&self) -> Option<Rect> {
        self.overlay
    }

    /// The episode title the automation last saw, for output naming.
    pub fn episode_title(&self) -> Option<&str> {
        self.controller.state().last_episode_title.as_deref()
    }

    /// Install the super-resolution model the shared live VSR hook uses.
    pub fn set_model(&mut self, model: Option<SrModel>) {
        self.live_vsr.set_model(model);
    }

    /// Apply new settings. Detection parameters (thresholds, crop, overlays,
    /// upscaling) take effect on the next frame; the frame-count thresholds
    /// belong to the controller policy and land on the next recording when
    /// the controller is idle, or immediately when it already is.
    pub fn update_settings(&mut self, settings: &BasicSettings) {
        self.settings = settings.clone();
        if self.controller.phase() == CapturePhase::Idle {
            self.policy = derive_policy(settings);
            self.controller = AutomationController::new(self.policy);
        } else {
            self.pending_settings = Some(settings.clone());
        }
    }

    /// Start recording on the user's request, bypassing the content streak.
    pub fn start_manual(&mut self) {
        self.controller.force_start();
    }

    /// Stop on the user's request; the engine finalises the current file when
    /// it observes the controller back at idle.
    pub fn stop_manual(&mut self) {
        self.controller.stop();
    }

    /// Run one captured frame through the whole pipeline.
    pub fn step(
        &mut self,
        frame: &Frame,
        audio: Option<&AudioChunk>,
        episode_title: Option<&str>,
    ) -> R<BasicStepResult> {
        self.step_owned(frame.clone(), audio, episode_title)
    }

    /// Run one captured frame through the whole pipeline, taking the picture
    /// by ownership.
    ///
    /// The session keeps the raw picture as its history and hands the
    /// recorded picture out of it, so the picture is copied once on the way
    /// to the encoder instead of twice.
    pub fn step_owned(
        &mut self,
        frame: Frame,
        audio: Option<&AudioChunk>,
        episode_title: Option<&str>,
    ) -> R<BasicStepResult> {
        // Threshold changes requested mid-recording land as soon as the
        // controller is idle again; detection parameters already applied.
        if let Some(pending) = self.pending_settings.take() {
            if self.controller.phase() == CapturePhase::Idle {
                self.policy = derive_policy(&pending);
                self.controller = AutomationController::new(self.policy);
            } else {
                self.pending_settings = Some(pending);
            }
        }

        let prev = self.prev.take();
        let analysis = analyze_frame(&frame, prev.as_ref(), audio);
        let content = match prev.as_ref() {
            Some(previous) => find_playing_content(
                &frame,
                previous,
                self.settings.motion_threshold,
                1,
                self.settings.black_luma,
                self.settings.min_area_fraction,
            ),
            None => None,
        };
        let action = self.controller.feed(&analysis, content.is_some(), episode_title);

        let frame_rect = Rect::new(0, 0, frame.width, frame.height);
        let recording = matches!(
            self.controller.phase(),
            CapturePhase::Recording | CapturePhase::InCredits
        );
        let mut output = None;
        if recording {
            let allow_auto_crop = self.settings.auto_crop
                && self.settings.capture_region.is_none()
                && !self.settings.region_mode.eq_ignore_ascii_case("ai");
            // The sticky crop only follows real picture: a black or frozen
            // frame must not drag the recording area around.
            if matches!(
                analysis.visual,
                VisualKind::ActiveVideo | VisualKind::ScrollingCredits
            ) {
                if let Some((_, refined)) = &content {
                    if allow_auto_crop {
                        if let Some(clamped) = refined.clamp_to(&frame_rect) {
                            self.crop = Some(clamped);
                        }
                    }
                }
            }
            // The recorded picture is cut out of the picture the session
            // owns, so the raw picture stays whole for the next step's
            // history and only the crop region is copied.
            let crop = self.crop.and_then(|c| c.clamp_to(&frame_rect));
            let mut out = match crop {
                Some(crop) if allow_auto_crop => frame.crop(crop)?,
                _ => frame.clone(),
            };
            if self.settings.inpaint_overlays {
                if let Some(previous) = prev.as_ref() {
                    // With auto-crop the overlay search runs inside the
                    // sticky crop; otherwise inside this frame's picture.
                    let scan = if self.settings.auto_crop {
                        crop
                    } else {
                        content
                            .as_ref()
                            .map(|(_, refined)| *refined)
                            .and_then(|r| r.clamp_to(&frame_rect))
                    };
                    if let Some(region) = scan {
                        if let Some(band) = find_overlay_region(
                            &frame,
                            previous,
                            region,
                            self.settings.motion_threshold,
                        ) {
                            let in_out = match crop {
                                Some(c) if self.settings.auto_crop => Rect::new(
                                    band.x - c.x,
                                    band.y - c.y,
                                    band.width,
                                    band.height,
                                ),
                                _ => band,
                            };
                            frame::inpaint_rect(&mut out, in_out);
                            self.overlay = Some(band);
                        }
                    }
                }
            }
            // The shared upscaling hook: both modes run frames through the
            // same plan, so a recording and a stream of one scene agree.
            // A picture that needs no upscale is the recorded picture, so
            // it is handed on as it stands instead of being copied.
            output = Some(
                match upscale::plan_dimensions(out.width, out.height, self.settings.upscale_target)? {
                    Some(_) => self
                        .live_vsr
                        .upscale_frame(&out, self.settings.upscale_target)?,
                    None => out,
                },
            );
        } else {
            self.crop = None;
            self.overlay = None;
            self.live_vsr.reset();
        }
        // The raw picture becomes the history of the next step; it travels
        // by ownership, so nothing copies it on the way.
        self.prev = Some(frame);
        Ok(BasicStepResult {
            action,
            analysis,
            content,
            output,
        })
    }
}

/// The frame-count thresholds for one session. The auto switches reshape the
/// policy: auto-start off makes the streak unreachable, auto-stop off makes
/// the silence window unreachable and lifts the duration cap. The protected
/// playback rule stays on either way - it guards what gets recorded, not
/// whether recording runs.
fn derive_policy(settings: &BasicSettings) -> AutomationPolicy {
    let mut policy = AutomationPolicy::from_basic(settings);
    if !settings.auto_start {
        policy.start_streak = u32::MAX;
    }
    if !settings.auto_stop {
        policy.stop_silent_frames = u32::MAX;
        policy.max_recording_frames = 0;
    }
    policy
}

/// Plan the output file for one recording: the capture folder, a sanitised
/// episode slug and a wall-clock stamp, with a collision suffix when the same
/// name is already taken. New recordings use MP4.
pub fn plan_output_path(
    directory: &Path,
    episode_title: Option<&str>,
    started: SystemTime,
    container: &str,
) -> PathBuf {
    let ext = crate::container_recording::RecordingContainer::parse(container)
        .unwrap_or(crate::container_recording::RecordingContainer::Mp4)
        .extension();
    let slug = sanitize_title(episode_title.unwrap_or("capture"));
    let secs = started
        .duration_since(SystemTime::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let (year, month, day, hour, minute, second) = civil_from_unix(secs);
    let stamp = format!("{year:04}-{month:02}-{day:02}_{hour:02}{minute:02}{second:02}");
    let mut path = directory.join(format!("{slug}_{stamp}.{ext}"));
    let mut suffix = 2;
    while path.exists() {
        path = directory.join(format!("{slug}_{stamp}-{suffix}.{ext}"));
        suffix += 1;
    }
    path
}

/// A file-name-safe slug of an episode title: alphanumerics kept, every run
/// of other characters collapsed to one underscore, capped and trimmed.
fn sanitize_title(title: &str) -> String {
    let mut out = String::new();
    let mut pending_sep = false;
    for ch in title.chars() {
        if ch.is_alphanumeric() {
            out.push(ch);
            pending_sep = false;
        } else if !pending_sep && !out.is_empty() {
            out.push('_');
            pending_sep = true;
        }
    }
    let capped: String = out.trim_end_matches('_').chars().take(64).collect();
    let capped = capped.trim_end_matches('_');
    if capped.is_empty() {
        "capture".to_string()
    } else {
        capped.to_string()
    }
}

/// Civil date and time from unix seconds, so output names stay readable
/// without pulling in a date crate.
fn civil_from_unix(secs: i64) -> (i64, u32, u32, u32, u32, u32) {
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = if month <= 2 { year + 1 } else { year };
    (
        year,
        month,
        day,
        (rem / 3600) as u32,
        ((rem % 3600) / 60) as u32,
        (rem % 60) as u32,
    )
}

/// Resize one frame to exact encoder geometry through the shared bicubic
/// path. The encoder pins one geometry per recording; a crop refinement that
/// lands on different extents is fitted rather than rejected.
pub fn fit_to_encoder(frame: &Frame, width: u32, height: u32) -> R<Frame> {
    if frame.width == width && frame.height == height {
        return Ok(frame.clone());
    }
    if width == 0 || height == 0 {
        return Err("The encoder geometry is empty".into());
    }
    let rgb = upscale::bgra_to_rgb24(frame);
    let src = upscale::rgb24_to_chw(&rgb, frame.width as usize, frame.height as usize);
    let dst = crate::sr_engine::bicubic_resize_chw(
        &src,
        3,
        frame.height as usize,
        frame.width as usize,
        height as usize,
        width as usize,
    );
    let out_rgb = upscale::chw_to_rgb24(&dst, width as usize, height as usize);
    Frame::from_bgra(width, height, frame.pts_ms, upscale::rgb24_to_bgra(&out_rgb))
}

/// The super-resolution model the engine uses when one is installed: the same
/// weights path the restoration node resolves, falling back to the copy
/// bundled beside the executable. None when no model is present, which simply
/// selects the bicubic upscaling route.
pub fn load_sr_model() -> Option<SrModel> {
    let mut extra = crate::overrides::ExtraSettings::default();
    if std::env::var_os("DISC_LIBRARY_DATA").is_none() {
        if let Ok(text) = fs::read_to_string(crate::overrides::default_data_dir().join("settings"))
        {
            extra.load_from_lines(text.lines().skip(16));
        }
    }
    let resolved = crate::overrides::resolve_node_weights(&extra);
    let bundled = env::current_exe().ok()?.with_file_name("general.safetensors");
    let path = if matches!(resolved.source, crate::overrides::OverrideSource::Default)
        && bundled.is_file()
    {
        bundled
    } else {
        PathBuf::from(resolved.value)
    };
    SrModel::load(&path).ok()
}

/// Whether this platform can run a Basic mode recording at all. The engine
/// entry point uses this to report an honest capability instead of failing
/// mid-session.
pub fn recording_supported() -> bool {
    if cfg!(windows) {
        true
    } else {
        !disc_os_ffi::capture_devices::enumerate_monitors().is_empty()
    }
}

/// A running Basic mode recording.
#[derive(Debug)]
pub struct BasicHandle {
    stop: Arc<AtomicBool>,
    started: Instant,
    frames: Arc<AtomicU64>,
    pause: Arc<Mutex<PauseController>>,
    worker: Option<JoinHandle<R<BasicSummary>>>,
}

impl BasicHandle {
    pub fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }

    pub fn frames(&self) -> u64 {
        self.frames.load(Ordering::Relaxed)
    }

    pub fn finished(&self) -> bool {
        self.worker.as_ref().is_none_or(JoinHandle::is_finished)
    }

    /// The pause controller shared with the recording loop.
    pub fn pause_controller(&self) -> Arc<Mutex<PauseController>> {
        self.pause.clone()
    }

    /// The current pause state and timing.
    pub fn pause_status(&self) -> R<PauseStatus> {
        self.pause
            .lock()
            .map_err(|_| "The recording pause lock failed".to_string())
            .map(|controller| controller.status())
    }

    pub fn stop(mut self) -> R<BasicSummary> {
        self.stop.store(true, Ordering::SeqCst);
        match self.worker.take() {
            Some(j) => j.join().map_err(|_| "Basic capture worker panicked".to_string())?,
            None => Err("Basic capture already stopped".into()),
        }
    }
}

/// What a finished Basic mode recording produced.
#[derive(Debug)]
pub struct BasicSummary {
    pub output: PathBuf,
    pub frames: u64,
    pub duration_ms: u64,
    pub backend: String,
    pub last_stop_reason: Option<StopReason>,
}

#[cfg(windows)]
#[allow(dead_code)]
enum BasicWriterBackend {
    Mf(disc_os_ffi::capture_win::Mp4SinkWriter, crate::recording_recovery_prompt::Recording),
    Container(crate::container_recording::ContainerMediaSink),
}

#[cfg(windows)]
struct BasicRecorder {
    writer: BasicWriterBackend,
    output: PathBuf,
    width: usize,
    height: usize,
    frame_dur_hns: i64,
    /// The frame rate the constant frame rate timeline is computed from.
    fps: u32,
    /// Whether the recording holds a constant frame rate timeline; a false
    /// value timestamps each picture as it arrives instead.
    cfr: bool,
    v_idx: u64,
    audio_samples_written: u64,
    last_v_ts: i64,
    nv12: Vec<u8>,
    /// RAII guard for the chapter markers dropped on this recording. The Media
    /// Foundation writer carries no marker session of its own, so dropping
    /// `BasicRecorder` on any write/finalize error stops and clears global
    /// `CURRENT`; the product container writer owns and drops its own session.
    markers: Option<crate::live_chapter_markers::LiveSessionGuard>,
}

/// How many times the capture device is opened again before the recording
/// gives up on it. A device that stays lost across every attempt is gone.
const DEVICE_LOST_ATTEMPTS: u32 = 5;

/// How long the recording waits between two attempts to open a lost device.
const DEVICE_LOST_BACKOFF: Duration = Duration::from_millis(250);

/// What a failed grab means for the recording.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceLostAction {
    /// Open the device again and try the grab once more.
    Reopen,
    /// The device is gone: the recording ends with the reason.
    GiveUp,
}

/// The decision a failed grab makes.
///
/// A device that fails once may have been busy, and one that fails while
/// the desktop reports no monitor at all is gone. A device that keeps
/// failing across every attempt is gone as well, so the recording ends with
/// the reason instead of grabbing into nothing.
pub fn device_lost_action(consecutive_failures: u32) -> DeviceLostAction {
    if consecutive_failures > DEVICE_LOST_ATTEMPTS {
        DeviceLostAction::GiveUp
    } else {
        DeviceLostAction::Reopen
    }
}

/// Sets the stop flag of a recording when the worker ends and joins the
/// grab thread, so the grab leaves with the worker instead of grabbing into
/// a recording that is already gone.
#[cfg(windows)]
struct StopOnDrop {
    flag: Arc<AtomicBool>,
    grabber: Option<std::thread::JoinHandle<()>>,
}

#[cfg(windows)]
impl Drop for StopOnDrop {
    fn drop(&mut self) {
        self.flag.store(true, Ordering::SeqCst);
        if let Some(grabber) = self.grabber.take() {
            // The grab waits at most one ring wait before it notices the
            // flag, so the join ends quickly.
            let _ = grabber.join();
        }
    }
}

/// The capture device the Basic mode grabs from: the part of the desktop
/// the recording follows, framed by `capture.source`, `capture.region`,
/// `capture.region_mode`, `capture.dpi_framing`, `capture.window_method`,
/// and `capture.capture_cursor`.
#[cfg(windows)]
struct CaptureDevice {
    settings: BasicSettings,
    dpi_aware: bool,
    region: CaptureRect,
    options: disc_os_ffi::capture_devices::WindowCaptureOptions,
    window_id: Option<u64>,
}

#[cfg(windows)]
impl CaptureDevice {
    /// Open the device: enumerate the desktop and resolve the saved source,
    /// region, region mode, DPI framing, capture method, and cursor switch.
    fn open(settings: &BasicSettings, dpi_aware: bool) -> R<Self> {
        use disc_os_ffi::capture_devices as cd;
        let options = cd::WindowCaptureOptions {
            method: cd::WindowCaptureMethod::parse(&settings.window_method).unwrap_or_default(),
            capture_cursor: settings.capture_cursor,
        };
        let monitors = cd::enumerate_monitors();
        let windows = if matches!(settings.focus, MonitorFocus::Window(_)) {
            cd::enumerate_windows()
        } else {
            Vec::new()
        };
        let planned = plan_basic_recording_with_probe(
            settings,
            &monitors,
            &windows,
            dpi_aware,
            cd::capture_region_bgra,
        )?;
        let allow_partial_clip = matches!(settings.focus, MonitorFocus::Window(_));
        let (gw, gh, _) = cd::capture_region_bgra(planned.grab)?;
        disc_os_ffi::capture_devices::validate_framebuffer_coverage(
            planned.grab,
            gw,
            gh,
            allow_partial_clip,
        )?;
        let window_id = match settings.focus {
            MonitorFocus::Window(id) => Some(id),
            _ => None,
        };
        Ok(Self {
            settings: settings.clone(),
            dpi_aware,
            region: planned.grab,
            options,
            window_id,
        })
    }

    /// Open the device again after it was lost.
    fn reopen(&mut self) -> R<bool> {
        use disc_os_ffi::capture_devices as cd;
        let monitors = cd::enumerate_monitors();
        if monitors.is_empty() {
            return Ok(false);
        }
        let windows = if matches!(self.settings.focus, MonitorFocus::Window(_)) {
            cd::enumerate_windows()
        } else {
            Vec::new()
        };
        let planned = plan_basic_recording_with_probe(
            &self.settings,
            &monitors,
            &windows,
            self.dpi_aware,
            cd::capture_region_bgra,
        )?;
        let allow_partial_clip = matches!(self.settings.focus, MonitorFocus::Window(_));
        let (gw, gh, _) = cd::capture_region_bgra(planned.grab)?;
        disc_os_ffi::capture_devices::validate_framebuffer_coverage(
            planned.grab,
            gw,
            gh,
            allow_partial_clip,
        )?;
        self.region = planned.grab;
        Ok(true)
    }

    /// Grab the part of the desktop or window the device follows, honoring
    /// the configured capture method and cursor capture option.
    fn grab(&self) -> R<(usize, usize, Vec<u8>)> {
        use disc_os_ffi::capture_devices as cd;
        if let Some(win_id) = self.window_id {
            if self.settings.capture_region.is_none() {
                let frame = cd::capture_window_bgra_with_options(
                    win_id,
                    Some(self.region),
                    self.options,
                )?;
                return Ok((frame.width, frame.height, frame.bgra));
            }
        }
        let frame = cd::capture_region_bgra_with_options(self.region, self.options)?;
        Ok((frame.width, frame.height, frame.bgra))
    }
}

/// Start a Basic mode recording session. The settings are validated first,
/// the focused capture area resolved with saved source/region/region_mode/DPI
/// framing, and its physical size computed once; from then on the worker thread
/// owns the whole loop.
#[cfg(windows)]
pub fn start_basic_capture(settings: &EngineSettings, out_dir: PathBuf) -> R<BasicHandle> {
    start_basic_capture_with_pause(settings, out_dir, None)
}

#[cfg(windows)]
pub fn start_basic_capture_with_pause(
    settings: &EngineSettings,
    out_dir: PathBuf,
    pause: Option<Arc<Mutex<PauseController>>>,
) -> R<BasicHandle> {
    settings.validate()?;
    let container = crate::container_recording::RecordingContainer::parse(&settings.basic.container)
        .unwrap_or(crate::container_recording::RecordingContainer::Mp4);
    let effective_codec = settings.basic.effective_video_codec(container);
    crate::container_recording::RecordingVideoCodec::parse_for_container(
        &effective_codec,
        container,
    )?
    .validate_for_container(container)?;
    use disc_os_ffi::capture_devices as cd;
    // Per-monitor DPI awareness turns the enumerated monitor bounds into
    // physical pixels, which is what removes the black box a scaled desktop
    // would letterbox the capture with. On systems without either awareness
    // API the scale conversion in resolve_basic_capture_rect compensates.
    let dpi_aware = cd::set_dpi_awareness();
    let monitors = cd::enumerate_monitors();
    let windows = if matches!(settings.basic.focus, MonitorFocus::Window(_)) {
        cd::enumerate_windows()
    } else {
        Vec::new()
    };
    let planned = plan_basic_recording_with_probe(
        &settings.basic,
        &monitors,
        &windows,
        dpi_aware,
        cd::capture_region_bgra,
    )?;
    let allow_partial_clip = matches!(settings.basic.focus, MonitorFocus::Window(_));
    let (gw, gh, _) = cd::capture_region_bgra(planned.grab)?;
    disc_os_ffi::capture_devices::validate_framebuffer_coverage(
        planned.grab,
        gw,
        gh,
        allow_partial_clip,
    )?;
    let (w, h) = (planned.output_width, planned.output_height);
    if w < 16 || h < 16 {
        return Err(format!(
            "The focused capture area is {w}x{h}, too small to record"
        ));
    }
    // The frame rate is a runtime value: any positive rate works and the
    // machine and the encoder bound it, never a product ceiling. The settings
    // are validated above, so it is never zero.
    let fps = settings.basic.fps;
    let keep_awake = settings.basic.keep_screen_awake;
    let encoder = settings.studio.encoder;
    let stop = Arc::new(AtomicBool::new(false));
    let frames = Arc::new(AtomicU64::new(0));
    let pause = pause.unwrap_or_else(|| Arc::new(Mutex::new(PauseController::new())));
    let stop_c = stop.clone();
    let frames_c = frames.clone();
    let pause_c = pause.clone();
    // The worker thread owns its settings: a borrowed reference would not be
    // 'static, and the caller may drop the settings as soon as this returns.
    let settings = settings.clone();

    let inner = std::thread::spawn(move || -> R<BasicSummary> {
        use disc_os_ffi::capture_win as win;
        let _mf = win::MfSession::start()?;
        if keep_awake {
            cd::set_keep_awake(true);
        }
        let wasapi = win::WasapiLoopback::open();
        let mut session = BasicSession::new(&settings.basic);
        session.set_model(load_sr_model());
        if !settings.basic.auto_start {
            session.start_manual();
        }
        let mut recorder: Option<BasicRecorder> = None;
        let mut last_output: Option<PathBuf> = None;
        let mut last_backend: Option<String> = None;
        let mut last_stop_reason = None;
        let session_started = Arc::new(Instant::now());
        let frame_interval = Duration::from_nanos(1_000_000_000 / fps as u64);
        let budget_ms = 1000.0 / f64::from(fps);
        let mut perf = crate::capture_performance::PerformanceSession::start(budget_ms);

        // The grab runs on its own thread and hands its pictures to the
        // worker through the ring. The grab and the analysis of the picture
        // before it then overlap instead of following one another, and the
        // ring bounds how far the grab may run ahead of the worker.
        let ring = Arc::new(FrameRing::new(CAPTURE_RING_SLOTS));
        let (fault_tx, fault_rx) = std::sync::mpsc::channel::<String>();
        let grab_stop = stop_c.clone();
        let grab_clock = session_started.clone();
        let grab_settings = settings.basic.clone();
        let grab_ring = ring.clone();
        let grabber = std::thread::spawn(move || {
            // Every fault the grab meets travels to the worker as the
            // reason the recording ends, so nothing fails silently.
            let mut device = match CaptureDevice::open(&grab_settings, dpi_aware) {
                Ok(device) => device,
                Err(fault) => {
                    let _ = fault_tx.send(fault);
                    return;
                }
            };
            let mut lost = 0u32;
            loop {
                if grab_stop.load(Ordering::Relaxed) {
                    return;
                }
                let tick = Instant::now();
                let (cw, ch, bgra) = match device.grab() {
                    Ok(grabbed) => {
                        lost = 0;
                        grabbed
                    }
                    Err(fault) => {
                        // The device was lost: open it again and try once
                        // more. A device that stays lost across every
                        // attempt is gone and ends the recording.
                        lost += 1;
                        if device_lost_action(lost) == DeviceLostAction::GiveUp {
                            let _ = fault_tx.send(fault);
                            return;
                        }
                        match device.reopen() {
                            Ok(true) => {}
                            Ok(false) => {
                                let _ = fault_tx.send(fault);
                                return;
                            }
                            Err(reason) => {
                                let _ = fault_tx.send(reason);
                                return;
                            }
                        }
                        std::thread::sleep(DEVICE_LOST_BACKOFF);
                        continue;
                    }
                };
                let pts_ms = grab_clock.elapsed().as_millis() as u64;
                let frame = match Frame::from_bgra(cw as u32, ch as u32, pts_ms, bgra) {
                    Ok(frame) => frame,
                    Err(fault) => {
                        let _ = fault_tx.send(fault);
                        return;
                    }
                };
                // The picture joins the ring by ownership: the buffer the
                // grab filled is the buffer the analysis reads.
                let mut lease = match grab_ring.lease_free(RING_WAIT) {
                    Some(lease) => lease,
                    None => continue,
                };
                lease.set_frame(frame);
                grab_ring.publish(lease);
                // The grab paces itself to the frame rate of the recording.
                let spent = tick.elapsed();
                if spent < frame_interval {
                    std::thread::sleep(frame_interval - spent);
                }
            }
        });
        // The recording ends when the worker ends: the guard sets the stop
        // flag and joins the grab, so the grab leaves with the worker
        // instead of grabbing into a recording that is already gone.
        let stop_guard = StopOnDrop {
            flag: stop_c.clone(),
            grabber: Some(grabber),
        };

        while !stop_c.load(Ordering::Relaxed) {
            // A worker that falls behind prefers the freshest picture: the
            // pictures that wait longer than the newest one are dropped and
            // their buffers go back to the grab.
            let dropped = ring.discard_stale(1) as u64;
            let mut underruns = 0u64;
            // The picture comes from the ring by lease. It travels from the
            // grab to the analysis without a copy.
            let mut lease = match ring.lease_ready(RING_WAIT) {
                Some(lease) => lease,
                None => {
                    // No picture in time: the grab may have lost the device.
                    if let Ok(fault) = fault_rx.try_recv() {
                        return Err(fault);
                    }
                    continue;
                }
            };
            let frame = match lease.take_frame() {
                Some(frame) => frame,
                None => continue,
            };

            let mut pcm = match wasapi.as_ref() {
                Some(wa) => wa.read_stereo_48k_pcm(crate::capture::resample_stereo_i16),
                None => Vec::new(),
            };
            let audio = if pcm.is_empty() {
                None
            } else {
                Some(AudioChunk {
                    sample_rate: 48_000,
                    channels: 2,
                    samples: pcm
                        .chunks_exact(2)
                        .map(|c| i16::from_le_bytes([c[0], c[1]]))
                        .collect(),
                })
            };
            // The render segment is the worker's picture analysis and fit:
            // the grab already happened on its own thread and the encoder
            // and write follow in the fused push below.
            let render_started = Instant::now();
            let result = session.step_owned(frame, audio.as_ref(), None)?;
            let render_ms = render_started.elapsed().as_secs_f64() * 1000.0;

            let mut open_new = false;
            match result.action {
                AutomationEvent::Start => open_new = true,
                AutomationEvent::EpisodeChanged(_) => {
                    keep_last_output(&mut last_output, recorder.take())?;
                    open_new = true;
                }
                AutomationEvent::Stop(reason) => {
                    last_stop_reason = Some(reason);
                    keep_last_output(&mut last_output, recorder.take())?;
                }
                AutomationEvent::ProtectedPlaybackBlocked => {
                    keep_last_output(&mut last_output, recorder.take())?;
                }
                _ => {}
            }
            if open_new || (recorder.is_none() && result.output.is_some()) {
                // The encoder geometry follows the first recorded frame, so
                // the crop and any upscale planned for it are what gets
                // encoded; later frames are fitted to it.
                let geometry = result
                    .output
                    .as_ref()
                    .map(|f| (f.width as usize, f.height as usize))
                    .unwrap_or((w as usize, h as usize));
                // The encoder is configured from the resolved runtime
                // settings, at the geometry the first recorded frame carried.
                let video = settings::video_settings(
                    &settings,
                    EngineMode::Standard,
                    geometry.0 as u32,
                    geometry.1 as u32,
                    EncodePixelFormat::Nv12,
                );
                let audio = settings::audio_tracks(&settings, EngineMode::Standard);
                let cfr = !settings.basic.timing.trim().eq_ignore_ascii_case("vfr");
                let opened = open_basic_recorder(
                    &out_dir,
                    session.episode_title(),
                    &video,
                    &audio,
                    cfr,
                    encoder,
                    &settings.basic.container,
                    &pause_c,
                )?;
                if let BasicWriterBackend::Container(ref sink) = opened.writer {
                    last_backend = Some(format!(
                        "Monitor region capture (GDI) + WASAPI loopback + {}",
                        sink.video_encoder_label()
                    ));
                }
                recorder = Some(opened);
            }

            let (paused, resume_key, recorded_hns) = {
                let mut controller = pause_c
                    .lock()
                    .map_err(|_| "The recording pause lock failed".to_string())?;
                let paused = controller.is_paused();
                let resume_key = if paused { false } else { controller.take_resume_keyframe() };
                (
                    paused,
                    resume_key,
                    (controller.recorded_duration().as_nanos() / 100) as i64,
                )
            };
            if let (Some(rec), Some(out)) = (recorder.as_mut(), result.output.as_ref()) {
                if !paused {
                    if resume_key {
                        if let BasicWriterBackend::Container(sink) = &mut rec.writer {
                            sink.request_keyframe();
                        }
                    }
                    let timing = write_basic_video(rec, out, recorded_hns)?;
                    let now_hns = recorded_hns;
                    let frame_dur_hns = 10_000_000 / fps as i64;
                    let target_samples =
                        ((now_hns.max(0) as u64 + frame_dur_hns as u64) * 48000) / 10_000_000;
                    if pcm.is_empty() && rec.audio_samples_written < target_samples {
                        let missing =
                            (target_samples - rec.audio_samples_written).min(24_000) as usize;
                        if missing > 0 {
                            pcm = vec![0u8; missing * 4];
                            underruns = 1;
                        }
                    }
                    if !pcm.is_empty() {
                        let sample_frames = (pcm.len() / 4) as u64;
                        match &mut rec.writer {
                            BasicWriterBackend::Mf(mf, _) => {
                                let a_ts = (rec.audio_samples_written * 10_000_000 / 48000) as i64;
                                let a_dur = (sample_frames * 10_000_000 / 48000) as i64;
                                mf.write_audio(&pcm, a_ts, a_dur)?;
                            }
                            BasicWriterBackend::Container(sink) => {
                                sink.push_audio_i16_le(&pcm)?;
                            }
                        }
                        rec.audio_samples_written += sample_frames;
                    }
                    frames_c.store(rec.v_idx, Ordering::Relaxed);
                    if let Some(session) = perf.as_mut() {
                        session.frame(crate::capture_performance::FrameMetrics {
                            render_ms: Some(render_ms + timing.render_ms.unwrap_or_default()),
                            dropped_frames: dropped,
                            audio_underruns: underruns,
                            ..timing
                        });
                    }
                }
            }

        }

        // The recording ends: the guard stops the grab and joins it, so no
        // grab is left behind writing into a ring nobody reads.
        drop(stop_guard);

        keep_last_output(&mut last_output, recorder.take())?;
        // Close the performance record: the diagnostic summary rides next
        // to the media when the operator asked for one, and a monitoring
        // error never reaches back into the recording.
        if let Some(session) = perf.as_mut() {
            let _summary = session.finish(last_output.as_deref());
        }
        if keep_awake {
            cd::set_keep_awake(false);
        }
        let duration_ms = pause_c
            .lock()
            .map(|controller| controller.recorded_duration().as_millis() as u64)
            .unwrap_or_else(|_| session_started.elapsed().as_millis() as u64);
        Ok(BasicSummary {
            output: last_output.unwrap_or_else(|| out_dir.clone()),
            frames: frames_c.load(Ordering::Relaxed),
            duration_ms,
            backend: last_backend.unwrap_or_else(|| {
                "Monitor region capture (GDI) + WASAPI loopback + H.264/AAC".into()
            }),
            last_stop_reason,
        })
    });

    Ok(BasicHandle {
        stop,
        started: Instant::now(),
        frames,
        pause,
        worker: Some(inner),
    })
}

/// Open one MP4 sink writer for a recording that is starting. The geometry
/// comes from the first frame the session prepared, so the crop and the
/// planned upscale are what the encoder is told about.
#[cfg(windows)]
fn open_basic_recorder(
    out_dir: &Path,
    episode_title: Option<&str>,
    video: &VideoEncodeSettings,
    audio: &[AudioTrackSettings],
    cfr: bool,
    encoder: EncoderPreference,
    container: &str,
    pause: &Arc<Mutex<PauseController>>,
) -> R<BasicRecorder> {
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("Cannot create the capture folder {}: {e}", out_dir.display()))?;
    let parsed_container = crate::container_recording::RecordingContainer::parse(container)
        .unwrap_or(crate::container_recording::RecordingContainer::Mp4);
    let out = plan_output_path(out_dir, episode_title, SystemTime::now(), parsed_container.key());
    let width = video.width as usize;
    let height = video.height as usize;
    let registry = crate::engine_cli::runtime_settings().ok();
    let live_settings = live_chapter_markers::LiveSettings::from_registry(
        registry.as_ref().unwrap_or(&crate::settings_registry::SettingsRegistry::default()),
    );
    let a_fmt = audio.first().map(|a| (a.sample_rate, a.channels as usize));
    let opts = build_basic_container_options(
        parsed_container,
        width,
        height,
        video.fps,
        (video.bitrate_bps / 1_000).max(64) as u32,
        a_fmt,
        cfr,
        encoder,
        video.codec.as_str(),
        video.rate_control.as_str(),
        video.keyframe_interval_frames,
        registry.as_ref(),
    )?;
    let mut sink = crate::recording_recovery_prompt::open_container(&out, opts)?;
    let markers = live_chapter_markers::LiveMarkerSession::start(
        out.clone(),
        live_settings,
    )?;
    live_chapter_markers::attach_pause_controller(&markers, pause);
    sink.attach_markers(markers)?;
    let (writer, markers) = (BasicWriterBackend::Container(sink), None);
    Ok(BasicRecorder {
        writer,
        output: out,
        width,
        height,
        frame_dur_hns: video.frame_duration_hns(),
        fps: video.fps,
        cfr,
        v_idx: 0,
        audio_samples_written: 0,
        last_v_ts: -1,
        nv12: vec![0u8; width * height * 3 / 2],
        markers,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_basic_container_options(
    container: crate::container_recording::RecordingContainer,
    width: usize,
    height: usize,
    fps: u32,
    video_bitrate_kbps: u32,
    audio_format: Option<(u32, usize)>,
    cfr: bool,
    encoder: EncoderPreference,
    video_codec: &str,
    rate_control: &str,
    keyframe_interval_frames: u32,
    registry: Option<&crate::settings_registry::SettingsRegistry>,
) -> R<crate::container_recording::ContainerEncodeOptions> {
    let mut opts = crate::container_recording::ContainerEncodeOptions::basic_default(
        container,
        width,
        height,
        (fps.max(1), 1),
        video_bitrate_kbps.max(64),
        audio_format,
    );
    if let Some(reg) = registry {
        opts.apply_registry(reg)?;
    }
    opts.container = container;
    opts.cfr = cfr;
    let mapped_encoder = map_container_encoder_preference(encoder);
    if mapped_encoder != crate::container_recording::ContainerEncoderPreference::Auto {
        opts.encoder_preference = mapped_encoder;
    }
    opts.video_codec =
        crate::container_recording::RecordingVideoCodec::parse_for_container(video_codec, container)?;
    opts.rate_control = rate_control.to_owned();
    if keyframe_interval_frames > 0 {
        opts.keyframe_interval_frames = keyframe_interval_frames;
    }
    Ok(opts)
}

fn map_container_encoder_preference(
    preference: EncoderPreference,
) -> crate::container_recording::ContainerEncoderPreference {
    match preference {
        EncoderPreference::Auto => crate::container_recording::ContainerEncoderPreference::Auto,
        EncoderPreference::Software => {
            crate::container_recording::ContainerEncoderPreference::Software
        }
        EncoderPreference::Hardware => {
            crate::container_recording::ContainerEncoderPreference::Hardware
        }
    }
}

/// Finalise a recording, keeping the last finished file: an idle recorder
/// must not clobber the file a previous recording produced.
#[cfg(windows)]
fn keep_last_output(last: &mut Option<PathBuf>, recorder: Option<BasicRecorder>) -> R<()> {
    if let Some(out) = finish_basic_recorder(recorder)? {
        *last = Some(out);
    }
    Ok(())
}

/// Finalise one recording and tag its audio track, returning the file.
#[cfg(windows)]
fn finish_basic_recorder(recorder: Option<BasicRecorder>) -> R<Option<PathBuf>> {
    match recorder {
        Some(rec) => {
            let BasicRecorder {
                writer,
                output,
                markers,
                ..
            } = rec;
            match writer {
                BasicWriterBackend::Mf(mf, mut journal) => {
                    // If `mf.finalize()` fails, `markers` (`LiveSessionGuard`)
                    // drops automatically, marking the session stopped and
                    // clearing global `CURRENT`.
                    mf.finalize()?;
                    tag_captured_mp4(&output);
                    journal.finish();
                    if let Some(guard) = markers {
                        guard.finalize(&output)?;
                    }
                }
                BasicWriterBackend::Container(sink) => {
                    sink.finish()?;
                }
            }
            Ok(Some(output))
        }
        None => Ok(None),
    }
}

#[cfg(windows)]
fn tag_captured_mp4(path: &Path) {
    let _ = crate::mp4_mux::tag_mp4_audio_tracks(
        path,
        &[crate::mp4_mux::AudioTrackTag {
            language_iso639_2: "eng".into(),
            is_default: true,
            alternate_group: 1,
        }],
    );
}

/// Convert one prepared frame to NV12 and write it, fitting it to the pinned
/// encoder geometry when the crop moved. A constant frame rate recording
/// stamps it from its index and the frame rate; a variable frame rate
/// recording stamps it from the wall clock.
#[cfg(windows)]
fn write_basic_video(rec: &mut BasicRecorder, frame: &Frame, now_hns: i64) -> R<crate::capture_performance::FrameMetrics> {
    let fit = Instant::now();
    let fitted_opt = if frame.width == rec.width as u32 && frame.height == rec.height as u32 {
        None
    } else {
        Some(fit_to_encoder(frame, rec.width as u32, rec.height as u32)?)
    };
    let active_frame = fitted_opt.as_ref().unwrap_or(frame);
    let render_ms = fit.elapsed().as_secs_f64() * 1000.0;
    let started = Instant::now();
    let timing = match &mut rec.writer {
        BasicWriterBackend::Mf(mf, _) => {
            crate::capture::bgra_to_nv12(&active_frame.bgra, rec.width, rec.height, &mut rec.nv12);
            let (v_ts, v_dur) = if rec.cfr {
                (
                    cfr_frame_timestamp_hns(rec.v_idx, rec.fps),
                    cfr_frame_duration_hns(rec.v_idx, rec.fps),
                )
            } else {
                let ts = if rec.v_idx == 0 {
                    0
                } else {
                    now_hns.max(rec.last_v_ts + 1)
                };
                rec.last_v_ts = ts;
                (ts, rec.frame_dur_hns)
            };
            let writing = Instant::now();
            mf.write_video(&rec.nv12, v_ts, v_dur)?;
            crate::capture_performance::FrameMetrics::video(render_ms, started, Duration::ZERO, writing.elapsed())
        }
        BasicWriterBackend::Container(sink) => {
            let before = sink.video_write_time();
            sink.push_bgra(&active_frame.bgra)?;
            crate::capture_performance::FrameMetrics::video(render_ms, started, before, sink.video_write_time())
        }
    };
    rec.v_idx += 1;
    Ok(timing)
}

/// On Linux / X11, Basic capture grabs the focused display region directly via
/// `disc_os_ffi::capture_devices` and encodes into the selected container
/// (`mp4`, `hybrid_mp4`, `fmp4`, `mkv`, `mov`, `ts`, or `flv`).
#[cfg(not(windows))]
pub fn start_basic_capture(settings: &EngineSettings, out_dir: PathBuf) -> R<BasicHandle> {
    start_basic_capture_with_pause(settings, out_dir, None)
}

#[cfg(not(windows))]
pub fn start_basic_capture_with_pause(
    settings: &EngineSettings,
    out_dir: PathBuf,
    pause: Option<Arc<Mutex<PauseController>>>,
) -> R<BasicHandle> {
    settings.validate()?;
    let container = crate::container_recording::RecordingContainer::parse(&settings.basic.container)
        .unwrap_or(crate::container_recording::RecordingContainer::Mp4);
    let effective_codec = settings.basic.effective_video_codec(container);
    crate::container_recording::RecordingVideoCodec::parse_for_container(
        &effective_codec,
        container,
    )?
    .validate_for_container(container)?;
    use disc_os_ffi::capture_devices as cd;
    #[cfg(target_os = "linux")]
    let linux_options = cd::WindowCaptureOptions {
        method: cd::WindowCaptureMethod::parse(&settings.basic.window_method).unwrap_or_default(),
        capture_cursor: settings.basic.capture_cursor,
    };
    #[cfg(target_os = "linux")]
    let mut x11_session = cd::LinuxDisplaySession::open_with_options(linux_options)?;
    let mut monitors = cd::enumerate_monitors();
    #[cfg(target_os = "linux")]
    if monitors.is_empty() {
        monitors.push(cd::MonitorInfo {
            id: "monitor:linux-screen-0".to_string(),
            index: 0,
            name: format!(
                "{} display ({}x{})",
                x11_session.backend_label(),
                x11_session.bounds().width,
                x11_session.bounds().height
            ),
            bounds: x11_session.bounds(),
            primary: true,
            scale_percent: 100,
            dpi_x1000: 96_000,
        });
    }
    if monitors.is_empty() {
        return Err(
            "No X11 display is available for Basic screen capture on Linux (set DISPLAY or run under Xvfb)"
                .into(),
        );
    }
    let windows = if matches!(settings.basic.focus, MonitorFocus::Window(_)) {
        cd::enumerate_windows()
    } else {
        Vec::new()
    };
    #[cfg(target_os = "linux")]
    let planned = plan_basic_recording_with_probe(
        &settings.basic,
        &monitors,
        &windows,
        true,
        |r| x11_session.capture_region_bgra(r),
    )?;
    #[cfg(not(target_os = "linux"))]
    let planned = plan_basic_recording_with_probe(
        &settings.basic,
        &monitors,
        &windows,
        cd::set_dpi_awareness(),
        cd::capture_region_bgra,
    )?;
    let region = planned.grab;
    let allow_partial_clip = matches!(settings.basic.focus, MonitorFocus::Window(_));
    #[cfg(target_os = "linux")]
    let target_window_id = match settings.basic.focus {
        MonitorFocus::Window(id) => Some(id),
        _ => None,
    };
    #[cfg(target_os = "linux")]
    let (gw, gh, _) = if let Some(win_id) = target_window_id {
        match x11_session.capture_window_bgra(win_id, Some(region)) {
            Ok(frame) => (frame.width, frame.height, frame.bgra),
            Err(_) => x11_session.capture_region_bgra(region)?,
        }
    } else {
        x11_session.capture_region_bgra(region)?
    };
    #[cfg(not(target_os = "linux"))]
    let (gw, gh, _) = cd::capture_region_bgra(region)?;
    disc_os_ffi::capture_devices::validate_framebuffer_coverage(region, gw, gh, allow_partial_clip)?;
    if region.width < 16 || region.height < 16 {
        return Err(format!(
            "The focused capture area is {}x{}, too small to record",
            region.width, region.height
        ));
    }
    std::fs::create_dir_all(&out_dir)
        .map_err(|e| format!("Cannot create the capture folder {}: {e}", out_dir.display()))?;

    let container = crate::container_recording::RecordingContainer::parse(&settings.basic.container)
        .unwrap_or(crate::container_recording::RecordingContainer::Mp4);
    let fps = settings.basic.fps.max(1);
    let cfr = !settings.basic.timing.trim().eq_ignore_ascii_case("vfr");
    let stop = Arc::new(AtomicBool::new(false));
    let frames = Arc::new(AtomicU64::new(0));
    let pause = pause.unwrap_or_else(|| Arc::new(Mutex::new(PauseController::new())));
    let stop_c = stop.clone();
    let frames_c = frames.clone();
    let pause_finish = pause.clone();
    let pause_c = pause.clone();
    let settings = settings.clone();

    struct ActiveBasicSink {
        sink: crate::container_recording::ContainerMediaSink,
        path: PathBuf,
        target_w: usize,
        target_h: usize,
        fps_num: u128,
        fps_den: u128,
        active_base: Duration,
        sink_frames: u64,
        audio_samples_written: u64,
        vfr_pending: Option<(Vec<u8>, u64, f64, u64)>,
    }

    // Count final padding separately from actual captured pictures.
    let finish_active_sink = move |mut active: ActiveBasicSink,
                                   cfr: bool,
                                   recorded_frames: &mut u64,
                                   frames_c: &AtomicU64,
                                   perf: &mut Option<crate::capture_performance::PerformanceSession>|
          -> R<Option<PathBuf>> {
        let recorded_now = pause_finish
            .lock()
            .map(|controller| controller.recorded_duration())
            .unwrap_or_default();
        let elapsed = recorded_now.saturating_sub(active.active_base);
        let mut dropped = 0u64;
        if cfr {
            if active.sink_frames > 0 {
                let denom = 1_000_000_000 * active.fps_den;
                let final_target = ((elapsed.as_nanos() * active.fps_num + denom / 2)
                    / denom)
                    .max(1) as u64;
                while active.sink_frames < final_target {
                    active.sink.push_duplicate_frame()?;
                    active.sink_frames += 1;
                    *recorded_frames += 1;
                    frames_c.store(*recorded_frames, Ordering::Relaxed);
                    dropped += 1;
                }
                active.sink.finish()?;
                if let Some(session) = perf { session.tail(dropped, 0); }
                return Ok(Some(active.path));
            }
        } else if let Some((last_bgra, last_pts_us, render_ms, underruns)) = active.vfr_pending.take() {
            let min_frame_us = ((1_000_000 * active.fps_den) / active.fps_num).max(1_000) as u64;
            let end_us = elapsed.as_micros() as u64;
            let dur_us = end_us.saturating_sub(last_pts_us).max(min_frame_us);
            let before = active.sink.video_write_time();
            let started = Instant::now();
            active.sink.push_bgra_vfr(&last_bgra, last_pts_us, dur_us)?;
            if let Some(session) = perf {
                let mut timing = crate::capture_performance::FrameMetrics::video(
                    render_ms, started, before, active.sink.video_write_time(),
                );
                timing.audio_underruns = underruns;
                session.frame(timing);
            }
            active.sink_frames += 1;
            *recorded_frames += 1;
            frames_c.store(*recorded_frames, Ordering::Relaxed);
            active.sink.finish()?;
            return Ok(Some(active.path));
        }
        active.sink.abort_marker_session();
        Ok(None)
    };

    let inner = std::thread::spawn(move || -> R<BasicSummary> {
        let started = Instant::now();
        let interval = Duration::from_nanos(1_000_000_000 / u64::from(fps));
        let budget_ms = 1000.0 / f64::from(fps);
        let mut perf = crate::capture_performance::PerformanceSession::start(budget_ms);
        #[cfg(target_os = "linux")]
        let loopback = disc_os_ffi::audio_linux::LinuxAudioCapture::open_loopback();
        let mut session = BasicSession::new(&settings.basic);
        session.set_model(load_sr_model());
        if !settings.basic.auto_start {
            session.start_manual();
        }
        let mut sink_opt: Option<ActiveBasicSink> = None;
        let mut last_output: Option<PathBuf> = None;
        let mut last_backend: Option<String> = None;
        let mut last_stop_reason = None;
        let mut recorded_frames = 0u64;

        while !stop_c.load(Ordering::Relaxed) {
            let tick = Instant::now();
            let pts_ms = started.elapsed().as_millis() as u64;
            let render_started = Instant::now();
            #[cfg(target_os = "linux")]
            let (gw, gh, bgra) = if let Some(win_id) = target_window_id {
                match x11_session.capture_window_bgra(win_id, Some(region)) {
                    Ok(frame) => (frame.width, frame.height, frame.bgra),
                    Err(_) => x11_session.capture_region_bgra(region)?,
                }
            } else {
                x11_session.capture_region_bgra(region)?
            };
            #[cfg(not(target_os = "linux"))]
            let (gw, gh, bgra) = cd::capture_region_bgra(region)?;
            let frame = Frame::from_bgra(gw as u32, gh as u32, pts_ms, bgra)?;

            #[cfg(target_os = "linux")]
            let mut pcm = loopback
                .as_ref()
                .map(|cap| cap.read_stereo_48k_pcm())
                .unwrap_or_default();
            #[cfg(not(target_os = "linux"))]
            let mut pcm: Vec<u8> = Vec::new();
            let audio = if pcm.is_empty() {
                None
            } else {
                Some(AudioChunk {
                    sample_rate: 48_000,
                    channels: 2,
                    samples: pcm
                        .chunks_exact(2)
                        .map(|c| i16::from_le_bytes([c[0], c[1]]))
                        .collect(),
                })
            };

            // When auto_start is off (or once recording starts), feed real screen frames directly;
            // when auto_start is on, run BasicSession's hands-free classifier AND ensure direct
            // manual Basic recording also writes frames even on a static desktop.
            let step = session.step_owned(frame.clone(), audio.as_ref(), None)?;
            // The render segment covers the grab, the picture conversion, the
            // loopback read, and the session analysis; the fit and the
            // container push that follow form the fused encoder-and-write
            // segment below.
            let render_ms = render_started.elapsed().as_secs_f64() * 1000.0;
            match step.action {
                AutomationEvent::EpisodeChanged(_) | AutomationEvent::Stop(_) => {
                    if let AutomationEvent::Stop(reason) = step.action {
                        last_stop_reason = Some(reason);
                    }
                    if let Some(active) = sink_opt.take() {
                        if let Some(path) = finish_active_sink(active, cfr, &mut recorded_frames, &frames_c, &mut perf)? {
                            last_output = Some(path);
                        }
                    }
                }
                _ => {}
            }

            let out_frame = step.output.unwrap_or(frame);
            let (paused, resume_key, recorded_now) = {
                let mut controller = pause_c
                    .lock()
                    .map_err(|_| "The recording pause lock failed".to_string())?;
                let paused = controller.is_paused();
                let resume_key = if paused { false } else { controller.take_resume_keyframe() };
                (paused, resume_key, controller.recorded_duration())
            };
            if sink_opt.is_none() {
                let w = (out_frame.width as usize) & !1;
                let h = (out_frame.height as usize) & !1;
                let out_path = plan_output_path(
                    &out_dir,
                    session.episode_title(),
                    SystemTime::now(),
                    container.key(),
                );
                let registry = crate::engine_cli::runtime_settings().ok();
                let effective_codec = settings.basic.effective_video_codec(container);
                let opts = build_basic_container_options(
                    container,
                    w,
                    h,
                    fps,
                    settings.basic.video_bitrate_kbps.max(64),
                    Some((48_000, 2)),
                    cfr,
                    settings.studio.encoder,
                    &effective_codec,
                    &settings.basic.rate_control,
                    settings.basic.keyframe_interval_frames,
                    registry.as_ref(),
                )?;
                let (fps_num, fps_den) = (u128::from(opts.fps.0.max(1)), u128::from(opts.fps.1.max(1)));
                let mut created =
                    crate::recording_recovery_prompt::open_container(&out_path, opts)?;
                last_backend = Some(format!(
                    "X11 display capture + loopback audio + {}",
                    created.video_encoder_label()
                ));
                let markers = live_chapter_markers::LiveMarkerSession::start(
                    out_path.clone(),
                    live_chapter_markers::LiveSettings::from_registry(
                        &crate::engine_cli::runtime_settings().unwrap_or_default(),
                    ),
                )?;
                live_chapter_markers::attach_pause_controller(&markers, &pause_c);
                created.attach_markers(markers)?;
                sink_opt = Some(ActiveBasicSink {
                    sink: created,
                    path: out_path,
                    target_w: w,
                    target_h: h,
                    fps_num,
                    fps_den,
                    active_base: recorded_now,
                    sink_frames: 0,
                    audio_samples_written: 0,
                    vfr_pending: None,
                });
            }

            if !paused {
                if let Some(active) = sink_opt.as_mut() {
                    let mut dropped = 0u64;
                    let mut timing = None;
                    if resume_key {
                        active.sink.request_keyframe();
                    }
                    let elapsed = recorded_now.saturating_sub(active.active_base);
                    let fit = Instant::now();
                    let fitted = fit_to_encoder(&out_frame, active.target_w as u32, active.target_h as u32)?;
                    let render_ms = render_ms + fit.elapsed().as_secs_f64() * 1000.0;
                    if cfr {
                        if active.sink_frames > 0 {
                            let slots_before = ((elapsed.as_nanos() * active.fps_num)
                                / (1_000_000_000 * active.fps_den)) as u64;
                            while active.sink_frames < slots_before {
                                active.sink.push_duplicate_frame()?;
                                active.sink_frames += 1;
                                recorded_frames += 1;
                                frames_c.store(recorded_frames, Ordering::Relaxed);
                                dropped += 1;
                            }
                        }
                        let before = active.sink.video_write_time();
                        let started = Instant::now();
                        active.sink.push_bgra(&fitted.bgra)?;
                        timing = Some(crate::capture_performance::FrameMetrics::video(
                            render_ms, started, before, active.sink.video_write_time(),
                        ));
                        active.sink_frames += 1;
                        recorded_frames += 1;
                        frames_c.store(recorded_frames, Ordering::Relaxed);
                    } else {
                        let capture_pts_us = if active.vfr_pending.is_none() {
                            0
                        } else {
                            elapsed.as_micros() as u64
                        };
                        if let Some((prev_bgra, prev_pts_us, prev_render, prev_underruns)) =
                            active.vfr_pending.replace((fitted.bgra, capture_pts_us, render_ms, 0))
                        {
                            let dur_us = capture_pts_us.saturating_sub(prev_pts_us).max(1_000);
                            let before = active.sink.video_write_time();
                            let started = Instant::now();
                            active.sink.push_bgra_vfr(&prev_bgra, prev_pts_us, dur_us)?;
                            let mut metrics = crate::capture_performance::FrameMetrics::video(
                                prev_render, started, before, active.sink.video_write_time(),
                            );
                            metrics.audio_underruns = prev_underruns;
                            timing = Some(metrics);
                            active.sink_frames += 1;
                            recorded_frames += 1;
                            frames_c.store(recorded_frames, Ordering::Relaxed);
                        }
                    }
                    let frame_dur_ns = 1_000_000_000u128 / u128::from(fps.max(1));
                    let target_samples = ((elapsed.as_nanos() + frame_dur_ns) * 48_000
                        / 1_000_000_000) as u64;
                    let mut underruns = 0u64;
                    if pcm.is_empty() && active.audio_samples_written < target_samples {
                        let missing =
                            (target_samples - active.audio_samples_written).min(24_000) as usize;
                        if missing > 0 {
                            pcm = vec![0u8; missing * 4];
                            underruns = 1;
                        }
                    }
                    if !pcm.is_empty() {
                        let sample_frames = (pcm.len() / 4) as u64;
                        active.sink.push_audio_i16_le(&pcm)?;
                        active.audio_samples_written += sample_frames;
                    }
                    if let Some(pending) = active.vfr_pending.as_mut() {
                        pending.3 = underruns;
                    }
                    if let (Some(session), Some(mut metrics)) = (perf.as_mut(), timing) {
                        metrics.dropped_frames = dropped;
                        if cfr { metrics.audio_underruns = underruns; }
                        session.frame(metrics);
                    }
                }
            }

            let spent = tick.elapsed();
            if spent < interval {
                let mut remain = interval - spent;
                while !remain.is_zero() && !stop_c.load(Ordering::Relaxed) {
                    let step_sleep = remain.min(Duration::from_millis(10));
                    std::thread::sleep(step_sleep);
                    remain = remain.saturating_sub(step_sleep);
                }
            }
        }

        if let Some(active) = sink_opt.take() {
            if let Some(path) = finish_active_sink(active, cfr, &mut recorded_frames, &frames_c, &mut perf)? {
                last_output = Some(path);
            }
        }
        // Close the performance record: the diagnostic summary rides next
        // to the media when the operator asked for one, and a monitoring
        // error never reaches back into the recording.
        if let Some(session) = perf.as_mut() {
            let _summary = session.finish(last_output.as_deref());
        }
        let backend_label = last_backend
            .unwrap_or_else(|| format!("X11 display capture + owned Rust {}", container.label()));
        let duration_ms = pause_c
            .lock()
            .map(|controller| controller.recorded_duration().as_millis() as u64)
            .unwrap_or_else(|_| started.elapsed().as_millis() as u64);
        Ok(BasicSummary {
            output: last_output.unwrap_or(out_dir),
            frames: recorded_frames,
            duration_ms,
            backend: backend_label,
            last_stop_reason,
        })
    });

    Ok(BasicHandle {
        stop,
        started: Instant::now(),
        frames,
        pause,
        worker: Some(inner),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // The capture ring.

    /// A picture of one colour, for the ring to carry.
    fn picture(value: u8, pts_ms: u64) -> Frame {
        Frame::solid([value, value, value, 255], 4, 4, pts_ms)
    }

    #[test]
    fn a_ring_holds_a_bounded_number_of_buffers() {
        let ring = FrameRing::new(2);
        assert_eq!(ring.capacity(), 2);
        assert_eq!(ring.free(), 2);
        let first = ring.lease_free(Duration::from_millis(1)).expect("a free buffer");
        let second = ring.lease_free(Duration::from_millis(1)).expect("a free buffer");
        // Every buffer is taken: the ring hands out no more than it holds.
        assert!(ring.lease_free(Duration::from_millis(1)).is_none());
        assert_eq!(ring.free(), 0);
        drop(first);
        assert_eq!(ring.free(), 1);
        assert!(ring.lease_free(Duration::from_millis(1)).is_some());
        drop(second);
        assert_eq!(ring.free(), 2);
    }

    #[test]
    fn a_picture_travels_through_the_ring_by_ownership() {
        let ring = FrameRing::new(1);
        let mut lease = ring.lease_free(Duration::from_millis(1)).expect("a free buffer");
        lease.set_frame(picture(7, 11));
        assert!(ring.publish(lease));
        assert_eq!(ring.ready(), 1);
        let lease = ring.lease_ready(Duration::from_millis(1)).expect("a published picture");
        let held = lease.frame().expect("the picture");
        assert_eq!(held.width, 4);
        assert_eq!(held.height, 4);
        assert_eq!(held.pts_ms, 11);
        assert_eq!(held.bgra[0], 7);
    }

    #[test]
    fn a_buffer_comes_back_when_its_lease_ends() {
        let ring = FrameRing::new(1);
        let mut lease = ring.lease_free(Duration::from_millis(1)).expect("a free buffer");
        lease.set_frame(picture(3, 0));
        ring.publish(lease);
        let lease = ring.lease_ready(Duration::from_millis(1)).expect("a published picture");
        assert_eq!(ring.free(), 0);
        drop(lease);
        assert_eq!(ring.free(), 1);
        assert_eq!(ring.ready(), 0);
    }

    #[test]
    fn a_buffer_comes_back_when_a_filled_lease_is_dropped() {
        let ring = FrameRing::new(1);
        let mut lease = ring.lease_free(Duration::from_millis(1)).expect("a free buffer");
        lease.set_frame(picture(5, 0));
        // A lease that is never published hands its buffer back as well.
        drop(lease);
        assert_eq!(ring.free(), 1);
        assert_eq!(ring.ready(), 0);
    }

    #[test]
    fn the_ring_keeps_the_newest_pictures_when_it_is_asked_to() {
        let ring = FrameRing::new(3);
        for pts_ms in 0..3u64 {
            let mut lease = ring.lease_free(Duration::from_millis(1)).expect("a free buffer");
            lease.set_frame(picture(pts_ms as u8, pts_ms));
            ring.publish(lease);
        }
        assert_eq!(ring.ready(), 3);
        assert_eq!(ring.discard_stale(1), 2);
        assert_eq!(ring.ready(), 1);
        let lease = ring.lease_ready(Duration::from_millis(1)).expect("the newest picture");
        assert_eq!(lease.frame().expect("the picture").pts_ms, 2);
    }

    #[test]
    fn the_pictures_of_a_ring_keep_their_order() {
        let ring = FrameRing::new(3);
        for pts_ms in 0..3u64 {
            let mut lease = ring.lease_free(Duration::from_millis(1)).expect("a free buffer");
            lease.set_frame(picture(pts_ms as u8, pts_ms));
            ring.publish(lease);
        }
        for pts_ms in 0..3u64 {
            let lease = ring.lease_ready(Duration::from_millis(1)).expect("a published picture");
            assert_eq!(lease.frame().expect("the picture").pts_ms, pts_ms);
        }
        assert!(ring.lease_ready(Duration::from_millis(1)).is_none());
    }

    // The device lost policy.

    #[test]
    fn a_device_that_fails_once_is_opened_again() {
        assert_eq!(device_lost_action(1), DeviceLostAction::Reopen);
        assert_eq!(
            device_lost_action(DEVICE_LOST_ATTEMPTS),
            DeviceLostAction::Reopen
        );
    }

    #[test]
    fn a_device_that_keeps_failing_ends_the_recording() {
        assert_eq!(
            device_lost_action(DEVICE_LOST_ATTEMPTS + 1),
            DeviceLostAction::GiveUp
        );
    }

    fn monitor(index: usize, x: i32, y: i32, w: u32, h: u32, primary: bool, scale: u32) -> MonitorInfo {
        MonitorInfo {
            id: format!("monitor:{index}"),
            index,
            name: format!("Display {index}"),
            bounds: CaptureRect::new(x, y, w, h),
            primary,
            scale_percent: scale,
            dpi_x1000: scale * 960,
        }
    }

    /// Every pixel shifts by exactly 5 luma levels between seeds, so the
    /// channel delta is a uniform 15: detection on at threshold 12, off at 20.
    fn gentle_frame(seed: u32) -> Frame {
        let mut frame = Frame::solid([0, 0, 0, 255], 96, 96, u64::from(seed) * 33);
        for y in 8..88 {
            for x in 8..88 {
                let v = (40 + (x * 3 + y * 7) % 100 + seed * 5) as u8;
                frame.set_pixel(x, y, [v, v, v, 255]);
            }
        }
        frame
    }

    /// A letterboxed moving picture with a burned-in overlay: noise fills the
    /// picture area and shifts by 13 levels between frames; a solid bright
    /// band never moves.
    fn scene_frame(seed: u32) -> Frame {
        let mut frame = Frame::solid([0, 0, 0, 255], 96, 96, u64::from(seed) * 33);
        for y in 8..88 {
            for x in 8..88 {
                let v = ((x * 17 + y * 29 + seed.wrapping_mul(13)) % 220 + 20) as u8;
                frame.set_pixel(x, y, [v, v, v, 255]);
            }
        }
        for y in 60..64 {
            for x in 40..52 {
                frame.set_pixel(x, y, [240, 240, 240, 255]);
            }
        }
        frame
    }

    #[test]
    fn focus_resolution_pins_the_chosen_monitor() {
        let monitors = vec![
            monitor(0, 0, 0, 1920, 1080, true, 100),
            monitor(1, 1920, 0, 1280, 1024, false, 150),
        ];
        assert_eq!(
            resolve_focus(&MonitorFocus::Primary, &monitors).unwrap(),
            Some(0)
        );
        assert_eq!(
            resolve_focus(&MonitorFocus::Index(1), &monitors).unwrap(),
            Some(1)
        );
        assert_eq!(
            resolve_focus(&MonitorFocus::AutoDetect, &monitors).unwrap(),
            None
        );
        assert!(resolve_focus(&MonitorFocus::Index(5), &monitors).is_err());
        assert!(resolve_focus(&MonitorFocus::Primary, &[]).is_err());

        assert_eq!(
            resolve_capture_region(&MonitorFocus::Primary, &monitors).unwrap(),
            CaptureRect::new(0, 0, 1920, 1080)
        );
        assert_eq!(
            resolve_capture_region(&MonitorFocus::Index(1), &monitors).unwrap(),
            CaptureRect::new(1920, 0, 1280, 1024)
        );
        // AutoDetect captures the union of every monitor.
        assert_eq!(
            resolve_capture_region(&MonitorFocus::AutoDetect, &monitors).unwrap(),
            CaptureRect::new(0, 0, 3200, 1080)
        );
        assert!(resolve_capture_region(&MonitorFocus::AutoDetect, &[]).is_err());
    }

    #[test]
    fn capture_dimensions_convert_virtualised_bounds() {
        let scaled = monitor(0, 0, 0, 1280, 720, true, 150);
        // A DPI-aware process gets physical bounds: the size is the bounds.
        assert_eq!(capture_dimensions(&scaled, true), (1280, 720));
        // Without awareness the bounds are virtualised logical pixels and the
        // desktop scale converts them back to physical - no black box.
        assert_eq!(capture_dimensions(&scaled, false), (1920, 1080));
        // At 100% scaling both paths agree.
        let plain = monitor(1, 0, 0, 1921, 1081, false, 100);
        assert_eq!(capture_dimensions(&plain, true), (1920, 1080));
        assert_eq!(capture_dimensions(&plain, false), (1920, 1080));

        // Region sizing uses the dominant monitor's scale.
        let monitors = vec![
            monitor(0, 0, 0, 1920, 1080, true, 100),
            monitor(1, 1920, 0, 1280, 720, false, 150),
        ];
        let region = CaptureRect::new(1920, 0, 1280, 720);
        assert_eq!(physical_region_dimensions(&region, &monitors, true), (1280, 720));
        assert_eq!(physical_region_dimensions(&region, &monitors, false), (1920, 1080));
        // A region touching no monitor falls back to 100%.
        let unknown = CaptureRect::new(9000, 9000, 640, 480);
        assert_eq!(physical_region_dimensions(&unknown, &monitors, false), (640, 480));
    }

    #[test]
    fn overlay_region_is_the_largest_still_block() {
        let prev = scene_frame(1);
        let cur = scene_frame(2);
        let crop = Rect::new(8, 8, 80, 80);
        // The burned-in band inside a moving picture is the overlay.
        assert_eq!(
            find_overlay_region(&cur, &prev, crop, 12).unwrap(),
            Rect::new(40, 60, 12, 4)
        );
        // Everything moving: no overlay.
        let all_moving = Frame::solid([100, 100, 100, 255], 64, 64, 0);
        let mut shifted = all_moving.clone();
        for y in 0..64 {
            for x in 0..64 {
                shifted.set_pixel(x, y, [101, 100, 100, 255]);
            }
        }
        assert!(find_overlay_region(&shifted, &all_moving, Rect::new(0, 0, 64, 64), 12).is_none());
        // Everything still (a frozen scene): too much for an overlay.
        assert!(find_overlay_region(&prev, &prev, crop, 12).is_none());
        // A still region below the pixel floor is noise, not an overlay.
        let tiny_prev = scene_frame(1);
        let mut tiny_cur = scene_frame(2);
        for y in 60..64 {
            for x in 40..52 {
                tiny_cur.set_pixel(x, y, [120, 120, 120, 255]);
            }
        }
        // The 12x4 band was overwritten with moving pixels, leaving nothing.
        assert!(find_overlay_region(&tiny_cur, &tiny_prev, crop, 12).is_none());
        // Mismatched frame sizes refuse instead of panicking.
        let small = Frame::solid([0, 0, 0, 255], 32, 32, 0);
        assert!(find_overlay_region(&small, &prev, crop, 12).is_none());
    }

    #[test]
    fn basic_session_records_crops_and_reconstructs_the_overlay() {
        let mut settings = BasicSettings {
            fps: 5,
            silent_seconds: 1,
            ..Default::default()
        };
        settings.auto_crop = true;
        settings.inpaint_overlays = true;
        let mut session = BasicSession::new(&settings);

        // The first frame has no predecessor to compare against.
        let r0 = session.step(&scene_frame(0), None, None).unwrap();
        assert_eq!(r0.action, AutomationEvent::None);
        assert!(r0.output.is_none());
        assert!(r0.content.is_none());

        // The content streak starts the recording on the fourth frame.
        let mut started = None;
        for i in 1..=3 {
            let r = session.step(&scene_frame(i), None, None).unwrap();
            if r.action == AutomationEvent::Start {
                started = Some((i, r));
            }
        }
        let (start_i, start_r) = started.expect("the streak must start the recording");
        assert_eq!(start_i, 3);
        assert_eq!(session.phase(), CapturePhase::Recording);
        // The located picture is the letterboxed video area.
        let (raw, refined) = start_r.content.unwrap();
        assert_eq!(raw, Rect::new(8, 8, 80, 80));
        assert_eq!(refined, Rect::new(8, 8, 80, 80));
        // The recorded output is already cropped to the picture.
        let out = start_r.output.unwrap();
        assert_eq!((out.width, out.height), (80, 80));

        // The next frame keeps recording: the crop is sticky, the overlay was
        // located and reconstructed, not copied through.
        let r4 = session.step(&scene_frame(4), None, None).unwrap();
        assert_eq!(r4.action, AutomationEvent::None);
        assert_eq!(session.crop().unwrap(), Rect::new(8, 8, 80, 80));
        assert_eq!(session.overlay().unwrap(), Rect::new(40, 60, 12, 4));
        let out = r4.output.unwrap();
        assert_eq!((out.width, out.height), (80, 80));
        // Inside the crop the overlay sat at (32, 52); after reconstruction
        // its pixels are blended from the surrounding picture, not the band.
        let reconstructed = out.pixel(37, 53);
        assert_ne!(reconstructed, [240, 240, 240, 255]);
        // Picture pixels away from the overlay survive untouched.
        assert!(out.pixel(10, 10)[0] < 240);

        // Five silent black frames stop the recording (1s at 5 fps).
        let black = Frame::solid([0, 0, 0, 255], 96, 96, 999);
        let mut stopped = None;
        for i in 0..8 {
            let r = session.step(&black, None, None).unwrap();
            if let AutomationEvent::Stop(reason) = r.action {
                stopped = Some((i, reason));
                break;
            }
        }
        assert_eq!(stopped, Some((4, StopReason::Silent)));
        assert_eq!(session.phase(), CapturePhase::Idle);
        // A stopped session records nothing and drops its crop.
        let r_idle = session.step(&scene_frame(9), None, None).unwrap();
        assert!(r_idle.output.is_none());
        assert!(session.crop().is_none());
    }

    #[test]
    fn basic_session_upscale_hook_changes_the_recorded_geometry() {
        let mut settings = BasicSettings {
            fps: 5,
            silent_seconds: 60,
            upscale_target: Some(240),
            ..Default::default()
        };
        settings.auto_crop = false;
        let mut session = BasicSession::new(&settings);
        for i in 0..4 {
            session.step(&scene_frame(i), None, None).unwrap();
        }
        assert_eq!(session.phase(), CapturePhase::Recording);
        // The whole 96x96 frame upscales to the shared plan: 240 high, even
        // width following the aspect - exactly what the shared hook plans.
        let r = session.step(&scene_frame(5), None, None).unwrap();
        let out = r.output.unwrap();
        let expected = upscale::plan_dimensions(96, 96, Some(240)).unwrap().unwrap();
        assert_eq!((out.width, out.height), expected);
        assert_eq!(expected, (240, 240));
        // Without a target the frame keeps the captured resolution.
        let mut plain = BasicSettings {
            fps: 5,
            silent_seconds: 60,
            ..Default::default()
        };
        plain.auto_crop = false;
        let mut session = BasicSession::new(&plain);
        for i in 0..4 {
            session.step(&scene_frame(i), None, None).unwrap();
        }
        let r = session.step(&scene_frame(5), None, None).unwrap();
        let out = r.output.unwrap();
        assert_eq!((out.width, out.height), (96, 96));
    }

    #[test]
    fn session_setting_updates_apply_immediately_or_wait_for_idle() {
        let mut settings = BasicSettings {
            fps: 5,
            silent_seconds: 1,
            ..Default::default()
        };
        settings.auto_crop = false;
        let mut session = BasicSession::new(&settings);
        for i in 0..4 {
            session.step(&gentle_frame(i), None, None).unwrap();
        }
        assert_eq!(session.phase(), CapturePhase::Recording);
        assert_eq!(session.policy().stop_silent_frames, 5);

        // Detection parameters land on the next frame; frame thresholds wait.
        settings.silent_seconds = 2;
        settings.motion_threshold = 20;
        session.update_settings(&settings);
        assert_eq!(session.settings().motion_threshold, 20);
        assert_eq!(session.policy().stop_silent_frames, 5);
        // The previous frame was gentle_frame(3): one seed step is a 15-level
        // channel delta, below the new threshold of 20.
        let r = session.step(&gentle_frame(4), None, None).unwrap();
        assert!(
            r.content.is_none(),
            "a threshold above the picture motion must refuse detection"
        );

        // Run the recording down with the old policy: 5 silent frames stop it.
        let black = Frame::solid([0, 0, 0, 255], 96, 96, 999);
        let mut stopped = false;
        for _ in 0..8 {
            if let AutomationEvent::Stop(_) = session.step(&black, None, None).unwrap().action {
                stopped = true;
                break;
            }
        }
        assert!(stopped);
        assert_eq!(session.phase(), CapturePhase::Idle);

        // The pending thresholds land as soon as the controller is idle.
        session.step(&gentle_frame(20), None, None).unwrap();
        assert_eq!(session.policy().stop_silent_frames, 10);
    }

    #[test]
    fn manual_start_and_stop_bypass_the_streak() {
        let mut settings = BasicSettings {
            fps: 5,
            silent_seconds: 1,
            auto_start: false,
            auto_stop: false,
            ..Default::default()
        };
        settings.auto_crop = false;
        let mut session = BasicSession::new(&settings);
        // Auto-start is off: even a long content streak never starts.
        for i in 0..8 {
            let r = session.step(&scene_frame(i), None, None).unwrap();
            assert_eq!(r.action, AutomationEvent::None);
        }
        assert_eq!(session.phase(), CapturePhase::Idle);
        // The user starts explicitly; recording produces output at once.
        session.start_manual();
        assert_eq!(session.phase(), CapturePhase::Recording);
        let r = session.step(&scene_frame(9), None, None).unwrap();
        assert!(r.output.is_some());
        // Auto-stop is off: silence never stops it, and the duration cap is
        // lifted, so the recording runs until the user stops it.
        let black = Frame::solid([0, 0, 0, 255], 96, 96, 999);
        for _ in 0..20 {
            let r = session.step(&black, None, None).unwrap();
            assert_eq!(r.action, AutomationEvent::None);
        }
        assert_eq!(session.phase(), CapturePhase::Recording);
        session.stop_manual();
        assert_eq!(session.phase(), CapturePhase::Idle);
        let r = session.step(&scene_frame(10), None, None).unwrap();
        assert!(r.output.is_none());
    }

    #[test]
    fn output_paths_are_sanitised_stamped_and_collision_safe() {
        let dir = std::env::temp_dir().join(format!(
            "disc_basic_paths-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let started = SystemTime::UNIX_EPOCH + Duration::from_secs(1_704_067_200);

        let path =
            plan_output_path(&dir, Some("Show S01E02: The Ending!"), started, "mp4");
        assert!(path.starts_with(&dir));
        assert!(path
            .file_name()
            .unwrap()
            .to_string_lossy()
            .contains("Show_S01E02_The_Ending_2024-01-01_000000"));
        assert_eq!(path.extension().unwrap(), "mp4");

        // A title of nothing usable falls back to the neutral name.
        let plain = plan_output_path(&dir, Some("  !!!  "), started, "mp4");
        assert!(plain
            .file_name()
            .unwrap()
            .to_string_lossy()
            .starts_with("capture_2024-01-01_000000"));
        // A missing title too.
        let none = plan_output_path(&dir, None, started, "mp4");
        assert!(none
            .file_name()
            .unwrap()
            .to_string_lossy()
            .starts_with("capture_2024-01-01_000000"));

        // The same name twice gets a collision suffix.
        fs::write(&path, b"x").unwrap();
        let second =
            plan_output_path(&dir, Some("Show S01E02: The Ending!"), started, "mp4");
        assert_ne!(second, path);
        assert!(second
            .file_name()
            .unwrap()
            .to_string_lossy()
            .contains("-2.mp4"));
        fs::write(&second, b"x").unwrap();
        let third =
            plan_output_path(&dir, Some("Show S01E02: The Ending!"), started, "mp4");
        assert!(third
            .file_name()
            .unwrap()
            .to_string_lossy()
            .contains("-3.mp4"));

        // Legacy selections do not change the new output format.
        let wmv = plan_output_path(&dir, Some("Show S01E02"), started, "wmv");
        assert_eq!(wmv.extension().unwrap(), "mp4");
        // Supported containers produce their real container extension.
        let mkv = plan_output_path(&dir, Some("Show S01E02"), started, "mkv");
        assert_eq!(mkv.extension().unwrap(), "mkv");
        let mov = plan_output_path(&dir, Some("Show S01E02"), started, "mov");
        assert_eq!(mov.extension().unwrap(), "mov");
        let ts = plan_output_path(&dir, Some("Show S01E02"), started, "ts");
        assert_eq!(ts.extension().unwrap(), "ts");
        let hybrid = plan_output_path(&dir, Some("Show S01E02"), started, "hybrid_mp4");
        assert_eq!(hybrid.extension().unwrap(), "mp4");
        // An unknown container falls back to the product's own.
        let odd = plan_output_path(&dir, Some("Show S01E02"), started, "unknown_box");
        assert_eq!(odd.extension().unwrap(), "mp4");

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn civil_dates_match_known_timestamps() {
        // 2024-01-01T00:00:00Z and 2025-01-01T00:00:00Z.
        assert_eq!(civil_from_unix(1_704_067_200), (2024, 1, 1, 0, 0, 0));
        assert_eq!(civil_from_unix(1_735_689_600), (2025, 1, 1, 0, 0, 0));
        // The epoch itself, and a leap day at 12:30 UTC.
        assert_eq!(civil_from_unix(0), (1970, 1, 1, 0, 0, 0));
        assert_eq!(civil_from_unix(1_709_209_800), (2024, 2, 29, 12, 30, 0));
        // Negative seconds still land on a valid civil date.
        let (y, m, d, _, _, _) = civil_from_unix(-86_400);
        assert_eq!((y, m, d), (1969, 12, 31));
    }

    #[test]
    fn encoder_fit_resizes_to_exact_geometry() {
        let frame = Frame::solid([10, 20, 30, 255], 64, 64, 7);
        // Already the right size: unchanged.
        let same = fit_to_encoder(&frame, 64, 64).unwrap();
        assert_eq!(same, frame);
        // Any other geometry is fitted exactly, opaque and timestamped.
        let fitted = fit_to_encoder(&frame, 32, 32).unwrap();
        assert_eq!((fitted.width, fitted.height), (32, 32));
        assert_eq!(fitted.pts_ms, 7);
        for px in fitted.bgra.chunks_exact(4) {
            assert_eq!(px[3], 255);
        }
        // A solid frame stays solid through the resize.
        assert_eq!(fitted.pixel(16, 16), [10, 20, 30, 255]);
        assert!(fit_to_encoder(&frame, 0, 32).is_err());
    }

    #[test]
    fn resolve_basic_capture_rect_honors_stable_id_region_and_dpi_framing() {
        let monitors = vec![
            MonitorInfo {
                id: "monitor:DP-1".to_string(),
                index: 0,
                name: "DP-1".to_string(),
                bounds: CaptureRect::new(0, 0, 1920, 1080),
                primary: true,
                scale_percent: 100,
                dpi_x1000: 96_000,
            },
            MonitorInfo {
                id: "monitor:HDMI-2".to_string(),
                index: 1,
                name: "HDMI-2".to_string(),
                bounds: CaptureRect::new(1920, 0, 1280, 720),
                primary: false,
                scale_percent: 150,
                dpi_x1000: 144_000,
            },
        ];
        // Saved selection by stable ID + region + dpi_framing=true (logical bounds)
        let mut settings = BasicSettings::default();
        settings.focus = MonitorFocus::DisplayId("monitor:HDMI-2".to_string());
        settings.capture_region = Some((20, 10, 640, 360));
        settings.dpi_framing = true;
        let rect = resolve_basic_capture_rect(&settings, &monitors, &[], false).unwrap();
        assert_eq!(rect, CaptureRect::new(1940, 10, 640, 360));

        // Same stable ID with full monitor (no region): dpi_framing scales 1280x720@150% -> 1920x1080 at x=1920
        settings.capture_region = None;
        let physical = resolve_basic_capture_rect(&settings, &monitors, &[], false).unwrap();
        assert_eq!(physical, CaptureRect::new(1920, 0, 1920, 1080));

        // With dpi_framing=false, bounds remain unscaled 1280x720 at x=1920
        settings.dpi_framing = false;
        let logical = resolve_basic_capture_rect(&settings, &monitors, &[], false).unwrap();
        assert_eq!(logical, CaptureRect::new(1920, 0, 1280, 720));

        // Re-order monitors: stable display ID still selects HDMI-2 even at index 0!
        let swapped = vec![
            MonitorInfo { index: 0, ..monitors[1].clone() },
            MonitorInfo { index: 1, ..monitors[0].clone() },
        ];
        settings.dpi_framing = true;
        let after_swap = resolve_basic_capture_rect(&settings, &swapped, &[], false).unwrap();
        assert_eq!(after_swap, CaptureRect::new(1920, 0, 1920, 1080));
    }

    #[test]
    fn basic_recording_plan_and_session_preserve_exact_crop_and_ai_dimensions_without_black_bars() {
        let monitors = vec![MonitorInfo {
            id: "monitor:HDMI-0".to_string(),
            index: 0,
            name: "HDMI-0".to_string(),
            bounds: CaptureRect::new(0, 0, 1920, 1080),
            primary: true,
            scale_percent: 100,
            dpi_x1000: 96_000,
        }];

        // Manual crops (640x360, 400x400, 960x1080): BasicRecordingPlan and BasicSession
        // output exact crop dimensions without stretching to 1920x1080 or adding black bars.
        for (rx, ry, rw, rh) in [(10, 10, 640u32, 360u32), (100, 100, 400, 400), (0, 0, 960, 1080)] {
            let mut settings = BasicSettings::default();
            settings.auto_start = false;
            settings.auto_stop = false;
            settings.auto_crop = true;
            settings.inpaint_overlays = false;
            settings.upscale_target = None;
            settings.focus = MonitorFocus::DisplayId("monitor:HDMI-0".to_string());
            settings.capture_region = Some((rx, ry, rw, rh));
            settings.region_mode = "manual".to_string();
            let plan = plan_basic_recording_with_probe(&settings, &monitors, &[], true, |_| {
                Err("manual crop needs no AI probe".to_string())
            })
            .unwrap();
            assert_eq!((plan.output_width, plan.output_height), (rw, rh));
            assert_eq!(plan.grab, CaptureRect::new(rx, ry, rw, rh));

            let mut session = BasicSession::new(&settings);
            session.start_manual();
            let raw = Frame::solid([40, 120, 210, 255], rw, rh, 33);
            let step = session.step_owned(raw, None, None).expect("session steps cropped frame");
            let out = step.output.expect("session outputs recorded frame");
            assert_eq!((out.width, out.height), (rw, rh));
            for px in out.bgra.chunks_exact(4) {
                assert_ne!(&px[..3], &[0, 0, 0], "zero black-bar pixels on {rw}x{rh} crop");
                assert_eq!(px[3], 255);
            }
        }

        // AI region mode: letterboxed 1920x1080 frame with 140px side bars & 100px top/bottom bars -> 1640x880!
        let mut ai_settings = BasicSettings::default();
        ai_settings.auto_start = false;
        ai_settings.auto_stop = false;
        ai_settings.auto_crop = true;
        ai_settings.inpaint_overlays = false;
        ai_settings.upscale_target = None;
        ai_settings.focus = MonitorFocus::DisplayId("monitor:HDMI-0".to_string());
        ai_settings.capture_region = None;
        ai_settings.region_mode = "ai".to_string();
        let ai_plan = plan_basic_recording_with_probe(&ai_settings, &monitors, &[], true, |rect| {
            let mut bgra = vec![0u8; (rect.width * rect.height * 4) as usize];
            for y in 100..(rect.height - 100) {
                for x in 140..(rect.width - 140) {
                    let p = ((y * rect.width + x) * 4) as usize;
                    bgra[p] = 90;
                    bgra[p + 1] = 150;
                    bgra[p + 2] = 220;
                    bgra[p + 3] = 255;
                }
            }
            Ok((rect.width as usize, rect.height as usize, bgra))
        })
        .unwrap();
        assert_eq!((ai_plan.output_width, ai_plan.output_height), (1640, 880));
        assert_eq!(ai_plan.grab, CaptureRect::new(140, 100, 1640, 880));
    }

    #[test]
    fn negative_origin_all_monitor_clip_is_refused_in_basic_recording_and_coverage_check() {
        let monitors = vec![
            MonitorInfo {
                id: "monitor:gapleft".to_string(),
                index: 0,
                name: "gapleft".to_string(),
                bounds: CaptureRect::new(-1920, 0, 1920, 1080),
                primary: false,
                scale_percent: 100,
                dpi_x1000: 96_000,
            },
            MonitorInfo {
                id: "monitor:screen-0".to_string(),
                index: 1,
                name: "screen-0".to_string(),
                bounds: CaptureRect::new(0, 0, 1920, 1080),
                primary: true,
                scale_percent: 100,
                dpi_x1000: 96_000,
            },
        ];

        let mut settings = BasicSettings::default();
        settings.focus = MonitorFocus::All;
        settings.capture_region = None;
        settings.region_mode = "manual".to_string();
        let rect = resolve_basic_capture_rect(&settings, &monitors, &[], true).unwrap();
        assert_eq!(rect, CaptureRect::new(-1920, 0, 3840, 1080));

        // Clipped 1920x1080 grab for requested 3840x1080 "all" span must refuse honestly.
        let err = disc_os_ffi::capture_devices::validate_framebuffer_coverage(rect, 1920, 1080, false)
            .unwrap_err();
        assert!(
            err.contains("outside the live framebuffer") && err.contains("3840x1080"),
            "unexpected error: {err}"
        );

        // AI-mode planning must also refuse when the probe returns clipped 1920x1080 pixels.
        settings.region_mode = "ai".to_string();
        let ai_err = plan_basic_recording_with_probe(&settings, &monitors, &[], true, |_| {
            Ok((1920, 1080, vec![0u8; 1920 * 1080 * 4]))
        })
        .unwrap_err();
        assert!(
            ai_err.contains("outside the live framebuffer"),
            "unexpected AI refusal: {ai_err}"
        );

        // Real (0,0,1920x1080) monitor passes coverage validation cleanly.
        settings.focus = MonitorFocus::DisplayId("monitor:screen-0".to_string());
        settings.region_mode = "manual".to_string();
        let real_rect = resolve_basic_capture_rect(&settings, &monitors, &[], true).unwrap();
        assert_eq!(real_rect, CaptureRect::new(0, 0, 1920, 1080));
        assert!(
            disc_os_ffi::capture_devices::validate_framebuffer_coverage(real_rect, 1920, 1080, false)
                .is_ok()
        );
    }

    #[test]
    fn recording_reports_an_honest_capability_error_off_windows() {
        #[cfg(not(windows))]
        {
            let has_display = !disc_os_ffi::capture_devices::enumerate_monitors().is_empty();
            assert_eq!(recording_supported(), has_display);
            if !has_display {
                let err = start_basic_capture(&EngineSettings::default(), std::env::temp_dir())
                    .unwrap_err();
                assert!(err.contains("display"), "the error must name the requirement: {err}");
            }
        }
        #[cfg(windows)]
        {
            assert!(recording_supported());
        }
    }

    #[cfg(windows)]
    #[test]
    fn open_basic_recorder_propagates_encoder_preference_and_preserves_crash_safety() {
        use disc_os_ffi::encode_settings::{
            AudioTrackSettings, EncodeAudioCodec, EncodePixelFormat, EncodeRateControl,
            EncodeVideoCodec, VideoEncodeSettings,
        };
        use crate::media_pipeline::h264::EncoderPreference as H264Pref;

        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("basic-encoder-pref");
        let out_dir = data.path.join("captures");
        let video = VideoEncodeSettings {
            width: 192,
            height: 128,
            fps: 30,
            bitrate_bps: 1_500_000,
            rate_control: EncodeRateControl::VariableBitrate,
            lookahead_frames: 0,
            bframes: 0,
            keyframe_interval_frames: 30,
            codec: EncodeVideoCodec::H264,
            pixel_format: EncodePixelFormat::Nv12,
        };
        let audio = [AudioTrackSettings {
            codec: EncodeAudioCodec::Aac,
            sample_rate: 48_000,
            channels: 2,
            bitrate_bps: 192_000,
            bits_per_sample: 16,
        }];
        let pause = Arc::new(Mutex::new(PauseController::new()));

        // 1. Software preference MUST select pure-Rust software H.264 and preserve crash safety.
        let mut sw_rec = open_basic_recorder(
            &out_dir,
            Some("basic_sw"),
            &video,
            &audio,
            true,
            EncoderPreference::Software,
            "mp4",
            &pause,
        )
        .unwrap();
        let sw_path = sw_rec.output.clone();
        match &sw_rec.writer {
            BasicWriterBackend::Container(sink) => {
                assert_eq!(
                    sink.encoder_preference(),
                    crate::container_recording::ContainerEncoderPreference::Software
                );
                assert!(!sink.video_encoder_is_hardware());
                assert_eq!(sink.h264_encoder_preference(), Some(H264Pref::ForceSoftware));
                assert!(sink.video_encoder_label().contains("Software H.264"));
            }
            BasicWriterBackend::Mf(_, _) => panic!("expected crash-safe container backend"),
        }
        let pcm = vec![0u8; 1600 * 4];
        for i in 0..10u64 {
            let bgra = vec![(40 + (i * 15) % 180) as u8; 192 * 128 * 4];
            let frame = Frame::from_bgra(192, 128, i * 33, bgra).unwrap();
            write_basic_video(&mut sw_rec, &frame, (i * 330_000) as i64).unwrap();
            if let BasicWriterBackend::Container(ref mut sink) = sw_rec.writer {
                sink.push_audio_i16_le(&pcm).unwrap();
            }
        }
        // Drop without finish() to simulate abrupt termination.
        drop(sw_rec);
        let sw_listed = crate::recording_recovery_prompt::list().unwrap();
        assert_eq!(sw_listed["count"], 1, "{sw_listed}");
        assert_eq!(sw_listed["recordings"][0]["state"], "partial", "{sw_listed}");
        assert_eq!(sw_listed["recordings"][0]["video_track"], true, "{sw_listed}");
        // The default registry writes the primary audio and a derived speech track.
        assert_eq!(sw_listed["recordings"][0]["audio_tracks"], 2, "{sw_listed}");
        let sw_recovered = crate::recording_recovery_prompt::operation(
            &serde_json::json!({"action": "recover", "path": sw_path}),
        )
        .unwrap();
        assert_eq!(sw_recovered["recovered"], true, "{sw_recovered}");
        assert_eq!(sw_recovered["verified"], true, "{sw_recovered}");
        assert_eq!(sw_recovered["journal_cleared"], true, "{sw_recovered}");
        assert_eq!(crate::recording_recovery_prompt::list().unwrap()["count"], 0);

        // 2. Hardware preference propagates through open_basic_recorder -> ContainerMediaSink
        //    and preserves crash-safe fragmented MP4 recovery as well as clean finalization.
        let mut hw_rec = open_basic_recorder(
            &out_dir,
            Some("basic_hw"),
            &video,
            &audio,
            true,
            EncoderPreference::Hardware,
            "mp4",
            &pause,
        )
        .unwrap();
        let hw_path = hw_rec.output.clone();
        match &hw_rec.writer {
            BasicWriterBackend::Container(sink) => {
                assert_eq!(
                    sink.encoder_preference(),
                    crate::container_recording::ContainerEncoderPreference::Hardware
                );
                assert_eq!(sink.h264_encoder_preference(), Some(H264Pref::PreferHardware));
            }
            BasicWriterBackend::Mf(_, _) => panic!("expected crash-safe container backend"),
        }
        // Write enough frames so even async hardware MFT pipelines flush durable fragments.
        for i in 0..24u64 {
            let bgra = vec![(80 + (i * 7) % 150) as u8; 192 * 128 * 4];
            let frame = Frame::from_bgra(192, 128, i * 33, bgra).unwrap();
            write_basic_video(&mut hw_rec, &frame, (i * 330_000) as i64).unwrap();
            if let BasicWriterBackend::Container(ref mut sink) = hw_rec.writer {
                sink.push_audio_i16_le(&pcm).unwrap();
            }
        }
        drop(hw_rec);
        let hw_bytes = fs::read(&hw_path).unwrap();
        assert!(
            hw_bytes.windows(4).any(|w| w == b"moof"),
            "interrupted hardware-preferred Basic MP4 must retain durable moof fragments"
        );
        let hw_recovered = crate::recording_recovery_prompt::operation(
            &serde_json::json!({"action": "recover", "path": hw_path}),
        )
        .unwrap();
        assert_eq!(hw_recovered["recovered"], true, "{hw_recovered}");
        assert_eq!(hw_recovered["verified"], true, "{hw_recovered}");
        assert_eq!(hw_recovered["journal_cleared"], true, "{hw_recovered}");
        assert_eq!(crate::recording_recovery_prompt::list().unwrap()["count"], 0);
        let tracks = crate::media_pipeline::mp4::read_tracks(&hw_path).unwrap();
        assert!(tracks.iter().any(|t| t.is_video() && !t.sizes.is_empty()));
        assert!(tracks.iter().any(|t| t.is_audio() && !t.sizes.is_empty()));
    }

    #[test]
    fn basic_restores_non_default_encoder_preference_and_recovers_with_scoped_failure_isolation() {
        use crate::container_recording::{ContainerEncoderPreference, RecordingContainer};
        use crate::media_pipeline::h264::EncoderPreference as H264Pref;
        use crate::settings_registry::{Mode, SettingValue, SettingsRegistry};

        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("basic-restore-encoder-pref");
        let out_dir = data.path.join("captures");
        fs::create_dir_all(&out_dir).unwrap();

        // Keep hardware-preference tests deterministic on CPU-only hosts without probing GPUs.
        crate::overrides::save_accelerator_setting("adv.accelerator", "cpu").unwrap();

        // 1. Persisted EngineSettings restores non-default Software and Hardware preferences.
        let mut saved_sw = EngineSettings::default();
        saved_sw.studio.encoder = EncoderPreference::Software;
        saved_sw.save().unwrap();
        let loaded_sw = EngineSettings::load();
        assert_eq!(loaded_sw.studio.encoder, EncoderPreference::Software);

        let mut saved_hw = EngineSettings::default();
        saved_hw.studio.encoder = EncoderPreference::Hardware;
        saved_hw.save().unwrap();
        let loaded_hw = EngineSettings::load();
        assert_eq!(loaded_hw.studio.encoder, EncoderPreference::Hardware);

        // 2. Registry `cap.pro.encoder` persisted across Professional -> Basic mode switch
        //    and Basic-mode `enc.force_software=true` map non-default preferences cleanly.
        let mut reg_sw = SettingsRegistry::new();
        reg_sw.set_mode(Mode::Professional);
        reg_sw
            .set_user("cap.pro.encoder", SettingValue::Text("software".into()))
            .unwrap();
        reg_sw.set_mode(Mode::Standard);

        let mut reg_hw = SettingsRegistry::new();
        reg_hw.set_mode(Mode::Professional);
        reg_hw
            .set_user("cap.pro.encoder", SettingValue::Text("hardware".into()))
            .unwrap();
        reg_hw.set_mode(Mode::Standard);
        // Cover both the default extra speech track and a primary-only recording.
        reg_hw
            .set_user("speech_boost.enabled", SettingValue::Bool(false))
            .unwrap();

        let mut reg_force_sw = SettingsRegistry::new();
        reg_force_sw.set_mode(Mode::Standard);
        reg_force_sw
            .set_user("enc.force_software", SettingValue::Bool(true))
            .unwrap();
        let opts_force_sw = build_basic_container_options(
            RecordingContainer::Mp4,
            160,
            128,
            30,
            1_200,
            Some((48_000, 2)),
            true,
            EncoderPreference::Auto,
            "h264",
            "vbr",
            30,
            Some(&reg_force_sw),
        )
        .unwrap();
        assert_eq!(
            opts_force_sw.encoder_preference,
            ContainerEncoderPreference::Software
        );

        // 3. Explicit registry `enc.device=cpu` is preserved when EngineSettings encoder is Auto.
        let mut reg_cpu = SettingsRegistry::new();
        reg_cpu.set_mode(Mode::Standard);
        reg_cpu
            .set_user("enc.device", SettingValue::Text("cpu".into()))
            .unwrap();
        let opts_cpu = build_basic_container_options(
            RecordingContainer::Mp4,
            160,
            128,
            30,
            1_200,
            Some((48_000, 2)),
            true,
            EncoderPreference::Auto,
            "h264",
            "vbr",
            30,
            Some(&reg_cpu),
        )
        .unwrap();
        assert_eq!(opts_cpu.encoder_preference, ContainerEncoderPreference::Software);

        // 4. Restored non-default Software and Hardware preferences propagate through Basic
        //    container creation, survive abrupt interruption, isolate a scoped recovery failure,
        //    and finalize into valid playable MP4 files with cleared journals.
        let pcm = vec![0u8; 1600 * 4];
        for (tag, pref, reg, expected_container_pref, expected_h264_pref, audio_tracks) in [
            (
                "restored_sw",
                loaded_sw.studio.encoder,
                &reg_sw,
                ContainerEncoderPreference::Software,
                H264Pref::ForceSoftware,
                2,
            ),
            (
                "restored_hw",
                loaded_hw.studio.encoder,
                &reg_hw,
                ContainerEncoderPreference::Hardware,
                H264Pref::PreferHardware,
                1,
            ),
        ] {
            let opts = build_basic_container_options(
                RecordingContainer::Mp4,
                160,
                128,
                30,
                1_200,
                Some((48_000, 2)),
                true,
                pref,
                &loaded_sw.basic.video_codec,
                &loaded_sw.basic.rate_control,
                30,
                Some(reg),
            )
            .unwrap();
            assert_eq!(opts.encoder_preference, expected_container_pref);

            let out_path = out_dir.join(format!("{tag}.mp4"));
            let mut sink = crate::recording_recovery_prompt::open_container(&out_path, opts)
                .expect("open Basic crash-safe container");
            assert_eq!(sink.encoder_preference(), expected_container_pref);
            assert_eq!(sink.h264_encoder_preference(), Some(expected_h264_pref));
            if expected_container_pref == ContainerEncoderPreference::Software {
                assert!(!sink.video_encoder_is_hardware());
                assert!(sink.video_encoder_label().contains("Software H.264"));
            }
            for i in 0..10u64 {
                let mut bgra = vec![0u8; 160 * 128 * 4];
                for (px, chunk) in bgra.chunks_exact_mut(4).enumerate() {
                    let x = (px % 160) as u8;
                    let y = (px / 160) as u8;
                    chunk[0] = x.wrapping_add((i * 11) as u8);
                    chunk[1] = y.wrapping_add((i * 7) as u8);
                    chunk[2] = ((x ^ y).wrapping_add((i * 13) as u8)).max(16);
                    chunk[3] = 255;
                }
                sink.push_bgra(&bgra).unwrap();
                sink.push_audio_i16_le(&pcm).unwrap();
            }
            // Simulate abrupt kill: drop without finish().
            drop(sink);

            let partial_bytes = fs::read(&out_path).unwrap();
            assert!(
                partial_bytes.windows(4).any(|w| w == b"moof"),
                "{tag}: interrupted Basic MP4 must contain durable moof fragments"
            );

            // Scoped failures: recovering a missing path returns a local error, and recovering
            // a corrupted non-MP4 file returns recovered=false/verified=false without touching
            // its bytes or disturbing the valid interrupted Basic recording.
            let missing_err = crate::recording_recovery_prompt::operation(&serde_json::json!({
                "action": "recover",
                "path": out_dir.join(format!("{tag}_missing.mp4")),
            }));
            assert!(
                missing_err.is_err(),
                "{tag}: missing target must fail locally"
            );

            let broken_path = out_dir.join(format!("{tag}_broken.mp4"));
            fs::write(&broken_path, b"not-an-mp4-stream").unwrap();
            let broken_res = crate::recording_recovery_prompt::operation(&serde_json::json!({
                "action": "recover",
                "path": broken_path,
            }))
            .unwrap();
            assert_eq!(broken_res["recovered"], false, "{tag}: {broken_res}");
            assert_eq!(broken_res["verified"], false, "{tag}: {broken_res}");
            assert_eq!(broken_res["journal_cleared"], false, "{tag}: {broken_res}");
            assert_eq!(fs::read(&broken_path).unwrap(), b"not-an-mp4-stream");
            let _ = fs::remove_file(&broken_path);

            let listed = crate::recording_recovery_prompt::list().unwrap();
            assert_eq!(listed["count"], 1, "{tag}: {listed}");
            assert_eq!(listed["recordings"][0]["state"], "partial", "{tag}: {listed}");
            assert_eq!(listed["recordings"][0]["video_track"], true, "{tag}: {listed}");
            assert_eq!(listed["recordings"][0]["audio_tracks"], audio_tracks, "{tag}: {listed}");

            let recovered = crate::recording_recovery_prompt::operation(&serde_json::json!({
                "action": "recover",
                "path": out_path,
            }))
            .unwrap();
            assert_eq!(recovered["recovered"], true, "{tag}: {recovered}");
            assert_eq!(recovered["verified"], true, "{tag}: {recovered}");
            assert_eq!(recovered["journal_cleared"], true, "{tag}: {recovered}");
            assert_eq!(
                crate::recording_recovery_prompt::list().unwrap()["count"],
                0,
                "{tag}: journal must clear after verified recovery"
            );

            let final_bytes = fs::read(&out_path).unwrap();
            assert!(
                !final_bytes.windows(4).any(|w| w == b"moof"),
                "{tag}: recovered Basic MP4 must be finalized without moof boxes"
            );
            let tracks = crate::media_pipeline::mp4::read_tracks(&out_path).unwrap();
            assert!(
                tracks.iter().any(|t| t.is_video() && !t.sizes.is_empty()),
                "{tag}: missing recovered video track"
            );
            let audio: Vec<_> = tracks.iter().filter(|t| t.is_audio()).collect();
            assert_eq!(audio.len(), audio_tracks, "{tag}: recovered audio track count");
            assert!(audio.iter().all(|t| !t.sizes.is_empty()), "{tag}: empty recovered audio");
        }
    }

    #[test]
    fn basic_container_options_rejects_nyquist_speech_boost_settings() {
        let reg = crate::settings_registry::SettingsRegistry::new();
        let err = match build_basic_container_options(
            crate::container_recording::RecordingContainer::Matroska,
            160,
            128,
            30,
            1_200,
            Some((16_000, 2)),
            true,
            EncoderPreference::Auto,
            "h264",
            "vbr",
            30,
            Some(&reg),
        ) {
            Ok(_) => panic!("16 kHz basic recording must reject default 8 kHz band_high_hz"),
            Err(err) => err,
        };
        assert!(err.contains("Nyquist"), "{err}");
    }

    #[test]
    fn basic_capture_honors_applied_profile_bframes_above_eight() {
        use crate::container_recording::{ContainerMediaSink, RecordingContainer};
        use crate::settings_registry::{SettingValue, SettingsRegistry};

        let dir = std::env::temp_dir().join(format!(
            "basic-capture-bframes-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        for expected_bframes in [9u8, 16, 255] {
            let mut reg = SettingsRegistry::new();
            reg.set_user("output.bframes", SettingValue::Int(i128::from(expected_bframes)))
                .unwrap();

            let opts = build_basic_container_options(
                RecordingContainer::Mp4,
                64,
                48,
                30,
                1_500,
                Some((48_000, 2)),
                true,
                EncoderPreference::Software,
                "h264",
                "vbr",
                30,
                Some(&reg),
            )
            .unwrap();
            assert_eq!(
                opts.bframes, expected_bframes,
                "Basic capture options must preserve applied bframes={expected_bframes}"
            );

            let out_path = dir.join(format!("basic-bf-{expected_bframes}.mp4"));
            let mut sink = ContainerMediaSink::create(&out_path, opts).unwrap();
            assert_eq!(sink.configured_bframes(), expected_bframes);
            assert_eq!(sink.h264_bframes(), Some(expected_bframes));
            let frame = vec![96u8; 64 * 48 * 4];
            sink.push_bgra(&frame).unwrap();
            sink.finish_with_report().unwrap();
            assert!(out_path.is_file());
        }

        // Values outside the u8 encoder field range fail at save/registry validation time
        // instead of waiting until capture time or silently clamping.
        let mut bad_reg = SettingsRegistry::new();
        let reg_err = bad_reg
            .set_user("output.bframes", SettingValue::Int(256))
            .expect_err("output.bframes=256 exceeds u8 storage and must fail at save time")
            .to_string();
        assert!(
            reg_err.contains("output.bframes") || reg_err.contains("255"),
            "{reg_err}"
        );

        let mut bad_engine = EngineSettings::default();
        bad_engine.basic.bframes = 256;
        let engine_err = bad_engine
            .validate()
            .expect_err("EngineSettings::validate must reject bframes > u8::MAX");
        assert!(engine_err.contains("255"), "{engine_err}");

        let _ = fs::remove_dir_all(&dir);
    }
}
