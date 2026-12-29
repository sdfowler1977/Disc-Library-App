//! The live picture a projector shows.
//!
//! The feed reads the studio's persisted scene collection (`capture-scenes`,
//! `SceneSet`), renders scenes and layers through the product's own studio
//! compositor (`screen_capture::studio::compositor::render_scene`), and
//! returns the frame the chosen target names: the program, the preview, a
//! scene, a source or the multiview.
//!
//! Live capture handles (displays, windows, SRT listeners, network streams,
//! and WHEP feeds) are opened once per `(SourceKind, spec.id)` and reused
//! across ticks without per-frame teardown, while `SceneSet` is cached in
//! memory keyed by its content stamp. Unavailable or unsupported live sources
//! report explicit errors rather than silently dropping to black frames.

use crate::disc::R;
use crate::projector_window::{projector_worker_count, run_row_bands, ProjectorPicture};
use crate::screen_capture::basic::capture_dimensions;
use crate::screen_capture::frame::Frame as StudioFrame;
use crate::screen_capture::studio::compositor::render_scene;
use crate::screen_capture::studio::recorder::DisplaySource;
use crate::screen_capture::studio::scene::{Layer, Scene, SceneSet, SourceSpec};
use crate::screen_capture::studio::sources::{
    BrowserFrameSource, FrameSource, ImageFrameSource, NetworkStreamFrameSource, SourceKind,
    SrtFrameSource, WebPageFrameSource,
};
use crate::screen_capture::studio::stream::{Endpoint, SrtStreamSource};
use crate::screen_capture::studio::whep::{parse_source_target, WhepFrameSource, WhepSourceTarget};
use disc_os_ffi::capture_devices::{self as devices, CaptureRect, MonitorInfo, WindowInfo};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::net::ToSocketAddrs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use crate::screen_capture::studio::recorder::parse_color_source_bgra;

/// Swap R and B channels (BGRA <-> RGBA) across bounded multicore CPU workers.
fn swap_rb_with_workers(src: &[u8], workers: usize) -> Vec<u8> {
    let pixels = src.len() / 4;
    let total = pixels * 4;
    let mut dst = vec![0u8; total];
    let effective = workers.max(1).min(pixels.max(1));
    if effective <= 1 {
        for (out, px) in dst.chunks_exact_mut(4).zip(src[..total].chunks_exact(4)) {
            out[0] = px[2];
            out[1] = px[1];
            out[2] = px[0];
            out[3] = px[3];
        }
        return dst;
    }
    let chunk_pixels = pixels.div_ceil(effective);
    let chunk_bytes = chunk_pixels * 4;
    thread::scope(|scope| {
        for (dst_band, src_band) in dst
            .chunks_mut(chunk_bytes)
            .zip(src[..total].chunks(chunk_bytes))
        {
            scope.spawn(move || {
                for (out, px) in dst_band.chunks_exact_mut(4).zip(src_band.chunks_exact(4)) {
                    out[0] = px[2];
                    out[1] = px[1];
                    out[2] = px[0];
                    out[3] = px[3];
                }
            });
        }
    });
    dst
}

/// Convert a studio BGRA frame into RGBA bytes using bounded multicore CPU workers.
fn bgra_to_rgba(bgra: &[u8]) -> Vec<u8> {
    let pixels = bgra.len() / 4;
    let workers = projector_worker_count(pixels.div_ceil(256), pixels);
    swap_rb_with_workers(bgra, workers)
}

/// Convert an RGBA frame into studio BGRA bytes using bounded multicore CPU workers.
fn rgba_to_bgra(rgba: &[u8]) -> Vec<u8> {
    bgra_to_rgba(rgba)
}

/// Resize an RGBA buffer to `(dst_w, dst_h)` across bounded multicore row bands.
fn resize_rgba(src: &[u8], src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> R<Vec<u8>> {
    let pixels = (dst_w as usize).saturating_mul(dst_h as usize);
    let workers = projector_worker_count(dst_h as usize, pixels);
    resize_rgba_with_workers(src, src_w, src_h, dst_w, dst_h, workers)
}

fn resize_rgba_with_workers(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    workers: usize,
) -> R<Vec<u8>> {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return Err("projector frame dimensions must be positive".to_owned());
    }
    if src_w == dst_w && src_h == dst_h {
        return Ok(src.to_vec());
    }
    let area = (dst_w as usize)
        .checked_mul(dst_h as usize)
        .and_then(|p| p.checked_mul(4))
        .ok_or_else(|| "projector resize dimensions overflow".to_owned())?;
    let mut out = vec![0u8; area];
    let src_row_bytes = src_w as usize * 4;
    let dst_row_bytes = dst_w as usize * 4;
    run_row_bands(
        &mut out,
        dst_row_bytes,
        dst_h as usize,
        workers,
        |start_y, band| {
            for (local_y, dst_row) in band.chunks_exact_mut(dst_row_bytes).enumerate() {
                let y = start_y + local_y;
                let sy = ((y as u64 * u64::from(src_h)) / u64::from(dst_h)) as usize;
                let sy = sy.min(src_h as usize - 1);
                let src_row = &src[sy * src_row_bytes..(sy + 1) * src_row_bytes];
                for x in 0..dst_w as usize {
                    let sx = ((x as u64 * u64::from(src_w)) / u64::from(dst_w)) as usize;
                    let sx = sx.min(src_w as usize - 1);
                    let s = sx * 4;
                    let d = x * 4;
                    dst_row[d..d + 4].copy_from_slice(&src_row[s..s + 4]);
                }
            }
        },
    );
    Ok(out)
}

/// Strip an optional `monitor:` or `display:` prefix from a display specifier.
fn strip_monitor_prefix(s: &str) -> &str {
    let trimmed = s.trim();
    trimmed
        .strip_prefix("monitor:")
        .or_else(|| trimmed.strip_prefix("display:"))
        .unwrap_or(trimmed)
}

/// Compute the capture rectangle for one enumerated monitor.
fn monitor_capture_rect(monitor: &MonitorInfo, dpi_aware: bool) -> R<CaptureRect> {
    let (pw, ph) = capture_dimensions(monitor, dpi_aware);
    let rect = CaptureRect::new(monitor.bounds.x, monitor.bounds.y, pw, ph).even();
    if rect.width < 2 || rect.height < 2 {
        return Err("The display region is too small to project".into());
    }
    Ok(rect)
}

/// Resolve a `SourceKind::Screen` `spec.id` against enumerated monitors.
///
/// Honors primary/default (`""`, `"screen"`, `"display"`, `"primary"`),
/// virtual desktop union (`"all"`), explicit indices (`"monitor:1"`, `"1"`),
/// stable display ids/names (`"DP-2"`, `"HDMI-A-1"`), and explicit capture
/// rects (`"x,y,w,h"`). Returns an honest error when a named display does not
/// match any enumerated monitor.
fn resolve_screen_rect_from_monitors(
    id: &str,
    monitors: &[MonitorInfo],
    dpi_aware: bool,
) -> R<CaptureRect> {
    let trimmed = id.trim();
    let lower = trimmed.to_ascii_lowercase();

    // Explicit `x,y,w,h` region coordinates.
    let parts: Vec<&str> = trimmed.split(',').collect();
    if parts.len() == 4 {
        if let (Ok(x), Ok(y), Ok(w), Ok(h)) = (
            parts[0].trim().parse::<i32>(),
            parts[1].trim().parse::<i32>(),
            parts[2].trim().parse::<u32>(),
            parts[3].trim().parse::<u32>(),
        ) {
            let rect = CaptureRect::new(x, y, w, h).even();
            if rect.width < 2 || rect.height < 2 {
                return Err(format!("screen source '{id}' region is too small"));
            }
            return Ok(rect);
        }
    }

    if monitors.is_empty() {
        return Err("No display reports a capture region".into());
    }

    if trimmed.is_empty()
        || matches!(
            lower.as_str(),
            "screen" | "display" | "primary" | "monitor:primary" | "display:primary"
        )
    {
        let monitor = monitors
            .iter()
            .find(|m| m.primary)
            .or_else(|| monitors.first())
            .ok_or("No display reports a capture region")?;
        return monitor_capture_rect(monitor, dpi_aware);
    }

    if matches!(lower.as_str(), "all" | "virtual") {
        let mut min_x = i32::MAX;
        let mut min_y = i32::MAX;
        let mut max_x = i32::MIN;
        let mut max_y = i32::MIN;
        for m in monitors {
            let r = monitor_capture_rect(m, dpi_aware)?;
            min_x = min_x.min(r.x);
            min_y = min_y.min(r.y);
            max_x = max_x.max(r.x.saturating_add(r.width as i32));
            max_y = max_y.max(r.y.saturating_add(r.height as i32));
        }
        let rect = CaptureRect::new(
            min_x,
            min_y,
            max_x.saturating_sub(min_x).max(2) as u32,
            max_y.saturating_sub(min_y).max(2) as u32,
        )
        .even();
        return Ok(rect);
    }

    let stripped = strip_monitor_prefix(trimmed);
    if let Ok(index) = stripped.parse::<usize>() {
        let monitor = monitors.get(index).ok_or_else(|| {
            format!(
                "screen source '{id}' index {index} is out of range ({} enumerated displays)",
                monitors.len()
            )
        })?;
        return monitor_capture_rect(monitor, dpi_aware);
    }

    if let Some(monitor) = monitors.iter().find(|m| {
        m.id.eq_ignore_ascii_case(trimmed)
            || strip_monitor_prefix(&m.id).eq_ignore_ascii_case(stripped)
            || m.name.eq_ignore_ascii_case(trimmed)
            || m.name.eq_ignore_ascii_case(stripped)
    }) {
        return monitor_capture_rect(monitor, dpi_aware);
    }

    Err(format!(
        "screen source '{id}' did not match any enumerated display"
    ))
}

/// Resolve a live `SourceKind::Screen` specifier on this host.
fn resolve_screen_rect(id: &str) -> R<CaptureRect> {
    let dpi_aware = devices::set_dpi_awareness();
    let monitors = devices::enumerate_monitors();
    resolve_screen_rect_from_monitors(id, &monitors, dpi_aware)
}

/// Parse a window identifier token (decimal or `0x`-prefixed hex) into a `u64`.
fn parse_window_id(text: &str) -> Option<u64> {
    let trimmed = text.trim();
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        u64::from_str_radix(hex, 16).ok()
    } else {
        trimmed.parse::<u64>().ok()
    }
}

/// Resolve a `SourceKind::Window` `spec.id` against enumerated windows.
fn resolve_window_rect_from_windows(id: &str, windows: &[WindowInfo]) -> R<CaptureRect> {
    let trimmed = id.trim();
    let needle = trimmed.strip_prefix("window:").unwrap_or(trimmed).trim();
    let needle_id = parse_window_id(needle);
    let needle_lower = needle.to_ascii_lowercase();
    let matched = needle_id
        .and_then(|wid| windows.iter().find(|w| w.id == wid))
        .or_else(|| {
            windows
                .iter()
                .find(|w| w.title.eq_ignore_ascii_case(needle))
        })
        .or_else(|| {
            windows.iter().find(|w| {
                !needle_lower.is_empty() && w.title.to_ascii_lowercase().contains(&needle_lower)
            })
        })
        .ok_or_else(|| format!("window source '{id}' is unavailable: no matching window found"))?;
    let rect = matched.bounds.even();
    if rect.width < 2 || rect.height < 2 {
        return Err(format!("window source '{id}' has an empty capture region"));
    }
    Ok(rect)
}

/// Resolve a live `SourceKind::Window` specifier on this host.
fn resolve_window_rect(id: &str) -> R<CaptureRect> {
    let trimmed = id.trim();
    let windows = devices::enumerate_windows();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("window") {
        if let Some((_, active_title)) = devices::active_window_info() {
            if !active_title.is_empty() {
                if let Ok(rect) = resolve_window_rect_from_windows(&active_title, &windows) {
                    return Ok(rect);
                }
            }
        }
        return DisplaySource::primary_display();
    }
    resolve_window_rect_from_windows(trimmed, &windows)
}

/// Stable cache key for one live capture source handle.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct SourceKey {
    kind: &'static str,
    id: String,
}

impl SourceKey {
    fn from_spec(spec: &SourceSpec) -> Self {
        Self {
            kind: spec.kind.name(),
            id: spec.id.clone(),
        }
    }
}

/// Whether `kind` represents a live capture source that should be polled at
/// studio frame cadence and backed by a persistent handle.
fn is_live_capture_kind(kind: SourceKind) -> bool {
    matches!(
        kind,
        SourceKind::Screen
            | SourceKind::Window
            | SourceKind::GameCapture
            | SourceKind::Camera
            | SourceKind::Sdi
            | SourceKind::Srt
            | SourceKind::NetworkStream
            | SourceKind::WhepStream
            | SourceKind::Browser
            | SourceKind::WebPage
    )
}

/// A persistent live source handle kept open across projector ticks so display
/// sessions, SRT listeners, network decoders, and WHEP viewers are never torn
/// down and recreated per frame.
struct LiveHandle {
    source: Box<dyn FrameSource>,
    stop: Option<Arc<AtomicBool>>,
    capture_rect: Option<CaptureRect>,
}

impl Drop for LiveHandle {
    fn drop(&mut self) {
        if let Some(stop) = &self.stop {
            stop.store(true, Ordering::Relaxed);
        }
    }
}

/// The live picture a projector shows, backed by the studio's `SceneSet` and
/// persistent per-source capture handles.
pub struct ProjectorFeed {
    scenes: SceneSet,
    scene_stamp: Option<(u64, u64)>,
    live_handles: HashMap<SourceKey, LiveHandle>,
    live_frames: HashMap<SourceKey, StudioFrame>,
    source_errors: HashMap<SourceKey, String>,
    media_cache: HashMap<String, StudioFrame>,
}

impl ProjectorFeed {
    /// Load the studio's persisted `SceneSet` (`capture-scenes`).
    pub fn load() -> R<ProjectorFeed> {
        let stamp = Self::scene_file_stamp();
        let scenes = SceneSet::load()?;
        Ok(ProjectorFeed {
            scenes,
            scene_stamp: stamp,
            live_handles: HashMap::new(),
            live_frames: HashMap::new(),
            source_errors: HashMap::new(),
            media_cache: HashMap::new(),
        })
    }

    /// Render a consistent scene snapshot for a preview or projector.
    pub(crate) fn from_scenes(scenes: SceneSet, stamp: Option<(u64, u64)>) -> ProjectorFeed {
        ProjectorFeed {
            scenes,
            scene_stamp: stamp,
            live_handles: HashMap::new(),
            live_frames: HashMap::new(),
            source_errors: HashMap::new(),
            media_cache: HashMap::new(),
        }
    }

    /// Whether the studio keeps a scene collection the feed can draw.
    pub fn show_exists() -> bool {
        SceneSet::path().is_file()
    }

    /// Content length and 64-bit FNV-1a digest of the persisted studio scene file,
    /// used by the live projector refresh loop to detect scene edits and switches
    /// reliably even when two switches happen inside a single coarse mtime tick.
    pub fn scene_file_stamp() -> Option<(u64, u64)> {
        let bytes = fs::read(SceneSet::path()).ok()?;
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for &byte in &bytes {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        Some((bytes.len() as u64, hash))
    }

    /// Synchronize the in-memory `SceneSet` with `capture-scenes` only when
    /// `stamp` differs from the cached stamp, preserving still-referenced live
    /// capture handles across scene edits and switches.
    pub fn sync_scenes(&mut self, stamp: Option<(u64, u64)>) -> R<bool> {
        if self.scene_stamp == stamp {
            return Ok(false);
        }
        let scenes = SceneSet::load()?;
        self.replace_scenes(scenes, stamp);
        Ok(true)
    }

    /// Replace the cached `SceneSet` and prune capture handles and media cache
    /// entries no longer referenced by any visible layer, keeping active
    /// handles alive across transitions.
    fn replace_scenes(&mut self, scenes: SceneSet, stamp: Option<(u64, u64)>) {
        self.scenes = scenes;
        self.scene_stamp = stamp;
        let mut active_keys: HashSet<SourceKey> = HashSet::new();
        let mut active_media: HashSet<String> = HashSet::new();
        for scene in &self.scenes.scenes {
            for layer in &scene.layers {
                if !layer.visible {
                    continue;
                }
                if is_live_capture_kind(layer.source.kind) {
                    active_keys.insert(SourceKey::from_spec(&layer.source));
                } else if layer.source.kind == SourceKind::MediaFile {
                    active_media.insert(layer.source.id.clone());
                }
            }
        }
        self.live_handles.retain(|k, _| active_keys.contains(k));
        self.live_frames.retain(|k, _| active_keys.contains(k));
        self.source_errors.retain(|k, _| active_keys.contains(k));
        self.media_cache.retain(|k, _| active_media.contains(k));
    }

    /// Whether any visible layer in the loaded scenes uses a live capture source
    /// that should be polled continuously even when `capture-scenes` has not changed.
    pub fn has_live_capture_sources(&self) -> bool {
        self.scenes.scenes.iter().any(|scene| {
            scene
                .layers
                .iter()
                .any(|layer| layer.visible && is_live_capture_kind(layer.source.kind))
        })
    }

    /// Whether the named projector target (`program`, `preview`, `multiview`,
    /// `scene:<name>`, `source:<name>`) references at least one live capture source.
    pub fn has_live_capture_for_target(&self, target: &str) -> bool {
        self.live_specs_for_target(target)
            .into_iter()
            .any(|spec| is_live_capture_kind(spec.kind))
    }

    /// The names of the scenes in the studio scene collection.
    pub fn scene_names(&self) -> Vec<String> {
        self.scenes
            .scenes
            .iter()
            .map(|scene| scene.name.clone())
            .collect()
    }

    /// Collect all visible live capture `SourceSpec`s referenced by `target`.
    fn live_specs_for_target(&self, target: &str) -> Vec<SourceSpec> {
        let collect_scene = |scene: &Scene, out: &mut Vec<SourceSpec>| {
            for layer in &scene.layers {
                if layer.visible && is_live_capture_kind(layer.source.kind) {
                    out.push(layer.source.clone());
                }
            }
        };
        let mut out = Vec::new();
        match target {
            "program" => {
                if let Some(scene) = self.scenes.active_scene() {
                    collect_scene(scene, &mut out);
                }
            }
            "preview" => {
                if !self.scenes.scenes.is_empty() {
                    let idx = if self.scenes.scenes.len() > 1 {
                        (self.scenes.active + 1) % self.scenes.scenes.len()
                    } else {
                        self.scenes.active
                    };
                    collect_scene(&self.scenes.scenes[idx], &mut out);
                }
            }
            "multiview" => {
                for scene in &self.scenes.scenes {
                    collect_scene(scene, &mut out);
                }
            }
            other => {
                if let Some(name) = other.strip_prefix("scene:") {
                    if let Some(scene) = self.scenes.scenes.iter().find(|s| s.name == name) {
                        collect_scene(scene, &mut out);
                    }
                } else if let Some(name) = other.strip_prefix("source:") {
                    if let Some(layer) = self.scenes.scenes.iter().find_map(|scene| {
                        scene
                            .layers
                            .iter()
                            .find(|layer| layer.name == name || layer.source.id == name)
                    }) {
                        if is_live_capture_kind(layer.source.kind) {
                            out.push(layer.source.clone());
                        }
                    }
                }
            }
        }
        out
    }

    /// Open a persistent capture handle for one live `SourceSpec`.
    fn open_live_handle(&self, spec: &SourceSpec) -> R<LiveHandle> {
        match spec.kind {
            SourceKind::Screen => {
                let rect = resolve_screen_rect(&spec.id)?;
                let clock: Arc<AtomicU64> = Arc::new(AtomicU64::new(0));
                Ok(LiveHandle {
                    source: Box::new(DisplaySource::new(rect, clock)),
                    stop: None,
                    capture_rect: Some(rect),
                })
            }
            SourceKind::Window => {
                let rect = resolve_window_rect(&spec.id)?;
                let clock: Arc<AtomicU64> = Arc::new(AtomicU64::new(0));
                Ok(LiveHandle {
                    source: Box::new(DisplaySource::new(rect, clock)),
                    stop: None,
                    capture_rect: Some(rect),
                })
            }
            SourceKind::GameCapture => {
                let runtime_reg = crate::engine_cli::runtime_settings().ok();
                let preferences = crate::game_capture::Preferences::from_spec_with_settings(
                    &spec.id,
                    runtime_reg.as_ref(),
                );
                let clock: Arc<AtomicU64> = Arc::new(AtomicU64::new(0));
                let source: Box<dyn FrameSource> =
                    match crate::game_capture::source::GameCaptureSource::open(
                        preferences.clone(),
                        clock,
                    ) {
                        Ok(src) => Box::new(src),
                        Err(reason) => {
                            if !preferences.fallback {
                                return Err(reason);
                            }
                            let fallback_cfg = preferences.to_fallback_config(&spec.id);
                            Box::new(
                                crate::screen_capture::studio::scene_sources::GameCaptureFrameSource::new(
                                    fallback_cfg,
                                ),
                            )
                        }
                    };
                Ok(LiveHandle {
                    source,
                    stop: None,
                    capture_rect: None,
                })
            }
            SourceKind::Browser => {
                let stop = Arc::new(AtomicBool::new(false));
                let src =
                    crate::screen_capture::studio::scene_sources::BrowserFrameSource::open_spec(
                        &spec.id,
                        1280,
                        720,
                        stop.clone(),
                    )?;
                Ok(LiveHandle {
                    source: Box::new(src),
                    stop: Some(stop),
                    capture_rect: None,
                })
            }
            SourceKind::Srt => {
                let endpoint = Endpoint::parse(&spec.id)?;
                let Endpoint::Srt { host, port, .. } = endpoint else {
                    return Err(format!(
                        "SRT source '{}' requires an srt:// endpoint",
                        spec.id
                    ));
                };
                let bind = (host.as_str(), port)
                    .to_socket_addrs()
                    .map_err(|err| format!("resolve SRT source '{}': {err}", spec.id))?
                    .next()
                    .ok_or_else(|| {
                        format!("SRT source '{}' resolved no socket address", spec.id)
                    })?;
                let passphrase = crate::engine_cli::stream_passphrase()?.unwrap_or_default();
                let stream = SrtStreamSource::open_listener_async(
                    bind,
                    &passphrase,
                    Duration::from_secs(30),
                )?;
                Ok(LiveHandle {
                    source: Box::new(SrtFrameSource::new(stream)),
                    stop: None,
                    capture_rect: None,
                })
            }
            SourceKind::NetworkStream => {
                let stop = Arc::new(AtomicBool::new(false));
                let src = NetworkStreamFrameSource::connect(&spec.id, stop.clone())?;
                Ok(LiveHandle {
                    source: Box::new(src),
                    stop: Some(stop),
                    capture_rect: None,
                })
            }
            SourceKind::WhepStream => {
                let stop = Arc::new(AtomicBool::new(false));
                let src = match parse_source_target(&spec.id)? {
                    WhepSourceTarget::Local { endpoint, resource } => {
                        WhepFrameSource::connect(&endpoint, &resource, stop.clone())?
                    }
                    WhepSourceTarget::RemoteUrl(url) => {
                        WhepFrameSource::connect_url(&url, None, stop.clone())?
                    }
                };
                Ok(LiveHandle {
                    source: Box::new(src),
                    stop: Some(stop),
                    capture_rect: None,
                })
            }
            SourceKind::WebPage => {
                let registry = crate::engine_cli::runtime_settings().ok();
                let request =
                    crate::web_page::scene_source_request(&spec.id, 0, 0, registry.as_ref())?;
                let clock: Arc<AtomicU64> = Arc::new(AtomicU64::new(0));
                Ok(LiveHandle {
                    source: Box::new(WebPageFrameSource::open(request, clock)?),
                    stop: None,
                    capture_rect: None,
                })
            }
            SourceKind::Camera => {
                let cameras = devices::list_cameras();
                let target_idx = spec
                    .id
                    .trim()
                    .strip_prefix("camera:")
                    .and_then(|s| s.parse::<u32>().ok());
                let matched = cameras.iter().find(|c| {
                    target_idx.is_some_and(|idx| c.index == idx)
                        || c.name.eq_ignore_ascii_case(spec.id.trim())
                });
                match matched {
                    Some(cam) => Err(format!(
                        "camera source '{}' ({}) live frame capture is unavailable on this host",
                        spec.id, cam.name
                    )),
                    None => Err(format!(
                        "camera source '{}' is unavailable: no matching camera device found on this host",
                        spec.id
                    )),
                }
            }
            SourceKind::Sdi => {
                let settings = crate::screen_capture::config::EngineSettings::load();
                let reg = crate::engine_cli::runtime_settings().ok();
                let mut cfg = crate::screen_capture::studio::sdi::SdiSourceConfig::from_settings_and_registry(
                    &settings.studio,
                    reg.as_ref(),
                )?;
                cfg.apply_source_id(&spec.id)?;
                let src = crate::screen_capture::studio::sdi::SdiFrameSource::open(&cfg)?;
                Ok(LiveHandle {
                    source: Box::new(src),
                    stop: None,
                    capture_rect: None,
                })
            }
            other => Err(format!(
                "source kind '{}' is not a live video capture source",
                other.name()
            )),
        }
    }

    /// Pull one fresh frame from one live `SourceSpec`, opening or reusing its
    /// persistent capture handle keyed by `(kind, spec.id)`.
    fn poll_live_spec(&mut self, spec: &SourceSpec) {
        let key = SourceKey::from_spec(spec);
        // For window sources, refresh the target window bounds only if it moved/resized.
        if spec.kind == SourceKind::Window && self.live_handles.contains_key(&key) {
            match resolve_window_rect(&spec.id) {
                Ok(rect) => {
                    let needs_reopen = self
                        .live_handles
                        .get(&key)
                        .is_some_and(|h| h.capture_rect != Some(rect));
                    if needs_reopen {
                        let clock: Arc<AtomicU64> = Arc::new(AtomicU64::new(0));
                        self.live_handles.insert(
                            key.clone(),
                            LiveHandle {
                                source: Box::new(DisplaySource::new(rect, clock)),
                                stop: None,
                                capture_rect: Some(rect),
                            },
                        );
                    }
                }
                Err(err) => {
                    self.live_handles.remove(&key);
                    self.live_frames.remove(&key);
                    self.source_errors.insert(key, err);
                    return;
                }
            }
        }
        if !self.live_handles.contains_key(&key) {
            match self.open_live_handle(spec) {
                Ok(handle) => {
                    self.live_handles.insert(key.clone(), handle);
                }
                Err(err) => {
                    self.live_frames.remove(&key);
                    self.source_errors.insert(key, err);
                    return;
                }
            }
        }
        if let Some(handle) = self.live_handles.get_mut(&key) {
            match handle.source.read_frame() {
                Ok(Some(frame)) => {
                    self.source_errors.remove(&key);
                    self.live_frames.insert(key, frame);
                }
                Ok(None) => {
                    self.source_errors.remove(&key);
                }
                Err(err) => {
                    self.source_errors.insert(key, err);
                }
            }
        }
    }

    /// Capture one fresh frame for each live source referenced by `targets`,
    /// reusing persistent capture handles across ticks.
    pub fn refresh_live_targets(&mut self, targets: &[String]) {
        let mut seen: HashSet<SourceKey> = HashSet::new();
        let mut specs: Vec<SourceSpec> = Vec::new();
        for target in targets {
            for spec in self.live_specs_for_target(target) {
                let key = SourceKey::from_spec(&spec);
                if seen.insert(key) {
                    specs.push(spec);
                }
            }
        }
        for spec in &specs {
            self.poll_live_spec(spec);
        }
    }

    /// Render the requested target into an RGBA `ProjectorPicture` at the scene's
    /// native resolution so callers can apply aspect-preserving framing, safe guides,
    /// and badges consistently between live windows and rendered frames.
    pub fn raw_picture_for(&mut self, target: &str) -> R<ProjectorPicture> {
        let bgra_frame = self.frame_for(target)?;
        let rgba = bgra_to_rgba(&bgra_frame.bgra);
        Ok(ProjectorPicture {
            width: bgra_frame.width,
            height: bgra_frame.height,
            rgba,
        })
    }

    /// Render one studio target (`program`, `preview`, `multiview`, `scene:<name>`, `source:<name>`).
    pub(crate) fn frame_for(&mut self, target: &str) -> R<StudioFrame> {
        match target {
            "program" => {
                let scene = self
                    .scenes
                    .active_scene()
                    .cloned()
                    .ok_or_else(|| "the studio holds no active scene".to_owned())?;
                self.render_one_scene(&scene)
            }
            "preview" => {
                if self.scenes.scenes.is_empty() {
                    return Err("the studio holds no preview scene".to_owned());
                }
                let idx = if self.scenes.scenes.len() > 1 {
                    (self.scenes.active + 1) % self.scenes.scenes.len()
                } else {
                    self.scenes.active
                };
                let scene = self.scenes.scenes[idx].clone();
                self.render_one_scene(&scene)
            }
            "multiview" => self.multiview(),
            other => {
                if let Some(name) = other.strip_prefix("scene:") {
                    let scene = self
                        .scenes
                        .scenes
                        .iter()
                        .find(|scene| scene.name == name)
                        .cloned()
                        .ok_or_else(|| format!("the studio holds no scene named '{name}'"))?;
                    self.render_one_scene(&scene)
                } else if let Some(name) = other.strip_prefix("source:") {
                    self.source_frame(name)
                } else {
                    Err(format!("the projector target '{other}' names nothing"))
                }
            }
        }
    }

    fn resolve_source(
        &mut self,
        spec: &SourceSpec,
        canvas_w: u32,
        canvas_h: u32,
    ) -> R<Option<StudioFrame>> {
        match spec.kind {
            SourceKind::Color => Ok(Some(StudioFrame::solid(
                parse_color_source_bgra(&spec.id),
                canvas_w,
                canvas_h,
                0,
            ))),
            SourceKind::Microphone
            | SourceKind::AudioInput
            | SourceKind::AudioOutput
            | SourceKind::ApplicationAudio => {
                // Audio-only source contributes no video pixels to the canvas.
                Ok(None)
            }
            SourceKind::Image | SourceKind::ImageSlideshow => {
                if let Some(cached) = self.media_cache.get(&spec.id) {
                    return Ok(Some(cached.clone()));
                }
                let frame =
                    match crate::screen_capture::studio::scene_sources::ImageFrameSource::open_spec(
                        &spec.id,
                    ) {
                        Ok(mut src) => src.read_frame()?,
                        Err(spec_err) => {
                            let path = Path::new(
                                spec.id.strip_prefix("image:").unwrap_or(&spec.id).trim(),
                            );
                            match ImageFrameSource::open(path) {
                                Ok(mut src) => src.read_frame()?,
                                Err(_) => return Err(spec_err),
                            }
                        }
                    };
                if let Some(frame) = frame {
                    self.media_cache.insert(spec.id.clone(), frame.clone());
                    return Ok(Some(frame));
                }
                Ok(None)
            }
            SourceKind::Text => {
                let mut src =
                    crate::screen_capture::studio::scene_sources::TextFrameSource::from_spec(
                        &spec.id, canvas_w, canvas_h,
                    );
                src.read_frame()
            }
            SourceKind::Browser => {
                let mut src = BrowserFrameSource::from_spec_id(&spec.id, canvas_w, canvas_h)?;
                src.read_frame()
            }
            SourceKind::NestedScene | SourceKind::Group => {
                // Nested scenes and groups are composed by the scene graph; standalone fallback yields transparent frame.
                Ok(None)
            }
            SourceKind::MediaFile => {
                if let Some(cached) = self.media_cache.get(&spec.id) {
                    return Ok(Some(cached.clone()));
                }
                let path = Path::new(&spec.id);
                if !path.is_file() {
                    return Err(format!("media source '{}' does not exist", spec.id));
                }
                let pic_err = match crate::output_projector::decode_picture_for_feed(path) {
                    Ok(picture) => {
                        let bgra = rgba_to_bgra(&picture.rgba);
                        let frame = StudioFrame::from_bgra(picture.width, picture.height, 0, bgra)?;
                        self.media_cache.insert(spec.id.clone(), frame.clone());
                        return Ok(Some(frame));
                    }
                    Err(err) => err,
                };
                match crate::footage::read(path) {
                    Ok(clip) => {
                        let rgb = clip.frames.first().ok_or_else(|| {
                            format!("media source '{}' contains no video frames", spec.id)
                        })?;
                        let mut bgra = Vec::with_capacity(clip.width * clip.height * 4);
                        for px in rgb.chunks_exact(3) {
                            bgra.extend_from_slice(&[px[2], px[1], px[0], 255]);
                        }
                        let frame = StudioFrame::from_bgra(
                            clip.width as u32,
                            clip.height as u32,
                            0,
                            bgra,
                        )?;
                        self.media_cache.insert(spec.id.clone(), frame.clone());
                        Ok(Some(frame))
                    }
                    Err(clip_err) => Err(format!(
                        "media source '{}' could not be decoded (image: {pic_err}; clip: {clip_err})",
                        spec.id
                    )),
                }
            }
            kind if is_live_capture_kind(kind) => {
                let key = SourceKey::from_spec(spec);
                if let Some(frame) = self.live_frames.get(&key) {
                    return Ok(Some(frame.clone()));
                }
                if let Some(err) = self.source_errors.get(&key) {
                    return Err(err.clone());
                }
                self.poll_live_spec(spec);
                if let Some(frame) = self.live_frames.get(&key) {
                    return Ok(Some(frame.clone()));
                }
                if let Some(err) = self.source_errors.get(&key) {
                    return Err(err.clone());
                }
                // An open async listener/receiver (SRT, NetworkStream, WHEP) with
                // no error yet is legitimately waiting for its first video frame.
                Ok(None)
            }
            _ => Err(format!(
                "source '{}' ({}) is unsupported by the projector feed",
                spec.id,
                spec.kind.name()
            )),
        }
    }

    fn render_one_scene(&mut self, scene: &Scene) -> R<StudioFrame> {
        let w = scene.width.max(2);
        let h = scene.height.max(2);
        let mut resolver = |spec: &SourceSpec| self.resolve_source(spec, w, h);
        render_scene(scene, 0, &mut resolver)
    }

    fn source_frame(&mut self, name: &str) -> R<StudioFrame> {
        let found: Option<(u32, u32, Layer)> = self.scenes.scenes.iter().find_map(|scene| {
            scene
                .layers
                .iter()
                .find(|layer| layer.name == name || layer.source.id == name)
                .cloned()
                .map(|layer| (scene.width, scene.height, layer))
        });
        let (w, h, mut layer) =
            found.ok_or_else(|| format!("the studio holds no source named '{name}'"))?;
        layer.visible = true;
        layer.transform.x = 0;
        layer.transform.y = 0;
        layer.transform.width = w;
        layer.transform.height = h;
        let mut solo = Scene::new(name, w, h);
        solo.layers.push(layer);
        self.render_one_scene(&solo)
    }

    fn multiview(&mut self) -> R<StudioFrame> {
        let scenes = self.scenes.scenes.clone();
        if scenes.is_empty() {
            return Err("the studio holds no scene to show side by side".to_owned());
        }
        let canvas_w = scenes[0].width.max(2);
        let canvas_h = scenes[0].height.max(2);
        let count = scenes.len() as u32;
        let columns = (count as f32).sqrt().ceil() as u32;
        let rows = count.div_ceil(columns);
        let cell_w = (canvas_w / columns).max(1);
        let cell_h = (canvas_h / rows).max(1);
        let mut canvas = StudioFrame::solid([0, 0, 0, 255], canvas_w, canvas_h, 0);
        for (index, scene) in scenes.iter().enumerate() {
            let rendered = self.render_one_scene(scene)?;
            let rgba = bgra_to_rgba(&rendered.bgra);
            let cell_rgba = resize_rgba(&rgba, rendered.width, rendered.height, cell_w, cell_h)?;
            let cell_bgra = rgba_to_bgra(&cell_rgba);
            let col = index as u32 % columns;
            let row = index as u32 / columns;
            let left = (col * cell_w) as usize;
            let top = (row * cell_h) as usize;
            let cell_row_bytes = cell_w as usize * 4;
            let canvas_row_bytes = canvas_w as usize * 4;
            for line in 0..cell_h as usize {
                let dst_start = (top + line) * canvas_row_bytes + left * 4;
                let dst_end = dst_start + cell_row_bytes;
                if dst_end <= canvas.bgra.len() {
                    let src_start = line * cell_row_bytes;
                    canvas.bgra[dst_start..dst_end]
                        .copy_from_slice(&cell_bgra[src_start..src_start + cell_row_bytes]);
                }
            }
        }
        Ok(canvas)
    }
}

#[cfg(test)]
mod feed_unit_tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    struct CountingSource {
        reads: Arc<AtomicUsize>,
        color: [u8; 4],
    }

    impl FrameSource for CountingSource {
        fn read_frame(&mut self) -> R<Option<StudioFrame>> {
            let n = self.reads.fetch_add(1, Ordering::Relaxed) as u8;
            let mut c = self.color;
            c[0] = c[0].wrapping_add(n);
            Ok(Some(StudioFrame::solid(c, 16, 16, u64::from(n))))
        }
    }

    #[test]
    fn bgra_to_rgba_and_resize_rgba_multicore_match_single_worker() {
        let (sw, sh) = (320u32, 240u32);
        let mut bgra = Vec::with_capacity((sw * sh * 4) as usize);
        for y in 0..sh {
            for x in 0..sw {
                bgra.extend_from_slice(&[
                    ((x ^ y) & 0xff) as u8,
                    ((y * 7 + x) & 0xff) as u8,
                    ((x * 13 + y * 3) & 0xff) as u8,
                    255,
                ]);
            }
        }
        let rgba1 = swap_rb_with_workers(&bgra, 1);
        let rgba4 = swap_rb_with_workers(&bgra, 4);
        let rgba_auto = bgra_to_rgba(&bgra);
        assert_eq!(rgba1, rgba4);
        assert_eq!(rgba1, rgba_auto);

        let res1 = resize_rgba_with_workers(&rgba1, sw, sh, 512, 384, 1).unwrap();
        let res4 = resize_rgba_with_workers(&rgba1, sw, sh, 512, 384, 4).unwrap();
        let res_auto = resize_rgba(&rgba1, sw, sh, 512, 384).unwrap();
        assert_eq!(res1, res4);
        assert_eq!(res1, res_auto);
    }

    #[test]
    fn screen_and_window_source_resolution_honors_target_id_and_rejects_unknowns() {
        let monitors = vec![
            MonitorInfo {
                index: 0,
                id: "monitor:DP-1".into(),
                name: "DP-1".into(),
                bounds: CaptureRect::new(0, 0, 1920, 1080),
                primary: true,
                scale_percent: 100,
                dpi_x1000: 96_000,
            },
            MonitorInfo {
                index: 1,
                id: "monitor:HDMI-A-2".into(),
                name: "HDMI-A-2".into(),
                bounds: CaptureRect::new(-1280, 0, 1280, 720),
                primary: false,
                scale_percent: 100,
                dpi_x1000: 96_000,
            },
        ];
        assert_eq!(
            resolve_screen_rect_from_monitors("primary", &monitors, true).unwrap(),
            CaptureRect::new(0, 0, 1920, 1080)
        );
        assert_eq!(
            resolve_screen_rect_from_monitors("monitor:1", &monitors, true).unwrap(),
            CaptureRect::new(-1280, 0, 1280, 720)
        );
        assert_eq!(
            resolve_screen_rect_from_monitors("HDMI-A-2", &monitors, true).unwrap(),
            CaptureRect::new(-1280, 0, 1280, 720)
        );
        assert_eq!(
            resolve_screen_rect_from_monitors("all", &monitors, true).unwrap(),
            CaptureRect::new(-1280, 0, 3200, 1080)
        );
        assert_eq!(
            resolve_screen_rect_from_monitors("10,20,640,360", &monitors, true).unwrap(),
            CaptureRect::new(10, 20, 640, 360)
        );
        assert!(resolve_screen_rect_from_monitors("monitor:9", &monitors, true).is_err());
        assert!(resolve_screen_rect_from_monitors("DP-99", &monitors, true).is_err());

        let windows = vec![WindowInfo {
            id: 0x20_0001,
            title: "Studio Preview Window".into(),
            pid: 1234,
            bounds: CaptureRect::new(100, 50, 800, 450),
            visible: true,
            monitor_index: Some(0),
        }];
        assert_eq!(
            resolve_window_rect_from_windows("window:0x200001", &windows).unwrap(),
            CaptureRect::new(100, 50, 800, 450)
        );
        assert_eq!(
            resolve_window_rect_from_windows("studio preview", &windows).unwrap(),
            CaptureRect::new(100, 50, 800, 450)
        );
        assert!(resolve_window_rect_from_windows("NonExistentApp", &windows).is_err());
    }

    #[test]
    fn feed_reuses_persistent_live_handles_and_caches_scene_set_by_stamp() {
        let mut scene = Scene::new("LiveScreen", 16, 16);
        let spec = SourceSpec {
            kind: SourceKind::Screen,
            id: "monitor:0".into(),
        };
        scene
            .layers
            .push(Layer::full_canvas("Screen0", spec.clone(), 16, 16));
        let scenes = SceneSet {
            scenes: vec![scene],
            active: 0,
        };

        let mut feed = ProjectorFeed::from_scenes(scenes, Some((42, 0xdead_beef)));
        let reads = Arc::new(AtomicUsize::new(0));
        let key = SourceKey::from_spec(&spec);
        feed.live_handles.insert(
            key.clone(),
            LiveHandle {
                source: Box::new(CountingSource {
                    reads: reads.clone(),
                    color: [10, 20, 200, 255],
                }),
                stop: None,
                capture_rect: Some(CaptureRect::new(0, 0, 16, 16)),
            },
        );

        // Unchanged stamp performs zero disk reloads and keeps persistent handles intact.
        assert!(!feed.sync_scenes(Some((42, 0xdead_beef))).unwrap());
        assert_eq!(feed.live_handles.len(), 1);

        // Repeated ticks read from the same persistent handle without recreating it.
        feed.refresh_live_targets(&["program".to_owned()]);
        let f1 = feed.raw_picture_for("program").unwrap();
        feed.refresh_live_targets(&["program".to_owned()]);
        let f2 = feed.raw_picture_for("program").unwrap();
        assert_eq!(reads.load(Ordering::Relaxed), 2);
        assert_eq!(feed.live_handles.len(), 1);
        assert_ne!(
            f1.rgba[2], f2.rgba[2],
            "second tick must reflect updated live frame"
        );
    }

    #[test]
    fn unavailable_camera_sdi_and_missing_media_report_errors_not_silent_none() {
        let make_feed = |kind: SourceKind, id: &str| {
            let mut scene = Scene::new("Stage", 32, 32);
            scene.layers.push(Layer::full_canvas(
                "Layer0",
                SourceSpec {
                    kind,
                    id: id.into(),
                },
                32,
                32,
            ));
            let scenes = SceneSet {
                scenes: vec![scene],
                active: 0,
            };
            ProjectorFeed::from_scenes(scenes, None)
        };

        let mut cam_feed = make_feed(SourceKind::Camera, "camera:99");
        let cam_err = cam_feed.raw_picture_for("program").unwrap_err();
        assert!(
            cam_err.contains("camera source") && cam_err.contains("unavailable"),
            "camera must report truthful unavailability, got: {cam_err}"
        );

        let mut sdi_feed = make_feed(SourceKind::Sdi, "sdi:DeckLink99");
        let sdi_err = sdi_feed.raw_picture_for("program").unwrap_err();
        assert!(
            sdi_err.contains("SDI source") && sdi_err.contains("unavailable"),
            "SDI must report truthful unavailability, got: {sdi_err}"
        );

        let mut media_feed = make_feed(SourceKind::MediaFile, "/nonexistent/projector_plate.png");
        let media_err = media_feed.raw_picture_for("program").unwrap_err();
        assert!(
            media_err.contains("does not exist"),
            "missing media file must report error, got: {media_err}"
        );

        let mut srt_feed = make_feed(SourceKind::Srt, "not-an-srt-url");
        assert!(srt_feed.raw_picture_for("program").is_err());

        let mut net_feed = make_feed(
            SourceKind::NetworkStream,
            "ftp://unsupported.invalid/stream",
        );
        assert!(net_feed.raw_picture_for("program").is_err());
    }

    #[test]
    fn game_capture_spec_opens_dedicated_game_capture_source_not_window_rect() {
        let mut scene = Scene::new("GameStage", 32, 32);
        let spec = SourceSpec {
            kind: SourceKind::GameCapture,
            id: "exe:nonexistent-game-target.exe".into(),
        };
        scene
            .layers
            .push(Layer::full_canvas("Game", spec.clone(), 32, 32));
        let feed = ProjectorFeed::from_scenes(
            SceneSet {
                scenes: vec![scene],
                active: 0,
            },
            None,
        );
        // `resolve_window_rect` would fail for an unmatched `exe:` target, whereas
        // the dedicated `GameCaptureSource` opens with `capture_rect: None` and
        // dynamically tracks the matching process/window on capture ticks.
        let handle = feed
            .open_live_handle(&spec)
            .expect("GameCapture must construct GameCaptureSource");
        assert!(
            handle.capture_rect.is_none(),
            "GameCaptureSource must not route through static DisplaySource capture_rect"
        );
    }
}
