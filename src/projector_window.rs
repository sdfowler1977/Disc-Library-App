//! Native projector windows.
//!
//! A projector is a window of the operating system, not a picture of one.
//! On Linux the window is an X11 window created through the product's own
//! X11 bindings; on Windows it is a Win32 window created through the
//! product's own Win32 bindings. The window carries the traits the
//! projector asks for — always on top, a hidden pointer, a resizable frame
//! and a borderless or exclusive style — handles window-system events
//! (expose/repaint, configure/resize, Escape and WM close), and shows the
//! picture the studio hands it.
//!
//! Each native window runs on its own dedicated thread so both X11 event
//! pumping and Win32 thread-affine HWND message loops execute continuously
//! without stalling RPC or UI callers.

use crate::disc::R;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc, Arc, Mutex,
};
use std::thread::{self, JoinHandle};
use std::time::Duration;

/// How a projector window sits on the screen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowStyle {
    /// A window without decorations, placed by the caller.
    Borderless,
    /// A window that takes the whole of the display it is on.
    Exclusive,
}

impl WindowStyle {
    /// The style name a request carries.
    pub fn name(self) -> &'static str {
        match self {
            Self::Borderless => "borderless",
            Self::Exclusive => "exclusive",
        }
    }

    /// The style a name names.
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "borderless" => Some(Self::Borderless),
            "exclusive" => Some(Self::Exclusive),
            _ => None,
        }
    }
}

/// The traits a projector window carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowTraits {
    /// How the window sits on the screen.
    pub style: WindowStyle,
    /// Whether the window stays above the other windows.
    pub always_on_top: bool,
    /// Whether the pointer is hidden over the window.
    pub hide_cursor: bool,
    /// Whether the window can be resized.
    pub resizable: bool,
}

/// The traits a projector window is opened with.
#[derive(Clone, Debug, PartialEq)]
pub struct ProjectorWindowSpec {
    /// The window title.
    pub title: String,
    /// The left edge of the window on the desktop.
    pub x: i32,
    /// The top edge of the window on the desktop.
    pub y: i32,
    /// The width of the window in pixels.
    pub width: u32,
    /// The height of the window in pixels.
    pub height: u32,
    /// How the window sits on the screen.
    pub style: WindowStyle,
    /// Whether the window stays above the other windows.
    pub always_on_top: bool,
    /// Whether the pointer is hidden over the window.
    pub hide_cursor: bool,
    /// Whether the window can be resized.
    pub resizable: bool,
}

/// The picture a projector window shows, in RGBA pixels.
#[derive(Clone, Debug, PartialEq)]
pub struct ProjectorPicture {
    /// The width of the picture in pixels.
    pub width: u32,
    /// The height of the picture in pixels.
    pub height: u32,
    /// The pixels of the picture, four bytes each, red first.
    pub rgba: Vec<u8>,
}

/// Pixel count threshold above which independent row-band CPU pixel loops
/// fan out across usable cores under R4 (below this, thread synchronization
/// overhead outweighs compute).
pub(crate) const PARALLEL_PIXEL_THRESHOLD: usize = 65_536;

/// Bounded multicore CPU worker count for independent row-band pixel work.
///
/// Honors R4's mandatory multicore CPU baseline (never defaults to 1 core when
/// >1 usable core is available and the canvas reaches `PARALLEL_PIXEL_THRESHOLD`)
/// while respecting R16 resource modes (`Standard` / `Performance` / `Yolo`)
/// and preventing oversubscription beyond usable CPU cores or rows.
pub(crate) fn projector_worker_count(rows: usize, pixels: usize) -> usize {
    if rows <= 1 || pixels < PARALLEL_PIXEL_THRESHOLD {
        return 1;
    }
    let policy = crate::memory_budget::shared_system_policy();
    let cores = policy.runtime_limits().cpu_cores.max(1);
    if cores <= 1 {
        return 1;
    }
    if policy.mode.is_yolo() {
        cores.min(rows)
    } else {
        let useful_bands = (rows / 16).max(1);
        cores.min(useful_bands).min(rows)
    }
}

/// Execute deterministic row-band work across `workers` scoped threads (or
/// inline when `workers <= 1`), handing each worker its starting row index and
/// a disjoint mutable byte slice covering its rows.
pub(crate) fn run_row_bands<T: Send, F>(
    out: &mut [T],
    row_bytes: usize,
    rows: usize,
    workers: usize,
    work: F,
) where
    F: Fn(usize, &mut [T]) + Sync,
{
    if rows == 0 || row_bytes == 0 {
        return;
    }
    let total = rows * row_bytes;
    let effective = workers.max(1).min(rows);
    if effective <= 1 {
        work(0, &mut out[..total]);
        return;
    }
    let rows_per_band = rows.div_ceil(effective);
    let band_bytes = rows_per_band * row_bytes;
    thread::scope(|scope| {
        let mut row_start = 0usize;
        for chunk in out[..total].chunks_mut(band_bytes) {
            let start = row_start;
            let band_rows = chunk.len() / row_bytes;
            row_start += band_rows;
            let work_ref = &work;
            scope.spawn(move || {
                work_ref(start, chunk);
            });
        }
    });
}

/// Resize the picture to `(target_width, target_height)` via bounded multicore
/// row-band sampling when a resizable projector window changes size.
impl ProjectorPicture {
    /// The picture of a plain colour.
    pub fn solid(width: u32, height: u32, colour: [u8; 4]) -> R<Self> {
        let area = (width as usize)
            .checked_mul(height as usize)
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or("projector picture dimensions overflow".to_owned())?;
        let mut rgba = Vec::with_capacity(area);
        for _ in 0..(area / 4) {
            rgba.extend_from_slice(&colour);
        }
        Ok(Self {
            width,
            height,
            rgba,
        })
    }

    /// Resize the picture to `(target_width, target_height)` across usable CPU
    /// cores when a resizable projector window changes size.
    pub fn resized(&self, target_width: u32, target_height: u32) -> R<Self> {
        let pixels = (target_width as usize).saturating_mul(target_height as usize);
        let workers = projector_worker_count(target_height as usize, pixels);
        self.resized_with_workers(target_width, target_height, workers)
    }

    pub(crate) fn resized_with_workers(
        &self,
        target_width: u32,
        target_height: u32,
        workers: usize,
    ) -> R<Self> {
        if self.width == target_width && self.height == target_height {
            return Ok(self.clone());
        }
        if self.width == 0 || self.height == 0 || target_width == 0 || target_height == 0 {
            return Err("projector picture dimensions must be positive".to_owned());
        }
        let area = (target_width as usize)
            .checked_mul(target_height as usize)
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or("projector picture dimensions overflow".to_owned())?;
        let mut rgba = vec![0u8; area];
        let src_w = self.width;
        let src_h = self.height;
        let src_row_bytes = src_w as usize * 4;
        let dst_row_bytes = target_width as usize * 4;
        let src_pixels = &self.rgba;
        run_row_bands(
            &mut rgba,
            dst_row_bytes,
            target_height as usize,
            workers,
            |start_y, band| {
                for (local_y, dst_row) in band.chunks_exact_mut(dst_row_bytes).enumerate() {
                    let y = start_y + local_y;
                    let sy = ((y as u64 * u64::from(src_h)) / u64::from(target_height)) as usize;
                    let sy = sy.min(src_h as usize - 1);
                    let src_row = &src_pixels[sy * src_row_bytes..(sy + 1) * src_row_bytes];
                    for x in 0..target_width as usize {
                        let sx = ((x as u64 * u64::from(src_w)) / u64::from(target_width)) as usize;
                        let sx = sx.min(src_w as usize - 1);
                        let src = sx * 4;
                        let dst = x * 4;
                        dst_row[dst..dst + 4].copy_from_slice(&src_row[src..src + 4]);
                    }
                }
            },
        );
        Ok(Self {
            width: target_width,
            height: target_height,
            rgba,
        })
    }
}

/// Asynchronous events observed on a native projector window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WindowEvents {
    /// Set when the user pressed Escape or clicked the WM close button.
    pub close_requested: bool,
    /// Set when the window was moved or resized by the user/WM.
    pub geometry: Option<(i32, i32, u32, u32)>,
}

/// Pack one RGBA pixel according to an X11 `Visual`'s channel bitmasks.
#[cfg(any(target_os = "linux", test))]
pub(crate) fn pack_x11_pixel(rgba: [u8; 4], red_mask: u64, green_mask: u64, blue_mask: u64) -> u32 {
    let shift = |mask: u64, fallback: u32| -> u32 {
        if mask == 0 {
            fallback
        } else {
            mask.trailing_zeros()
        }
    };
    let r_shift = shift(red_mask, 16);
    let g_shift = shift(green_mask, 8);
    let b_shift = shift(blue_mask, 0);
    (u32::from(rgba[0]) << r_shift)
        | (u32::from(rgba[1]) << g_shift)
        | (u32::from(rgba[2]) << b_shift)
}

/// Compute Win32 `(style, ex_style, topmost_activate)` flags from `spec`.
///
/// `Borderless` uses a non-activating tool popup (adding `WS_THICKFRAME` when
/// resizable and `WS_EX_TOPMOST` when `always_on_top`). `Exclusive` removes
/// any resize frame and takes topmost exclusive foreground priority over the
/// taskbar (`WS_EX_APPWINDOW | WS_EX_TOPMOST`, activating with `SetForegroundWindow`).
#[cfg(any(windows, test))]
pub(crate) fn win32_window_styles(spec: &ProjectorWindowSpec) -> (u32, u32, bool) {
    const WS_POPUP: u32 = 0x8000_0000;
    const WS_VISIBLE: u32 = 0x1000_0000;
    const WS_CLIPSIBLINGS: u32 = 0x0400_0000;
    const WS_CLIPCHILDREN: u32 = 0x0200_0000;
    const WS_THICKFRAME: u32 = 0x0004_0000;
    const WS_EX_TOPMOST: u32 = 0x0000_0008;
    const WS_EX_TOOLWINDOW: u32 = 0x0000_0080;
    const WS_EX_APPWINDOW: u32 = 0x0004_0000;
    const WS_EX_NOACTIVATE: u32 = 0x0800_0000;

    match spec.style {
        WindowStyle::Exclusive => {
            let style = WS_POPUP | WS_VISIBLE | WS_CLIPSIBLINGS | WS_CLIPCHILDREN;
            let ex_style = WS_EX_APPWINDOW | WS_EX_TOPMOST;
            (style, ex_style, true)
        }
        WindowStyle::Borderless => {
            let mut style = WS_POPUP | WS_VISIBLE | WS_CLIPSIBLINGS | WS_CLIPCHILDREN;
            if spec.resizable {
                style |= WS_THICKFRAME;
            }
            let mut ex_style = WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE;
            if spec.always_on_top {
                ex_style |= WS_EX_TOPMOST;
            }
            (style, ex_style, false)
        }
    }
}

/// Apply drained Win32 `WM_MOVE` and `WM_SIZE` events to tracked `(x, y)` window
/// coordinates, returning `(moved_changed, pending_resize)`.
#[cfg(any(windows, test))]
pub(crate) fn apply_win32_move_resize(
    x: &mut i32,
    y: &mut i32,
    width: i32,
    height: i32,
    moved: Option<(i32, i32)>,
    resized: Option<(u32, u32)>,
) -> (bool, Option<(i32, i32)>) {
    let mut moved_changed = false;
    if let Some((nx, ny)) = moved {
        if nx != *x || ny != *y {
            *x = nx;
            *y = ny;
            moved_changed = true;
        }
    }
    let pending_resize = resized.and_then(|(nw, nh)| {
        if nw > 0 && nh > 0 && (nw as i32 != width || nh as i32 != height) {
            Some((nw as i32, nh as i32))
        } else {
            None
        }
    });
    (moved_changed, pending_resize)
}

enum WindowCmd {
    Present(ProjectorPicture, mpsc::SyncSender<R<()>>),
    Close(mpsc::SyncSender<R<()>>),
}

/// Shared state updated by the window's dedicated OS event loop thread.
struct SharedWindowState {
    closed_by_user: AtomicBool,
    geometry: Mutex<(i32, i32, u32, u32)>,
}

/// A projector window of the operating system, driven by a dedicated OS event thread.
pub struct ProjectorWindow {
    id: u64,
    traits: WindowTraits,
    tx: Option<mpsc::Sender<WindowCmd>>,
    thread: Option<JoinHandle<()>>,
    shared: Arc<SharedWindowState>,
}

impl ProjectorWindow {
    /// Opens a projector window carrying the traits the spec names, with an
    /// optional callback fired if the user dismisses the window (Escape / WM close).
    pub fn open(
        spec: &ProjectorWindowSpec,
        on_user_close: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> R<ProjectorWindow> {
        let spec_owned = spec.clone();
        let (init_tx, init_rx) = mpsc::sync_channel::<R<(u64, WindowTraits)>>(1);
        let (cmd_tx, cmd_rx) = mpsc::channel::<WindowCmd>();
        let shared = Arc::new(SharedWindowState {
            closed_by_user: AtomicBool::new(false),
            geometry: Mutex::new((spec.x, spec.y, spec.width, spec.height)),
        });
        let shared_bg = Arc::clone(&shared);

        let handle = thread::Builder::new()
            .name("projector-window".to_owned())
            .spawn(move || {
                let mut window = match platform::Window::open(&spec_owned) {
                    Ok(window) => {
                        let _ = init_tx.send(Ok((window.id(), window.traits())));
                        window
                    }
                    Err(error) => {
                        let _ = init_tx.send(Err(error));
                        return;
                    }
                };
                loop {
                    match cmd_rx.recv_timeout(Duration::from_millis(16)) {
                        Ok(WindowCmd::Present(picture, reply)) => {
                            let _ = reply.send(window.present(&picture));
                        }
                        Ok(WindowCmd::Close(reply)) => {
                            let _ = reply.send(window.close());
                            return;
                        }
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                        Err(mpsc::RecvTimeoutError::Disconnected) => {
                            let _ = window.close();
                            return;
                        }
                    }
                    let events = window.pump_events();
                    if let Some((x, y, w, h)) = events.geometry {
                        if let Ok(mut g) = shared_bg.geometry.lock() {
                            *g = (x, y, w, h);
                        }
                    }
                    if events.close_requested {
                        shared_bg.closed_by_user.store(true, Ordering::SeqCst);
                        let _ = window.close();
                        if let Some(ref cb) = on_user_close {
                            cb();
                        }
                        return;
                    }
                }
            })
            .map_err(|e| format!("the projector could not start its window thread: {e}"))?;

        match init_rx.recv() {
            Ok(Ok((id, traits))) => Ok(ProjectorWindow {
                id,
                traits,
                tx: Some(cmd_tx),
                thread: Some(handle),
                shared,
            }),
            Ok(Err(error)) => {
                let _ = handle.join();
                Err(error)
            }
            Err(_) => {
                let _ = handle.join();
                Err("the projector window thread exited during open".to_owned())
            }
        }
    }

    /// Shows a picture in the window.
    pub fn present(&mut self, picture: &ProjectorPicture) -> R<()> {
        let Some(ref tx) = self.tx else {
            return Err("the projector window is closed".to_owned());
        };
        if self.is_closed_by_user() {
            return Err("the projector window was closed".to_owned());
        }
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        tx.send(WindowCmd::Present(picture.clone(), reply_tx))
            .map_err(|_| "the projector window is no longer running".to_owned())?;
        reply_rx
            .recv()
            .map_err(|_| "the projector window stopped before presenting".to_owned())?
    }

    /// The identifier the window system gives the window.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// The traits the window carries in the window system.
    pub fn traits(&self) -> WindowTraits {
        self.traits
    }

    /// Current `(x, y, width, height)` of the native window.
    pub fn geometry(&self) -> (i32, i32, u32, u32) {
        self.shared
            .geometry
            .lock()
            .map(|g| *g)
            .unwrap_or((0, 0, 0, 0))
    }

    /// Whether the user dismissed the window via Escape or the WM close button.
    pub fn is_closed_by_user(&self) -> bool {
        self.shared.closed_by_user.load(Ordering::SeqCst)
    }

    /// Closes the window and waits for its OS resources to be released.
    pub fn close(mut self) -> R<()> {
        self.shutdown_inner()
    }

    fn shutdown_inner(&mut self) -> R<()> {
        let result = if let Some(tx) = self.tx.take() {
            let (reply_tx, reply_rx) = mpsc::sync_channel(1);
            if tx.send(WindowCmd::Close(reply_tx)).is_ok() {
                reply_rx.recv().unwrap_or(Ok(()))
            } else {
                Ok(())
            }
        } else {
            Ok(())
        };
        if let Some(handle) = self.thread.take() {
            if handle.thread().id() != thread::current().id() {
                let _ = handle.join();
            }
        }
        result
    }
}

impl Drop for ProjectorWindow {
    fn drop(&mut self) {
        let _ = self.shutdown_inner();
    }
}

#[cfg(target_os = "linux")]
mod platform {
    use super::{
        pack_x11_pixel, ProjectorPicture, ProjectorWindowSpec, WindowEvents, WindowStyle,
        WindowTraits,
    };
    use crate::disc::R;
    use disc_os_ffi::platform_linux as x11;
    use std::ffi::{c_int, c_ulong, CString};
    use std::ptr;

    /// The input output window class of an X11 window.
    const INPUT_OUTPUT: i32 = 1;
    /// The ZPixmap pixel format of an X11 image.
    const Z_PIXMAP: i32 = 2;
    /// The property mode that replaces a property.
    const PROP_MODE_REPLACE: i32 = 0;
    /// Predefined X11 `XA_ATOM` type atom (`<X11/Xatom.h>`).
    const XA_ATOM: x11::H = 4;
    /// X11 event mask bits: KeyPress (1) | Exposure (32768) | StructureNotify (131072).
    const EVENT_MASK: x11::H = 1 | 32768 | 131072;

    /// An X11 window a projector owns.
    pub struct Window {
        display: x11::P,
        window: x11::H,
        root: x11::H,
        gc: x11::P,
        colormap: x11::H,
        cursor: x11::H,
        visual: x11::P,
        red_mask: u64,
        green_mask: u64,
        blue_mask: u64,
        depth: i32,
        delete_atom: x11::H,
        buffer: Vec<u32>,
        last_picture: Option<ProjectorPicture>,
        x: i32,
        y: i32,
        width: u32,
        height: u32,
        traits: WindowTraits,
    }

    impl Drop for Window {
        fn drop(&mut self) {
            if !self.display.is_null() {
                let _ = x11::safe_with_nonfatal_xerror(self.display, || {
                    if self.window != 0 {
                        x11::safe_XDestroyWindow(self.display, self.window);
                    }
                    if self.cursor != 0 {
                        x11::safe_XFreeCursor(self.display, self.cursor);
                    }
                    if self.colormap != 0 {
                        x11::safe_XFreeColormap(self.display, self.colormap);
                    }
                });
                x11::safe_XCloseDisplay(self.display);
                self.display = ptr::null_mut();
            }
        }
    }

    impl Window {
        pub fn open(spec: &ProjectorWindowSpec) -> R<Window> {
            x11::init_threads();
            let display = x11::safe_XOpenDisplay(ptr::null_mut());
            if display.is_null() {
                return Err("the projector could not open a display connection".to_owned());
            }
            let screen = x11::safe_XDefaultScreen(display);
            let root = x11::safe_XDefaultRootWindow(display);
            let visual = x11::safe_XDefaultVisual(display, screen);
            let (red_mask, green_mask, blue_mask) = x11::visual_rgb_masks(visual);
            let depth = x11::safe_XDefaultDepth(display, screen);
            let gc = x11::safe_XDefaultGC(display, screen);
            let colormap = x11::safe_XCreateColormap(display, root, visual, 0);
            let mut attributes = x11::XSetWindowAttributes::default();
            attributes.border_pixel = 0;
            attributes.background_pixel = 0;
            attributes.colormap = colormap as c_ulong;
            attributes.event_mask = EVENT_MASK as std::ffi::c_long;
            attributes.override_redirect = c_int::from(spec.style == WindowStyle::Exclusive);
            let mask = x11::cw::BORDER_PIXEL
                | x11::cw::BACK_PIXEL
                | x11::cw::COLORMAP
                | x11::cw::EVENT_MASK
                | x11::cw::OVERRIDE_REDIRECT;
            let (window, had_error) = x11::safe_with_nonfatal_xerror(display, || {
                x11::safe_XCreateWindow(
                    display,
                    root,
                    spec.x,
                    spec.y,
                    spec.width,
                    spec.height,
                    0,
                    depth,
                    INPUT_OUTPUT,
                    visual,
                    mask,
                    &attributes,
                )
            });
            if window == 0 || had_error {
                if window != 0 {
                    x11::safe_XDestroyWindow(display, window);
                }
                x11::safe_XFreeColormap(display, colormap);
                x11::safe_XCloseDisplay(display);
                return Err("the projector could not create a window".to_owned());
            }
            let delete_atom = x11::safe_XInternAtom(display, c"WM_DELETE_WINDOW".as_ptr(), 0);
            if delete_atom != 0 {
                let mut proto = delete_atom;
                x11::safe_XSetWMProtocols(display, window, &mut proto, 1);
            }
            x11::safe_XSelectInput(display, window, EVENT_MASK);

            let traits = WindowTraits {
                style: spec.style,
                always_on_top: spec.always_on_top,
                hide_cursor: spec.hide_cursor,
                resizable: spec.resizable,
            };
            let mut window = Window {
                display,
                window,
                root,
                gc,
                colormap,
                cursor: 0,
                visual,
                red_mask,
                green_mask,
                blue_mask,
                depth,
                delete_atom,
                buffer: Vec::new(),
                last_picture: None,
                x: spec.x,
                y: spec.y,
                width: spec.width,
                height: spec.height,
                traits,
            };
            window.set_title(&spec.title);
            if spec.style == WindowStyle::Borderless {
                window.set_bare_decorations();
            }
            if spec.always_on_top {
                window.set_always_on_top();
            }
            if spec.hide_cursor {
                window.set_hidden_cursor();
            }
            window.set_size_hints(spec);
            let (_, map_err) = x11::safe_with_nonfatal_xerror(display, || {
                x11::safe_XMapWindow(display, window.window);
                if spec.style == WindowStyle::Borderless {
                    x11::safe_XMoveWindow(display, window.window, spec.x, spec.y);
                }
                if spec.always_on_top || spec.style == WindowStyle::Exclusive {
                    x11::safe_XRaiseWindow(display, window.window);
                }
            });
            if map_err {
                return Err("the projector could not map its window".to_owned());
            }
            Ok(window)
        }

        pub fn present(&mut self, picture: &ProjectorPicture) -> R<()> {
            let fitted = if picture.width != self.width || picture.height != self.height {
                picture.resized(self.width, self.height)?
            } else {
                picture.clone()
            };
            let pixels = (self.width as usize) * (self.height as usize);
            self.buffer.resize(pixels, 0);
            let workers = super::projector_worker_count(self.height as usize, pixels);
            let rm = self.red_mask;
            let gm = self.green_mask;
            let bm = self.blue_mask;
            if workers <= 1 {
                for (dst, chunk) in self.buffer.iter_mut().zip(fitted.rgba.chunks_exact(4)) {
                    *dst = pack_x11_pixel([chunk[0], chunk[1], chunk[2], chunk[3]], rm, gm, bm);
                }
            } else {
                let chunk_pixels = pixels.div_ceil(workers);
                std::thread::scope(|scope| {
                    for (dst_band, src_band) in self
                        .buffer
                        .chunks_mut(chunk_pixels)
                        .zip(fitted.rgba.chunks(chunk_pixels * 4))
                    {
                        scope.spawn(move || {
                            for (dst, chunk) in dst_band.iter_mut().zip(src_band.chunks_exact(4)) {
                                *dst = pack_x11_pixel(
                                    [chunk[0], chunk[1], chunk[2], chunk[3]],
                                    rm,
                                    gm,
                                    bm,
                                );
                            }
                        });
                    }
                });
            }
            self.last_picture = Some(fitted);
            self.blit_buffer()
        }

        fn blit_buffer(&mut self) -> R<()> {
            if self.buffer.len() != (self.width as usize) * (self.height as usize) {
                return Ok(());
            }
            let (ok, had_error) = x11::safe_with_nonfatal_xerror(self.display, || {
                let image = x11::safe_XCreateImage(
                    self.display,
                    self.visual,
                    self.depth as u32,
                    Z_PIXMAP,
                    0,
                    self.buffer.as_mut_ptr() as x11::P,
                    self.width,
                    self.height,
                    32,
                    (self.width * 4) as i32,
                );
                if image.is_null() {
                    return false;
                }
                x11::safe_XPutImage(
                    self.display,
                    self.window,
                    self.gc,
                    image,
                    0,
                    0,
                    0,
                    0,
                    self.width,
                    self.height,
                );
                // The image must not free the buffer the window owns.
                x11::ximage_detach_data(image);
                x11::safe_XDestroyImage(image);
                true
            });
            if !ok || had_error {
                return Err("the projector could not draw its frame on the X11 window".to_owned());
            }
            Ok(())
        }

        pub fn pump_events(&mut self) -> WindowEvents {
            let mut out = WindowEvents::default();
            let mut needs_repaint = false;
            let mut resized = false;
            while x11::safe_XPending(self.display) > 0 {
                let mut event = [0i64; 24];
                x11::safe_XNextEvent(self.display, event.as_mut_ptr());
                match event[0] as i32 {
                    // KeyPress: Escape dismisses the projector window.
                    2 => {
                        let mut keysym: x11::H = 0;
                        let mut buf = [0u8; 16];
                        x11::safe_XLookupString(
                            event.as_mut_ptr(),
                            buf.as_mut_ptr(),
                            buf.len() as i32,
                            &mut keysym,
                            ptr::null_mut(),
                        );
                        if keysym == 0xff1b {
                            out.close_requested = true;
                        }
                    }
                    // Expose: repaint the stored frame onto the newly exposed area.
                    12 => {
                        needs_repaint = true;
                    }
                    // DestroyNotify
                    17 => {
                        out.close_requested = true;
                    }
                    // ConfigureNotify: track geometry updates and repaint resized surfaces.
                    22 => {
                        let (nx, ny, nw, nh) = x11::xconfigure_event_geometry(&event);
                        let nw = nw.max(1) as u32;
                        let nh = nh.max(1) as u32;
                        if nx != self.x || ny != self.y || nw != self.width || nh != self.height {
                            if nw != self.width || nh != self.height {
                                resized = true;
                            }
                            self.x = nx;
                            self.y = ny;
                            self.width = nw;
                            self.height = nh;
                            out.geometry = Some((nx, ny, nw, nh));
                            needs_repaint = true;
                        }
                    }
                    // ClientMessage: WM_DELETE_WINDOW closes the projector cleanly.
                    33 => {
                        if self.delete_atom != 0
                            && x11::xclient_message_atom0(&event) == self.delete_atom
                        {
                            out.close_requested = true;
                        }
                    }
                    _ => {}
                }
            }
            if !out.close_requested && needs_repaint {
                if resized {
                    if let Some(picture) = self.last_picture.clone() {
                        let _ = self.present(&picture);
                    }
                } else {
                    let _ = self.blit_buffer();
                }
            }
            out
        }

        pub fn id(&self) -> u64 {
            self.window as u64
        }

        pub fn traits(&self) -> WindowTraits {
            self.traits
        }

        pub fn close(self) -> R<()> {
            // Destroyed cleanly in Drop.
            Ok(())
        }

        /// Names the window after the projector it belongs to.
        fn set_title(&self, title: &str) {
            if let Ok(name) = CString::new(title) {
                x11::safe_XStoreName(self.display, self.window, name.as_ptr());
            }
            let property = x11::safe_XInternAtom(self.display, c"_NET_WM_NAME".as_ptr(), 0);
            let kind = x11::safe_XInternAtom(self.display, c"UTF8_STRING".as_ptr(), 0);
            if property != 0 && kind != 0 {
                // EWMH UTF8_STRING properties carry raw UTF-8 bytes without a trailing NUL.
                let bytes = title.as_bytes();
                x11::safe_XChangeProperty(
                    self.display,
                    self.window,
                    property,
                    kind,
                    8,
                    PROP_MODE_REPLACE,
                    bytes.as_ptr(),
                    bytes.len() as i32,
                );
            }
            let wm_class = x11::safe_XInternAtom(self.display, c"WM_CLASS".as_ptr(), 0);
            let string_atom = x11::safe_XInternAtom(self.display, c"STRING".as_ptr(), 0);
            if wm_class != 0 && string_atom != 0 {
                let bytes = b"disc-library\0projector\0";
                x11::safe_XChangeProperty(
                    self.display,
                    self.window,
                    wm_class,
                    string_atom,
                    8,
                    PROP_MODE_REPLACE,
                    bytes.as_ptr(),
                    bytes.len() as i32,
                );
            }
        }

        /// Takes the decorations of the window away.
        fn set_bare_decorations(&self) {
            let property = x11::safe_XInternAtom(self.display, c"_MOTIF_WM_HINTS".as_ptr(), 0);
            if property != 0 {
                // Xlib format=32 expects an array of c_long / c_ulong (5 elements).
                let hints: [c_ulong; 5] = [2, 0, 0, 0, 0];
                x11::safe_XChangeProperty(
                    self.display,
                    self.window,
                    property,
                    property,
                    32,
                    PROP_MODE_REPLACE,
                    hints.as_ptr() as *const u8,
                    hints.len() as i32,
                );
            }
        }

        /// Keeps the window above the other windows via EWMH `_NET_WM_STATE(ATOM)`.
        fn set_always_on_top(&self) {
            let property = x11::safe_XInternAtom(self.display, c"_NET_WM_STATE".as_ptr(), 0);
            let above = x11::safe_XInternAtom(self.display, c"_NET_WM_STATE_ABOVE".as_ptr(), 0);
            if property != 0 && above != 0 {
                // Xlib format=32 expects an array of c_ulong, and property type must be XA_ATOM.
                let states: [c_ulong; 1] = [above as c_ulong];
                x11::safe_XChangeProperty(
                    self.display,
                    self.window,
                    property,
                    XA_ATOM,
                    32,
                    PROP_MODE_REPLACE,
                    states.as_ptr() as *const u8,
                    states.len() as i32,
                );
            }
            x11::safe_XRaiseWindow(self.display, self.window);
        }

        /// Hides the pointer over the window.
        fn set_hidden_cursor(&mut self) {
            let cursor = x11::safe_XCreateBlankCursor(self.display, self.root);
            if cursor != 0 {
                x11::safe_XDefineCursor(self.display, self.window, cursor);
                self.cursor = cursor;
            }
        }

        /// Sets ICCCM `WM_NORMAL_HINTS`: resizable windows keep a sane minimum
        /// with no artificial maximum; non-resizable windows lock min == max == size.
        fn set_size_hints(&self, spec: &ProjectorWindowSpec) {
            let w = self.width as i32;
            let h = self.height as i32;
            let mut hints = x11::XSizeHints::default();
            hints.x = spec.x;
            hints.y = spec.y;
            hints.width = w;
            hints.height = h;
            if spec.resizable {
                hints.flags = x11::size_hints::US_POSITION
                    | x11::size_hints::P_POSITION
                    | x11::size_hints::P_SIZE
                    | x11::size_hints::P_MIN_SIZE;
                hints.min_width = 64.min(w).max(1);
                hints.min_height = 64.min(h).max(1);
            } else {
                hints.flags = x11::size_hints::US_POSITION
                    | x11::size_hints::P_POSITION
                    | x11::size_hints::P_SIZE
                    | x11::size_hints::P_MIN_SIZE
                    | x11::size_hints::P_MAX_SIZE;
                hints.min_width = w;
                hints.min_height = h;
                hints.max_width = w;
                hints.max_height = h;
            }
            x11::safe_XSetWMSizeHints(self.display, self.window, &hints);
        }
    }
}

#[cfg(windows)]
mod platform {
    use super::{
        apply_win32_move_resize, win32_window_styles, ProjectorPicture, ProjectorWindowSpec,
        WindowEvents, WindowStyle, WindowTraits,
    };
    use crate::disc::R;
    use disc_os_ffi::platform_win as win;
    use std::sync::Once;

    /// The window that stays above the other windows.
    const HWND_TOPMOST: win::H = -1;
    /// The window that stays below the other windows.
    const HWND_NOTOPMOST: win::H = -2;
    /// The flag that keeps the window from taking focus.
    const SWP_NOACTIVATE: u32 = 0x0010;
    /// The flag that applies changed frame styles.
    const SWP_FRAMECHANGED: u32 = 0x0020;
    /// The flag that shows the window.
    const SWP_SHOWWINDOW: u32 = 0x0040;

    /// The class every projector window is registered under.
    static CLASS: Once = Once::new();

    /// A Win32 window a projector owns.
    pub struct Window {
        hwnd: win::H,
        dc: win::H,
        bitmap: win::H,
        prev_bitmap: win::H,
        pixels: *mut u32,
        last_picture: Option<ProjectorPicture>,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
        traits: WindowTraits,
    }

    impl Drop for Window {
        fn drop(&mut self) {
            if self.hwnd != 0 {
                win::unregister_projector_window(self.hwnd);
            }
            if self.dc != 0 {
                if self.prev_bitmap != 0 {
                    win::select_object(self.dc, self.prev_bitmap);
                    self.prev_bitmap = 0;
                }
                win::delete_dc(self.dc);
                self.dc = 0;
            }
            if self.bitmap != 0 {
                win::delete_object(self.bitmap);
                self.bitmap = 0;
            }
            if self.hwnd != 0 {
                win::destroy_window(self.hwnd);
                self.hwnd = 0;
            }
        }
    }

    impl Window {
        pub fn open(spec: &ProjectorWindowSpec) -> R<Window> {
            let inst = win::module_handle();
            CLASS.call_once(|| {
                let name = win::wide("DiscLibraryProjector");
                win::register_class(&name, win::projector_window_proc(), inst, 0, 0);
            });
            let name = win::wide("DiscLibraryProjector");
            let (style, ex_style, topmost_activate) = win32_window_styles(spec);
            let title = win::wide(&spec.title);
            let hwnd = win::create_window_ex(
                ex_style,
                &name,
                &title,
                style,
                spec.x,
                spec.y,
                spec.width as i32,
                spec.height as i32,
                0,
                inst,
            );
            if hwnd == 0 {
                return Err("the projector could not create a window".to_owned());
            }
            win::register_projector_window(hwnd, spec.hide_cursor);
            win::show_window(hwnd, 5);
            let (insert_after, swp_flags) = if spec.style == WindowStyle::Exclusive {
                (HWND_TOPMOST, SWP_FRAMECHANGED | SWP_SHOWWINDOW)
            } else if spec.always_on_top {
                (HWND_TOPMOST, SWP_NOACTIVATE | SWP_SHOWWINDOW)
            } else {
                (HWND_NOTOPMOST, SWP_NOACTIVATE | SWP_SHOWWINDOW)
            };
            win::set_window_pos(
                hwnd,
                insert_after,
                spec.x,
                spec.y,
                spec.width as i32,
                spec.height as i32,
                swp_flags,
            );
            if topmost_activate {
                win::set_foreground_window(hwnd);
                win::set_focus(hwnd);
            }
            let dc = win::create_compatible_dc();
            if dc == 0 {
                win::unregister_projector_window(hwnd);
                win::destroy_window(hwnd);
                return Err("the projector could not create a device context".to_owned());
            }
            let (bitmap, pixels) =
                win::create_dib_section_32(dc, spec.width as i32, spec.height as i32);
            if bitmap == 0 || pixels.is_null() {
                if bitmap != 0 {
                    win::delete_object(bitmap);
                }
                win::delete_dc(dc);
                win::unregister_projector_window(hwnd);
                win::destroy_window(hwnd);
                return Err("the projector could not build a surface for its window".to_owned());
            }
            // Select the DIB section into the memory DC so BitBlt copies our rendered pixels
            // instead of the default 1x1 monochrome stock bitmap.
            let prev_bitmap = win::select_object(dc, bitmap);
            Ok(Window {
                hwnd,
                dc,
                bitmap,
                prev_bitmap,
                pixels,
                last_picture: None,
                x: spec.x,
                y: spec.y,
                width: spec.width as i32,
                height: spec.height as i32,
                traits: WindowTraits {
                    style: spec.style,
                    always_on_top: spec.always_on_top,
                    hide_cursor: spec.hide_cursor,
                    resizable: spec.resizable && spec.style != WindowStyle::Exclusive,
                },
            })
        }

        fn resize_surface(&mut self, width: i32, height: i32) -> R<()> {
            if width <= 0 || height <= 0 {
                return Ok(());
            }
            let (new_bitmap, new_pixels) = win::create_dib_section_32(self.dc, width, height);
            if new_bitmap == 0 || new_pixels.is_null() {
                if new_bitmap != 0 {
                    win::delete_object(new_bitmap);
                }
                return Err("the projector could not resize its Win32 surface".to_owned());
            }
            let old_bitmap = win::select_object(self.dc, new_bitmap);
            if old_bitmap != 0 && old_bitmap != self.prev_bitmap {
                win::delete_object(old_bitmap);
            } else if self.bitmap != 0 {
                win::delete_object(self.bitmap);
            }
            self.bitmap = new_bitmap;
            self.pixels = new_pixels;
            self.width = width;
            self.height = height;
            Ok(())
        }

        pub fn present(&mut self, picture: &ProjectorPicture) -> R<()> {
            let fitted =
                if picture.width as i32 != self.width || picture.height as i32 != self.height {
                    picture.resized(self.width as u32, self.height as u32)?
                } else {
                    picture.clone()
                };
            let pixels = win::dib_pixels(self.pixels, self.width, self.height);
            let workers = super::projector_worker_count(self.height.max(0) as usize, pixels.len());
            if workers <= 1 {
                for (dst, chunk) in pixels.iter_mut().zip(fitted.rgba.chunks_exact(4)) {
                    // Top-down 32-bit BI_RGB DIB stores B, G, R, A in memory:
                    // little-endian u32 is (A << 24) | (R << 16) | (G << 8) | B.
                    *dst = (u32::from(chunk[3]) << 24)
                        | (u32::from(chunk[0]) << 16)
                        | (u32::from(chunk[1]) << 8)
                        | u32::from(chunk[2]);
                }
            } else {
                let chunk_pixels = pixels.len().div_ceil(workers);
                std::thread::scope(|scope| {
                    for (dst_band, src_band) in pixels
                        .chunks_mut(chunk_pixels)
                        .zip(fitted.rgba.chunks(chunk_pixels * 4))
                    {
                        scope.spawn(move || {
                            for (dst, chunk) in dst_band.iter_mut().zip(src_band.chunks_exact(4)) {
                                *dst = (u32::from(chunk[3]) << 24)
                                    | (u32::from(chunk[0]) << 16)
                                    | (u32::from(chunk[1]) << 8)
                                    | u32::from(chunk[2]);
                            }
                        });
                    }
                });
            }
            self.last_picture = Some(fitted);
            win::gdi_flush();
            win::blit_to_window(self.hwnd, self.dc, self.width, self.height);
            Ok(())
        }

        pub fn pump_events(&mut self) -> WindowEvents {
            let mut msg = win::Msg::default();
            while win::peek_window_message(self.hwnd, &mut msg) {
                win::translate_message(&msg);
                win::dispatch_message(&msg);
            }
            let ev = win::take_projector_events(self.hwnd);
            let mut out = WindowEvents {
                close_requested: ev.close_requested,
                geometry: None,
            };
            let (moved_changed, pending_resize) = apply_win32_move_resize(
                &mut self.x,
                &mut self.y,
                self.width,
                self.height,
                ev.moved,
                ev.resized,
            );
            if let Some((nw, nh)) = pending_resize {
                if self.resize_surface(nw, nh).is_ok() {
                    out.geometry = Some((self.x, self.y, self.width as u32, self.height as u32));
                    if let Some(picture) = self.last_picture.clone() {
                        let _ = self.present(&picture);
                    }
                } else if moved_changed && self.width > 0 && self.height > 0 {
                    out.geometry = Some((self.x, self.y, self.width as u32, self.height as u32));
                }
            } else {
                if moved_changed && self.width > 0 && self.height > 0 {
                    out.geometry = Some((self.x, self.y, self.width as u32, self.height as u32));
                }
                if ev.needs_repaint && !ev.close_requested {
                    win::blit_to_window(self.hwnd, self.dc, self.width, self.height);
                }
            }
            out
        }

        pub fn id(&self) -> u64 {
            self.hwnd as u64
        }

        pub fn traits(&self) -> WindowTraits {
            self.traits
        }

        pub fn close(self) -> R<()> {
            // Cleaned up cleanly in Drop.
            Ok(())
        }
    }
}

#[cfg(test)]
mod window_unit_tests {
    use super::*;

    #[test]
    fn x11_pixel_packing_preserves_red_and_blue_channels() {
        // Standard 24-bit TrueColor X11 masks: R=0xff0000, G=0x00ff00, B=0x0000ff.
        let red = pack_x11_pixel([255, 0, 0, 255], 0x00ff_0000, 0x0000_ff00, 0x0000_00ff);
        let green = pack_x11_pixel([0, 255, 0, 255], 0x00ff_0000, 0x0000_ff00, 0x0000_00ff);
        let blue = pack_x11_pixel([0, 0, 255, 255], 0x00ff_0000, 0x0000_ff00, 0x0000_00ff);
        assert_eq!(red, 0x00ff_0000);
        assert_eq!(green, 0x0000_ff00);
        assert_eq!(blue, 0x0000_00ff);
    }

    #[test]
    fn win32_window_styles_differentiate_borderless_and_exclusive() {
        let borderless = ProjectorWindowSpec {
            title: "Projector".to_owned(),
            x: 0,
            y: 0,
            width: 1280,
            height: 720,
            style: WindowStyle::Borderless,
            always_on_top: false,
            hide_cursor: false,
            resizable: true,
        };
        let exclusive = ProjectorWindowSpec {
            style: WindowStyle::Exclusive,
            ..borderless.clone()
        };
        let (b_style, b_ex, b_act) = win32_window_styles(&borderless);
        let (e_style, e_ex, e_act) = win32_window_styles(&exclusive);
        // Borderless resizable includes WS_THICKFRAME (0x00040000) and WS_EX_NOACTIVATE (0x08000000).
        assert_ne!(b_style & 0x0004_0000, 0);
        assert_ne!(b_ex & 0x0800_0000, 0);
        assert_eq!(b_ex & 0x0000_0008, 0); // not topmost when always_on_top == false
        assert!(!b_act);
        // Exclusive strips WS_THICKFRAME and WS_EX_NOACTIVATE, sets WS_EX_TOPMOST + WS_EX_APPWINDOW, and activates.
        assert_eq!(e_style & 0x0004_0000, 0);
        assert_eq!(e_ex & 0x0800_0000, 0);
        assert_ne!(e_ex & 0x0000_0008, 0);
        assert_ne!(e_ex & 0x0004_0000, 0);
        assert!(e_act);
    }

    #[test]
    fn win32_move_and_resize_events_propagate_moved_coordinates() {
        let (mut x, mut y) = (100, 120);
        // Move-only updates (x, y) and flags moved_changed with no surface resize.
        let (moved, resize) =
            apply_win32_move_resize(&mut x, &mut y, 640, 360, Some((320, 180)), None);
        assert!(moved);
        assert_eq!(resize, None);
        assert_eq!((x, y), (320, 180));

        // Negative multi-monitor move propagates accurately.
        let (moved, resize) =
            apply_win32_move_resize(&mut x, &mut y, 640, 360, Some((-1920, -120)), None);
        assert!(moved);
        assert_eq!(resize, None);
        assert_eq!((x, y), (-1920, -120));

        // Identical coordinates emit no spurious geometry change.
        let (moved, resize) = apply_win32_move_resize(
            &mut x,
            &mut y,
            640,
            360,
            Some((-1920, -120)),
            Some((640, 360)),
        );
        assert!(!moved);
        assert_eq!(resize, None);

        // Simultaneous move + resize updates (x, y) and requests surface resize.
        let (moved, resize) =
            apply_win32_move_resize(&mut x, &mut y, 640, 360, Some((50, 75)), Some((1280, 720)));
        assert!(moved);
        assert_eq!(resize, Some((1280, 720)));
        assert_eq!((x, y), (50, 75));

        // Resize-only preserves moved (x, y).
        let (moved, resize) =
            apply_win32_move_resize(&mut x, &mut y, 1280, 720, None, Some((800, 600)));
        assert!(!moved);
        assert_eq!(resize, Some((800, 600)));
        assert_eq!((x, y), (50, 75));
    }

    #[test]
    fn picture_resized_multicore_matches_single_worker_bit_for_bit() {
        let (sw, sh) = (320u32, 240u32);
        let mut rgba = Vec::with_capacity((sw * sh * 4) as usize);
        for y in 0..sh {
            for x in 0..sw {
                rgba.extend_from_slice(&[
                    ((x * 7 + y * 3) & 0xff) as u8,
                    ((y * 11 + x) & 0xff) as u8,
                    ((x ^ y) & 0xff) as u8,
                    255,
                ]);
            }
        }
        let pic = ProjectorPicture {
            width: sw,
            height: sh,
            rgba,
        };
        let single = pic
            .resized_with_workers(512, 384, 1)
            .expect("single-worker resize");
        let multi = pic
            .resized_with_workers(512, 384, 4)
            .expect("4-worker resize");
        let auto = pic.resized(512, 384).expect("auto multicore resize");
        assert_eq!(single, multi);
        assert_eq!(single, auto);
        if crate::memory_budget::host_cpu_cores() > 1 {
            assert!(
                projector_worker_count(384, 512 * 384) > 1,
                "R4 multicore baseline must fan out above PARALLEL_PIXEL_THRESHOLD on multi-core hosts"
            );
        }
    }
}
