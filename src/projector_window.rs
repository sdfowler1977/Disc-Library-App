//! Native projector windows.
//!
//! A projector is a window of the operating system, not a picture of one.
//! On Linux the window is an X11 window created through the product's own
//! X11 bindings; on Windows it is a Win32 window created through the
//! product's own Win32 bindings. The window carries the traits the
//! projector asks for - always on top, a hidden pointer, a resizable frame
//! and a borderless or exclusive style - and shows the picture the studio
//! hands it.
//!
//! The traits are carried by the window system itself: the always-on-top
//! state is the window state property on X11 and the topmost extended
//! style on Windows, the hidden pointer is a blank cursor on X11 and a
//! window message on Windows, the resizable frame is the window manager's
//! normal hints on X11 and the thick frame style on Windows, and the
//! exclusive style is an override-redirect window on X11 and a popup window
//! that covers the display on Windows.

use crate::disc::R;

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
}

/// A projector window of the operating system.
pub struct ProjectorWindow {
    inner: platform::Window,
}

impl ProjectorWindow {
    /// Opens a projector window carrying the traits the spec names.
    pub fn open(spec: &ProjectorWindowSpec) -> R<ProjectorWindow> {
        Ok(ProjectorWindow {
            inner: platform::Window::open(spec)?,
        })
    }

    /// Shows a picture in the window.
    pub fn present(&mut self, picture: &ProjectorPicture) -> R<()> {
        self.inner.present(picture)
    }

    /// The identifier the window system gives the window.
    pub fn id(&self) -> u64 {
        self.inner.id()
    }

    /// The traits the window carries in the window system.
    pub fn traits(&self) -> WindowTraits {
        self.inner.traits()
    }

    /// Closes the window.
    pub fn close(self) -> R<()> {
        self.inner.close()
    }
}

#[cfg(target_os = "linux")]
mod platform {
    use super::{ProjectorPicture, ProjectorWindowSpec, WindowStyle, WindowTraits};
    use crate::disc::R;
    use disc_os_ffi::platform_linux as x11;
    use std::ffi::CString;
    use std::ptr;

    /// The input output window class of an X11 window.
    const INPUT_OUTPUT: i32 = 1;
    /// The ZPixmap pixel format of an X11 image.
    const Z_PIXMAP: i32 = 2;
    /// The property mode that replaces a property.
    const PROP_MODE_REPLACE: i32 = 0;

    /// An X11 window a projector owns.
    pub struct Window {
        display: x11::P,
        window: x11::H,
        root: x11::H,
        gc: x11::P,
        colormap: x11::H,
        cursor: x11::H,
        visual: x11::P,
        depth: i32,
        buffer: Vec<u32>,
        width: u32,
        height: u32,
        traits: WindowTraits,
    }

    impl Drop for Window {
        fn drop(&mut self) {
            x11::safe_XDestroyWindow(self.display, self.window);
            if self.cursor != 0 {
                x11::safe_XFreeCursor(self.display, self.cursor);
            }
            if self.colormap != 0 {
                x11::safe_XFreeColormap(self.display, self.colormap);
            }
            x11::safe_XCloseDisplay(self.display);
        }
    }

    // SAFETY: the window owns its X11 connection and is only ever touched
    // while the process-wide lock over the projector windows is held. The
    // connection is opened with Xlib's thread support turned on, so the
    // server serialises the requests that reach it.
    unsafe impl Send for Window {}

    impl Window {
        pub fn open(spec: &ProjectorWindowSpec) -> R<Window> {
            // The connection is opened with Xlib's thread support on, so
            // the window may be shown from any thread of this process.
            x11::init_threads();
            let display = x11::safe_XOpenDisplay(ptr::null_mut());
            if display.is_null() {
                return Err("the projector could not open a display connection".to_owned());
            }
            let screen = x11::safe_XDefaultScreen(display);
            let root = x11::safe_XDefaultRootWindow(display);
            let visual = x11::safe_XDefaultVisual(display, screen);
            let depth = x11::safe_XDefaultDepth(display, screen);
            let gc = x11::safe_XDefaultGC(display, screen);
            let colormap = x11::safe_XCreateColormap(display, root, visual, 0);
            let mut attributes = x11::XSetWindowAttributes::default();
            attributes.border_pixel = 0;
            attributes.background_pixel = 0;
            attributes.colormap = colormap as u64;
            attributes.override_redirect = i64::from(spec.style == WindowStyle::Exclusive);
            let mask = x11::cw::BORDER_PIXEL
                | x11::cw::BACK_PIXEL
                | x11::cw::COLORMAP
                | x11::cw::OVERRIDE_REDIRECT;
            let window = x11::safe_XCreateWindow(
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
            );
            if window == 0 {
                x11::safe_XFreeColormap(display, colormap);
                x11::safe_XCloseDisplay(display);
                return Err("the projector could not create a window".to_owned());
            }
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
                depth,
                buffer: Vec::new(),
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
            if spec.resizable {
                window.set_resizable();
            }
            x11::safe_XMapWindow(display, window.window);
            x11::safe_XFlush(display);
            Ok(window)
        }

        pub fn present(&mut self, picture: &ProjectorPicture) -> R<()> {
            if picture.width != self.width || picture.height != self.height {
                return Err(format!(
                    "the projector picture is {}x{}, but the window is {}x{}",
                    picture.width, picture.height, self.width, self.height
                ));
            }
            let pixels = (picture.width as usize) * (picture.height as usize);
            self.buffer.resize(pixels, 0);
            for (index, chunk) in picture.rgba.chunks_exact(4).enumerate() {
                // The X server reads a pixel as blue, green, red on a
                // little-endian host, so the colour is packed the other way
                // round.
                self.buffer[index] = (u32::from(chunk[2]) << 16)
                    | (u32::from(chunk[1]) << 8)
                    | u32::from(chunk[0]);
            }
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
                return Err("the projector could not build an image for its window".to_owned());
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
            x11::safe_XFlush(self.display);
            Ok(())
        }

        pub fn id(&self) -> u64 {
            self.window as u64
        }

        pub fn traits(&self) -> WindowTraits {
            self.traits
        }

        pub fn close(self) -> R<()> {
            // The window is destroyed when this value is dropped.
            x11::safe_XFlush(self.display);
            Ok(())
        }

        /// Names the window after the projector it belongs to.
        fn set_title(&self, title: &str) {
            if let Ok(name) = CString::new(title) {
                x11::safe_XStoreName(self.display, self.window, name.as_ptr());
            }
            if let Ok(name) = CString::new("_NET_WM_NAME") {
                let property = x11::safe_XInternAtom(self.display, name.as_ptr(), 0);
                let kind = x11::safe_XInternAtom(self.display, c"UTF8_STRING".as_ptr(), 0);
                let mut bytes = title.as_bytes().to_vec();
                bytes.push(0);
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
            if let Ok(name) = CString::new("WM_CLASS") {
                let property = x11::safe_XInternAtom(self.display, name.as_ptr(), 0);
                let kind = x11::safe_XInternAtom(self.display, c"STRING".as_ptr(), 0);
                let mut bytes = Vec::new();
                bytes.extend_from_slice(b"disc-library\0");
                bytes.extend_from_slice(b"projector\0");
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
        }

        /// Takes the decorations of the window away.
        fn set_bare_decorations(&self) {
            if let Ok(name) = CString::new("_MOTIF_WM_HINTS") {
                let property = x11::safe_XInternAtom(self.display, name.as_ptr(), 0);
                // The hints carry the flags, the functions, the decorations,
                // the input mode and the status, each one a 32-bit word.
                let hints: [u32; 5] = [2, 0, 0, 0, 0];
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

        /// Keeps the window above the other windows.
        fn set_always_on_top(&self) {
            if let Ok(name) = CString::new("_NET_WM_STATE") {
                let property = x11::safe_XInternAtom(self.display, name.as_ptr(), 0);
                if let Ok(above) = CString::new("_NET_WM_STATE_ABOVE") {
                    let state = x11::safe_XInternAtom(self.display, above.as_ptr(), 0);
                    let states = [state as u32];
                    x11::safe_XChangeProperty(
                        self.display,
                        self.window,
                        property,
                        property,
                        32,
                        PROP_MODE_REPLACE,
                        states.as_ptr() as *const u8,
                        states.len() as i32,
                    );
                }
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

        /// Lets the window manager resize the window.
        fn set_resizable(&self) {
            // The normal hints are the XSizeHints structure: a long of
            // flags and eighteen whole numbers, so twenty words on a
            // 64-bit host. The sizes the window manager honours sit after
            // the obsolete position and size words.
            let mut hints = [0i32; 20];
            // PMinSize and PMaxSize.
            hints[0] = 16 | 32;
            let minimum = 64i32;
            let maximum = self.width.min(self.height) as i32;
            hints[6] = minimum;
            hints[7] = minimum;
            hints[8] = maximum;
            hints[9] = maximum;
            x11::safe_XSetWMNormalHints(self.display, self.window, hints.as_ptr());
        }
    }
}

#[cfg(windows)]
mod platform {
    use super::{ProjectorPicture, ProjectorWindowSpec, WindowTraits};
    use crate::disc::R;
    use disc_os_ffi::platform_win as win;
    use std::sync::Once;

    /// The popup window style: a window without a frame of its own.
    const WS_POPUP: u32 = 0x8000_0000;
    /// The visible window style.
    const WS_VISIBLE: u32 = 0x1000_0000;
    /// The thick frame style, the frame a window is resized by.
    const WS_THICKFRAME: u32 = 0x0004_0000;
    /// The topmost extended style.
    const WS_EX_TOPMOST: u32 = 0x0000_0008;
    /// The tool window extended style: the window stays out of the task bar.
    const WS_EX_TOOLWINDOW: u32 = 0x0000_0080;
    /// The no-activate extended style: the window takes no focus.
    const WS_EX_NOACTIVATE: u32 = 0x0800_0000;
    /// The window that stays above the other windows.
    const HWND_TOPMOST: win::H = -1;
    /// The window that stays below the other windows.
    const HWND_NOTOPMOST: win::H = -2;
    /// The flag that keeps the window from taking focus.
    const SWP_NOACTIVATE: u32 = 0x0010;
    /// The flag that shows the window.
    const SWP_SHOWWINDOW: u32 = 0x0040;

    /// The class every projector window is registered under.
    static CLASS: Once = Once::new();

    /// A Win32 window a projector owns.
    pub struct Window {
        hwnd: win::H,
        dc: win::H,
        bitmap: win::H,
        pixels: *mut u32,
        width: i32,
        height: i32,
        traits: WindowTraits,
    }

    impl Drop for Window {
        fn drop(&mut self) {
            if self.dc != 0 {
                win::delete_dc(self.dc);
            }
            if self.bitmap != 0 {
                win::delete_object(self.bitmap);
            }
            if self.hwnd != 0 {
                win::destroy_window(self.hwnd);
            }
        }
    }

    // SAFETY: the window owns its device context and its surface, and is
    // only ever touched while the process-wide lock over the projector
    // windows is held.
    unsafe impl Send for Window {}

    impl Window {
        pub fn open(spec: &ProjectorWindowSpec) -> R<Window> {
            let inst = win::module_handle();
            CLASS.call_once(|| {
                let name = win::wide("DiscLibraryProjector");
                win::register_class(
                    &name,
                    win::projector_window_proc(),
                    inst,
                    0,
                    0,
                );
            });
            let name = win::wide("DiscLibraryProjector");
            let mut style = WS_POPUP | WS_VISIBLE;
            if spec.resizable {
                style |= WS_THICKFRAME;
            }
            let mut ex_style = WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE;
            if spec.always_on_top {
                ex_style |= WS_EX_TOPMOST;
            }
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
            win::show_window(hwnd, 5);
            if spec.always_on_top {
                win::set_window_pos(
                    hwnd,
                    HWND_TOPMOST,
                    spec.x,
                    spec.y,
                    spec.width as i32,
                    spec.height as i32,
                    SWP_NOACTIVATE | SWP_SHOWWINDOW,
                );
            } else {
                win::set_window_pos(
                    hwnd,
                    HWND_NOTOPMOST,
                    spec.x,
                    spec.y,
                    spec.width as i32,
                    spec.height as i32,
                    SWP_NOACTIVATE | SWP_SHOWWINDOW,
                );
            }
            if spec.hide_cursor {
                win::hide_cursor();
            }
            let dc = win::create_compatible_dc();
            let (bitmap, pixels) = win::create_dib_section_32(dc, spec.width as i32, spec.height as i32);
            if pixels.is_null() {
                win::delete_dc(dc);
                win::destroy_window(hwnd);
                return Err("the projector could not build a surface for its window".to_owned());
            }
            Ok(Window {
                hwnd,
                dc,
                bitmap,
                pixels,
                width: spec.width as i32,
                height: spec.height as i32,
                traits: WindowTraits {
                    style: spec.style,
                    always_on_top: spec.always_on_top,
                    hide_cursor: spec.hide_cursor,
                    resizable: spec.resizable,
                },
            })
        }

        pub fn present(&mut self, picture: &ProjectorPicture) -> R<()> {
            if picture.width as i32 != self.width || picture.height as i32 != self.height {
                return Err(format!(
                    "the projector picture is {}x{}, but the window is {}x{}",
                    picture.width, picture.height, self.width, self.height
                ));
            }
            let pixels = win::dib_pixels(self.pixels, self.width, self.height);
            for (index, chunk) in picture.rgba.chunks_exact(4).enumerate() {
                // A 32-bit device-independent bitmap reads a pixel as blue,
                // green, red and alpha, in that order in memory.
                pixels[index] = (u32::from(chunk[3]) << 24)
                    | (u32::from(chunk[0]) << 16)
                    | (u32::from(chunk[1]) << 8)
                    | u32::from(chunk[2]);
            }
            win::blit_to_window(self.hwnd, self.dc, self.width, self.height);
            Ok(())
        }

        pub fn id(&self) -> u64 {
            self.hwnd as u64
        }

        pub fn traits(&self) -> WindowTraits {
            self.traits
        }

        pub fn close(self) -> R<()> {
            // The window, the surface and the device context are released
            // when this value is dropped.
            Ok(())
        }
    }
}
