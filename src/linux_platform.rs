//! Linux X11/Cairo/GTK windowing bridge over disc-os-ffi.
pub use disc_os_ffi::platform_linux::{
    clip, confirm, cursor, dispatch_message, get_client_rect, get_key_state, init_threads, library,
    peek_message, pick, start, symbol, test_key, translate_message, DvdWindow, Msg, Rect, H, QUIT,
};

pub struct Canvas(disc_os_ffi::platform_linux::Canvas);

impl Canvas {
    pub fn new(w: i32, h: i32) -> Self {
        Self(disc_os_ffi::platform_linux::Canvas::new(w, h))
    }
}

impl std::ops::Deref for Canvas {
    type Target = disc_os_ffi::platform_linux::Canvas;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for Canvas {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}
