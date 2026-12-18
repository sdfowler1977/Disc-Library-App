//! Thin safe wrapper around the existing dynamic libvlc runtime used for DVD menu playback.
//! Planned for replacement by DL-15 / DL-61 (swap (e)); no new dynamic loader is introduced here.

use std::ffi::{c_void, CStr, CString};
use std::path::Path;

type P = *mut c_void;

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryExW(path: *const u16, file: P, flags: u32) -> P;
    fn GetProcAddress(lib: P, name: *const u8) -> P;
}

pub enum OpenError {
    WrongArch(String),
    Other(String),
}

pub struct DvdMenuPlayer {
    vlc: P,
    player: P,
    play_fn: unsafe extern "C" fn(P) -> i32,
    pause_fn: unsafe extern "C" fn(P, i32),
    stop_fn: unsafe extern "C" fn(P),
    release_fn: unsafe extern "C" fn(P),
    close_fn: unsafe extern "C" fn(P),
    title_fn: unsafe extern "C" fn(P) -> i32,
    title_count_fn: unsafe extern "C" fn(P) -> i32,
    chapter_fn: unsafe extern "C" fn(P) -> i32,
    length_fn: unsafe extern "C" fn(P) -> i64,
    time_fn: unsafe extern "C" fn(P) -> i64,
    jump_fn: unsafe extern "C" fn(P, i32),
    nav_fn: unsafe extern "C" fn(P, i32),
    snap_fn: unsafe extern "C" fn(P, u32, *const i8, u32, u32) -> i32,
    audio_fn: unsafe extern "C" fn(P) -> i32,
    #[cfg(target_os = "linux")]
    attach_fn: unsafe extern "C" fn(P, u32),
    #[cfg(windows)]
    attach_fn: unsafe extern "C" fn(P, isize),
    keys_fn: unsafe extern "C" fn(P, u32),
    mouse_fn: unsafe extern "C" fn(P, u32),
}

impl DvdMenuPlayer {
    pub fn open(dir: &Path, media_url: &str, interactive: bool) -> Result<Self, OpenError> {
        #[cfg(windows)]
        let lib = {
            let path = dir.join("libvlc.dll");
            let utf: Vec<_> = path
                .to_string_lossy()
                .encode_utf16()
                .chain(Some(0))
                .collect();
            // SAFETY: utf is a NUL-terminated UTF-16 DLL path; LOAD_WITH_ALTERED_SEARCH_PATH | LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR (0x1100) is valid.
            unsafe { LoadLibraryExW(utf.as_ptr(), std::ptr::null_mut(), 0x1100) }
        };
        #[cfg(target_os = "linux")]
        let lib = {
            let _ = dir;
            crate::platform_linux::init_threads();
            // SAFETY: loads the existing system libvlc.so.5 runtime on Linux.
            let h = unsafe { crate::platform_linux::library("libvlc.so.5") };
            if h.is_null() {
                return Err(OpenError::Other(
                    "Install the system VLC 3 runtime with DVD playback support.".into(),
                ));
            }
            h
        };
        #[cfg(target_os = "linux")]
        use crate::platform_linux::symbol as GetProcAddress;

        if lib.is_null() {
            let err = std::io::Error::last_os_error();
            #[cfg(windows)]
            if err.raw_os_error() == Some(193) {
                return Err(OpenError::WrongArch(format!(
                    "Matching VLC runtime required: {err}"
                )));
            }
            return Err(OpenError::Other(format!(
                "Matching VLC runtime required: {err}"
            )));
        }

        macro_rules! api {
            ($n:ident, $t:ty) => {{
                // SAFETY: lib is a non-null module handle and the symbol name is NUL-terminated ASCII.
                let p = unsafe {
                    GetProcAddress(lib, concat!("libvlc_", stringify!($n), "\0").as_ptr())
                };
                if p.is_null() {
                    return Err(OpenError::Other(stringify!($n).to_string()));
                }
                // SAFETY: The symbol name matches the C ABI signature of libvlc 3.x.
                unsafe { std::mem::transmute::<P, $t>(p) }
            }};
        }

        let init = api!(new, unsafe extern "C" fn(i32, *const *const i8) -> P);
        let open = api!(media_new_location, unsafe extern "C" fn(P, *const i8) -> P);
        let create = api!(media_player_new_from_media, unsafe extern "C" fn(P) -> P);
        let play_fn = api!(media_player_play, unsafe extern "C" fn(P) -> i32);
        let pause_fn = api!(media_player_set_pause, unsafe extern "C" fn(P, i32));
        let stop_fn = api!(media_player_stop, unsafe extern "C" fn(P));
        let release_fn = api!(media_player_release, unsafe extern "C" fn(P));
        let md_free = api!(media_release, unsafe extern "C" fn(P));
        let close_fn = api!(release, unsafe extern "C" fn(P));
        let title_fn = api!(media_player_get_title, unsafe extern "C" fn(P) -> i32);
        let title_count_fn = api!(media_player_get_title_count, unsafe extern "C" fn(P) -> i32);
        let chapter_fn = api!(media_player_get_chapter, unsafe extern "C" fn(P) -> i32);
        let length_fn = api!(media_player_get_length, unsafe extern "C" fn(P) -> i64);
        let time_fn = api!(media_player_get_time, unsafe extern "C" fn(P) -> i64);
        let jump_fn = api!(media_player_set_title, unsafe extern "C" fn(P, i32));
        let nav_fn = api!(media_player_navigate, unsafe extern "C" fn(P, i32));
        let snap_fn = api!(
            video_take_snapshot,
            unsafe extern "C" fn(P, u32, *const i8, u32, u32) -> i32
        );
        let audio_fn = api!(audio_get_track, unsafe extern "C" fn(P) -> i32);
        #[cfg(target_os = "linux")]
        let attach_fn = api!(media_player_set_xwindow, unsafe extern "C" fn(P, u32));
        #[cfg(windows)]
        let attach_fn = api!(media_player_set_hwnd, unsafe extern "C" fn(P, isize));
        let keys_fn = api!(video_set_key_input, unsafe extern "C" fn(P, u32));
        let mouse_fn = api!(video_set_mouse_input, unsafe extern "C" fn(P, u32));

        let args = [
            "--ignore-config",
            "--aout=dummy",
            if interactive { "--no-video-deco" } else { "--vout=dummy" },
            "--no-video-title-show",
            "--no-metadata-network-access",
            "--no-repeat",
            "--no-loop",
            "--quiet",
        ]
        .map(|s| CString::new(s).unwrap());
        let ptrs = args.each_ref().map(|v| v.as_ptr());
        // SAFETY: ptrs is a valid array of NUL-terminated C strings live for the duration of libvlc_new.
        let vlc = unsafe { init(ptrs.len() as i32, ptrs.as_ptr()) };
        if vlc.is_null() {
            return Err(OpenError::Other("Unable to initialize playback".into()));
        }
        let url_c = CString::new(media_url).map_err(|e| OpenError::Other(e.to_string()))?;
        // SAFETY: vlc is a valid libvlc_instance_t and url_c is a NUL-terminated C string.
        let m = unsafe { open(vlc, url_c.as_ptr()) };
        if m.is_null() {
            // SAFETY: vlc is a valid libvlc_instance_t being released on error.
            unsafe { close_fn(vlc) };
            return Err(OpenError::Other("Unable to open DVD".into()));
        }
        // SAFETY: m is a valid libvlc_media_t; md_free releases our media reference after player creation.
        let player = unsafe { create(m) };
        unsafe { md_free(m) };
        if player.is_null() {
            // SAFETY: vlc is a valid libvlc_instance_t being released on error.
            unsafe { close_fn(vlc) };
            return Err(OpenError::Other("No player".into()));
        }
        Ok(Self {
            vlc,
            player,
            play_fn,
            pause_fn,
            stop_fn,
            release_fn,
            close_fn,
            title_fn,
            title_count_fn,
            chapter_fn,
            length_fn,
            time_fn,
            jump_fn,
            nav_fn,
            snap_fn,
            audio_fn,
            attach_fn,
            keys_fn,
            mouse_fn,
        })
    }

    pub fn attach_screen(&self, screen: isize) {
        // SAFETY: self.player is a live libvlc_media_player_t; screen is the native window handle.
        unsafe {
            (self.attach_fn)(self.player, screen as _);
            (self.keys_fn)(self.player, 0);
            (self.mouse_fn)(self.player, 1);
        }
    }

    pub fn play(&self) -> i32 {
        // SAFETY: self.player is a live libvlc_media_player_t.
        unsafe { (self.play_fn)(self.player) }
    }

    pub fn set_pause(&self, paused: i32) {
        // SAFETY: self.player is a live libvlc_media_player_t.
        unsafe { (self.pause_fn)(self.player, paused) }
    }

    pub fn title(&self) -> i32 {
        // SAFETY: self.player is a live libvlc_media_player_t.
        unsafe { (self.title_fn)(self.player) }
    }

    pub fn title_count(&self) -> i32 {
        // SAFETY: self.player is a live libvlc_media_player_t.
        unsafe { (self.title_count_fn)(self.player) }
    }

    pub fn chapter(&self) -> i32 {
        // SAFETY: self.player is a live libvlc_media_player_t.
        unsafe { (self.chapter_fn)(self.player) }
    }

    pub fn length(&self) -> i64 {
        // SAFETY: self.player is a live libvlc_media_player_t.
        unsafe { (self.length_fn)(self.player) }
    }

    pub fn time(&self) -> i64 {
        // SAFETY: self.player is a live libvlc_media_player_t.
        unsafe { (self.time_fn)(self.player) }
    }

    pub fn set_title(&self, t: i32) {
        // SAFETY: self.player is a live libvlc_media_player_t.
        unsafe { (self.jump_fn)(self.player, t) }
    }

    pub fn navigate(&self, n: i32) {
        // SAFETY: self.player is a live libvlc_media_player_t.
        unsafe { (self.nav_fn)(self.player, n) }
    }

    pub fn snapshot(&self, path: &CStr) -> i32 {
        // SAFETY: self.player is a live libvlc_media_player_t and path is a NUL-terminated CStr.
        unsafe { (self.snap_fn)(self.player, 0, path.as_ptr(), 0, 0) }
    }

    pub fn audio_track(&self) -> i32 {
        // SAFETY: self.player is a live libvlc_media_player_t.
        unsafe { (self.audio_fn)(self.player) }
    }
}

impl Drop for DvdMenuPlayer {
    fn drop(&mut self) {
        // SAFETY: self.player and self.vlc are valid handles owned exclusively by self; stop/release/close once on Drop.
        unsafe {
            (self.stop_fn)(self.player);
            (self.release_fn)(self.player);
            (self.close_fn)(self.vlc);
        }
    }
}
