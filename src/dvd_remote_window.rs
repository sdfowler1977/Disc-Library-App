//! Manual DVD navigation runs in the existing reader process. It owns one
//! embedded video surface and never opens a second optical read. The headless
//! navigation engine behind these buttons lives in `dvd_remote`.
use crate::{disc::R, native::*, paint::*};
use std::{
    sync::atomic::Ordering,
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Navigate(i32),
    Menu,
    Next,
    StopPreview,
    Use,
    Cancel,
}
#[derive(Clone, Copy)]
struct Button(i32, i32, i32, i32, &'static str, Action);
use Action::*;
const BUTTONS: [Button; 10] = [
    Button(80, 478, 52, 36, "↑", Navigate(1)),
    Button(80, 562, 52, 36, "↓", Navigate(2)),
    Button(20, 520, 52, 36, "←", Navigate(3)),
    Button(140, 520, 52, 36, "→", Navigate(4)),
    Button(80, 520, 52, 36, "OK", Navigate(0)),
    Button(216, 552, 100, 42, "Main menu", Menu),
    Button(324, 552, 88, 42, "Next title", Next),
    Button(420, 552, 120, 42, "Stop preview", StopPreview),
    Button(548, 552, 74, 42, "Cancel", Cancel),
    Button(630, 552, 110, 42, "Start copy", Use),
];
fn hit(x: i32, y: i32) -> Option<Action> {
    BUTTONS
        .iter()
        .find(|&&Button(l, t, w, h, _, _)| x >= l && y >= t && x < l + w && y < t + h)
        .map(|b| b.5)
}
fn key(v: usize) -> Option<Action> {
    match v {
        27 => Some(Cancel),
        13 | 32 => Some(Navigate(0)),
        38 => Some(Navigate(1)),
        40 => Some(Navigate(2)),
        37 => Some(Navigate(3)),
        39 => Some(Navigate(4)),
        77 => Some(Menu),
        78 => Some(Next),
        83 => Some(StopPreview),
        85 => Some(Use),
        _ => None,
    }
}
/// The operations panel shares the navigation keys with the preview window.
/// Enter and space retain their usual focused-control behavior on the panel.
pub(crate) fn navigation_button(code: usize) -> Option<&'static str> {
    match key(code) {
        Some(Navigate(1)) => Some("up"),
        Some(Navigate(2)) => Some("down"),
        Some(Navigate(3)) => Some("left"),
        Some(Navigate(4)) => Some("right"),
        Some(Menu) => Some("menu"),
        Some(Next) => Some("title"),
        _ => match code {
            33 => Some("previous"),
            34 => Some("next"),
            36 => Some("top_menu"),
            _ => None,
        },
    }
}
fn draw(
    c: &mut Canvas,
    title: &str,
    status: &str,
    hint: &str,
    enabled: bool,
    hover: Option<Action>,
) {
    c.data().fill(0x080f1a);
    c.disc(36, 29, 15, false);
    c.txt(63, 13, 515, title, 21, true, WHITE);
    c.dot(617, 30, 4, CYAN);
    c.txt(630, 18, 108, if enabled {"PREVIEW"} else {"DVD MENU"}, 14, true, CYAN);
    c.panel(18, 56, 724, 409, 6, 0, LINE);
    c.txt(
        216,
        480,
        524,
        status,
        18,
        true,
        if enabled { GREEN } else { WHITE },
    );
    c.txt(216, 510, 524, hint, 14, false, SOFT);
    for Button(x, y, w, h, label, k) in BUTTONS {
        let off = matches!(k,Use|StopPreview) && !enabled;
        let hot = hover == Some(k) && !off;
        let (bg, fg) = if off {
            (PANEL, MUTED)
        } else if k == Use {
            (CYAN, DARK)
        } else if k == Navigate(0) {
            (0x13303e, CYAN)
        } else {
            (FIELD, WHITE)
        };
        c.panel(
            x,
            y,
            w,
            h,
            8,
            if hot { mix(bg, 0xc9ffff, 0.16) } else { bg },
            if hot || k == Use && enabled {
                CYAN
            } else {
                LINE
            },
        );
        c.center(
            x,
            y,
            w,
            h,
            label,
            if matches!(k, Navigate(1..=4)) { 21 } else { 15 },
            true,
            fg,
        );
    }
}
pub struct Remote {
    pub window: DvdWindow,
    canvas: Canvas,
    title: String,
    hover: Option<Action>,
    down: Option<Action>,
    dirty: bool,
    status: String,
    hint: String,
    enabled: bool,
    last: Instant,
}
impl Remote {
    pub fn open(title: &str, hidden: bool) -> R<Self> {
        let window = DvdWindow::create(&format!("Disc Library  /  {title}"), hidden)?;
        let mut canvas = Canvas::new(
            (760. * window.scale).round() as i32,
            (612. * window.scale).round() as i32,
        );
        canvas.scale = window.scale;
        let mut r = Self {
            window,
            canvas,
            title: title.into(),
            hover: None,
            down: None,
            dirty: true,
            status: String::new(),
            hint: String::new(),
            enabled: false,
            last: Instant::now(),
        };
        r.render(
            "Opening disc…",
            "Use arrows and Enter or click a disc menu item.",
            false,
        );
        Ok(r)
    }
    pub fn render(&mut self, status: &str, hint: &str, enabled: bool) {
        if self.dirty
            || status != self.status
            || hint != self.hint
            || enabled != self.enabled
            || self.last.elapsed() >= Duration::from_secs(1)
        {
            self.status = status.into();
            self.hint = hint.into();
            self.enabled = enabled;
            draw(
                &mut self.canvas,
                &self.title,
                status,
                hint,
                enabled,
                self.hover,
            );
            self.canvas.show(self.window.hwnd);
            self.dirty = false;
            self.last = Instant::now()
        }
    }
    #[cfg(all(test,target_os="linux"))]
    pub fn test_key(&self,k:usize){crate::native::test_key(self.window.hwnd,k);}
    #[cfg(all(test,windows))]
    pub fn test_key(&self, k: usize) {
        assert!(post_key_message(self.window.hwnd, k));
    }
    pub fn poll(&mut self) -> Option<Action> {
        let mut m = Msg::default();
        while peek_message(&mut m) {
            if m.id == 0x100 {
                if let Some(v) = key(m.wp) {
                    if m.lp & (1 << 30) == 0 {
                        return Some(v);
                    }
                    continue;
                }
            }
            if m.hwnd == self.window.hwnd {
                match m.id {
                    0x200 | 0x201 | 0x202 => {
                        let k = hit(
                            (m.lp as i16 as f32 / self.window.scale) as i32,
                            ((m.lp >> 16) as i16 as f32 / self.window.scale) as i32,
                        );
                        if k != self.hover {
                            self.hover = k;
                            self.dirty = true;
                        }
                        cursor(k.is_some() && (!matches!(k,Some(Use|StopPreview)) || self.enabled));
                        if m.id == 0x201 {
                            self.window.focus();
                            self.down = k;
                        }
                        if m.id == 0x202 && self.down.take() == k && k.is_some() {
                            return k;
                        }
                    }
                    15 | 5 => self.dirty = true,
                    _ => {}
                }
            }
            translate_message(&m);
            dispatch_message(&m);
            if QUIT.load(Ordering::Relaxed) {
                return Some(Cancel);
            }
        }
        QUIT.load(Ordering::Relaxed).then_some(Cancel)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hidden_remote_events() {
        let mut remote = Remote::open("DVD control test", true).unwrap();
        for (k, a) in [
            (38, Navigate(1)),
            (40, Navigate(2)),
            (37, Navigate(3)),
            (39, Navigate(4)),
            (13, Navigate(0)),
            (77, Menu),
            (78, Next),
            (83, StopPreview),
            (85, Use),
            (27, Cancel),
        ] {
            remote.test_key(k);
            assert_eq!(remote.poll(), Some(a));
        }
        if let Some(dir) = std::env::var_os("DISC_TEST_RENDER") {
            let mut c = Canvas::new(760, 612);
            c.scale = 1.;
            draw(
                &mut c,
                "DVD control test",
                "Title 1    /    1:39:43    /    16:9    /    ENG",
                "Preview stopped. Start copy saves the movie from chapter one.",
                true,
                None,
            );
            c.save(
                std::path::Path::new(&dir)
                    .join("remote.bmp")
                    .to_str()
                    .unwrap(),
            );
        }
    }
    #[test]
    fn dvd_remote_navigation_and_layout() {
        for Button(l, t, w, h, _, action) in BUTTONS {
            assert_eq!(hit(l + w / 2, t + h / 2), Some(action));
            assert!(l >= 0 && t >= 463 && l + w <= 760 && t + h <= 612);
            for Button(x, y, a, b, _, other) in BUTTONS {
                assert!(action == other || l + w <= x || x + a <= l || t + h <= y || y + b <= t);
            }
        }
        assert_eq!(hit(325, 211), None);
        assert_eq!(key(13), Some(Navigate(0)));
        assert_eq!(key(85), Some(Use));
        assert_eq!(key(27), Some(Cancel));
        assert_eq!(key(39), Some(Navigate(4)));
        assert_eq!(key(37), Some(Navigate(3)));
    }
}
