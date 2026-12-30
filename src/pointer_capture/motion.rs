//! Positions are signed physical desktop pixels. Only the final viewport is
//! quantized, so subpixel movement is retained across successive samples.
use super::{Options, R};
use disc_os_ffi::capture_devices::CaptureRect as Rect;
use serde::Deserialize;

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Sample {
    pub time_ms: f64,
    pub x: i32,
    pub y: i32,
    #[serde(default)]
    pub buttons: u8,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Display {
    x: i32,
    y: i32,
    width: u32,
    height: u32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Track {
    #[serde(default)]
    displays: Option<Vec<Display>>,
    pub samples: Vec<Sample>,
}

impl Track {
    pub fn layout(&self, width: u32, height: u32) -> R<(Vec<Rect>, (i32, i32))> {
        let screens = match &self.displays {
            None => vec![Rect::new(0, 0, width, height)],
            Some(list) => list
                .iter()
                .map(|d| Rect::new(d.x, d.y, d.width, d.height))
                .collect(),
        };
        let x = screens
            .iter()
            .map(|r| r.x)
            .min()
            .ok_or("No displays in pointer_track")?;
        let y = screens.iter().map(|r| r.y).min().unwrap();
        let mut right = 0;
        let mut bottom = 0;
        for r in &screens {
            let w = i64::from(r.x) - i64::from(x) + i64::from(r.width);
            let h = i64::from(r.y) - i64::from(y) + i64::from(r.height);
            if r.width < 2
                || r.height < 2
                || w + i64::from(x) - 1 > i64::from(i32::MAX)
                || h + i64::from(y) - 1 > i64::from(i32::MAX)
            {
                return Err("Invalid pointer_track display bounds".into());
            }
            right = right.max(w);
            bottom = bottom.max(h);
        }
        if right != i64::from(width) || bottom != i64::from(height) {
            return Err(format!(
                "Pointer display layout must span the {width} × {height} source"
            ));
        }
        if self.samples.first().is_none_or(|p| p.time_ms != 0.0) {
            return Err("pointer_track samples must start at time_ms 0".into());
        }
        let mut last = 0.0;
        for (i, sample) in self.samples.iter().enumerate() {
            if !sample.time_ms.is_finite()
                || sample.time_ms < last
                || sample.buttons > 7
                || !screens.iter().any(|r| inside(*r, *sample))
            {
                return Err(format!("Invalid pointer_track sample {i}. Check time order, buttons and display bounds"));
            }
            last = sample.time_ms;
        }
        Ok((screens, (x, y)))
    }
}

fn inside(rect: Rect, p: Sample) -> bool {
    (0..i64::from(rect.width)).contains(&(i64::from(p.x) - i64::from(rect.x)))
        && (0..i64::from(rect.height)).contains(&(i64::from(p.y) - i64::from(rect.y)))
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Click {
    pub press: Sample,
    pub button: usize,
}

#[derive(Default)]
pub(super) struct Follow {
    pub current: Option<Sample>,
    pub clicks: Vec<Click>,
    pub presses: u64,
    pub switches: u64,
    pub moves: u64,
    pub padded: u64,
    pub first: Option<Rect>,
    pub last: Option<Rect>,
    screen: Option<Rect>,
    previous_ms: f64,
    origin: [f64; 2],
}

impl Follow {
    /// Process every transition, even a press and release between pictures.
    pub fn sample(&mut self, sample: Sample, options: &Options) {
        let pressed = sample.buttons & !self.current.map_or(0, |p| p.buttons);
        self.presses += u64::from(pressed.count_ones());
        if pressed != 0 && options.click_highlights {
            for button in 0..3 {
                if pressed & (1 << button) != 0 {
                    self.clicks.push(Click {
                        press: sample,
                        button,
                    });
                }
            }
        }
        self.current = Some(sample);
    }

    pub fn frame(&mut self, time_ms: f64, displays: &[Rect], options: &Options) -> R<Rect> {
        let p = self.current.ok_or("No pointer position for this frame")?;
        let screen = self
            .screen
            .filter(|r| inside(*r, p) && displays.contains(r))
            .or_else(|| displays.iter().copied().find(|r| inside(*r, p)))
            .ok_or("Pointer is outside the available displays")?;
        let w = screen.width.min(options.width);
        let h = screen.height.min(options.height);
        if w != options.width || h != options.height {
            self.padded += 1;
        }
        let changed = self.screen != Some(screen);
        self.switches += u64::from(changed && self.screen.is_some());
        let weight = if changed || options.smoothing_ms == 0.0 {
            1.0
        } else {
            -(-(time_ms - self.previous_ms) / options.smoothing_ms).exp_m1()
        };
        let axis = |previous: f64, pointer: i32, start: i32, extent: u32, size: u32| {
            let start = f64::from(start);
            let end = start + f64::from(extent - size);
            let at = f64::from(pointer);
            let target = (at - f64::from(size / 2)).clamp(start, end);
            // Fast movements must never leave the hot spot outside the picture.
            let low = start.max(at + 1.0 - f64::from(size));
            let high = end.min(at);
            (previous + (target - previous) * weight).clamp(low, high)
        };
        self.origin = [
            axis(self.origin[0], p.x, screen.x, screen.width, w),
            axis(self.origin[1], p.y, screen.y, screen.height, h),
        ];
        self.screen = Some(screen);
        self.previous_ms = time_ms;
        self.clicks
            .retain(|c| time_ms - c.press.time_ms < options.click_ms as f64);
        let rect = Rect::new(
            self.origin[0].round() as i32,
            self.origin[1].round() as i32,
            w,
            h,
        );
        self.moves += u64::from(self.last.is_some_and(|prev| prev != rect));
        self.first.get_or_insert(rect);
        self.last = Some(rect);
        Ok(rect)
    }
}
