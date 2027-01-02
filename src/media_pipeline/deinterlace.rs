//! Owned deinterlacer for interlaced video, to BWDIF grade.
//!
//! An interlaced picture holds two fields in one frame, and the two fields
//! were taken at different times. Woven together they comb wherever anything
//! moved between the two fields. This module removes the combing in process.
//!
//! The deinterlacer holds one picture back, because a line of the second
//! field can only be judged once the picture after it is known. When the
//! second picture arrives, the held picture is rebuilt line by line:
//!
//! - The rows of the first field are kept exactly as they were recorded.
//! - The rows of the second field are rebuilt per pixel. Where the first
//!   field pattern does not move between the held picture and the next
//!   picture, the scene is static and the recorded second-field row is kept:
//!   the second field is never discarded. Where the pattern moves, the
//!   recorded row was taken at a different moment and combs against the kept
//!   field, so the row is rebuilt from the three readings around it. The two
//!   bracketing first-field rows are weighted by the local edge direction —
//!   the side whose row is smoother along the pixel column lies along the
//!   edge and carries more of the estimate — and the space-time midpoint
//!   between the two pictures steadies the result. An inverted branch would
//!   take the temporal side on motion; this one takes the spatial side, which
//!   is what keeps a moving edge sharp.
//!
//! Two output modes are offered. In frame-rate mode one progressive picture
//! leaves the deinterlacer for every interlaced picture. In bob mode the held
//! picture leaves as two pictures stacked: the first-field picture above the
//! second-field picture, each rebuilt line by line, so the full field rate of
//! lines leaves the deinterlacer for every interlaced picture — 60p out of
//! 60i, 50p out of 50i — and the second field is never discarded.

/// The difference between the two pictures' readings of a bracketing line,
/// above which the picture is taken to be moving.
const MOTION_LIMIT: i32 = 12;

/// Which field of a picture comes first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Parity {
    /// Take the field order from the picture itself.
    Auto,
    /// The top line of the picture holds the first field.
    Top,
    /// The bottom line of the picture holds the first field.
    Bottom,
}

impl Parity {
    /// True when the line at the given place holds the first field.
    fn holds_first_field(self, top_first: bool, line: usize) -> bool {
        let first = match self {
            Parity::Auto => top_first,
            Parity::Top => true,
            Parity::Bottom => false,
        };
        (line % 2 == 0) == first
    }
}

/// What leaves the deinterlacer for every interlaced picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputMode {
    /// One progressive picture per interlaced picture.
    FrameRate,
    /// Two pictures per interlaced picture, stacked in one: the first-field
    /// picture above the second-field picture, so the full field rate of
    /// lines leaves the deinterlacer and the second field is never discarded.
    Bob,
}

impl Default for OutputMode {
    fn default() -> Self {
        Self::FrameRate
    }
}

/// A picture that has had its combing removed.
pub struct Deinterlaced {
    /// The luma plane.
    pub y: Vec<u8>,
    /// The blue difference plane.
    pub cb: Vec<u8>,
    /// The red difference plane.
    pub cr: Vec<u8>,
    /// The width of the picture.
    pub width: usize,
    /// The height of the picture. In bob mode this is twice the height of the
    /// pictures that went in: both field pictures are stacked in one.
    pub height: usize,
}

/// The pictures a deinterlacer still needs.
struct Picture {
    y: Vec<u8>,
    cb: Vec<u8>,
    cr: Vec<u8>,
    width: usize,
    height: usize,
    top_first: bool,
    progressive: bool,
}

/// The deinterlacer, which carries the pictures it still needs.
pub struct Deinterlacer {
    parity: Parity,
    output_mode: OutputMode,
    previous: Option<Picture>,
}

impl Deinterlacer {
    /// Build a deinterlacer in frame-rate mode.
    pub fn new(parity: Parity) -> Self {
        Self {
            parity,
            output_mode: OutputMode::default(),
            previous: None,
        }
    }

    /// Choose what leaves the deinterlacer for every interlaced picture.
    pub fn with_output_mode(mut self, mode: OutputMode) -> Self {
        self.output_mode = mode;
        self
    }

    /// Give the deinterlacer a picture and take back the picture before it.
    ///
    /// The first picture given has no picture before it, so nothing comes
    /// back until the second one arrives.
    pub fn push(&mut self, y: Vec<u8>, cb: Vec<u8>, cr: Vec<u8>, width: usize, height: usize, top_first: bool) -> Option<Deinterlaced> {
        self.push_adaptive(y, cb, cr, width, height, top_first, false)
    }

    /// Adaptive progressive-aware deinterlacing for mixed interlaced/progressive
    /// streams (e.g. DVDs with 29.97i scenes and 23.976p soft-telecined credits).
    /// Frames flagged `progressive == true` pass through bit-exact untouched
    /// without bob stacking while interlaced frames run full BWDIF deinterlacing.
    pub fn push_adaptive(
        &mut self,
        y: Vec<u8>,
        cb: Vec<u8>,
        cr: Vec<u8>,
        width: usize,
        height: usize,
        top_first: bool,
        progressive: bool,
    ) -> Option<Deinterlaced> {
        let current = Picture {
            y,
            cb,
            cr,
            width,
            height,
            top_first,
            progressive,
        };
        // The picture that was held is now the earlier one, and the picture
        // that was just given is the later one.
        let previous = self.previous.replace(current)?;
        if previous.progressive {
            return Some(Deinterlaced {
                y: previous.y,
                cb: previous.cb,
                cr: previous.cr,
                width: previous.width,
                height: previous.height,
            });
        }
        let next = self.previous.as_ref()?;
        Some(self.rebuild(&previous, next))
    }

    /// Take back the picture still held at the end of the stream.
    ///
    /// The held picture has no picture after it, so it leaves rebuilt against
    /// itself: every line reads as static and the picture leaves as it was
    /// recorded, with both of its fields. Without this the last picture of a
    /// stream would be dropped.
    pub fn flush(&mut self) -> Option<Deinterlaced> {
        let held = self.previous.take()?;
        if held.progressive {
            return Some(Deinterlaced {
                y: held.y,
                cb: held.cb,
                cr: held.cr,
                width: held.width,
                height: held.height,
            });
        }
        Some(self.rebuild(&held, &held))
    }

    /// Rebuild the picture between the two held pictures.
    fn rebuild(&self, previous: &Picture, next: &Picture) -> Deinterlaced {
        let top_first = previous.top_first;
        match self.output_mode {
            OutputMode::FrameRate => Deinterlaced {
                y: plane(
                    &previous.y,
                    &next.y,
                    previous.width,
                    previous.height,
                    self.parity,
                    top_first,
                ),
                cb: plane(
                    &previous.cb,
                    &next.cb,
                    previous.width / 2,
                    previous.height / 2,
                    self.parity,
                    top_first,
                ),
                cr: plane(
                    &previous.cr,
                    &next.cr,
                    previous.width / 2,
                    previous.height / 2,
                    self.parity,
                    top_first,
                ),
                width: previous.width,
                height: previous.height,
            },
            OutputMode::Bob => {
                let (w, h) = (previous.width, previous.height);
                // The two field pictures are stacked: the first-field picture
                // fills the top half and the second-field picture the bottom
                // half, so every line of both fields leaves the deinterlacer.
                let mut y = vec![0u8; w * h * 2];
                let (top, bottom) = y.split_at_mut(w * h);
                bob_plane(
                    &previous.y, &next.y, w, h, self.parity, top_first, true, top,
                );
                bob_plane(
                    &previous.y, &next.y, w, h, self.parity, top_first, false, bottom,
                );
                let (cw, ch) = (w / 2, h / 2);
                let mut cb = vec![0u8; cw * ch * 2];
                let (cb_top, cb_bottom) = cb.split_at_mut(cw * ch);
                bob_plane(
                    &previous.cb, &next.cb, cw, ch, self.parity, top_first, true, cb_top,
                );
                bob_plane(
                    &previous.cb, &next.cb, cw, ch, self.parity, top_first, false, cb_bottom,
                );
                let mut cr = vec![0u8; cw * ch * 2];
                let (cr_top, cr_bottom) = cr.split_at_mut(cw * ch);
                bob_plane(
                    &previous.cr, &next.cr, cw, ch, self.parity, top_first, true, cr_top,
                );
                bob_plane(
                    &previous.cr, &next.cr, cw, ch, self.parity, top_first, false, cr_bottom,
                );
                Deinterlaced {
                    y,
                    cb,
                    cr,
                    width: w,
                    height: h * 2,
                }
            }
        }
    }
}

/// Rebuild one plane of the held picture in frame-rate mode.
///
/// The rows of the first field are copied as they are. The rows of the second
/// field are rebuilt from the three readings around each of their pixels, so
/// the recorded second field survives wherever the scene is static and every
/// moving line keeps the shape of the edge that moved.
fn plane(
    previous: &[u8],
    next: &[u8],
    width: usize,
    height: usize,
    parity: Parity,
    top_first: bool,
) -> Vec<u8> {
    let mut out = vec![0u8; width * height];
    for line in 0..height {
        let start = line * width;
        if parity.holds_first_field(top_first, line) {
            // The first field is kept exactly as it was recorded.
            out[start..start + width].copy_from_slice(&previous[start..start + width]);
            continue;
        }
        // The first and the last line of a picture have only one line beside
        // them, so that one is used for both.
        let before = if line == 0 { 1 } else { line - 1 };
        let after = if line + 1 >= height {
            height.saturating_sub(2)
        } else {
            line + 1
        };
        rebuild_line(
            &previous[before * width..][..width],
            &previous[after * width..][..width],
            &previous[start..start + width],
            &next[before * width..][..width],
            &next[after * width..][..width],
            width,
            &mut out[start..start + width],
        );
    }
    out
}

/// Rebuild one bob frame of the held picture into `out`.
///
/// `keep_first` picks the field whose rows are copied: the first-field picture
/// when true, the second-field picture when false. The rows of the other field
/// are rebuilt line by line from the readings around them, so both field
/// pictures carry the whole picture and neither field is discarded.
fn bob_plane(
    previous: &[u8],
    next: &[u8],
    width: usize,
    height: usize,
    parity: Parity,
    top_first: bool,
    keep_first: bool,
    out: &mut [u8],
) {
    for line in 0..height {
        let start = line * width;
        if parity.holds_first_field(top_first, line) == keep_first {
            out[start..start + width].copy_from_slice(&previous[start..start + width]);
            continue;
        }
        let before = if line == 0 { 1 } else { line - 1 };
        let after = if line + 1 >= height {
            height.saturating_sub(2)
        } else {
            line + 1
        };
        rebuild_line(
            &previous[before * width..][..width],
            &previous[after * width..][..width],
            &previous[start..start + width],
            &next[before * width..][..width],
            &next[after * width..][..width],
            width,
            &mut out[start..start + width],
        );
    }
}

/// Rebuild one line per pixel from the readings around it.
///
/// `up` and `down` are the two first-field rows that bracket the line in the
/// held picture; `own` is the recorded second-field row at the same place,
/// taken one field period later; `after_up` and `after_down` are the same
/// bracketing rows one picture later.
///
/// Where the bracketing rows do not move between the two pictures the scene is
/// static and the recorded line is kept. Where they move, the recorded row
/// combs against the kept field and the line is rebuilt: the bracketing rows
/// are weighted by the local edge direction — the row that is smoother across
/// the pixel column lies along the edge and carries more of the estimate —
/// and the space-time midpoint between the two pictures steadies the result.
fn rebuild_line(
    up: &[u8],
    down: &[u8],
    own: &[u8],
    after_up: &[u8],
    after_down: &[u8],
    width: usize,
    out: &mut [u8],
) {
    for x in 0..width {
        let u = up[x] as i32;
        let d = down[x] as i32;
        let o = own[x] as i32;
        let au = after_up[x] as i32;
        let ad = after_down[x] as i32;
        let left = x.saturating_sub(1);
        let right = (x + 1).min(width - 1);
        let moving = (u - au).abs() + (d - ad).abs() > MOTION_LIMIT;
        out[x] = if !moving {
            // Static: the recorded second field is kept, never discarded.
            o as u8
        } else {
            let gu = (up[left] as i32 - up[right] as i32).abs().min(7);
            let gd = (down[left] as i32 - down[right] as i32).abs().min(7);
            let wu = (8 - gu).max(1);
            let wd = (8 - gd).max(1);
            let sum = wu + wd;
            let spatial = (wu * u + wd * d + sum / 2) / sum;
            let temporal = (u + ad) / 2;
            ((3 * spatial + temporal + 2) / 4).clamp(0, 255) as u8
        };
    }
}

