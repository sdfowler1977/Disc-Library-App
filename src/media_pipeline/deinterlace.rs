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
    pub fn push(
        &mut self,
        y: Vec<u8>,
        cb: Vec<u8>,
        cr: Vec<u8>,
        width: usize,
        height: usize,
        top_first: bool,
    ) -> Option<Deinterlaced> {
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
                    &previous.y,
                    &next.y,
                    w,
                    h,
                    self.parity,
                    top_first,
                    true,
                    top,
                );
                bob_plane(
                    &previous.y,
                    &next.y,
                    w,
                    h,
                    self.parity,
                    top_first,
                    false,
                    bottom,
                );
                let (cw, ch) = (w / 2, h / 2);
                let mut cb = vec![0u8; cw * ch * 2];
                let (cb_top, cb_bottom) = cb.split_at_mut(cw * ch);
                bob_plane(
                    &previous.cb,
                    &next.cb,
                    cw,
                    ch,
                    self.parity,
                    top_first,
                    true,
                    cb_top,
                );
                bob_plane(
                    &previous.cb,
                    &next.cb,
                    cw,
                    ch,
                    self.parity,
                    top_first,
                    false,
                    cb_bottom,
                );
                let mut cr = vec![0u8; cw * ch * 2];
                let (cr_top, cr_bottom) = cr.split_at_mut(cw * ch);
                bob_plane(
                    &previous.cr,
                    &next.cr,
                    cw,
                    ch,
                    self.parity,
                    top_first,
                    true,
                    cr_top,
                );
                bob_plane(
                    &previous.cr,
                    &next.cr,
                    cw,
                    ch,
                    self.parity,
                    top_first,
                    false,
                    cr_bottom,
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

#[cfg(test)]
mod tests {
    use super::*;

    fn picture(value: u8) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        (vec![value; 4 * 4], vec![128; 2 * 2], vec![128; 2 * 2])
    }

    #[test]
    fn a_still_picture_keeps_its_first_field_and_rebuilds_the_second() {
        let mut deinterlacer = Deinterlacer::new(Parity::Auto);
        let (y, cb, cr) = picture(60);
        assert!(deinterlacer
            .push(y.clone(), cb.clone(), cr.clone(), 4, 4, true)
            .is_none());
        let (y2, cb2, cr2) = picture(60);
        let out = deinterlacer
            .push(y2, cb2, cr2, 4, 4, true)
            .expect("the second picture gives the first one back");
        // The even lines are the ones that were recorded.
        for line in 0..4 {
            for column in 0..4 {
                assert_eq!(
                    out.y[line * 4 + column],
                    if line % 2 == 0 { 60 } else { 60 }
                );
            }
        }
        assert_eq!(out.width, 4);
        assert_eq!(out.height, 4);
    }

    #[test]
    fn a_moving_picture_keeps_the_reading_of_its_own_moment() {
        let mut deinterlacer = Deinterlacer::new(Parity::Auto);
        // The first field of the first picture is dark, the first field of the
        // second picture is bright. The second field of the first picture sits
        // between them in time.
        let mut dark = vec![0u8; 4 * 4];
        for line in (0..4).step_by(2) {
            for column in 0..4 {
                dark[line * 4 + column] = 20;
            }
        }
        let mut bright = vec![0u8; 4 * 4];
        for line in (0..4).step_by(2) {
            for column in 0..4 {
                bright[line * 4 + column] = 200;
            }
        }
        assert!(deinterlacer
            .push(dark, vec![128; 4], vec![128; 4], 4, 4, true)
            .is_none());
        let out = deinterlacer
            .push(bright, vec![128; 4], vec![128; 4], 4, 4, true)
            .expect("the second picture gives the first one back");
        // The odd lines are the ones that were rebuilt. The pictures moved,
        // so the rebuilt line takes the edge-directed spatial side: the two
        // bracketing lines are dark (20) and smooth, giving 20, and the
        // space-time midpoint (110) only steadies it, (3*20 + 110 + 2) / 4 =
        // 43. The inverted branch took the temporal side, 110. Line one
        // starts at byte four of the plane.
        assert_eq!(
            out.y[4], 43,
            "the moving branch must take the spatial side, not the temporal midpoint"
        );
        // The even lines were recorded and are copied as they stand.
        assert_eq!(out.y[0], 20);
    }

    #[test]
    fn the_field_order_follows_the_picture_when_it_is_not_set() {
        let mut deinterlacer = Deinterlacer::new(Parity::Auto);
        // The two fields hold different levels, so the picture shows which
        // field was kept. The bottom field comes first, so its rows are the
        // odd ones.
        let mut picture = vec![0u8; 4 * 4];
        for line in (0..4).step_by(2) {
            for column in 0..4 {
                picture[line * 4 + column] = 200;
            }
        }
        for line in (1..4).step_by(2) {
            for column in 0..4 {
                picture[line * 4 + column] = 30;
            }
        }
        // The second picture is flat, so the held picture's second field is
        // rebuilt under motion while its first field stays as recorded.
        assert!(deinterlacer
            .push(picture.clone(), vec![128; 4], vec![128; 4], 4, 4, false)
            .is_none());
        let out = deinterlacer
            .push(vec![128; 4 * 4], vec![128; 4], vec![128; 4], 4, 4, false)
            .expect("the second picture gives the first one back");
        // The bottom field was taken as the first field: its rows (the odd
        // ones) were kept exactly.
        assert_eq!(out.y[4], 30);
        assert_eq!(out.y[12], 30);
        // The second field (the even rows) was rebuilt under motion: the two
        // bracketing first-field rows are 30 and the next picture reads 128,
        // giving (3*30 + (30+128)/2 + 2) / 4 = 42.
        assert_eq!(out.y[0], 42);
        assert_eq!(out.y[8], 42);
    }

    #[test]
    fn a_set_field_order_overrides_the_picture() {
        let mut deinterlacer = Deinterlacer::new(Parity::Top);
        // The picture records the bottom field first, but the top field is
        // held to be the first one here, so its rows are the even ones.
        let mut picture = vec![0u8; 4 * 4];
        for line in (0..4).step_by(2) {
            for column in 0..4 {
                picture[line * 4 + column] = 200;
            }
        }
        for line in (1..4).step_by(2) {
            for column in 0..4 {
                picture[line * 4 + column] = 30;
            }
        }
        assert!(deinterlacer
            .push(picture.clone(), vec![128; 4], vec![128; 4], 4, 4, false)
            .is_none());
        let out = deinterlacer
            .push(vec![128; 4 * 4], vec![128; 4], vec![128; 4], 4, 4, false)
            .expect("the second picture gives the first one back");
        // The even rows were kept as the first field.
        assert_eq!(out.y[0], 200);
        assert_eq!(out.y[8], 200);
        // The odd rows were rebuilt under motion: (3*200 + (200+128)/2 + 2) /
        // 4 = 191.
        assert_eq!(out.y[4], 191);
        assert_eq!(out.y[12], 191);
    }

    #[test]
    fn a_static_pattern_reconstructs_line_for_line_with_zero_combing() {
        // A structured still picture with a hard horizontal edge and a
        // gradient. Both fields hold the same picture, so every line must
        // survive exactly: the fixed static branch keeps the recorded second
        // field instead of averaging the bracketing first-field rows, which
        // is what softens every hard edge.
        let mut still = vec![0u8; 8 * 8];
        for line in 0..8 {
            for column in 0..8 {
                let value = 30 + 15 * line + if line >= 4 { 120 } else { 0 };
                still[line * 8 + column] = value as u8;
            }
        }
        let mut deinterlacer = Deinterlacer::new(Parity::Auto);
        assert!(deinterlacer
            .push(still.clone(), vec![128; 16], vec![128; 16], 8, 8, true)
            .is_none());
        let out = deinterlacer
            .push(still.clone(), vec![128; 16], vec![128; 16], 8, 8, true)
            .expect("the second picture gives the first one back");
        assert_eq!(out.y, still, "a static picture must survive line for line");
        assert_eq!(out.y[4 * 8], 210, "the hard edge must survive");
        assert_eq!(out.width, 8);
        assert_eq!(out.height, 8);
    }

    #[test]
    fn a_moving_diagonal_edge_is_interpolated_along_its_direction() {
        // A diagonal edge that moves one column between the two pictures.
        let mut previous = vec![0u8; 8 * 8];
        let mut next = vec![0u8; 8 * 8];
        for line in 0..8 {
            for column in 0..8 {
                previous[line * 8 + column] = if column < 2 + line { 60 } else { 200 };
                next[line * 8 + column] = if column < 3 + line { 60 } else { 200 };
            }
        }
        let mut deinterlacer = Deinterlacer::new(Parity::Auto);
        assert!(deinterlacer
            .push(previous.clone(), vec![128; 16], vec![128; 16], 8, 8, true)
            .is_none());
        let out = deinterlacer
            .push(next, vec![128; 16], vec![128; 16], 8, 8, true)
            .expect("the second picture gives the first one back");
        // At the pixel the edge crosses, the row above carries the step
        // (weight 1) and the row below is smooth (weight 8), so the estimate
        // follows the edge direction to the smooth side: (1*200 + 8*60 + 4) /
        // 9 = 76, steadied by the space-time midpoint 130 to (3*76 + 130 + 2)
        // / 4 = 90. The inverted branch returned the temporal side, 130.
        assert_eq!(
            out.y[1 * 8 + 2],
            90,
            "the edge-directed estimate, not the temporal side"
        );
        // Where the pictures agree the recorded second field is kept.
        assert_eq!(out.y[1 * 8 + 6], 200);
        // The first field is kept exactly.
        assert_eq!(&out.y[0..8], &previous[0..8]);
    }

    #[test]
    fn bob_mode_doubles_the_output_and_keeps_both_fields() {
        // One interlaced picture whose two fields hold different levels.
        let mut interlaced = vec![0u8; 4 * 4];
        for line in 0..4 {
            for column in 0..4 {
                interlaced[line * 4 + column] = if line % 2 == 0 { 100 } else { 200 };
            }
        }
        let mut deinterlacer = Deinterlacer::new(Parity::Auto).with_output_mode(OutputMode::Bob);
        let mut outputs: Vec<Deinterlaced> = Vec::new();
        assert!(deinterlacer
            .push(interlaced.clone(), vec![128; 4], vec![128; 4], 4, 4, true)
            .is_none());
        for index in 0..3 {
            let (y, cb, cr) = if index == 2 {
                (interlaced.clone(), vec![128; 4], vec![128; 4])
            } else {
                (vec![128u8; 4 * 4], vec![128; 4], vec![128; 4])
            };
            outputs.push(
                deinterlacer
                    .push(y, cb, cr, 4, 4, true)
                    .expect("each picture gives the one before it back"),
            );
        }
        let last = deinterlacer
            .flush()
            .expect("the held picture must not be dropped");
        // Four interlaced pictures leave as four pictures of twice the
        // height: two pictures' worth of lines for every picture that went in.
        assert_eq!(outputs.len(), 3);
        assert!(outputs
            .iter()
            .chain(std::iter::once(&last))
            .all(|out| out.width == 4 && out.height == 8));
        let lines: usize = outputs
            .iter()
            .chain(std::iter::once(&last))
            .map(|out| out.height)
            .sum();
        assert_eq!(lines, 32, "two pictures' worth of lines per picture in");
        // The first rebuilt picture keeps its first field on the even lines
        // of the top half and the recorded second field verbatim on the odd
        // lines of the bottom half: the second field was not discarded. The
        // top half is bytes 0..16 and the bottom half bytes 16..32; the
        // second field sits on the bottom half's odd lines, bytes 20 and 28.
        let first = &outputs[0];
        assert_eq!(first.y[0], 100);
        assert_eq!(first.y[8], 100);
        assert_eq!(first.y[20], 200);
        assert_eq!(first.y[28], 200);
        // The final picture leaves woven, with both of its fields.
        for (index, value) in last.y.iter().enumerate() {
            assert_eq!(*value, interlaced[index % 16]);
        }
    }

    #[test]
    fn a_static_stream_bobs_to_two_copies_of_the_picture() {
        let mut interlaced = vec![0u8; 4 * 4];
        for line in 0..4 {
            for column in 0..4 {
                interlaced[line * 4 + column] = if line % 2 == 0 { 100 } else { 200 };
            }
        }
        let mut deinterlacer = Deinterlacer::new(Parity::Auto).with_output_mode(OutputMode::Bob);
        assert!(deinterlacer
            .push(interlaced.clone(), vec![128; 4], vec![128; 4], 4, 4, true)
            .is_none());
        let out = deinterlacer
            .push(interlaced.clone(), vec![128; 4], vec![128; 4], 4, 4, true)
            .expect("the second picture gives the first one back");
        assert_eq!(out.height, 8);
        assert_eq!(out.width, 4);
        // A still stream leaves both field pictures exactly as recorded.
        for (index, value) in out.y.iter().enumerate() {
            assert_eq!(*value, interlaced[index % 16]);
        }
    }

    #[test]
    fn adaptive_push_passes_progressive_frames_untouched_and_deinterlaces_interlaced() {
        let mut frame_a = vec![0u8; 4 * 4];
        let mut frame_b = vec![0u8; 4 * 4];
        for line in 0..4 {
            for col in 0..4 {
                frame_a[line * 4 + col] = if line % 2 == 0 { 20 } else { 220 };
                frame_b[line * 4 + col] = if line % 2 == 0 { 220 } else { 20 };
            }
        }
        let mut deint = Deinterlacer::new(Parity::Auto);
        assert!(deint
            .push_adaptive(
                frame_a.clone(),
                vec![128; 4],
                vec![128; 4],
                4,
                4,
                true,
                true
            )
            .is_none());
        // Frame A was progressive -> returned bit-exact untouched even though Frame B moved!
        let out_prog = deint
            .push_adaptive(
                frame_b.clone(),
                vec![128; 4],
                vec![128; 4],
                4,
                4,
                true,
                false,
            )
            .expect("progressive frame emitted");
        assert_eq!(out_prog.y, frame_a, "progressive frame must pass untouched");
        // Frame B was interlaced -> deinterlaced against moving Frame A!
        let out_inter = deint
            .push_adaptive(
                frame_a.clone(),
                vec![128; 4],
                vec![128; 4],
                4,
                4,
                true,
                true,
            )
            .expect("interlaced frame emitted");
        assert_ne!(
            out_inter.y, frame_b,
            "moving interlaced frame must be deinterlaced"
        );
        // Final held progressive frame passes untouched on flush.
        let out_last = deint.flush().expect("flush");
        assert_eq!(out_last.y, frame_a);
    }

    #[test]
    fn bob_mode_passes_progressive_frames_untouched_without_stacking() {
        let mut frame = vec![0u8; 4 * 4];
        for line in 0..4 {
            for col in 0..4 {
                frame[line * 4 + col] = (line * 40 + col * 10 + 20) as u8;
            }
        }
        let mut deint = Deinterlacer::new(Parity::Auto).with_output_mode(OutputMode::Bob);
        assert!(deint
            .push_adaptive(frame.clone(), vec![128; 4], vec![128; 4], 4, 4, true, true)
            .is_none());
        let first = deint
            .push_adaptive(frame.clone(), vec![128; 4], vec![128; 4], 4, 4, true, true)
            .expect("first progressive frame emitted");
        assert_eq!((first.width, first.height), (4, 4));
        assert_eq!(first.y, frame);
        let flushed = deint.flush().expect("flushed progressive frame");
        assert_eq!((flushed.width, flushed.height), (4, 4));
        assert_eq!(flushed.y, frame);
    }
}
