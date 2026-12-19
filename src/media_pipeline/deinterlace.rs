//! Owned deinterlacer for interlaced video.
//!
//! An interlaced picture holds two fields in one frame, and the two fields
//! were taken at different times. Woven together they comb wherever anything
//! moved between the two fields. This module removes the combing in process.
//!
//! The field that comes first in the frame is kept exactly as it was
//! recorded. The field that comes second is rebuilt from the first field of
//! the frame before and the first field of the frame after, which bracket it
//! in time. Where the two readings agree the line is taken from the picture
//! itself, which keeps it sharp. Where they disagree the picture moved, and
//! the line is taken from the reading that is at the right moment, which
//! keeps the motion at the right speed.
//!
//! The deinterlacer holds one frame back, because the field that comes
//! second in a frame can only be rebuilt once the frame after it is known.

/// The difference between the two readings of a line, above which the
/// picture is taken to be moving.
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
        (line % 2 == 0) == top_first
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
    /// The height of the picture.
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
}

/// The deinterlacer, which carries the pictures it still needs.
pub struct Deinterlacer {
    parity: Parity,
    previous: Option<Picture>,
}

impl Deinterlacer {
    /// Build a deinterlacer.
    pub fn new(parity: Parity) -> Self {
        Self {
            parity,
            previous: None,
        }
    }

    /// Give the deinterlacer a picture and take back the picture before it.
    ///
    /// The first picture given has no picture before it, so nothing comes
    /// back until the second one arrives.
    pub fn push(&mut self, y: Vec<u8>, cb: Vec<u8>, cr: Vec<u8>, width: usize, height: usize, top_first: bool) -> Option<Deinterlaced> {
        let current = Picture {
            y,
            cb,
            cr,
            width,
            height,
            top_first,
        };
        // The picture that was held is now the earlier one, and the picture
        // that was just given is the later one.
        let previous = self.previous.replace(current)?;
        let next = self.previous.as_ref()?;
        Some(self.rebuild(&previous, next))
    }

    /// Rebuild the picture between the two held pictures.
    fn rebuild(&self, previous: &Picture, next: &Picture) -> Deinterlaced {
        let top_first = match self.parity {
            Parity::Auto => previous.top_first,
            Parity::Top => true,
            Parity::Bottom => false,
        };
        Deinterlaced {
            y: plane(&previous.y, &next.y, previous.width, previous.height, top_first),
            cb: plane(&previous.cb, &next.cb, previous.width / 2, previous.height / 2, top_first),
            cr: plane(&previous.cr, &next.cr, previous.width / 2, previous.height / 2, top_first),
            width: previous.width,
            height: previous.height,
        }
    }
}

/// Rebuild one plane of a picture.
///
/// The lines of the first field are copied as they are. The lines of the
/// second field are read from the first field of the picture before and the
/// first field of the picture after, which surround them in time.
fn plane(previous: &[u8], next: &[u8], width: usize, height: usize, top_first: bool) -> Vec<u8> {
    let mut out = vec![0u8; width * height];
    for line in 0..height {
        if (line % 2 == 0) == top_first {
            // The first field is kept exactly as it was recorded.
            let start = line * width;
            out[start..start + width].copy_from_slice(&previous[start..start + width]);
            continue;
        }
        // The lines above and below the missing one hold the first field, and
        // they surround it in time. The first and the last line of a picture
        // have only one line beside them, so that one is used for both.
        let before_line = if line == 0 { 1 } else { line - 1 };
        let after_line = if line + 1 >= height {
            height.saturating_sub(2)
        } else {
            line + 1
        };
        let before = &previous[before_line * width..][..width];
        let after = &next[after_line * width..][..width];
        let spatial = &previous[after_line * width..][..width];
        let start = line * width;
        for column in 0..width {
            let spatial = (i32::from(spatial[column]) + i32::from(previous[before_line * width + column])) / 2;
            let temporal = (i32::from(before[column]) + i32::from(after[column])) / 2;
            out[start + column] = if (spatial - temporal).abs() > MOTION_LIMIT {
                temporal as u8
            } else {
                spatial as u8
            };
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picture(value: u8) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        (
            vec![value; 4 * 4],
            vec![128; 2 * 2],
            vec![128; 2 * 2],
        )
    }

    #[test]
    fn a_still_picture_keeps_its_first_field_and_rebuilds_the_second() {
        let mut deinterlacer = Deinterlacer::new(Parity::Auto);
        let (y, cb, cr) = picture(60);
        assert!(deinterlacer.push(y.clone(), cb.clone(), cr.clone(), 4, 4, true).is_none());
        let (y2, cb2, cr2) = picture(60);
        let out = deinterlacer
            .push(y2, cb2, cr2, 4, 4, true)
            .expect("the second picture gives the first one back");
        // The even lines are the ones that were recorded.
        for line in 0..4 {
            for column in 0..4 {
                assert_eq!(out.y[line * 4 + column], if line % 2 == 0 { 60 } else { 60 });
            }
        }
        assert_eq!(out.width, 4);
        assert_eq!(out.height, 4);
    }

    #[test]
    fn a_moving_picture_takes_the_reading_that_is_at_the_right_moment() {
        let mut deinterlacer = Deinterlacer::new(Parity::Auto);
        // The first field of the first picture is dark, the first field of the
        // second picture is bright. The line that is missing sits between
        // them in time, so it takes the middle of the two.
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
        // The odd lines are the ones that were rebuilt. They sit between the
        // two readings, so they take the middle of the two.
        assert!(
            out.y[4] > 90 && out.y[4] < 130,
            "odd line was {}",
            out.y[4]
        );
        // The even lines were recorded and are copied as they stand.
        assert_eq!(out.y[0], 20);
    }

    #[test]
    fn the_field_order_follows_the_picture_when_it_is_not_set() {
        let mut deinterlacer = Deinterlacer::new(Parity::Auto);
        // The two fields hold different levels, so the picture shows which
        // field was kept.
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
            .push(picture, vec![128; 4], vec![128; 4], 4, 4, false)
            .expect("the second picture gives the first one back");
        // The bottom field comes first here, so the odd lines were kept and
        // the even lines were rebuilt from them.
        assert_eq!(out.y[0], 30);
        assert_eq!(out.y[4], 30);
    }

    #[test]
    fn a_set_field_order_overrides_the_picture() {
        let mut deinterlacer = Deinterlacer::new(Parity::Top);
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
            .push(picture, vec![128; 4], vec![128; 4], 4, 4, false)
            .expect("the second picture gives the first one back");
        // The top field is held to be the first one here, so the even lines
        // were kept and the odd lines were rebuilt from them.
        assert_eq!(out.y[0], 200);
        assert_eq!(out.y[4], 200);
    }
}
