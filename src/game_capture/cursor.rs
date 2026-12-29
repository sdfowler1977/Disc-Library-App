//! The pointer image a game capture composites over its own picture.
//!
//! A captured window never carries the pointer with it: the desktop draws the
//! cursor in a separate layer above every window. When a capture asks for the
//! cursor, the engine draws one itself so the frame it hands the compositor
//! and the recorder is what the viewer saw.

/// The arrow bitmap as row masks, sixteen bits per row, twenty-four rows.
const ARROW_ROWS: &[u16; 24] = &[
    0x8000, 0x9000, 0x8800, 0x8400, 0x8200, 0x8100, 0x8080, 0x8040, 0x8020, 0x8010, 0x8008, 0x8004,
    0x8002, 0xC001, 0xF000, 0xFC00, 0xFE00, 0xFF00, 0x3F80, 0x07C0, 0x01E0, 0x00F0, 0x0078, 0x0030,
];

/// Draw the pointer with its hot spot at `(x, y)` inside the frame.
///
/// Coordinates outside the frame clip the arrow instead of panicking, because
/// a target that moved between the grab and the composite can put the pointer
/// anywhere.
pub fn draw(frame: &mut crate::screen_capture::frame::Frame, x: i32, y: i32) {
    let width = frame.width as i32;
    let height = frame.height as i32;
    for row in 0..ARROW_ROWS.len() as i32 {
        let mask = ARROW_ROWS[row as usize];
        for column in 0..16 {
            if mask & (1 << (15 - column)) == 0 {
                continue;
            }
            let px = x + column;
            let py = y + row;
            if px < 0 || py < 0 || px >= width || py >= height {
                continue;
            }
            // The outline is drawn a shade darker than the fill so the arrow
            // stays readable over both a dark and a light picture.
            let outline = row < 14;
            let index = (py * width + px) as usize * 4;
            let Some(pixel) = frame.bgra.get_mut(index..index + 4) else {
                continue;
            };
            if outline {
                pixel[0] = 8;
                pixel[1] = 8;
                pixel[2] = 8;
            } else {
                pixel[0] = 245;
                pixel[1] = 245;
                pixel[2] = 245;
            }
            pixel[3] = 255;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_arrow_is_twenty_four_rows_of_sixteen_columns() {
        assert_eq!(ARROW_ROWS.len(), 24);
        assert!(ARROW_ROWS.iter().all(|row| *row != 0));
    }

    #[test]
    fn a_pointer_inside_the_frame_is_drawn() {
        let mut frame = crate::screen_capture::frame::Frame::new(64, 64, 0);
        draw(&mut frame, 4, 4);
        assert!(frame
            .bgra
            .windows(4)
            .any(|pixel| pixel == [245, 245, 245, 255]));
        assert!(frame.bgra.windows(4).any(|pixel| pixel == [8, 8, 8, 255]));
    }

    #[test]
    fn a_pointer_outside_the_frame_clips_instead_of_failing() {
        let mut frame = crate::screen_capture::frame::Frame::new(8, 8, 0);
        draw(&mut frame, -40, -40);
        draw(&mut frame, 100, 100);
        assert_eq!(frame.bgra.iter().filter(|&&b| b != 0).count(), 0);
    }
}
