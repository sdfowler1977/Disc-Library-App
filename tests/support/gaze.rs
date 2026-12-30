// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Calibrated test chart. Independent iris displacement and lid opening
//! permit pixel measurements on decoded frames, including partial blinks.
pub const W: usize = 192;
pub const H: usize = 160;
pub const EYES: [i32; 2] = [60, 126];
pub const ROW: i32 = 58;

pub fn portrait(dx: i32, dy: i32, gap: i32) -> Vec<u8> {
    let mut frame = Vec::with_capacity(W * H * 4);
    for y in 0..H as i32 {
        for x in 0..W as i32 {
            let mut bgr = if (x - 93).pow(2) * 16 + (y - 82).pow(2) * 9 < 59000 {
                [110, 156, 197]
            } else {
                [94, 70, 52]
            };
            if ((y - 117).abs() <= 2 && (x - 93).abs() < 18)
                || ((y - 93).abs() < 2 && (x - 93).abs() < 8)
            {
                bgr = [60, 55, 112];
            }
            for cx in EYES {
                let (u, v) = (x - cx, y - ROW);
                if u.abs() <= 15 && (v + 14).abs() < 2 {
                    bgr = [38, 42, 50];
                }
                if gap == 0 && u.abs() < 16 && v.abs() <= 1 {
                    bgr = [30, 35, 40];
                }
                if gap > 0 && u * u * gap * gap + v * v * 16 * 16 <= gap * gap * 16 * 16 {
                    bgr = [225, 231, 233];
                    let d = (u - dx).pow(2) + (v - dy).pow(2);
                    if d <= 36 {
                        bgr = [85, 61, 34];
                    }
                    if d <= 9 {
                        bgr = [18, 16, 13];
                    }
                    if u == dx - 1 && v == dy - 1 {
                        bgr = [246, 241, 238];
                    }
                }
            }
            frame.extend_from_slice(&[bgr[0], bgr[1], bgr[2], 255]);
        }
    }
    frame
}
