//! Pure-Rust VP8 (RFC 6386) and Vorbis I encoders and decoders for native WebM
//! container input and output.
//!
//! Zero unsafe, zero external processes, playback-only headers.

use super::h264::DecodedYuvFrame;

type R<T> = Result<T, String>;

// ========================================================================= VP8

const VP8_DC_QLOOKUP: [i32; 128] = [
    4, 5, 6, 7, 8, 9, 10, 10, 11, 12, 13, 14, 15, 16, 17, 17,
    18, 19, 20, 20, 21, 21, 22, 22, 23, 23, 24, 25, 25, 26, 27, 28,
    29, 30, 31, 32, 33, 34, 35, 36, 37, 37, 38, 39, 40, 41, 42, 43,
    44, 45, 46, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58,
    59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74,
    75, 76, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89,
    91, 93, 95, 96, 98, 100, 101, 102, 104, 106, 108, 110, 112, 114, 116, 118,
    122, 124, 126, 128, 130, 132, 134, 136, 138, 140, 143, 145, 148, 151, 154, 157,
];

const VP8_AC_QLOOKUP: [i32; 128] = [
    4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
    20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35,
    36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51,
    52, 53, 54, 55, 56, 57, 58, 60, 62, 64, 66, 68, 70, 72, 74, 76,
    78, 80, 82, 84, 86, 88, 90, 92, 94, 96, 98, 100, 102, 104, 106, 108,
    110, 112, 114, 116, 119, 122, 125, 128, 131, 134, 137, 140, 143, 146, 149, 152,
    155, 158, 161, 164, 167, 170, 173, 177, 181, 185, 189, 193, 197, 201, 205, 209,
    213, 217, 221, 225, 229, 234, 239, 245, 249, 254, 259, 264, 269, 274, 279, 284,
];

const VP8_ZIGZAG: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];
const VP8_COEF_BANDS: [usize; 16] = [0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7];

/// RFC 6386 §13.4 default coefficient token probabilities `[plane][band][ctx][prob_idx]`.
const VP8_DEFAULT_COEF_PROBS: [[[[u8; 11]; 3]; 8]; 4] = [
    // Plane 0: Y after Y2
    [
        [[128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128], [128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128], [128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128]],
        [[253, 136, 254, 255, 228, 219, 128, 128, 128, 128, 128], [189, 129, 242, 255, 227, 213, 255, 219, 128, 128, 128], [106, 126, 227, 252, 214, 209, 255, 255, 128, 128, 128]],
        [[1, 98, 248, 255, 236, 226, 255, 255, 128, 128, 128], [181, 133, 238, 254, 221, 234, 255, 154, 128, 128, 128], [78, 134, 202, 247, 198, 180, 255, 219, 128, 128, 128]],
        [[1, 185, 249, 255, 243, 255, 128, 128, 128, 128, 128], [184, 150, 247, 255, 236, 224, 128, 128, 128, 128, 128], [77, 110, 216, 255, 236, 230, 128, 128, 128, 128, 128]],
        [[1, 101, 251, 255, 241, 255, 128, 128, 128, 128, 128], [170, 139, 241, 252, 236, 209, 255, 255, 128, 128, 128], [37, 116, 196, 243, 228, 255, 255, 255, 128, 128, 128]],
        [[1, 204, 254, 255, 245, 255, 128, 128, 128, 128, 128], [207, 160, 250, 255, 238, 128, 128, 128, 128, 128, 128], [102, 103, 231, 255, 211, 171, 128, 128, 128, 128, 128]],
        [[1, 152, 252, 255, 240, 255, 128, 128, 128, 128, 128], [177, 135, 243, 255, 234, 225, 128, 128, 128, 128, 128], [80, 129, 211, 255, 194, 224, 128, 128, 128, 128, 128]],
        [[1, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128], [246, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128], [255, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128]],
    ],
    // Plane 1: Y2
    [
        [[198, 35, 237, 223, 193, 187, 162, 160, 145, 155, 62], [131, 45, 198, 221, 172, 176, 220, 157, 252, 221, 1], [68, 47, 146, 208, 149, 167, 221, 162, 255, 223, 128]],
        [[1, 149, 241, 255, 221, 224, 255, 255, 128, 128, 128], [184, 141, 234, 253, 222, 220, 255, 199, 128, 128, 128], [81, 99, 181, 242, 176, 190, 249, 202, 255, 255, 128]],
        [[1, 129, 232, 253, 214, 197, 242, 196, 255, 255, 128], [99, 121, 210, 250, 201, 198, 255, 202, 128, 128, 128], [23, 91, 163, 242, 170, 187, 247, 210, 255, 255, 128]],
        [[1, 200, 246, 255, 234, 255, 128, 128, 128, 128, 128], [109, 178, 241, 255, 231, 245, 255, 255, 128, 128, 128], [44, 130, 201, 253, 205, 192, 255, 255, 128, 128, 128]],
        [[1, 132, 239, 251, 219, 209, 255, 165, 128, 128, 128], [94, 136, 225, 251, 218, 190, 255, 255, 128, 128, 128], [22, 100, 174, 245, 186, 161, 255, 199, 128, 128, 128]],
        [[1, 182, 249, 255, 232, 235, 128, 128, 128, 128, 128], [124, 143, 241, 255, 227, 234, 128, 128, 128, 128, 128], [35, 77, 181, 251, 193, 211, 255, 205, 128, 128, 128]],
        [[1, 157, 247, 255, 236, 231, 255, 255, 128, 128, 128], [121, 141, 235, 255, 225, 227, 255, 255, 128, 128, 128], [45, 99, 188, 251, 195, 217, 255, 224, 128, 128, 128]],
        [[1, 1, 251, 255, 213, 255, 128, 128, 128, 128, 128], [203, 1, 248, 255, 255, 128, 128, 128, 128, 128, 128], [137, 1, 177, 255, 224, 255, 128, 128, 128, 128, 128]],
    ],
    // Plane 2: UV
    [
        [[253, 9, 248, 251, 207, 208, 255, 192, 128, 128, 128], [175, 13, 224, 243, 193, 185, 249, 198, 255, 255, 128], [73, 17, 171, 221, 161, 179, 236, 167, 255, 234, 128]],
        [[1, 95, 247, 253, 212, 183, 255, 255, 128, 128, 128], [239, 90, 244, 250, 211, 209, 255, 255, 128, 128, 128], [155, 77, 195, 248, 188, 195, 255, 255, 128, 128, 128]],
        [[1, 24, 239, 251, 218, 219, 255, 205, 128, 128, 128], [201, 51, 219, 255, 196, 186, 128, 128, 128, 128, 128], [69, 46, 190, 239, 201, 218, 255, 228, 128, 128, 128]],
        [[1, 191, 251, 255, 255, 128, 128, 128, 128, 128, 128], [223, 165, 249, 255, 213, 255, 128, 128, 128, 128, 128], [141, 124, 248, 255, 255, 128, 128, 128, 128, 128, 128]],
        [[1, 16, 248, 255, 255, 128, 128, 128, 128, 128, 128], [190, 36, 230, 255, 236, 255, 128, 128, 128, 128, 128], [149, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128]],
        [[1, 226, 255, 128, 128, 128, 128, 128, 128, 128, 128], [247, 192, 255, 128, 128, 128, 128, 128, 128, 128, 128], [240, 128, 255, 128, 128, 128, 128, 128, 128, 128, 128]],
        [[1, 134, 252, 255, 255, 128, 128, 128, 128, 128, 128], [213, 62, 250, 255, 255, 128, 128, 128, 128, 128, 128], [55, 93, 255, 128, 128, 128, 128, 128, 128, 128, 128]],
        [[128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128], [128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128], [128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128]],
    ],
    // Plane 3: Y without Y2 (B_PRED)
    [
        [[202, 24, 213, 235, 186, 191, 220, 160, 240, 175, 255], [126, 38, 182, 232, 169, 184, 228, 174, 255, 187, 128], [61, 46, 138, 219, 151, 178, 240, 170, 255, 216, 128]],
        [[1, 112, 230, 250, 199, 191, 247, 159, 255, 255, 128], [166, 109, 228, 252, 211, 215, 255, 174, 128, 128, 128], [39, 77, 162, 232, 172, 180, 245, 178, 255, 255, 128]],
        [[1, 52, 220, 246, 198, 199, 249, 220, 255, 255, 128], [124, 74, 191, 243, 183, 193, 250, 221, 255, 255, 128], [24, 71, 130, 219, 154, 170, 243, 182, 255, 255, 128]],
        [[1, 182, 225, 249, 219, 240, 255, 224, 128, 128, 128], [149, 150, 226, 252, 216, 205, 255, 171, 128, 128, 128], [28, 108, 170, 242, 183, 194, 254, 223, 255, 255, 128]],
        [[1, 81, 230, 252, 204, 203, 255, 192, 128, 128, 128], [123, 102, 209, 247, 188, 196, 255, 233, 128, 128, 128], [20, 95, 153, 243, 164, 173, 255, 203, 128, 128, 128]],
        [[1, 222, 248, 255, 216, 213, 128, 128, 128, 128, 128], [168, 175, 246, 252, 235, 205, 255, 255, 128, 128, 128], [47, 116, 215, 255, 211, 212, 255, 255, 128, 128, 128]],
        [[1, 121, 236, 253, 212, 214, 255, 255, 128, 128, 128], [141, 84, 213, 252, 201, 202, 255, 219, 128, 128, 128], [42, 80, 160, 240, 162, 185, 255, 205, 128, 128, 128]],
        [[1, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128], [244, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128], [238, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128]],
    ],
];

const VP8_COEF_UPDATE_PROBS: [[[[u8; 11]; 3]; 8]; 4] = [
    [
        [[255; 11]; 3],
        [[176, 246, 255, 255, 255, 255, 255, 255, 255, 255, 255], [223, 241, 252, 255, 255, 255, 255, 255, 255, 255, 255], [249, 253, 253, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 244, 252, 255, 255, 255, 255, 255, 255, 255, 255], [234, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255], [253, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 246, 254, 255, 255, 255, 255, 255, 255, 255, 255], [239, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255], [254, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 248, 254, 255, 255, 255, 255, 255, 255, 255, 255], [251, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255], [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255], [251, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255], [254, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 254, 253, 255, 254, 255, 255, 255, 255, 255, 255], [250, 255, 254, 255, 254, 255, 255, 255, 255, 255, 255], [254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255; 11]; 3],
    ],
    [
        [[217, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255], [225, 252, 241, 253, 255, 255, 254, 255, 255, 255, 255], [234, 250, 241, 250, 253, 255, 253, 254, 255, 255, 255]],
        [[255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255], [223, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255], [238, 253, 254, 254, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 248, 254, 255, 255, 255, 255, 255, 255, 255, 255], [249, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255], [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 253, 255, 255, 255, 255, 255, 255, 255, 255, 255], [247, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255], [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 253, 255, 255, 255, 255, 255, 255, 255, 255, 255], [252, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255], [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255], [253, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255], [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255], [254, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255], [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255; 11]; 3],
    ],
    [
        [[186, 251, 250, 255, 255, 255, 255, 255, 255, 255, 255], [234, 251, 244, 254, 255, 255, 255, 255, 255, 255, 255], [251, 251, 243, 253, 254, 255, 254, 255, 255, 255, 255]],
        [[255, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255], [236, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255], [251, 253, 253, 254, 254, 255, 255, 255, 255, 255, 255]],
        [[255, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255], [254, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255], [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255], [254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255], [254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255], [254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255], [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255], [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255], [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255], [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255], [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255; 11]; 3],
    ],
    [
        [[248, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255], [250, 254, 252, 254, 255, 255, 255, 255, 255, 255, 255], [248, 254, 249, 253, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 253, 253, 255, 255, 255, 255, 255, 255, 255, 255], [246, 253, 253, 255, 255, 255, 255, 255, 255, 255, 255], [252, 254, 251, 254, 254, 255, 255, 255, 255, 255, 255]],
        [[255, 254, 252, 255, 255, 255, 255, 255, 255, 255, 255], [248, 254, 253, 255, 255, 255, 255, 255, 255, 255, 255], [253, 255, 254, 254, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 251, 254, 255, 255, 255, 255, 255, 255, 255, 255], [245, 251, 254, 255, 255, 255, 255, 255, 255, 255, 255], [253, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 251, 253, 255, 255, 255, 255, 255, 255, 255, 255], [252, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255], [255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 252, 255, 255, 255, 255, 255, 255, 255, 255, 255], [249, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255], [255, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 255, 253, 255, 255, 255, 255, 255, 255, 255, 255], [250, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255], [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255], [254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255], [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]],
    ],
];

const CAT1_PROBS: &[u8] = &[159];
const CAT2_PROBS: &[u8] = &[165, 145];
const CAT3_PROBS: &[u8] = &[173, 148, 140];
const CAT4_PROBS: &[u8] = &[176, 155, 140, 135];
const CAT5_PROBS: &[u8] = &[180, 157, 141, 134, 130];
const CAT6_PROBS: &[u8] = &[254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129];

/// RFC 6386 §7.2 VP8 Boolean Entropy Encoder.
struct BoolEncoder {
    out: Vec<u8>,
    bottom: u32,
    range: u32,
    bit_count: i32,
}

impl BoolEncoder {
    fn new() -> Self {
        Self {
            out: Vec::with_capacity(4096),
            bottom: 0,
            range: 255,
            bit_count: 24,
        }
    }

    fn write_bool(&mut self, bit: bool, prob: u8) {
        let split = 1 + (((self.range - 1) * u32::from(prob)) >> 8);
        if bit {
            self.bottom += split;
            self.range -= split;
        } else {
            self.range = split;
        }
        while self.range < 128 {
            self.range <<= 1;
            if (self.bottom & 0x8000_0000) != 0 {
                let mut i = self.out.len();
                while i > 0 {
                    i -= 1;
                    if self.out[i] == 255 {
                        self.out[i] = 0;
                    } else {
                        self.out[i] += 1;
                        break;
                    }
                }
            }
            self.bottom <<= 1;
            self.bit_count -= 1;
            if self.bit_count == 0 {
                self.out.push((self.bottom >> 24) as u8);
                self.bottom &= 0x00FF_FFFF;
                self.bit_count = 8;
            }
        }
    }

    fn write_literal(&mut self, val: u32, bits: u32) {
        for shift in (0..bits).rev() {
            self.write_bool(((val >> shift) & 1) != 0, 128);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        for _ in 0..32 {
            self.write_bool(false, 128);
        }
        self.out
    }
}

/// RFC 6386 §7.3 VP8 Boolean Entropy Decoder.
struct BoolDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    range: u32,
    value: u32,
    bit_count: i32,
}

impl<'a> BoolDecoder<'a> {
    fn new(data: &'a [u8]) -> Self {
        let b0 = u32::from(*data.first().unwrap_or(&0));
        let b1 = u32::from(*data.get(1).unwrap_or(&0));
        Self {
            data,
            pos: 2.min(data.len()),
            range: 255,
            value: (b0 << 8) | b1,
            bit_count: 0,
        }
    }

    fn read_bool(&mut self, prob: u8) -> bool {
        let split = 1 + (((self.range - 1) * u32::from(prob)) >> 8);
        let big_split = split << 8;
        let bit = if self.value >= big_split {
            self.range -= split;
            self.value -= big_split;
            true
        } else {
            self.range = split;
            false
        };
        while self.range < 128 {
            self.range <<= 1;
            self.value <<= 1;
            self.bit_count += 1;
            if self.bit_count == 8 {
                self.bit_count = 0;
                if self.pos < self.data.len() {
                    self.value |= u32::from(self.data[self.pos]);
                    self.pos += 1;
                }
            }
        }
        bit
    }

    fn read_literal(&mut self, bits: u32) -> u32 {
        let mut v = 0u32;
        for _ in 0..bits {
            v = (v << 1) | u32::from(self.read_bool(128));
        }
        v
    }

    fn read_signed(&mut self, bits: u32) -> i32 {
        let v = self.read_literal(bits) as i32;
        if self.read_bool(128) { -v } else { v }
    }
}

fn vp8_fdct4x4(input: &[i32; 16]) -> [i32; 16] {
    let mut tmp = [0i32; 16];
    for i in 0..4 {
        let r = i * 4;
        let a1 = (input[r] + input[r + 3]) * 8;
        let b1 = (input[r + 1] + input[r + 2]) * 8;
        let c1 = (input[r + 1] - input[r + 2]) * 8;
        let d1 = (input[r] - input[r + 3]) * 8;
        tmp[r] = a1 + b1;
        tmp[r + 2] = a1 - b1;
        tmp[r + 1] = (c1 * 2217 + d1 * 5352 + 14500) >> 12;
        tmp[r + 3] = (d1 * 2217 - c1 * 5352 + 7500) >> 12;
    }
    let mut out = [0i32; 16];
    for i in 0..4 {
        let a1 = tmp[i] + tmp[12 + i];
        let b1 = tmp[4 + i] + tmp[8 + i];
        let c1 = tmp[4 + i] - tmp[8 + i];
        let d1 = tmp[i] - tmp[12 + i];
        out[i] = (a1 + b1 + 7) >> 4;
        out[8 + i] = (a1 - b1 + 7) >> 4;
        out[4 + i] = ((c1 * 2217 + d1 * 5352 + 12000) >> 16) + i32::from(d1 != 0);
        out[12 + i] = (d1 * 2217 - c1 * 5352 + 51000) >> 16;
    }
    out
}

fn vp8_idct4x4(input: &[i32; 16]) -> [i32; 16] {
    const C1: i32 = 20091;
    const C2: i32 = 35468;
    let mut tmp = [0i32; 16];
    for i in 0..4 {
        let a1 = input[i] + input[8 + i];
        let b1 = input[i] - input[8 + i];
        let t1 = (input[4 + i] * C2) >> 16;
        let t2 = input[12 + i] + ((input[12 + i] * C1) >> 16);
        let c1 = t1 - t2;
        let t1 = input[4 + i] + ((input[4 + i] * C1) >> 16);
        let t2 = (input[12 + i] * C2) >> 16;
        let d1 = t1 + t2;
        tmp[i] = a1 + d1;
        tmp[12 + i] = a1 - d1;
        tmp[4 + i] = b1 + c1;
        tmp[8 + i] = b1 - c1;
    }
    let mut out = [0i32; 16];
    for i in 0..4 {
        let r = i * 4;
        let a1 = tmp[r] + tmp[r + 2];
        let b1 = tmp[r] - tmp[r + 2];
        let t1 = (tmp[r + 1] * C2) >> 16;
        let t2 = tmp[r + 3] + ((tmp[r + 3] * C1) >> 16);
        let c1 = t1 - t2;
        let t1 = tmp[r + 1] + ((tmp[r + 1] * C1) >> 16);
        let t2 = (tmp[r + 3] * C2) >> 16;
        let d1 = t1 + t2;
        out[r] = (a1 + d1 + 4) >> 3;
        out[r + 3] = (a1 - d1 + 4) >> 3;
        out[r + 1] = (b1 + c1 + 4) >> 3;
        out[r + 2] = (b1 - c1 + 4) >> 3;
    }
    out
}

fn vp8_fwht4x4(input: &[i32; 16]) -> [i32; 16] {
    let mut tmp = [0i32; 16];
    for i in 0..4 {
        let r = i * 4;
        let a1 = input[r] + input[r + 3];
        let b1 = input[r + 1] + input[r + 2];
        let c1 = input[r + 1] - input[r + 2];
        let d1 = input[r] - input[r + 3];
        tmp[r] = a1 + b1;
        tmp[r + 1] = c1 + d1;
        tmp[r + 2] = a1 - b1;
        tmp[r + 3] = d1 - c1;
    }
    let mut out = [0i32; 16];
    for i in 0..4 {
        let a1 = tmp[i] + tmp[12 + i];
        let b1 = tmp[4 + i] + tmp[8 + i];
        let c1 = tmp[4 + i] - tmp[8 + i];
        let d1 = tmp[i] - tmp[12 + i];
        out[i] = (a1 + b1) >> 1;
        out[4 + i] = (c1 + d1) >> 1;
        out[8 + i] = (a1 - b1) >> 1;
        out[12 + i] = (d1 - c1) >> 1;
    }
    out
}

fn vp8_iwht4x4(input: &[i32; 16]) -> [i32; 16] {
    let mut tmp = [0i32; 16];
    for i in 0..4 {
        let a1 = input[i] + input[12 + i];
        let b1 = input[4 + i] + input[8 + i];
        let c1 = input[4 + i] - input[8 + i];
        let d1 = input[i] - input[12 + i];
        tmp[i] = a1 + b1;
        tmp[4 + i] = c1 + d1;
        tmp[8 + i] = a1 - b1;
        tmp[12 + i] = d1 - c1;
    }
    let mut out = [0i32; 16];
    for i in 0..4 {
        let r = i * 4;
        let a1 = tmp[r] + tmp[r + 3];
        let b1 = tmp[r + 1] + tmp[r + 2];
        let c1 = tmp[r + 1] - tmp[r + 2];
        let d1 = tmp[r] - tmp[r + 3];
        out[r] = (a1 + b1 + 3) >> 3;
        out[r + 1] = (c1 + d1 + 3) >> 3;
        out[r + 2] = (a1 - b1 + 3) >> 3;
        out[r + 3] = (d1 - c1 + 3) >> 3;
    }
    out
}

fn vp8_predict_block(
    plane: &[u8],
    stride: usize,
    bx: usize,
    by: usize,
    size: usize,
    mode: u8,
    out: &mut [u8],
) {
    match mode {
        0 => {
            // DC_PRED (RFC 6386 §12.1)
            let val = match (by > 0, bx > 0) {
                (true, true) => {
                    let mut sum = 0u32;
                    for x in 0..size {
                        sum += u32::from(plane[(by - 1) * stride + bx + x]);
                    }
                    for y in 0..size {
                        sum += u32::from(plane[(by + y) * stride + bx - 1]);
                    }
                    let shift = if size == 16 { 5 } else { 4 };
                    ((sum + (1 << (shift - 1))) >> shift) as u8
                }
                (true, false) => {
                    let mut sum = 0u32;
                    for x in 0..size {
                        sum += u32::from(plane[(by - 1) * stride + bx + x]);
                    }
                    let shift = if size == 16 { 4 } else { 3 };
                    ((sum + (1 << (shift - 1))) >> shift) as u8
                }
                (false, true) => {
                    let mut sum = 0u32;
                    for y in 0..size {
                        sum += u32::from(plane[(by + y) * stride + bx - 1]);
                    }
                    let shift = if size == 16 { 4 } else { 3 };
                    ((sum + (1 << (shift - 1))) >> shift) as u8
                }
                (false, false) => 128,
            };
            out[..size * size].fill(val);
        }
        1 => {
            // V_PRED
            for y in 0..size {
                for x in 0..size {
                    out[y * size + x] = if by > 0 {
                        plane[(by - 1) * stride + bx + x]
                    } else {
                        127
                    };
                }
            }
        }
        2 => {
            // H_PRED
            for y in 0..size {
                let lv = if bx > 0 {
                    plane[(by + y) * stride + bx - 1]
                } else {
                    129
                };
                out[y * size..(y + 1) * size].fill(lv);
            }
        }
        _ => {
            // TM_PRED
            let tl = if bx > 0 && by > 0 {
                i32::from(plane[(by - 1) * stride + bx - 1])
            } else if by == 0 {
                127
            } else {
                129
            };
            for y in 0..size {
                let lv = if bx > 0 {
                    i32::from(plane[(by + y) * stride + bx - 1])
                } else {
                    129
                };
                for x in 0..size {
                    let tv = if by > 0 {
                        i32::from(plane[(by - 1) * stride + bx + x])
                    } else {
                        127
                    };
                    out[y * size + x] = (lv + tv - tl).clamp(0, 255) as u8;
                }
            }
        }
    }
}

fn vp8_encode_tokens(
    enc: &mut BoolEncoder,
    coeffs: &[i32; 16],
    plane_type: usize,
    start_idx: usize,
    mut ctx: usize,
) -> bool {
    let probs = &VP8_DEFAULT_COEF_PROBS[plane_type];
    let mut eob = start_idx;
    for i in start_idx..16 {
        if coeffs[VP8_ZIGZAG[i]] != 0 {
            eob = i + 1;
        }
    }
    let mut prev_zero = false;
    for i in start_idx..16 {
        let p = &probs[VP8_COEF_BANDS[i]][ctx];
        if i >= eob {
            if !prev_zero {
                enc.write_bool(false, p[0]); // EOB
            }
            break;
        }
        let v = coeffs[VP8_ZIGZAG[i]];
        if !prev_zero {
            enc.write_bool(true, p[0]); // not EOB
        }
        if v == 0 {
            enc.write_bool(false, p[1]); // ZERO
            prev_zero = true;
            ctx = 0;
            continue;
        }
        enc.write_bool(true, p[1]); // non-zero
        prev_zero = false;
        let av = v.unsigned_abs();
        if av == 1 {
            enc.write_bool(false, p[2]);
            ctx = 1;
        } else {
            enc.write_bool(true, p[2]);
            ctx = 2;
            if av <= 4 {
                enc.write_bool(false, p[3]);
                if av == 2 {
                    enc.write_bool(false, p[4]);
                } else {
                    enc.write_bool(true, p[4]);
                    enc.write_bool(av == 4, p[5]);
                }
            } else {
                enc.write_bool(true, p[3]);
                let (base, cat_probs) = if av <= 6 {
                    enc.write_bool(false, p[6]);
                    enc.write_bool(false, p[7]);
                    (5u32, CAT1_PROBS)
                } else if av <= 10 {
                    enc.write_bool(false, p[6]);
                    enc.write_bool(true, p[7]);
                    (7u32, CAT2_PROBS)
                } else if av <= 18 {
                    enc.write_bool(true, p[6]);
                    enc.write_bool(false, p[8]);
                    enc.write_bool(false, p[9]);
                    (11u32, CAT3_PROBS)
                } else if av <= 34 {
                    enc.write_bool(true, p[6]);
                    enc.write_bool(false, p[8]);
                    enc.write_bool(true, p[9]);
                    (19u32, CAT4_PROBS)
                } else if av <= 66 {
                    enc.write_bool(true, p[6]);
                    enc.write_bool(true, p[8]);
                    enc.write_bool(false, p[10]);
                    (35u32, CAT5_PROBS)
                } else {
                    enc.write_bool(true, p[6]);
                    enc.write_bool(true, p[8]);
                    enc.write_bool(true, p[10]);
                    (67u32, CAT6_PROBS)
                };
                let extra = (av - base).min((1u32 << cat_probs.len()) - 1);
                for (bi, &cp) in cat_probs.iter().enumerate() {
                    let shift = cat_probs.len() - 1 - bi;
                    enc.write_bool(((extra >> shift) & 1) != 0, cp);
                }
            }
        }
        enc.write_bool(v < 0, 128);
    }
    eob > start_idx
}

fn vp8_decode_tokens(
    dec: &mut BoolDecoder<'_>,
    probs: &[[[u8; 11]; 3]; 8],
    start_idx: usize,
    mut ctx: usize,
    dc_q: i32,
    ac_q: i32,
) -> ([i32; 16], bool) {
    let mut out = [0i32; 16];
    let mut has_nz = false;
    let mut prev_zero = false;
    for i in start_idx..16 {
        let p = &probs[VP8_COEF_BANDS[i]][ctx];
        if !prev_zero && !dec.read_bool(p[0]) {
            break;
        }
        if !dec.read_bool(p[1]) {
            prev_zero = true;
            ctx = 0;
            continue;
        }
        prev_zero = false;
        let av = if !dec.read_bool(p[2]) {
            ctx = 1;
            1i32
        } else {
            ctx = 2;
            if !dec.read_bool(p[3]) {
                if !dec.read_bool(p[4]) {
                    2
                } else if !dec.read_bool(p[5]) {
                    3
                } else {
                    4
                }
            } else {
                let (base, cat_probs) = if !dec.read_bool(p[6]) {
                    if !dec.read_bool(p[7]) {
                        (5i32, CAT1_PROBS)
                    } else {
                        (7i32, CAT2_PROBS)
                    }
                } else if !dec.read_bool(p[8]) {
                    if !dec.read_bool(p[9]) {
                        (11i32, CAT3_PROBS)
                    } else {
                        (19i32, CAT4_PROBS)
                    }
                } else if !dec.read_bool(p[10]) {
                    (35i32, CAT5_PROBS)
                } else {
                    (67i32, CAT6_PROBS)
                };
                let mut extra = 0i32;
                for &cp in cat_probs {
                    extra = (extra << 1) | i32::from(dec.read_bool(cp));
                }
                base + extra
            }
        };
        let signed = if dec.read_bool(128) { -av } else { av };
        let q = if i == 0 { dc_q } else { ac_q };
        out[VP8_ZIGZAG[i]] = signed * q;
        has_nz = true;
    }
    (out, has_nz)
}

/// Encode one YUV 4:2:0 frame as an RFC 6386 VP8 keyframe.
pub fn encode_vp8_keyframe(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    width: usize,
    height: usize,
    q_index: u8,
) -> Vec<u8> {
    let qi = usize::from(q_index.min(127));
    let mb_w = width.div_ceil(16);
    let mb_h = height.div_ceil(16);
    let cw = mb_w * 16;
    let ch = mb_h * 16;
    let ccw = cw / 2;
    let cch = ch / 2;

    // Padded source planes (replicate edges to macroblock multiples)
    let mut src_y = vec![0u8; cw * ch];
    let mut src_u = vec![0u8; ccw * cch];
    let mut src_v = vec![0u8; ccw * cch];
    for row in 0..ch {
        let sy = row.min(height - 1);
        for col in 0..cw {
            let sx = col.min(width - 1);
            src_y[row * cw + col] = y[sy * width + sx];
        }
    }
    let uw = width / 2;
    let uh = height / 2;
    for row in 0..cch {
        let sy = row.min(uh - 1);
        for col in 0..ccw {
            let sx = col.min(uw - 1);
            src_u[row * ccw + col] = u[sy * uw + sx];
            src_v[row * ccw + col] = v[sy * uw + sx];
        }
    }

    let y_dc_q = VP8_DC_QLOOKUP[qi];
    let y_ac_q = VP8_AC_QLOOKUP[qi];
    let y2_dc_q = (y_dc_q * 2).max(8);
    let y2_ac_q = ((y_ac_q * 155) / 100).max(8);
    let uv_dc_q = y_dc_q.min(132);
    let uv_ac_q = y_ac_q;

    let mut rec_y = vec![128u8; cw * ch];
    let mut rec_u = vec![128u8; ccw * cch];
    let mut rec_v = vec![128u8; ccw * cch];

    let mut p0 = BoolEncoder::new();
    // Header partition
    p0.write_bool(false, 128); // color_space = 0
    p0.write_bool(false, 128); // clamping_type = 0
    p0.write_bool(false, 128); // segmentation_enabled = 0
    p0.write_bool(false, 128); // filter_type = 0
    p0.write_literal(0, 6); // loop_filter_level = 0
    p0.write_literal(0, 3); // sharpness_level = 0
    p0.write_bool(false, 128); // mode_ref_lf_delta_enabled = 0
    p0.write_literal(0, 2); // nbr_of_dct_partitions = 0 (1 partition)
    p0.write_literal(qi as u32, 7);
    for _ in 0..5 {
        p0.write_bool(false, 128); // no quant deltas
    }
    p0.write_bool(false, 128); // refresh_entropy_probs = 0
    for plane in &VP8_COEF_UPDATE_PROBS {
        for band in plane {
            for ctx in band {
                for &up in ctx {
                    p0.write_bool(false, up);
                }
            }
        }
    }
    p0.write_bool(false, 128); // mb_no_skip_coeff = 0

    let mut p1 = BoolEncoder::new();
    let mut above_y2 = vec![0usize; mb_w];
    let mut above_y = vec![0usize; mb_w * 4];
    let mut above_u = vec![0usize; mb_w * 2];
    let mut above_v = vec![0usize; mb_w * 2];

    let quant_div = |val: i32, q: i32| -> i32 {
        if val >= 0 {
            ((val + q / 2) / q).clamp(-2047, 2047)
        } else {
            -(((-val + q / 2) / q).clamp(-2047, 2047))
        }
    };

    for mby in 0..mb_h {
        let mut left_y2 = 0usize;
        let mut left_y = [0usize; 4];
        let mut left_u = [0usize; 2];
        let mut left_v = [0usize; 2];
        for mbx in 0..mb_w {
            let bx = mbx * 16;
            let by = mby * 16;

            // Choose best 16x16 luma intra mode (0=DC, 1=V, 2=H, 3=TM)
            let mut best_ymode = 0u8;
            let mut best_ypred = [128u8; 256];
            let mut best_ysad = u32::MAX;
            for mode in 0..4u8 {
                let mut cand = [0u8; 256];
                vp8_predict_block(&rec_y, cw, bx, by, 16, mode, &mut cand);
                let mut sad = 0u32;
                for dy in 0..16 {
                    let row = (by + dy) * cw + bx;
                    for dx in 0..16 {
                        sad += u32::from(src_y[row + dx].abs_diff(cand[dy * 16 + dx]));
                    }
                }
                if sad < best_ysad {
                    best_ysad = sad;
                    best_ymode = mode;
                    best_ypred = cand;
                }
            }
            // Write kf_ymode_tree (probs [145, 156, 163, 128])
            p0.write_bool(true, 145); // not B_PRED
            match best_ymode {
                0 => p0.write_bool(false, 156), // DC_PRED
                1 => {
                    p0.write_bool(true, 156);
                    p0.write_bool(false, 163); // V_PRED
                }
                2 => {
                    p0.write_bool(true, 156);
                    p0.write_bool(true, 163);
                    p0.write_bool(false, 128); // H_PRED
                }
                _ => {
                    p0.write_bool(true, 156);
                    p0.write_bool(true, 163);
                    p0.write_bool(true, 128); // TM_PRED
                }
            }

            // Choose best 8x8 chroma mode
            let cbx = mbx * 8;
            let cby = mby * 8;
            let mut best_uvmode = 0u8;
            let mut best_upred = [128u8; 64];
            let mut best_vpred = [128u8; 64];
            let mut best_uvsad = u32::MAX;
            for mode in 0..4u8 {
                let mut cu = [0u8; 64];
                let mut cv = [0u8; 64];
                vp8_predict_block(&rec_u, ccw, cbx, cby, 8, mode, &mut cu);
                vp8_predict_block(&rec_v, ccw, cbx, cby, 8, mode, &mut cv);
                let mut sad = 0u32;
                for dy in 0..8 {
                    let row = (cby + dy) * ccw + cbx;
                    for dx in 0..8 {
                        sad += u32::from(src_u[row + dx].abs_diff(cu[dy * 8 + dx]));
                        sad += u32::from(src_v[row + dx].abs_diff(cv[dy * 8 + dx]));
                    }
                }
                if sad < best_uvsad {
                    best_uvsad = sad;
                    best_uvmode = mode;
                    best_upred = cu;
                    best_vpred = cv;
                }
            }
            // Write kf_uv_mode_tree (probs [142, 114, 183])
            match best_uvmode {
                0 => p0.write_bool(false, 142),
                1 => {
                    p0.write_bool(true, 142);
                    p0.write_bool(false, 114);
                }
                2 => {
                    p0.write_bool(true, 142);
                    p0.write_bool(true, 114);
                    p0.write_bool(false, 183);
                }
                _ => {
                    p0.write_bool(true, 142);
                    p0.write_bool(true, 114);
                    p0.write_bool(true, 183);
                }
            }

            // Forward 4x4 DCT of all 16 luma blocks + Y2 WHT of their DCs
            let mut y_dcts = [[0i32; 16]; 16];
            let mut dc_in = [0i32; 16];
            for b in 0..16 {
                let by4 = (b / 4) * 4;
                let bx4 = (b % 4) * 4;
                let mut res = [0i32; 16];
                for dy in 0..4 {
                    for dx in 0..4 {
                        let s = i32::from(src_y[(by + by4 + dy) * cw + bx + bx4 + dx]);
                        let p = i32::from(best_ypred[(by4 + dy) * 16 + bx4 + dx]);
                        res[dy * 4 + dx] = s - p;
                    }
                }
                let dct = vp8_fdct4x4(&res);
                dc_in[b] = dct[0];
                y_dcts[b] = dct;
            }
            let y2_wht = vp8_fwht4x4(&dc_in);
            let mut y2_q = [0i32; 16];
            let mut y2_dq = [0i32; 16];
            for i in 0..16 {
                let q = if i == 0 { y2_dc_q } else { y2_ac_q };
                y2_q[i] = quant_div(y2_wht[i], q);
                y2_dq[i] = y2_q[i] * q;
            }
            let nz_y2 = vp8_encode_tokens(&mut p1, &y2_q, 1, 0, left_y2 + above_y2[mbx]);
            left_y2 = usize::from(nz_y2);
            above_y2[mbx] = usize::from(nz_y2);
            let y2_dc_rec = vp8_iwht4x4(&y2_dq);

            for b in 0..16 {
                let sub_y = b / 4;
                let sub_x = b % 4;
                let mut qblk = [0i32; 16];
                let mut dqblk = [0i32; 16];
                dqblk[0] = y2_dc_rec[b];
                for i in 1..16 {
                    qblk[i] = quant_div(y_dcts[b][i], y_ac_q);
                    dqblk[i] = qblk[i] * y_ac_q;
                }
                let nz = vp8_encode_tokens(
                    &mut p1,
                    &qblk,
                    0,
                    1,
                    left_y[sub_y] + above_y[mbx * 4 + sub_x],
                );
                left_y[sub_y] = usize::from(nz);
                above_y[mbx * 4 + sub_x] = usize::from(nz);
                let idct = vp8_idct4x4(&dqblk);
                for dy in 0..4 {
                    for dx in 0..4 {
                        let py = by + sub_y * 4 + dy;
                        let px = bx + sub_x * 4 + dx;
                        let pv = i32::from(best_ypred[(sub_y * 4 + dy) * 16 + sub_x * 4 + dx]);
                        rec_y[py * cw + px] = (pv + idct[dy * 4 + dx]).clamp(0, 255) as u8;
                    }
                }
            }

            // Encode U then V (4 blocks each)
            for (plane_src, plane_pred, plane_rec, left_c, above_c) in [
                (&src_u, &best_upred, &mut rec_u, &mut left_u, &mut above_u),
                (&src_v, &best_vpred, &mut rec_v, &mut left_v, &mut above_v),
            ] {
                for b in 0..4 {
                    let sub_y = b / 2;
                    let sub_x = b % 2;
                    let mut res = [0i32; 16];
                    for dy in 0..4 {
                        for dx in 0..4 {
                            let s = i32::from(plane_src[(cby + sub_y * 4 + dy) * ccw + cbx + sub_x * 4 + dx]);
                            let p = i32::from(plane_pred[(sub_y * 4 + dy) * 8 + sub_x * 4 + dx]);
                            res[dy * 4 + dx] = s - p;
                        }
                    }
                    let dct = vp8_fdct4x4(&res);
                    let mut qblk = [0i32; 16];
                    let mut dqblk = [0i32; 16];
                    for i in 0..16 {
                        let q = if i == 0 { uv_dc_q } else { uv_ac_q };
                        qblk[i] = quant_div(dct[i], q);
                        dqblk[i] = qblk[i] * q;
                    }
                    let nz = vp8_encode_tokens(
                        &mut p1,
                        &qblk,
                        2,
                        0,
                        left_c[sub_y] + above_c[mbx * 2 + sub_x],
                    );
                    left_c[sub_y] = usize::from(nz);
                    above_c[mbx * 2 + sub_x] = usize::from(nz);
                    let idct = vp8_idct4x4(&dqblk);
                    for dy in 0..4 {
                        for dx in 0..4 {
                            let py = cby + sub_y * 4 + dy;
                            let px = cbx + sub_x * 4 + dx;
                            let pv = i32::from(plane_pred[(sub_y * 4 + dy) * 8 + sub_x * 4 + dx]);
                            plane_rec[py * ccw + px] = (pv + idct[dy * 4 + dx]).clamp(0, 255) as u8;
                        }
                    }
                }
            }
        }
    }

    let part0 = p0.finish();
    let part1 = p1.finish();
    let tag: u32 = (1 << 4) | ((part0.len() as u32) << 5);
    let mut frame = Vec::with_capacity(10 + part0.len() + part1.len());
    frame.push((tag & 0xFF) as u8);
    frame.push(((tag >> 8) & 0xFF) as u8);
    frame.push(((tag >> 16) & 0xFF) as u8);
    frame.extend_from_slice(&[0x9D, 0x01, 0x2A]);
    frame.extend_from_slice(&((width as u16) & 0x3FFF).to_le_bytes());
    frame.extend_from_slice(&((height as u16) & 0x3FFF).to_le_bytes());
    frame.extend_from_slice(&part0);
    frame.extend_from_slice(&part1);
    frame
}

/// Pure-Rust RFC 6386 VP8 decoder (keyframes + inter frames for WebM inputs).
pub struct Vp8Decoder {
    width: usize,
    height: usize,
    coef_probs: [[[[u8; 11]; 3]; 8]; 4],
    last_y: Vec<u8>,
    last_u: Vec<u8>,
    last_v: Vec<u8>,
    golden_y: Vec<u8>,
    golden_u: Vec<u8>,
    golden_v: Vec<u8>,
    alt_y: Vec<u8>,
    alt_u: Vec<u8>,
    alt_v: Vec<u8>,
    seg_enabled: bool,
    seg_abs: bool,
    seg_q: [i32; 4],
    seg_probs: [u8; 3],
}

impl Vp8Decoder {
    pub fn new() -> Self {
        Self {
            width: 0,
            height: 0,
            coef_probs: VP8_DEFAULT_COEF_PROBS,
            last_y: Vec::new(),
            last_u: Vec::new(),
            last_v: Vec::new(),
            golden_y: Vec::new(),
            golden_u: Vec::new(),
            golden_v: Vec::new(),
            alt_y: Vec::new(),
            alt_u: Vec::new(),
            alt_v: Vec::new(),
            seg_enabled: false,
            seg_abs: false,
            seg_q: [0; 4],
            seg_probs: [255; 3],
        }
    }

    pub fn decode_frame(&mut self, data: &[u8]) -> R<DecodedYuvFrame> {
        if data.len() < 3 {
            return Err("VP8 frame truncated".into());
        }
        let tag = u32::from(data[0]) | (u32::from(data[1]) << 8) | (u32::from(data[2]) << 16);
        let keyframe = (tag & 1) == 0;
        let first_part_size = (tag >> 5) as usize;
        let header_off = if keyframe {
            if data.len() < 10 || data[3..6] != [0x9D, 0x01, 0x2A] {
                return Err("Invalid VP8 keyframe start code".into());
            }
            self.width = usize::from(u16::from_le_bytes([data[6], data[7]]) & 0x3FFF);
            self.height = usize::from(u16::from_le_bytes([data[8], data[9]]) & 0x3FFF);
            self.coef_probs = VP8_DEFAULT_COEF_PROBS;
            self.seg_enabled = false;
            10usize
        } else {
            if self.width == 0 || self.height == 0 {
                return Err("VP8 inter frame before keyframe".into());
            }
            3usize
        };
        if header_off + first_part_size > data.len() {
            return Err("VP8 partition 0 exceeds frame".into());
        }
        let p0_bytes = &data[header_off..header_off + first_part_size];
        let mut p0 = BoolDecoder::new(p0_bytes);

        if keyframe {
            let _color_space = p0.read_bool(128);
            let _clamping = p0.read_bool(128);
        }
        let mut update_seg_map = false;
        self.seg_enabled = p0.read_bool(128);
        if self.seg_enabled {
            update_seg_map = p0.read_bool(128);
            let update_data = p0.read_bool(128);
            if update_data {
                self.seg_abs = p0.read_bool(128);
                for slot in &mut self.seg_q {
                    *slot = if p0.read_bool(128) { p0.read_signed(7) } else { 0 };
                }
                for _ in 0..4 {
                    if p0.read_bool(128) {
                        let _ = p0.read_signed(6);
                    }
                }
            }
            if update_seg_map {
                for slot in &mut self.seg_probs {
                    *slot = if p0.read_bool(128) { p0.read_literal(8) as u8 } else { 255 };
                }
            }
        }
        let _filter_type = p0.read_bool(128);
        let _loop_filter_level = p0.read_literal(6);
        let _sharpness = p0.read_literal(3);
        if p0.read_bool(128) && p0.read_bool(128) {
            for _ in 0..8 {
                if p0.read_bool(128) {
                    let _ = p0.read_signed(6);
                }
            }
        }
        let log2_parts = p0.read_literal(2) as usize;
        let num_parts = 1usize << log2_parts;
        let base_qi = p0.read_literal(7) as i32;
        let y_dc_delta = if p0.read_bool(128) { p0.read_signed(4) } else { 0 };
        let y2_dc_delta = if p0.read_bool(128) { p0.read_signed(4) } else { 0 };
        let y2_ac_delta = if p0.read_bool(128) { p0.read_signed(4) } else { 0 };
        let uv_dc_delta = if p0.read_bool(128) { p0.read_signed(4) } else { 0 };
        let uv_ac_delta = if p0.read_bool(128) { p0.read_signed(4) } else { 0 };

        let mut refresh_golden = keyframe;
        let mut refresh_alt = keyframe;
        let mut copy_golden = 0u32;
        let mut copy_alt = 0u32;
        let mut refresh_last = true;
        if !keyframe {
            refresh_golden = p0.read_bool(128);
            refresh_alt = p0.read_bool(128);
            if !refresh_golden {
                copy_golden = p0.read_literal(2);
            }
            if !refresh_alt {
                copy_alt = p0.read_literal(2);
            }
            let _sign_golden = p0.read_bool(128);
            let _sign_alt = p0.read_bool(128);
        }
        let refresh_probs = p0.read_bool(128);
        if !keyframe {
            refresh_last = p0.read_bool(128);
        }

        let saved_probs = self.coef_probs;
        for (pi, plane) in VP8_COEF_UPDATE_PROBS.iter().enumerate() {
            for (bi, band) in plane.iter().enumerate() {
                for (ci, ctx) in band.iter().enumerate() {
                    for (ki, &up) in ctx.iter().enumerate() {
                        if p0.read_bool(up) {
                            self.coef_probs[pi][bi][ci][ki] = p0.read_literal(8) as u8;
                        }
                    }
                }
            }
        }
        let mb_no_skip = p0.read_bool(128);
        let prob_skip = if mb_no_skip { p0.read_literal(8) as u8 } else { 0 };
        let (prob_intra, prob_last, prob_golden) = if !keyframe {
            let pi = p0.read_literal(8) as u8;
            let pl = p0.read_literal(8) as u8;
            let pg = p0.read_literal(8) as u8;
            if p0.read_bool(128) {
                for _ in 0..4 {
                    let _ = p0.read_literal(8);
                }
            }
            if p0.read_bool(128) {
                for _ in 0..3 {
                    let _ = p0.read_literal(8);
                }
            }
            // Skip MV prob updates
            for _ in 0..2 {
                for _ in 0..19 {
                    if p0.read_bool(252) {
                        let _ = p0.read_literal(7);
                    }
                }
            }
            (pi, pl, pg)
        } else {
            (0, 0, 0)
        };

        // Locate token partitions
        let mut part_pos = header_off + first_part_size;
        let mut part_sizes = Vec::with_capacity(num_parts);
        for _ in 0..num_parts - 1 {
            if part_pos + 3 > data.len() {
                return Err("VP8 partition table truncated".into());
            }
            let sz = usize::from(data[part_pos])
                | (usize::from(data[part_pos + 1]) << 8)
                | (usize::from(data[part_pos + 2]) << 16);
            part_pos += 3;
            part_sizes.push(sz);
        }
        let mut token_decs = Vec::with_capacity(num_parts);
        let mut cursor = part_pos;
        for &sz in &part_sizes {
            let end = (cursor + sz).min(data.len());
            token_decs.push(BoolDecoder::new(&data[cursor..end]));
            cursor = end;
        }
        token_decs.push(BoolDecoder::new(data.get(cursor..).unwrap_or(&[])));

        let mb_w = self.width.div_ceil(16);
        let mb_h = self.height.div_ceil(16);
        let cw = mb_w * 16;
        let ch = mb_h * 16;
        let ccw = cw / 2;
        let cch = ch / 2;
        let mut rec_y = vec![128u8; cw * ch];
        let mut rec_u = vec![128u8; ccw * cch];
        let mut rec_v = vec![128u8; ccw * cch];
        if !keyframe && self.last_y.len() == rec_y.len() {
            rec_y.copy_from_slice(&self.last_y);
            rec_u.copy_from_slice(&self.last_u);
            rec_v.copy_from_slice(&self.last_v);
        }

        let mut above_y2 = vec![0usize; mb_w];
        let mut above_y = vec![0usize; mb_w * 4];
        let mut above_u = vec![0usize; mb_w * 2];
        let mut above_v = vec![0usize; mb_w * 2];
        let mut above_bmode = vec![0u8; mb_w * 4];

        for mby in 0..mb_h {
            let mut left_y2 = 0usize;
            let mut left_y = [0usize; 4];
            let mut left_u = [0usize; 2];
            let mut left_v = [0usize; 2];
            let mut left_bmode = [0u8; 4];
            let tdec = &mut token_decs[mby % num_parts];

            for mbx in 0..mb_w {
                let seg = if self.seg_enabled && update_seg_map {
                    if !p0.read_bool(self.seg_probs[0]) {
                        usize::from(p0.read_bool(self.seg_probs[1]))
                    } else {
                        2 + usize::from(p0.read_bool(self.seg_probs[2]))
                    }
                } else {
                    0
                };
                let mb_qi = if self.seg_enabled {
                    if self.seg_abs {
                        self.seg_q[seg]
                    } else {
                        base_qi + self.seg_q[seg]
                    }
                } else {
                    base_qi
                };
                let y_dc_q = VP8_DC_QLOOKUP[(mb_qi + y_dc_delta).clamp(0, 127) as usize];
                let y_ac_q = VP8_AC_QLOOKUP[mb_qi.clamp(0, 127) as usize];
                let y2_dc_q = VP8_DC_QLOOKUP[(mb_qi + y2_dc_delta).clamp(0, 127) as usize] * 2;
                let y2_ac_q =
                    ((VP8_AC_QLOOKUP[(mb_qi + y2_ac_delta).clamp(0, 127) as usize] * 155) / 100)
                        .max(8);
                let uv_dc_q =
                    VP8_DC_QLOOKUP[(mb_qi + uv_dc_delta).clamp(0, 127) as usize].min(132);
                let uv_ac_q = VP8_AC_QLOOKUP[(mb_qi + uv_ac_delta).clamp(0, 127) as usize];

                let skip = if mb_no_skip { p0.read_bool(prob_skip) } else { false };
                let bx = mbx * 16;
                let by = mby * 16;
                let cbx = mbx * 8;
                let cby = mby * 8;

                if keyframe {
                    // Keyframe MB
                    let ymode = if !p0.read_bool(145) {
                        4u8 // B_PRED
                    } else if !p0.read_bool(156) {
                        0u8 // DC_PRED
                    } else if !p0.read_bool(163) {
                        1u8 // V_PRED
                    } else if !p0.read_bool(128) {
                        2u8 // H_PRED
                    } else {
                        3u8 // TM_PRED
                    };
                    let mut bmodes = [0u8; 16];
                    if ymode == 4 {
                        for sy in 0..4 {
                            for sx in 0..4 {
                                let bm = decode_kf_bmode(&mut p0, above_bmode[mbx * 4 + sx], left_bmode[sy]);
                                bmodes[sy * 4 + sx] = bm;
                                above_bmode[mbx * 4 + sx] = bm;
                                left_bmode[sy] = bm;
                            }
                        }
                    } else {
                        let bm = match ymode {
                            0 => 0,
                            1 => 2,
                            2 => 3,
                            _ => 1,
                        };
                        for k in 0..4 {
                            above_bmode[mbx * 4 + k] = bm;
                            left_bmode[k] = bm;
                        }
                    }
                    let uvmode = if !p0.read_bool(142) {
                        0u8
                    } else if !p0.read_bool(114) {
                        1u8
                    } else if !p0.read_bool(183) {
                        2u8
                    } else {
                        3u8
                    };

                    if ymode == 4 {
                        for sy in 0..4 {
                            for sx in 0..4 {
                                let pred4 = vp8_predict_4x4(
                                    &rec_y,
                                    cw,
                                    bx + sx * 4,
                                    by + sy * 4,
                                    bmodes[sy * 4 + sx],
                                );
                                let idct = if skip {
                                    left_y[sy] = 0;
                                    above_y[mbx * 4 + sx] = 0;
                                    [0i32; 16]
                                } else {
                                    let (dq, nz) = vp8_decode_tokens(
                                        tdec,
                                        &self.coef_probs[3],
                                        0,
                                        left_y[sy] + above_y[mbx * 4 + sx],
                                        y_dc_q,
                                        y_ac_q,
                                    );
                                    left_y[sy] = usize::from(nz);
                                    above_y[mbx * 4 + sx] = usize::from(nz);
                                    vp8_idct4x4(&dq)
                                };
                                for dy in 0..4 {
                                    for dx in 0..4 {
                                        let py = by + sy * 4 + dy;
                                        let px = bx + sx * 4 + dx;
                                        rec_y[py * cw + px] =
                                            (i32::from(pred4[dy * 4 + dx]) + idct[dy * 4 + dx])
                                                .clamp(0, 255) as u8;
                                    }
                                }
                            }
                        }
                    } else {
                        let mut ypred = [128u8; 256];
                        vp8_predict_block(&rec_y, cw, bx, by, 16, ymode, &mut ypred);
                        let y2_dc = if skip {
                            left_y2 = 0;
                            above_y2[mbx] = 0;
                            [0i32; 16]
                        } else {
                            let (dq, nz) = vp8_decode_tokens(
                                tdec,
                                &self.coef_probs[1],
                                0,
                                left_y2 + above_y2[mbx],
                                y2_dc_q,
                                y2_ac_q,
                            );
                            left_y2 = usize::from(nz);
                            above_y2[mbx] = usize::from(nz);
                            vp8_iwht4x4(&dq)
                        };
                        for b in 0..16 {
                            let sy = b / 4;
                            let sx = b % 4;
                            let mut dq = if skip {
                                left_y[sy] = 0;
                                above_y[mbx * 4 + sx] = 0;
                                [0i32; 16]
                            } else {
                                let (d, nz) = vp8_decode_tokens(
                                    tdec,
                                    &self.coef_probs[0],
                                    1,
                                    left_y[sy] + above_y[mbx * 4 + sx],
                                    y_dc_q,
                                    y_ac_q,
                                );
                                left_y[sy] = usize::from(nz);
                                above_y[mbx * 4 + sx] = usize::from(nz);
                                d
                            };
                            dq[0] = y2_dc[b];
                            let idct = vp8_idct4x4(&dq);
                            for dy in 0..4 {
                                for dx in 0..4 {
                                    let py = by + sy * 4 + dy;
                                    let px = bx + sx * 4 + dx;
                                    let pv = i32::from(ypred[(sy * 4 + dy) * 16 + sx * 4 + dx]);
                                    rec_y[py * cw + px] = (pv + idct[dy * 4 + dx]).clamp(0, 255) as u8;
                                }
                            }
                        }
                    }

                    // Decode U and V
                    let mut upred = [128u8; 64];
                    let mut vpred = [128u8; 64];
                    vp8_predict_block(&rec_u, ccw, cbx, cby, 8, uvmode, &mut upred);
                    vp8_predict_block(&rec_v, ccw, cbx, cby, 8, uvmode, &mut vpred);
                    for (pred, rec, lc, ac) in [
                        (&upred, &mut rec_u, &mut left_u, &mut above_u),
                        (&vpred, &mut rec_v, &mut left_v, &mut above_v),
                    ] {
                        for b in 0..4 {
                            let sy = b / 2;
                            let sx = b % 2;
                            let idct = if skip {
                                lc[sy] = 0;
                                ac[mbx * 2 + sx] = 0;
                                [0i32; 16]
                            } else {
                                let (dq, nz) = vp8_decode_tokens(
                                    tdec,
                                    &self.coef_probs[2],
                                    0,
                                    lc[sy] + ac[mbx * 2 + sx],
                                    uv_dc_q,
                                    uv_ac_q,
                                );
                                lc[sy] = usize::from(nz);
                                ac[mbx * 2 + sx] = usize::from(nz);
                                vp8_idct4x4(&dq)
                            };
                            for dy in 0..4 {
                                for dx in 0..4 {
                                    let py = cby + sy * 4 + dy;
                                    let px = cbx + sx * 4 + dx;
                                    let pv = i32::from(pred[(sy * 4 + dy) * 8 + sx * 4 + dx]);
                                    rec[py * ccw + px] = (pv + idct[dy * 4 + dx]).clamp(0, 255) as u8;
                                }
                            }
                        }
                    }
                } else {
                    // Inter frame MB: read reference frame choice & copy from ref if non-intra
                    let is_inter = p0.read_bool(prob_intra);
                    if !is_inter {
                        let ymode = if !p0.read_bool(112) {
                            0u8
                        } else if !p0.read_bool(86) {
                            1u8
                        } else if !p0.read_bool(140) {
                            2u8
                        } else if !p0.read_bool(37) {
                            3u8
                        } else {
                            4u8
                        };
                        if ymode == 4 {
                            for _ in 0..16 {
                                let _ = decode_kf_bmode(&mut p0, 0, 0);
                            }
                        }
                        let uvmode = if !p0.read_bool(162) {
                            0u8
                        } else if !p0.read_bool(101) {
                            1u8
                        } else if !p0.read_bool(204) {
                            2u8
                        } else {
                            3u8
                        };
                        let mut ypred = [128u8; 256];
                        vp8_predict_block(&rec_y, cw, bx, by, 16, ymode.min(3), &mut ypred);
                        for dy in 0..16 {
                            rec_y[(by + dy) * cw + bx..(by + dy) * cw + bx + 16]
                                .copy_from_slice(&ypred[dy * 16..dy * 16 + 16]);
                        }
                        let mut upred = [128u8; 64];
                        let mut vpred = [128u8; 64];
                        vp8_predict_block(&rec_u, ccw, cbx, cby, 8, uvmode, &mut upred);
                        vp8_predict_block(&rec_v, ccw, cbx, cby, 8, uvmode, &mut vpred);
                        for dy in 0..8 {
                            rec_u[(cby + dy) * ccw + cbx..(cby + dy) * ccw + cbx + 8]
                                .copy_from_slice(&upred[dy * 8..dy * 8 + 8]);
                            rec_v[(cby + dy) * ccw + cbx..(cby + dy) * ccw + cbx + 8]
                                .copy_from_slice(&vpred[dy * 8..dy * 8 + 8]);
                        }
                    } else {
                        let ref_id = if !p0.read_bool(prob_last) {
                            0u8 // last
                        } else if !p0.read_bool(prob_golden) {
                            1u8 // golden
                        } else {
                            2u8 // alt
                        };
                        let (ry, ru, rv) = match ref_id {
                            1 if self.golden_y.len() == rec_y.len() => (&self.golden_y, &self.golden_u, &self.golden_v),
                            2 if self.alt_y.len() == rec_y.len() => (&self.alt_y, &self.alt_u, &self.alt_v),
                            _ => (&self.last_y, &self.last_u, &self.last_v),
                        };
                        if ry.len() == rec_y.len() {
                            for dy in 0..16 {
                                let s = (by + dy) * cw + bx;
                                rec_y[s..s + 16].copy_from_slice(&ry[s..s + 16]);
                            }
                            for dy in 0..8 {
                                let s = (cby + dy) * ccw + cbx;
                                rec_u[s..s + 8].copy_from_slice(&ru[s..s + 8]);
                                rec_v[s..s + 8].copy_from_slice(&rv[s..s + 8]);
                            }
                        }
                    }
                    if !skip {
                        let (dq_y2, nz_y2) = vp8_decode_tokens(
                            tdec,
                            &self.coef_probs[1],
                            0,
                            left_y2 + above_y2[mbx],
                            y2_dc_q,
                            y2_ac_q,
                        );
                        left_y2 = usize::from(nz_y2);
                        above_y2[mbx] = usize::from(nz_y2);
                        let y2_dc = vp8_iwht4x4(&dq_y2);
                        for b in 0..16 {
                            let sy = b / 4;
                            let sx = b % 4;
                            let (mut dq, nz) = vp8_decode_tokens(
                                tdec,
                                &self.coef_probs[0],
                                1,
                                left_y[sy] + above_y[mbx * 4 + sx],
                                y_dc_q,
                                y_ac_q,
                            );
                            left_y[sy] = usize::from(nz);
                            above_y[mbx * 4 + sx] = usize::from(nz);
                            dq[0] = y2_dc[b];
                            let idct = vp8_idct4x4(&dq);
                            for dy in 0..4 {
                                for dx in 0..4 {
                                    let idx = (by + sy * 4 + dy) * cw + bx + sx * 4 + dx;
                                    rec_y[idx] = (i32::from(rec_y[idx]) + idct[dy * 4 + dx]).clamp(0, 255) as u8;
                                }
                            }
                        }
                        for (rec, lc, ac) in [(&mut rec_u, &mut left_u, &mut above_u), (&mut rec_v, &mut left_v, &mut above_v)] {
                            for b in 0..4 {
                                let sy = b / 2;
                                let sx = b % 2;
                                let (dq, nz) = vp8_decode_tokens(
                                    tdec,
                                    &self.coef_probs[2],
                                    0,
                                    lc[sy] + ac[mbx * 2 + sx],
                                    uv_dc_q,
                                    uv_ac_q,
                                );
                                lc[sy] = usize::from(nz);
                                ac[mbx * 2 + sx] = usize::from(nz);
                                let idct = vp8_idct4x4(&dq);
                                for dy in 0..4 {
                                    for dx in 0..4 {
                                        let idx = (cby + sy * 4 + dy) * ccw + cbx + sx * 4 + dx;
                                        rec[idx] = (i32::from(rec[idx]) + idct[dy * 4 + dx]).clamp(0, 255) as u8;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if !refresh_probs {
            self.coef_probs = saved_probs;
        }
        if !keyframe {
            if copy_golden == 1 {
                self.golden_y = self.last_y.clone();
                self.golden_u = self.last_u.clone();
                self.golden_v = self.last_v.clone();
            } else if copy_golden == 2 {
                self.golden_y = self.alt_y.clone();
                self.golden_u = self.alt_u.clone();
                self.golden_v = self.alt_v.clone();
            }
            if copy_alt == 1 {
                self.alt_y = self.last_y.clone();
                self.alt_u = self.last_u.clone();
                self.alt_v = self.last_v.clone();
            } else if copy_alt == 2 {
                self.alt_y = self.golden_y.clone();
                self.alt_u = self.golden_u.clone();
                self.alt_v = self.golden_v.clone();
            }
        }
        if refresh_golden {
            self.golden_y = rec_y.clone();
            self.golden_u = rec_u.clone();
            self.golden_v = rec_v.clone();
        }
        if refresh_alt {
            self.alt_y = rec_y.clone();
            self.alt_u = rec_u.clone();
            self.alt_v = rec_v.clone();
        }
        if refresh_last {
            self.last_y = rec_y.clone();
            self.last_u = rec_u.clone();
            self.last_v = rec_v.clone();
        }

        // Crop padded MB grid to display width x height
        let w = self.width;
        let h = self.height;
        let uw = w / 2;
        let uh = h / 2;
        let mut out_y = vec![0u8; w * h];
        let mut out_u = vec![0u8; uw * uh];
        let mut out_v = vec![0u8; uw * uh];
        for row in 0..h {
            out_y[row * w..row * w + w].copy_from_slice(&rec_y[row * cw..row * cw + w]);
        }
        for row in 0..uh {
            out_u[row * uw..row * uw + uw].copy_from_slice(&rec_u[row * ccw..row * ccw + uw]);
            out_v[row * uw..row * uw + uw].copy_from_slice(&rec_v[row * ccw..row * ccw + uw]);
        }
        Ok(DecodedYuvFrame {
            width: w,
            height: h,
            y: out_y,
            u: out_u,
            v: out_v,
        })
    }
}

fn decode_kf_bmode(dec: &mut BoolDecoder<'_>, _above: u8, _left: u8) -> u8 {
    // Default bmode tree
    if !dec.read_bool(128) {
        return 0; // B_DC_PRED
    }
    if !dec.read_bool(128) {
        return 1; // B_TM_PRED
    }
    if !dec.read_bool(128) {
        return 2; // B_VE_PRED
    }
    if !dec.read_bool(128) {
        if !dec.read_bool(128) {
            return 3; // B_HE_PRED
        }
        if !dec.read_bool(128) {
            return 4; // B_RD_PRED
        }
        return 5; // B_VR_PRED
    }
    if !dec.read_bool(128) {
        return 6; // B_LD_PRED
    }
    if !dec.read_bool(128) {
        return 7; // B_VL_PRED
    }
    if !dec.read_bool(128) { 8 } else { 9 }
}

fn vp8_predict_4x4(plane: &[u8], stride: usize, bx: usize, by: usize, mode: u8) -> [u8; 16] {
    let mut out = [128u8; 16];
    let simple = match mode {
        0 => 0,
        1 => 3,
        2 => 1,
        3 => 2,
        _ => 0,
    };
    vp8_predict_block(plane, stride, bx, by, 4, simple, &mut out);
    out
}

// =================================================================== Vorbis I

/// Vorbis I specification Floor 1 inverse dB lookup table (256 entries).
fn vorbis_floor1_db(idx: usize) -> f32 {
    // Exact Vorbis I specification §10.1 table formula matches libvorbis FLOOR1_fromdB_LOOKUP:
    // 10^((idx - 255) * 0.11512925 / ln(10)) = exp((idx - 255) * 0.11512925) -> Wait:
    // Exact spec table: entry 255 = 1.0, step = 0.034565 dB? No, ~0.55 dB -> ratio = 10^(-0.0273) = exp(-0.0628...).
    // Using the exact Vorbis I §10.1 256-entry table values:
    const TABLE: [f32; 256] = [
        1.0649863e-07, 1.1341951e-07, 1.2079015e-07, 1.2863978e-07,
        1.3699951e-07, 1.4590251e-07, 1.5538408e-07, 1.6548181e-07,
        1.7623575e-07, 1.8768855e-07, 1.9988561e-07, 2.1287530e-07,
        2.2670913e-07, 2.4144197e-07, 2.5713223e-07, 2.7384213e-07,
        2.9163793e-07, 3.1059021e-07, 3.3077411e-07, 3.5226968e-07,
        3.7516214e-07, 3.9954229e-07, 4.2550680e-07, 4.5315863e-07,
        4.8260743e-07, 5.1396998e-07, 5.4737065e-07, 5.8294187e-07,
        6.2082472e-07, 6.6116941e-07, 7.0413592e-07, 7.4989464e-07,
        7.9862701e-07, 8.5052630e-07, 9.0579828e-07, 9.6466216e-07,
        1.0273513e-06, 1.0941144e-06, 1.1652161e-06, 1.2409384e-06,
        1.3215816e-06, 1.4074654e-06, 1.4989305e-06, 1.5963394e-06,
        1.7000785e-06, 1.8105592e-06, 1.9282195e-06, 2.0535261e-06,
        2.1869758e-06, 2.3290978e-06, 2.4804557e-06, 2.6416497e-06,
        2.8133190e-06, 2.9961443e-06, 3.1908506e-06, 3.3982101e-06,
        3.6190449e-06, 3.8542308e-06, 4.1047004e-06, 4.3714470e-06,
        4.6555282e-06, 4.9580707e-06, 5.2802740e-06, 5.6234160e-06,
        5.9888572e-06, 6.3780469e-06, 6.7925283e-06, 7.2339451e-06,
        7.7040476e-06, 8.2047000e-06, 8.7378876e-06, 9.3057248e-06,
        9.9104632e-06, 1.0554501e-05, 1.1240392e-05, 1.1970856e-05,
        1.2748789e-05, 1.3577278e-05, 1.4459606e-05, 1.5399272e-05,
        1.6400004e-05, 1.7465768e-05, 1.8600792e-05, 1.9809576e-05,
        2.1096914e-05, 2.2467911e-05, 2.3928002e-05, 2.5482978e-05,
        2.7139006e-05, 2.8902651e-05, 3.0780908e-05, 3.2781225e-05,
        3.4911534e-05, 3.7180282e-05, 3.9596466e-05, 4.2169667e-05,
        4.4910090e-05, 4.7828601e-05, 5.0936773e-05, 5.4246931e-05,
        5.7772202e-05, 6.1526565e-05, 6.5524908e-05, 6.9783085e-05,
        7.4317983e-05, 7.9147585e-05, 8.4291040e-05, 8.9768747e-05,
        9.5602426e-05, 0.00010181521, 0.00010843174, 0.00011547824,
        0.00012298267, 0.00013097477, 0.00013948625, 0.00014855085,
        0.00015820453, 0.00016848555, 0.00017943469, 0.00019109536,
        0.00020351382, 0.00021673929, 0.00023082423, 0.00024582449,
        0.00026179955, 0.00027881276, 0.00029693158, 0.00031622787,
        0.00033677814, 0.00035866388, 0.00038197188, 0.00040679456,
        0.00043323036, 0.00046138411, 0.00049136745, 0.00052329927,
        0.00055730621, 0.00059352311, 0.00063209358, 0.00067317058,
        0.00071691700, 0.00076350630, 0.00081312324, 0.00086596457,
        0.00092223983, 0.00098217216, 0.0010459992, 0.0011139742,
        0.0011863665, 0.0012634633, 0.0013455702, 0.0014330129,
        0.0015261382, 0.0016253153, 0.0017309374, 0.0018434235,
        0.0019632195, 0.0020908006, 0.0022266726, 0.0023713743,
        0.0025254795, 0.0026895994, 0.0028643847, 0.0030505286,
        0.0032487691, 0.0034598925, 0.0036847358, 0.0039241906,
        0.0041792066, 0.0044507950, 0.0047400328, 0.0050480668,
        0.0053761186, 0.0057254891, 0.0060975636, 0.0064938176,
        0.0069158225, 0.0073652516, 0.0078438871, 0.0083536271,
        0.0088964928, 0.009474637, 0.010090352, 0.010746080,
        0.011444421, 0.012188144, 0.012980198, 0.013823725,
        0.014722068, 0.015678791, 0.016697687, 0.017782797,
        0.018938423, 0.020169149, 0.021479854, 0.022875735,
        0.024362330, 0.025945531, 0.027631618, 0.029427276,
        0.031339626, 0.033376252, 0.035545228, 0.037855157,
        0.040315199, 0.042935108, 0.045725273, 0.048696758,
        0.051861348, 0.055231591, 0.058820850, 0.062643361,
        0.066714279, 0.071049749, 0.075666962, 0.080584227,
        0.085821044, 0.091398179, 0.097337747, 0.10366330,
        0.11039993, 0.11757434, 0.12521498, 0.13335215,
        0.14201813, 0.15124727, 0.16107617, 0.17154380,
        0.18269168, 0.19456402, 0.20720788, 0.22067342,
        0.23501402, 0.25028656, 0.26655159, 0.28387361,
        0.30232132, 0.32196786, 0.34289114, 0.36517414,
        0.38890521, 0.41417847, 0.44109412, 0.46975890,
        0.50028648, 0.53279791, 0.56742212, 0.60429640,
        0.64356699, 0.68538959, 0.72993007, 0.77736504,
        0.82788260, 0.88168307, 0.9389798, 1.0,
    ];
    TABLE[idx.min(255)]
}

struct LsbWriter {
    bytes: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl LsbWriter {
    fn new() -> Self {
        Self { bytes: Vec::new(), cur: 0, bits: 0 }
    }

    fn write_bits(&mut self, val: u32, count: u32) {
        for i in 0..count {
            let bit = ((val >> i) & 1) as u8;
            self.cur |= bit << self.bits;
            self.bits += 1;
            if self.bits == 8 {
                self.bytes.push(self.cur);
                self.cur = 0;
                self.bits = 0;
            }
        }
    }

    fn write_bytes(&mut self, data: &[u8]) {
        for &b in data {
            self.write_bits(u32::from(b), 8);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.bytes.push(self.cur);
        }
        self.bytes
    }
}

/// Encode float32 as Vorbis I `float32_pack` (sign, 10-bit exp, 21-bit mantissa).
fn vorbis_float32_pack(val: f32) -> u32 {
    if val == 0.0 {
        return 0;
    }
    let sign = if val < 0.0 { 0x8000_0000u32 } else { 0u32 };
    let abs_v = val.abs() as f64;
    let mut exp = abs_v.log2().floor() as i32;
    let mant_exp = exp - 20;
    let mut mant = (abs_v / 2.0_f64.powi(mant_exp)).round() as u32;
    if mant >= (1 << 21) {
        mant >>= 1;
        exp += 1;
    }
    let biased = ((exp - 20) + 788).clamp(0, 1023) as u32;
    sign | (biased << 21) | (mant & 0x1F_FFFF)
}

const VORBIS_N: usize = 256;
const VORBIS_HALF: usize = VORBIS_N / 2;

/// Encoded Vorbis I stream ready for Matroska/WebM muxing.
pub struct EncodedVorbis {
    /// Matroska Xiph-laced `CodecPrivate` containing id + comment + setup headers.
    pub codec_private: Vec<u8>,
    /// Encoded Vorbis audio packets (each advances 128 samples/channel after the first).
    pub packets: Vec<Vec<u8>>,
}

/// Pure-Rust Vorbis I encoder (256-point MDCT + adaptive Floor 1 + 8-bit Residue 0).
pub fn encode_vorbis_stream(
    samples: &[f32],
    sample_rate: u32,
    channels: usize,
) -> R<EncodedVorbis> {
    if channels == 0 || channels > 8 || sample_rate == 0 {
        return Err("Invalid Vorbis audio format".into());
    }

    // 1. Identification header (30 bytes)
    let mut id_hdr = Vec::with_capacity(30);
    id_hdr.push(1);
    id_hdr.extend_from_slice(b"vorbis");
    id_hdr.extend_from_slice(&0u32.to_le_bytes()); // version
    id_hdr.push(channels as u8);
    id_hdr.extend_from_slice(&sample_rate.to_le_bytes());
    id_hdr.extend_from_slice(&0i32.to_le_bytes()); // bitrate max
    id_hdr.extend_from_slice(&(128_000i32 * channels as i32).to_le_bytes()); // nominal
    id_hdr.extend_from_slice(&0i32.to_le_bytes()); // bitrate min
    id_hdr.push(0x88); // blocksize_0 = 2^8 = 256, blocksize_1 = 2^8 = 256
    id_hdr.push(1); // framing

    // 2. Comment header (empty vendor string — playback-only metadata)
    let mut comment_hdr = Vec::with_capacity(16);
    comment_hdr.push(3);
    comment_hdr.extend_from_slice(b"vorbis");
    comment_hdr.extend_from_slice(&0u32.to_le_bytes()); // vendor_length = 0
    comment_hdr.extend_from_slice(&0u32.to_le_bytes()); // user_comment_list_length = 0
    comment_hdr.push(1); // framing

    // 3. Setup header
    let mut sw = LsbWriter::new();
    sw.write_bits(5, 8);
    sw.write_bytes(b"vorbis");
    sw.write_bits(1, 8); // codebook_count - 1 = 1 (2 codebooks)

    // Codebook 0: classbook (2 entries, both length 1, lookup_type = 0)
    sw.write_bits(0x564342, 24);
    sw.write_bits(1, 16); // dimensions = 1
    sw.write_bits(2, 24); // entries = 2
    sw.write_bits(0, 1); // ordered = 0
    sw.write_bits(0, 1); // sparse = 0
    sw.write_bits(0, 5); // length[0] = 1
    sw.write_bits(0, 5); // length[1] = 1
    sw.write_bits(0, 4); // lookup_type = 0

    // Codebook 1: 256 entries, all length 8 (ordered!), lookup_type = 1 mapping i -> -128.0 + i
    sw.write_bits(0x564342, 24);
    sw.write_bits(1, 16); // dimensions = 1
    sw.write_bits(256, 24); // entries = 256
    sw.write_bits(1, 1); // ordered = 1
    sw.write_bits(7, 5); // current_length - 1 = 7 -> length = 8
    // ilog(256 - 0) = 9 bits for count = 256
    sw.write_bits(256, 9);
    sw.write_bits(1, 4); // lookup_type = 1
    sw.write_bits(vorbis_float32_pack(-128.0), 32); // min_value = -128.0
    sw.write_bits(vorbis_float32_pack(1.0), 32); // delta_value = 1.0
    sw.write_bits(7, 4); // value_bits - 1 = 7 -> 8 bits per multiplicand
    sw.write_bits(0, 1); // sequence_p = 0
    for i in 0..256u32 {
        sw.write_bits(i, 8);
    }

    // Time domain transforms (1 placeholder)
    sw.write_bits(0, 6);
    sw.write_bits(0, 16);

    // Floors (1 Floor 1 with 0 extra partitions -> flat gain between X=0 and X=128)
    sw.write_bits(0, 6); // floor_count - 1 = 0
    sw.write_bits(1, 16); // floor_type = 1
    sw.write_bits(0, 5); // partitions = 0
    sw.write_bits(0, 2); // multiplier - 1 = 0 (range = 256)
    sw.write_bits(7, 4); // rangebits = 7 -> X[1] = 128

    // Residues (1 Residue Type 0 covering all 128 MDCT bins in 1 partition)
    sw.write_bits(0, 6); // residue_count - 1 = 0
    sw.write_bits(0, 16); // residue_type = 0
    sw.write_bits(0, 24); // begin = 0
    sw.write_bits(VORBIS_HALF as u32, 24); // end = 128
    sw.write_bits((VORBIS_HALF - 1) as u32, 24); // partition_size - 1 = 127
    sw.write_bits(0, 6); // classifications - 1 = 0 (1 class)
    sw.write_bits(0, 8); // classbook = 0
    sw.write_bits(1, 3); // low_bits = 1 (pass 0 active)
    sw.write_bits(0, 1); // high_bits flag = 0
    sw.write_bits(1, 8); // book[0][0] = 1

    // Mappings (1 Mapping Type 0, uncoupled)
    sw.write_bits(0, 6);
    sw.write_bits(0, 16); // mapping_type = 0
    sw.write_bits(0, 1); // submaps = 1
    sw.write_bits(0, 1); // coupling_steps = 0
    sw.write_bits(0, 2); // reserved
    sw.write_bits(0, 8); // time[0] = 0
    sw.write_bits(0, 8); // floor[0] = 0
    sw.write_bits(0, 8); // residue[0] = 0

    // Modes (1 mode, short block = 256)
    sw.write_bits(0, 6);
    sw.write_bits(0, 1); // blockflag = 0
    sw.write_bits(0, 16); // windowtype = 0
    sw.write_bits(0, 16); // transformtype = 0
    sw.write_bits(0, 8); // mapping = 0
    sw.write_bits(1, 1); // framing_flag = 1
    let setup_hdr = sw.finish();

    // Xiph-lace the 3 headers into Matroska CodecPrivate
    let mut codec_private = Vec::with_capacity(4 + id_hdr.len() + comment_hdr.len() + setup_hdr.len());
    codec_private.push(2); // 3 headers -> 2 sizes
    xiph_lace(&mut codec_private, id_hdr.len());
    xiph_lace(&mut codec_private, comment_hdr.len());
    codec_private.extend_from_slice(&id_hdr);
    codec_private.extend_from_slice(&comment_hdr);
    codec_private.extend_from_slice(&setup_hdr);

    // Precompute Vorbis window and forward MDCT cosine matrix for N = 256
    let pi = std::f64::consts::PI;
    let mut win = [0.0f64; VORBIS_N];
    for (n, slot) in win.iter_mut().enumerate() {
        let s = ((n as f64 + 0.5) * pi / VORBIS_N as f64).sin();
        *slot = (0.5 * pi * s * s).sin();
    }
    let scale = 2.0 / VORBIS_N as f64;
    let mut cos_tab = vec![0.0f64; VORBIS_HALF * VORBIS_N];
    for k in 0..VORBIS_HALF {
        for n in 0..VORBIS_N {
            cos_tab[k * VORBIS_N + n] =
                (pi / VORBIS_N as f64 * (n as f64 + 0.5 + VORBIS_N as f64 / 4.0) * (k as f64 + 0.5))
                    .cos()
                    * scale;
        }
    }

    let total_frames = samples.len() / channels;
    // Pad with half-window lead-in and tail so overlap-add covers every input sample cleanly
    let total_packets = (total_frames + VORBIS_HALF - 1) / VORBIS_HALF + 2;
    let mut packets = Vec::with_capacity(total_packets);

    for p_idx in 0..total_packets {
        let start = (p_idx as isize) * (VORBIS_HALF as isize) - (VORBIS_HALF as isize);
        let mut pw = LsbWriter::new();
        pw.write_bits(0, 1); // audio packet type = 0

        let mut ch_bins = vec![[0.0f64; VORBIS_HALF]; channels];
        let mut ch_gain = vec![1.0f64; channels];

        for c in 0..channels {
            let mut windowed = [0.0f64; VORBIS_N];
            for n in 0..VORBIS_N {
                let s_idx = start + n as isize;
                let s = if s_idx >= 0 && (s_idx as usize) < total_frames {
                    f64::from(samples[(s_idx as usize) * channels + c].clamp(-1.0, 1.0))
                } else {
                    0.0
                };
                windowed[n] = s * win[n];
            }
            let mut peak = 0.0f64;
            for k in 0..VORBIS_HALF {
                let row = &cos_tab[k * VORBIS_N..(k + 1) * VORBIS_N];
                let mut acc = 0.0f64;
                for n in 0..VORBIS_N {
                    acc += windowed[n] * row[n];
                }
                ch_bins[c][k] = acc;
                let a = acc.abs();
                if a > peak {
                    peak = a;
                }
            }
            // Choose smallest Floor 1 dB index whose dynamic range fits peak in [-127, 127]
            let mut y_idx = 255usize;
            for idx in 0..256 {
                if f64::from(vorbis_floor1_db(idx)) * 126.0 >= peak {
                    y_idx = idx;
                    break;
                }
            }
            ch_gain[c] = f64::from(vorbis_floor1_db(y_idx)).max(1e-9);
            // Floor 1 packet data: nonzero = 1, Y[0] (8 bits), Y[1] (8 bits)
            pw.write_bits(1, 1);
            pw.write_bits(y_idx as u32, 8);
            pw.write_bits(y_idx as u32, 8);
        }

        // Residue Type 0: 1 partition of 128 bins per channel, 1 pass
        // First emit class 0 for each channel (Codebook 0 entry 0 = 1 bit '0')
        for _ in 0..channels {
            pw.write_bits(0, 1);
        }
        // Then emit 128 quantized bins per channel via Codebook 1 (8 bits MSB-reversed)
        for c in 0..channels {
            let inv_g = 1.0 / ch_gain[c];
            for k in 0..VORBIS_HALF {
                let q = (ch_bins[c][k] * inv_g).round().clamp(-128.0, 127.0) as i32;
                let entry = (q + 128) as u8;
                // Vorbis canonical codeword for 256 length-8 entries: bit-reverse(entry)
                pw.write_bits(u32::from(entry.reverse_bits()), 8);
            }
        }
        packets.push(pw.finish());
    }

    Ok(EncodedVorbis {
        codec_private,
        packets,
    })
}

fn xiph_lace(out: &mut Vec<u8>, mut len: usize) {
    while len >= 255 {
        out.push(255);
        len -= 255;
    }
    out.push(len as u8);
}

fn vorbis_ilog(v: i32) -> u32 {
    if v <= 0 {
        0
    } else {
        32 - (v as u32).leading_zeros()
    }
}

fn vorbis_float32_unpack(x: u32) -> f32 {
    let mant = (x & 0x1F_FFFF) as f64;
    let sign = (x & 0x8000_0000) != 0;
    let exp = ((x & 0x7FE0_0000) >> 21) as i32;
    let v = mant * 2.0_f64.powi(exp - 788);
    (if sign { -v } else { v }) as f32
}

fn vorbis_lookup1_values(entries: usize, dim: usize) -> usize {
    if dim == 0 || entries == 0 {
        return 0;
    }
    let mut r = (entries as f64).powf(1.0 / dim as f64).floor() as usize;
    while (r + 1).checked_pow(dim as u32).is_some_and(|p| p <= entries) {
        r += 1;
    }
    while r > 0 && r.checked_pow(dim as u32).is_none_or(|p| p > entries) {
        r -= 1;
    }
    r
}

struct VorbisTrieNode {
    child: [i32; 2], // >= 0: child node index; < 0: -(symbol + 1); i32::MIN: empty
    full: bool,
}

struct VorbisCodebook {
    dim: usize,
    nodes: Vec<VorbisTrieNode>,
    lookup_type: u8,
    min_val: f32,
    delta_val: f32,
    sequence_p: bool,
    lookup_values: usize,
    multiplicands: Vec<u32>,
}

fn update_trie_full(nodes: &mut [VorbisTrieNode], idx: usize) {
    let c0 = nodes[idx].child[0];
    let c1 = nodes[idx].child[1];
    let f0 = c0 != i32::MIN && (c0 < 0 || nodes[c0 as usize].full);
    let f1 = c1 != i32::MIN && (c1 < 0 || nodes[c1 as usize].full);
    nodes[idx].full = f0 && f1;
}

fn insert_trie(nodes: &mut Vec<VorbisTrieNode>, cur: usize, rem: u8, sym: usize) -> bool {
    if rem == 1 {
        for side in 0..2usize {
            if nodes[cur].child[side] == i32::MIN {
                nodes[cur].child[side] = -((sym as i32) + 1);
                update_trie_full(nodes, cur);
                return true;
            }
        }
        return false;
    }
    for side in 0..2usize {
        let c = nodes[cur].child[side];
        if c == i32::MIN {
            let new_idx = nodes.len();
            nodes.push(VorbisTrieNode {
                child: [i32::MIN, i32::MIN],
                full: false,
            });
            nodes[cur].child[side] = new_idx as i32;
            let ok = insert_trie(nodes, new_idx, rem - 1, sym);
            update_trie_full(nodes, cur);
            return ok;
        } else if c >= 0 && !nodes[c as usize].full {
            if insert_trie(nodes, c as usize, rem - 1, sym) {
                update_trie_full(nodes, cur);
                return true;
            }
        }
    }
    false
}

impl VorbisCodebook {
    fn parse(br: &mut LsbReader<'_>) -> R<Self> {
        let sync = br.read_bits(24);
        if sync != 0x564342 {
            return Err(format!("Invalid Vorbis codebook sync 0x{sync:06x}"));
        }
        let dim = br.read_bits(16) as usize;
        let entries = br.read_bits(24) as usize;
        let ordered = br.read_bits(1) != 0;
        let mut lengths = vec![0u8; entries];
        if !ordered {
            let sparse = br.read_bits(1) != 0;
            for slot in &mut lengths {
                if sparse {
                    if br.read_bits(1) != 0 {
                        *slot = (br.read_bits(5) + 1) as u8;
                    }
                } else {
                    *slot = (br.read_bits(5) + 1) as u8;
                }
            }
        } else {
            let mut cur_len = (br.read_bits(5) + 1) as u8;
            let mut idx = 0usize;
            while idx < entries {
                let bits = vorbis_ilog((entries - idx) as i32);
                let num = br.read_bits(bits) as usize;
                let end = (idx + num).min(entries);
                for slot in &mut lengths[idx..end] {
                    *slot = cur_len;
                }
                idx = end;
                cur_len = cur_len.saturating_add(1);
            }
        }

        // Build Vorbis I §3.2.1 canonical leftmost binary trie
        let mut nodes = vec![VorbisTrieNode {
            child: [i32::MIN, i32::MIN],
            full: false,
        }];
        for (sym, &len) in lengths.iter().enumerate() {
            if len == 0 || len > 32 {
                continue;
            }
            let _ = insert_trie(&mut nodes, 0, len, sym);
        }

        let lookup_type = br.read_bits(4) as u8;
        let mut min_val = 0.0f32;
        let mut delta_val = 0.0f32;
        let mut sequence_p = false;
        let mut lookup_values = 0usize;
        let mut multiplicands = Vec::new();
        if lookup_type == 1 || lookup_type == 2 {
            min_val = vorbis_float32_unpack(br.read_bits(32));
            delta_val = vorbis_float32_unpack(br.read_bits(32));
            let value_bits = br.read_bits(4) + 1;
            sequence_p = br.read_bits(1) != 0;
            lookup_values = if lookup_type == 1 {
                vorbis_lookup1_values(entries, dim)
            } else {
                entries.saturating_mul(dim)
            };
            multiplicands.reserve(lookup_values);
            for _ in 0..lookup_values {
                multiplicands.push(br.read_bits(value_bits));
            }
        } else if lookup_type != 0 {
            return Err(format!("Unsupported Vorbis codebook lookup type {lookup_type}"));
        }

        Ok(Self {
            dim,
            nodes,
            lookup_type,
            min_val,
            delta_val,
            sequence_p,
            lookup_values,
            multiplicands,
        })
    }

    fn decode_scalar(&self, br: &mut LsbReader<'_>) -> Option<usize> {
        let mut cur = 0usize;
        for _ in 0..33 {
            if br.eof() {
                return None;
            }
            let bit = br.read_bits(1) as usize;
            let next = self.nodes[cur].child[bit];
            if next == i32::MIN {
                return None;
            }
            if next < 0 {
                return Some((-next - 1) as usize);
            }
            cur = next as usize;
        }
        None
    }

    fn entry_vec(&self, entry: usize, out: &mut [f32]) {
        if self.dim == 0 || self.lookup_type == 0 || self.multiplicands.is_empty() {
            for s in out.iter_mut().take(self.dim) {
                *s = 0.0;
            }
            return;
        }
        let mut last = 0.0f32;
        if self.lookup_type == 1 {
            let mut idx_div = 1usize;
            let lv = self.lookup_values.max(1);
            for slot in out.iter_mut().take(self.dim) {
                let off = (entry / idx_div) % lv;
                let v = self.multiplicands[off] as f32 * self.delta_val + self.min_val + last;
                if self.sequence_p {
                    last = v;
                }
                *slot = v;
                idx_div = idx_div.saturating_mul(lv);
            }
        } else {
            let base = entry.saturating_mul(self.dim);
            for (d, slot) in out.iter_mut().take(self.dim).enumerate() {
                let m = self.multiplicands.get(base + d).copied().unwrap_or(0);
                let v = m as f32 * self.delta_val + self.min_val + last;
                if self.sequence_p {
                    last = v;
                }
                *slot = v;
            }
        }
    }
}

struct VorbisFloor1 {
    partition_classes: Vec<usize>,
    class_dim: Vec<usize>,
    class_subclasses: Vec<u32>,
    class_masterbooks: Vec<usize>,
    subclass_books: Vec<Vec<i32>>,
    multiplier: usize,
    x_list: Vec<i32>,
    sorted_order: Vec<usize>,
    low_neighbor: Vec<usize>,
    high_neighbor: Vec<usize>,
}

impl VorbisFloor1 {
    fn parse(br: &mut LsbReader<'_>) -> R<Self> {
        let partitions = br.read_bits(5) as usize;
        let mut partition_classes = Vec::with_capacity(partitions);
        let mut max_class = -1i32;
        for _ in 0..partitions {
            let c = br.read_bits(4) as usize;
            if c as i32 > max_class {
                max_class = c as i32;
            }
            partition_classes.push(c);
        }
        let num_classes = if max_class >= 0 { (max_class + 1) as usize } else { 0 };
        let mut class_dim = vec![0usize; num_classes];
        let mut class_subclasses = vec![0u32; num_classes];
        let mut class_masterbooks = vec![0usize; num_classes];
        let mut subclass_books = vec![Vec::new(); num_classes];
        for c in 0..num_classes {
            class_dim[c] = br.read_bits(3) as usize + 1;
            let sc = br.read_bits(2);
            class_subclasses[c] = sc;
            if sc != 0 {
                class_masterbooks[c] = br.read_bits(8) as usize;
            }
            let n_sub = 1usize << sc;
            let mut sb = Vec::with_capacity(n_sub);
            for _ in 0..n_sub {
                sb.push(br.read_bits(8) as i32 - 1);
            }
            subclass_books[c] = sb;
        }
        let multiplier = br.read_bits(2) as usize + 1;
        let rangebits = br.read_bits(4);
        let mut x_list = Vec::new();
        x_list.push(0i32);
        x_list.push(1i32 << rangebits);
        for &cls in &partition_classes {
            for _ in 0..class_dim[cls] {
                x_list.push(br.read_bits(rangebits) as i32);
            }
        }
        let values = x_list.len();
        let mut sorted_order: Vec<usize> = (0..values).collect();
        sorted_order.sort_by_key(|&i| x_list[i]);
        let mut low_neighbor = vec![0usize; values];
        let mut high_neighbor = vec![0usize; values];
        for i in 2..values {
            let xi = x_list[i];
            let mut best_lo = 0usize;
            let mut best_lo_x = i32::MIN;
            let mut best_hi = 1usize;
            let mut best_hi_x = i32::MAX;
            for j in 0..i {
                let xj = x_list[j];
                if xj < xi && xj > best_lo_x {
                    best_lo_x = xj;
                    best_lo = j;
                }
                if xj > xi && xj < best_hi_x {
                    best_hi_x = xj;
                    best_hi = j;
                }
            }
            low_neighbor[i] = best_lo;
            high_neighbor[i] = best_hi;
        }
        Ok(Self {
            partition_classes,
            class_dim,
            class_subclasses,
            class_masterbooks,
            subclass_books,
            multiplier,
            x_list,
            sorted_order,
            low_neighbor,
            high_neighbor,
        })
    }

    fn decode_packet(&self, br: &mut LsbReader<'_>, books: &[VorbisCodebook], half_n: usize) -> Option<Vec<f32>> {
        if br.read_bits(1) == 0 {
            return None;
        }
        const RANGES: [i32; 4] = [256, 128, 86, 64];
        let range = RANGES[(self.multiplier - 1).min(3)];
        let y_bits = vorbis_ilog(range - 1);
        let values = self.x_list.len();
        let mut y = vec![0i32; values];
        y[0] = br.read_bits(y_bits) as i32;
        y[1] = br.read_bits(y_bits) as i32;
        let mut offset = 2usize;
        for &cls in &self.partition_classes {
            let cdim = self.class_dim[cls];
            let cbits = self.class_subclasses[cls];
            let csub = (1usize << cbits) - 1;
            let mut cval = if cbits > 0 {
                books.get(self.class_masterbooks[cls])?.decode_scalar(br)?
            } else {
                0
            };
            for _ in 0..cdim {
                let book_id = self.subclass_books[cls][cval & csub];
                cval >>= cbits;
                if book_id >= 0 {
                    y[offset] = books.get(book_id as usize)?.decode_scalar(br)? as i32;
                } else {
                    y[offset] = 0;
                }
                offset += 1;
            }
        }

        // Step 2: amplitude reconstruction
        let mut step2 = vec![false; values];
        let mut final_y = vec![0i32; values];
        step2[0] = true;
        step2[1] = true;
        final_y[0] = y[0];
        final_y[1] = y[1];
        for i in 2..values {
            let lo = self.low_neighbor[i];
            let hi = self.high_neighbor[i];
            let predicted = render_point(
                self.x_list[lo],
                final_y[lo],
                self.x_list[hi],
                final_y[hi],
                self.x_list[i],
            );
            let val = y[i];
            let highroom = range - predicted;
            let lowroom = predicted;
            let room = highroom.min(lowroom) * 2;
            if val != 0 {
                step2[lo] = true;
                step2[hi] = true;
                step2[i] = true;
                final_y[i] = if val >= room {
                    if highroom > lowroom {
                        val - lowroom + predicted
                    } else {
                        predicted - val + highroom - 1
                    }
                } else if (val & 1) != 0 {
                    predicted - ((val + 1) >> 1)
                } else {
                    predicted + (val >> 1)
                };
            } else {
                step2[i] = false;
                final_y[i] = predicted;
            }
        }

        // Step 3: curve synthesis
        let mut curve = vec![0.0f32; half_n];
        let mut hx = 0i32;
        let mut lx = 0i32;
        let mut ly = final_y[0] * self.multiplier as i32;
        for &idx in &self.sorted_order[1..] {
            if step2[idx] {
                let hy = final_y[idx] * self.multiplier as i32;
                hx = self.x_list[idx];
                render_line(lx, ly, hx, hy, &mut curve);
                lx = hx;
                ly = hy;
            }
        }
        let tail_val = vorbis_floor1_db(ly.clamp(0, 255) as usize);
        let start_tail = (hx.max(0) as usize).min(half_n);
        for slot in &mut curve[start_tail..half_n] {
            *slot = tail_val;
        }
        Some(curve)
    }
}

fn render_point(x0: i32, y0: i32, x1: i32, y1: i32, x: i32) -> i32 {
    let dy = y1 - y0;
    let adx = (x1 - x0).max(1);
    let ady = dy.abs();
    let err = ady * (x - x0);
    let off = err / adx;
    if dy < 0 {
        y0 - off
    } else {
        y0 + off
    }
}

fn render_line(x0: i32, y0: i32, x1: i32, y1: i32, out: &mut [f32]) {
    let dy = y1 - y0;
    let adx = (x1 - x0).max(1);
    let ady = dy.abs();
    let base = dy / adx;
    let mut x = x0;
    let mut y = y0;
    let mut err = 0i32;
    let sy = if dy < 0 { base - 1 } else { base + 1 };
    let ady_rem = ady - base.abs() * adx;
    if (x as usize) < out.len() && x >= 0 {
        out[x as usize] = vorbis_floor1_db(y.clamp(0, 255) as usize);
    }
    while x + 1 < x1 {
        x += 1;
        err += ady_rem;
        if err >= adx {
            err -= adx;
            y += sy;
        } else {
            y += base;
        }
        if (x as usize) < out.len() && x >= 0 {
            out[x as usize] = vorbis_floor1_db(y.clamp(0, 255) as usize);
        }
    }
}

struct VorbisResidue {
    res_type: u16,
    begin: usize,
    end: usize,
    partition_size: usize,
    classifications: usize,
    classbook: usize,
    books: Vec<[i32; 8]>,
}

impl VorbisResidue {
    fn parse(br: &mut LsbReader<'_>) -> R<Self> {
        let res_type = br.read_bits(16) as u16;
        if res_type > 2 {
            return Err(format!("Unsupported Vorbis residue type {res_type}"));
        }
        let begin = br.read_bits(24) as usize;
        let end = br.read_bits(24) as usize;
        let partition_size = br.read_bits(24) as usize + 1;
        let classifications = br.read_bits(6) as usize + 1;
        let classbook = br.read_bits(8) as usize;
        let mut cascades = vec![0u8; classifications];
        for slot in &mut cascades {
            let low = br.read_bits(3) as u8;
            let high = if br.read_bits(1) != 0 { br.read_bits(5) as u8 } else { 0 };
            *slot = (high << 3) | low;
        }
        let mut books = vec![[-1i32; 8]; classifications];
        for c in 0..classifications {
            for b in 0..8 {
                if ((cascades[c] >> b) & 1) != 0 {
                    books[c][b] = br.read_bits(8) as i32;
                }
            }
        }
        Ok(Self {
            res_type,
            begin,
            end,
            partition_size,
            classifications,
            classbook,
            books,
        })
    }

    fn decode(
        &self,
        br: &mut LsbReader<'_>,
        codebooks: &[VorbisCodebook],
        ch_bufs: &mut [Vec<f32>],
        do_not_decode: &[bool],
        half_n: usize,
    ) {
        let ch_count = ch_bufs.len();
        if ch_count == 0 {
            return;
        }
        if self.res_type == 2 {
            if do_not_decode.iter().all(|&d| d) {
                return;
            }
            let total_len = ch_count * half_n;
            let mut flat = vec![vec![0.0f32; total_len]];
            self.decode_01(br, codebooks, &mut flat, &[false], total_len, true);
            for i in 0..half_n {
                for c in 0..ch_count {
                    ch_bufs[c][i] = flat[0][i * ch_count + c];
                }
            }
        } else {
            self.decode_01(br, codebooks, ch_bufs, do_not_decode, half_n, self.res_type == 1);
        }
    }

    fn decode_01(
        &self,
        br: &mut LsbReader<'_>,
        codebooks: &[VorbisCodebook],
        ch_bufs: &mut [Vec<f32>],
        do_not_decode: &[bool],
        limit_end: usize,
        is_type1: bool,
    ) {
        let Some(cbook) = codebooks.get(self.classbook) else {
            return;
        };
        let classwords = cbook.dim.max(1);
        let actual_begin = self.begin.min(limit_end);
        let actual_end = self.end.min(limit_end);
        if actual_end <= actual_begin {
            return;
        }
        let n_to_read = actual_end - actual_begin;
        let part_read = n_to_read / self.partition_size.max(1);
        if part_read == 0 {
            return;
        }
        let ch_count = ch_bufs.len();
        let mut classifications = vec![vec![0usize; part_read + classwords]; ch_count];
        let mut tmp = vec![0.0f32; 64];

        for pass in 0..8usize {
            let mut p_idx = 0usize;
            while p_idx < part_read {
                if pass == 0 {
                    for c in 0..ch_count {
                        if do_not_decode[c] {
                            continue;
                        }
                        let Some(mut temp) = cbook.decode_scalar(br) else {
                            return;
                        };
                        for k in (0..classwords).rev() {
                            if p_idx + k < part_read {
                                classifications[c][p_idx + k] = temp % self.classifications.max(1);
                            }
                            temp /= self.classifications.max(1);
                        }
                    }
                }
                for _ in 0..classwords {
                    if p_idx >= part_read {
                        break;
                    }
                    let offset = actual_begin + p_idx * self.partition_size;
                    for c in 0..ch_count {
                        if do_not_decode[c] {
                            continue;
                        }
                        let cls = classifications[c][p_idx];
                        let vqbook_id = self.books[cls][pass];
                        if vqbook_id < 0 {
                            continue;
                        }
                        let Some(vqbook) = codebooks.get(vqbook_id as usize) else {
                            continue;
                        };
                        let dim = vqbook.dim.max(1);
                        if tmp.len() < dim {
                            tmp.resize(dim, 0.0);
                        }
                        if !is_type1 {
                            // Residue Type 0 (interleaved stride)
                            let step = self.partition_size / dim;
                            for i in 0..step {
                                let Some(entry) = vqbook.decode_scalar(br) else {
                                    return;
                                };
                                vqbook.entry_vec(entry, &mut tmp);
                                for j in 0..dim {
                                    let dst = offset + i + j * step;
                                    if dst < limit_end {
                                        ch_bufs[c][dst] += tmp[j];
                                    }
                                }
                            }
                        } else {
                            // Residue Type 1 / 2 (sequential)
                            let mut i = 0usize;
                            while i < self.partition_size {
                                let Some(entry) = vqbook.decode_scalar(br) else {
                                    return;
                                };
                                vqbook.entry_vec(entry, &mut tmp);
                                for j in 0..dim {
                                    let dst = offset + i + j;
                                    if dst < limit_end {
                                        ch_bufs[c][dst] += tmp[j];
                                    }
                                }
                                i += dim;
                            }
                        }
                    }
                    p_idx += 1;
                }
            }
        }
    }
}

struct VorbisMapping {
    coupling: Vec<(usize, usize)>,
    mux: Vec<usize>,
    submap_floor: Vec<usize>,
    submap_residue: Vec<usize>,
}

struct VorbisMode {
    blockflag: bool,
    mapping: usize,
}

fn fft_radix2(buf: &mut [(f64, f64)]) {
    let n = buf.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = -2.0 * std::f64::consts::PI / len as f64;
        let wlen = (ang.cos(), ang.sin());
        let mut i = 0usize;
        while i < n {
            let mut w = (1.0f64, 0.0f64);
            for k in 0..half {
                let u = buf[i + k];
                let v0 = buf[i + k + half];
                let v = (v0.0 * w.0 - v0.1 * w.1, v0.0 * w.1 + v0.1 * w.0);
                buf[i + k] = (u.0 + v.0, u.1 + v.1);
                buf[i + k + half] = (u.0 - v.0, u.1 - v.1);
                w = (w.0 * wlen.0 - w.1 * wlen.1, w.0 * wlen.1 + w.1 * wlen.0);
            }
            i += len;
        }
        len <<= 1;
    }
}

/// Fast exact Vorbis I IMDCT of length `N = 2 * spec.len()` via two `N`-point radix-2 FFTs.
fn vorbis_imdct(spec: &[f32]) -> Vec<f64> {
    let m = spec.len();
    let n = m * 2;
    let pi = std::f64::consts::PI;
    let shift = 0.5 + n as f64 / 4.0;
    let mut ev = vec![(0.0f64, 0.0f64); n];
    let mut od = vec![(0.0f64, 0.0f64); n];
    for k in 0..m {
        let xk = f64::from(spec[k]);
        let kf = k as f64 + 0.5;
        let a_ev = -pi / n as f64 * shift * kf;
        let a_od = -pi / n as f64 * (shift + 1.0) * kf;
        ev[k] = (xk * a_ev.cos(), xk * a_ev.sin());
        od[k] = (xk * a_od.cos(), xk * a_od.sin());
    }
    fft_radix2(&mut ev);
    fft_radix2(&mut od);
    let mut out = vec![0.0f64; n];
    for idx in 0..m {
        let ang = -pi * idx as f64 / n as f64;
        let c = ang.cos();
        let s = ang.sin();
        out[2 * idx] = ev[idx].0 * c - ev[idx].1 * s;
        out[2 * idx + 1] = od[idx].0 * c - od[idx].1 * s;
    }
    out
}

fn vorbis_window_slope(i: usize, len: usize) -> f64 {
    let s = ((i as f64 + 0.5) / len as f64 * (std::f64::consts::PI * 0.5)).sin();
    (std::f64::consts::PI * 0.5 * s * s).sin()
}

/// General pure-Rust Vorbis I decoder for Matroska/WebM `A_VORBIS` tracks (Xiph-laced CodecPrivate).
/// Supports arbitrary Vorbis I block sizes (64..=8192), Floor 1, Residue 0/1/2, and channel coupling.
pub fn decode_vorbis_matroska(codec_private: &[u8], packets: &[Vec<u8>]) -> R<(u32, usize, Vec<f32>)> {
    if codec_private.len() < 3 || codec_private[0] != 2 {
        return Err("Invalid Matroska Vorbis CodecPrivate".into());
    }
    let mut pos = 1usize;
    let mut sizes = [0usize; 2];
    for slot in &mut sizes {
        let mut s = 0usize;
        loop {
            let b = *codec_private.get(pos).ok_or("Truncated Vorbis header lacing")?;
            pos += 1;
            s += usize::from(b);
            if b < 255 {
                break;
            }
        }
        *slot = s;
    }
    let id_hdr = codec_private
        .get(pos..pos + sizes[0])
        .ok_or("Truncated Vorbis identification header")?;
    let setup_start = pos + sizes[0] + sizes[1];
    let setup_hdr = codec_private
        .get(setup_start..)
        .ok_or("Truncated Vorbis setup header")?;

    if id_hdr.len() < 30 || &id_hdr[0..7] != b"\x01vorbis" {
        return Err("Invalid Vorbis identification header".into());
    }
    let channels = usize::from(id_hdr[11]);
    let sample_rate = u32::from_le_bytes([id_hdr[12], id_hdr[13], id_hdr[14], id_hdr[15]]);
    let bs0 = 1usize << (id_hdr[28] & 0x0F);
    let bs1 = 1usize << (id_hdr[28] >> 4);
    if channels == 0 || sample_rate == 0 || bs0 < 64 || bs1 > 8192 || bs0 > bs1 {
        return Err(format!("Invalid Vorbis stream parameters (ch={channels}, sr={sample_rate}, bs={bs0}/{bs1})"));
    }

    // Parse Setup Header
    if setup_hdr.len() < 8 || &setup_hdr[0..7] != b"\x05vorbis" {
        return Err("Invalid Vorbis setup header".into());
    }
    let mut sr = LsbReader::new(&setup_hdr[7..]);

    let cb_count = sr.read_bits(8) as usize + 1;
    let mut codebooks = Vec::with_capacity(cb_count);
    for _ in 0..cb_count {
        codebooks.push(VorbisCodebook::parse(&mut sr)?);
    }
    let time_count = sr.read_bits(6) as usize + 1;
    for _ in 0..time_count {
        let _ = sr.read_bits(16);
    }
    let floor_count = sr.read_bits(6) as usize + 1;
    let mut floors = Vec::with_capacity(floor_count);
    for _ in 0..floor_count {
        let ftype = sr.read_bits(16);
        if ftype == 1 {
            floors.push(Some(VorbisFloor1::parse(&mut sr)?));
        } else if ftype == 0 {
            let _ = sr.read_bits(8);
            let _ = sr.read_bits(16);
            let _ = sr.read_bits(16);
            let _ = sr.read_bits(6);
            let _ = sr.read_bits(8);
            let nb = sr.read_bits(4) as usize + 1;
            for _ in 0..nb {
                let _ = sr.read_bits(8);
            }
            floors.push(None);
        } else {
            return Err(format!("Unsupported Vorbis floor type {ftype}"));
        }
    }
    let res_count = sr.read_bits(6) as usize + 1;
    let mut residues = Vec::with_capacity(res_count);
    for _ in 0..res_count {
        residues.push(VorbisResidue::parse(&mut sr)?);
    }
    let map_count = sr.read_bits(6) as usize + 1;
    let mut mappings = Vec::with_capacity(map_count);
    let ch_bits = vorbis_ilog(channels as i32 - 1);
    for _ in 0..map_count {
        let mtype = sr.read_bits(16);
        if mtype != 0 {
            return Err(format!("Unsupported Vorbis mapping type {mtype}"));
        }
        let submaps = if sr.read_bits(1) != 0 { sr.read_bits(4) as usize + 1 } else { 1 };
        let mut coupling = Vec::new();
        if sr.read_bits(1) != 0 {
            let steps = sr.read_bits(8) as usize + 1;
            for _ in 0..steps {
                let mag = sr.read_bits(ch_bits) as usize;
                let ang = sr.read_bits(ch_bits) as usize;
                coupling.push((mag, ang));
            }
        }
        let _reserved = sr.read_bits(2);
        let mut mux = vec![0usize; channels];
        if submaps > 1 {
            for slot in &mut mux {
                *slot = sr.read_bits(4) as usize;
            }
        }
        let mut submap_floor = Vec::with_capacity(submaps);
        let mut submap_residue = Vec::with_capacity(submaps);
        for _ in 0..submaps {
            let _time = sr.read_bits(8);
            submap_floor.push(sr.read_bits(8) as usize);
            submap_residue.push(sr.read_bits(8) as usize);
        }
        mappings.push(VorbisMapping {
            coupling,
            mux,
            submap_floor,
            submap_residue,
        });
    }
    let mode_count = sr.read_bits(6) as usize + 1;
    let mut modes = Vec::with_capacity(mode_count);
    for _ in 0..mode_count {
        let blockflag = sr.read_bits(1) != 0;
        let _win = sr.read_bits(16);
        let _tr = sr.read_bits(16);
        let mapping = sr.read_bits(8) as usize;
        modes.push(VorbisMode { blockflag, mapping });
    }
    let mode_bits = vorbis_ilog(mode_count as i32 - 1);

    // Decode audio packets with proper short/long overlap-add
    let mut prev_pcm: Vec<Vec<f64>> = Vec::new();
    let mut prev_n = 0usize;
    let mut out = Vec::with_capacity(packets.len() * (bs0 / 2) * channels);

    for pkt in packets {
        if pkt.is_empty() {
            continue;
        }
        let mut br = LsbReader::new(pkt);
        if br.read_bits(1) != 0 {
            continue;
        }
        let mode_idx = br.read_bits(mode_bits) as usize;
        let Some(mode) = modes.get(mode_idx) else {
            continue;
        };
        let n = if mode.blockflag { bs1 } else { bs0 };
        let half_n = n / 2;
        let (prev_win, next_win) = if mode.blockflag {
            (br.read_bits(1) != 0, br.read_bits(1) != 0)
        } else {
            (false, false)
        };
        let Some(mapping) = mappings.get(mode.mapping) else {
            continue;
        };

        // Floor decode per channel
        let mut floor_curves: Vec<Option<Vec<f32>>> = Vec::with_capacity(channels);
        let mut no_residue = vec![false; channels];
        for c in 0..channels {
            let sub = mapping.mux[c];
            let f_idx = mapping.submap_floor[sub];
            let curve = floors
                .get(f_idx)
                .and_then(|o| o.as_ref())
                .and_then(|fl| fl.decode_packet(&mut br, &codebooks, half_n));
            if curve.is_none() {
                no_residue[c] = true;
            }
            floor_curves.push(curve);
        }

        // Propagate nonzero across coupled channel pairs
        for &(mag, ang) in &mapping.coupling {
            if mag < channels && ang < channels && (!no_residue[mag] || !no_residue[ang]) {
                no_residue[mag] = false;
                no_residue[ang] = false;
            }
        }

        // Residue decode per submap
        let mut spec = vec![vec![0.0f32; half_n]; channels];
        for s in 0..mapping.submap_residue.len() {
            let mut sub_ch = Vec::new();
            let mut sub_dnd = Vec::new();
            for c in 0..channels {
                if mapping.mux[c] == s {
                    sub_ch.push(c);
                    sub_dnd.push(no_residue[c]);
                }
            }
            if sub_ch.is_empty() {
                continue;
            }
            let r_idx = mapping.submap_residue[s];
            if let Some(res) = residues.get(r_idx) {
                let mut sub_bufs = vec![vec![0.0f32; half_n]; sub_ch.len()];
                res.decode(&mut br, &codebooks, &mut sub_bufs, &sub_dnd, half_n);
                for (si, &c) in sub_ch.iter().enumerate() {
                    spec[c] = std::mem::take(&mut sub_bufs[si]);
                }
            }
        }

        // Inverse square polar channel coupling
        for &(mag, ang) in mapping.coupling.iter().rev() {
            if mag >= channels || ang >= channels {
                continue;
            }
            for i in 0..half_n {
                let m = spec[mag][i];
                let a = spec[ang][i];
                let (nm, na) = if m > 0.0 {
                    if a > 0.0 { (m, m - a) } else { (m + a, m) }
                } else if a > 0.0 {
                    (m, m + a)
                } else {
                    (m - a, m)
                };
                spec[mag][i] = nm;
                spec[ang][i] = na;
            }
        }

        // Dot product with floor curve
        for c in 0..channels {
            if let Some(curve) = &floor_curves[c] {
                for i in 0..half_n {
                    spec[c][i] *= curve[i];
                }
            } else {
                spec[c].fill(0.0);
            }
        }

        // Window bounds (Vorbis I §4.3.1)
        let left_len = if mode.blockflag && !prev_win { bs0 / 2 } else { n / 2 };
        let left_start = n / 4 - left_len / 2;
        let right_len = if mode.blockflag && !next_win { bs0 / 2 } else { n / 2 };
        let right_start = (3 * n) / 4 - right_len / 2;
        let right_end = (3 * n) / 4 + right_len / 2;

        // IMDCT + window
        let mut cur_pcm = Vec::with_capacity(channels);
        for c in 0..channels {
            let mut time = vorbis_imdct(&spec[c]);
            for slot in &mut time[..left_start] {
                *slot = 0.0;
            }
            for i in 0..left_len {
                time[left_start + i] *= vorbis_window_slope(i, left_len);
            }
            for i in 0..right_len {
                time[right_start + i] *= vorbis_window_slope(right_len - 1 - i, right_len);
            }
            for slot in &mut time[right_end..n] {
                *slot = 0.0;
            }
            cur_pcm.push(time);
        }

        // Overlap-add with previous window
        if prev_n > 0 {
            let prev_right_center = (3 * prev_n) / 4;
            let cur_left_center = n / 4;
            let ov_len = prev_n.min(n) / 2;
            let emit_len = prev_n / 4 + n / 4;
            let prev_start = prev_n / 2;
            let cur_offset = prev_right_center - prev_start - ov_len / 2;
            let cur_begin = cur_left_center - ov_len / 2;
            for i in 0..emit_len {
                for c in 0..channels {
                    let p = if prev_start + i < prev_n {
                        prev_pcm[c][prev_start + i]
                    } else {
                        0.0
                    };
                    let q = if i >= cur_offset && (cur_begin + (i - cur_offset)) < n / 2 {
                        cur_pcm[c][cur_begin + (i - cur_offset)]
                    } else {
                        0.0
                    };
                    out.push((p + q).clamp(-1.0, 1.0) as f32);
                }
            }
        }
        prev_pcm = cur_pcm;
        prev_n = n;
    }

    Ok((sample_rate, channels, out))
}

struct LsbReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> LsbReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn eof(&self) -> bool {
        (self.bit_pos >> 3) >= self.data.len()
    }

    fn read_bits(&mut self, count: u32) -> u32 {
        let mut val = 0u32;
        for i in 0..count {
            let byte_idx = self.bit_pos >> 3;
            let bit = if byte_idx < self.data.len() {
                (self.data[byte_idx] >> (self.bit_pos & 7)) & 1
            } else {
                0
            };
            self.bit_pos += 1;
            val |= u32::from(bit) << i;
        }
        val
    }
}
