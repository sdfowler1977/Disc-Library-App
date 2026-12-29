//! Pure-Rust VP8 intra picture encoder for WebM video streams.
//!
//! Encodes 8-bit 4:2:0 YCbCr pictures into conforming VP8 keyframe packets
//! using 16x16 luma and 8x8 chroma intra prediction (`DC`, `V`, `H`, `TM`),
//! 4x4 discrete cosine transform, second-order Walsh-Hadamard transform on
//! luma DC coefficients, dequantization-matched reconstruction, and boolean
//! arithmetic coding with the standard probability tables.

const DC_QLOOKUP: [i32; 128] = [
    4, 5, 6, 7, 8, 9, 10, 10, 11, 12, 13, 14, 15, 16, 17, 17, 18, 19, 20, 20, 21, 21, 22, 22, 23,
    23, 24, 25, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 37, 38, 39, 40, 41, 42, 43, 44,
    45, 46, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67,
    68, 69, 70, 71, 72, 73, 74, 75, 76, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 91,
    93, 95, 96, 98, 100, 101, 102, 104, 106, 108, 110, 112, 114, 116, 118, 122, 124, 126, 128, 130,
    132, 134, 136, 138, 140, 143, 145, 148, 151, 154, 157,
];

const AC_QLOOKUP: [i32; 128] = [
    4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
    29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52,
    53, 54, 55, 56, 57, 58, 60, 62, 64, 66, 68, 70, 72, 74, 76, 78, 80, 82, 84, 86, 88, 90, 92, 94,
    96, 98, 100, 102, 104, 106, 108, 110, 112, 114, 116, 119, 122, 125, 128, 131, 134, 137, 140,
    143, 146, 149, 152, 155, 158, 161, 164, 167, 170, 173, 177, 181, 185, 189, 193, 197, 201, 205,
    209, 213, 217, 221, 225, 229, 234, 239, 245, 249, 254, 259, 264, 269, 274, 279, 284,
];

const ZIGZAG: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

const COEFF_BANDS: [usize; 16] = [0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7];

const P_CAT1: &[u8] = &[159];
const P_CAT2: &[u8] = &[165, 145];
const P_CAT3: &[u8] = &[173, 148, 140];
const P_CAT4: &[u8] = &[176, 155, 140, 135];
const P_CAT5: &[u8] = &[180, 157, 141, 134, 130];
const P_CAT6: &[u8] = &[254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129];

const COEFF_UPDATE_PROBS: [[[[u8; 11]; 3]; 8]; 4] = [
    [
        [
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [176, 246, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [223, 241, 252, 255, 255, 255, 255, 255, 255, 255, 255],
            [249, 253, 253, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 244, 252, 255, 255, 255, 255, 255, 255, 255, 255],
            [234, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [253, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 246, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [239, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 248, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [251, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [251, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 254, 253, 255, 254, 255, 255, 255, 255, 255, 255],
            [250, 255, 254, 255, 254, 255, 255, 255, 255, 255, 255],
            [254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
    ],
    [
        [
            [217, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [225, 252, 241, 253, 255, 255, 254, 255, 255, 255, 255],
            [234, 250, 241, 250, 253, 255, 253, 254, 255, 255, 255],
        ],
        [
            [255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [223, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [238, 253, 254, 254, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 248, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [249, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 253, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [247, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [252, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [253, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 254, 253, 255, 255, 255, 255, 255, 255, 255, 255],
            [250, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
    ],
    [
        [
            [186, 251, 250, 255, 255, 255, 255, 255, 255, 255, 255],
            [234, 251, 244, 254, 255, 255, 255, 255, 255, 255, 255],
            [251, 251, 243, 253, 254, 255, 254, 255, 255, 255, 255],
        ],
        [
            [255, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [236, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [251, 253, 253, 254, 254, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
    ],
    [
        [
            [248, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [250, 254, 252, 254, 255, 255, 255, 255, 255, 255, 255],
            [248, 254, 249, 253, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 253, 253, 255, 255, 255, 255, 255, 255, 255, 255],
            [246, 253, 253, 255, 255, 255, 255, 255, 255, 255, 255],
            [252, 254, 251, 254, 254, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 254, 252, 255, 255, 255, 255, 255, 255, 255, 255],
            [248, 254, 253, 255, 255, 255, 255, 255, 255, 255, 255],
            [253, 255, 254, 254, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 251, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [245, 251, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [253, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 251, 253, 255, 255, 255, 255, 255, 255, 255, 255],
            [252, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 252, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [249, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 255, 253, 255, 255, 255, 255, 255, 255, 255, 255],
            [250, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
    ],
];

const DEFAULT_COEFF_PROBS: [[[[u8; 11]; 3]; 8]; 4] = [
    [
        [
            [128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128],
            [128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128],
            [128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128],
        ],
        [
            [253, 136, 254, 255, 228, 219, 128, 128, 128, 128, 128],
            [189, 129, 242, 255, 227, 213, 255, 219, 128, 128, 128],
            [106, 126, 227, 252, 214, 209, 255, 255, 128, 128, 128],
        ],
        [
            [1, 98, 248, 255, 236, 226, 255, 255, 128, 128, 128],
            [181, 133, 238, 254, 221, 234, 255, 154, 128, 128, 128],
            [78, 134, 202, 247, 198, 180, 255, 219, 128, 128, 128],
        ],
        [
            [1, 185, 249, 255, 243, 255, 128, 128, 128, 128, 128],
            [184, 150, 247, 255, 236, 224, 128, 128, 128, 128, 128],
            [77, 110, 216, 255, 236, 230, 128, 128, 128, 128, 128],
        ],
        [
            [1, 101, 251, 255, 241, 255, 128, 128, 128, 128, 128],
            [170, 139, 241, 252, 236, 209, 255, 255, 128, 128, 128],
            [37, 116, 196, 243, 228, 255, 255, 255, 128, 128, 128],
        ],
        [
            [1, 204, 254, 255, 245, 255, 128, 128, 128, 128, 128],
            [207, 160, 250, 255, 238, 128, 128, 128, 128, 128, 128],
            [102, 103, 231, 255, 211, 171, 128, 128, 128, 128, 128],
        ],
        [
            [1, 152, 252, 255, 240, 255, 128, 128, 128, 128, 128],
            [177, 135, 243, 255, 234, 225, 128, 128, 128, 128, 128],
            [80, 129, 211, 255, 194, 224, 128, 128, 128, 128, 128],
        ],
        [
            [1, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128],
            [246, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128],
            [255, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128],
        ],
    ],
    [
        [
            [198, 35, 237, 223, 193, 187, 162, 160, 145, 155, 62],
            [131, 45, 198, 221, 172, 176, 220, 157, 252, 221, 1],
            [68, 47, 146, 208, 149, 167, 221, 162, 255, 223, 128],
        ],
        [
            [1, 149, 241, 255, 221, 224, 255, 255, 128, 128, 128],
            [184, 141, 234, 253, 222, 220, 255, 199, 128, 128, 128],
            [81, 99, 181, 242, 176, 190, 249, 202, 255, 255, 128],
        ],
        [
            [1, 129, 232, 253, 214, 197, 242, 196, 255, 255, 128],
            [99, 121, 210, 250, 201, 198, 255, 202, 128, 128, 128],
            [23, 91, 163, 242, 170, 187, 247, 210, 255, 255, 128],
        ],
        [
            [1, 200, 246, 255, 234, 255, 128, 128, 128, 128, 128],
            [109, 178, 241, 255, 231, 245, 255, 255, 128, 128, 128],
            [44, 130, 201, 253, 205, 192, 255, 255, 128, 128, 128],
        ],
        [
            [1, 132, 239, 251, 219, 209, 255, 165, 128, 128, 128],
            [94, 136, 225, 251, 218, 190, 255, 255, 128, 128, 128],
            [22, 100, 174, 245, 186, 161, 255, 199, 128, 128, 128],
        ],
        [
            [1, 182, 249, 255, 232, 235, 128, 128, 128, 128, 128],
            [124, 143, 241, 255, 227, 234, 128, 128, 128, 128, 128],
            [35, 77, 181, 251, 193, 211, 255, 205, 128, 128, 128],
        ],
        [
            [1, 157, 247, 255, 236, 231, 255, 255, 128, 128, 128],
            [121, 141, 235, 255, 225, 227, 255, 255, 128, 128, 128],
            [45, 99, 188, 251, 195, 217, 255, 224, 128, 128, 128],
        ],
        [
            [1, 1, 251, 255, 213, 255, 128, 128, 128, 128, 128],
            [203, 1, 248, 255, 255, 128, 128, 128, 128, 128, 128],
            [137, 1, 177, 255, 224, 255, 128, 128, 128, 128, 128],
        ],
    ],
    [
        [
            [253, 9, 248, 251, 207, 208, 255, 192, 128, 128, 128],
            [175, 13, 224, 243, 193, 185, 249, 198, 255, 255, 128],
            [73, 17, 171, 221, 161, 179, 236, 167, 255, 234, 128],
        ],
        [
            [1, 95, 247, 253, 212, 183, 255, 255, 128, 128, 128],
            [239, 90, 244, 250, 211, 209, 255, 255, 128, 128, 128],
            [155, 77, 195, 248, 188, 195, 255, 255, 128, 128, 128],
        ],
        [
            [1, 24, 239, 251, 218, 219, 255, 205, 128, 128, 128],
            [201, 51, 219, 255, 196, 186, 128, 128, 128, 128, 128],
            [69, 46, 190, 239, 201, 218, 255, 228, 128, 128, 128],
        ],
        [
            [1, 191, 251, 255, 255, 128, 128, 128, 128, 128, 128],
            [223, 165, 249, 255, 213, 255, 128, 128, 128, 128, 128],
            [141, 124, 248, 255, 255, 128, 128, 128, 128, 128, 128],
        ],
        [
            [1, 16, 248, 255, 255, 128, 128, 128, 128, 128, 128],
            [190, 36, 230, 255, 236, 255, 128, 128, 128, 128, 128],
            [149, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128],
        ],
        [
            [1, 226, 255, 128, 128, 128, 128, 128, 128, 128, 128],
            [247, 192, 255, 128, 128, 128, 128, 128, 128, 128, 128],
            [240, 128, 255, 128, 128, 128, 128, 128, 128, 128, 128],
        ],
        [
            [1, 134, 252, 255, 255, 128, 128, 128, 128, 128, 128],
            [213, 62, 250, 255, 255, 128, 128, 128, 128, 128, 128],
            [55, 93, 255, 128, 128, 128, 128, 128, 128, 128, 128],
        ],
        [
            [128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128],
            [128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128],
            [128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128],
        ],
    ],
    [
        [
            [202, 24, 213, 235, 186, 191, 220, 160, 240, 175, 255],
            [126, 38, 182, 232, 169, 184, 228, 174, 255, 187, 128],
            [61, 46, 138, 219, 151, 178, 240, 170, 255, 216, 128],
        ],
        [
            [1, 112, 230, 250, 199, 191, 247, 159, 255, 255, 128],
            [166, 109, 228, 252, 211, 215, 255, 174, 128, 128, 128],
            [39, 77, 162, 232, 172, 180, 245, 178, 255, 255, 128],
        ],
        [
            [1, 52, 220, 246, 198, 199, 249, 220, 255, 255, 128],
            [124, 74, 191, 243, 183, 193, 250, 221, 255, 255, 128],
            [24, 71, 130, 219, 154, 170, 243, 182, 255, 255, 128],
        ],
        [
            [1, 182, 225, 249, 219, 240, 255, 224, 128, 128, 128],
            [149, 150, 226, 252, 216, 205, 255, 171, 128, 128, 128],
            [28, 108, 170, 242, 183, 194, 254, 223, 255, 255, 128],
        ],
        [
            [1, 81, 230, 252, 204, 203, 255, 192, 128, 128, 128],
            [123, 102, 209, 247, 188, 196, 255, 233, 128, 128, 128],
            [20, 95, 153, 243, 164, 173, 255, 203, 128, 128, 128],
        ],
        [
            [1, 222, 248, 255, 216, 213, 128, 128, 128, 128, 128],
            [168, 175, 246, 252, 235, 205, 255, 255, 128, 128, 128],
            [47, 116, 215, 255, 211, 212, 255, 255, 128, 128, 128],
        ],
        [
            [1, 121, 236, 253, 212, 214, 255, 255, 128, 128, 128],
            [141, 84, 213, 252, 201, 202, 255, 219, 128, 128, 128],
            [42, 80, 160, 240, 162, 185, 255, 205, 128, 128, 128],
        ],
        [
            [1, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128],
            [244, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128],
            [238, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128],
        ],
    ],
];

/// Binary arithmetic coder matching the VP8 boolean entropy specification.
struct BoolEncoder {
    out: Vec<u8>,
    range: u32,
    bottom: u32,
    bit_count: i32,
}

impl BoolEncoder {
    fn new() -> Self {
        Self {
            out: Vec::with_capacity(4096),
            range: 255,
            bottom: 0,
            bit_count: 24,
        }
    }

    fn write_bool(&mut self, prob: u8, bit: bool) {
        let split = 1 + (((self.range - 1) * u32::from(prob)) >> 8);
        if bit {
            self.bottom += split;
            self.range -= split;
        } else {
            self.range = split;
        }
        while self.range < 128 {
            self.range <<= 1;
            if (self.bottom & (1u32 << 31)) != 0 {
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
                self.bottom &= (1u32 << 24) - 1;
                self.bit_count = 8;
            }
        }
    }

    fn write_flag(&mut self, bit: bool) {
        self.write_bool(128, bit);
    }

    fn write_literal(&mut self, value: u32, bits: u32) {
        for shift in (0..bits).rev() {
            self.write_flag(((value >> shift) & 1) != 0);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        for _ in 0..32 {
            self.write_flag(false);
        }
        self.out
    }
}

#[derive(Clone, Copy)]
enum IntraMode {
    Dc,
    V,
    H,
    Tm,
}

const INTRA_MODES: [IntraMode; 4] = [IntraMode::Dc, IntraMode::V, IntraMode::H, IntraMode::Tm];

fn encode_kf_y_mode(enc: &mut BoolEncoder, mode: IntraMode) {
    // Keyframe luma mode tree: B_PRED(0), then DC(100), V(101), H(110), TM(111).
    enc.write_bool(145, true);
    match mode {
        IntraMode::Dc => {
            enc.write_bool(156, false);
            enc.write_bool(163, false);
        }
        IntraMode::V => {
            enc.write_bool(156, false);
            enc.write_bool(163, true);
        }
        IntraMode::H => {
            enc.write_bool(156, true);
            enc.write_bool(128, false);
        }
        IntraMode::Tm => {
            enc.write_bool(156, true);
            enc.write_bool(128, true);
        }
    }
}

fn encode_kf_uv_mode(enc: &mut BoolEncoder, mode: IntraMode) {
    // Keyframe chroma mode tree: DC(0), V(10), H(110), TM(111).
    match mode {
        IntraMode::Dc => enc.write_bool(142, false),
        IntraMode::V => {
            enc.write_bool(142, true);
            enc.write_bool(114, false);
        }
        IntraMode::H => {
            enc.write_bool(142, true);
            enc.write_bool(114, true);
            enc.write_bool(183, false);
        }
        IntraMode::Tm => {
            enc.write_bool(142, true);
            enc.write_bool(114, true);
            enc.write_bool(183, true);
        }
    }
}

/// Forward 4x4 DCT matching the VP8 inverse DCT scaling.
fn fdct4x4(input: &[i32; 16]) -> [i32; 16] {
    const C1: f64 = 1.306_562_964_876_376_6; // sqrt(2) * cos(pi / 8)
    const C3: f64 = 0.541_196_100_146_197; // sqrt(2) * sin(pi / 8)
    let mut tmp = [0.0f64; 16];
    // Transform rows.
    for r in 0..4 {
        let base = r * 4;
        let x0 = f64::from(input[base]);
        let x1 = f64::from(input[base + 1]);
        let x2 = f64::from(input[base + 2]);
        let x3 = f64::from(input[base + 3]);
        tmp[base] = x0 + x1 + x2 + x3;
        tmp[base + 1] = C1 * (x0 - x3) + C3 * (x1 - x2);
        tmp[base + 2] = x0 - x1 - x2 + x3;
        tmp[base + 3] = C3 * (x0 - x3) - C1 * (x1 - x2);
    }
    // Transform columns and divide by 2 to match inverse DCT scaling.
    let mut out = [0i32; 16];
    for c in 0..4 {
        let x0 = tmp[c];
        let x1 = tmp[4 + c];
        let x2 = tmp[8 + c];
        let x3 = tmp[12 + c];
        out[c] = ((x0 + x1 + x2 + x3) * 0.5).round() as i32;
        out[4 + c] = ((C1 * (x0 - x3) + C3 * (x1 - x2)) * 0.5).round() as i32;
        out[8 + c] = ((x0 - x1 - x2 + x3) * 0.5).round() as i32;
        out[12 + c] = ((C3 * (x0 - x3) - C1 * (x1 - x2)) * 0.5).round() as i32;
    }
    out
}

/// Exact integer inverse 4x4 DCT matching the VP8 decoder specification.
fn idct4x4(input: &[i32; 16]) -> [i32; 16] {
    const COSPI8SQRT2MINUS1: i32 = 20091;
    const SINPI8SQRT2: i32 = 35468;
    let mut tmp = [0i32; 16];
    for i in 0..4 {
        let i0 = input[i];
        let i4 = input[4 + i];
        let i8 = input[8 + i];
        let i12 = input[12 + i];
        let a1 = i0 + i8;
        let b1 = i0 - i8;
        let t1 = (i4 * SINPI8SQRT2) >> 16;
        let t2 = i12 + ((i12 * COSPI8SQRT2MINUS1) >> 16);
        let c1 = t1 - t2;
        let t1 = i4 + ((i4 * COSPI8SQRT2MINUS1) >> 16);
        let t2 = (i12 * SINPI8SQRT2) >> 16;
        let d1 = t1 + t2;
        tmp[i] = a1 + d1;
        tmp[12 + i] = a1 - d1;
        tmp[4 + i] = b1 + c1;
        tmp[8 + i] = b1 - c1;
    }
    let mut out = [0i32; 16];
    for i in 0..4 {
        let base = i * 4;
        let i0 = tmp[base];
        let i1 = tmp[base + 1];
        let i2 = tmp[base + 2];
        let i3 = tmp[base + 3];
        let a1 = i0 + i2;
        let b1 = i0 - i2;
        let t1 = (i1 * SINPI8SQRT2) >> 16;
        let t2 = i3 + ((i3 * COSPI8SQRT2MINUS1) >> 16);
        let c1 = t1 - t2;
        let t1 = i1 + ((i1 * COSPI8SQRT2MINUS1) >> 16);
        let t2 = (i3 * SINPI8SQRT2) >> 16;
        let d1 = t1 + t2;
        out[base] = (a1 + d1 + 4) >> 3;
        out[base + 3] = (a1 - d1 + 4) >> 3;
        out[base + 1] = (b1 + c1 + 4) >> 3;
        out[base + 2] = (b1 - c1 + 4) >> 3;
    }
    out
}

/// Forward 4x4 Walsh-Hadamard transform matching the VP8 Y2 inverse WHT scaling.
fn fwht4x4(input: &[i32; 16]) -> [i32; 16] {
    let mut tmp = [0i32; 16];
    for r in 0..4 {
        let b = r * 4;
        let a1 = input[b] + input[b + 3];
        let b1 = input[b + 1] + input[b + 2];
        let c1 = input[b + 1] - input[b + 2];
        let d1 = input[b] - input[b + 3];
        tmp[b] = a1 + b1;
        tmp[b + 1] = c1 + d1;
        tmp[b + 2] = a1 - b1;
        tmp[b + 3] = d1 - c1;
    }
    let mut out = [0i32; 16];
    for c in 0..4 {
        let a1 = tmp[c] + tmp[12 + c];
        let b1 = tmp[4 + c] + tmp[8 + c];
        let c1 = tmp[4 + c] - tmp[8 + c];
        let d1 = tmp[c] - tmp[12 + c];
        let round_div2 = |v: i32| if v >= 0 { (v + 1) / 2 } else { (v - 1) / 2 };
        out[c] = round_div2(a1 + b1);
        out[4 + c] = round_div2(c1 + d1);
        out[8 + c] = round_div2(a1 - b1);
        out[12 + c] = round_div2(d1 - c1);
    }
    out
}

/// Exact integer inverse 4x4 Walsh-Hadamard transform matching VP8 Y2 reconstruction.
fn iwht4x4(input: &[i32; 16]) -> [i32; 16] {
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
        let b = i * 4;
        let a1 = tmp[b] + tmp[b + 3];
        let b1 = tmp[b + 1] + tmp[b + 2];
        let c1 = tmp[b + 1] - tmp[b + 2];
        let d1 = tmp[b] - tmp[b + 3];
        out[b] = (a1 + b1 + 3) >> 3;
        out[b + 1] = (c1 + d1 + 3) >> 3;
        out[b + 2] = (a1 - b1 + 3) >> 3;
        out[b + 3] = (d1 - c1 + 3) >> 3;
    }
    out
}

fn quantize_coeff(coeff: i32, step: i32) -> i32 {
    let step = step.max(1);
    let q = if coeff >= 0 {
        (coeff + step / 2) / step
    } else {
        -((-coeff + step / 2) / step)
    };
    q.clamp(-2047, 2047)
}

fn encode_extra_bits(enc: &mut BoolEncoder, value: u32, probs: &[u8]) {
    let bits = probs.len();
    for (idx, &prob) in probs.iter().enumerate() {
        let shift = bits - 1 - idx;
        enc.write_bool(prob, ((value >> shift) & 1) != 0);
    }
}

/// Encode one 4x4 quantized coefficient block into the DCT partition.
/// Returns `1` if the block carried any non-zero coefficient, else `0`.
fn encode_coeff_block(
    enc: &mut BoolEncoder,
    qcoeffs: &[i32; 16],
    plane_type: usize,
    first_coeff: usize,
    initial_ctx: usize,
) -> u8 {
    let mut last_nz = None;
    for pos in (first_coeff..16).rev() {
        if qcoeffs[ZIGZAG[pos]] != 0 {
            last_nz = Some(pos);
            break;
        }
    }
    let Some(last) = last_nz else {
        // Immediate end-of-block token ("0" at root of coefficient tree).
        let probs = &DEFAULT_COEFF_PROBS[plane_type][COEFF_BANDS[first_coeff]][initial_ctx];
        enc.write_bool(probs[0], false);
        return 0;
    };

    let mut ctx = initial_ctx;
    let mut prev_zero = false;
    for pos in first_coeff..=last {
        let val = qcoeffs[ZIGZAG[pos]];
        let probs = &DEFAULT_COEFF_PROBS[plane_type][COEFF_BANDS[pos]][ctx];
        if !prev_zero {
            // Not end-of-block.
            enc.write_bool(probs[0], true);
        }
        if val == 0 {
            enc.write_bool(probs[1], false);
            ctx = 0;
            prev_zero = true;
            continue;
        }
        // Non-zero token.
        enc.write_bool(probs[1], true);
        let mag = val.unsigned_abs();
        if mag == 1 {
            enc.write_bool(probs[2], false);
            ctx = 1;
        } else {
            enc.write_bool(probs[2], true);
            if mag <= 4 {
                enc.write_bool(probs[3], false);
                if mag == 2 {
                    enc.write_bool(probs[4], false);
                } else {
                    enc.write_bool(probs[4], true);
                    enc.write_bool(probs[5], mag == 4);
                }
            } else {
                enc.write_bool(probs[3], true);
                if mag <= 10 {
                    enc.write_bool(probs[6], false);
                    if mag <= 6 {
                        enc.write_bool(probs[7], false);
                        encode_extra_bits(enc, mag - 5, P_CAT1);
                    } else {
                        enc.write_bool(probs[7], true);
                        encode_extra_bits(enc, mag - 7, P_CAT2);
                    }
                } else {
                    enc.write_bool(probs[6], true);
                    if mag <= 34 {
                        enc.write_bool(probs[8], false);
                        if mag <= 18 {
                            enc.write_bool(probs[9], false);
                            encode_extra_bits(enc, mag - 11, P_CAT3);
                        } else {
                            enc.write_bool(probs[9], true);
                            encode_extra_bits(enc, mag - 19, P_CAT4);
                        }
                    } else {
                        enc.write_bool(probs[8], true);
                        if mag <= 66 {
                            enc.write_bool(probs[10], false);
                            encode_extra_bits(enc, mag - 35, P_CAT5);
                        } else {
                            enc.write_bool(probs[10], true);
                            encode_extra_bits(enc, mag - 67, P_CAT6);
                        }
                    }
                }
            }
            ctx = 2;
        }
        enc.write_flag(val < 0);
        prev_zero = false;
    }

    if last < 15 {
        let probs = &DEFAULT_COEFF_PROBS[plane_type][COEFF_BANDS[last + 1]][ctx];
        enc.write_bool(probs[0], false);
    }
    1
}

/// Fill an `N x N` intra prediction block from reconstructed above/left borders.
fn predict_intra<const N: usize>(
    mode: IntraMode,
    has_above: bool,
    has_left: bool,
    above: &[u8; N],
    left: &[u8; N],
    above_left: u8,
) -> [[u8; N]; N] {
    let mut pred = [[128u8; N]; N];
    match mode {
        IntraMode::Dc => {
            let dc = if !has_above && !has_left {
                128u8
            } else if !has_above {
                let sum: u32 = left.iter().map(|&v| u32::from(v)).sum();
                ((sum + (N as u32 / 2)) / N as u32) as u8
            } else if !has_left {
                let sum: u32 = above.iter().map(|&v| u32::from(v)).sum();
                ((sum + (N as u32 / 2)) / N as u32) as u8
            } else {
                let sum: u32 = above.iter().chain(left.iter()).map(|&v| u32::from(v)).sum();
                ((sum + N as u32) / (2 * N as u32)) as u8
            };
            for row in &mut pred {
                row.fill(dc);
            }
        }
        IntraMode::V => {
            for row in &mut pred {
                *row = *above;
            }
        }
        IntraMode::H => {
            for r in 0..N {
                pred[r].fill(left[r]);
            }
        }
        IntraMode::Tm => {
            let p = i32::from(above_left);
            for r in 0..N {
                let l = i32::from(left[r]);
                for c in 0..N {
                    pred[r][c] = (l + i32::from(above[c]) - p).clamp(0, 255) as u8;
                }
            }
        }
    }
    pred
}

fn sad_block<const N: usize>(src: &[[u8; N]; N], pred: &[[u8; N]; N]) -> u32 {
    let mut total = 0u32;
    for r in 0..N {
        for c in 0..N {
            total += u32::from(src[r][c].abs_diff(pred[r][c]));
        }
    }
    total
}

/// Pure-Rust VP8 picture encoder with in-loop deblocking filter signaling and
/// full VBR/CBR/CQP/CRF/2-pass rate control.
pub struct Vp8Encoder {
    width: usize,
    height: usize,
    q_index: u8,
    last_qp: u8,
    rate_ctrl: crate::media_pipeline::h264::RateController,
    last_frame: Option<Vec<u8>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Vp8ResidualMode {
    Full,
    DcOnly,
    Zero,
}

#[inline]
fn qp_to_vp8_q_index(qp: u8) -> u8 {
    ((u16::from(qp.min(51)) * 127 + 25) / 51).clamp(0, 127) as u8
}

#[inline]
fn vp8_q_index_to_qp(q_index: u8) -> u8 {
    ((u16::from(q_index.min(127)) * 51 + 63) / 127).clamp(0, 51) as u8
}

impl Vp8Encoder {
    pub fn new(width: usize, height: usize, qp_crf: u8, bitrate_kbps: u32) -> Self {
        let mode = if bitrate_kbps == 0 && qp_crf <= 51 {
            crate::media_pipeline::h264::RateControlMode::Cqp { qp: qp_crf }
        } else {
            crate::media_pipeline::h264::RateControlMode::Vbr
        };
        let mut enc = Self::with_rate_control(width, height, 25, bitrate_kbps.max(64), None, mode);
        if qp_crf > 0 && qp_crf <= 51 {
            enc.q_index = ((u16::from(qp_crf) * 127) / 63).clamp(4, 110) as u8;
            enc.last_qp = qp_crf;
        }
        enc
    }

    /// Construct a VP8 encoder with explicit VBR/CBR/CQP/CRF rate control and
    /// optional `max_bitrate_kbps` ceiling.
    pub fn with_rate_control(
        width: usize,
        height: usize,
        fps: u32,
        target_bitrate_kbps: u32,
        max_bitrate_kbps: Option<u32>,
        mode: crate::media_pipeline::h264::RateControlMode,
    ) -> Self {
        let rate_ctrl = crate::media_pipeline::h264::RateController::with_mode(
            target_bitrate_kbps.max(1),
            max_bitrate_kbps,
            fps.max(1),
            mode,
            0,
            51,
        );
        let init_qp = rate_ctrl.select_qp(false);
        Self {
            width,
            height,
            q_index: qp_to_vp8_q_index(init_qp),
            last_qp: init_qp,
            rate_ctrl,
            last_frame: None,
        }
    }

    /// Configure exact rational frame rate (`fps_num / fps_den`) for strict
    /// 1-second sliding peak-bitrate windows.
    pub fn set_frame_rate(&mut self, fps_num: u32, fps_den: u32) {
        self.rate_ctrl.set_frame_rate(fps_num, fps_den);
    }

    /// Supply a per-frame QP override (`0..=51`) for two-pass VBR allocation.
    pub fn set_next_qp_override(&mut self, qp: Option<u8>) {
        self.rate_ctrl.set_next_qp_override(qp);
    }

    /// Quantizer (`0..=51`) used on the most recently encoded picture.
    pub fn last_qp(&self) -> u8 {
        self.last_qp
    }

    pub fn last_frame(&self) -> Option<&[u8]> {
        self.last_frame.as_deref()
    }

    /// Encode one YUV420p picture into a standalone VP8 keyframe packet,
    /// honoring the configured rate-control mode and peak bitrate ceiling.
    pub fn encode_keyframe(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> Vec<u8> {
        match self.encode_keyframe_inner(y, u, v, false) {
            Ok(pkt) => pkt,
            Err(_) => unreachable!("non-strict VP8 path returns smallest compliant frame"),
        }
    }

    /// Encode one YUV420p picture into a VP8 keyframe while strictly enforcing
    /// any configured `max_bitrate_kbps` 1-second sliding-window ceiling before
    /// returning. Retries via `q_index` bisection up to 127, then DC-only /
    /// zero-coefficient RFC 6386 tokens, and returns an explicit error if the
    /// requested ceiling is physically impossible.
    pub fn encode_keyframe_checked(
        &mut self,
        y: &[u8],
        u: &[u8],
        v: &[u8],
    ) -> Result<Vec<u8>, String> {
        self.encode_keyframe_inner(y, u, v, true)
    }

    fn encode_keyframe_inner(
        &mut self,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        refuse_impossible_ceiling: bool,
    ) -> Result<Vec<u8>, String> {
        let initial_qp = self.rate_ctrl.select_qp(false);
        let mut q_idx = qp_to_vp8_q_index(initial_qp);
        let mut frame = self.encode_keyframe_with_q_mode(y, u, v, q_idx, Vp8ResidualMode::Full);
        if let Some(frame_cap) = self.rate_ctrl.strict_frame_bit_ceiling(true, true) {
            let hard_rem = self
                .rate_ctrl
                .strict_remaining_window_bits()
                .unwrap_or(frame_cap);
            let max_kbps = self.rate_ctrl.strict_max_bitrate_kbps().unwrap_or(0);
            let mut bits = (frame.len() as u64) * 8;
            if bits > frame_cap {
                let mut best: Option<(u8, Vec<u8>)> = None;
                if q_idx < 127 {
                    let mut lo = q_idx.saturating_add(1).min(127);
                    let mut hi = 127u8;
                    while lo <= hi {
                        let mid = lo + (hi - lo) / 2;
                        let cand =
                            self.encode_keyframe_with_q_mode(y, u, v, mid, Vp8ResidualMode::Full);
                        let cbits = (cand.len() as u64) * 8;
                        if cbits <= frame_cap {
                            best = Some((mid, cand));
                            if mid == lo {
                                break;
                            }
                            hi = mid - 1;
                        } else {
                            if mid == 127 {
                                break;
                            }
                            lo = mid + 1;
                        }
                    }
                }
                if let Some((bq, bframe)) = best {
                    q_idx = bq;
                    frame = bframe;
                    bits = (frame.len() as u64) * 8;
                } else {
                    q_idx = 127;
                    let dc =
                        self.encode_keyframe_with_q_mode(y, u, v, 127, Vp8ResidualMode::DcOnly);
                    let dc_bits = (dc.len() as u64) * 8;
                    if dc_bits <= frame_cap {
                        frame = dc;
                        bits = dc_bits;
                    } else {
                        let zero =
                            self.encode_keyframe_with_q_mode(y, u, v, 127, Vp8ResidualMode::Zero);
                        let z_bits = (zero.len() as u64) * 8;
                        frame = zero;
                        bits = z_bits;
                    }
                }
            }
            if refuse_impossible_ceiling && bits > hard_rem {
                return Err(format!(
                    "Requested max_bitrate_kbps ({max_kbps} kbps) cannot be satisfied for {}x{} VP8: minimum spec-compliant frame size ({bits} bits) exceeds strict 1-second ceiling ({hard_rem} bits remaining)",
                    self.width, self.height
                ));
            }
        }
        self.q_index = q_idx;
        self.last_qp = vp8_q_index_to_qp(q_idx);
        self.rate_ctrl.update_after_frame((frame.len() as u64) * 8);
        self.last_frame = Some(frame.clone());
        Ok(frame)
    }

    fn encode_keyframe_with_q_mode(
        &self,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        q_index: u8,
        res_mode: Vp8ResidualMode,
    ) -> Vec<u8> {
        let w = self.width;
        let h = self.height;
        let cw = w / 2;
        let ch = h / 2;
        let mb_cols = w.div_ceil(16);
        let mb_rows = h.div_ceil(16);
        let coded_w = mb_cols * 16;
        let coded_h = mb_rows * 16;
        let coded_cw = mb_cols * 8;
        let coded_ch = mb_rows * 8;

        // Edge-pad source planes to whole macroblocks.
        let mut src_y = vec![0u8; coded_w * coded_h];
        for py in 0..coded_h {
            let sy = py.min(h - 1);
            for px in 0..coded_w {
                let sx = px.min(w - 1);
                src_y[py * coded_w + px] = y[sy * w + sx];
            }
        }
        let mut src_u = vec![128u8; coded_cw * coded_ch];
        let mut src_v = vec![128u8; coded_cw * coded_ch];
        for py in 0..coded_ch {
            let sy = py.min(ch - 1);
            for px in 0..coded_cw {
                let sx = px.min(cw - 1);
                src_u[py * coded_cw + px] = u[sy * cw + sx];
                src_v[py * coded_cw + px] = v[sy * cw + sx];
            }
        }

        // Reconstructed frame planes (matched to decoder output for intra borders).
        let mut rec_y = vec![128u8; coded_w * coded_h];
        let mut rec_u = vec![128u8; coded_cw * coded_ch];
        let mut rec_v = vec![128u8; coded_cw * coded_ch];

        let q = usize::from(q_index.min(127));
        let y1_ac_q = AC_QLOOKUP[q];
        let y2_dc_q = DC_QLOOKUP[q] * 2;
        let y2_ac_q = (AC_QLOOKUP[q] * 155 / 100).max(8);
        let uv_dc_q = DC_QLOOKUP[q].min(132);
        let uv_ac_q = AC_QLOOKUP[q];

        // Partition 0: frame header + macroblock prediction modes.
        let loop_filter_level = (u32::from(q_index) / 3).clamp(4, 48);
        let sharpness_level = if q_index <= 24 { 1 } else { 0 };
        let mut p0 = BoolEncoder::new();
        p0.write_flag(false); // color_space = 0
        p0.write_flag(false); // clamping_type = 0
        p0.write_flag(false); // segmentation_enabled = 0
        p0.write_flag(false); // filter_type = 0 (normal)
        p0.write_literal(loop_filter_level, 6); // RFC 6386 in-loop deblocking strength
        p0.write_literal(sharpness_level, 3); // sharpness_level
        p0.write_flag(false); // mode_ref_lf_delta_enabled = 0
        p0.write_literal(0, 2); // log2_nbr_of_dct_partitions = 0 (1 DCT partition)
        p0.write_literal(u32::from(q_index.min(127)), 7); // y_ac_qi
        p0.write_flag(false); // y_dc_delta_q_present = 0
        p0.write_flag(false); // y2_dc_delta_q_present = 0
        p0.write_flag(false); // y2_ac_delta_q_present = 0
        p0.write_flag(false); // uv_dc_delta_q_present = 0
        p0.write_flag(false); // uv_ac_delta_q_present = 0
        p0.write_flag(false); // refresh_entropy_probs = 0
        for plane in &COEFF_UPDATE_PROBS {
            for band in plane {
                for ctx in band {
                    for &prob in ctx {
                        p0.write_bool(prob, false);
                    }
                }
            }
        }
        p0.write_flag(false); // mb_no_skip_coeff = 0

        // Partition 1: DCT / WHT token stream.
        let mut p1 = BoolEncoder::new();
        let mut above_y2 = vec![0u8; mb_cols];
        let mut above_y = vec![0u8; mb_cols * 4];
        let mut above_u = vec![0u8; mb_cols * 2];
        let mut above_v = vec![0u8; mb_cols * 2];

        for mb_y in 0..mb_rows {
            let mut left_y2 = 0u8;
            let mut left_y = [0u8; 4];
            let mut left_u = [0u8; 2];
            let mut left_v = [0u8; 2];

            for mb_x in 0..mb_cols {
                let y0 = mb_y * 16;
                let x0 = mb_x * 16;
                let has_above = mb_y > 0;
                let has_left = mb_x > 0;

                // Gather source 16x16 luma block and reconstructed borders.
                let mut block_y = [[0u8; 16]; 16];
                for r in 0..16 {
                    block_y[r].copy_from_slice(
                        &src_y[(y0 + r) * coded_w + x0..(y0 + r) * coded_w + x0 + 16],
                    );
                }
                let mut above_row_y = [127u8; 16];
                if has_above {
                    above_row_y.copy_from_slice(
                        &rec_y[(y0 - 1) * coded_w + x0..(y0 - 1) * coded_w + x0 + 16],
                    );
                }
                let mut left_col_y = [129u8; 16];
                if has_left {
                    for r in 0..16 {
                        left_col_y[r] = rec_y[(y0 + r) * coded_w + (x0 - 1)];
                    }
                }
                let above_left_y = if !has_above {
                    127
                } else if !has_left {
                    129
                } else {
                    rec_y[(y0 - 1) * coded_w + (x0 - 1)]
                };

                // Choose best 16x16 luma intra mode by SAD.
                let mut best_y_mode = IntraMode::Dc;
                let mut best_y_pred = predict_intra(
                    IntraMode::Dc,
                    has_above,
                    has_left,
                    &above_row_y,
                    &left_col_y,
                    above_left_y,
                );
                let mut best_y_sad = sad_block(&block_y, &best_y_pred);
                for &mode in &INTRA_MODES[1..] {
                    let cand = predict_intra(
                        mode,
                        has_above,
                        has_left,
                        &above_row_y,
                        &left_col_y,
                        above_left_y,
                    );
                    let score = sad_block(&block_y, &cand);
                    if score < best_y_sad {
                        best_y_sad = score;
                        best_y_mode = mode;
                        best_y_pred = cand;
                    }
                }

                // Gather source 8x8 chroma blocks and reconstructed borders.
                let cy0 = mb_y * 8;
                let cx0 = mb_x * 8;
                let mut block_u = [[0u8; 8]; 8];
                let mut block_v = [[0u8; 8]; 8];
                for r in 0..8 {
                    block_u[r].copy_from_slice(
                        &src_u[(cy0 + r) * coded_cw + cx0..(cy0 + r) * coded_cw + cx0 + 8],
                    );
                    block_v[r].copy_from_slice(
                        &src_v[(cy0 + r) * coded_cw + cx0..(cy0 + r) * coded_cw + cx0 + 8],
                    );
                }
                let mut above_row_u = [127u8; 8];
                let mut above_row_v = [127u8; 8];
                if has_above {
                    above_row_u.copy_from_slice(
                        &rec_u[(cy0 - 1) * coded_cw + cx0..(cy0 - 1) * coded_cw + cx0 + 8],
                    );
                    above_row_v.copy_from_slice(
                        &rec_v[(cy0 - 1) * coded_cw + cx0..(cy0 - 1) * coded_cw + cx0 + 8],
                    );
                }
                let mut left_col_u = [129u8; 8];
                let mut left_col_v = [129u8; 8];
                if has_left {
                    for r in 0..8 {
                        left_col_u[r] = rec_u[(cy0 + r) * coded_cw + (cx0 - 1)];
                        left_col_v[r] = rec_v[(cy0 + r) * coded_cw + (cx0 - 1)];
                    }
                }
                let (above_left_u, above_left_v) = if !has_above {
                    (127, 127)
                } else if !has_left {
                    (129, 129)
                } else {
                    (
                        rec_u[(cy0 - 1) * coded_cw + (cx0 - 1)],
                        rec_v[(cy0 - 1) * coded_cw + (cx0 - 1)],
                    )
                };

                // Choose best shared 8x8 chroma intra mode by combined U+V SAD.
                let mut best_uv_mode = IntraMode::Dc;
                let mut best_u_pred = predict_intra(
                    IntraMode::Dc,
                    has_above,
                    has_left,
                    &above_row_u,
                    &left_col_u,
                    above_left_u,
                );
                let mut best_v_pred = predict_intra(
                    IntraMode::Dc,
                    has_above,
                    has_left,
                    &above_row_v,
                    &left_col_v,
                    above_left_v,
                );
                let mut best_uv_sad =
                    sad_block(&block_u, &best_u_pred) + sad_block(&block_v, &best_v_pred);
                for &mode in &INTRA_MODES[1..] {
                    let cu = predict_intra(
                        mode,
                        has_above,
                        has_left,
                        &above_row_u,
                        &left_col_u,
                        above_left_u,
                    );
                    let cv = predict_intra(
                        mode,
                        has_above,
                        has_left,
                        &above_row_v,
                        &left_col_v,
                        above_left_v,
                    );
                    let score = sad_block(&block_u, &cu) + sad_block(&block_v, &cv);
                    if score < best_uv_sad {
                        best_uv_sad = score;
                        best_uv_mode = mode;
                        best_u_pred = cu;
                        best_v_pred = cv;
                    }
                }

                // Write macroblock modes into Partition 0.
                encode_kf_y_mode(&mut p0, best_y_mode);
                encode_kf_uv_mode(&mut p0, best_uv_mode);

                // Forward-transform the 16 luma 4x4 subblocks and extract their DC terms for Y2.
                let mut y_dct = [[0i32; 16]; 16];
                let mut y2_in = [0i32; 16];
                for by in 0..4 {
                    for bx in 0..4 {
                        let idx = by * 4 + bx;
                        let mut diff = [0i32; 16];
                        for r in 0..4 {
                            for c in 0..4 {
                                diff[r * 4 + c] = i32::from(block_y[by * 4 + r][bx * 4 + c])
                                    - i32::from(best_y_pred[by * 4 + r][bx * 4 + c]);
                            }
                        }
                        let coeffs = fdct4x4(&diff);
                        y2_in[idx] = coeffs[0];
                        y_dct[idx] = coeffs;
                    }
                }

                // Transform, quantize, encode, and reconstruct Y2 block.
                let y2_wht = fwht4x4(&y2_in);
                let mut y2_q = [0i32; 16];
                let mut y2_dq = [0i32; 16];
                if res_mode != Vp8ResidualMode::Zero {
                    y2_q[0] = quantize_coeff(y2_wht[0], y2_dc_q);
                    y2_dq[0] = y2_q[0] * y2_dc_q;
                    if res_mode == Vp8ResidualMode::Full {
                        for i in 1..16 {
                            y2_q[i] = quantize_coeff(y2_wht[i], y2_ac_q);
                            y2_dq[i] = y2_q[i] * y2_ac_q;
                        }
                    }
                }
                let y2_ctx = usize::from(above_y2[mb_x] + left_y2);
                let y2_nz = encode_coeff_block(&mut p1, &y2_q, 1, 0, y2_ctx);
                above_y2[mb_x] = y2_nz;
                left_y2 = y2_nz;
                let y2_rec_dc = iwht4x4(&y2_dq);

                // Quantize, encode, and reconstruct the 16 luma 4x4 subblocks (AC only, DC from Y2).
                for by in 0..4 {
                    for bx in 0..4 {
                        let idx = by * 4 + bx;
                        let mut y1_q = [0i32; 16];
                        let mut y1_dq = [0i32; 16];
                        y1_dq[0] = y2_rec_dc[idx];
                        if res_mode == Vp8ResidualMode::Full {
                            for i in 1..16 {
                                y1_q[i] = quantize_coeff(y_dct[idx][i], y1_ac_q);
                                y1_dq[i] = y1_q[i] * y1_ac_q;
                            }
                        }
                        let ctx = usize::from(above_y[mb_x * 4 + bx] + left_y[by]);
                        let nz = encode_coeff_block(&mut p1, &y1_q, 0, 1, ctx);
                        above_y[mb_x * 4 + bx] = nz;
                        left_y[by] = nz;

                        let residual = idct4x4(&y1_dq);
                        for r in 0..4 {
                            for c in 0..4 {
                                let recon = (i32::from(best_y_pred[by * 4 + r][bx * 4 + c])
                                    + residual[r * 4 + c])
                                    .clamp(0, 255)
                                    as u8;
                                rec_y[(y0 + by * 4 + r) * coded_w + (x0 + bx * 4 + c)] = recon;
                            }
                        }
                    }
                }

                // Quantize, encode, and reconstruct U and V 4x4 subblocks.
                for (block_c, pred_c, rec_c, above_c, left_c) in [
                    (
                        &block_u,
                        &best_u_pred,
                        &mut rec_u,
                        &mut above_u,
                        &mut left_u,
                    ),
                    (
                        &block_v,
                        &best_v_pred,
                        &mut rec_v,
                        &mut above_v,
                        &mut left_v,
                    ),
                ] {
                    for by in 0..2 {
                        for bx in 0..2 {
                            let mut diff = [0i32; 16];
                            for r in 0..4 {
                                for c in 0..4 {
                                    diff[r * 4 + c] = i32::from(block_c[by * 4 + r][bx * 4 + c])
                                        - i32::from(pred_c[by * 4 + r][bx * 4 + c]);
                                }
                            }
                            let coeffs = fdct4x4(&diff);
                            let mut cq = [0i32; 16];
                            let mut cdq = [0i32; 16];
                            if res_mode != Vp8ResidualMode::Zero {
                                cq[0] = quantize_coeff(coeffs[0], uv_dc_q);
                                cdq[0] = cq[0] * uv_dc_q;
                                if res_mode == Vp8ResidualMode::Full {
                                    for i in 1..16 {
                                        cq[i] = quantize_coeff(coeffs[i], uv_ac_q);
                                        cdq[i] = cq[i] * uv_ac_q;
                                    }
                                }
                            }
                            let ctx = usize::from(above_c[mb_x * 2 + bx] + left_c[by]);
                            let nz = encode_coeff_block(&mut p1, &cq, 2, 0, ctx);
                            above_c[mb_x * 2 + bx] = nz;
                            left_c[by] = nz;

                            let residual = idct4x4(&cdq);
                            for r in 0..4 {
                                for c in 0..4 {
                                    let recon = (i32::from(pred_c[by * 4 + r][bx * 4 + c])
                                        + residual[r * 4 + c])
                                        .clamp(0, 255)
                                        as u8;
                                    rec_c[(cy0 + by * 4 + r) * coded_cw + (cx0 + bx * 4 + c)] =
                                        recon;
                                }
                            }
                        }
                    }
                }
            }
        }

        let part0 = p0.finish();
        let part1 = p1.finish();
        let part0_len = part0.len() as u32;
        let frame_tag = (1u32 << 4) | (part0_len << 5); // keyframe (0), version (0), show_frame (1)
        let tag_bytes = frame_tag.to_le_bytes();

        let mut frame = Vec::with_capacity(10 + part0.len() + part1.len());
        frame.extend_from_slice(&tag_bytes[0..3]);
        frame.extend_from_slice(&[0x9D, 0x01, 0x2A]);
        frame.extend_from_slice(&((w as u16) & 0x3FFF).to_le_bytes());
        frame.extend_from_slice(&((h as u16) & 0x3FFF).to_le_bytes());
        frame.extend_from_slice(&part0);
        frame.extend_from_slice(&part1);
        frame
    }
}

/// RFC 6386 boolean arithmetic decoder matching [`BoolEncoder`].
struct BoolDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    range: u32,
    value: u32,
    bit_count: i32,
}

impl<'a> BoolDecoder<'a> {
    fn new(data: &'a [u8]) -> Result<Self, String> {
        if data.len() < 2 {
            return Err("Truncated VP8 boolean partition".into());
        }
        let value = (u32::from(data[0]) << 8) | u32::from(data[1]);
        Ok(Self {
            data,
            pos: 2,
            range: 255,
            value,
            bit_count: 8,
        })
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
            self.bit_count -= 1;
            if self.bit_count == 0 {
                if self.pos < self.data.len() {
                    self.value |= u32::from(self.data[self.pos]);
                    self.pos += 1;
                }
                self.bit_count = 8;
            }
        }
        bit
    }

    fn read_flag(&mut self) -> bool {
        self.read_bool(128)
    }

    fn read_literal(&mut self, bits: u32) -> u32 {
        let mut out = 0u32;
        for _ in 0..bits {
            out = (out << 1) | u32::from(self.read_flag());
        }
        out
    }

    fn read_signed_literal(&mut self, bits: u32) -> i32 {
        let v = self.read_literal(bits) as i32;
        if self.read_flag() {
            -v
        } else {
            v
        }
    }
}

fn decode_kf_y_mode(dec: &mut BoolDecoder<'_>) -> Result<IntraMode, String> {
    if !dec.read_bool(145) {
        return Err("VP8 B_PRED 4x4 subblock intra mode requires full 4x4 mode tree".into());
    }
    if !dec.read_bool(156) {
        if !dec.read_bool(163) {
            Ok(IntraMode::Dc)
        } else {
            Ok(IntraMode::V)
        }
    } else if !dec.read_bool(128) {
        Ok(IntraMode::H)
    } else {
        Ok(IntraMode::Tm)
    }
}

fn decode_kf_uv_mode(dec: &mut BoolDecoder<'_>) -> IntraMode {
    if !dec.read_bool(142) {
        IntraMode::Dc
    } else if !dec.read_bool(114) {
        IntraMode::V
    } else if !dec.read_bool(183) {
        IntraMode::H
    } else {
        IntraMode::Tm
    }
}

fn decode_extra_bits(dec: &mut BoolDecoder<'_>, probs: &[u8]) -> u32 {
    let mut val = 0u32;
    for &p in probs {
        val = (val << 1) | u32::from(dec.read_bool(p));
    }
    val
}

fn decode_coeff_block(
    dec: &mut BoolDecoder<'_>,
    probs_table: &[[[[u8; 11]; 3]; 8]; 4],
    plane_type: usize,
    first_coeff: usize,
    initial_ctx: usize,
) -> ([i32; 16], u8) {
    let mut coeffs = [0i32; 16];
    let mut ctx = initial_ctx;
    let mut prev_zero = false;
    let mut has_nz = 0u8;

    for pos in first_coeff..16 {
        let probs = &probs_table[plane_type][COEFF_BANDS[pos]][ctx];
        if !prev_zero && !dec.read_bool(probs[0]) {
            break; // EOB
        }
        if !dec.read_bool(probs[1]) {
            ctx = 0;
            prev_zero = true;
            continue;
        }
        has_nz = 1;
        let mag = if !dec.read_bool(probs[2]) {
            ctx = 1;
            1u32
        } else {
            ctx = 2;
            if !dec.read_bool(probs[3]) {
                if !dec.read_bool(probs[4]) {
                    2
                } else if !dec.read_bool(probs[5]) {
                    3
                } else {
                    4
                }
            } else if !dec.read_bool(probs[6]) {
                if !dec.read_bool(probs[7]) {
                    5 + decode_extra_bits(dec, P_CAT1)
                } else {
                    7 + decode_extra_bits(dec, P_CAT2)
                }
            } else if !dec.read_bool(probs[8]) {
                if !dec.read_bool(probs[9]) {
                    11 + decode_extra_bits(dec, P_CAT3)
                } else {
                    19 + decode_extra_bits(dec, P_CAT4)
                }
            } else if !dec.read_bool(probs[10]) {
                35 + decode_extra_bits(dec, P_CAT5)
            } else {
                67 + decode_extra_bits(dec, P_CAT6)
            }
        };
        let neg = dec.read_flag();
        coeffs[ZIGZAG[pos]] = if neg { -(mag as i32) } else { mag as i32 };
        prev_zero = false;
    }
    (coeffs, has_nz)
}

/// Pure-Rust RFC 6386 VP8 keyframe decoder returning `(width, height, y, u, v)` YUV420p planes.
pub fn decode_vp8_keyframe(
    data: &[u8],
) -> Result<(usize, usize, Vec<u8>, Vec<u8>, Vec<u8>), String> {
    if data.len() < 12 {
        return Err("Truncated VP8 frame".into());
    }
    let tag = u32::from(data[0]) | (u32::from(data[1]) << 8) | (u32::from(data[2]) << 16);
    if (tag & 1) != 0 {
        return Err("VP8 inter-predicted frame requires prior keyframe reference".into());
    }
    let part0_size = (tag >> 5) as usize;
    if data[3] != 0x9D || data[4] != 0x01 || data[5] != 0x2A {
        return Err("Invalid VP8 keyframe start code".into());
    }
    let w = (u16::from_le_bytes([data[6], data[7]]) & 0x3FFF) as usize;
    let h = (u16::from_le_bytes([data[8], data[9]]) & 0x3FFF) as usize;
    if w == 0 || h == 0 || 10 + part0_size > data.len() {
        return Err("Invalid VP8 keyframe dimensions or partition length".into());
    }
    let part0 = &data[10..10 + part0_size];
    let mut p0 = BoolDecoder::new(part0)?;

    let _color_space = p0.read_flag();
    let _clamping = p0.read_flag();
    let seg_enabled = p0.read_flag();
    if seg_enabled {
        let update_map = p0.read_flag();
        let update_data = p0.read_flag();
        if update_data {
            let _abs = p0.read_flag();
            for _ in 0..4 {
                if p0.read_flag() {
                    let _ = p0.read_signed_literal(7);
                }
            }
            for _ in 0..4 {
                if p0.read_flag() {
                    let _ = p0.read_signed_literal(6);
                }
            }
        }
        if update_map {
            for _ in 0..3 {
                if p0.read_flag() {
                    let _ = p0.read_literal(8);
                }
            }
        }
    }
    let _filter_type = p0.read_flag();
    let _filter_level = p0.read_literal(6);
    let _sharpness = p0.read_literal(3);
    if p0.read_flag() {
        if p0.read_flag() {
            for _ in 0..4 {
                if p0.read_flag() {
                    let _ = p0.read_signed_literal(6);
                }
            }
            for _ in 0..4 {
                if p0.read_flag() {
                    let _ = p0.read_signed_literal(6);
                }
            }
        }
    }
    let log2_parts = p0.read_literal(2) as usize;
    let num_parts = 1usize << log2_parts;
    let y_ac_qi = p0.read_literal(7) as i32;
    let y_dc_delta = if p0.read_flag() {
        p0.read_signed_literal(4)
    } else {
        0
    };
    let y2_dc_delta = if p0.read_flag() {
        p0.read_signed_literal(4)
    } else {
        0
    };
    let y2_ac_delta = if p0.read_flag() {
        p0.read_signed_literal(4)
    } else {
        0
    };
    let uv_dc_delta = if p0.read_flag() {
        p0.read_signed_literal(4)
    } else {
        0
    };
    let uv_ac_delta = if p0.read_flag() {
        p0.read_signed_literal(4)
    } else {
        0
    };
    let _refresh_probs = p0.read_flag();

    let mut coeff_probs = DEFAULT_COEFF_PROBS;
    for t in 0..4 {
        for b in 0..8 {
            for c in 0..3 {
                for k in 0..11 {
                    if p0.read_bool(COEFF_UPDATE_PROBS[t][b][c][k]) {
                        coeff_probs[t][b][c][k] = p0.read_literal(8) as u8;
                    }
                }
            }
        }
    }
    let mb_no_skip_coeff = p0.read_flag();
    let prob_skip_false = if mb_no_skip_coeff {
        p0.read_literal(8) as u8
    } else {
        0
    };

    // Locate DCT token partitions.
    let mut part_offset = 10 + part0_size;
    let mut part_slices: Vec<&[u8]> = Vec::with_capacity(num_parts);
    let mut sizes = Vec::with_capacity(num_parts);
    if num_parts > 1 {
        let tbl_bytes = (num_parts - 1) * 3;
        if part_offset + tbl_bytes > data.len() {
            return Err("Truncated VP8 partition size table".into());
        }
        for i in 0..(num_parts - 1) {
            let p = part_offset + i * 3;
            let sz = usize::from(data[p])
                | (usize::from(data[p + 1]) << 8)
                | (usize::from(data[p + 2]) << 16);
            sizes.push(sz);
        }
        part_offset += tbl_bytes;
    }
    for sz in sizes {
        if part_offset + sz > data.len() {
            return Err("Truncated VP8 token partition".into());
        }
        part_slices.push(&data[part_offset..part_offset + sz]);
        part_offset += sz;
    }
    part_slices.push(&data[part_offset..]);

    let mut token_decoders: Vec<BoolDecoder<'_>> = part_slices
        .into_iter()
        .map(BoolDecoder::new)
        .collect::<Result<Vec<_>, _>>()?;

    let q_clamp = |q: i32| q.clamp(0, 127) as usize;
    let _y1_dc_q = DC_QLOOKUP[q_clamp(y_ac_qi + y_dc_delta)];
    let y1_ac_q = AC_QLOOKUP[q_clamp(y_ac_qi)];
    let y2_dc_q = DC_QLOOKUP[q_clamp(y_ac_qi + y2_dc_delta)] * 2;
    let y2_ac_q = (AC_QLOOKUP[q_clamp(y_ac_qi + y2_ac_delta)] * 155 / 100).max(8);
    let uv_dc_q = DC_QLOOKUP[q_clamp(y_ac_qi + uv_dc_delta)].min(132);
    let uv_ac_q = AC_QLOOKUP[q_clamp(y_ac_qi + uv_ac_delta)];

    let mb_cols = w.div_ceil(16);
    let mb_rows = h.div_ceil(16);
    let coded_w = mb_cols * 16;
    let coded_h = mb_rows * 16;
    let coded_cw = mb_cols * 8;
    let coded_ch = mb_rows * 8;
    let mut rec_y = vec![128u8; coded_w * coded_h];
    let mut rec_u = vec![128u8; coded_cw * coded_ch];
    let mut rec_v = vec![128u8; coded_cw * coded_ch];

    let mut above_y2 = vec![0u8; mb_cols];
    let mut above_y = vec![0u8; mb_cols * 4];
    let mut above_u = vec![0u8; mb_cols * 2];
    let mut above_v = vec![0u8; mb_cols * 2];

    for mb_y in 0..mb_rows {
        let p1 = &mut token_decoders[mb_y % num_parts];
        let mut left_y2 = 0u8;
        let mut left_y = [0u8; 4];
        let mut left_u = [0u8; 2];
        let mut left_v = [0u8; 2];

        for mb_x in 0..mb_cols {
            let skip = mb_no_skip_coeff && p0.read_bool(prob_skip_false);
            let y_mode = decode_kf_y_mode(&mut p0)?;
            let uv_mode = decode_kf_uv_mode(&mut p0);

            let y0 = mb_y * 16;
            let x0 = mb_x * 16;
            let cy0 = mb_y * 8;
            let cx0 = mb_x * 8;
            let has_above = mb_y > 0;
            let has_left = mb_x > 0;

            let mut above_row_y = [127u8; 16];
            if has_above {
                above_row_y
                    .copy_from_slice(&rec_y[(y0 - 1) * coded_w + x0..(y0 - 1) * coded_w + x0 + 16]);
            }
            let mut left_col_y = [129u8; 16];
            if has_left {
                for r in 0..16 {
                    left_col_y[r] = rec_y[(y0 + r) * coded_w + (x0 - 1)];
                }
            }
            let above_left_y = if !has_above {
                127
            } else if !has_left {
                129
            } else {
                rec_y[(y0 - 1) * coded_w + (x0 - 1)]
            };
            let y_pred = predict_intra(
                y_mode,
                has_above,
                has_left,
                &above_row_y,
                &left_col_y,
                above_left_y,
            );

            let mut above_row_u = [127u8; 8];
            let mut above_row_v = [127u8; 8];
            if has_above {
                above_row_u.copy_from_slice(
                    &rec_u[(cy0 - 1) * coded_cw + cx0..(cy0 - 1) * coded_cw + cx0 + 8],
                );
                above_row_v.copy_from_slice(
                    &rec_v[(cy0 - 1) * coded_cw + cx0..(cy0 - 1) * coded_cw + cx0 + 8],
                );
            }
            let mut left_col_u = [129u8; 8];
            let mut left_col_v = [129u8; 8];
            if has_left {
                for r in 0..8 {
                    left_col_u[r] = rec_u[(cy0 + r) * coded_cw + (cx0 - 1)];
                    left_col_v[r] = rec_v[(cy0 + r) * coded_cw + (cx0 - 1)];
                }
            }
            let (above_left_u, above_left_v) = if !has_above {
                (127, 127)
            } else if !has_left {
                (129, 129)
            } else {
                (
                    rec_u[(cy0 - 1) * coded_cw + (cx0 - 1)],
                    rec_v[(cy0 - 1) * coded_cw + (cx0 - 1)],
                )
            };
            let u_pred = predict_intra(
                uv_mode,
                has_above,
                has_left,
                &above_row_u,
                &left_col_u,
                above_left_u,
            );
            let v_pred = predict_intra(
                uv_mode,
                has_above,
                has_left,
                &above_row_v,
                &left_col_v,
                above_left_v,
            );

            if skip {
                above_y2[mb_x] = 0;
                left_y2 = 0;
                for bx in 0..4 {
                    above_y[mb_x * 4 + bx] = 0;
                    left_y[bx] = 0;
                }
                for bx in 0..2 {
                    above_u[mb_x * 2 + bx] = 0;
                    above_v[mb_x * 2 + bx] = 0;
                    left_u[bx] = 0;
                    left_v[bx] = 0;
                }
                for r in 0..16 {
                    rec_y[(y0 + r) * coded_w + x0..(y0 + r) * coded_w + x0 + 16]
                        .copy_from_slice(&y_pred[r]);
                }
                for r in 0..8 {
                    rec_u[(cy0 + r) * coded_cw + cx0..(cy0 + r) * coded_cw + cx0 + 8]
                        .copy_from_slice(&u_pred[r]);
                    rec_v[(cy0 + r) * coded_cw + cx0..(cy0 + r) * coded_cw + cx0 + 8]
                        .copy_from_slice(&v_pred[r]);
                }
                continue;
            }

            // Y2 WHT block
            let y2_ctx = usize::from(above_y2[mb_x] + left_y2);
            let (y2_q, y2_nz) = decode_coeff_block(p1, &coeff_probs, 1, 0, y2_ctx);
            above_y2[mb_x] = y2_nz;
            left_y2 = y2_nz;
            let mut y2_dq = [0i32; 16];
            y2_dq[0] = y2_q[0] * y2_dc_q;
            for i in 1..16 {
                y2_dq[i] = y2_q[i] * y2_ac_q;
            }
            let y2_dc = iwht4x4(&y2_dq);

            // 16 Y1 blocks
            for by in 0..4 {
                for bx in 0..4 {
                    let idx = by * 4 + bx;
                    let ctx = usize::from(above_y[mb_x * 4 + bx] + left_y[by]);
                    let (y1_q, nz) = decode_coeff_block(p1, &coeff_probs, 0, 1, ctx);
                    above_y[mb_x * 4 + bx] = nz;
                    left_y[by] = nz;
                    let mut y1_dq = [0i32; 16];
                    y1_dq[0] = y2_dc[idx];
                    for i in 1..16 {
                        y1_dq[i] = y1_q[i] * y1_ac_q;
                    }
                    let res = idct4x4(&y1_dq);
                    for r in 0..4 {
                        for c in 0..4 {
                            let val = (i32::from(y_pred[by * 4 + r][bx * 4 + c]) + res[r * 4 + c])
                                .clamp(0, 255) as u8;
                            rec_y[(y0 + by * 4 + r) * coded_w + (x0 + bx * 4 + c)] = val;
                        }
                    }
                }
            }

            // U & V 4x4 blocks
            for (pred_c, rec_c, above_c, left_c) in [
                (&u_pred, &mut rec_u, &mut above_u, &mut left_u),
                (&v_pred, &mut rec_v, &mut above_v, &mut left_v),
            ] {
                for by in 0..2 {
                    for bx in 0..2 {
                        let ctx = usize::from(above_c[mb_x * 2 + bx] + left_c[by]);
                        let (cq, nz) = decode_coeff_block(p1, &coeff_probs, 2, 0, ctx);
                        above_c[mb_x * 2 + bx] = nz;
                        left_c[by] = nz;
                        let mut cdq = [0i32; 16];
                        cdq[0] = cq[0] * uv_dc_q;
                        for i in 1..16 {
                            cdq[i] = cq[i] * uv_ac_q;
                        }
                        let res = idct4x4(&cdq);
                        for r in 0..4 {
                            for c in 0..4 {
                                let val = (i32::from(pred_c[by * 4 + r][bx * 4 + c])
                                    + res[r * 4 + c])
                                    .clamp(0, 255) as u8;
                                rec_c[(cy0 + by * 4 + r) * coded_cw + (cx0 + bx * 4 + c)] = val;
                            }
                        }
                    }
                }
            }
        }
    }

    // Crop from coded macroblock grid back to display `(w, h)`.
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let mut out_y = vec![0u8; w * h];
    for r in 0..h {
        out_y[r * w..(r + 1) * w].copy_from_slice(&rec_y[r * coded_w..r * coded_w + w]);
    }
    let mut out_u = vec![128u8; cw * ch];
    let mut out_v = vec![128u8; cw * ch];
    for r in 0..ch {
        out_u[r * cw..(r + 1) * cw].copy_from_slice(&rec_u[r * coded_cw..r * coded_cw + cw]);
        out_v[r * cw..(r + 1) * cw].copy_from_slice(&rec_v[r * coded_cw..r * coded_cw + cw]);
    }
    Ok((w, h, out_y, out_u, out_v))
}

#[cfg(test)]
mod tests {
    use super::super::h264::RateControlMode;
    use super::*;

    #[test]
    fn dct_and_wht_round_trip_accurately() {
        let block = [
            12, -30, 44, -18, 90, -5, 23, 17, -64, 40, -12, 8, 19, -27, 33, -11,
        ];
        let back_dct = idct4x4(&fdct4x4(&block));
        for i in 0..16 {
            assert!(
                (block[i] - back_dct[i]).abs() <= 1,
                "DCT mismatch at {i}: {} vs {}",
                block[i],
                back_dct[i]
            );
        }
        let back_wht = iwht4x4(&fwht4x4(&block));
        for i in 0..16 {
            assert!(
                (block[i] - back_wht[i]).abs() <= 1,
                "WHT mismatch at {i}: {} vs {}",
                block[i],
                back_wht[i]
            );
        }
    }

    #[test]
    fn vp8_keyframe_carries_valid_uncompressed_header_and_dimensions() {
        let mut enc = Vp8Encoder::new(128, 96, 18, 1200);
        let y: Vec<u8> = (0..128 * 96).map(|i| ((i * 7) % 220 + 16) as u8).collect();
        let u = vec![110u8; 64 * 48];
        let v = vec![145u8; 64 * 48];
        let frame = enc.encode_keyframe(&y, &u, &v);
        assert!(frame.len() > 64);
        assert_eq!(frame[0] & 1, 0, "keyframe flag");
        assert_eq!((frame[0] >> 4) & 1, 1, "show_frame flag");
        assert_eq!(&frame[3..6], &[0x9D, 0x01, 0x2A], "VP8 start code");
        assert_eq!(u16::from_le_bytes([frame[6], frame[7]]) & 0x3FFF, 128);
        assert_eq!(u16::from_le_bytes([frame[8], frame[9]]) & 0x3FFF, 96);
        let (dw, dh, dy, du, dv) =
            decode_vp8_keyframe(&frame).expect("VP8 keyframe decodes cleanly");
        assert_eq!((dw, dh), (128, 96));
        assert_eq!(dy.len(), 128 * 96);
        assert_eq!(du.len(), 64 * 48);
        assert_eq!(dv.len(), 64 * 48);
        let mean_u: f64 = du.iter().map(|&b| f64::from(b)).sum::<f64>() / du.len() as f64;
        let mean_v: f64 = dv.iter().map(|&b| f64::from(b)).sum::<f64>() / dv.len() as f64;
        assert!((mean_u - 110.0).abs() < 8.0, "mean_u={mean_u}");
        assert!((mean_v - 145.0).abs() < 8.0, "mean_v={mean_v}");
    }

    #[test]
    fn vp8_rate_control_modes_and_peak_ceiling_respond_monotonically() {
        let (w, h) = (128usize, 96usize);
        let y: Vec<u8> = (0..w * h)
            .map(|i| {
                let r = i / w;
                let c = i % w;
                (((r * 17 + c * 29) ^ (r * 5)) % 220 + 16) as u8
            })
            .collect();
        let u: Vec<u8> = (0..(w / 2) * (h / 2))
            .map(|i| ((i * 11) % 180 + 40) as u8)
            .collect();
        let v: Vec<u8> = (0..(w / 2) * (h / 2))
            .map(|i| (220 - (i * 13) % 180) as u8)
            .collect();

        let mut enc_hi =
            Vp8Encoder::with_rate_control(w, h, 24, 1200, None, RateControlMode::Cqp { qp: 12 });
        let mut enc_lo =
            Vp8Encoder::with_rate_control(w, h, 24, 1200, None, RateControlMode::Cqp { qp: 44 });
        let f_hi = enc_hi.encode_keyframe(&y, &u, &v);
        let f_lo = enc_lo.encode_keyframe(&y, &u, &v);
        assert!(
            f_hi.len() > f_lo.len(),
            "VP8 CQP 12 ({}) must exceed CQP 44 ({})",
            f_hi.len(),
            f_lo.len()
        );

        let mut enc_ovr = Vp8Encoder::with_rate_control(w, h, 24, 1200, None, RateControlMode::Vbr);
        enc_ovr.set_next_qp_override(Some(10));
        let ovr_hi = enc_ovr.encode_keyframe(&y, &u, &v);
        enc_ovr.set_next_qp_override(Some(48));
        let ovr_lo = enc_ovr.encode_keyframe(&y, &u, &v);
        assert!(
            ovr_hi.len() > ovr_lo.len(),
            "VP8 QP override 10 ({}) must exceed override 48 ({})",
            ovr_hi.len(),
            ovr_lo.len()
        );

        let mut enc_cap =
            Vp8Encoder::with_rate_control(w, h, 24, 150, Some(240), RateControlMode::Vbr);
        let mut cap_bytes = 0usize;
        for _ in 0..24 {
            cap_bytes += enc_cap.encode_keyframe(&y, &u, &v).len();
        }
        assert!(
            cap_bytes < f_hi.len() * 24,
            "VP8 VBR with max_bitrate_kbps ceiling must constrain output size"
        );
    }
}
