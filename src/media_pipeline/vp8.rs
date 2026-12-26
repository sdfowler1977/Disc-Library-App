//! Pure-Rust RFC 6386 VP8 encoder and stateful keyframe/interframe decoder for
//! WebM and Matroska video streams.
//!
//! Encodes and decodes 8-bit 4:2:0 YCbCr pictures into conforming VP8 keyframe
//! and interframe packets with 16x16/4x4 intra prediction, inter prediction
//! (`ZEROMV`, `NEARESTMV`, `NEARMV`, `NEWMV`, `SPLITMV`), quarter-pel luma /
//! eighth-pel chroma 6-tap bicubic and bilinear motion compensation, 4x4 DCT,
//! second-order Y2 Walsh-Hadamard transform, in-loop deblocking, multi-partition
//! DCT token streams, segmentation, and Last/Golden/AltRef reference management.

/// Default quantizer index when no rate control override is selected.
const DEFAULT_Q_INDEX: u8 = 20;

const DC_QLOOKUP: [i32; 128] = [
    4, 5, 6, 7, 8, 9, 10, 10, 11, 12, 13, 14, 15, 16, 17, 17,
    18, 19, 20, 20, 21, 21, 22, 22, 23, 23, 24, 25, 25, 26, 27, 28,
    29, 30, 31, 32, 33, 34, 35, 36, 37, 37, 38, 39, 40, 41, 42, 43,
    44, 45, 46, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58,
    59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74,
    75, 76, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89,
    91, 93, 95, 96, 98, 100, 101, 102, 104, 106, 108, 110, 112, 114, 116, 118,
    122, 124, 126, 128, 130, 132, 134, 136, 138, 140, 143, 145, 148, 151, 154, 157,
];

const AC_QLOOKUP: [i32; 128] = [
    4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
    20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35,
    36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51,
    52, 53, 54, 55, 56, 57, 58, 60, 62, 64, 66, 68, 70, 72, 74, 76,
    78, 80, 82, 84, 86, 88, 90, 92, 94, 96, 98, 100, 102, 104, 106, 108,
    110, 112, 114, 116, 119, 122, 125, 128, 131, 134, 137, 140, 143, 146, 149, 152,
    155, 158, 161, 164, 167, 170, 173, 177, 181, 185, 189, 193, 197, 201, 205, 209,
    213, 217, 221, 225, 229, 234, 239, 245, 249, 254, 259, 264, 269, 274, 279, 284,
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

const DEFAULT_YMODE_PROBS: [u8; 4] = [112, 86, 140, 37];
const DEFAULT_UVMODE_PROBS: [u8; 3] = [162, 101, 204];

/// RFC 6386 Section 16.2 neighbor-agreement MV mode context probabilities.
const MV_MODE_CONTEXTS: [[u8; 4]; 6] = [
    [7, 1, 1, 143],
    [14, 18, 14, 107],
    [135, 64, 57, 68],
    [60, 56, 128, 65],
    [159, 134, 128, 34],
    [234, 188, 128, 28],
];

/// RFC 6386 Section 16.2 split macroblock partition probabilities.
const MBSPLIT_PROBS: [u8; 3] = [110, 111, 150];

/// RFC 6386 Section 16.2 sub-macroblock MV reference probabilities.
const SUB_MV_REF_PROBS: [[u8; 3]; 5] = [
    [147, 136, 18],
    [106, 145, 1],
    [179, 121, 1],
    [223, 1, 34],
    [208, 1, 1],
];

/// RFC 6386 Section 17.2 default MV probability contexts (row, col).
const DEFAULT_MV_PROBS: [[u8; 19]; 2] = [
    [
        162, 128, 225, 146, 172, 147, 214, 39, 156, 128, 129, 132, 75, 145, 178, 206, 239, 254, 254,
    ],
    [
        164, 128, 204, 170, 119, 235, 140, 230, 228, 128, 130, 130, 74, 148, 180, 203, 236, 254, 254,
    ],
];

/// RFC 6386 Section 17.2 MV probability update table.
const MV_UPDATE_PROBS: [[u8; 19]; 2] = [
    [
        237, 246, 253, 253, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 250, 250, 252, 254, 254,
    ],
    [
        231, 243, 245, 253, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 251, 251, 254, 254, 254,
    ],
];

/// RFC 6386 Section 11.3 inter-frame 4x4 intra subblock mode probabilities.
const INTER_BMODE_PROBS: [u8; 9] = [120, 90, 79, 133, 87, 85, 80, 111, 151];

/// RFC 6386 Section 18.3 six-tap bicubic sub-pixel interpolation filters.
const SIXTAP_FILTERS: [[i32; 6]; 8] = [
    [0, 0, 128, 0, 0, 0],
    [0, -6, 123, 12, -1, 0],
    [2, -11, 108, 36, -8, 1],
    [0, -9, 93, 50, -6, 0],
    [3, -16, 77, 77, -16, 3],
    [0, -6, 50, 93, -9, 0],
    [1, -8, 36, 108, -11, 2],
    [0, -1, 12, 123, -6, 0],
];

/// RFC 6386 Section 18.3 bilinear sub-pixel interpolation filters.
const BILINEAR_FILTERS: [[i32; 6]; 8] = [
    [0, 0, 128, 0, 0, 0],
    [0, 0, 112, 16, 0, 0],
    [0, 0, 96, 32, 0, 0],
    [0, 0, 80, 48, 0, 0],
    [0, 0, 64, 64, 0, 0],
    [0, 0, 48, 80, 0, 0],
    [0, 0, 32, 96, 0, 0],
    [0, 0, 16, 112, 0, 0],
];

/// RFC 6386 Section 16.2 split macroblock partition layouts.
const SPLIT_PARTITIONS_16X8: [&[usize]; 2] = [
    &[0, 1, 2, 3, 4, 5, 6, 7],
    &[8, 9, 10, 11, 12, 13, 14, 15],
];
const SPLIT_PARTITIONS_8X16: [&[usize]; 2] = [
    &[0, 1, 4, 5, 8, 9, 12, 13],
    &[2, 3, 6, 7, 10, 11, 14, 15],
];
const SPLIT_PARTITIONS_8X8: [&[usize]; 4] = [
    &[0, 1, 4, 5],
    &[2, 3, 6, 7],
    &[8, 9, 12, 13],
    &[10, 11, 14, 15],
];
const SPLIT_PARTITIONS_4X4: [&[usize]; 16] = [
    &[0], &[1], &[2], &[3], &[4], &[5], &[6], &[7],
    &[8], &[9], &[10], &[11], &[12], &[13], &[14], &[15],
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
                let sum: u32 = above
                    .iter()
                    .chain(left.iter())
                    .map(|&v| u32::from(v))
                    .sum();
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

/// Pure-Rust VP8 picture encoder with keyframe and interframe motion-compensated
/// coding, in-loop deblocking filter signaling, and bitrate-guided quantizer control.
pub struct Vp8Encoder {
    width: usize,
    height: usize,
    q_index: u8,
    target_frame_bytes: usize,
    keyframe_interval: usize,
    frames_since_key: usize,
    ref_planes: Option<Vp8Planes>,
    last_frame: Option<Vec<u8>>,
}

impl Vp8Encoder {
    pub fn new(width: usize, height: usize, qp_crf: u8, bitrate_kbps: u32) -> Self {
        let q_index = if qp_crf > 0 && qp_crf <= 51 {
            ((u16::from(qp_crf) * 127) / 63).clamp(4, 110) as u8
        } else if bitrate_kbps >= 6_000 {
            12
        } else if bitrate_kbps >= 2_000 {
            DEFAULT_Q_INDEX
        } else {
            32
        };
        let target_frame_bytes = if bitrate_kbps > 0 {
            ((u64::from(bitrate_kbps) * 1_000) / (8 * 25)).max(1024) as usize
        } else {
            0
        };
        Self {
            width,
            height,
            q_index,
            target_frame_bytes,
            keyframe_interval: 30,
            frames_since_key: 0,
            ref_planes: None,
            last_frame: None,
        }
    }

    pub fn last_frame(&self) -> Option<&[u8]> {
        self.last_frame.as_deref()
    }

    /// Encode one YUV420p picture, emitting a keyframe on the first frame or when
    /// `force_keyframe` / keyframe cadence requires one, and an RFC 6386 interframe
    /// otherwise. Returns `(packet_bytes, is_keyframe)`.
    pub fn encode_frame(
        &mut self,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        force_keyframe: bool,
    ) -> (Vec<u8>, bool) {
        if force_keyframe || self.ref_planes.is_none() || self.frames_since_key >= self.keyframe_interval {
            (self.encode_keyframe(y, u, v), true)
        } else {
            (self.encode_interframe(y, u, v), false)
        }
    }

    /// Encode one YUV420p picture into a standalone VP8 keyframe packet.
    pub fn encode_keyframe(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> Vec<u8> {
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

        let q = usize::from(self.q_index.min(127));
        let y1_ac_q = AC_QLOOKUP[q];
        let y2_dc_q = DC_QLOOKUP[q] * 2;
        let y2_ac_q = (AC_QLOOKUP[q] * 155 / 100).max(8);
        let uv_dc_q = DC_QLOOKUP[q].min(132);
        let uv_ac_q = AC_QLOOKUP[q];

        // Partition 0: frame header + macroblock prediction modes.
        let loop_filter_level = (u32::from(self.q_index) / 3).clamp(4, 48);
        let sharpness_level = if self.q_index <= 24 { 1 } else { 0 };
        let mut p0 = BoolEncoder::new();
        p0.write_flag(false); // color_space = 0
        p0.write_flag(false); // clamping_type = 0
        p0.write_flag(false); // segmentation_enabled = 0
        p0.write_flag(false); // filter_type = 0 (normal)
        p0.write_literal(loop_filter_level, 6); // RFC 6386 in-loop deblocking strength
        p0.write_literal(sharpness_level, 3); // sharpness_level
        p0.write_flag(false); // mode_ref_lf_delta_enabled = 0
        p0.write_literal(0, 2); // log2_nbr_of_dct_partitions = 0 (1 DCT partition)
        p0.write_literal(u32::from(self.q_index.min(127)), 7); // y_ac_qi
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
                    block_y[r].copy_from_slice(&src_y[(y0 + r) * coded_w + x0..(y0 + r) * coded_w + x0 + 16]);
                }
                let mut above_row_y = [127u8; 16];
                if has_above {
                    above_row_y.copy_from_slice(&rec_y[(y0 - 1) * coded_w + x0..(y0 - 1) * coded_w + x0 + 16]);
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
                    block_u[r].copy_from_slice(&src_u[(cy0 + r) * coded_cw + cx0..(cy0 + r) * coded_cw + cx0 + 8]);
                    block_v[r].copy_from_slice(&src_v[(cy0 + r) * coded_cw + cx0..(cy0 + r) * coded_cw + cx0 + 8]);
                }
                let mut above_row_u = [127u8; 8];
                let mut above_row_v = [127u8; 8];
                if has_above {
                    above_row_u.copy_from_slice(&rec_u[(cy0 - 1) * coded_cw + cx0..(cy0 - 1) * coded_cw + cx0 + 8]);
                    above_row_v.copy_from_slice(&rec_v[(cy0 - 1) * coded_cw + cx0..(cy0 - 1) * coded_cw + cx0 + 8]);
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
                y2_q[0] = quantize_coeff(y2_wht[0], y2_dc_q);
                y2_dq[0] = y2_q[0] * y2_dc_q;
                for i in 1..16 {
                    y2_q[i] = quantize_coeff(y2_wht[i], y2_ac_q);
                    y2_dq[i] = y2_q[i] * y2_ac_q;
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
                        for i in 1..16 {
                            y1_q[i] = quantize_coeff(y_dct[idx][i], y1_ac_q);
                            y1_dq[i] = y1_q[i] * y1_ac_q;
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
                                    .clamp(0, 255) as u8;
                                rec_y[(y0 + by * 4 + r) * coded_w + (x0 + bx * 4 + c)] = recon;
                            }
                        }
                    }
                }

                // Quantize, encode, and reconstruct U and V 4x4 subblocks.
                for (block_c, pred_c, rec_c, above_c, left_c) in [
                    (&block_u, &best_u_pred, &mut rec_u, &mut above_u, &mut left_u),
                    (&block_v, &best_v_pred, &mut rec_v, &mut above_v, &mut left_v),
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
                            cq[0] = quantize_coeff(coeffs[0], uv_dc_q);
                            cdq[0] = cq[0] * uv_dc_q;
                            for i in 1..16 {
                                cq[i] = quantize_coeff(coeffs[i], uv_ac_q);
                                cdq[i] = cq[i] * uv_ac_q;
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
                                    rec_c[(cy0 + by * 4 + r) * coded_cw + (cx0 + bx * 4 + c)] = recon;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Apply the same RFC 6386 in-loop filter as the decoder so the stored
        // reference matches decoded pixels exactly with zero interframe drift.
        apply_loop_filter(
            &mut rec_y,
            &mut rec_u,
            &mut rec_v,
            mb_cols,
            mb_rows,
            false,
            loop_filter_level as u8,
            sharpness_level as u8,
        );
        self.ref_planes = Some(Vp8Planes {
            coded_w,
            coded_h,
            coded_cw,
            coded_ch,
            y: rec_y,
            u: rec_u,
            v: rec_v,
        });
        self.frames_since_key = 1;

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
        // Smooth per-frame bitrate-guided quantizer adaptation when target bitrate is set.
        if self.target_frame_bytes > 0 {
            let actual = frame.len();
            if actual > self.target_frame_bytes.saturating_mul(3) / 2 {
                self.q_index = self.q_index.saturating_add(4).min(110);
            } else if actual < self.target_frame_bytes / 2 {
                self.q_index = self.q_index.saturating_sub(2).max(8);
            }
        }
        self.last_frame = Some(frame.clone());
        frame
    }

    /// Encode one YUV420p picture as a conforming RFC 6386 VP8 interframe (`frame_type = 1`)
    /// predicted from the previously reconstructed reference frame using motion search
    /// (`ZEROMV`, `NEARESTMV`, `NEARMV`, `NEWMV`, or intra fallback) and DCT/WHT residuals.
    pub fn encode_interframe(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> Vec<u8> {
        let Some(prev_ref) = self.ref_planes.clone() else {
            return self.encode_keyframe(y, u, v);
        };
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

        let mut rec_y = vec![128u8; coded_w * coded_h];
        let mut rec_u = vec![128u8; coded_cw * coded_ch];
        let mut rec_v = vec![128u8; coded_cw * coded_ch];

        let q = usize::from(self.q_index.min(127));
        let y1_ac_q = AC_QLOOKUP[q];
        let y2_dc_q = DC_QLOOKUP[q] * 2;
        let y2_ac_q = (AC_QLOOKUP[q] * 155 / 100).max(8);
        let uv_dc_q = DC_QLOOKUP[q].min(132);
        let uv_ac_q = AC_QLOOKUP[q];

        let loop_filter_level = (u32::from(self.q_index) / 3).clamp(4, 48);
        let sharpness_level = if self.q_index <= 24 { 1 } else { 0 };
        let prob_intra = 32u8;
        let prob_last = 250u8;
        let prob_golden = 128u8;

        let mut p0 = BoolEncoder::new();
        p0.write_flag(false); // segmentation_enabled = 0
        p0.write_flag(false); // filter_type = 0 (normal)
        p0.write_literal(loop_filter_level, 6);
        p0.write_literal(sharpness_level, 3);
        p0.write_flag(false); // mode_ref_lf_delta_enabled = 0
        p0.write_literal(0, 2); // log2_nbr_of_dct_partitions = 0
        p0.write_literal(u32::from(self.q_index.min(127)), 7);
        p0.write_flag(false); // y_dc_delta
        p0.write_flag(false); // y2_dc_delta
        p0.write_flag(false); // y2_ac_delta
        p0.write_flag(false); // uv_dc_delta
        p0.write_flag(false); // uv_ac_delta
        p0.write_flag(false); // refresh_golden_frame = 0
        p0.write_flag(false); // refresh_alternate_frame = 0
        p0.write_literal(0, 2); // copy_buffer_to_golden = 0
        p0.write_literal(0, 2); // copy_buffer_to_alternate = 0
        p0.write_flag(false); // sign_bias_golden = 0
        p0.write_flag(false); // sign_bias_alternate = 0
        p0.write_flag(false); // refresh_entropy_probs = 0
        p0.write_flag(true); // refresh_last = 1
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
        p0.write_literal(u32::from(prob_intra), 8);
        p0.write_literal(u32::from(prob_last), 8);
        p0.write_literal(u32::from(prob_golden), 8);
        p0.write_flag(false); // intra_16x16_prob_update_flag = 0
        p0.write_flag(false); // intra_chroma_prob_update_flag = 0
        for row in &MV_UPDATE_PROBS {
            for &prob in row {
                p0.write_bool(prob, false);
            }
        }

        let mut p1 = BoolEncoder::new();
        let mut above_y2 = vec![0u8; mb_cols];
        let mut above_y = vec![0u8; mb_cols * 4];
        let mut above_u = vec![0u8; mb_cols * 2];
        let mut above_v = vec![0u8; mb_cols * 2];
        let mut mb_info = vec![MbRecord::default(); mb_cols * mb_rows];

        for mb_y in 0..mb_rows {
            let mut left_y2 = 0u8;
            let mut left_y = [0u8; 4];
            let mut left_u = [0u8; 2];
            let mut left_v = [0u8; 2];

            for mb_x in 0..mb_cols {
                let y0 = mb_y * 16;
                let x0 = mb_x * 16;
                let cy0 = mb_y * 8;
                let cx0 = mb_x * 8;
                let has_above = mb_y > 0;
                let has_left = mb_x > 0;

                let mut block_y = [[0u8; 16]; 16];
                for r in 0..16 {
                    block_y[r].copy_from_slice(&src_y[(y0 + r) * coded_w + x0..(y0 + r) * coded_w + x0 + 16]);
                }
                let mut block_u = [[0u8; 8]; 8];
                let mut block_v = [[0u8; 8]; 8];
                for r in 0..8 {
                    block_u[r].copy_from_slice(&src_u[(cy0 + r) * coded_cw + cx0..(cy0 + r) * coded_cw + cx0 + 8]);
                    block_v[r].copy_from_slice(&src_v[(cy0 + r) * coded_cw + cx0..(cy0 + r) * coded_cw + cx0 + 8]);
                }

                // Evaluate best intra prediction.
                let mut above_row_y = [127u8; 16];
                if has_above {
                    above_row_y.copy_from_slice(&rec_y[(y0 - 1) * coded_w + x0..(y0 - 1) * coded_w + x0 + 16]);
                }
                let mut left_col_y = [129u8; 16];
                if has_left {
                    for r in 0..16 {
                        left_col_y[r] = rec_y[(y0 + r) * coded_w + (x0 - 1)];
                    }
                }
                let above_left_y = if !has_above { 127 } else if !has_left { 129 } else { rec_y[(y0 - 1) * coded_w + (x0 - 1)] };
                let mut best_intra_mode = IntraMode::Dc;
                let mut best_intra_y = predict_intra(IntraMode::Dc, has_above, has_left, &above_row_y, &left_col_y, above_left_y);
                let mut best_intra_sad = sad_block(&block_y, &best_intra_y);
                for &mode in &INTRA_MODES[1..] {
                    let cand = predict_intra(mode, has_above, has_left, &above_row_y, &left_col_y, above_left_y);
                    let score = sad_block(&block_y, &cand);
                    if score < best_intra_sad {
                        best_intra_sad = score;
                        best_intra_mode = mode;
                        best_intra_y = cand;
                    }
                }

                // Evaluate inter prediction against LAST reference frame using near MVs and diamond/full-pel search.
                let near = find_near_mvs(&mb_info, mb_cols, mb_rows, mb_x, mb_y, RefFrame::Last, false, false);
                let mut best_mv = Mv::ZERO;
                let mut best_inter_y = predict_inter_block::<16>(&prev_ref.y, coded_w, coded_h, x0 as i32, y0 as i32, Mv::ZERO, false, true);
                let mut best_inter_sad = sad_block(&block_y, &best_inter_y);

                let mut candidates = vec![near.nearest, near.near, near.best];
                // Local full-pel search (+/- 12 pixels, step 2 then refine +/- 1) + half-pel refinement.
                let mut center = Mv::ZERO;
                for dy in (-12i16..=12).step_by(2) {
                    for dx in (-12i16..=12).step_by(2) {
                        candidates.push(Mv { row: dy * 8, col: dx * 8 });
                    }
                }
                for cand_mv in candidates {
                    let mv = clamp_mv(cand_mv, mb_x, mb_y, mb_cols, mb_rows);
                    let pred = predict_inter_block::<16>(&prev_ref.y, coded_w, coded_h, x0 as i32, y0 as i32, mv, false, true);
                    let score = sad_block(&block_y, &pred) + if mv == Mv::ZERO { 0 } else { 12 };
                    if score < best_inter_sad {
                        best_inter_sad = score;
                        best_mv = mv;
                        best_inter_y = pred;
                        center = mv;
                    }
                }
                // Refine +/- 1 full pixel and +/- half pixel around best center.
                for step in [8i16, 4i16] {
                    for dy in [-step, 0, step] {
                        for dx in [-step, 0, step] {
                            if dy == 0 && dx == 0 {
                                continue;
                            }
                            let mv = clamp_mv(
                                Mv { row: center.row + dy, col: center.col + dx },
                                mb_x,
                                mb_y,
                                mb_cols,
                                mb_rows,
                            );
                            let pred = predict_inter_block::<16>(&prev_ref.y, coded_w, coded_h, x0 as i32, y0 as i32, mv, false, true);
                            let score = sad_block(&block_y, &pred) + if mv == Mv::ZERO { 0 } else { 16 };
                            if score < best_inter_sad {
                                best_inter_sad = score;
                                best_mv = mv;
                                best_inter_y = pred;
                            }
                        }
                    }
                    center = best_mv;
                }

                let use_inter = best_inter_sad <= best_intra_sad.saturating_add(64);
                let (pred_y, pred_u, pred_v) = if use_inter {
                    p0.write_bool(prob_intra, true); // inter
                    p0.write_bool(prob_last, false); // RefFrame::Last
                    let probs = near.mode_probs();
                    if best_mv == Mv::ZERO {
                        p0.write_bool(probs[0], false); // ZEROMV
                    } else if best_mv == near.nearest && near.nearest != Mv::ZERO {
                        p0.write_bool(probs[0], true);
                        p0.write_bool(probs[1], false); // NEARESTMV
                    } else if best_mv == near.near && near.near != Mv::ZERO {
                        p0.write_bool(probs[0], true);
                        p0.write_bool(probs[1], true);
                        p0.write_bool(probs[2], false); // NEARMV
                    } else {
                        p0.write_bool(probs[0], true);
                        p0.write_bool(probs[1], true);
                        p0.write_bool(probs[2], true);
                        p0.write_bool(probs[3], false); // NEWMV
                        let d_row = i32::from(best_mv.row - near.best.row) / 2;
                        let d_col = i32::from(best_mv.col - near.best.col) / 2;
                        encode_mv_component(&mut p0, d_row, &DEFAULT_MV_PROBS[0]);
                        encode_mv_component(&mut p0, d_col, &DEFAULT_MV_PROBS[1]);
                        // Match exact decoded MV (quantized to quarter-pel = even eighth-pel).
                        best_mv = Mv {
                            row: near.best.row + (d_row * 2) as i16,
                            col: near.best.col + (d_col * 2) as i16,
                        };
                    }
                    mb_info[mb_y * mb_cols + mb_x] = MbRecord {
                        ref_frame: RefFrame::Last,
                        is_split: false,
                        mv: best_mv,
                    };
                    let pred_y = predict_inter_block::<16>(&prev_ref.y, coded_w, coded_h, x0 as i32, y0 as i32, best_mv, false, true);
                    let uv_mv = chroma_mv_from_luma(best_mv);
                    let pred_u = predict_inter_block::<8>(&prev_ref.u, coded_cw, coded_ch, cx0 as i32, cy0 as i32, uv_mv, false, false);
                    let pred_v = predict_inter_block::<8>(&prev_ref.v, coded_cw, coded_ch, cx0 as i32, cy0 as i32, uv_mv, false, false);
                    (pred_y, pred_u, pred_v)
                } else {
                    p0.write_bool(prob_intra, false); // intra
                    encode_inter_y_mode(&mut p0, best_intra_mode, &DEFAULT_YMODE_PROBS);
                    let mut above_row_u = [127u8; 8];
                    let mut above_row_v = [127u8; 8];
                    if has_above {
                        above_row_u.copy_from_slice(&rec_u[(cy0 - 1) * coded_cw + cx0..(cy0 - 1) * coded_cw + cx0 + 8]);
                        above_row_v.copy_from_slice(&rec_v[(cy0 - 1) * coded_cw + cx0..(cy0 - 1) * coded_cw + cx0 + 8]);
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
                        (rec_u[(cy0 - 1) * coded_cw + (cx0 - 1)], rec_v[(cy0 - 1) * coded_cw + (cx0 - 1)])
                    };
                    let mut best_uv_mode = IntraMode::Dc;
                    let mut best_u_pred = predict_intra(IntraMode::Dc, has_above, has_left, &above_row_u, &left_col_u, above_left_u);
                    let mut best_v_pred = predict_intra(IntraMode::Dc, has_above, has_left, &above_row_v, &left_col_v, above_left_v);
                    let mut best_uv_sad = sad_block(&block_u, &best_u_pred) + sad_block(&block_v, &best_v_pred);
                    for &mode in &INTRA_MODES[1..] {
                        let cu = predict_intra(mode, has_above, has_left, &above_row_u, &left_col_u, above_left_u);
                        let cv = predict_intra(mode, has_above, has_left, &above_row_v, &left_col_v, above_left_v);
                        let score = sad_block(&block_u, &cu) + sad_block(&block_v, &cv);
                        if score < best_uv_sad {
                            best_uv_sad = score;
                            best_uv_mode = mode;
                            best_u_pred = cu;
                            best_v_pred = cv;
                        }
                    }
                    encode_inter_uv_mode(&mut p0, best_uv_mode, &DEFAULT_UVMODE_PROBS);
                    mb_info[mb_y * mb_cols + mb_x] = MbRecord::default();
                    (best_intra_y, best_u_pred, best_v_pred)
                };

                // Forward-transform, quantize, encode, and reconstruct Y2 + Y1 + UV residuals.
                let mut y_dct = [[0i32; 16]; 16];
                let mut y2_in = [0i32; 16];
                for by in 0..4 {
                    for bx in 0..4 {
                        let idx = by * 4 + bx;
                        let mut diff = [0i32; 16];
                        for r in 0..4 {
                            for c in 0..4 {
                                diff[r * 4 + c] = i32::from(block_y[by * 4 + r][bx * 4 + c])
                                    - i32::from(pred_y[by * 4 + r][bx * 4 + c]);
                            }
                        }
                        let coeffs = fdct4x4(&diff);
                        y2_in[idx] = coeffs[0];
                        y_dct[idx] = coeffs;
                    }
                }
                let y2_wht = fwht4x4(&y2_in);
                let mut y2_q = [0i32; 16];
                let mut y2_dq = [0i32; 16];
                y2_q[0] = quantize_coeff(y2_wht[0], y2_dc_q);
                y2_dq[0] = y2_q[0] * y2_dc_q;
                for i in 1..16 {
                    y2_q[i] = quantize_coeff(y2_wht[i], y2_ac_q);
                    y2_dq[i] = y2_q[i] * y2_ac_q;
                }
                let y2_ctx = usize::from(above_y2[mb_x] + left_y2);
                let y2_nz = encode_coeff_block(&mut p1, &y2_q, 1, 0, y2_ctx);
                above_y2[mb_x] = y2_nz;
                left_y2 = y2_nz;
                let y2_rec_dc = iwht4x4(&y2_dq);

                for by in 0..4 {
                    for bx in 0..4 {
                        let idx = by * 4 + bx;
                        let mut y1_q = [0i32; 16];
                        let mut y1_dq = [0i32; 16];
                        y1_dq[0] = y2_rec_dc[idx];
                        for i in 1..16 {
                            y1_q[i] = quantize_coeff(y_dct[idx][i], y1_ac_q);
                            y1_dq[i] = y1_q[i] * y1_ac_q;
                        }
                        let ctx = usize::from(above_y[mb_x * 4 + bx] + left_y[by]);
                        let nz = encode_coeff_block(&mut p1, &y1_q, 0, 1, ctx);
                        above_y[mb_x * 4 + bx] = nz;
                        left_y[by] = nz;
                        let residual = idct4x4(&y1_dq);
                        for r in 0..4 {
                            for c in 0..4 {
                                let recon = (i32::from(pred_y[by * 4 + r][bx * 4 + c]) + residual[r * 4 + c])
                                    .clamp(0, 255) as u8;
                                rec_y[(y0 + by * 4 + r) * coded_w + (x0 + bx * 4 + c)] = recon;
                            }
                        }
                    }
                }

                for (block_c, pred_c, rec_c, above_c, left_c) in [
                    (&block_u, &pred_u, &mut rec_u, &mut above_u, &mut left_u),
                    (&block_v, &pred_v, &mut rec_v, &mut above_v, &mut left_v),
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
                            cq[0] = quantize_coeff(coeffs[0], uv_dc_q);
                            cdq[0] = cq[0] * uv_dc_q;
                            for i in 1..16 {
                                cq[i] = quantize_coeff(coeffs[i], uv_ac_q);
                                cdq[i] = cq[i] * uv_ac_q;
                            }
                            let ctx = usize::from(above_c[mb_x * 2 + bx] + left_c[by]);
                            let nz = encode_coeff_block(&mut p1, &cq, 2, 0, ctx);
                            above_c[mb_x * 2 + bx] = nz;
                            left_c[by] = nz;
                            let residual = idct4x4(&cdq);
                            for r in 0..4 {
                                for c in 0..4 {
                                    let recon = (i32::from(pred_c[by * 4 + r][bx * 4 + c]) + residual[r * 4 + c])
                                        .clamp(0, 255) as u8;
                                    rec_c[(cy0 + by * 4 + r) * coded_cw + (cx0 + bx * 4 + c)] = recon;
                                }
                            }
                        }
                    }
                }
            }
        }

        apply_loop_filter(
            &mut rec_y,
            &mut rec_u,
            &mut rec_v,
            mb_cols,
            mb_rows,
            false,
            loop_filter_level as u8,
            sharpness_level as u8,
        );
        self.ref_planes = Some(Vp8Planes {
            coded_w,
            coded_h,
            coded_cw,
            coded_ch,
            y: rec_y,
            u: rec_u,
            v: rec_v,
        });
        self.frames_since_key = self.frames_since_key.saturating_add(1);

        let part0 = p0.finish();
        let part1 = p1.finish();
        let part0_len = part0.len() as u32;
        let frame_tag = 1u32 | (1u32 << 4) | (part0_len << 5); // interframe (1), version (0), show_frame (1)
        let tag_bytes = frame_tag.to_le_bytes();

        let mut frame = Vec::with_capacity(3 + part0.len() + part1.len());
        frame.extend_from_slice(&tag_bytes[0..3]);
        frame.extend_from_slice(&part0);
        frame.extend_from_slice(&part1);
        if self.target_frame_bytes > 0 {
            let actual = frame.len();
            if actual > self.target_frame_bytes.saturating_mul(3) / 2 {
                self.q_index = self.q_index.saturating_add(3).min(110);
            } else if actual < self.target_frame_bytes / 2 {
                self.q_index = self.q_index.saturating_sub(2).max(8);
            }
        }
        self.last_frame = Some(frame.clone());
        frame
    }
}

/// Internal macroblock-aligned reference planes for VP8 encoding & decoding.
#[derive(Clone, Debug)]
struct Vp8Planes {
    #[allow(dead_code)]
    coded_w: usize,
    #[allow(dead_code)]
    coded_h: usize,
    #[allow(dead_code)]
    coded_cw: usize,
    #[allow(dead_code)]
    coded_ch: usize,
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
}

/// Motion vector stored in RFC 6386 eighth-luma-pixel units (`1 full luma pixel = 8`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Mv {
    row: i16,
    col: i16,
}

impl Mv {
    const ZERO: Self = Self { row: 0, col: 0 };
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum RefFrame {
    #[default]
    Intra,
    Last,
    Golden,
    AltRef,
}

#[derive(Clone, Copy, Debug, Default)]
struct MbRecord {
    ref_frame: RefFrame,
    is_split: bool,
    mv: Mv,
}

#[derive(Clone, Copy, Debug)]
struct NearMvs {
    nearest: Mv,
    near: Mv,
    best: Mv,
    cnt: [usize; 4],
}

impl NearMvs {
    fn mode_probs(&self) -> [u8; 4] {
        [
            MV_MODE_CONTEXTS[self.cnt[0].min(5)][0],
            MV_MODE_CONTEXTS[self.cnt[1].min(5)][1],
            MV_MODE_CONTEXTS[self.cnt[2].min(5)][2],
            MV_MODE_CONTEXTS[self.cnt[3].min(5)][3],
        ]
    }
}

fn clamp_mv(mv: Mv, mb_x: usize, mb_y: usize, mb_cols: usize, mb_rows: usize) -> Mv {
    let min_col = -((mb_x as i32 * 16 + 16) * 8);
    let max_col = ((mb_cols.saturating_sub(1).saturating_sub(mb_x)) as i32 * 16 + 16) * 8;
    let min_row = -((mb_y as i32 * 16 + 16) * 8);
    let max_row = ((mb_rows.saturating_sub(1).saturating_sub(mb_y)) as i32 * 16 + 16) * 8;
    Mv {
        row: i32::from(mv.row).clamp(min_row, max_row) as i16,
        col: i32::from(mv.col).clamp(min_col, max_col) as i16,
    }
}

fn chroma_mv_from_luma(mv: Mv) -> Mv {
    // Luma MV is in 1/8-luma-pixels (even values = quarter-luma-pixels).
    // Chroma is 2x subsampled, so 1/8-chroma-pixel = luma_mv / 2.
    let round_half = |v: i16| -> i16 {
        let vi = i32::from(v);
        if vi >= 0 {
            ((vi + 1) / 2) as i16
        } else {
            -((-vi + 1) / 2) as i16
        }
    };
    Mv {
        row: round_half(mv.row),
        col: round_half(mv.col),
    }
}

fn ref_sign_bias(rf: RefFrame, sb_golden: bool, sb_altref: bool) -> bool {
    match rf {
        RefFrame::Golden => sb_golden,
        RefFrame::AltRef => sb_altref,
        RefFrame::Intra | RefFrame::Last => false,
    }
}

/// RFC 6386 Section 16.2 neighbor motion-vector predictor and mode context counter.
#[allow(clippy::too_many_arguments)]
fn find_near_mvs(
    mb_info: &[MbRecord],
    mb_cols: usize,
    mb_rows: usize,
    mb_x: usize,
    mb_y: usize,
    target_ref: RefFrame,
    sb_golden: bool,
    sb_altref: bool,
) -> NearMvs {
    let target_sb = ref_sign_bias(target_ref, sb_golden, sb_altref);
    let mut near_mvs = [Mv::ZERO; 4];
    let mut cnt = [0usize; 4];
    let mut mv_idx = 0usize;
    let mut split_cnt = 0usize;

    let mut consider = |rec: MbRecord, weight: usize, count_split: bool| {
        if rec.ref_frame == RefFrame::Intra {
            return;
        }
        if count_split && rec.is_split {
            split_cnt += 1;
        }
        let mut mv = rec.mv;
        if ref_sign_bias(rec.ref_frame, sb_golden, sb_altref) != target_sb {
            mv = Mv {
                row: mv.row.saturating_neg(),
                col: mv.col.saturating_neg(),
            };
        }
        if mv == Mv::ZERO {
            cnt[0] += weight;
        } else if mv_idx >= 1 && mv == near_mvs[1] {
            cnt[1] += weight;
        } else if mv_idx >= 2 && mv == near_mvs[2] {
            cnt[2] += weight;
        } else if mv_idx < 3 {
            mv_idx += 1;
            near_mvs[mv_idx] = mv;
            cnt[mv_idx] = weight;
        }
    };

    if mb_y > 0 {
        consider(mb_info[(mb_y - 1) * mb_cols + mb_x], 2, true);
    }
    if mb_x > 0 {
        consider(mb_info[mb_y * mb_cols + (mb_x - 1)], 2, true);
    }
    if mb_y > 0 && mb_x > 0 {
        consider(mb_info[(mb_y - 1) * mb_cols + (mb_x - 1)], 1, false);
    }

    if cnt[2] > cnt[1] {
        near_mvs.swap(1, 2);
        cnt.swap(1, 2);
    }
    let nearest = clamp_mv(near_mvs[1], mb_x, mb_y, mb_cols, mb_rows);
    let near = clamp_mv(near_mvs[2], mb_x, mb_y, mb_cols, mb_rows);
    let best = if cnt[1] >= cnt[0] { nearest } else { Mv::ZERO };
    cnt[3] = split_cnt;
    NearMvs {
        nearest,
        near,
        best,
        cnt,
    }
}

/// RFC 6386 Section 18.2–18.3 separable sub-pixel motion compensation for an `N x N` block.
#[allow(clippy::too_many_arguments)]
fn predict_inter_block<const N: usize>(
    ref_plane: &[u8],
    stride: usize,
    height: usize,
    base_x: i32,
    base_y: i32,
    mv: Mv,
    bilinear: bool,
    is_luma: bool,
) -> [[u8; N]; N] {
    let mut out = [[128u8; N]; N];
    let max_x = (stride as i32) - 1;
    let max_y = (height as i32) - 1;
    let (dx, fx, dy, fy) = if is_luma {
        (
            i32::from(mv.col) >> 3,
            (i32::from(mv.col) & 7) as usize,
            i32::from(mv.row) >> 3,
            (i32::from(mv.row) & 7) as usize,
        )
    } else {
        (
            i32::from(mv.col) >> 3,
            (i32::from(mv.col) & 7) as usize,
            i32::from(mv.row) >> 3,
            (i32::from(mv.row) & 7) as usize,
        )
    };
    let sample = |x: i32, y: i32| -> i32 {
        let cx = x.clamp(0, max_x) as usize;
        let cy = y.clamp(0, max_y) as usize;
        i32::from(ref_plane[cy * stride + cx])
    };

    if fx == 0 && fy == 0 {
        for r in 0..N {
            let sy = (base_y + dy + r as i32).clamp(0, max_y) as usize;
            for c in 0..N {
                let sx = (base_x + dx + c as i32).clamp(0, max_x) as usize;
                out[r][c] = ref_plane[sy * stride + sx];
            }
        }
        return out;
    }

    let filters = if bilinear { &BILINEAR_FILTERS } else { &SIXTAP_FILTERS };
    let hfilt = &filters[fx];
    let vfilt = &filters[fy];

    if fy == 0 {
        for r in 0..N {
            let y = base_y + dy + r as i32;
            for c in 0..N {
                let x = base_x + dx + c as i32;
                let mut sum = 64i32;
                for k in 0..6 {
                    sum += sample(x + k as i32 - 2, y) * hfilt[k];
                }
                out[r][c] = (sum >> 7).clamp(0, 255) as u8;
            }
        }
        return out;
    }

    if fx == 0 {
        for r in 0..N {
            let y = base_y + dy + r as i32;
            for c in 0..N {
                let x = base_x + dx + c as i32;
                let mut sum = 64i32;
                for k in 0..6 {
                    sum += sample(x, y + k as i32 - 2) * vfilt[k];
                }
                out[r][c] = (sum >> 7).clamp(0, 255) as u8;
            }
        }
        return out;
    }

    // Two-pass separable 6-tap: horizontal into (N + 5) rows, then vertical.
    let mut tmp = [[0i32; N]; 21]; // N <= 16 -> N + 5 <= 21
    for r in 0..(N + 5) {
        let y = base_y + dy + r as i32 - 2;
        for c in 0..N {
            let x = base_x + dx + c as i32;
            let mut sum = 64i32;
            for k in 0..6 {
                sum += sample(x + k as i32 - 2, y) * hfilt[k];
            }
            tmp[r][c] = (sum >> 7).clamp(0, 255);
        }
    }
    for r in 0..N {
        for c in 0..N {
            let mut sum = 64i32;
            for k in 0..6 {
                sum += tmp[r + k][c] * vfilt[k];
            }
            out[r][c] = (sum >> 7).clamp(0, 255) as u8;
        }
    }
    out
}

fn encode_inter_y_mode(enc: &mut BoolEncoder, mode: IntraMode, probs: &[u8; 4]) {
    match mode {
        IntraMode::Dc => enc.write_bool(probs[0], false),
        IntraMode::V => {
            enc.write_bool(probs[0], true);
            enc.write_bool(probs[1], false);
        }
        IntraMode::H => {
            enc.write_bool(probs[0], true);
            enc.write_bool(probs[1], true);
            enc.write_bool(probs[2], false);
        }
        IntraMode::Tm => {
            enc.write_bool(probs[0], true);
            enc.write_bool(probs[1], true);
            enc.write_bool(probs[2], true);
            enc.write_bool(probs[3], false);
        }
    }
}

fn encode_inter_uv_mode(enc: &mut BoolEncoder, mode: IntraMode, probs: &[u8; 3]) {
    match mode {
        IntraMode::Dc => enc.write_bool(probs[0], false),
        IntraMode::V => {
            enc.write_bool(probs[0], true);
            enc.write_bool(probs[1], false);
        }
        IntraMode::H => {
            enc.write_bool(probs[0], true);
            enc.write_bool(probs[1], true);
            enc.write_bool(probs[2], false);
        }
        IntraMode::Tm => {
            enc.write_bool(probs[0], true);
            enc.write_bool(probs[1], true);
            enc.write_bool(probs[2], true);
        }
    }
}

/// Encode a single signed MV component (in quarter-luma-pixel units) per RFC 6386 Section 17.1.
fn encode_mv_component(enc: &mut BoolEncoder, val: i32, probs: &[u8; 19]) {
    let mag = val.unsigned_abs().min(1023);
    if mag < 8 {
        enc.write_bool(probs[0], false); // short
        if mag < 4 {
            enc.write_bool(probs[2], false);
            if mag < 2 {
                enc.write_bool(probs[3], false);
                enc.write_bool(probs[4], mag == 1);
            } else {
                enc.write_bool(probs[3], true);
                enc.write_bool(probs[5], mag == 3);
            }
        } else {
            enc.write_bool(probs[2], true);
            if mag < 6 {
                enc.write_bool(probs[6], false);
                enc.write_bool(probs[7], mag == 5);
            } else {
                enc.write_bool(probs[6], true);
                enc.write_bool(probs[8], mag == 7);
            }
        }
    } else {
        enc.write_bool(probs[0], true); // long
        for i in 0..3 {
            enc.write_bool(probs[9 + i], ((mag >> i) & 1) != 0);
        }
        for i in (4..10).rev() {
            enc.write_bool(probs[9 + i], ((mag >> i) & 1) != 0);
        }
        if (mag & 0x3F0) != 0 {
            enc.write_bool(probs[9 + 3], ((mag >> 3) & 1) != 0);
        }
    }
    if mag > 0 {
        enc.write_bool(probs[1], val < 0);
    }
}

/// RFC 6386 Section 15 in-loop deblocking filter (normal and simple modes).
#[allow(clippy::too_many_arguments)]
fn apply_loop_filter(
    y: &mut [u8],
    u: &mut [u8],
    v: &mut [u8],
    mb_cols: usize,
    mb_rows: usize,
    simple: bool,
    level: u8,
    sharpness: u8,
) {
    if level == 0 {
        return;
    }
    let coded_w = mb_cols * 16;
    let coded_cw = mb_cols * 8;
    let mut interior_limit = i32::from(level);
    if sharpness > 0 {
        interior_limit >>= if sharpness > 4 { 2 } else { 1 };
        let cap = 9 - i32::from(sharpness);
        if interior_limit > cap {
            interior_limit = cap;
        }
    }
    interior_limit = interior_limit.max(1);
    let mb_edge_limit = i32::from(level) * 2 + interior_limit + 4;
    let sub_edge_limit = i32::from(level) * 2 + interior_limit;
    let hev_thresh = if level >= 40 { 2 } else if level >= 15 { 1 } else { 0 };

    let clamp_s8 = |v: i32| v.clamp(-128, 127);
    let clamp_u8 = |v: i32| v.clamp(0, 255) as u8;

    let filter_simple_pair = |p1: u8, p0: u8, q0: u8, q1: u8, limit: i32| -> (u8, u8) {
        let ip1 = i32::from(p1);
        let ip0 = i32::from(p0);
        let iq0 = i32::from(q0);
        let iq1 = i32::from(q1);
        if (ip0 - iq0).abs() * 2 + ((ip1 - iq1).abs() >> 1) > limit {
            return (p0, q0);
        }
        let w = clamp_s8(clamp_s8(ip1 - iq1) + 3 * (iq0 - ip0));
        let f1 = clamp_s8(w + 4) >> 3;
        let f2 = clamp_s8(w + 3) >> 3;
        (clamp_u8(ip0 + f2), clamp_u8(iq0 - f1))
    };

    let filter_normal_edge = |vals: &mut [u8; 8], edge_limit: i32, is_mb_edge: bool| {
        let p3 = i32::from(vals[0]);
        let p2 = i32::from(vals[1]);
        let p1 = i32::from(vals[2]);
        let p0 = i32::from(vals[3]);
        let q0 = i32::from(vals[4]);
        let q1 = i32::from(vals[5]);
        let q2 = i32::from(vals[6]);
        let q3 = i32::from(vals[7]);
        let mask_ok = (p0 - q0).abs() * 2 + ((p1 - q1).abs() >> 1) <= edge_limit
            && (p3 - p2).abs() <= interior_limit
            && (p2 - p1).abs() <= interior_limit
            && (p1 - p0).abs() <= interior_limit
            && (q1 - q0).abs() <= interior_limit
            && (q2 - q1).abs() <= interior_limit
            && (q3 - q2).abs() <= interior_limit;
        if !mask_ok {
            return;
        }
        let hev = (p1 - p0).abs() > hev_thresh || (q1 - q0).abs() > hev_thresh;
        if is_mb_edge && !hev {
            let w = clamp_s8(clamp_s8(p1 - q1) + 3 * (q0 - p0));
            let a = (27 * w + 63) >> 7;
            vals[3] = clamp_u8(p0 + a);
            vals[4] = clamp_u8(q0 - a);
            let a = (18 * w + 63) >> 7;
            vals[2] = clamp_u8(p1 + a);
            vals[5] = clamp_u8(q1 - a);
            let a = (9 * w + 63) >> 7;
            vals[1] = clamp_u8(p2 + a);
            vals[6] = clamp_u8(q2 - a);
        } else {
            let w = clamp_s8((if hev { clamp_s8(p1 - q1) } else { 0 }) + 3 * (q0 - p0));
            let f1 = clamp_s8(w + 4) >> 3;
            let f2 = clamp_s8(w + 3) >> 3;
            vals[3] = clamp_u8(p0 + f2);
            vals[4] = clamp_u8(q0 - f1);
            if !hev {
                let a = (f1 + 1) >> 1;
                vals[2] = clamp_u8(p1 + a);
                vals[5] = clamp_u8(q1 - a);
            }
        }
    };

    for mb_y in 0..mb_rows {
        for mb_x in 0..mb_cols {
            let y0 = mb_y * 16;
            let x0 = mb_x * 16;
            // Vertical edges in luma (MB left edge + 3 interior 4x4 edges).
            for (sub, is_mb) in [(0usize, true), (4, false), (8, false), (12, false)] {
                if sub == 0 && mb_x == 0 {
                    continue;
                }
                let x = x0 + sub;
                let lim = if is_mb { mb_edge_limit } else { sub_edge_limit };
                for r in 0..16 {
                    let row_off = (y0 + r) * coded_w;
                    if simple {
                        let (np0, nq0) = filter_simple_pair(
                            y[row_off + x - 2],
                            y[row_off + x - 1],
                            y[row_off + x],
                            y[row_off + x + 1],
                            lim,
                        );
                        y[row_off + x - 1] = np0;
                        y[row_off + x] = nq0;
                    } else {
                        let mut v8 = [
                            y[row_off + x - 4],
                            y[row_off + x - 3],
                            y[row_off + x - 2],
                            y[row_off + x - 1],
                            y[row_off + x],
                            y[row_off + x + 1],
                            y[row_off + x + 2],
                            y[row_off + x + 3],
                        ];
                        filter_normal_edge(&mut v8, lim, is_mb);
                        y[row_off + x - 3..row_off + x + 3].copy_from_slice(&v8[1..7]);
                    }
                }
            }
            // Horizontal edges in luma.
            for (sub, is_mb) in [(0usize, true), (4, false), (8, false), (12, false)] {
                if sub == 0 && mb_y == 0 {
                    continue;
                }
                let ry = y0 + sub;
                let lim = if is_mb { mb_edge_limit } else { sub_edge_limit };
                for c in 0..16 {
                    let x = x0 + c;
                    if simple {
                        let (np0, nq0) = filter_simple_pair(
                            y[(ry - 2) * coded_w + x],
                            y[(ry - 1) * coded_w + x],
                            y[ry * coded_w + x],
                            y[(ry + 1) * coded_w + x],
                            lim,
                        );
                        y[(ry - 1) * coded_w + x] = np0;
                        y[ry * coded_w + x] = nq0;
                    } else {
                        let mut v8 = [
                            y[(ry - 4) * coded_w + x],
                            y[(ry - 3) * coded_w + x],
                            y[(ry - 2) * coded_w + x],
                            y[(ry - 1) * coded_w + x],
                            y[ry * coded_w + x],
                            y[(ry + 1) * coded_w + x],
                            y[(ry + 2) * coded_w + x],
                            y[(ry + 3) * coded_w + x],
                        ];
                        filter_normal_edge(&mut v8, lim, is_mb);
                        for k in 1..7 {
                            y[(ry + k - 4) * coded_w + x] = v8[k];
                        }
                    }
                }
            }

            if !simple {
                let cy0 = mb_y * 8;
                let cx0 = mb_x * 8;
                for plane in [&mut *u, &mut *v] {
                    for (sub, is_mb) in [(0usize, true), (4, false)] {
                        if sub == 0 && mb_x == 0 {
                            continue;
                        }
                        let x = cx0 + sub;
                        let lim = if is_mb { mb_edge_limit } else { sub_edge_limit };
                        for r in 0..8 {
                            let row_off = (cy0 + r) * coded_cw;
                            let mut v8 = [
                                plane[row_off + x - 4],
                                plane[row_off + x - 3],
                                plane[row_off + x - 2],
                                plane[row_off + x - 1],
                                plane[row_off + x],
                                plane[row_off + x + 1],
                                plane[row_off + x + 2],
                                plane[row_off + x + 3],
                            ];
                            filter_normal_edge(&mut v8, lim, is_mb);
                            plane[row_off + x - 3..row_off + x + 3].copy_from_slice(&v8[1..7]);
                        }
                    }
                    for (sub, is_mb) in [(0usize, true), (4, false)] {
                        if sub == 0 && mb_y == 0 {
                            continue;
                        }
                        let ry = cy0 + sub;
                        let lim = if is_mb { mb_edge_limit } else { sub_edge_limit };
                        for c in 0..8 {
                            let x = cx0 + c;
                            let mut v8 = [
                                plane[(ry - 4) * coded_cw + x],
                                plane[(ry - 3) * coded_cw + x],
                                plane[(ry - 2) * coded_cw + x],
                                plane[(ry - 1) * coded_cw + x],
                                plane[ry * coded_cw + x],
                                plane[(ry + 1) * coded_cw + x],
                                plane[(ry + 2) * coded_cw + x],
                                plane[(ry + 3) * coded_cw + x],
                            ];
                            filter_normal_edge(&mut v8, lim, is_mb);
                            for k in 1..7 {
                                plane[(ry + k - 4) * coded_cw + x] = v8[k];
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Decoded 8-bit 4:2:0 YCbCr picture produced by [`Vp8Decoder::decode_frame`]
/// or [`decode_vp8_keyframe`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedVp8Frame {
    pub width: usize,
    pub height: usize,
    pub is_keyframe: bool,
    pub show_frame: bool,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
}

/// RFC 6386 Section 7.3 binary arithmetic decoder paired with [`BoolEncoder`].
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
            return Err("VP8 boolean partition is truncated".into());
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
                let next = self.data.get(self.pos).copied().unwrap_or(0);
                self.pos = self.pos.saturating_add(1);
                self.value |= u32::from(next);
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
        let mag = self.read_literal(bits) as i32;
        if self.read_flag() { -mag } else { mag }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum YMode {
    Dc,
    V,
    H,
    Tm,
    BPred,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BMode {
    Dc,
    Tm,
    Ve,
    He,
    Ld,
    Rd,
    Vr,
    Vl,
    Hd,
    Hu,
}

fn decode_kf_y_mode(dec: &mut BoolDecoder<'_>) -> YMode {
    if !dec.read_bool(145) {
        return YMode::BPred;
    }
    if !dec.read_bool(156) {
        if !dec.read_bool(163) { YMode::Dc } else { YMode::V }
    } else if !dec.read_bool(128) {
        YMode::H
    } else {
        YMode::Tm
    }
}

fn decode_inter_y_mode(dec: &mut BoolDecoder<'_>, probs: &[u8; 4]) -> YMode {
    if !dec.read_bool(probs[0]) {
        YMode::Dc
    } else if !dec.read_bool(probs[1]) {
        YMode::V
    } else if !dec.read_bool(probs[2]) {
        YMode::H
    } else if !dec.read_bool(probs[3]) {
        YMode::Tm
    } else {
        YMode::BPred
    }
}

fn decode_uv_mode(dec: &mut BoolDecoder<'_>, probs: &[u8; 3]) -> IntraMode {
    if !dec.read_bool(probs[0]) {
        IntraMode::Dc
    } else if !dec.read_bool(probs[1]) {
        IntraMode::V
    } else if !dec.read_bool(probs[2]) {
        IntraMode::H
    } else {
        IntraMode::Tm
    }
}

fn decode_bmode(dec: &mut BoolDecoder<'_>, p: &[u8; 9]) -> BMode {
    if !dec.read_bool(p[0]) {
        return BMode::Dc;
    }
    if !dec.read_bool(p[1]) {
        return BMode::Tm;
    }
    if !dec.read_bool(p[2]) {
        return BMode::Ve;
    }
    if !dec.read_bool(p[3]) {
        if !dec.read_bool(p[4]) {
            BMode::He
        } else if !dec.read_bool(p[5]) {
            BMode::Rd
        } else {
            BMode::Vr
        }
    } else if !dec.read_bool(p[6]) {
        BMode::Ld
    } else if !dec.read_bool(p[7]) {
        BMode::Vl
    } else if !dec.read_bool(p[8]) {
        BMode::Hd
    } else {
        BMode::Hu
    }
}

/// Predict one 4x4 intra subblock per RFC 6386 Section 12.3.
fn predict_4x4_intra(
    mode: BMode,
    above: &[u8; 8], // A[0..4] + above-right E..H[4..8]
    left: &[u8; 4],
    above_left: u8,
) -> [[u8; 4]; 4] {
    let avg2 = |a: u8, b: u8| ((u16::from(a) + u16::from(b) + 1) >> 1) as u8;
    let avg3 = |a: u8, b: u8, c: u8| ((u16::from(a) + 2 * u16::from(b) + u16::from(c) + 2) >> 2) as u8;
    let mut out = [[128u8; 4]; 4];
    match mode {
        BMode::Dc => {
            let sum: u32 = above[..4].iter().chain(left.iter()).map(|&v| u32::from(v)).sum();
            let dc = ((sum + 4) >> 3) as u8;
            for row in &mut out {
                row.fill(dc);
            }
        }
        BMode::Tm => {
            let p = i32::from(above_left);
            for r in 0..4 {
                for c in 0..4 {
                    out[r][c] = (i32::from(left[r]) + i32::from(above[c]) - p).clamp(0, 255) as u8;
                }
            }
        }
        BMode::Ve => {
            let v = [
                avg3(above_left, above[0], above[1]),
                avg3(above[0], above[1], above[2]),
                avg3(above[1], above[2], above[3]),
                avg3(above[2], above[3], above[4]),
            ];
            for row in &mut out {
                *row = v;
            }
        }
        BMode::He => {
            let h = [
                avg3(above_left, left[0], left[1]),
                avg3(left[0], left[1], left[2]),
                avg3(left[1], left[2], left[3]),
                avg3(left[2], left[3], left[3]),
            ];
            for r in 0..4 {
                out[r].fill(h[r]);
            }
        }
        BMode::Ld => {
            let d = [
                avg3(above[0], above[1], above[2]),
                avg3(above[1], above[2], above[3]),
                avg3(above[2], above[3], above[4]),
                avg3(above[3], above[4], above[5]),
                avg3(above[4], above[5], above[6]),
                avg3(above[5], above[6], above[7]),
                avg3(above[6], above[7], above[7]),
            ];
            for r in 0..4 {
                for c in 0..4 {
                    out[r][c] = d[r + c];
                }
            }
        }
        BMode::Rd => {
            let e = [left[3], left[2], left[1], left[0], above_left, above[0], above[1], above[2], above[3]];
            for r in 0..4 {
                for c in 0..4 {
                    let idx = 4 + c - r;
                    out[r][c] = avg3(e[idx - 1], e[idx], e[idx + 1]);
                }
            }
        }
        BMode::Vr => {
            let e = [left[3], left[2], left[1], left[0], above_left, above[0], above[1], above[2], above[3]];
            out[0][0] = avg2(e[4], e[5]);
            out[0][1] = avg2(e[5], e[6]);
            out[0][2] = avg2(e[6], e[7]);
            out[0][3] = avg2(e[7], e[8]);
            out[1][0] = avg3(e[3], e[4], e[5]);
            out[1][1] = avg3(e[4], e[5], e[6]);
            out[1][2] = avg3(e[5], e[6], e[7]);
            out[1][3] = avg3(e[6], e[7], e[8]);
            out[2][0] = avg3(e[2], e[3], e[4]);
            out[2][1] = out[0][0];
            out[2][2] = out[0][1];
            out[2][3] = out[0][2];
            out[3][0] = avg3(e[1], e[2], e[3]);
            out[3][1] = out[1][0];
            out[3][2] = out[1][1];
            out[3][3] = out[1][2];
        }
        BMode::Vl => {
            let a = above;
            out[0][0] = avg2(a[0], a[1]);
            out[0][1] = avg2(a[1], a[2]);
            out[0][2] = avg2(a[2], a[3]);
            out[0][3] = avg2(a[3], a[4]);
            out[1][0] = avg3(a[0], a[1], a[2]);
            out[1][1] = avg3(a[1], a[2], a[3]);
            out[1][2] = avg3(a[2], a[3], a[4]);
            out[1][3] = avg3(a[3], a[4], a[5]);
            out[2][0] = out[0][1];
            out[2][1] = out[0][2];
            out[2][2] = out[0][3];
            out[2][3] = avg2(a[4], a[5]);
            out[3][0] = out[1][1];
            out[3][1] = out[1][2];
            out[3][2] = out[1][3];
            out[3][3] = avg3(a[4], a[5], a[6]);
        }
        BMode::Hd => {
            let e = [left[3], left[2], left[1], left[0], above_left, above[0], above[1], above[2], above[3]];
            out[0][0] = avg2(e[3], e[4]);
            out[0][1] = avg3(e[3], e[4], e[5]);
            out[0][2] = avg3(e[4], e[5], e[6]);
            out[0][3] = avg3(e[5], e[6], e[7]);
            out[1][0] = avg2(e[2], e[3]);
            out[1][1] = avg3(e[2], e[3], e[4]);
            out[1][2] = out[0][0];
            out[1][3] = out[0][1];
            out[2][0] = avg2(e[1], e[2]);
            out[2][1] = avg3(e[1], e[2], e[3]);
            out[2][2] = out[1][0];
            out[2][3] = out[1][1];
            out[3][0] = avg2(e[0], e[1]);
            out[3][1] = avg3(e[0], e[1], e[2]);
            out[3][2] = out[2][0];
            out[3][3] = out[2][1];
        }
        BMode::Hu => {
            let l = left;
            out[0][0] = avg2(l[0], l[1]);
            out[0][1] = avg3(l[0], l[1], l[2]);
            out[0][2] = avg2(l[1], l[2]);
            out[0][3] = avg3(l[1], l[2], l[3]);
            out[1][0] = out[0][2];
            out[1][1] = out[0][3];
            out[1][2] = avg2(l[2], l[3]);
            out[1][3] = avg3(l[2], l[3], l[3]);
            out[2][0] = out[1][2];
            out[2][1] = out[1][3];
            out[2][2] = l[3];
            out[2][3] = l[3];
            out[3] = [l[3]; 4];
        }
    }
    out
}

/// Decode one signed MV component (returned in eighth-luma-pixel units) per RFC 6386 Section 17.1.
fn decode_mv_component(dec: &mut BoolDecoder<'_>, probs: &[u8; 19]) -> i16 {
    let mut x = if dec.read_bool(probs[0]) {
        let mut mag = 0i32;
        for i in 0..3 {
            if dec.read_bool(probs[9 + i]) {
                mag |= 1 << i;
            }
        }
        for i in (4..10).rev() {
            if dec.read_bool(probs[9 + i]) {
                mag |= 1 << i;
            }
        }
        if (mag & 0x3F0) == 0 || dec.read_bool(probs[9 + 3]) {
            mag |= 8;
        }
        mag
    } else if !dec.read_bool(probs[2]) {
        if !dec.read_bool(probs[3]) {
            i32::from(dec.read_bool(probs[4]))
        } else {
            2 + i32::from(dec.read_bool(probs[5]))
        }
    } else if !dec.read_bool(probs[6]) {
        4 + i32::from(dec.read_bool(probs[7]))
    } else {
        6 + i32::from(dec.read_bool(probs[8]))
    };
    if x != 0 && dec.read_bool(probs[1]) {
        x = -x;
    }
    (x << 1) as i16
}

fn decode_mv(dec: &mut BoolDecoder<'_>, mv_probs: &[[u8; 19]; 2]) -> Mv {
    Mv {
        row: decode_mv_component(dec, &mv_probs[0]),
        col: decode_mv_component(dec, &mv_probs[1]),
    }
}

fn decode_extra_bits(dec: &mut BoolDecoder<'_>, probs: &[u8]) -> u32 {
    let mut val = 0u32;
    for &prob in probs {
        val = (val << 1) | u32::from(dec.read_bool(prob));
    }
    val
}

fn decode_coeff_block(
    dec: &mut BoolDecoder<'_>,
    coeff_probs: &[[[[u8; 11]; 3]; 8]; 4],
    plane_type: usize,
    first_coeff: usize,
    initial_ctx: usize,
) -> ([i32; 16], u8) {
    let mut qcoeffs = [0i32; 16];
    let mut ctx = initial_ctx;
    let mut prev_zero = false;
    let mut has_nz = 0u8;

    for pos in first_coeff..16 {
        let probs = &coeff_probs[plane_type][COEFF_BANDS[pos]][ctx];
        if !prev_zero && !dec.read_bool(probs[0]) {
            break;
        }
        if !dec.read_bool(probs[1]) {
            ctx = 0;
            prev_zero = true;
            continue;
        }
        let mag: u32 = if !dec.read_bool(probs[2]) {
            ctx = 1;
            1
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
        let sign = dec.read_flag();
        qcoeffs[ZIGZAG[pos]] = if sign { -(mag as i32) } else { mag as i32 };
        has_nz = 1;
        prev_zero = false;
    }

    (qcoeffs, has_nz)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InterMbMode {
    ZeroMv,
    NearestMv,
    NearMv,
    NewMv,
    SplitMv,
}

fn decode_inter_mb_mode(dec: &mut BoolDecoder<'_>, probs: [u8; 4]) -> InterMbMode {
    if !dec.read_bool(probs[0]) {
        InterMbMode::ZeroMv
    } else if !dec.read_bool(probs[1]) {
        InterMbMode::NearestMv
    } else if !dec.read_bool(probs[2]) {
        InterMbMode::NearMv
    } else if !dec.read_bool(probs[3]) {
        InterMbMode::NewMv
    } else {
        InterMbMode::SplitMv
    }
}

/// Stateful RFC 6386 VP8 decoder supporting both keyframes and interframes
/// with Last/Golden/AltRef reference buffers, subpixel motion compensation,
/// multi-partition DCT streams, segmentation, and in-loop deblocking.
pub struct Vp8Decoder {
    width: usize,
    height: usize,
    last: Option<Vp8Planes>,
    golden: Option<Vp8Planes>,
    altref: Option<Vp8Planes>,
    coeff_probs: [[[[u8; 11]; 3]; 8]; 4],
    mv_probs: [[u8; 19]; 2],
    ymode_probs: [u8; 4],
    uvmode_probs: [u8; 3],
    segmentation_enabled: bool,
    segment_abs_mode: bool,
    seg_quant: [i32; 4],
    seg_lf: [i32; 4],
    seg_tree_probs: [u8; 3],
    seg_map: Vec<u8>,
    mode_ref_lf_delta_enabled: bool,
    ref_lf_deltas: [i32; 4],
    mode_lf_deltas: [i32; 4],
}

impl Default for Vp8Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Vp8Decoder {
    pub fn new() -> Self {
        Self {
            width: 0,
            height: 0,
            last: None,
            golden: None,
            altref: None,
            coeff_probs: DEFAULT_COEFF_PROBS,
            mv_probs: DEFAULT_MV_PROBS,
            ymode_probs: DEFAULT_YMODE_PROBS,
            uvmode_probs: DEFAULT_UVMODE_PROBS,
            segmentation_enabled: false,
            segment_abs_mode: false,
            seg_quant: [0; 4],
            seg_lf: [0; 4],
            seg_tree_probs: [255; 3],
            seg_map: Vec::new(),
            mode_ref_lf_delta_enabled: false,
            ref_lf_deltas: [0; 4],
            mode_lf_deltas: [0; 4],
        }
    }

    /// Decode one VP8 packet (keyframe or interframe) and update internal reference state.
    pub fn decode_frame(&mut self, frame: &[u8]) -> Result<DecodedVp8Frame, String> {
        if frame.len() < 3 {
            return Err("VP8 frame is shorter than the 3-byte frame tag".into());
        }
        let tag = u32::from(frame[0]) | (u32::from(frame[1]) << 8) | (u32::from(frame[2]) << 16);
        let is_keyframe = (tag & 1) == 0;
        let version = (tag >> 1) & 7;
        let show_frame = ((tag >> 4) & 1) != 0;
        let part0_len = (tag >> 5) as usize;

        let part0_start = if is_keyframe {
            if frame.len() < 10 {
                return Err("VP8 keyframe is shorter than the 10-byte keyframe header".into());
            }
            if &frame[3..6] != &[0x9D, 0x01, 0x2A] {
                return Err("VP8 keyframe start code 0x9D 0x01 0x2A is missing".into());
            }
            let raw_w = u16::from_le_bytes([frame[6], frame[7]]);
            let raw_h = u16::from_le_bytes([frame[8], frame[9]]);
            let width = usize::from(raw_w & 0x3FFF);
            let height = usize::from(raw_h & 0x3FFF);
            if width < 2 || height < 2 || width % 2 != 0 || height % 2 != 0 {
                return Err(format!("VP8 keyframe carries invalid dimensions {width}x{height}"));
            }
            self.width = width;
            self.height = height;
            self.coeff_probs = DEFAULT_COEFF_PROBS;
            self.mv_probs = DEFAULT_MV_PROBS;
            self.ymode_probs = DEFAULT_YMODE_PROBS;
            self.uvmode_probs = DEFAULT_UVMODE_PROBS;
            self.segmentation_enabled = false;
            self.segment_abs_mode = false;
            self.seg_quant = [0; 4];
            self.seg_lf = [0; 4];
            self.seg_tree_probs = [255; 3];
            self.mode_ref_lf_delta_enabled = false;
            self.ref_lf_deltas = [0; 4];
            self.mode_lf_deltas = [0; 4];
            10usize
        } else {
            if self.width == 0 || self.height == 0 || self.last.is_none() {
                return Err("VP8 interframe arrived before any keyframe established reference planes".into());
            }
            3usize
        };

        let width = self.width;
        let height = self.height;
        let mb_cols = width.div_ceil(16);
        let mb_rows = height.div_ceil(16);
        let coded_w = mb_cols * 16;
        let coded_h = mb_rows * 16;
        let coded_cw = mb_cols * 8;
        let coded_ch = mb_rows * 8;
        if self.seg_map.len() != mb_cols * mb_rows {
            self.seg_map = vec![0u8; mb_cols * mb_rows];
        }

        let part0_end = part0_start
            .checked_add(part0_len)
            .ok_or("VP8 partition 0 length overflow")?;
        if part0_end >= frame.len() {
            return Err("VP8 frame ends before DCT token partition".into());
        }

        let mut p0 = BoolDecoder::new(&frame[part0_start..part0_end])?;
        if is_keyframe {
            let _color_space = p0.read_flag();
            let _clamping_type = p0.read_flag();
        }

        let mut update_seg_map = false;
        let seg_enabled = p0.read_flag();
        self.segmentation_enabled = seg_enabled;
        if seg_enabled {
            update_seg_map = p0.read_flag();
            let update_seg_data = p0.read_flag();
            if update_seg_data {
                self.segment_abs_mode = p0.read_flag();
                for q in &mut self.seg_quant {
                    *q = if p0.read_flag() { p0.read_signed_literal(7) } else { 0 };
                }
                for lf in &mut self.seg_lf {
                    *lf = if p0.read_flag() { p0.read_signed_literal(6) } else { 0 };
                }
            }
            if update_seg_map {
                for sp in &mut self.seg_tree_probs {
                    *sp = if p0.read_flag() { p0.read_literal(8) as u8 } else { 255 };
                }
            }
        }

        let filter_simple = p0.read_flag();
        let loop_filter_level = p0.read_literal(6) as u8;
        let sharpness_level = p0.read_literal(3) as u8;
        self.mode_ref_lf_delta_enabled = p0.read_flag();
        if self.mode_ref_lf_delta_enabled && p0.read_flag() {
            for d in &mut self.ref_lf_deltas {
                if p0.read_flag() {
                    *d = p0.read_signed_literal(6);
                }
            }
            for d in &mut self.mode_lf_deltas {
                if p0.read_flag() {
                    *d = p0.read_signed_literal(6);
                }
            }
        }

        let log2_partitions = p0.read_literal(2) as usize;
        let num_partitions = 1usize << log2_partitions;
        let y_ac_qi = p0.read_literal(7) as i32;
        let y_dc_delta = if p0.read_flag() { p0.read_signed_literal(4) } else { 0 };
        let y2_dc_delta = if p0.read_flag() { p0.read_signed_literal(4) } else { 0 };
        let y2_ac_delta = if p0.read_flag() { p0.read_signed_literal(4) } else { 0 };
        let uv_dc_delta = if p0.read_flag() { p0.read_signed_literal(4) } else { 0 };
        let uv_ac_delta = if p0.read_flag() { p0.read_signed_literal(4) } else { 0 };

        let (
            refresh_golden,
            refresh_altref,
            copy_to_golden,
            copy_to_altref,
            sign_bias_golden,
            sign_bias_altref,
            refresh_entropy_probs,
            refresh_last,
        ) = if is_keyframe {
            let refresh_ent = p0.read_flag();
            (true, true, 0u32, 0u32, false, false, refresh_ent, true)
        } else {
            let rg = p0.read_flag();
            let ra = p0.read_flag();
            let cg = if !rg { p0.read_literal(2) } else { 0 };
            let ca = if !ra { p0.read_literal(2) } else { 0 };
            let sbg = p0.read_flag();
            let sba = p0.read_flag();
            let re = p0.read_flag();
            let rl = p0.read_flag();
            (rg, ra, cg, ca, sbg, sba, re, rl)
        };

        let saved_entropy = if !refresh_entropy_probs {
            Some((self.coeff_probs, self.mv_probs, self.ymode_probs, self.uvmode_probs))
        } else {
            None
        };

        for (p_idx, plane) in COEFF_UPDATE_PROBS.iter().enumerate() {
            for (b_idx, band) in plane.iter().enumerate() {
                for (c_idx, ctx) in band.iter().enumerate() {
                    for (t_idx, &upd_prob) in ctx.iter().enumerate() {
                        if p0.read_bool(upd_prob) {
                            self.coeff_probs[p_idx][b_idx][c_idx][t_idx] = p0.read_literal(8) as u8;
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

        let (prob_intra, prob_last, prob_golden) = if is_keyframe {
            (0u8, 0u8, 0u8)
        } else {
            let pi = p0.read_literal(8) as u8;
            let pl = p0.read_literal(8) as u8;
            let pg = p0.read_literal(8) as u8;
            if p0.read_flag() {
                for p in &mut self.ymode_probs {
                    *p = p0.read_literal(8) as u8;
                }
            }
            if p0.read_flag() {
                for p in &mut self.uvmode_probs {
                    *p = p0.read_literal(8) as u8;
                }
            }
            for comp in 0..2 {
                for j in 0..19 {
                    if p0.read_bool(MV_UPDATE_PROBS[comp][j]) {
                        let v = (p0.read_literal(7) << 1) as u8;
                        self.mv_probs[comp][j] = if v == 0 { 1 } else { v };
                    }
                }
            }
            (pi, pl, pg)
        };

        // Slice multi-partition DCT token streams.
        let size_table_bytes = (num_partitions - 1) * 3;
        if part0_end + size_table_bytes >= frame.len() {
            return Err("VP8 DCT partition size table is truncated".into());
        }
        let mut dct_decoders = Vec::with_capacity(num_partitions);
        let mut cursor = part0_end + size_table_bytes;
        for part_idx in 0..num_partitions {
            let end = if part_idx + 1 < num_partitions {
                let off = part0_end + part_idx * 3;
                let plen = usize::from(frame[off])
                    | (usize::from(frame[off + 1]) << 8)
                    | (usize::from(frame[off + 2]) << 16);
                let next = cursor.checked_add(plen).ok_or("VP8 DCT partition length overflow")?;
                if next > frame.len() {
                    return Err("VP8 DCT partition extends past end of packet".into());
                }
                next
            } else {
                frame.len()
            };
            dct_decoders.push(BoolDecoder::new(&frame[cursor..end])?);
            cursor = end;
        }

        let mut rec_y = vec![128u8; coded_w * coded_h];
        let mut rec_u = vec![128u8; coded_cw * coded_ch];
        let mut rec_v = vec![128u8; coded_cw * coded_ch];

        let mut above_y2 = vec![0u8; mb_cols];
        let mut above_y = vec![0u8; mb_cols * 4];
        let mut above_u = vec![0u8; mb_cols * 2];
        let mut above_v = vec![0u8; mb_cols * 2];
        let mut mb_info = vec![MbRecord::default(); mb_cols * mb_rows];
        let mut sub_mvs_all = vec![[Mv::ZERO; 16]; mb_cols * mb_rows];

        let bilinear = version == 1 || version == 2;
        let full_pel_only = version == 3;

        for mb_y in 0..mb_rows {
            let p1 = &mut dct_decoders[mb_y & (num_partitions - 1)];
            let mut left_y2 = 0u8;
            let mut left_y = [0u8; 4];
            let mut left_u = [0u8; 2];
            let mut left_v = [0u8; 2];

            for mb_x in 0..mb_cols {
                let mb_idx = mb_y * mb_cols + mb_x;
                let seg_id = if self.segmentation_enabled {
                    if update_seg_map {
                        let s = if !p0.read_bool(self.seg_tree_probs[0]) {
                            u8::from(p0.read_bool(self.seg_tree_probs[1]))
                        } else {
                            2 + u8::from(p0.read_bool(self.seg_tree_probs[2]))
                        };
                        self.seg_map[mb_idx] = s;
                        s as usize
                    } else {
                        self.seg_map[mb_idx] as usize
                    }
                } else {
                    0
                };

                let base_qi = if self.segmentation_enabled {
                    if self.segment_abs_mode {
                        self.seg_quant[seg_id]
                    } else {
                        y_ac_qi + self.seg_quant[seg_id]
                    }
                } else {
                    y_ac_qi
                };
                let clamp_q = |delta: i32| -> usize { (base_qi + delta).clamp(0, 127) as usize };
                let y1_dc_q = DC_QLOOKUP[clamp_q(y_dc_delta)];
                let y1_ac_q = AC_QLOOKUP[clamp_q(0)];
                let y2_dc_q = DC_QLOOKUP[clamp_q(y2_dc_delta)] * 2;
                let y2_ac_q = (AC_QLOOKUP[clamp_q(y2_ac_delta)] * 155 / 100).max(8);
                let uv_dc_q = DC_QLOOKUP[clamp_q(uv_dc_delta)].min(132);
                let uv_ac_q = AC_QLOOKUP[clamp_q(uv_ac_delta)];

                let skip = mb_no_skip_coeff && p0.read_bool(prob_skip_false);

                let y0 = mb_y * 16;
                let x0 = mb_x * 16;
                let cy0 = mb_y * 8;
                let cx0 = mb_x * 8;
                let has_above = mb_y > 0;
                let has_left = mb_x > 0;

                let is_inter = !is_keyframe && p0.read_bool(prob_intra);

                if !is_inter {
                    let y_mode = if is_keyframe {
                        decode_kf_y_mode(&mut p0)
                    } else {
                        decode_inter_y_mode(&mut p0, &self.ymode_probs)
                    };
                    let bmodes = if y_mode == YMode::BPred {
                        let mut bm = [BMode::Dc; 16];
                        for slot in &mut bm {
                            *slot = decode_bmode(&mut p0, &INTER_BMODE_PROBS);
                        }
                        Some(bm)
                    } else {
                        None
                    };
                    let uv_mode = if is_keyframe {
                        decode_uv_mode(&mut p0, &[142, 114, 183])
                    } else {
                        decode_uv_mode(&mut p0, &self.uvmode_probs)
                    };
                    mb_info[mb_idx] = MbRecord::default();
                    sub_mvs_all[mb_idx] = [Mv::ZERO; 16];

                    let mut above_row_u = [127u8; 8];
                    let mut above_row_v = [127u8; 8];
                    if has_above {
                        above_row_u.copy_from_slice(&rec_u[(cy0 - 1) * coded_cw + cx0..(cy0 - 1) * coded_cw + cx0 + 8]);
                        above_row_v.copy_from_slice(&rec_v[(cy0 - 1) * coded_cw + cx0..(cy0 - 1) * coded_cw + cx0 + 8]);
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
                        (rec_u[(cy0 - 1) * coded_cw + (cx0 - 1)], rec_v[(cy0 - 1) * coded_cw + (cx0 - 1)])
                    };
                    let pred_u = predict_intra(uv_mode, has_above, has_left, &above_row_u, &left_col_u, above_left_u);
                    let pred_v = predict_intra(uv_mode, has_above, has_left, &above_row_v, &left_col_v, above_left_v);

                    if let Some(bm) = bmodes {
                        // 4x4 B_PRED luma: no Y2 block, plane_type = 3 starting at coeff 0.
                        for by in 0..4 {
                            for bx in 0..4 {
                                let idx = by * 4 + bx;
                                let sx = x0 + bx * 4;
                                let sy = y0 + by * 4;
                                let mut ab = [127u8; 8];
                                if sy > 0 {
                                    for c in 0..8 {
                                        let rx = (sx + c).min(coded_w - 1);
                                        ab[c] = rec_y[(sy - 1) * coded_w + rx];
                                    }
                                }
                                let mut lf = [129u8; 4];
                                if sx > 0 {
                                    for r in 0..4 {
                                        lf[r] = rec_y[(sy + r) * coded_w + (sx - 1)];
                                    }
                                }
                                let al = if sy == 0 { 127 } else if sx == 0 { 129 } else { rec_y[(sy - 1) * coded_w + (sx - 1)] };
                                let pred4 = predict_4x4_intra(bm[idx], &ab, &lf, al);
                                let residual = if skip {
                                    above_y[mb_x * 4 + bx] = 0;
                                    left_y[by] = 0;
                                    [0i32; 16]
                                } else {
                                    let ctx = usize::from(above_y[mb_x * 4 + bx] + left_y[by]);
                                    let (q4, nz) = decode_coeff_block(p1, &self.coeff_probs, 3, 0, ctx);
                                    above_y[mb_x * 4 + bx] = nz;
                                    left_y[by] = nz;
                                    let mut dq = [0i32; 16];
                                    dq[0] = q4[0] * y1_dc_q;
                                    for i in 1..16 {
                                        dq[i] = q4[i] * y1_ac_q;
                                    }
                                    idct4x4(&dq)
                                };
                                for r in 0..4 {
                                    for c in 0..4 {
                                        rec_y[(sy + r) * coded_w + (sx + c)] =
                                            (i32::from(pred4[r][c]) + residual[r * 4 + c]).clamp(0, 255) as u8;
                                    }
                                }
                            }
                        }
                        decode_chroma_blocks(
                            p1,
                            &self.coeff_probs,
                            skip,
                            mb_x,
                            cx0,
                            cy0,
                            coded_cw,
                            uv_dc_q,
                            uv_ac_q,
                            &pred_u,
                            &pred_v,
                            &mut rec_u,
                            &mut rec_v,
                            &mut above_u,
                            &mut left_u,
                            &mut above_v,
                            &mut left_v,
                        );
                    } else {
                        let intra_y = match y_mode {
                            YMode::Dc => IntraMode::Dc,
                            YMode::V => IntraMode::V,
                            YMode::H => IntraMode::H,
                            YMode::Tm | YMode::BPred => IntraMode::Tm,
                        };
                        let mut above_row_y = [127u8; 16];
                        if has_above {
                            above_row_y.copy_from_slice(&rec_y[(y0 - 1) * coded_w + x0..(y0 - 1) * coded_w + x0 + 16]);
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
                        let pred_y = predict_intra(intra_y, has_above, has_left, &above_row_y, &left_col_y, above_left_y);
                        decode_mb_y2_y1_uv(
                            p1,
                            &self.coeff_probs,
                            skip,
                            mb_x,
                            x0,
                            y0,
                            cx0,
                            cy0,
                            coded_w,
                            coded_cw,
                            y1_ac_q,
                            y2_dc_q,
                            y2_ac_q,
                            uv_dc_q,
                            uv_ac_q,
                            &pred_y,
                            &pred_u,
                            &pred_v,
                            &mut rec_y,
                            &mut rec_u,
                            &mut rec_v,
                            &mut above_y2,
                            &mut left_y2,
                            &mut above_y,
                            &mut left_y,
                            &mut above_u,
                            &mut left_u,
                            &mut above_v,
                            &mut left_v,
                        );
                    }
                } else {
                    // Inter macroblock: select reference frame, resolve MVs, compensate, add residual.
                    let rf = if !p0.read_bool(prob_last) {
                        RefFrame::Last
                    } else if !p0.read_bool(prob_golden) {
                        RefFrame::Golden
                    } else {
                        RefFrame::AltRef
                    };
                    let ref_planes = match rf {
                        RefFrame::Last => self.last.as_ref(),
                        RefFrame::Golden => self.golden.as_ref().or(self.last.as_ref()),
                        RefFrame::AltRef => self.altref.as_ref().or(self.last.as_ref()),
                        RefFrame::Intra => self.last.as_ref(),
                    }
                    .ok_or("VP8 reference frame buffer missing")?;

                    let near = find_near_mvs(
                        &mb_info,
                        mb_cols,
                        mb_rows,
                        mb_x,
                        mb_y,
                        rf,
                        sign_bias_golden,
                        sign_bias_altref,
                    );
                    let mode = decode_inter_mb_mode(&mut p0, near.mode_probs());
                    let quant_mv = |mv: Mv| -> Mv {
                        if full_pel_only {
                            Mv {
                                row: (mv.row / 8) * 8,
                                col: (mv.col / 8) * 8,
                            }
                        } else {
                            mv
                        }
                    };

                    if mode == InterMbMode::SplitMv {
                        let partitions: &[&[usize]] = if !p0.read_bool(MBSPLIT_PROBS[0]) {
                            &SPLIT_PARTITIONS_8X8
                        } else if !p0.read_bool(MBSPLIT_PROBS[1]) {
                            &SPLIT_PARTITIONS_16X8
                        } else if !p0.read_bool(MBSPLIT_PROBS[2]) {
                            &SPLIT_PARTITIONS_8X16
                        } else {
                            &SPLIT_PARTITIONS_4X4
                        };
                        let mut sub_mvs = [Mv::ZERO; 16];
                        for part in partitions {
                            let first = part[0];
                            let bx = first & 3;
                            let by = first >> 2;
                            let left_mv = if bx > 0 {
                                sub_mvs[by * 4 + (bx - 1)]
                            } else if mb_x > 0 {
                                sub_mvs_all[mb_y * mb_cols + (mb_x - 1)][by * 4 + 3]
                            } else {
                                Mv::ZERO
                            };
                            let above_mv = if by > 0 {
                                sub_mvs[(by - 1) * 4 + bx]
                            } else if mb_y > 0 {
                                sub_mvs_all[(mb_y - 1) * mb_cols + mb_x][12 + bx]
                            } else {
                                Mv::ZERO
                            };
                            let ctx = match (left_mv == Mv::ZERO, above_mv == Mv::ZERO) {
                                (true, true) => 0,
                                (false, true) => 1,
                                (true, false) => 2,
                                (false, false) if left_mv == above_mv => 3,
                                (false, false) => 4,
                            };
                            let sp = &SUB_MV_REF_PROBS[ctx];
                            let mv = if !p0.read_bool(sp[0]) {
                                left_mv
                            } else if !p0.read_bool(sp[1]) {
                                above_mv
                            } else if !p0.read_bool(sp[2]) {
                                Mv::ZERO
                            } else {
                                let d = decode_mv(&mut p0, &self.mv_probs);
                                Mv {
                                    row: near.best.row.saturating_add(d.row),
                                    col: near.best.col.saturating_add(d.col),
                                }
                            };
                            let mv = quant_mv(mv);
                            for &sb in *part {
                                sub_mvs[sb] = mv;
                            }
                        }
                        sub_mvs_all[mb_idx] = sub_mvs;
                        mb_info[mb_idx] = MbRecord {
                            ref_frame: rf,
                            is_split: true,
                            mv: sub_mvs[15],
                        };

                        // SPLITMV has no Y2 block: 16 4x4 luma blocks use plane_type = 3, first_coeff = 0.
                        for by in 0..4 {
                            for bx in 0..4 {
                                let idx = by * 4 + bx;
                                let pred4 = predict_inter_block::<4>(
                                    &ref_planes.y,
                                    coded_w,
                                    coded_h,
                                    (x0 + bx * 4) as i32,
                                    (y0 + by * 4) as i32,
                                    sub_mvs[idx],
                                    bilinear,
                                    true,
                                );
                                let residual = if skip {
                                    above_y[mb_x * 4 + bx] = 0;
                                    left_y[by] = 0;
                                    [0i32; 16]
                                } else {
                                    let ctx = usize::from(above_y[mb_x * 4 + bx] + left_y[by]);
                                    let (q4, nz) = decode_coeff_block(p1, &self.coeff_probs, 3, 0, ctx);
                                    above_y[mb_x * 4 + bx] = nz;
                                    left_y[by] = nz;
                                    let mut dq = [0i32; 16];
                                    dq[0] = q4[0] * y1_dc_q;
                                    for i in 1..16 {
                                        dq[i] = q4[i] * y1_ac_q;
                                    }
                                    idct4x4(&dq)
                                };
                                for r in 0..4 {
                                    for c in 0..4 {
                                        rec_y[(y0 + by * 4 + r) * coded_w + (x0 + bx * 4 + c)] =
                                            (i32::from(pred4[r][c]) + residual[r * 4 + c]).clamp(0, 255) as u8;
                                    }
                                }
                            }
                        }

                        // Chroma 4x4 blocks average the 4 co-located luma subblock MVs.
                        let mut pred_u = [[128u8; 8]; 8];
                        let mut pred_v = [[128u8; 8]; 8];
                        for by in 0..2 {
                            for bx in 0..2 {
                                let ids = [
                                    (by * 2) * 4 + (bx * 2),
                                    (by * 2) * 4 + (bx * 2 + 1),
                                    (by * 2 + 1) * 4 + (bx * 2),
                                    (by * 2 + 1) * 4 + (bx * 2 + 1),
                                ];
                                let sum_r: i32 = ids.iter().map(|&i| i32::from(sub_mvs[i].row)).sum();
                                let sum_c: i32 = ids.iter().map(|&i| i32::from(sub_mvs[i].col)).sum();
                                let avg8 = |s: i32| -> i16 {
                                    if s >= 0 { ((s + 4) >> 3) as i16 } else { -((-s + 4) >> 3) as i16 }
                                };
                                let cmv = Mv {
                                    row: avg8(sum_r),
                                    col: avg8(sum_c),
                                };
                                let pu4 = predict_inter_block::<4>(
                                    &ref_planes.u,
                                    coded_cw,
                                    coded_ch,
                                    (cx0 + bx * 4) as i32,
                                    (cy0 + by * 4) as i32,
                                    cmv,
                                    bilinear,
                                    false,
                                );
                                let pv4 = predict_inter_block::<4>(
                                    &ref_planes.v,
                                    coded_cw,
                                    coded_ch,
                                    (cx0 + bx * 4) as i32,
                                    (cy0 + by * 4) as i32,
                                    cmv,
                                    bilinear,
                                    false,
                                );
                                for r in 0..4 {
                                    for c in 0..4 {
                                        pred_u[by * 4 + r][bx * 4 + c] = pu4[r][c];
                                        pred_v[by * 4 + r][bx * 4 + c] = pv4[r][c];
                                    }
                                }
                            }
                        }
                        decode_chroma_blocks(
                            p1,
                            &self.coeff_probs,
                            skip,
                            mb_x,
                            cx0,
                            cy0,
                            coded_cw,
                            uv_dc_q,
                            uv_ac_q,
                            &pred_u,
                            &pred_v,
                            &mut rec_u,
                            &mut rec_v,
                            &mut above_u,
                            &mut left_u,
                            &mut above_v,
                            &mut left_v,
                        );
                    } else {
                        let mv = quant_mv(match mode {
                            InterMbMode::ZeroMv => Mv::ZERO,
                            InterMbMode::NearestMv => near.nearest,
                            InterMbMode::NearMv => near.near,
                            InterMbMode::NewMv => {
                                let d = decode_mv(&mut p0, &self.mv_probs);
                                Mv {
                                    row: near.best.row.saturating_add(d.row),
                                    col: near.best.col.saturating_add(d.col),
                                }
                            }
                            InterMbMode::SplitMv => Mv::ZERO,
                        });
                        mb_info[mb_idx] = MbRecord {
                            ref_frame: rf,
                            is_split: false,
                            mv,
                        };
                        sub_mvs_all[mb_idx] = [mv; 16];

                        let pred_y = predict_inter_block::<16>(
                            &ref_planes.y,
                            coded_w,
                            coded_h,
                            x0 as i32,
                            y0 as i32,
                            mv,
                            bilinear,
                            true,
                        );
                        let uv_mv = chroma_mv_from_luma(mv);
                        let pred_u = predict_inter_block::<8>(
                            &ref_planes.u,
                            coded_cw,
                            coded_ch,
                            cx0 as i32,
                            cy0 as i32,
                            uv_mv,
                            bilinear,
                            false,
                        );
                        let pred_v = predict_inter_block::<8>(
                            &ref_planes.v,
                            coded_cw,
                            coded_ch,
                            cx0 as i32,
                            cy0 as i32,
                            uv_mv,
                            bilinear,
                            false,
                        );

                        decode_mb_y2_y1_uv(
                            p1,
                            &self.coeff_probs,
                            skip,
                            mb_x,
                            x0,
                            y0,
                            cx0,
                            cy0,
                            coded_w,
                            coded_cw,
                            y1_ac_q,
                            y2_dc_q,
                            y2_ac_q,
                            uv_dc_q,
                            uv_ac_q,
                            &pred_y,
                            &pred_u,
                            &pred_v,
                            &mut rec_y,
                            &mut rec_u,
                            &mut rec_v,
                            &mut above_y2,
                            &mut left_y2,
                            &mut above_y,
                            &mut left_y,
                            &mut above_u,
                            &mut left_u,
                            &mut above_v,
                            &mut left_v,
                        );
                    }
                }
            }
        }

        // Apply RFC 6386 in-loop deblocking when version permits (version 0 or 1).
        if version <= 1 && loop_filter_level > 0 {
            apply_loop_filter(
                &mut rec_y,
                &mut rec_u,
                &mut rec_v,
                mb_cols,
                mb_rows,
                filter_simple || version == 1,
                loop_filter_level,
                sharpness_level,
            );
        }

        // Restore entropy probabilities if frame did not commit updates.
        if let Some((cp, mp, yp, uvp)) = saved_entropy {
            self.coeff_probs = cp;
            self.mv_probs = mp;
            self.ymode_probs = yp;
            self.uvmode_probs = uvp;
        }

        // Update Last, Golden, and AltRef reference frame buffers in exact RFC 6386 order.
        let current_planes = Vp8Planes {
            coded_w,
            coded_h,
            coded_cw,
            coded_ch,
            y: rec_y,
            u: rec_u,
            v: rec_v,
        };
        if is_keyframe {
            self.last = Some(current_planes.clone());
            self.golden = Some(current_planes.clone());
            self.altref = Some(current_planes.clone());
        } else {
            let new_golden = if refresh_golden {
                Some(current_planes.clone())
            } else {
                match copy_to_golden {
                    1 => self.last.clone(),
                    2 => self.altref.clone(),
                    _ => self.golden.clone(),
                }
            };
            let new_altref = if refresh_altref {
                Some(current_planes.clone())
            } else {
                match copy_to_altref {
                    1 => self.last.clone(),
                    2 => self.golden.clone(),
                    _ => self.altref.clone(),
                }
            };
            let new_last = if refresh_last {
                Some(current_planes.clone())
            } else {
                self.last.clone()
            };
            self.last = new_last;
            self.golden = new_golden;
            self.altref = new_altref;
        }

        let cw = width / 2;
        let ch = height / 2;
        let mut y_out = Vec::with_capacity(width * height);
        for row in 0..height {
            y_out.extend_from_slice(&current_planes.y[row * coded_w..row * coded_w + width]);
        }
        let mut u_out = Vec::with_capacity(cw * ch);
        let mut v_out = Vec::with_capacity(cw * ch);
        for row in 0..ch {
            u_out.extend_from_slice(&current_planes.u[row * coded_cw..row * coded_cw + cw]);
            v_out.extend_from_slice(&current_planes.v[row * coded_cw..row * coded_cw + cw]);
        }
        Ok(DecodedVp8Frame {
            width,
            height,
            is_keyframe,
            show_frame,
            y: y_out,
            u: u_out,
            v: v_out,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_chroma_blocks(
    p1: &mut BoolDecoder<'_>,
    coeff_probs: &[[[[u8; 11]; 3]; 8]; 4],
    skip: bool,
    mb_x: usize,
    cx0: usize,
    cy0: usize,
    coded_cw: usize,
    uv_dc_q: i32,
    uv_ac_q: i32,
    pred_u: &[[u8; 8]; 8],
    pred_v: &[[u8; 8]; 8],
    rec_u: &mut [u8],
    rec_v: &mut [u8],
    above_u: &mut [u8],
    left_u: &mut [u8; 2],
    above_v: &mut [u8],
    left_v: &mut [u8; 2],
) {
    if skip {
        for bx in 0..2 {
            above_u[mb_x * 2 + bx] = 0;
            above_v[mb_x * 2 + bx] = 0;
        }
        *left_u = [0; 2];
        *left_v = [0; 2];
        for r in 0..8 {
            rec_u[(cy0 + r) * coded_cw + cx0..(cy0 + r) * coded_cw + cx0 + 8].copy_from_slice(&pred_u[r]);
            rec_v[(cy0 + r) * coded_cw + cx0..(cy0 + r) * coded_cw + cx0 + 8].copy_from_slice(&pred_v[r]);
        }
        return;
    }
    for (pred_c, rec_c, above_c, left_c) in [
        (pred_u, rec_u, above_u, left_u),
        (pred_v, rec_v, above_v, left_v),
    ] {
        for by in 0..2 {
            for bx in 0..2 {
                let ctx = usize::from(above_c[mb_x * 2 + bx] + left_c[by]);
                let (cq, nz) = decode_coeff_block(p1, coeff_probs, 2, 0, ctx);
                above_c[mb_x * 2 + bx] = nz;
                left_c[by] = nz;
                let mut cdq = [0i32; 16];
                cdq[0] = cq[0] * uv_dc_q;
                for i in 1..16 {
                    cdq[i] = cq[i] * uv_ac_q;
                }
                let residual = idct4x4(&cdq);
                for r in 0..4 {
                    for c in 0..4 {
                        rec_c[(cy0 + by * 4 + r) * coded_cw + (cx0 + bx * 4 + c)] =
                            (i32::from(pred_c[by * 4 + r][bx * 4 + c]) + residual[r * 4 + c]).clamp(0, 255) as u8;
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_mb_y2_y1_uv(
    p1: &mut BoolDecoder<'_>,
    coeff_probs: &[[[[u8; 11]; 3]; 8]; 4],
    skip: bool,
    mb_x: usize,
    x0: usize,
    y0: usize,
    cx0: usize,
    cy0: usize,
    coded_w: usize,
    coded_cw: usize,
    y1_ac_q: i32,
    y2_dc_q: i32,
    y2_ac_q: i32,
    uv_dc_q: i32,
    uv_ac_q: i32,
    pred_y: &[[u8; 16]; 16],
    pred_u: &[[u8; 8]; 8],
    pred_v: &[[u8; 8]; 8],
    rec_y: &mut [u8],
    rec_u: &mut [u8],
    rec_v: &mut [u8],
    above_y2: &mut [u8],
    left_y2: &mut u8,
    above_y: &mut [u8],
    left_y: &mut [u8; 4],
    above_u: &mut [u8],
    left_u: &mut [u8; 2],
    above_v: &mut [u8],
    left_v: &mut [u8; 2],
) {
    if skip {
        above_y2[mb_x] = 0;
        *left_y2 = 0;
        for bx in 0..4 {
            above_y[mb_x * 4 + bx] = 0;
        }
        *left_y = [0; 4];
        for r in 0..16 {
            rec_y[(y0 + r) * coded_w + x0..(y0 + r) * coded_w + x0 + 16].copy_from_slice(&pred_y[r]);
        }
        decode_chroma_blocks(
            p1, coeff_probs, true, mb_x, cx0, cy0, coded_cw, uv_dc_q, uv_ac_q,
            pred_u, pred_v, rec_u, rec_v, above_u, left_u, above_v, left_v,
        );
        return;
    }

    let y2_ctx = usize::from(above_y2[mb_x] + *left_y2);
    let (y2_q, y2_nz) = decode_coeff_block(p1, coeff_probs, 1, 0, y2_ctx);
    above_y2[mb_x] = y2_nz;
    *left_y2 = y2_nz;
    let mut y2_dq = [0i32; 16];
    y2_dq[0] = y2_q[0] * y2_dc_q;
    for i in 1..16 {
        y2_dq[i] = y2_q[i] * y2_ac_q;
    }
    let y2_rec_dc = iwht4x4(&y2_dq);

    for by in 0..4 {
        for bx in 0..4 {
            let idx = by * 4 + bx;
            let ctx = usize::from(above_y[mb_x * 4 + bx] + left_y[by]);
            let (y1_q, nz) = decode_coeff_block(p1, coeff_probs, 0, 1, ctx);
            above_y[mb_x * 4 + bx] = nz;
            left_y[by] = nz;
            let mut y1_dq = [0i32; 16];
            y1_dq[0] = y2_rec_dc[idx];
            for i in 1..16 {
                y1_dq[i] = y1_q[i] * y1_ac_q;
            }
            let residual = idct4x4(&y1_dq);
            for r in 0..4 {
                for c in 0..4 {
                    rec_y[(y0 + by * 4 + r) * coded_w + (x0 + bx * 4 + c)] =
                        (i32::from(pred_y[by * 4 + r][bx * 4 + c]) + residual[r * 4 + c]).clamp(0, 255) as u8;
                }
            }
        }
    }

    decode_chroma_blocks(
        p1, coeff_probs, false, mb_x, cx0, cy0, coded_cw, uv_dc_q, uv_ac_q,
        pred_u, pred_v, rec_u, rec_v, above_u, left_u, above_v, left_v,
    );
}

/// Decode a standalone RFC 6386 VP8 keyframe packet into 8-bit YUV420p planes.
/// For multi-frame VP8 streams containing interframes, use [`Vp8Decoder`].
pub fn decode_vp8_keyframe(frame: &[u8]) -> Result<DecodedVp8Frame, String> {
    if frame.len() < 10 || (frame[0] & 1) != 0 {
        return Err("VP8 frame is not a standalone keyframe (use Vp8Decoder for interframes)".into());
    }
    Vp8Decoder::new().decode_frame(frame)
}

#[cfg(test)]
mod tests {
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
    }

    #[test]
    fn vp8_keyframe_encode_and_decode_round_trips_luma_and_chroma() {
        let width = 64usize;
        let height = 32usize;
        let mut enc = Vp8Encoder::new(width, height, 12, 1600);
        let mut y = vec![0u8; width * height];
        for row in 0..height {
            for col in 0..width {
                y[row * width + col] = if col < width / 2 { 64 } else { 196 };
            }
        }
        let u = vec![96u8; (width / 2) * (height / 2)];
        let v = vec![164u8; (width / 2) * (height / 2)];
        let packet = enc.encode_keyframe(&y, &u, &v);
        let decoded = decode_vp8_keyframe(&packet).expect("decode VP8 keyframe");
        assert_eq!((decoded.width, decoded.height), (width, height));
        assert!(decoded.is_keyframe);
        assert!(decoded.show_frame);
        assert_eq!(decoded.y.len(), width * height);
        assert_eq!(decoded.u.len(), (width / 2) * (height / 2));
        assert_eq!(decoded.v.len(), (width / 2) * (height / 2));

        let mut left_sum = 0f64;
        let mut right_sum = 0f64;
        for row in 0..height {
            for col in 0..width {
                let sample = f64::from(decoded.y[row * width + col]);
                if col < width / 2 {
                    left_sum += sample;
                } else {
                    right_sum += sample;
                }
            }
        }
        let half = (width * height / 2) as f64;
        assert!((left_sum / half - 64.0).abs() < 6.0, "left luma drifted");
        assert!((right_sum / half - 196.0).abs() < 6.0, "right luma drifted");
        let u_mean = decoded.u.iter().map(|&b| f64::from(b)).sum::<f64>() / decoded.u.len() as f64;
        let v_mean = decoded.v.iter().map(|&b| f64::from(b)).sum::<f64>() / decoded.v.len() as f64;
        assert!((u_mean - 96.0).abs() < 6.0, "U chroma drifted: {u_mean}");
        assert!((v_mean - 164.0).abs() < 6.0, "V chroma drifted: {v_mean}");
    }

    #[test]
    fn vp8_stateful_decoder_decodes_multiframe_interframe_motion_sequence() {
        let width = 64usize;
        let height = 48usize;
        let cw = width / 2;
        let ch = height / 2;
        let mut enc = Vp8Encoder::new(width, height, 10, 2000);
        let mut dec = Vp8Decoder::new();

        // Synthesize a 6-frame moving bright square sequence across frames 0..6.
        for frame_idx in 0..6usize {
            let mut y = vec![36u8; width * height];
            let mut u = vec![112u8; cw * ch];
            let mut v = vec![148u8; cw * ch];
            let sq_x = 8 + frame_idx * 4;
            let sq_y = 8 + frame_idx * 2;
            for r in sq_y..(sq_y + 16).min(height) {
                for c in sq_x..(sq_x + 16).min(width) {
                    y[r * width + c] = 224;
                    u[(r / 2) * cw + (c / 2)] = 84;
                    v[(r / 2) * cw + (c / 2)] = 196;
                }
            }

            let (pkt, is_kf) = enc.encode_frame(&y, &u, &v, frame_idx == 0);
            if frame_idx == 0 {
                assert!(is_kf && (pkt[0] & 1) == 0, "frame 0 must be keyframe");
            } else {
                assert!(!is_kf && (pkt[0] & 1) == 1, "frame {frame_idx} must be interframe");
            }

            let out = dec.decode_frame(&pkt).expect("VP8 frame must decode cleanly");
            assert_eq!((out.width, out.height), (width, height));
            assert_eq!(out.is_keyframe, frame_idx == 0);

            // Check reconstructed bright square center and dark background accuracy.
            let center_y = out.y[(sq_y + 8) * width + (sq_x + 8)];
            let bg_y = out.y[2 * width + 2];
            assert!(
                center_y >= 190,
                "frame {frame_idx}: moving square center luma too low ({center_y})"
            );
            assert!(
                bg_y <= 64,
                "frame {frame_idx}: background luma too high ({bg_y})"
            );
        }

        // Scoped error: an interframe fed to a fresh decoder without prior keyframe fails cleanly.
        let (inter_only, is_kf) = enc.encode_frame(&vec![64u8; width * height], &vec![128u8; cw * ch], &vec![128u8; cw * ch], false);
        assert!(!is_kf);
        assert!(Vp8Decoder::new().decode_frame(&inter_only).is_err());
    }
}
