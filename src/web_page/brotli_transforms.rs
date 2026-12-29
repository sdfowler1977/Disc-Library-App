//! Static dictionary word transformations (RFC 7932, Appendix B).
//!
//! Generated from the specification table; each entry is the prefix bytes,
//! the transformation code (0 identity, 1 ferment-first, 2 ferment-all,
//! 3..11 omit-first 1..9, 12..20 omit-last 1..9) and the suffix bytes.

pub(super) struct WordTransform {
    pub prefix: &'static [u8],
    pub code: u8,
    pub suffix: &'static [u8],
}

pub(super) static TRANSFORMS: [WordTransform; 121] = [
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x20],
    },
    WordTransform {
        prefix: &[0x20],
        code: 0,
        suffix: &[0x20],
    },
    WordTransform {
        prefix: &[],
        code: 3,
        suffix: &[],
    },
    WordTransform {
        prefix: &[],
        code: 1,
        suffix: &[0x20],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x20, 0x74, 0x68, 0x65, 0x20],
    },
    WordTransform {
        prefix: &[0x20],
        code: 0,
        suffix: &[],
    },
    WordTransform {
        prefix: &[0x73, 0x20],
        code: 0,
        suffix: &[0x20],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x20, 0x6f, 0x66, 0x20],
    },
    WordTransform {
        prefix: &[],
        code: 1,
        suffix: &[],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x20, 0x61, 0x6e, 0x64, 0x20],
    },
    WordTransform {
        prefix: &[],
        code: 4,
        suffix: &[],
    },
    WordTransform {
        prefix: &[],
        code: 12,
        suffix: &[],
    },
    WordTransform {
        prefix: &[0x2c, 0x20],
        code: 0,
        suffix: &[0x20],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x2c, 0x20],
    },
    WordTransform {
        prefix: &[0x20],
        code: 1,
        suffix: &[0x20],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x20, 0x69, 0x6e, 0x20],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x20, 0x74, 0x6f, 0x20],
    },
    WordTransform {
        prefix: &[0x65, 0x20],
        code: 0,
        suffix: &[0x20],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x22],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x2e],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x22, 0x3e],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x0a],
    },
    WordTransform {
        prefix: &[],
        code: 14,
        suffix: &[],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x5d],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x20, 0x66, 0x6f, 0x72, 0x20],
    },
    WordTransform {
        prefix: &[],
        code: 5,
        suffix: &[],
    },
    WordTransform {
        prefix: &[],
        code: 13,
        suffix: &[],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x20, 0x61, 0x20],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x20, 0x74, 0x68, 0x61, 0x74, 0x20],
    },
    WordTransform {
        prefix: &[0x20],
        code: 1,
        suffix: &[],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x2e, 0x20],
    },
    WordTransform {
        prefix: &[0x2e],
        code: 0,
        suffix: &[],
    },
    WordTransform {
        prefix: &[0x20],
        code: 0,
        suffix: &[0x2c, 0x20],
    },
    WordTransform {
        prefix: &[],
        code: 6,
        suffix: &[],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x20, 0x77, 0x69, 0x74, 0x68, 0x20],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x27],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x20, 0x66, 0x72, 0x6f, 0x6d, 0x20],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x20, 0x62, 0x79, 0x20],
    },
    WordTransform {
        prefix: &[],
        code: 7,
        suffix: &[],
    },
    WordTransform {
        prefix: &[],
        code: 8,
        suffix: &[],
    },
    WordTransform {
        prefix: &[0x20, 0x74, 0x68, 0x65, 0x20],
        code: 0,
        suffix: &[],
    },
    WordTransform {
        prefix: &[],
        code: 15,
        suffix: &[],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x2e, 0x20, 0x54, 0x68, 0x65, 0x20],
    },
    WordTransform {
        prefix: &[],
        code: 2,
        suffix: &[],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x20, 0x6f, 0x6e, 0x20],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x20, 0x61, 0x73, 0x20],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x20, 0x69, 0x73, 0x20],
    },
    WordTransform {
        prefix: &[],
        code: 18,
        suffix: &[],
    },
    WordTransform {
        prefix: &[],
        code: 12,
        suffix: &[0x69, 0x6e, 0x67, 0x20],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x0a, 0x09],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x3a],
    },
    WordTransform {
        prefix: &[0x20],
        code: 0,
        suffix: &[0x2e, 0x20],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x65, 0x64, 0x20],
    },
    WordTransform {
        prefix: &[],
        code: 11,
        suffix: &[],
    },
    WordTransform {
        prefix: &[],
        code: 9,
        suffix: &[],
    },
    WordTransform {
        prefix: &[],
        code: 17,
        suffix: &[],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x28],
    },
    WordTransform {
        prefix: &[],
        code: 1,
        suffix: &[0x2c, 0x20],
    },
    WordTransform {
        prefix: &[],
        code: 19,
        suffix: &[],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x20, 0x61, 0x74, 0x20],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x6c, 0x79, 0x20],
    },
    WordTransform {
        prefix: &[0x20, 0x74, 0x68, 0x65, 0x20],
        code: 0,
        suffix: &[0x20, 0x6f, 0x66, 0x20],
    },
    WordTransform {
        prefix: &[],
        code: 16,
        suffix: &[],
    },
    WordTransform {
        prefix: &[],
        code: 20,
        suffix: &[],
    },
    WordTransform {
        prefix: &[0x20],
        code: 1,
        suffix: &[0x2c, 0x20],
    },
    WordTransform {
        prefix: &[],
        code: 1,
        suffix: &[0x22],
    },
    WordTransform {
        prefix: &[0x2e],
        code: 0,
        suffix: &[0x28],
    },
    WordTransform {
        prefix: &[],
        code: 2,
        suffix: &[0x20],
    },
    WordTransform {
        prefix: &[],
        code: 1,
        suffix: &[0x22, 0x3e],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x3d, 0x22],
    },
    WordTransform {
        prefix: &[0x20],
        code: 0,
        suffix: &[0x2e],
    },
    WordTransform {
        prefix: &[0x2e, 0x63, 0x6f, 0x6d, 0x2f],
        code: 0,
        suffix: &[],
    },
    WordTransform {
        prefix: &[0x20, 0x74, 0x68, 0x65, 0x20],
        code: 0,
        suffix: &[0x20, 0x6f, 0x66, 0x20, 0x74, 0x68, 0x65, 0x20],
    },
    WordTransform {
        prefix: &[],
        code: 1,
        suffix: &[0x27],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x2e, 0x20, 0x54, 0x68, 0x69, 0x73, 0x20],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x2c],
    },
    WordTransform {
        prefix: &[0x2e],
        code: 0,
        suffix: &[0x20],
    },
    WordTransform {
        prefix: &[],
        code: 1,
        suffix: &[0x28],
    },
    WordTransform {
        prefix: &[],
        code: 1,
        suffix: &[0x2e],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x20, 0x6e, 0x6f, 0x74, 0x20],
    },
    WordTransform {
        prefix: &[0x20],
        code: 0,
        suffix: &[0x3d, 0x22],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x65, 0x72, 0x20],
    },
    WordTransform {
        prefix: &[0x20],
        code: 2,
        suffix: &[0x20],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x61, 0x6c, 0x20],
    },
    WordTransform {
        prefix: &[0x20],
        code: 2,
        suffix: &[],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x3d, 0x27],
    },
    WordTransform {
        prefix: &[],
        code: 2,
        suffix: &[0x22],
    },
    WordTransform {
        prefix: &[],
        code: 1,
        suffix: &[0x2e, 0x20],
    },
    WordTransform {
        prefix: &[0x20],
        code: 0,
        suffix: &[0x28],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x66, 0x75, 0x6c, 0x20],
    },
    WordTransform {
        prefix: &[0x20],
        code: 1,
        suffix: &[0x2e, 0x20],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x69, 0x76, 0x65, 0x20],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x6c, 0x65, 0x73, 0x73, 0x20],
    },
    WordTransform {
        prefix: &[],
        code: 2,
        suffix: &[0x27],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x65, 0x73, 0x74, 0x20],
    },
    WordTransform {
        prefix: &[0x20],
        code: 1,
        suffix: &[0x2e],
    },
    WordTransform {
        prefix: &[],
        code: 2,
        suffix: &[0x22, 0x3e],
    },
    WordTransform {
        prefix: &[0x20],
        code: 0,
        suffix: &[0x3d, 0x27],
    },
    WordTransform {
        prefix: &[],
        code: 1,
        suffix: &[0x2c],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x69, 0x7a, 0x65, 0x20],
    },
    WordTransform {
        prefix: &[],
        code: 2,
        suffix: &[0x2e],
    },
    WordTransform {
        prefix: &[0xc2, 0xa0],
        code: 0,
        suffix: &[],
    },
    WordTransform {
        prefix: &[0x20],
        code: 0,
        suffix: &[0x2c],
    },
    WordTransform {
        prefix: &[],
        code: 1,
        suffix: &[0x3d, 0x22],
    },
    WordTransform {
        prefix: &[],
        code: 2,
        suffix: &[0x3d, 0x22],
    },
    WordTransform {
        prefix: &[],
        code: 0,
        suffix: &[0x6f, 0x75, 0x73, 0x20],
    },
    WordTransform {
        prefix: &[],
        code: 2,
        suffix: &[0x2c, 0x20],
    },
    WordTransform {
        prefix: &[],
        code: 1,
        suffix: &[0x3d, 0x27],
    },
    WordTransform {
        prefix: &[0x20],
        code: 1,
        suffix: &[0x2c],
    },
    WordTransform {
        prefix: &[0x20],
        code: 2,
        suffix: &[0x3d, 0x22],
    },
    WordTransform {
        prefix: &[0x20],
        code: 2,
        suffix: &[0x2c, 0x20],
    },
    WordTransform {
        prefix: &[],
        code: 2,
        suffix: &[0x2c],
    },
    WordTransform {
        prefix: &[],
        code: 2,
        suffix: &[0x28],
    },
    WordTransform {
        prefix: &[],
        code: 2,
        suffix: &[0x2e, 0x20],
    },
    WordTransform {
        prefix: &[0x20],
        code: 2,
        suffix: &[0x2e],
    },
    WordTransform {
        prefix: &[],
        code: 2,
        suffix: &[0x3d, 0x27],
    },
    WordTransform {
        prefix: &[0x20],
        code: 2,
        suffix: &[0x2e, 0x20],
    },
    WordTransform {
        prefix: &[0x20],
        code: 1,
        suffix: &[0x3d, 0x22],
    },
    WordTransform {
        prefix: &[0x20],
        code: 2,
        suffix: &[0x3d, 0x27],
    },
    WordTransform {
        prefix: &[0x20],
        code: 1,
        suffix: &[0x3d, 0x27],
    },
];
