//! MXF OP1a container reader and writer (SMPTE ST 377-1 and ST 378).
//!
//! Implements KLV encoding/decoding (SMPTE ST 336), BER lengths, KLV Alignment
//! Grid (KAG) fill items, Primer Pack local-tag registries, Header/Body/Footer
//! Partition Packs, Random Index Packs (RIP), Structural Header Metadata
//! (Preface, ContentStorage, MaterialPackage, SourcePackage, TimelineTracks,
//! Sequences, TimecodeComponent, SourceClip, MultipleDescriptor, CDCI Picture
//! Descriptor, Wave/AES3 Sound Descriptors), CBR and VBR Index Table Segments
//! (DeltaEntryArray + IndexEntryArray), SMPTE ST 12-1 drop-frame and
//! non-drop-frame timecode (plus ST 385 System Item), multi-track audio
//! essence elements, frame/keyframe/timecode/millisecond seeking, and direct
//! integration with the in-house video and audio codecs.
//!
//! Writes strictly playback-only structural metadata: zero encoder strings,
//! zero company/product/platform identifiers, zero wall-clock timestamps,
//! zero watermarks, and zero geodata.

#![allow(dead_code)]

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use super::aac::AacEncoder;
use super::aac_lc;
use super::ac3;
use super::compute::ComputeTopology;
use super::dv;
use super::ffv1::{self, Ffv1Encoder};
use super::h264::{self, BaselineH264Decoder, H264EncoderConfig, RealH264Encoder};
use super::hevc;
use super::mp2;
use super::mpeg2;
use super::prores::{self, ProResColorInfo, ProResEncoder, ProResProfile};
use super::types::MemoryPolicy;

pub type R<T> = Result<T, String>;

// ---------------------------------------------------------------------------
// Universal Labels (SMPTE ST 336 / ST 377-1 / ST 378 / RP 224)
// ---------------------------------------------------------------------------

/// A 16-byte SMPTE Universal Label or UUID.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Ul(pub [u8; 16]);

impl Ul {
    pub const fn new(bytes: [u8; 16]) -> Self {
        Self(bytes)
    }

    pub fn is_zero(&self) -> bool {
        self.0 == [0u8; 16]
    }

    pub fn is_smpte(&self) -> bool {
        self.0[0..4] == [0x06, 0x0E, 0x2B, 0x34]
    }

    /// Format as canonical SMPTE dot-separated hex (`060e2b34.04010101.0d010201.01010900`).
    pub fn to_hex(&self) -> String {
        format!(
            "{:02x}{:02x}{:02x}{:02x}.{:02x}{:02x}{:02x}{:02x}.{:02x}{:02x}{:02x}{:02x}.{:02x}{:02x}{:02x}{:02x}",
            self.0[0], self.0[1], self.0[2], self.0[3],
            self.0[4], self.0[5], self.0[6], self.0[7],
            self.0[8], self.0[9], self.0[10], self.0[11],
            self.0[12], self.0[13], self.0[14], self.0[15]
        )
    }

    /// Compare Universal Labels while ignoring SMPTE Registry Version byte (byte 7).
    pub fn matches_ignoring_version(&self, other: &Ul) -> bool {
        self.0[0..7] == other.0[0..7] && self.0[8..16] == other.0[8..16]
    }
}

impl std::fmt::Debug for Ul {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Ul({})", self.to_hex())
    }
}

/// Rational number (`numerator / denominator`), SMPTE ST 377-1 big-endian i32 pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rational {
    pub num: i32,
    pub den: i32,
}

impl Rational {
    pub const fn new(num: i32, den: i32) -> Self {
        Self { num, den }
    }

    pub fn as_f64(self) -> f64 {
        if self.den == 0 {
            0.0
        } else {
            f64::from(self.num) / f64::from(self.den)
        }
    }

    pub fn normalized(self) -> Self {
        if self.den == 0 {
            return Self::new(25, 1);
        }
        let (mut n, mut d) = if self.den < 0 {
            (-self.num, -self.den)
        } else {
            (self.num, self.den)
        };
        let mut a = n.unsigned_abs();
        let mut b = d.unsigned_abs();
        while b != 0 {
            let t = a % b;
            a = b;
            b = t;
        }
        if a > 1 {
            n /= a as i32;
            d /= a as i32;
        }
        Self { num: n, den: d }
    }

    /// Rounded integer frames per second for SMPTE 12M timecode base.
    pub fn rounded_timecode_base(self) -> u16 {
        if self.den <= 0 || self.num <= 0 {
            return 25;
        }
        let fps = (f64::from(self.num) / f64::from(self.den)).round();
        fps.clamp(1.0, 240.0) as u16
    }

    pub fn to_u32_pair(self) -> (u32, u32) {
        let r = self.normalized();
        (r.num.max(1) as u32, r.den.max(1) as u32)
    }
}

// KLV Structural Keys
pub const KEY_FILL: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x03, 0x01, 0x02, 0x10, 0x01, 0x00, 0x00, 0x00,
]);
pub const KEY_PRIMER_PACK: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x02, 0x05, 0x01, 0x01, 0x0D, 0x01, 0x02, 0x01, 0x01, 0x05, 0x01, 0x00,
]);
pub const KEY_INDEX_TABLE_SEGMENT: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x02, 0x53, 0x01, 0x01, 0x0D, 0x01, 0x02, 0x01, 0x01, 0x10, 0x01, 0x00,
]);
pub const KEY_RANDOM_INDEX_PACK: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x02, 0x05, 0x01, 0x01, 0x0D, 0x01, 0x02, 0x01, 0x01, 0x11, 0x01, 0x00,
]);
pub const KEY_SYSTEM_METADATA_PACK: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x02, 0x05, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x04, 0x01, 0x01, 0x00,
]);

// Partition Pack prefix (`bytes[0..13]`)
const PARTITION_PACK_PREFIX: [u8; 13] = [
    0x06, 0x0E, 0x2B, 0x34, 0x02, 0x05, 0x01, 0x01, 0x0D, 0x01, 0x02, 0x01, 0x01,
];

/// Header Partition Pack prefix (`bytes[0..14]`) used for container signature detection.
pub const HEADER_PARTITION_PREFIX: [u8; 14] = [
    0x06, 0x0E, 0x2B, 0x34, 0x02, 0x05, 0x01, 0x01, 0x0D, 0x01, 0x02, 0x01, 0x01, 0x02,
];

// Metadata Local Set prefix (`bytes[0..14]`)
const METADATA_SET_PREFIX: [u8; 14] = [
    0x06, 0x0E, 0x2B, 0x34, 0x02, 0x53, 0x01, 0x01, 0x0D, 0x01, 0x01, 0x01, 0x01, 0x01,
];

// Generic Container Essence Element prefix (`bytes[0..12]`)
const GC_ESSENCE_PREFIX: [u8; 12] = [
    0x06, 0x0E, 0x2B, 0x34, 0x01, 0x02, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01,
];

// Operational Pattern 1a (SMPTE ST 378)
pub const UL_OP1A_MULTI: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0D, 0x01, 0x02, 0x01, 0x01, 0x01, 0x09, 0x00,
]);
pub const UL_OP1A_SINGLE: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0D, 0x01, 0x02, 0x01, 0x01, 0x01, 0x01, 0x00,
]);

// Data Definitions
pub const UL_DATA_DEF_TIMECODE: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x01, 0x03, 0x02, 0x01, 0x01, 0x00, 0x00, 0x00,
]);
pub const UL_DATA_DEF_PICTURE: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x01, 0x03, 0x02, 0x02, 0x01, 0x00, 0x00, 0x00,
]);
pub const UL_DATA_DEF_SOUND: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x01, 0x03, 0x02, 0x02, 0x02, 0x00, 0x00, 0x00,
]);

// Essence Container ULs
pub const UL_EC_MULTIPLE: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x02, 0x7F, 0x01, 0x00,
]);
pub const UL_EC_MPEG2_FRAME: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x02, 0x0D, 0x01, 0x03, 0x01, 0x02, 0x04, 0x60, 0x01,
]);
pub const UL_EC_AVC_FRAME: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0A, 0x0D, 0x01, 0x03, 0x01, 0x02, 0x10, 0x60, 0x01,
]);
pub const UL_EC_HEVC_FRAME: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0D, 0x0D, 0x01, 0x03, 0x01, 0x02, 0x15, 0x60, 0x01,
]);
pub const UL_EC_PRORES_FRAME: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0D, 0x0D, 0x01, 0x03, 0x01, 0x02, 0x1C, 0x01, 0x00,
]);
pub const UL_EC_DV_FRAME: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x02, 0x02, 0x41, 0x01,
]);
pub const UL_EC_UNCOMPRESSED_FRAME: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x02, 0x05, 0x01, 0x01,
]);
pub const UL_EC_FFV1_FRAME: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0D, 0x0D, 0x01, 0x03, 0x01, 0x02, 0x22, 0x01, 0x00,
]);
pub const UL_EC_BWF_FRAME: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x02, 0x06, 0x01, 0x00,
]);
pub const UL_EC_AES3_FRAME: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x02, 0x06, 0x03, 0x00,
]);

// Picture Essence Coding ULs
pub const UL_PIC_MPEG2: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x03, 0x04, 0x01, 0x02, 0x02, 0x01, 0x01, 0x11, 00,
]);
pub const UL_PIC_H264: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0A, 0x04, 0x01, 0x02, 0x02, 0x01, 0x31, 0x60, 0x01,
]);
pub const UL_PIC_AVC_INTRA: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0A, 0x04, 0x01, 0x02, 0x02, 0x01, 0x32, 0x31, 0x01,
]);
pub const UL_PIC_HEVC: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0D, 0x04, 0x01, 0x02, 0x02, 0x01, 0x3A, 0x01, 0x00,
]);
pub const UL_PIC_PRORES_PROXY: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0D, 0x04, 0x01, 0x02, 0x02, 0x03, 0x06, 0x01, 0x00,
]);
pub const UL_PIC_PRORES_LT: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0D, 0x04, 0x01, 0x02, 0x02, 0x03, 0x06, 0x02, 0x00,
]);
pub const UL_PIC_PRORES_422: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0D, 0x04, 0x01, 0x02, 0x02, 0x03, 0x06, 0x03, 0x00,
]);
pub const UL_PIC_PRORES_422_HQ: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0D, 0x04, 0x01, 0x02, 0x02, 0x03, 0x06, 0x04, 0x00,
]);
pub const UL_PIC_DV: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x01, 0x02, 0x02, 0x02, 0x02, 0x04, 0x00,
]);
pub const UL_PIC_FFV1: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0D, 0x04, 0x01, 0x02, 0x02, 0x03, 0x09, 0x01, 0x00,
]);
pub const UL_PIC_UNCOMPRESSED_YUV422: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0A, 0x04, 0x01, 0x02, 0x01, 0x01, 0x02, 0x01, 0x01,
]);

// Sound Essence Compression ULs
pub const UL_SND_PCM_LE: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x02, 0x02, 0x01, 0x01, 0x00, 0x00, 0x00,
]);
pub const UL_SND_PCM_BE: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x07, 0x04, 0x02, 0x02, 0x01, 0x7E, 0x00, 0x00, 0x00,
]);
pub const UL_SND_AC3: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x02, 0x02, 0x02, 0x04, 0x01, 0x00, 0x00,
]);
pub const UL_SND_AAC: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x03, 0x04, 0x02, 0x02, 0x02, 0x03, 0x03, 0x01, 0x00,
]);
pub const UL_SND_MP2: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x02, 0x02, 0x02, 0x03, 0x02, 0x05, 0x00,
]);
pub const UL_SND_FLAC: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0D, 0x04, 0x02, 0x02, 0x02, 0x06, 0x01, 0x00, 0x00,
]);

// Color ULs (SMPTE RP 224)
pub const UL_TRANSFER_BT709: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x01, 0x01, 0x01, 0x01, 0x02, 0x00, 0x00,
]);
pub const UL_TRANSFER_BT601: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00,
]);
pub const UL_TRANSFER_PQ: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0D, 0x04, 0x01, 0x01, 0x01, 0x01, 0x0A, 0x00, 0x00,
]);
pub const UL_TRANSFER_HLG: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0D, 0x04, 0x01, 0x01, 0x01, 0x01, 0x0B, 0x00, 0x00,
]);
pub const UL_TRANSFER_BT2020: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0E, 0x04, 0x01, 0x01, 0x01, 0x01, 0x09, 0x00, 0x00,
]);

pub const UL_CODING_EQ_BT601: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x01, 0x01, 0x01, 0x02, 0x01, 0x00, 0x00,
]);
pub const UL_CODING_EQ_BT709: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x01, 0x01, 0x01, 0x02, 0x02, 0x00, 0x00,
]);
pub const UL_CODING_EQ_BT2020: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0D, 0x04, 0x01, 0x01, 0x01, 0x02, 0x06, 0x00, 0x00,
]);

pub const UL_PRIMARIES_BT709: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x06, 0x04, 0x01, 0x01, 0x01, 0x03, 0x03, 0x00, 0x00,
]);
pub const UL_PRIMARIES_BT601: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x06, 0x04, 0x01, 0x01, 0x01, 0x03, 0x01, 0x00, 0x00,
]);
pub const UL_PRIMARIES_BT2020: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0D, 0x04, 0x01, 0x01, 0x01, 0x03, 0x04, 0x00, 0x00,
]);

// Dynamic local tag for Codec Private Configuration (Primer-registered)
const TAG_CODEC_PRIVATE_CONFIG: u16 = 0x8001;
const UL_CODEC_PRIVATE_CONFIG: Ul = Ul([
    0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x0E, 0x04, 0x01, 0x06, 0x02, 0x01, 0x01, 0x00, 0x00,
]);

// ---------------------------------------------------------------------------
// High-Level Codec, Color, Index Mode, and Timecode Types
// ---------------------------------------------------------------------------

/// Video codecs integrated with MXF OP1a.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MxfVideoCodec {
    H264,
    AvcIntra,
    Mpeg2,
    ProResProxy,
    ProResLt,
    ProRes422,
    ProRes422Hq,
    Hevc,
    Ffv1,
    Dv,
    UncompressedYuv422,
}

impl MxfVideoCodec {
    pub fn parse(raw: &str) -> R<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "h264" | "avc" | "avc1" => Ok(Self::H264),
            "avc_intra" | "avc-intra" | "avci" | "h264_intra" | "h264-intra" => Ok(Self::AvcIntra),
            "mpeg2" | "mpeg2video" | "m2v" | "xdcam" => Ok(Self::Mpeg2),
            "prores_proxy" | "prores-proxy" | "apco" => Ok(Self::ProResProxy),
            "prores_lt" | "prores-lt" | "apcs" => Ok(Self::ProResLt),
            "prores" | "prores_422" | "prores-422" | "prores422" | "apcn" => Ok(Self::ProRes422),
            "prores_hq" | "prores-hq" | "prores_422_hq" | "prores422hq" | "apch" => {
                Ok(Self::ProRes422Hq)
            }
            "hevc" | "h265" | "hvc1" => Ok(Self::Hevc),
            "ffv1" | "v_ffv1" => Ok(Self::Ffv1),
            "dv" | "dvvideo" | "dvcpro" => Ok(Self::Dv),
            "uncompressed" | "raw" | "uyvy" | "yuv422" => Ok(Self::UncompressedYuv422),
            other => Err(format!(
                "Unsupported MXF video codec {other:?} (expected h264, avc_intra, mpeg2, prores_proxy, prores_lt, prores_422, prores_422_hq, hevc, ffv1, dv, or uncompressed)"
            )),
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Self::H264 => "h264",
            Self::AvcIntra => "avc_intra",
            Self::Mpeg2 => "mpeg2",
            Self::ProResProxy => "prores_proxy",
            Self::ProResLt => "prores_lt",
            Self::ProRes422 => "prores_422",
            Self::ProRes422Hq => "prores_422_hq",
            Self::Hevc => "hevc",
            Self::Ffv1 => "ffv1",
            Self::Dv => "dv",
            Self::UncompressedYuv422 => "uncompressed",
        }
    }

    pub fn essence_container_ul(self) -> Ul {
        match self {
            Self::H264 | Self::AvcIntra => UL_EC_AVC_FRAME,
            Self::Mpeg2 => UL_EC_MPEG2_FRAME,
            Self::ProResProxy | Self::ProResLt | Self::ProRes422 | Self::ProRes422Hq => {
                UL_EC_PRORES_FRAME
            }
            Self::Hevc => UL_EC_HEVC_FRAME,
            Self::Ffv1 => UL_EC_FFV1_FRAME,
            Self::Dv => UL_EC_DV_FRAME,
            Self::UncompressedYuv422 => UL_EC_UNCOMPRESSED_FRAME,
        }
    }

    pub fn picture_coding_ul(self) -> Ul {
        match self {
            Self::H264 => UL_PIC_H264,
            Self::AvcIntra => UL_PIC_AVC_INTRA,
            Self::Mpeg2 => UL_PIC_MPEG2,
            Self::ProResProxy => UL_PIC_PRORES_PROXY,
            Self::ProResLt => UL_PIC_PRORES_LT,
            Self::ProRes422 => UL_PIC_PRORES_422,
            Self::ProRes422Hq => UL_PIC_PRORES_422_HQ,
            Self::Hevc => UL_PIC_HEVC,
            Self::Ffv1 => UL_PIC_FFV1,
            Self::Dv => UL_PIC_DV,
            Self::UncompressedYuv422 => UL_PIC_UNCOMPRESSED_YUV422,
        }
    }

    pub fn from_coding_ul(ul: Ul) -> Option<Self> {
        if ul.matches_ignoring_version(&UL_PIC_H264) {
            Some(Self::H264)
        } else if ul.matches_ignoring_version(&UL_PIC_AVC_INTRA) {
            Some(Self::AvcIntra)
        } else if ul.matches_ignoring_version(&UL_PIC_MPEG2) {
            Some(Self::Mpeg2)
        } else if ul.matches_ignoring_version(&UL_PIC_PRORES_PROXY) {
            Some(Self::ProResProxy)
        } else if ul.matches_ignoring_version(&UL_PIC_PRORES_LT) {
            Some(Self::ProResLt)
        } else if ul.matches_ignoring_version(&UL_PIC_PRORES_422) {
            Some(Self::ProRes422)
        } else if ul.matches_ignoring_version(&UL_PIC_PRORES_422_HQ) {
            Some(Self::ProRes422Hq)
        } else if ul.matches_ignoring_version(&UL_PIC_HEVC) {
            Some(Self::Hevc)
        } else if ul.matches_ignoring_version(&UL_PIC_FFV1) {
            Some(Self::Ffv1)
        } else if ul.matches_ignoring_version(&UL_PIC_DV) {
            Some(Self::Dv)
        } else if ul.matches_ignoring_version(&UL_PIC_UNCOMPRESSED_YUV422) {
            Some(Self::UncompressedYuv422)
        } else if ul.0[0..7] == [0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01]
            && ul.0[8..13] == [0x04, 0x01, 0x02, 0x02, 0x01]
        {
            // Broader SMPTE RP 224 MPEG/AVC/HEVC family fallback
            match ul.0[13] {
                0x01..=0x04 => Some(Self::Mpeg2),
                0x31 => Some(Self::H264),
                0x32 => Some(Self::AvcIntra),
                0x3A => Some(Self::Hevc),
                _ => None,
            }
        } else {
            None
        }
    }

    /// SMPTE ST 379-2 GC Picture Essence Element Type byte (byte 14 of element key).
    pub fn gc_element_type(self) -> u8 {
        match self {
            Self::H264 | Self::AvcIntra => 0x15, // ST 381-3 AVC frame-wrapped
            Self::Mpeg2 => 0x05,                 // ST 381-2 MPEG frame-wrapped
            Self::ProResProxy | Self::ProResLt | Self::ProRes422 | Self::ProRes422Hq => 0x17, // RDD 44 ProRes frame-wrapped
            Self::Hevc => 0x15,                  // ST 381-4 HEVC frame-wrapped
            Self::Ffv1 => 0x18,                  // ST 2124 FFV1 frame-wrapped
            Self::Dv => 0x02,                    // ST 383 DV-DIF frame-wrapped
            Self::UncompressedYuv422 => 0x02,    // ST 384 Uncompressed frame-wrapped
        }
    }

    pub fn is_all_intra(self) -> bool {
        matches!(
            self,
            Self::AvcIntra
                | Self::ProResProxy
                | Self::ProResLt
                | Self::ProRes422
                | Self::ProRes422Hq
                | Self::Ffv1
                | Self::Dv
                | Self::UncompressedYuv422
        )
    }

    pub fn prores_profile(self) -> Option<ProResProfile> {
        match self {
            Self::ProResProxy => Some(ProResProfile::Proxy),
            Self::ProResLt => Some(ProResProfile::Lt),
            Self::ProRes422 => Some(ProResProfile::Standard),
            Self::ProRes422Hq => Some(ProResProfile::Hq),
            _ => None,
        }
    }

    pub fn default_component_depth(self) -> u32 {
        match self {
            Self::ProResProxy | Self::ProResLt | Self::ProRes422 | Self::ProRes422Hq => 10,
            _ => 8,
        }
    }

    pub fn default_subsampling(self) -> (u32, u32) {
        match self {
            Self::ProResProxy
            | Self::ProResLt
            | Self::ProRes422
            | Self::ProRes422Hq
            | Self::UncompressedYuv422 => (2, 1), // 4:2:2
            _ => (2, 2), // 4:2:0
        }
    }
}

/// Audio codecs integrated with MXF OP1a (multi-track supported).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MxfAudioCodec {
    Pcm16Le,
    Pcm24Le,
    Pcm32Le,
    Pcm16Be,
    Pcm24Be,
    Ac3,
    Aac,
    Mp2,
    Flac,
}

impl MxfAudioCodec {
    pub fn parse(raw: &str) -> R<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "pcm16" | "pcm_s16le" | "s16le" | "pcm16le" => Ok(Self::Pcm16Le),
            "pcm" | "pcm24" | "pcm_s24le" | "s24le" | "pcm24le" | "bwf" | "aes3" => {
                Ok(Self::Pcm24Le)
            }
            "pcm32" | "pcm_s32le" | "s32le" | "pcm32le" => Ok(Self::Pcm32Le),
            "pcm16be" | "pcm_s16be" | "s16be" => Ok(Self::Pcm16Be),
            "pcm24be" | "pcm_s24be" | "s24be" => Ok(Self::Pcm24Be),
            "ac3" | "ac-3" | "dolby" => Ok(Self::Ac3),
            "aac" | "aac_lc" | "aac-lc" => Ok(Self::Aac),
            "mp2" | "mpeg2_audio" => Ok(Self::Mp2),
            "flac" => Ok(Self::Flac),
            other => Err(format!(
                "Unsupported MXF audio codec {other:?} (expected pcm16, pcm24, pcm32, pcm16be, pcm24be, ac3, aac, mp2, or flac)"
            )),
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Self::Pcm16Le => "pcm16",
            Self::Pcm24Le => "pcm24",
            Self::Pcm32Le => "pcm32",
            Self::Pcm16Be => "pcm16be",
            Self::Pcm24Be => "pcm24be",
            Self::Ac3 => "ac3",
            Self::Aac => "aac",
            Self::Mp2 => "mp2",
            Self::Flac => "flac",
        }
    }

    pub fn is_pcm(self) -> bool {
        matches!(
            self,
            Self::Pcm16Le | Self::Pcm24Le | Self::Pcm32Le | Self::Pcm16Be | Self::Pcm24Be
        )
    }

    pub fn bits_per_sample(self) -> u32 {
        match self {
            Self::Pcm16Le | Self::Pcm16Be => 16,
            Self::Pcm24Le | Self::Pcm24Be => 24,
            Self::Pcm32Le => 32,
            Self::Ac3 | Self::Aac | Self::Mp2 | Self::Flac => 16,
        }
    }

    pub fn bytes_per_sample(self) -> u32 {
        self.bits_per_sample() / 8
    }

    pub fn essence_container_ul(self) -> Ul {
        match self {
            Self::Pcm16Le | Self::Pcm24Le | Self::Pcm32Le => UL_EC_BWF_FRAME,
            Self::Pcm16Be | Self::Pcm24Be => UL_EC_AES3_FRAME,
            _ => UL_EC_BWF_FRAME,
        }
    }

    pub fn compression_ul(self) -> Ul {
        match self {
            Self::Pcm16Le | Self::Pcm24Le | Self::Pcm32Le => UL_SND_PCM_LE,
            Self::Pcm16Be | Self::Pcm24Be => UL_SND_PCM_BE,
            Self::Ac3 => UL_SND_AC3,
            Self::Aac => UL_SND_AAC,
            Self::Mp2 => UL_SND_MP2,
            Self::Flac => UL_SND_FLAC,
        }
    }

    pub fn from_compression_ul(ul: Ul, bits: u32) -> Self {
        if ul.matches_ignoring_version(&UL_SND_AC3) {
            Self::Ac3
        } else if ul.matches_ignoring_version(&UL_SND_AAC) {
            Self::Aac
        } else if ul.matches_ignoring_version(&UL_SND_MP2) {
            Self::Mp2
        } else if ul.matches_ignoring_version(&UL_SND_FLAC) {
            Self::Flac
        } else if ul.matches_ignoring_version(&UL_SND_PCM_BE) {
            if bits == 16 { Self::Pcm16Be } else { Self::Pcm24Be }
        } else {
            match bits {
                16 => Self::Pcm16Le,
                32 => Self::Pcm32Le,
                _ => Self::Pcm24Le,
            }
        }
    }

    /// SMPTE ST 379-2 GC Sound Essence Element Type byte (byte 14).
    pub fn gc_element_type(self) -> u8 {
        match self {
            Self::Pcm16Le | Self::Pcm24Le | Self::Pcm32Le => 0x01, // BWF frame-wrapped
            Self::Pcm16Be | Self::Pcm24Be => 0x03,                 // AES3 frame-wrapped
            Self::Ac3 | Self::Aac | Self::Mp2 | Self::Flac => 0x05, // Compressed sound frame-wrapped
        }
    }
}

/// Colour space tagging written to CDCI Picture Essence Descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MxfColorSpace {
    #[default]
    Bt709,
    Bt601,
    PqBt2020,
    HlgBt2020,
    Bt2020Sdr,
}

impl MxfColorSpace {
    pub fn parse(raw: &str) -> R<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "bt709" | "709" | "rec709" => Ok(Self::Bt709),
            "bt601" | "601" | "rec601" | "sd" => Ok(Self::Bt601),
            "pq" | "smpte2084" | "st2084" | "hdr10" | "bt2020_pq" => Ok(Self::PqBt2020),
            "hlg" | "arib-std-b67" | "bt2020_hlg" => Ok(Self::HlgBt2020),
            "bt2020" | "2020" | "bt2020_sdr" => Ok(Self::Bt2020Sdr),
            other => Err(format!(
                "Unsupported MXF colour space {other:?} (expected bt709, bt601, pq, hlg, or bt2020)"
            )),
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Self::Bt709 => "bt709",
            Self::Bt601 => "bt601",
            Self::PqBt2020 => "pq",
            Self::HlgBt2020 => "hlg",
            Self::Bt2020Sdr => "bt2020",
        }
    }

    pub fn transfer_ul(self) -> Ul {
        match self {
            Self::Bt709 => UL_TRANSFER_BT709,
            Self::Bt601 => UL_TRANSFER_BT601,
            Self::PqBt2020 => UL_TRANSFER_PQ,
            Self::HlgBt2020 => UL_TRANSFER_HLG,
            Self::Bt2020Sdr => UL_TRANSFER_BT2020,
        }
    }

    pub fn coding_equations_ul(self) -> Ul {
        match self {
            Self::Bt709 => UL_CODING_EQ_BT709,
            Self::Bt601 => UL_CODING_EQ_BT601,
            Self::PqBt2020 | Self::HlgBt2020 | Self::Bt2020Sdr => UL_CODING_EQ_BT2020,
        }
    }

    pub fn primaries_ul(self) -> Ul {
        match self {
            Self::Bt709 => UL_PRIMARIES_BT709,
            Self::Bt601 => UL_PRIMARIES_BT601,
            Self::PqBt2020 | Self::HlgBt2020 | Self::Bt2020Sdr => UL_PRIMARIES_BT2020,
        }
    }

    pub fn from_uls(transfer: Option<Ul>, primaries: Option<Ul>) -> Self {
        if let Some(t) = transfer {
            if t.matches_ignoring_version(&UL_TRANSFER_PQ) {
                return Self::PqBt2020;
            }
            if t.matches_ignoring_version(&UL_TRANSFER_HLG) {
                return Self::HlgBt2020;
            }
            if t.matches_ignoring_version(&UL_TRANSFER_BT2020) {
                return Self::Bt2020Sdr;
            }
            if t.matches_ignoring_version(&UL_TRANSFER_BT601) {
                return Self::Bt601;
            }
        }
        if let Some(p) = primaries {
            if p.matches_ignoring_version(&UL_PRIMARIES_BT2020) {
                return Self::Bt2020Sdr;
            }
            if p.matches_ignoring_version(&UL_PRIMARIES_BT601) {
                return Self::Bt601;
            }
        }
        Self::Bt709
    }
}

/// Index Table generation mode for `MxfWriter`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum IndexMode {
    /// Emit CBR when all written content packages have identical byte size and
    /// all frames are intra keyframes; otherwise emit VBR IndexEntryArray.
    #[default]
    Auto,
    /// Always emit a full VBR IndexEntryArray with per-edit-unit offsets and flags.
    Vbr,
    /// Emit CBR Index Table when all content packages have identical byte size
    /// (falls back to VBR if sizes vary so the index is never inaccurate).
    Cbr,
}

impl IndexMode {
    pub fn parse(raw: &str) -> R<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "vbr" => Ok(Self::Vbr),
            "cbr" => Ok(Self::Cbr),
            other => Err(format!(
                "Unsupported MXF index mode {other:?} (expected auto, vbr, or cbr)"
            )),
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Vbr => "vbr",
            Self::Cbr => "cbr",
        }
    }
}

// ---------------------------------------------------------------------------
// SMPTE ST 12-1 Timecode (NDF and Drop-Frame)
// ---------------------------------------------------------------------------

/// SMPTE ST 12-1 timecode value (`HH:MM:SS:FF` for NDF or `HH:MM:SS;FF` for DF).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SmpteTimecode {
    pub hours: u8,
    pub minutes: u8,
    pub seconds: u8,
    pub frames: u8,
    pub drop_frame: bool,
}

impl Default for SmpteTimecode {
    fn default() -> Self {
        Self {
            hours: 1,
            minutes: 0,
            seconds: 0,
            frames: 0,
            drop_frame: false,
        }
    }
}

impl SmpteTimecode {
    pub fn new(hours: u8, minutes: u8, seconds: u8, frames: u8, drop_frame: bool) -> R<Self> {
        if hours >= 24 {
            return Err(format!("Timecode hours must be 0..23, got {hours}"));
        }
        if minutes >= 60 {
            return Err(format!("Timecode minutes must be 0..59, got {minutes}"));
        }
        if seconds >= 60 {
            return Err(format!("Timecode seconds must be 0..59, got {seconds}"));
        }
        if frames >= 120 {
            return Err(format!("Timecode frames out of range: {frames}"));
        }
        Ok(Self {
            hours,
            minutes,
            seconds,
            frames,
            drop_frame,
        })
    }

    /// Parse `HH:MM:SS:FF` (non-drop-frame) or `HH:MM:SS;FF` (drop-frame).
    pub fn parse(raw: &str) -> R<Self> {
        let s = raw.trim();
        let drop_frame = s.contains(';');
        let parts: Vec<&str> = s.split([':', ';']).collect();
        if parts.len() != 4 {
            return Err(format!(
                "Invalid SMPTE timecode {raw:?} (expected HH:MM:SS:FF or HH:MM:SS;FF)"
            ));
        }
        let h = parts[0]
            .parse::<u8>()
            .map_err(|_| format!("Invalid timecode hours in {raw:?}"))?;
        let m = parts[1]
            .parse::<u8>()
            .map_err(|_| format!("Invalid timecode minutes in {raw:?}"))?;
        let sec = parts[2]
            .parse::<u8>()
            .map_err(|_| format!("Invalid timecode seconds in {raw:?}"))?;
        let f = parts[3]
            .parse::<u8>()
            .map_err(|_| format!("Invalid timecode frames in {raw:?}"))?;
        Self::new(h, m, sec, f, drop_frame)
    }

    /// Format as `HH:MM:SS:FF` (NDF) or `HH:MM:SS;FF` (DF).
    pub fn format(self) -> String {
        let sep = if self.drop_frame { ';' } else { ':' };
        format!(
            "{:02}:{:02}:{:02}{}{:02}",
            self.hours, self.minutes, self.seconds, sep, self.frames
        )
    }

    /// Convert to linear frame number from `00:00:00:00` for the given rounded timecode base.
    pub fn to_frame_number(self, rounded_base: u16) -> i64 {
        let base = i64::from(rounded_base.max(1));
        let h = i64::from(self.hours);
        let m = i64::from(self.minutes);
        let s = i64::from(self.seconds);
        let f = i64::from(self.frames);
        if !self.drop_frame || (rounded_base != 30 && rounded_base != 60) {
            ((h * 3600) + (m * 60) + s) * base + f
        } else {
            let drop_frames = if rounded_base == 60 { 4i64 } else { 2i64 };
            let total_minutes = h * 60 + m;
            let dropped = drop_frames * (total_minutes - (total_minutes / 10));
            ((h * 3600) + (m * 60) + s) * base + f - dropped
        }
    }

    /// Convert a linear frame number from `00:00:00:00` back into SMPTE 12M timecode.
    pub fn from_frame_number(frame: i64, rounded_base: u16, drop_frame: bool) -> Self {
        let base = i64::from(rounded_base.max(1));
        let mut fc = frame.max(0);
        if !drop_frame || (rounded_base != 30 && rounded_base != 60) {
            let frames_per_day = 24 * 3600 * base;
            fc %= frames_per_day;
            let frames = (fc % base) as u8;
            let total_sec = fc / base;
            let seconds = (total_sec % 60) as u8;
            let total_min = total_sec / 60;
            let minutes = (total_min % 60) as u8;
            let hours = ((total_min / 60) % 24) as u8;
            Self {
                hours,
                minutes,
                seconds,
                frames,
                drop_frame: false,
            }
        } else {
            let drop_frames = if rounded_base == 60 { 4i64 } else { 2i64 };
            let frames_per_min = base * 60 - drop_frames;
            let frames_per_10min = base * 600 - drop_frames * 9;
            let frames_per_day = frames_per_10min * 6 * 24;
            fc %= frames_per_day;

            let ten_min_blocks = fc / frames_per_10min;
            let rem = fc % frames_per_10min;
            let extra_min = if rem < base * 60 {
                0
            } else {
                1 + (rem - base * 60) / frames_per_min
            };
            let dropped = drop_frames * (9 * ten_min_blocks + extra_min);
            let adjusted = fc + dropped;
            let frames = (adjusted % base) as u8;
            let total_sec = adjusted / base;
            let seconds = (total_sec % 60) as u8;
            let total_min = total_sec / 60;
            let minutes = (total_min % 60) as u8;
            let hours = ((total_min / 60) % 24) as u8;
            Self {
                hours,
                minutes,
                seconds,
                frames,
                drop_frame: true,
            }
        }
    }

    /// Pack into SMPTE ST 12-1 8-byte BCD timecode array (used in ST 385 System Item).
    pub fn to_smpte12m_bytes(self) -> [u8; 8] {
        let mut out = [0u8; 8];
        let f_tens = (self.frames / 10) & 0x03;
        let f_units = self.frames % 10;
        let s_tens = (self.seconds / 10) & 0x07;
        let s_units = self.seconds % 10;
        let m_tens = (self.minutes / 10) & 0x07;
        let m_units = self.minutes % 10;
        let h_tens = (self.hours / 10) & 0x03;
        let h_units = self.hours % 10;
        // Byte 0: bit 6 = drop-frame flag, bits 5..4 = frame tens, bits 3..0 = frame units
        out[0] = (if self.drop_frame { 0x40 } else { 0x00 }) | (f_tens << 4) | f_units;
        out[1] = (s_tens << 4) | s_units;
        out[2] = (m_tens << 4) | m_units;
        out[3] = (h_tens << 4) | h_units;
        out
    }

    /// Unpack SMPTE ST 12-1 8-byte BCD timecode array from ST 385 System Item.
    pub fn from_smpte12m_bytes(bytes: &[u8; 8]) -> Self {
        let drop_frame = (bytes[0] & 0x40) != 0;
        let frames = ((bytes[0] >> 4) & 0x03) * 10 + (bytes[0] & 0x0F);
        let seconds = ((bytes[1] >> 4) & 0x07) * 10 + (bytes[1] & 0x0F);
        let minutes = ((bytes[2] >> 4) & 0x07) * 10 + (bytes[2] & 0x0F);
        let hours = ((bytes[3] >> 4) & 0x03) * 10 + (bytes[3] & 0x0F);
        Self {
            hours: hours.min(23),
            minutes: minutes.min(59),
            seconds: seconds.min(59),
            frames,
            drop_frame,
        }
    }
}

// ---------------------------------------------------------------------------
// BER & KLV Primitives (SMPTE ST 336)
// ---------------------------------------------------------------------------

/// Encode a length using minimal BER encoding (SMPTE ST 336).
pub fn encode_ber(len: u64) -> Vec<u8> {
    if len < 0x80 {
        vec![len as u8]
    } else if len <= 0xFF {
        vec![0x81, len as u8]
    } else if len <= 0xFFFF {
        let b = (len as u16).to_be_bytes();
        vec![0x82, b[0], b[1]]
    } else if len <= 0xFF_FFFF {
        vec![
            0x83,
            ((len >> 16) & 0xFF) as u8,
            ((len >> 8) & 0xFF) as u8,
            (len & 0xFF) as u8,
        ]
    } else if len <= 0xFFFF_FFFF {
        let b = (len as u32).to_be_bytes();
        vec![0x84, b[0], b[1], b[2], b[3]]
    } else {
        let b = len.to_be_bytes();
        vec![0x88, b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]
    }
}

/// Encode a length as fixed 4-byte BER (`0x83` + 24-bit big-endian), standard for MXF headers.
pub fn encode_ber4(len: u64) -> R<[u8; 4]> {
    if len > 0x00FF_FFFF {
        return Err(format!("Length {len} exceeds 4-byte BER capacity"));
    }
    Ok([
        0x83,
        ((len >> 16) & 0xFF) as u8,
        ((len >> 8) & 0xFF) as u8,
        (len & 0xFF) as u8,
    ])
}

/// Encode a length as fixed 9-byte BER (`0x88` + 64-bit big-endian) for large essence elements.
pub fn encode_ber9(len: u64) -> [u8; 9] {
    let b = len.to_be_bytes();
    [0x88, b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]
}

/// Decode a BER length from a byte slice, returning `(value, bytes_consumed)`.
pub fn decode_ber_slice(bytes: &[u8]) -> R<(u64, usize)> {
    let first = *bytes
        .first()
        .ok_or_else(|| "Truncated BER length".to_owned())?;
    if (first & 0x80) == 0 {
        return Ok((u64::from(first), 1));
    }
    let count = usize::from(first & 0x7F);
    if count == 0 {
        return Err("Indefinite BER length (0x80) is not permitted in MXF".into());
    }
    if count > 8 {
        return Err(format!("BER length byte count {count} exceeds 8 bytes"));
    }
    if bytes.len() < 1 + count {
        return Err("Truncated multi-byte BER length".into());
    }
    let mut val = 0u64;
    for &b in &bytes[1..1 + count] {
        val = (val << 8) | u64::from(b);
    }
    Ok((val, 1 + count))
}

/// Read a BER length directly from a `Read` stream, returning `(value, bytes_consumed)`.
pub fn read_ber<T: Read>(reader: &mut T) -> R<(u64, usize)> {
    let mut first = [0u8; 1];
    reader
        .read_exact(&mut first)
        .map_err(|e| format!("Read BER length: {e}"))?;
    if (first[0] & 0x80) == 0 {
        return Ok((u64::from(first[0]), 1));
    }
    let count = usize::from(first[0] & 0x7F);
    if count == 0 {
        return Err("Indefinite BER length (0x80) is not permitted in MXF".into());
    }
    if count > 8 {
        return Err(format!("BER length byte count {count} exceeds 8 bytes"));
    }
    let mut buf = [0u8; 8];
    reader
        .read_exact(&mut buf[..count])
        .map_err(|e| format!("Read BER value bytes: {e}"))?;
    let mut val = 0u64;
    for &b in &buf[..count] {
        val = (val << 8) | u64::from(b);
    }
    Ok((val, 1 + count))
}

/// Parsed KLV packet header (position and sizes in file).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KlvHeader {
    /// Byte offset of the 16-byte Key in the file.
    pub offset: u64,
    /// 16-byte SMPTE Universal Label.
    pub key: Ul,
    /// Byte length of the BER field (1..=9).
    pub ber_len: usize,
    /// Byte length of the Value payload.
    pub value_len: u64,
}

impl KlvHeader {
    pub fn value_offset(&self) -> u64 {
        self.offset + 16 + self.ber_len as u64
    }

    pub fn next_offset(&self) -> u64 {
        self.value_offset().saturating_add(self.value_len)
    }

    pub fn total_len(&self) -> u64 {
        16 + self.ber_len as u64 + self.value_len
    }
}

/// Read the next KLV header at the current stream position, returning `Ok(None)` at EOF.
pub fn read_klv_header<T: Read + Seek>(reader: &mut T, file_len: u64) -> R<Option<KlvHeader>> {
    let offset = reader
        .stream_position()
        .map_err(|e| format!("Seek position: {e}"))?;
    if offset >= file_len {
        return Ok(None);
    }
    if file_len - offset < 17 {
        return Err(format!(
            "Truncated KLV header at offset {offset} (only {} bytes remain)",
            file_len - offset
        ));
    }
    let mut key = [0u8; 16];
    reader
        .read_exact(&mut key)
        .map_err(|e| format!("Read KLV key at {offset}: {e}"))?;
    let (value_len, ber_len) = read_ber(reader)?;
    let hdr = KlvHeader {
        offset,
        key: Ul(key),
        ber_len,
        value_len,
    };
    if hdr.next_offset() > file_len {
        return Err(format!(
            "KLV payload at offset {offset} (len {value_len}) extends past EOF ({file_len})"
        ));
    }
    Ok(Some(hdr))
}

/// Write a complete KLV packet with canonical 4-byte BER (or 9-byte BER if > 16 MiB).
fn write_klv<W: Write>(w: &mut W, key: Ul, value: &[u8]) -> R<u64> {
    w.write_all(&key.0)
        .map_err(|e| format!("Write KLV key: {e}"))?;
    let len = value.len() as u64;
    let ber_bytes = if len <= 0x00FF_FFFF {
        let b = encode_ber4(len)?;
        w.write_all(&b)
            .map_err(|e| format!("Write KLV BER4: {e}"))?;
        4u64
    } else {
        let b = encode_ber9(len);
        w.write_all(&b)
            .map_err(|e| format!("Write KLV BER9: {e}"))?;
        9u64
    };
    w.write_all(value)
        .map_err(|e| format!("Write KLV value: {e}"))?;
    Ok(16 + ber_bytes + len)
}

/// Write a KLV Fill item to align the current stream position to `kag_size` bytes.
fn write_kag_fill<W: Write>(w: &mut W, current_pos: u64, kag_size: u32) -> R<u64> {
    let kag = u64::from(kag_size);
    if kag <= 1 {
        return Ok(0);
    }
    let rem = current_pos % kag;
    if rem == 0 {
        return Ok(0);
    }
    let mut pad = kag - rem;
    // Minimum KLV Fill packet size is 17 bytes (16B key + 1B short BER 0x00).
    // With 4-byte BER it is 20 bytes. If `pad < 20`, extend by one full KAG.
    if pad < 20 {
        pad += kag;
    }
    let payload_len = (pad - 20) as usize;
    let zeros = vec![0u8; payload_len];
    write_klv(w, KEY_FILL, &zeros)
}

/// True when the KLV key is a KLV Fill Item.
pub fn is_fill_key(key: Ul) -> bool {
    key.matches_ignoring_version(&KEY_FILL)
}

// ---------------------------------------------------------------------------
// Partition Pack & Random Index Pack Structures (SMPTE ST 377-1)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartitionKind {
    Header,
    Body,
    Footer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartitionStatus {
    OpenIncomplete,
    ClosedIncomplete,
    OpenComplete,
    ClosedComplete,
}

impl PartitionKind {
    fn key_byte(self) -> u8 {
        match self {
            Self::Header => 0x02,
            Self::Body => 0x03,
            Self::Footer => 0x04,
        }
    }
}

impl PartitionStatus {
    fn key_byte(self) -> u8 {
        match self {
            Self::OpenIncomplete => 0x01,
            Self::ClosedIncomplete => 0x02,
            Self::OpenComplete => 0x03,
            Self::ClosedComplete => 0x04,
        }
    }
}

pub fn partition_pack_key(kind: PartitionKind, status: PartitionStatus) -> Ul {
    let mut k = [0u8; 16];
    k[0..13].copy_from_slice(&PARTITION_PACK_PREFIX);
    k[13] = kind.key_byte();
    k[14] = status.key_byte();
    k[15] = 0x00;
    Ul(k)
}

pub fn classify_partition_key(key: Ul) -> Option<(PartitionKind, PartitionStatus)> {
    if key.0[0..13] != PARTITION_PACK_PREFIX || key.0[15] != 0x00 {
        return None;
    }
    let kind = match key.0[13] {
        0x02 => PartitionKind::Header,
        0x03 => PartitionKind::Body,
        0x04 => PartitionKind::Footer,
        _ => return None,
    };
    let status = match key.0[14] {
        0x01 => PartitionStatus::OpenIncomplete,
        0x02 => PartitionStatus::ClosedIncomplete,
        0x03 => PartitionStatus::OpenComplete,
        0x04 => PartitionStatus::ClosedComplete,
        _ => return None,
    };
    Some((kind, status))
}

/// True when the Operational Pattern UL is SMPTE ST 378 OP1a.
pub fn is_op1a_ul(ul: Ul) -> bool {
    ul.0[0..7] == [0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01]
        && ul.0[8..14] == [0x0D, 0x01, 0x02, 0x01, 0x01, 0x01]
        && ul.0[15] == 0x00
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartitionPack {
    pub kind: PartitionKind,
    pub status: PartitionStatus,
    pub file_offset: u64,
    pub major_version: u16,
    pub minor_version: u16,
    pub kag_size: u32,
    pub this_partition: u64,
    pub previous_partition: u64,
    pub footer_partition: u64,
    pub header_byte_count: u64,
    pub index_byte_count: u64,
    pub index_sid: u32,
    pub body_offset: u64,
    pub body_sid: u32,
    pub operational_pattern: Ul,
    pub essence_containers: Vec<Ul>,
    /// File byte offset immediately after the Partition Pack KLV (+ its KAG Fill).
    pub after_pack_offset: u64,
    /// File byte offset where essence data begins in this partition (if `body_sid != 0`).
    pub essence_start_offset: u64,
}

impl PartitionPack {
    fn encode_value(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(88 + self.essence_containers.len() * 16);
        buf.extend_from_slice(&self.major_version.to_be_bytes());
        buf.extend_from_slice(&self.minor_version.to_be_bytes());
        buf.extend_from_slice(&self.kag_size.to_be_bytes());
        buf.extend_from_slice(&self.this_partition.to_be_bytes());
        buf.extend_from_slice(&self.previous_partition.to_be_bytes());
        buf.extend_from_slice(&self.footer_partition.to_be_bytes());
        buf.extend_from_slice(&self.header_byte_count.to_be_bytes());
        buf.extend_from_slice(&self.index_byte_count.to_be_bytes());
        buf.extend_from_slice(&self.index_sid.to_be_bytes());
        buf.extend_from_slice(&self.body_offset.to_be_bytes());
        buf.extend_from_slice(&self.body_sid.to_be_bytes());
        buf.extend_from_slice(&self.operational_pattern.0);
        buf.extend_from_slice(&(self.essence_containers.len() as u32).to_be_bytes());
        buf.extend_from_slice(&16u32.to_be_bytes());
        for ul in &self.essence_containers {
            buf.extend_from_slice(&ul.0);
        }
        buf
    }

    fn decode(
        kind: PartitionKind,
        status: PartitionStatus,
        file_offset: u64,
        after_pack_offset: u64,
        bytes: &[u8],
    ) -> R<Self> {
        if bytes.len() < 88 {
            return Err(format!(
                "Partition Pack at {file_offset} is truncated ({} bytes < 88)",
                bytes.len()
            ));
        }
        let major_version = u16::from_be_bytes([bytes[0], bytes[1]]);
        let minor_version = u16::from_be_bytes([bytes[2], bytes[3]]);
        let kag_size = u32::from_be_bytes(bytes[4..8].try_into().unwrap());
        let this_partition = u64::from_be_bytes(bytes[8..16].try_into().unwrap());
        let previous_partition = u64::from_be_bytes(bytes[16..24].try_into().unwrap());
        let footer_partition = u64::from_be_bytes(bytes[24..32].try_into().unwrap());
        let header_byte_count = u64::from_be_bytes(bytes[32..40].try_into().unwrap());
        let index_byte_count = u64::from_be_bytes(bytes[40..48].try_into().unwrap());
        let index_sid = u32::from_be_bytes(bytes[48..52].try_into().unwrap());
        let body_offset = u64::from_be_bytes(bytes[52..60].try_into().unwrap());
        let body_sid = u32::from_be_bytes(bytes[60..64].try_into().unwrap());
        let mut op = [0u8; 16];
        op.copy_from_slice(&bytes[64..80]);
        let ec_count = u32::from_be_bytes(bytes[80..84].try_into().unwrap()) as usize;
        let ec_len = u32::from_be_bytes(bytes[84..88].try_into().unwrap()) as usize;
        if ec_count > 0 && ec_len != 16 {
            return Err(format!("Invalid EssenceContainers item length {ec_len}"));
        }
        if bytes.len() < 88 + ec_count * 16 {
            return Err("Partition Pack EssenceContainers batch truncated".into());
        }
        let mut essence_containers = Vec::with_capacity(ec_count);
        for i in 0..ec_count {
            let mut ul = [0u8; 16];
            ul.copy_from_slice(&bytes[88 + i * 16..88 + (i + 1) * 16]);
            essence_containers.push(Ul(ul));
        }
        Ok(Self {
            kind,
            status,
            file_offset,
            major_version,
            minor_version,
            kag_size,
            this_partition,
            previous_partition,
            footer_partition,
            header_byte_count,
            index_byte_count,
            index_sid,
            body_offset,
            body_sid,
            operational_pattern: Ul(op),
            essence_containers,
            after_pack_offset,
            essence_start_offset: 0,
        })
    }
}

/// One entry in a Random Index Pack (RIP).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RipEntry {
    pub body_sid: u32,
    pub byte_offset: u64,
}

fn encode_rip(entries: &[RipEntry]) -> Vec<u8> {
    // Value is entries (12 bytes each) + 4-byte OverallLength (includes 16B key + 4B BER4 + value)
    let value_len = entries.len() * 12 + 4;
    let overall_len = (16 + 4 + value_len) as u32;
    let mut buf = Vec::with_capacity(value_len);
    for e in entries {
        buf.extend_from_slice(&e.body_sid.to_be_bytes());
        buf.extend_from_slice(&e.byte_offset.to_be_bytes());
    }
    buf.extend_from_slice(&overall_len.to_be_bytes());
    buf
}

fn decode_rip(bytes: &[u8]) -> R<Vec<RipEntry>> {
    if bytes.len() < 4 || (bytes.len() - 4) % 12 != 0 {
        return Err(format!("Invalid Random Index Pack length {}", bytes.len()));
    }
    let count = (bytes.len() - 4) / 12;
    let mut entries = Vec::with_capacity(count);
    for i in 0..count {
        let base = i * 12;
        let body_sid = u32::from_be_bytes(bytes[base..base + 4].try_into().unwrap());
        let byte_offset = u64::from_be_bytes(bytes[base + 4..base + 12].try_into().unwrap());
        entries.push(RipEntry {
            body_sid,
            byte_offset,
        });
    }
    Ok(entries)
}

// ---------------------------------------------------------------------------
// Index Table Segment Structures (SMPTE ST 377-1 Section 11)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaEntry {
    pub pos_table_index: i8,
    pub slice: u8,
    pub element_delta: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndexEntry {
    pub temporal_offset: i8,
    pub key_frame_offset: i8,
    pub flags: u8,
    pub stream_offset: u64,
    pub slice_offsets: Vec<u32>,
}

impl IndexEntry {
    /// True when this edit unit is a random-access point (ST 377-1 Flags bit 7 = 0x80).
    pub fn is_random_access(&self) -> bool {
        (self.flags & 0x80) != 0
    }

    /// True when this edit unit carries a sequence header (Flags bit 6 = 0x40).
    pub fn has_sequence_header(&self) -> bool {
        (self.flags & 0x40) != 0
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndexTableSegment {
    pub instance_uid: Ul,
    pub index_edit_rate: Rational,
    pub index_start_position: i64,
    pub index_duration: i64,
    pub edit_unit_byte_count: u32,
    pub index_sid: u32,
    pub body_sid: u32,
    pub slice_count: u8,
    pub pos_table_count: u8,
    pub delta_entries: Vec<DeltaEntry>,
    pub index_entries: Vec<IndexEntry>,
}

impl IndexTableSegment {
    pub fn is_cbr(&self) -> bool {
        self.edit_unit_byte_count > 0 && self.index_entries.is_empty()
    }

    fn encode_local_set(&self) -> Vec<u8> {
        let mut s = LocalSetBuilder::new();
        s.put_ul(0x3C0A, self.instance_uid);
        s.put_rational(0x3F0B, self.index_edit_rate);
        s.put_i64(0x3F0C, self.index_start_position);
        s.put_i64(0x3F0D, self.index_duration);
        s.put_u32(0x3F05, self.edit_unit_byte_count);
        s.put_u32(0x3F06, self.index_sid);
        s.put_u32(0x3F07, self.body_sid);
        if self.slice_count > 0 {
            s.put_u8(0x3F08, self.slice_count);
        }
        if self.pos_table_count > 0 {
            s.put_u8(0x3F0E, self.pos_table_count);
        }
        if !self.delta_entries.is_empty() {
            let mut db = Vec::with_capacity(8 + self.delta_entries.len() * 6);
            db.extend_from_slice(&(self.delta_entries.len() as u32).to_be_bytes());
            db.extend_from_slice(&6u32.to_be_bytes());
            for d in &self.delta_entries {
                db.push(d.pos_table_index as u8);
                db.push(d.slice);
                db.extend_from_slice(&d.element_delta.to_be_bytes());
            }
            s.put_bytes(0x3F09, &db);
        }
        if !self.index_entries.is_empty() {
            let entry_len = 11 + usize::from(self.slice_count) * 4;
            let mut ib = Vec::with_capacity(8 + self.index_entries.len() * entry_len);
            ib.extend_from_slice(&(self.index_entries.len() as u32).to_be_bytes());
            ib.extend_from_slice(&(entry_len as u32).to_be_bytes());
            for e in &self.index_entries {
                ib.push(e.temporal_offset as u8);
                ib.push(e.key_frame_offset as u8);
                ib.push(e.flags);
                ib.extend_from_slice(&e.stream_offset.to_be_bytes());
                for idx in 0..usize::from(self.slice_count) {
                    let so = e.slice_offsets.get(idx).copied().unwrap_or(0);
                    ib.extend_from_slice(&so.to_be_bytes());
                }
            }
            s.put_bytes(0x3F0A, &ib);
        }
        s.finish()
    }

    fn decode(bytes: &[u8]) -> R<Self> {
        let tags = parse_local_set(bytes)?;
        let mut seg = Self {
            instance_uid: Ul::default(),
            index_edit_rate: Rational::new(25, 1),
            index_start_position: 0,
            index_duration: 0,
            edit_unit_byte_count: 0,
            index_sid: 0,
            body_sid: 0,
            slice_count: 0,
            pos_table_count: 0,
            delta_entries: Vec::new(),
            index_entries: Vec::new(),
        };
        let mut raw_index_entries: Option<&[u8]> = None;
        for (tag, val) in tags {
            match tag {
                0x3C0A if val.len() == 16 => seg.instance_uid = Ul(val.try_into().unwrap()),
                0x3F0B if val.len() == 8 => seg.index_edit_rate = read_rational(val),
                0x3F0C if val.len() == 8 => {
                    seg.index_start_position = i64::from_be_bytes(val.try_into().unwrap());
                }
                0x3F0D if val.len() == 8 => {
                    seg.index_duration = i64::from_be_bytes(val.try_into().unwrap());
                }
                0x3F05 if val.len() == 4 => {
                    seg.edit_unit_byte_count = u32::from_be_bytes(val.try_into().unwrap());
                }
                0x3F06 if val.len() == 4 => {
                    seg.index_sid = u32::from_be_bytes(val.try_into().unwrap());
                }
                0x3F07 if val.len() == 4 => {
                    seg.body_sid = u32::from_be_bytes(val.try_into().unwrap());
                }
                0x3F08 if !val.is_empty() => seg.slice_count = val[0],
                0x3F0E if !val.is_empty() => seg.pos_table_count = val[0],
                0x3F09 if val.len() >= 8 => {
                    let count = u32::from_be_bytes(val[0..4].try_into().unwrap()) as usize;
                    let elen = u32::from_be_bytes(val[4..8].try_into().unwrap()) as usize;
                    if elen >= 6 && val.len() >= 8 + count * elen {
                        for i in 0..count {
                            let off = 8 + i * elen;
                            seg.delta_entries.push(DeltaEntry {
                                pos_table_index: val[off] as i8,
                                slice: val[off + 1],
                                element_delta: u32::from_be_bytes(
                                    val[off + 2..off + 6].try_into().unwrap(),
                                ),
                            });
                        }
                    }
                }
                0x3F0A if val.len() >= 8 => {
                    raw_index_entries = Some(val);
                }
                _ => {}
            }
        }
        if let Some(val) = raw_index_entries {
            let count = u32::from_be_bytes(val[0..4].try_into().unwrap()) as usize;
            let elen = u32::from_be_bytes(val[4..8].try_into().unwrap()) as usize;
            let expected_min = 11 + usize::from(seg.slice_count) * 4;
            if elen >= expected_min && val.len() >= 8 + count * elen {
                seg.index_entries.reserve(count);
                for i in 0..count {
                    let off = 8 + i * elen;
                    let temporal_offset = val[off] as i8;
                    let key_frame_offset = val[off + 1] as i8;
                    let flags = val[off + 2];
                    let stream_offset =
                        u64::from_be_bytes(val[off + 3..off + 11].try_into().unwrap());
                    let mut slice_offsets = Vec::with_capacity(usize::from(seg.slice_count));
                    for s in 0..usize::from(seg.slice_count) {
                        let soff = off + 11 + s * 4;
                        slice_offsets.push(u32::from_be_bytes(
                            val[soff..soff + 4].try_into().unwrap(),
                        ));
                    }
                    seg.index_entries.push(IndexEntry {
                        temporal_offset,
                        key_frame_offset,
                        flags,
                        stream_offset,
                        slice_offsets,
                    });
                }
            }
        }
        Ok(seg)
    }
}

// ---------------------------------------------------------------------------
// Local Set Helpers & Primer Pack
// ---------------------------------------------------------------------------

struct LocalSetBuilder {
    buf: Vec<u8>,
}

impl LocalSetBuilder {
    fn new() -> Self {
        Self { buf: Vec::new() }
    }

    fn put_bytes(&mut self, tag: u16, data: &[u8]) {
        let len = data.len().min(u16::MAX as usize);
        self.buf.extend_from_slice(&tag.to_be_bytes());
        self.buf.extend_from_slice(&(len as u16).to_be_bytes());
        self.buf.extend_from_slice(&data[..len]);
    }

    fn put_ul(&mut self, tag: u16, ul: Ul) {
        self.put_bytes(tag, &ul.0);
    }

    fn put_umid(&mut self, tag: u16, umid: &[u8; 32]) {
        self.put_bytes(tag, umid);
    }

    fn put_u8(&mut self, tag: u16, v: u8) {
        self.put_bytes(tag, &[v]);
    }

    fn put_u16(&mut self, tag: u16, v: u16) {
        self.put_bytes(tag, &v.to_be_bytes());
    }

    fn put_u32(&mut self, tag: u16, v: u32) {
        self.put_bytes(tag, &v.to_be_bytes());
    }

    fn put_i64(&mut self, tag: u16, v: i64) {
        self.put_bytes(tag, &v.to_be_bytes());
    }

    fn put_rational(&mut self, tag: u16, r: Rational) {
        let mut b = [0u8; 8];
        b[0..4].copy_from_slice(&r.num.to_be_bytes());
        b[4..8].copy_from_slice(&r.den.to_be_bytes());
        self.put_bytes(tag, &b);
    }

    fn put_utf16be(&mut self, tag: u16, s: &str) {
        let mut b = Vec::with_capacity(s.len() * 2);
        for unit in s.encode_utf16() {
            b.extend_from_slice(&unit.to_be_bytes());
        }
        self.put_bytes(tag, &b);
    }

    fn put_ul_batch(&mut self, tag: u16, items: &[Ul]) {
        let mut b = Vec::with_capacity(8 + items.len() * 16);
        b.extend_from_slice(&(items.len() as u32).to_be_bytes());
        b.extend_from_slice(&16u32.to_be_bytes());
        for ul in items {
            b.extend_from_slice(&ul.0);
        }
        self.put_bytes(tag, &b);
    }

    fn finish(self) -> Vec<u8> {
        self.buf
    }
}

fn parse_local_set(bytes: &[u8]) -> R<Vec<(u16, &[u8])>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 4 <= bytes.len() {
        let tag = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]);
        let len = u16::from_be_bytes([bytes[pos + 2], bytes[pos + 3]]) as usize;
        pos += 4;
        if pos + len > bytes.len() {
            return Err(format!(
                "Local set tag 0x{tag:04x} length {len} exceeds remaining {} bytes",
                bytes.len() - pos
            ));
        }
        out.push((tag, &bytes[pos..pos + len]));
        pos += len;
    }
    Ok(out)
}

fn read_rational(bytes: &[u8]) -> Rational {
    if bytes.len() < 8 {
        return Rational::new(25, 1);
    }
    Rational {
        num: i32::from_be_bytes(bytes[0..4].try_into().unwrap()),
        den: i32::from_be_bytes(bytes[4..8].try_into().unwrap()),
    }
}

fn decode_utf16be(bytes: &[u8]) -> String {
    let mut units = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        let u = u16::from_be_bytes([pair[0], pair[1]]);
        if u == 0 {
            break;
        }
        units.push(u);
    }
    String::from_utf16_lossy(&units)
}

fn decode_ul_batch(bytes: &[u8]) -> Vec<Ul> {
    if bytes.len() < 8 {
        return Vec::new();
    }
    let count = u32::from_be_bytes(bytes[0..4].try_into().unwrap()) as usize;
    let elen = u32::from_be_bytes(bytes[4..8].try_into().unwrap()) as usize;
    if elen != 16 || bytes.len() < 8 + count * 16 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let mut ul = [0u8; 16];
        ul.copy_from_slice(&bytes[8 + i * 16..8 + (i + 1) * 16]);
        out.push(Ul(ul));
    }
    out
}

/// Build the standard Primer Pack mapping local tags to SMPTE ST 377-1 / RP 210 ULs.
fn build_primer_pack() -> Vec<u8> {
    const ENTRIES: &[(u16, [u8; 16])] = &[
        (0x3C0A, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x01,0x01,0x01,0x15,0x02,0x00,0x00,0x00,0x00]),
        (0x0102, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x05,0x20,0x07,0x01,0x08,0x00,0x00,0x00]),
        (0x3B02, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x07,0x02,0x01,0x10,0x02,0x04,0x00,0x00]),
        (0x3B05, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x03,0x01,0x02,0x01,0x05,0x00,0x00,0x00]),
        (0x3B07, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x03,0x01,0x02,0x01,0x04,0x00,0x00,0x00]),
        (0x3B03, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x06,0x01,0x01,0x04,0x02,0x01,0x00,0x00]),
        (0x3B06, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x06,0x01,0x01,0x04,0x06,0x04,0x00,0x00]),
        (0x3B09, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x05,0x01,0x02,0x02,0x03,0x00,0x00,0x00,0x00]),
        (0x3B0A, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x05,0x01,0x02,0x02,0x10,0x02,0x01,0x00,0x00]),
        (0x3B0B, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x05,0x01,0x02,0x02,0x10,0x02,0x02,0x00,0x00]),
        (0x3C09, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x05,0x20,0x07,0x01,0x01,0x00,0x00,0x00]),
        (0x3C01, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x05,0x20,0x07,0x01,0x02,0x01,0x00,0x00]),
        (0x3C02, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x05,0x20,0x07,0x01,0x03,0x01,0x00,0x00]),
        (0x3C03, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x05,0x20,0x07,0x01,0x04,0x00,0x00,0x00]),
        (0x3C04, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x05,0x20,0x07,0x01,0x05,0x01,0x00,0x00]),
        (0x3C05, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x05,0x20,0x07,0x01,0x07,0x00,0x00,0x00]),
        (0x3C06, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x07,0x02,0x01,0x10,0x02,0x03,0x00,0x00]),
        (0x1901, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x06,0x01,0x01,0x04,0x05,0x01,0x00,0x00]),
        (0x1902, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x06,0x01,0x01,0x04,0x05,0x02,0x00,0x00]),
        (0x2701, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x06,0x01,0x01,0x06,0x01,0x00,0x00,0x00]),
        (0x3F06, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x04,0x01,0x03,0x04,0x05,0x00,0x00,0x00,0x00]),
        (0x3F07, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x04,0x01,0x03,0x04,0x04,0x00,0x00,0x00,0x00]),
        (0x4401, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x01,0x01,0x01,0x15,0x10,0x00,0x00,0x00,0x00]),
        (0x4402, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x01,0x01,0x03,0x03,0x02,0x01,0x00,0x00,0x00]),
        (0x4403, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x06,0x01,0x01,0x04,0x06,0x05,0x00,0x00]),
        (0x4404, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x07,0x02,0x01,0x10,0x02,0x05,0x00,0x00]),
        (0x4405, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x07,0x02,0x01,0x10,0x01,0x03,0x00,0x00]),
        (0x4701, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x06,0x01,0x01,0x04,0x02,0x03,0x00,0x00]),
        (0x4801, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x01,0x07,0x01,0x01,0x00,0x00,0x00,0x00]),
        (0x4802, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x01,0x07,0x01,0x02,0x01,0x00,0x00,0x00]),
        (0x4803, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x06,0x01,0x01,0x04,0x02,0x04,0x00,0x00]),
        (0x4804, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x01,0x04,0x01,0x03,0x00,0x00,0x00,0x00]),
        (0x4B01, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x05,0x30,0x04,0x05,0x00,0x00,0x00,0x00]),
        (0x4B02, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x07,0x02,0x01,0x03,0x01,0x03,0x00,0x00]),
        (0x0201, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x04,0x07,0x01,0x00,0x00,0x00,0x00,0x00]),
        (0x0202, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x07,0x02,0x02,0x01,0x01,0x03,0x00,0x00]),
        (0x1001, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x06,0x01,0x01,0x04,0x06,0x09,0x00,0x00]),
        (0x1501, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x07,0x02,0x01,0x03,0x01,0x05,0x00,0x00]),
        (0x1502, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x04,0x04,0x01,0x01,0x02,0x06,0x00,0x00]),
        (0x1503, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x01,0x04,0x04,0x01,0x01,0x05,0x00,0x00,0x00]),
        (0x1101, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x06,0x01,0x01,0x03,0x01,0x00,0x00,0x00]),
        (0x1102, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x06,0x01,0x01,0x03,0x02,0x00,0x00,0x00]),
        (0x1201, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x07,0x02,0x01,0x03,0x01,0x04,0x00,0x00]),
        (0x3F01, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x04,0x06,0x01,0x01,0x04,0x06,0x0B,0x00,0x00]),
        (0x3001, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x01,0x04,0x06,0x01,0x01,0x00,0x00,0x00,0x00]),
        (0x3002, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x01,0x04,0x06,0x01,0x02,0x00,0x00,0x00,0x00]),
        (0x3004, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x06,0x01,0x01,0x04,0x01,0x02,0x00,0x00]),
        (0x3005, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x06,0x01,0x01,0x04,0x01,0x03,0x00,0x00]),
        (0x3006, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x05,0x06,0x01,0x01,0x03,0x05,0x00,0x00,0x00]),
        (0x3201, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x04,0x01,0x06,0x01,0x00,0x00,0x00,0x00]),
        (0x3202, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x01,0x04,0x01,0x05,0x02,0x01,0x00,0x00,0x00]),
        (0x3203, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x01,0x04,0x01,0x05,0x02,0x02,0x00,0x00,0x00]),
        (0x3204, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x01,0x04,0x01,0x05,0x01,0x07,0x00,0x00,0x00]),
        (0x3205, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x01,0x04,0x01,0x05,0x01,0x08,0x00,0x00,0x00]),
        (0x3208, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x01,0x04,0x01,0x05,0x01,0x0B,0x00,0x00,0x00]),
        (0x3209, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x01,0x04,0x01,0x05,0x01,0x0C,0x00,0x00,0x00]),
        (0x320C, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x01,0x04,0x01,0x03,0x01,0x04,0x00,0x00,0x00]),
        (0x320D, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x04,0x01,0x03,0x02,0x05,0x00,0x00,0x00]),
        (0x320E, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x01,0x04,0x01,0x01,0x01,0x01,0x00,0x00,0x00]),
        (0x3210, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x01,0x04,0x01,0x02,0x01,0x01,0x02,0x00,0x00]),
        (0x3212, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x05,0x04,0x01,0x03,0x01,0x06,0x00,0x00,0x00]),
        (0x3215, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x05,0x04,0x05,0x01,0x13,0x00,0x00,0x00,0x00]),
        (0x3219, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x09,0x04,0x01,0x02,0x01,0x01,0x06,0x01,0x00]),
        (0x321A, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x01,0x04,0x01,0x02,0x01,0x01,0x03,0x01,0x00]),
        (0x3301, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x04,0x01,0x05,0x03,0x0A,0x00,0x00,0x00]),
        (0x3302, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x01,0x04,0x01,0x05,0x01,0x05,0x00,0x00,0x00]),
        (0x3303, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x01,0x04,0x01,0x05,0x01,0x06,0x00,0x00,0x00]),
        (0x3304, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x01,0x04,0x01,0x05,0x03,0x03,0x00,0x00,0x00]),
        (0x3305, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x01,0x04,0x01,0x05,0x03,0x04,0x00,0x00,0x00]),
        (0x3306, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x04,0x01,0x05,0x03,0x05,0x00,0x00,0x00]),
        (0x3308, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x04,0x01,0x05,0x01,0x10,0x00,0x00,0x00]),
        (0x3D01, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x04,0x04,0x02,0x03,0x03,0x04,0x00,0x00,0x00]),
        (0x3D02, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x04,0x04,0x02,0x03,0x01,0x04,0x00,0x00,0x00]),
        (0x3D03, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x05,0x04,0x02,0x03,0x01,0x01,0x01,0x00,0x00]),
        (0x3D06, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x04,0x02,0x04,0x02,0x00,0x00,0x00,0x00]),
        (0x3D07, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x05,0x04,0x02,0x01,0x01,0x04,0x00,0x00,0x00]),
        (0x3D09, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x05,0x04,0x02,0x03,0x03,0x05,0x00,0x00,0x00]),
        (0x3D0A, [0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x05,0x04,0x02,0x03,0x02,0x01,0x00,0x00,0x00]),
        (TAG_CODEC_PRIVATE_CONFIG, UL_CODEC_PRIVATE_CONFIG.0),
    ];
    let mut buf = Vec::with_capacity(8 + ENTRIES.len() * 18);
    buf.extend_from_slice(&(ENTRIES.len() as u32).to_be_bytes());
    buf.extend_from_slice(&18u32.to_be_bytes());
    for &(tag, ref ul) in ENTRIES {
        buf.extend_from_slice(&tag.to_be_bytes());
        buf.extend_from_slice(ul);
    }
    buf
}

fn parse_primer_pack(bytes: &[u8]) -> BTreeMap<u16, Ul> {
    let mut map = BTreeMap::new();
    if bytes.len() < 8 {
        return map;
    }
    let count = u32::from_be_bytes(bytes[0..4].try_into().unwrap()) as usize;
    let elen = u32::from_be_bytes(bytes[4..8].try_into().unwrap()) as usize;
    if elen != 18 || bytes.len() < 8 + count * 18 {
        return map;
    }
    for i in 0..count {
        let off = 8 + i * 18;
        let tag = u16::from_be_bytes([bytes[off], bytes[off + 1]]);
        let mut ul = [0u8; 16];
        ul.copy_from_slice(&bytes[off + 2..off + 18]);
        map.insert(tag, Ul(ul));
    }
    map
}

/// Deterministic, neutral structural UID (zero MAC address, zero host ID, zero timestamp).
fn neutral_uid(namespace: u8, ordinal: u32) -> Ul {
    let mut b = [0u8; 16];
    b[0] = 0x10;
    b[1] = 0x20;
    b[2] = namespace;
    b[6] = 0x40;
    b[8] = 0x80;
    b[12..16].copy_from_slice(&ordinal.to_be_bytes());
    Ul(b)
}

/// Deterministic, neutral 32-byte SMPTE ST 330 Basic UMID (zero host/MAC/clock leakage).
fn neutral_umid(ordinal: u32) -> [u8; 32] {
    let mut u = [0u8; 32];
    // SMPTE ST 330 Universal Label for Basic UMID (no time/date/spatial method = 0x00)
    u[0..12].copy_from_slice(&[
        0x06, 0x0A, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x05, 0x01, 0x01, 0x0D, 0x00,
    ]);
    u[12] = 0x13; // length = 19 bytes follow
    u[13] = 0x00;
    u[14] = 0x00;
    u[15] = 0x00;
    u[28..32].copy_from_slice(&ordinal.to_be_bytes());
    u
}

// ---------------------------------------------------------------------------
// Track Specifications & Parsed Metadata
// ---------------------------------------------------------------------------

/// Picture track specification for MXF OP1a writing/reading.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MxfVideoTrackSpec {
    pub codec: MxfVideoCodec,
    pub width: u32,
    pub height: u32,
    pub edit_rate: Rational,
    pub aspect_ratio: Rational,
    pub interlaced: bool,
    pub top_field_first: bool,
    pub component_depth: u32,
    pub horiz_subsampling: u32,
    pub vert_subsampling: u32,
    pub color_space: MxfColorSpace,
    /// Optional out-of-band codec configuration (e.g. H.264 `avcC`, HEVC `hvcC`, FFV1 config).
    pub codec_private: Vec<u8>,
}

impl MxfVideoTrackSpec {
    pub fn new(codec: MxfVideoCodec, width: u32, height: u32, edit_rate: Rational) -> Self {
        let (hs, vs) = codec.default_subsampling();
        let aspect = if width > 0 && height > 0 {
            Rational::new(width as i32, height as i32).normalized()
        } else {
            Rational::new(16, 9)
        };
        Self {
            codec,
            width,
            height,
            edit_rate,
            aspect_ratio: aspect,
            interlaced: false,
            top_field_first: true,
            component_depth: codec.default_component_depth(),
            horiz_subsampling: hs,
            vert_subsampling: vs,
            color_space: MxfColorSpace::Bt709,
            codec_private: Vec::new(),
        }
    }
}

/// Sound track specification (one per distinct MXF audio essence track).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MxfAudioTrackSpec {
    pub track_name: String,
    pub codec: MxfAudioCodec,
    pub sample_rate: u32,
    pub channels: u32,
    pub bits_per_sample: u32,
    /// Optional out-of-band codec configuration (e.g. AAC AudioSpecificConfig).
    pub codec_private: Vec<u8>,
}

impl MxfAudioTrackSpec {
    pub fn pcm(track_name: impl Into<String>, sample_rate: u32, channels: u32, bits: u32) -> Self {
        let codec = match bits {
            16 => MxfAudioCodec::Pcm16Le,
            32 => MxfAudioCodec::Pcm32Le,
            _ => MxfAudioCodec::Pcm24Le,
        };
        Self {
            track_name: track_name.into(),
            codec,
            sample_rate: sample_rate.max(1),
            channels: channels.max(1),
            bits_per_sample: codec.bits_per_sample(),
            codec_private: Vec::new(),
        }
    }

    pub fn new(
        track_name: impl Into<String>,
        codec: MxfAudioCodec,
        sample_rate: u32,
        channels: u32,
    ) -> Self {
        Self {
            track_name: track_name.into(),
            codec,
            sample_rate: sample_rate.max(1),
            channels: channels.max(1),
            bits_per_sample: codec.bits_per_sample(),
            codec_private: Vec::new(),
        }
    }
}

/// Full configuration for creating an MXF OP1a file.
#[derive(Clone, Debug)]
pub struct MxfWriterConfig {
    /// Optional playback title written into MaterialPackage::Name (never provenance).
    pub title: String,
    pub video: Option<MxfVideoTrackSpec>,
    pub audio_tracks: Vec<MxfAudioTrackSpec>,
    pub start_timecode: SmpteTimecode,
    /// KLV Alignment Grid size in bytes (1 = unaligned, 512 or 4096 typical broadcast KAG).
    pub kag_size: u32,
    /// Index table mode (`Auto`, `Vbr`, `Cbr`).
    pub index_mode: IndexMode,
    /// If > 0, emit a new Body Partition Pack every `N` edit units.
    pub body_partition_interval_frames: u32,
    /// Embed SMPTE ST 385 System Item (with per-frame ST 12-1 BCD timecode) in every Content Package.
    pub include_system_item: bool,
    /// Write Random Index Pack (RIP) at end of file for O(1) partition lookup.
    pub write_rip: bool,
}

impl MxfWriterConfig {
    pub fn edit_rate(&self) -> Rational {
        if let Some(v) = &self.video {
            v.edit_rate
        } else {
            Rational::new(25, 1)
        }
    }
}

/// Metadata parsed from an MXF file's Header Metadata sets.
#[derive(Clone, Debug, Default)]
pub struct MxfHeaderMetadata {
    pub operational_pattern: Ul,
    pub essence_containers: Vec<Ul>,
    pub title: String,
    pub edit_rate: Option<Rational>,
    pub duration_edit_units: u64,
    pub start_timecode: Option<SmpteTimecode>,
    pub timecode_base: u16,
    pub video: Option<MxfParsedVideoTrack>,
    pub audio_tracks: Vec<MxfParsedAudioTrack>,
    pub identification_fields: Vec<MxfIdentificationInfo>,
    pub last_modified_date: [u8; 8],
    pub package_dates_nonzero: bool,
    pub primer_entries: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MxfIdentificationInfo {
    pub company_name: String,
    pub product_name: String,
    pub version_string: String,
    pub platform: String,
    pub modification_date: [u8; 8],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MxfParsedVideoTrack {
    pub track_id: u32,
    pub track_number: u32,
    pub track_name: String,
    pub codec: Option<MxfVideoCodec>,
    pub coding_ul: Ul,
    pub width: u32,
    pub height: u32,
    pub edit_rate: Rational,
    pub aspect_ratio: Rational,
    pub interlaced: bool,
    pub component_depth: u32,
    pub horiz_subsampling: u32,
    pub vert_subsampling: u32,
    pub color_space: MxfColorSpace,
    pub duration: i64,
    pub codec_private: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MxfParsedAudioTrack {
    pub track_id: u32,
    pub track_number: u32,
    pub track_name: String,
    pub codec: MxfAudioCodec,
    pub compression_ul: Ul,
    pub sample_rate: u32,
    pub channels: u32,
    pub bits_per_sample: u32,
    pub duration: i64,
    pub codec_private: Vec<u8>,
}

/// One complete OP1a Content Package (one edit unit: optional system item + video frame + N audio track packets).
#[derive(Clone, Debug, Default)]
pub struct MxfContentPackage {
    pub edit_unit: u64,
    pub timecode: Option<SmpteTimecode>,
    pub keyframe: bool,
    pub video: Option<Vec<u8>>,
    /// Audio payloads indexed by audio track index (`0..audio_tracks.len()`).
    pub audio: Vec<Vec<u8>>,
}

/// Result of seeking to an edit unit in an MXF file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MxfSeekResult {
    pub requested_edit_unit: u64,
    pub resolved_edit_unit: u64,
    pub keyframe_edit_unit: u64,
    pub file_offset: u64,
    pub stream_offset: u64,
    pub partition_index: usize,
    pub flags: u8,
    pub timecode: SmpteTimecode,
    pub via_index_table: bool,
    pub cbr_index: bool,
}

/// Cleanliness and SMPTE compliance audit report for an MXF file.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MxfValidationReport {
    pub valid_klv: bool,
    pub is_op1a: bool,
    pub has_header_partition: bool,
    pub has_footer_partition: bool,
    pub has_rip: bool,
    pub has_index_table: bool,
    pub partition_count: usize,
    pub index_segment_count: usize,
    pub indexed_edit_units: u64,
    pub clean_metadata: bool,
    pub findings: Vec<String>,
}

impl MxfValidationReport {
    pub fn is_valid(&self) -> bool {
        self.valid_klv
            && self.is_op1a
            && self.has_header_partition
            && self.clean_metadata
            && self.findings.is_empty()
    }
}

// ---------------------------------------------------------------------------
// Audio Sample Cadence Helper (exact NTSC 5-frame & integer cadences)
// ---------------------------------------------------------------------------

/// Compute exact audio sample count for edit unit `frame_index` at `sample_rate`
/// and `edit_rate` (`num/den`) with zero cumulative A/V drift (including exact
/// 48 kHz @ 29.97 fps `[1602, 1601, 1602, 1601, 1602]` = 8008 samples / 5 frames).
pub fn audio_samples_for_edit_unit(
    sample_rate: u32,
    edit_rate: Rational,
    frame_index: u64,
) -> usize {
    let sr = u128::from(sample_rate.max(1));
    let num = u128::from(edit_rate.num.max(1) as u32);
    let den = u128::from(edit_rate.den.max(1) as u32);
    let start = (u128::from(frame_index) * sr * den) / num;
    let end = (u128::from(frame_index + 1) * sr * den) / num;
    (end - start) as usize
}

// ---------------------------------------------------------------------------
// Generic Container Essence Element Keys (SMPTE ST 379-2)
// ---------------------------------------------------------------------------

fn picture_element_key(codec: MxfVideoCodec) -> Ul {
    let mut k = [0u8; 16];
    k[0..12].copy_from_slice(&GC_ESSENCE_PREFIX);
    k[12] = 0x15; // GC Picture Item
    k[13] = 0x01; // 1 picture element
    k[14] = codec.gc_element_type();
    k[15] = 0x00; // element #0
    Ul(k)
}

fn sound_element_key(codec: MxfAudioCodec, track_count: usize, track_index: usize) -> Ul {
    let mut k = [0u8; 16];
    k[0..12].copy_from_slice(&GC_ESSENCE_PREFIX);
    k[12] = 0x16; // GC Sound Item
    k[13] = track_count.clamp(1, 255) as u8;
    k[14] = codec.gc_element_type();
    k[15] = (track_index & 0xFF) as u8;
    Ul(k)
}

fn track_number_from_key(key: Ul) -> u32 {
    u32::from_be_bytes([key.0[12], key.0[13], key.0[14], key.0[15]])
}

fn is_gc_picture_key(key: Ul) -> bool {
    key.0[0..12] == GC_ESSENCE_PREFIX && matches!(key.0[12], 0x05 | 0x15)
}

fn is_gc_sound_key(key: Ul) -> bool {
    key.0[0..12] == GC_ESSENCE_PREFIX && matches!(key.0[12], 0x06 | 0x16)
}

fn is_system_item_key(key: Ul) -> bool {
    key.matches_ignoring_version(&KEY_SYSTEM_METADATA_PACK)
        || (key.0[0..12] == [0x06, 0x0E, 0x2B, 0x34, 0x02, 0x05, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01]
            && key.0[12] == 0x04)
}

/// Build a 57-byte SMPTE ST 385 System Metadata Pack carrying the edit unit's
/// SMPTE ST 12-1 timecode and continuity counter.
fn build_system_metadata_pack(
    continuity_count: u16,
    edit_rate: Rational,
    timecode: SmpteTimecode,
    has_picture: bool,
    has_sound: bool,
) -> [u8; 57] {
    let mut p = [0u8; 57];
    // Byte 0: System Metadata Bitmap
    // bit 7=0 (no user date), bit 6=0 (SMPTE UL), bit 5=1 (creation/timecode present),
    // bit 4=0, bit 3=picture present, bit 2=sound present, bit 1=0, bit 0=1 (SMPTE 12M)
    let mut bitmap = 0x21u8;
    if has_picture {
        bitmap |= 0x08;
    }
    if has_sound {
        bitmap |= 0x04;
    }
    p[0] = bitmap;
    // Byte 1: Content Package Rate code (ST 385 Table 2)
    let fps_approx = edit_rate.as_f64();
    let rate_code = if (fps_approx - 23.976).abs() < 0.05 {
        0x21
    } else if (fps_approx - 24.0).abs() < 0.05 {
        0x20
    } else if (fps_approx - 25.0).abs() < 0.05 {
        0x30
    } else if (fps_approx - 29.97).abs() < 0.05 {
        0x41
    } else if (fps_approx - 30.0).abs() < 0.05 {
        0x40
    } else if (fps_approx - 50.0).abs() < 0.05 {
        0x70
    } else if (fps_approx - 59.94).abs() < 0.05 {
        0x81
    } else if (fps_approx - 60.0).abs() < 0.05 {
        0x80
    } else {
        0x00
    };
    p[1] = rate_code;
    // Byte 2: Content Package Type (0x00 = standard frame-wrapped)
    p[2] = 0x00;
    // Bytes 3..5: Channel Handle (0x0000)
    // Bytes 5..7: Continuity Count (u16 big-endian)
    p[5..7].copy_from_slice(&continuity_count.to_be_bytes());
    // Bytes 7..23: SMPTE Universal Label (Content Package UL)
    p[7..23].copy_from_slice(&UL_OP1A_MULTI.0);
    // Bytes 23..40: Creation Date/Time Stamp (17 bytes: type=0x81 SMPTE 12M + 8B timecode + 8B zeros)
    p[23] = 0x81;
    p[24..32].copy_from_slice(&timecode.to_smpte12m_bytes());
    // Bytes 40..57: User Date/Time Stamp (zeros — no wall-clock provenance!)
    p
}

fn parse_system_metadata_pack_timecode(bytes: &[u8]) -> Option<SmpteTimecode> {
    if bytes.len() < 32 {
        return None;
    }
    if bytes[23] == 0x81 {
        let mut tc_bytes = [0u8; 8];
        tc_bytes.copy_from_slice(&bytes[24..32]);
        return Some(SmpteTimecode::from_smpte12m_bytes(&tc_bytes));
    }
    None
}

// ---------------------------------------------------------------------------
// Header Metadata Serialization (SMPTE ST 377-1)
// ---------------------------------------------------------------------------

fn metadata_set_key(class_hi: u8) -> Ul {
    let mut k = [0u8; 16];
    k[0..14].copy_from_slice(&METADATA_SET_PREFIX);
    k[14] = class_hi;
    k[15] = 0x00;
    Ul(k)
}

fn collect_essence_container_uls(cfg: &MxfWriterConfig) -> Vec<Ul> {
    let mut uls = Vec::new();
    if let Some(v) = &cfg.video {
        let ul = v.codec.essence_container_ul();
        if !uls.contains(&ul) {
            uls.push(ul);
        }
    }
    for a in &cfg.audio_tracks {
        let ul = a.codec.essence_container_ul();
        if !uls.contains(&ul) {
            uls.push(ul);
        }
    }
    if uls.is_empty() {
        uls.push(UL_EC_MULTIPLE);
    }
    uls
}

fn write_header_metadata<W: Write>(
    w: &mut W,
    cfg: &MxfWriterConfig,
    duration_edit_units: u64,
    kag_size: u32,
    start_pos: u64,
) -> R<u64> {
    let mut written = 0u64;
    let edit_rate = cfg.edit_rate();
    let tc_base = edit_rate.rounded_timecode_base();
    let essence_uls = collect_essence_container_uls(cfg);
    let track_count = usize::from(cfg.video.is_some()) + cfg.audio_tracks.len();
    let op_ul = if track_count > 1 {
        UL_OP1A_MULTI
    } else {
        UL_OP1A_SINGLE
    };

    // 1. Primer Pack
    written += write_klv(w, KEY_PRIMER_PACK, &build_primer_pack())?;

    // UIDs for strong references
    let uid_preface = neutral_uid(1, 1);
    let uid_ident = neutral_uid(2, 1);
    let uid_storage = neutral_uid(3, 1);
    let uid_ec_data = neutral_uid(4, 1);
    let uid_mat_pkg = neutral_uid(5, 1);
    let uid_src_pkg = neutral_uid(6, 1);
    let umid_mat = neutral_umid(1);
    let umid_src = neutral_umid(2);

    // 2. Preface (0x2F)
    let mut preface = LocalSetBuilder::new();
    preface.put_ul(0x3C0A, uid_preface);
    preface.put_bytes(0x3B02, &[0u8; 8]); // LastModifiedDate = zero (no wall-clock leak)
    preface.put_u16(0x3B05, 0x0103); // Version 1.3
    preface.put_u32(0x3B07, 1); // ObjectModelVersion
    preface.put_ul(0x3B03, uid_storage);
    preface.put_ul_batch(0x3B06, &[uid_ident]);
    preface.put_ul(0x3B09, op_ul);
    preface.put_ul_batch(0x3B0A, &essence_uls);
    preface.put_ul_batch(0x3B0B, &[]); // DMSchemes = empty
    written += write_klv(w, metadata_set_key(0x2F), &preface.finish())?;

    // 3. Identification (0x30) — strictly empty strings & zero timestamps (no digital trail!)
    let mut ident = LocalSetBuilder::new();
    ident.put_ul(0x3C0A, uid_ident);
    ident.put_ul(0x3C09, neutral_uid(2, 2)); // ThisGenerationUID
    ident.put_utf16be(0x3C01, ""); // CompanyName = empty
    ident.put_utf16be(0x3C02, ""); // ProductName = empty
    ident.put_bytes(0x3C03, &[0u8; 10]); // ProductVersion = zeros
    ident.put_utf16be(0x3C04, ""); // VersionString = empty
    ident.put_ul(0x3C05, Ul([0u8; 16])); // ProductUID = zeros
    ident.put_bytes(0x3C06, &[0u8; 8]); // ModificationDate = zeros
    written += write_klv(w, metadata_set_key(0x30), &ident.finish())?;

    // 4. ContentStorage (0x18)
    let mut storage = LocalSetBuilder::new();
    storage.put_ul(0x3C0A, uid_storage);
    storage.put_ul_batch(0x1901, &[uid_mat_pkg, uid_src_pkg]);
    storage.put_ul_batch(0x1902, &[uid_ec_data]);
    written += write_klv(w, metadata_set_key(0x18), &storage.finish())?;

    // 5. EssenceContainerData (0x23)
    let mut ec_data = LocalSetBuilder::new();
    ec_data.put_ul(0x3C0A, uid_ec_data);
    ec_data.put_umid(0x2701, &umid_src);
    ec_data.put_u32(0x3F06, 2); // IndexSID = 2
    ec_data.put_u32(0x3F07, 1); // BodySID = 1
    written += write_klv(w, metadata_set_key(0x23), &ec_data.finish())?;

    // Prepare Track UIDs (Track 1 = Timecode, Track 2 = Picture if present, Track 3.. = Sound)
    let mut mat_track_uids = Vec::new();
    let mut src_track_uids = Vec::new();
    let uid_mat_tc_trk = neutral_uid(10, 1);
    let uid_src_tc_trk = neutral_uid(11, 1);
    mat_track_uids.push(uid_mat_tc_trk);
    src_track_uids.push(uid_src_tc_trk);

    let uid_mat_vid_trk = neutral_uid(10, 2);
    let uid_src_vid_trk = neutral_uid(11, 2);
    let vid_track_id = 2u32;
    if cfg.video.is_some() {
        mat_track_uids.push(uid_mat_vid_trk);
        src_track_uids.push(uid_src_vid_trk);
    }

    let audio_track_base_id = if cfg.video.is_some() { 3u32 } else { 2u32 };
    for i in 0..cfg.audio_tracks.len() {
        mat_track_uids.push(neutral_uid(10, audio_track_base_id + i as u32));
        src_track_uids.push(neutral_uid(11, audio_track_base_id + i as u32));
    }

    // 6. MaterialPackage (0x36)
    let mut mat_pkg = LocalSetBuilder::new();
    mat_pkg.put_ul(0x3C0A, uid_mat_pkg);
    mat_pkg.put_umid(0x4401, &umid_mat);
    if !cfg.title.is_empty() {
        mat_pkg.put_utf16be(0x4402, &cfg.title);
    }
    mat_pkg.put_bytes(0x4405, &[0u8; 8]); // PackageCreationDate = zeros
    mat_pkg.put_bytes(0x4404, &[0u8; 8]); // PackageModifiedDate = zeros
    mat_pkg.put_ul_batch(0x4403, &mat_track_uids);
    written += write_klv(w, metadata_set_key(0x36), &mat_pkg.finish())?;

    // Helper to emit a Timecode Track + Sequence + TimecodeComponent
    let start_tc_frames = cfg.start_timecode.to_frame_number(tc_base);
    let dur_i64 = duration_edit_units as i64;
    for (is_src, trk_uid, seq_uid, tc_uid) in [
        (false, uid_mat_tc_trk, neutral_uid(20, 1), neutral_uid(30, 1)),
        (true, uid_src_tc_trk, neutral_uid(21, 1), neutral_uid(31, 1)),
    ] {
        let mut trk = LocalSetBuilder::new();
        trk.put_ul(0x3C0A, trk_uid);
        trk.put_u32(0x4801, 1); // TrackID = 1
        trk.put_u32(0x4804, if is_src { 0 } else { 1 }); // TrackNumber
        trk.put_utf16be(0x4802, "Timecode");
        trk.put_rational(0x4B01, edit_rate);
        trk.put_i64(0x4B02, 0); // Origin
        trk.put_ul(0x4803, seq_uid);
        written += write_klv(w, metadata_set_key(0x3B), &trk.finish())?;

        let mut seq = LocalSetBuilder::new();
        seq.put_ul(0x3C0A, seq_uid);
        seq.put_ul(0x0201, UL_DATA_DEF_TIMECODE);
        seq.put_i64(0x0202, dur_i64);
        seq.put_ul_batch(0x1001, &[tc_uid]);
        written += write_klv(w, metadata_set_key(0x0F), &seq.finish())?;

        let mut tc = LocalSetBuilder::new();
        tc.put_ul(0x3C0A, tc_uid);
        tc.put_ul(0x0201, UL_DATA_DEF_TIMECODE);
        tc.put_i64(0x0202, dur_i64);
        tc.put_u16(0x1502, tc_base);
        tc.put_i64(0x1501, start_tc_frames);
        tc.put_u8(0x1503, u8::from(cfg.start_timecode.drop_frame));
        written += write_klv(w, metadata_set_key(0x14), &tc.finish())?;
    }

    // MaterialPackage Essence Tracks (Video + Audio)
    if cfg.video.is_some() {
        let seq_uid = neutral_uid(20, 2);
        let clip_uid = neutral_uid(30, 2);
        let mut trk = LocalSetBuilder::new();
        trk.put_ul(0x3C0A, uid_mat_vid_trk);
        trk.put_u32(0x4801, vid_track_id);
        trk.put_u32(0x4804, 0);
        trk.put_utf16be(0x4802, "Picture");
        trk.put_rational(0x4B01, edit_rate);
        trk.put_i64(0x4B02, 0);
        trk.put_ul(0x4803, seq_uid);
        written += write_klv(w, metadata_set_key(0x3B), &trk.finish())?;

        let mut seq = LocalSetBuilder::new();
        seq.put_ul(0x3C0A, seq_uid);
        seq.put_ul(0x0201, UL_DATA_DEF_PICTURE);
        seq.put_i64(0x0202, dur_i64);
        seq.put_ul_batch(0x1001, &[clip_uid]);
        written += write_klv(w, metadata_set_key(0x0F), &seq.finish())?;

        let mut clip = LocalSetBuilder::new();
        clip.put_ul(0x3C0A, clip_uid);
        clip.put_ul(0x0201, UL_DATA_DEF_PICTURE);
        clip.put_i64(0x0202, dur_i64);
        clip.put_i64(0x1201, 0);
        clip.put_umid(0x1101, &umid_src);
        clip.put_u32(0x1102, vid_track_id);
        written += write_klv(w, metadata_set_key(0x11), &clip.finish())?;
    }
    for (i, a) in cfg.audio_tracks.iter().enumerate() {
        let tid = audio_track_base_id + i as u32;
        let trk_uid = neutral_uid(10, tid);
        let seq_uid = neutral_uid(20, tid);
        let clip_uid = neutral_uid(30, tid);
        let label = if a.track_name.is_empty() {
            format!("Sound {}", i + 1)
        } else {
            a.track_name.clone()
        };
        let mut trk = LocalSetBuilder::new();
        trk.put_ul(0x3C0A, trk_uid);
        trk.put_u32(0x4801, tid);
        trk.put_u32(0x4804, 0);
        trk.put_utf16be(0x4802, &label);
        trk.put_rational(0x4B01, edit_rate);
        trk.put_i64(0x4B02, 0);
        trk.put_ul(0x4803, seq_uid);
        written += write_klv(w, metadata_set_key(0x3B), &trk.finish())?;

        let mut seq = LocalSetBuilder::new();
        seq.put_ul(0x3C0A, seq_uid);
        seq.put_ul(0x0201, UL_DATA_DEF_SOUND);
        seq.put_i64(0x0202, dur_i64);
        seq.put_ul_batch(0x1001, &[clip_uid]);
        written += write_klv(w, metadata_set_key(0x0F), &seq.finish())?;

        let mut clip = LocalSetBuilder::new();
        clip.put_ul(0x3C0A, clip_uid);
        clip.put_ul(0x0201, UL_DATA_DEF_SOUND);
        clip.put_i64(0x0202, dur_i64);
        clip.put_i64(0x1201, 0);
        clip.put_umid(0x1101, &umid_src);
        clip.put_u32(0x1102, tid);
        written += write_klv(w, metadata_set_key(0x11), &clip.finish())?;
    }

    // 7. SourcePackage (0x37) + Descriptor(s)
    let uid_top_desc = neutral_uid(40, 1);
    let uid_vid_desc = neutral_uid(41, 1);
    let mut sub_desc_uids = Vec::new();
    if cfg.video.is_some() {
        sub_desc_uids.push(uid_vid_desc);
    }
    for i in 0..cfg.audio_tracks.len() {
        sub_desc_uids.push(neutral_uid(42, 1 + i as u32));
    }
    let use_multiple = sub_desc_uids.len() > 1;
    let pkg_desc_uid = if use_multiple {
        uid_top_desc
    } else {
        sub_desc_uids.first().copied().unwrap_or(uid_top_desc)
    };

    let mut src_pkg = LocalSetBuilder::new();
    src_pkg.put_ul(0x3C0A, uid_src_pkg);
    src_pkg.put_umid(0x4401, &umid_src);
    src_pkg.put_bytes(0x4405, &[0u8; 8]);
    src_pkg.put_bytes(0x4404, &[0u8; 8]);
    src_pkg.put_ul_batch(0x4403, &src_track_uids);
    src_pkg.put_ul(0x4701, pkg_desc_uid);
    written += write_klv(w, metadata_set_key(0x37), &src_pkg.finish())?;

    // SourcePackage Essence Tracks (TrackNumber binds to GC Element Key bytes 12..16!)
    if let Some(v) = &cfg.video {
        let seq_uid = neutral_uid(21, 2);
        let clip_uid = neutral_uid(31, 2);
        let trk_num = track_number_from_key(picture_element_key(v.codec));
        let mut trk = LocalSetBuilder::new();
        trk.put_ul(0x3C0A, uid_src_vid_trk);
        trk.put_u32(0x4801, vid_track_id);
        trk.put_u32(0x4804, trk_num);
        trk.put_utf16be(0x4802, "Picture");
        trk.put_rational(0x4B01, edit_rate);
        trk.put_i64(0x4B02, 0);
        trk.put_ul(0x4803, seq_uid);
        written += write_klv(w, metadata_set_key(0x3B), &trk.finish())?;

        let mut seq = LocalSetBuilder::new();
        seq.put_ul(0x3C0A, seq_uid);
        seq.put_ul(0x0201, UL_DATA_DEF_PICTURE);
        seq.put_i64(0x0202, dur_i64);
        seq.put_ul_batch(0x1001, &[clip_uid]);
        written += write_klv(w, metadata_set_key(0x0F), &seq.finish())?;

        let mut clip = LocalSetBuilder::new();
        clip.put_ul(0x3C0A, clip_uid);
        clip.put_ul(0x0201, UL_DATA_DEF_PICTURE);
        clip.put_i64(0x0202, dur_i64);
        clip.put_i64(0x1201, 0);
        clip.put_umid(0x1101, &[0u8; 32]);
        clip.put_u32(0x1102, 0);
        written += write_klv(w, metadata_set_key(0x11), &clip.finish())?;
    }
    let total_audio = cfg.audio_tracks.len();
    for (i, a) in cfg.audio_tracks.iter().enumerate() {
        let tid = audio_track_base_id + i as u32;
        let trk_uid = neutral_uid(11, tid);
        let seq_uid = neutral_uid(21, tid);
        let clip_uid = neutral_uid(31, tid);
        let trk_num = track_number_from_key(sound_element_key(a.codec, total_audio, i));
        let label = if a.track_name.is_empty() {
            format!("Sound {}", i + 1)
        } else {
            a.track_name.clone()
        };
        let mut trk = LocalSetBuilder::new();
        trk.put_ul(0x3C0A, trk_uid);
        trk.put_u32(0x4801, tid);
        trk.put_u32(0x4804, trk_num);
        trk.put_utf16be(0x4802, &label);
        trk.put_rational(0x4B01, edit_rate);
        trk.put_i64(0x4B02, 0);
        trk.put_ul(0x4803, seq_uid);
        written += write_klv(w, metadata_set_key(0x3B), &trk.finish())?;

        let mut seq = LocalSetBuilder::new();
        seq.put_ul(0x3C0A, seq_uid);
        seq.put_ul(0x0201, UL_DATA_DEF_SOUND);
        seq.put_i64(0x0202, dur_i64);
        seq.put_ul_batch(0x1001, &[clip_uid]);
        written += write_klv(w, metadata_set_key(0x0F), &seq.finish())?;

        let mut clip = LocalSetBuilder::new();
        clip.put_ul(0x3C0A, clip_uid);
        clip.put_ul(0x0201, UL_DATA_DEF_SOUND);
        clip.put_i64(0x0202, dur_i64);
        clip.put_i64(0x1201, 0);
        clip.put_umid(0x1101, &[0u8; 32]);
        clip.put_u32(0x1102, 0);
        written += write_klv(w, metadata_set_key(0x11), &clip.finish())?;
    }

    // MultipleDescriptor (0x44) if >1 essence track
    if use_multiple {
        let mut md = LocalSetBuilder::new();
        md.put_ul(0x3C0A, uid_top_desc);
        md.put_rational(0x3001, edit_rate);
        md.put_i64(0x3002, dur_i64);
        md.put_ul(0x3004, UL_EC_MULTIPLE);
        md.put_ul_batch(0x3F01, &sub_desc_uids);
        written += write_klv(w, metadata_set_key(0x44), &md.finish())?;
    }

    // CDCI Picture Essence Descriptor (0x28)
    if let Some(v) = &cfg.video {
        let mut cdci = LocalSetBuilder::new();
        cdci.put_ul(0x3C0A, uid_vid_desc);
        cdci.put_u32(0x3006, vid_track_id);
        cdci.put_rational(0x3001, v.edit_rate);
        cdci.put_i64(0x3002, dur_i64);
        cdci.put_ul(0x3004, v.codec.essence_container_ul());
        cdci.put_u8(0x3215, if v.height >= 720 { 4 } else { 1 }); // SignalStandard
        cdci.put_u8(0x320C, if v.interlaced { 1 } else { 0 }); // FrameLayout (0=FullFrame, 1=SeparateFields)
        cdci.put_u32(0x3203, v.width);
        cdci.put_u32(0x3202, v.height);
        cdci.put_u32(0x3205, v.width);
        cdci.put_u32(0x3204, v.height);
        cdci.put_u32(0x3209, v.width);
        cdci.put_u32(0x3208, v.height);
        cdci.put_rational(0x320E, v.aspect_ratio);
        // VideoLineMap: array of 2 i32
        let mut vlm = Vec::with_capacity(16);
        vlm.extend_from_slice(&2u32.to_be_bytes());
        vlm.extend_from_slice(&4u32.to_be_bytes());
        vlm.extend_from_slice(&42i32.to_be_bytes());
        vlm.extend_from_slice(&(if v.interlaced { 563i32 } else { 0i32 }).to_be_bytes());
        cdci.put_bytes(0x320D, &vlm);
        cdci.put_ul(0x3201, v.codec.picture_coding_ul());
        cdci.put_u32(0x3301, v.component_depth);
        cdci.put_u32(0x3302, v.horiz_subsampling);
        cdci.put_u32(0x3308, v.vert_subsampling);
        cdci.put_u8(0x3303, 0); // CoSited
        let max_val = (1u32 << v.component_depth.min(16)) - 1;
        cdci.put_u32(0x3304, 16u32 << (v.component_depth.saturating_sub(8)));
        cdci.put_u32(0x3305, 235u32 << (v.component_depth.saturating_sub(8)));
        cdci.put_u32(0x3306, max_val);
        cdci.put_ul(0x3210, v.color_space.transfer_ul());
        cdci.put_ul(0x321A, v.color_space.coding_equations_ul());
        cdci.put_ul(0x3219, v.color_space.primaries_ul());
        if v.interlaced {
            cdci.put_u8(0x3212, if v.top_field_first { 1 } else { 2 });
        }
        if !v.codec_private.is_empty() {
            cdci.put_bytes(TAG_CODEC_PRIVATE_CONFIG, &v.codec_private);
        }
        written += write_klv(w, metadata_set_key(0x28), &cdci.finish())?;
    }

    // WaveAudio / AES3 Sound Essence Descriptors (0x48 / 0x47)
    for (i, a) in cfg.audio_tracks.iter().enumerate() {
        let tid = audio_track_base_id + i as u32;
        let desc_uid = neutral_uid(42, 1 + i as u32);
        let bytes_per_sample = (a.bits_per_sample.max(8) / 8).max(1);
        let block_align = (a.channels * bytes_per_sample).min(u32::from(u16::MAX)) as u16;
        let avg_bps = a.sample_rate.saturating_mul(u32::from(block_align));
        let mut sd = LocalSetBuilder::new();
        sd.put_ul(0x3C0A, desc_uid);
        sd.put_u32(0x3006, tid);
        sd.put_rational(0x3001, edit_rate);
        sd.put_i64(0x3002, dur_i64);
        sd.put_ul(0x3004, a.codec.essence_container_ul());
        sd.put_rational(0x3D03, Rational::new(a.sample_rate as i32, 1));
        sd.put_u8(0x3D02, 1); // Locked = true
        sd.put_u32(0x3D07, a.channels);
        sd.put_u32(0x3D01, a.bits_per_sample);
        sd.put_u16(0x3D0A, block_align);
        sd.put_u32(0x3D09, avg_bps);
        sd.put_ul(0x3D06, a.codec.compression_ul());
        if !a.codec_private.is_empty() {
            sd.put_bytes(TAG_CODEC_PRIVATE_CONFIG, &a.codec_private);
        }
        let class_hi = match a.codec {
            MxfAudioCodec::Pcm16Be | MxfAudioCodec::Pcm24Be => 0x47, // AES3AudioEssenceDescriptor
            _ => 0x48,                                               // WaveAudioEssenceDescriptor
        };
        written += write_klv(w, metadata_set_key(class_hi), &sd.finish())?;
    }

    // Align Header Metadata block to KAG boundary
    written += write_kag_fill(w, start_pos + written, kag_size)?;
    Ok(written)
}

// ---------------------------------------------------------------------------
// MXF OP1a Writer (SMPTE ST 377-1 & ST 378)
// ---------------------------------------------------------------------------

/// Recorded index metadata for one written Content Package.
struct WrittenEditUnit {
    stream_offset: u64,
    byte_len: u64,
    keyframe: bool,
    temporal_offset: i8,
    element_deltas: Vec<u32>,
}

/// Streaming MXF OP1a writer producing SMPTE ST 377-1 / ST 378 compliant files
/// with KLV alignment, Header/Body/Footer partitions, CBR or VBR Index Table
/// Segments, SMPTE 12M Timecode + optional ST 385 System Item, multi-track
/// audio, and Random Index Pack (RIP).
pub struct MxfWriter {
    file: BufWriter<File>,
    config: MxfWriterConfig,
    pos: u64,
    header_partition_offset: u64,
    header_pack_bytes: u64,
    header_metadata_bytes: u64,
    last_partition_offset: u64,
    body_stream_offset: u64,
    frames_in_current_partition: u32,
    rip_entries: Vec<RipEntry>,
    edit_units: Vec<WrittenEditUnit>,
    last_keyframe_index: Option<u64>,
    finished: bool,
}

impl MxfWriter {
    /// Create a new MXF OP1a file and write its initial Open Header Partition.
    pub fn create(path: &Path, config: MxfWriterConfig) -> R<Self> {
        let file = File::create(path).map_err(|e| format!("Create MXF {}: {e}", path.display()))?;
        Self::create_with_file(file, config)
    }

    /// Create a new MXF OP1a writer over an already-opened writable `File`.
    pub fn create_with_file(file: File, config: MxfWriterConfig) -> R<Self> {
        if config.video.is_none() && config.audio_tracks.is_empty() {
            return Err("MXF OP1a requires at least one video or audio track".into());
        }
        if let Some(v) = &config.video {
            if v.width == 0 || v.height == 0 {
                return Err("MXF video track requires non-zero width and height".into());
            }
        }
        let mut w = BufWriter::new(file);
        let essence_uls = collect_essence_container_uls(&config);
        let track_count = usize::from(config.video.is_some()) + config.audio_tracks.len();
        let op_ul = if track_count > 1 {
            UL_OP1A_MULTI
        } else {
            UL_OP1A_SINGLE
        };

        // Write initial Open & Incomplete Header Partition Pack (patched to Closed & Complete on finish)
        let mut header_pp = PartitionPack {
            kind: PartitionKind::Header,
            status: PartitionStatus::OpenIncomplete,
            file_offset: 0,
            major_version: 1,
            minor_version: 3,
            kag_size: config.kag_size.max(1),
            this_partition: 0,
            previous_partition: 0,
            footer_partition: 0,
            header_byte_count: 0,
            index_byte_count: 0,
            index_sid: 0,
            body_offset: 0,
            body_sid: 1,
            operational_pattern: op_ul,
            essence_containers: essence_uls,
            after_pack_offset: 0,
            essence_start_offset: 0,
        };
        let pp_val = header_pp.encode_value();
        let mut pos = write_klv(
            &mut w,
            partition_pack_key(PartitionKind::Header, PartitionStatus::OpenIncomplete),
            &pp_val,
        )?;
        pos += write_kag_fill(&mut w, pos, header_pp.kag_size)?;
        let header_pack_bytes = pos;

        // Write initial Header Metadata (duration = 0, updated on finish)
        let header_metadata_bytes =
            write_header_metadata(&mut w, &config, 0, header_pp.kag_size, pos)?;
        pos += header_metadata_bytes;
        header_pp.header_byte_count = header_metadata_bytes;

        Ok(Self {
            file: w,
            config,
            pos,
            header_partition_offset: 0,
            header_pack_bytes,
            header_metadata_bytes,
            last_partition_offset: 0,
            body_stream_offset: 0,
            frames_in_current_partition: 0,
            rip_entries: vec![RipEntry {
                body_sid: 1,
                byte_offset: 0,
            }],
            edit_units: Vec::new(),
            last_keyframe_index: None,
            finished: false,
        })
    }

    /// Write one OP1a Content Package (video frame + optional multi-track audio packets).
    ///
    /// For H.264/AVC tracks, any non-playback SEI NALUs are automatically
    /// stripped so zero encoder strings enter the MXF essence stream.
    pub fn write_content_package(
        &mut self,
        video_frame: Option<&[u8]>,
        audio_packets: &[&[u8]],
        keyframe: bool,
    ) -> R<u64> {
        self.write_content_package_with_temporal(video_frame, audio_packets, keyframe, 0)
    }

    /// Write one OP1a Content Package with an explicit temporal reordering offset (for B-frames).
    pub fn write_content_package_with_temporal(
        &mut self,
        video_frame: Option<&[u8]>,
        audio_packets: &[&[u8]],
        keyframe: bool,
        temporal_offset: i8,
    ) -> R<u64> {
        if self.finished {
            return Err("MXF writer has already been finalized".into());
        }
        if self.config.video.is_some() && video_frame.is_none() {
            return Err("MXF writer configured with video track requires video frame bytes".into());
        }
        if audio_packets.len() != self.config.audio_tracks.len() {
            return Err(format!(
                "Expected {} audio track packet(s), got {}",
                self.config.audio_tracks.len(),
                audio_packets.len()
            ));
        }

        // Start a new Body Partition when body_partition_interval_frames is reached
        if self.config.body_partition_interval_frames > 0
            && self.frames_in_current_partition >= self.config.body_partition_interval_frames
        {
            self.write_body_partition()?;
        }

        let edit_unit = self.edit_units.len() as u64;
        let edit_rate = self.config.edit_rate();
        let tc_base = edit_rate.rounded_timecode_base();
        let start_frame = self.config.start_timecode.to_frame_number(tc_base);
        let tc = SmpteTimecode::from_frame_number(
            start_frame + edit_unit as i64,
            tc_base,
            self.config.start_timecode.drop_frame,
        );

        let cp_stream_offset = self.body_stream_offset;
        let mut cp_bytes = 0u64;
        let mut deltas = Vec::new();
        let kag = self.config.kag_size.max(1);

        // 1. Optional SMPTE ST 385 System Item
        if self.config.include_system_item {
            deltas.push(cp_bytes as u32);
            let sys = build_system_metadata_pack(
                (edit_unit & 0xFFFF) as u16,
                edit_rate,
                tc,
                video_frame.is_some(),
                !audio_packets.is_empty(),
            );
            let n = write_klv(&mut self.file, KEY_SYSTEM_METADATA_PACK, &sys)?;
            self.pos += n;
            cp_bytes += n;
            let fill = write_kag_fill(&mut self.file, self.pos, kag)?;
            self.pos += fill;
            cp_bytes += fill;
        }

        // 2. Picture Essence Element
        if let (Some(v_spec), Some(v_bytes)) = (&self.config.video, video_frame) {
            deltas.push(cp_bytes as u32);
            let cleaned_storage;
            let payload: &[u8] = if matches!(v_spec.codec, MxfVideoCodec::H264 | MxfVideoCodec::AvcIntra)
            {
                cleaned_storage = clean_h264_annexb_for_mxf(v_bytes);
                &cleaned_storage
            } else if v_spec.codec == MxfVideoCodec::Hevc {
                if looks_like_annexb(v_bytes) {
                    cleaned_storage = clean_hevc_annexb_for_mxf(v_bytes);
                } else {
                    cleaned_storage = hevc::hvcc_to_annexb_clean(v_bytes, None, false);
                }
                &cleaned_storage
            } else {
                v_bytes
            };
            let n = write_klv(&mut self.file, picture_element_key(v_spec.codec), payload)?;
            self.pos += n;
            cp_bytes += n;
            let fill = write_kag_fill(&mut self.file, self.pos, kag)?;
            self.pos += fill;
            cp_bytes += fill;
        }

        // 3. Multiple Sound Essence Elements
        let total_audio = self.config.audio_tracks.len();
        for (i, (a_spec, a_bytes)) in self
            .config
            .audio_tracks
            .iter()
            .zip(audio_packets.iter())
            .enumerate()
        {
            deltas.push(cp_bytes as u32);
            let cleaned_audio;
            let a_payload: &[u8] = if a_spec.codec == MxfAudioCodec::Aac && !a_bytes.is_empty() {
                cleaned_audio = aac_lc::strip_aac_non_playback_fill(a_bytes);
                &cleaned_audio
            } else {
                a_bytes
            };
            let key = sound_element_key(a_spec.codec, total_audio, i);
            let n = write_klv(&mut self.file, key, a_payload)?;
            self.pos += n;
            cp_bytes += n;
            let fill = write_kag_fill(&mut self.file, self.pos, kag)?;
            self.pos += fill;
            cp_bytes += fill;
        }

        self.body_stream_offset += cp_bytes;
        self.frames_in_current_partition += 1;
        if keyframe {
            self.last_keyframe_index = Some(edit_unit);
        }
        self.edit_units.push(WrittenEditUnit {
            stream_offset: cp_stream_offset,
            byte_len: cp_bytes,
            keyframe,
            temporal_offset,
            element_deltas: deltas,
        });
        Ok(edit_unit)
    }

    fn write_body_partition(&mut self) -> R<()> {
        let kag = self.config.kag_size.max(1);
        let part_offset = self.pos;
        let essence_uls = collect_essence_container_uls(&self.config);
        let track_count = usize::from(self.config.video.is_some()) + self.config.audio_tracks.len();
        let op_ul = if track_count > 1 {
            UL_OP1A_MULTI
        } else {
            UL_OP1A_SINGLE
        };
        let pp = PartitionPack {
            kind: PartitionKind::Body,
            status: PartitionStatus::ClosedComplete,
            file_offset: part_offset,
            major_version: 1,
            minor_version: 3,
            kag_size: kag,
            this_partition: part_offset,
            previous_partition: self.last_partition_offset,
            footer_partition: 0,
            header_byte_count: 0,
            index_byte_count: 0,
            index_sid: 0,
            body_offset: self.body_stream_offset,
            body_sid: 1,
            operational_pattern: op_ul,
            essence_containers: essence_uls,
            after_pack_offset: 0,
            essence_start_offset: 0,
        };
        let n = write_klv(
            &mut self.file,
            partition_pack_key(PartitionKind::Body, PartitionStatus::ClosedComplete),
            &pp.encode_value(),
        )?;
        self.pos += n;
        let fill = write_kag_fill(&mut self.file, self.pos, kag)?;
        self.pos += fill;
        self.last_partition_offset = part_offset;
        self.frames_in_current_partition = 0;
        self.rip_entries.push(RipEntry {
            body_sid: 1,
            byte_offset: part_offset,
        });
        Ok(())
    }

    /// Build the CBR or VBR Index Table Segment covering all written edit units.
    fn build_index_table_segment(&self) -> IndexTableSegment {
        let edit_rate = self.config.edit_rate();
        let duration = self.edit_units.len() as i64;
        let all_uniform_size = self
            .edit_units
            .first()
            .map(|first| {
                first.byte_len > 0
                    && first.byte_len <= u64::from(u32::MAX)
                    && self
                        .edit_units
                        .iter()
                        .all(|u| u.byte_len == first.byte_len && u.keyframe && u.temporal_offset == 0)
            })
            .unwrap_or(false);
        let use_cbr = match self.config.index_mode {
            IndexMode::Cbr => all_uniform_size,
            IndexMode::Vbr => false,
            IndexMode::Auto => {
                all_uniform_size
                    && self
                        .config
                        .video
                        .as_ref()
                        .is_some_and(|v| v.codec.is_all_intra())
            }
        };

        if use_cbr {
            let first = &self.edit_units[0];
            let delta_entries: Vec<DeltaEntry> = first
                .element_deltas
                .iter()
                .map(|&delta| DeltaEntry {
                    pos_table_index: 0,
                    slice: 0,
                    element_delta: delta,
                })
                .collect();
            return IndexTableSegment {
                instance_uid: neutral_uid(50, 1),
                index_edit_rate: edit_rate,
                index_start_position: 0,
                index_duration: duration,
                edit_unit_byte_count: first.byte_len as u32,
                index_sid: 2,
                body_sid: 1,
                slice_count: 0,
                pos_table_count: 0,
                delta_entries,
                index_entries: Vec::new(),
            };
        }

        // VBR Index Table Segment with exact per-edit-unit stream offsets,
        // keyframe offsets, random-access flags, and slice offsets.
        let mut last_kf = 0i64;
        let mut entries = Vec::with_capacity(self.edit_units.len());
        let element_count = self
            .edit_units
            .first()
            .map(|u| u.element_deltas.len())
            .unwrap_or(0);
        // Put variable-sized elements after element 0 into slices when element sizes vary.
        let uniform_deltas = element_count > 0
            && self
                .edit_units
                .iter()
                .all(|u| u.element_deltas == self.edit_units[0].element_deltas);
        let (slice_count, delta_entries) = if element_count <= 1 || uniform_deltas {
            let deltas = self
                .edit_units
                .first()
                .map(|u| {
                    u.element_deltas
                        .iter()
                        .map(|&d| DeltaEntry {
                            pos_table_index: 0,
                            slice: 0,
                            element_delta: d,
                        })
                        .collect()
                })
                .unwrap_or_default();
            (0u8, deltas)
        } else {
            let sc = (element_count - 1).min(255) as u8;
            let mut deltas = Vec::with_capacity(element_count);
            deltas.push(DeltaEntry {
                pos_table_index: 0,
                slice: 0,
                element_delta: 0,
            });
            for idx in 1..=usize::from(sc) {
                deltas.push(DeltaEntry {
                    pos_table_index: 0,
                    slice: idx as u8,
                    element_delta: 0,
                });
            }
            (sc, deltas)
        };

        for (idx, u) in self.edit_units.iter().enumerate() {
            let i = idx as i64;
            if u.keyframe {
                last_kf = i;
            }
            let kf_off = (last_kf - i).clamp(i64::from(i8::MIN), 0) as i8;
            let flags = if u.keyframe {
                0xC0u8 // Random Access (0x80) | Sequence Header (0x40)
            } else if u.temporal_offset != 0 {
                0x30u8 // Forward + Backward prediction (B-frame)
            } else {
                0x20u8 // Forward prediction (P-frame)
            };
            let slice_offsets = if slice_count > 0 {
                (1..=usize::from(slice_count))
                    .map(|s| u.element_deltas.get(s).copied().unwrap_or(0))
                    .collect()
            } else {
                Vec::new()
            };
            entries.push(IndexEntry {
                temporal_offset: u.temporal_offset,
                key_frame_offset: kf_off,
                flags,
                stream_offset: u.stream_offset,
                slice_offsets,
            });
        }

        IndexTableSegment {
            instance_uid: neutral_uid(50, 1),
            index_edit_rate: edit_rate,
            index_start_position: 0,
            index_duration: duration,
            edit_unit_byte_count: 0,
            index_sid: 2,
            body_sid: 1,
            slice_count,
            pos_table_count: 0,
            delta_entries,
            index_entries: entries,
        }
    }

    /// Finalize the MXF OP1a file: write Closed & Complete Footer Partition
    /// (with complete Header Metadata and Index Table Segment), write Random
    /// Index Pack (RIP), and backpatch the Header Partition to Closed & Complete.
    pub fn finish(mut self) -> R<MxfWriteSummary> {
        if self.finished {
            return Err("MXF writer already finalized".into());
        }
        self.finished = true;

        let kag = self.config.kag_size.max(1);
        let duration_edit_units = self.edit_units.len() as u64;
        let essence_uls = collect_essence_container_uls(&self.config);
        let track_count = usize::from(self.config.video.is_some()) + self.config.audio_tracks.len();
        let op_ul = if track_count > 1 {
            UL_OP1A_MULTI
        } else {
            UL_OP1A_SINGLE
        };

        // Build Footer Header Metadata & Index Table Segment in memory first so
        // Footer Partition Pack carries exact `HeaderByteCount` and `IndexByteCount`.
        let footer_offset = self.pos;
        let index_seg = self.build_index_table_segment();
        let index_cbr = index_seg.is_cbr();
        let index_val = index_seg.encode_local_set();

        // Measure footer partition pack + KAG fill size
        let mut footer_pp = PartitionPack {
            kind: PartitionKind::Footer,
            status: PartitionStatus::ClosedComplete,
            file_offset: footer_offset,
            major_version: 1,
            minor_version: 3,
            kag_size: kag,
            this_partition: footer_offset,
            previous_partition: self.last_partition_offset,
            footer_partition: footer_offset,
            header_byte_count: 0,
            index_byte_count: 0,
            index_sid: 2,
            body_offset: self.body_stream_offset,
            body_sid: 0,
            operational_pattern: op_ul,
            essence_containers: essence_uls.clone(),
            after_pack_offset: 0,
            essence_start_offset: 0,
        };
        let mut tmp_pp = Vec::new();
        let mut footer_pp_len = write_klv(
            &mut tmp_pp,
            partition_pack_key(PartitionKind::Footer, PartitionStatus::ClosedComplete),
            &footer_pp.encode_value(),
        )?;
        footer_pp_len += write_kag_fill(&mut tmp_pp, footer_offset + footer_pp_len, kag)?;

        let mut footer_meta_buf = Vec::new();
        let footer_meta_len = write_header_metadata(
            &mut footer_meta_buf,
            &self.config,
            duration_edit_units,
            kag,
            footer_offset + footer_pp_len,
        )?;

        let mut footer_idx_buf = Vec::new();
        let idx_start = footer_offset + footer_pp_len + footer_meta_len;
        let mut footer_idx_len =
            write_klv(&mut footer_idx_buf, KEY_INDEX_TABLE_SEGMENT, &index_val)?;
        footer_idx_len += write_kag_fill(&mut footer_idx_buf, idx_start + footer_idx_len, kag)?;

        footer_pp.header_byte_count = footer_meta_len;
        footer_pp.index_byte_count = footer_idx_len;

        // Write Footer Partition Pack + Fill + Header Metadata + Index Table
        let mut n = write_klv(
            &mut self.file,
            partition_pack_key(PartitionKind::Footer, PartitionStatus::ClosedComplete),
            &footer_pp.encode_value(),
        )?;
        self.pos += n;
        n = write_kag_fill(&mut self.file, self.pos, kag)?;
        self.pos += n;
        self.file
            .write_all(&footer_meta_buf)
            .map_err(|e| format!("Write MXF footer metadata: {e}"))?;
        self.pos += footer_meta_len;
        self.file
            .write_all(&footer_idx_buf)
            .map_err(|e| format!("Write MXF footer index table: {e}"))?;
        self.pos += footer_idx_len;

        self.rip_entries.push(RipEntry {
            body_sid: 0,
            byte_offset: footer_offset,
        });

        // Write Random Index Pack (RIP) at EOF
        if self.config.write_rip {
            let rip_val = encode_rip(&self.rip_entries);
            let rip_written = write_klv(&mut self.file, KEY_RANDOM_INDEX_PACK, &rip_val)?;
            self.pos += rip_written;
        }

        // Backpatch Header Partition Pack and Header Metadata in place so Header is Closed & Complete
        // with accurate duration and FooterPartition offset!
        let mut updated_header_meta = Vec::new();
        let updated_meta_len = write_header_metadata(
            &mut updated_header_meta,
            &self.config,
            duration_edit_units,
            kag,
            self.header_pack_bytes,
        )?;
        // Length is identical because all fixed-size numeric fields (durations) stay 8 bytes!
        let closed_header_pp = PartitionPack {
            kind: PartitionKind::Header,
            status: PartitionStatus::ClosedComplete,
            file_offset: 0,
            major_version: 1,
            minor_version: 3,
            kag_size: kag,
            this_partition: 0,
            previous_partition: 0,
            footer_partition: footer_offset,
            header_byte_count: self.header_metadata_bytes,
            index_byte_count: 0,
            index_sid: 0,
            body_offset: 0,
            body_sid: 1,
            operational_pattern: op_ul,
            essence_containers: essence_uls,
            after_pack_offset: self.header_pack_bytes,
            essence_start_offset: self.header_pack_bytes + self.header_metadata_bytes,
        };
        self.file.flush().map_err(|e| format!("Flush MXF: {e}"))?;
        let mut raw = self
            .file
            .into_inner()
            .map_err(|e| format!("Flush MXF buffer: {e}"))?;
        raw.seek(SeekFrom::Start(self.header_partition_offset))
            .map_err(|e| format!("Seek MXF header backpatch: {e}"))?;
        write_klv(
            &mut raw,
            partition_pack_key(PartitionKind::Header, PartitionStatus::ClosedComplete),
            &closed_header_pp.encode_value(),
        )?;
        if updated_meta_len == self.header_metadata_bytes {
            raw.seek(SeekFrom::Start(self.header_pack_bytes))
                .map_err(|e| format!("Seek MXF header metadata backpatch: {e}"))?;
            raw.write_all(&updated_header_meta)
                .map_err(|e| format!("Write MXF updated header metadata: {e}"))?;
        }
        raw.flush().map_err(|e| format!("Flush finalized MXF: {e}"))?;

        Ok(MxfWriteSummary {
            edit_units: duration_edit_units,
            total_bytes: self.pos,
            partition_count: self.rip_entries.len(),
            index_cbr,
            has_rip: self.config.write_rip,
            footer_partition_offset: footer_offset,
        })
    }
}

/// Summary returned when an `MxfWriter` finalizes a file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MxfWriteSummary {
    pub edit_units: u64,
    pub total_bytes: u64,
    pub partition_count: usize,
    pub index_cbr: bool,
    pub has_rip: bool,
    pub footer_partition_offset: u64,
}

// ---------------------------------------------------------------------------
// MXF OP1a Reader & Seeking Engine (SMPTE ST 377-1 & ST 378)
// ---------------------------------------------------------------------------

/// Streaming MXF OP1a reader with KLV parser, Header Metadata resolver,
/// Random Index Pack reader, CBR/VBR Index Table reader, and O(1) seeking.
pub struct MxfReader {
    reader: BufReader<File>,
    file_len: u64,
    run_in_bytes: u64,
    partitions: Vec<PartitionPack>,
    rip: Vec<RipEntry>,
    metadata: MxfHeaderMetadata,
    index_segments: Vec<IndexTableSegment>,
    /// Fallback scanned content package offsets used only when no Index Table Segment exists.
    scanned_offsets: Option<Vec<(u64, u64)>>, // (file_offset, stream_offset)
}

impl MxfReader {
    /// Open an MXF file, validate its KLV/partition structure, parse Header
    /// Metadata, read Random Index Pack (if present), and load Index Table Segments.
    pub fn open(path: &Path) -> R<Self> {
        let file = File::open(path).map_err(|e| format!("Open MXF {}: {e}", path.display()))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("Stat MXF {}: {e}", path.display()))?
            .len();
        if file_len < 108 {
            return Err("File is too small to be an MXF container".into());
        }
        let mut reader = BufReader::new(file);

        // Locate Header Partition Pack (supporting SMPTE ST 377-1 Run-In up to 65536 bytes)
        let probe_len = (file_len as usize).min(65536 + 16);
        let mut head = vec![0u8; probe_len];
        reader
            .read_exact(&mut head)
            .map_err(|e| format!("Read MXF header run-in: {e}"))?;
        let run_in_bytes = head
            .windows(HEADER_PARTITION_PREFIX.len())
            .position(|w| w == HEADER_PARTITION_PREFIX)
            .ok_or_else(|| "File does not contain an MXF Header Partition Pack".to_owned())?
            as u64;

        // Try reading Random Index Pack (RIP) from EOF first for O(1) partition discovery
        let rip = Self::try_read_rip(&mut reader, file_len);

        // Discover partitions via RIP, or follow Header -> Footer -> PreviousPartition chain
        let mut partition_offsets: Vec<u64> = if !rip.is_empty() {
            rip.iter()
                .map(|e| run_in_bytes.saturating_add(e.byte_offset))
                .filter(|&off| off < file_len)
                .collect()
        } else {
            vec![run_in_bytes]
        };
        partition_offsets.sort_unstable();
        partition_offsets.dedup();

        // Parse the Header Partition Pack first
        let header_pp = Self::read_partition_at(&mut reader, file_len, run_in_bytes)?;
        if header_pp.kind != PartitionKind::Header {
            return Err("First MXF partition is not a Header Partition".into());
        }
        if rip.is_empty() && header_pp.footer_partition > 0 {
            // Walk the Footer -> PreviousPartition chain without an artificial
            // iteration cap, using a visited-offset set plus strict monotonic
            // backward progress (`next < cur`) to prevent cycles or corruption.
            let mut visited: HashSet<u64> = partition_offsets.iter().copied().collect();
            let mut cur = run_in_bytes.saturating_add(header_pp.footer_partition);
            while cur > run_in_bytes && cur < file_len && visited.insert(cur) {
                partition_offsets.push(cur);
                match Self::read_partition_at(&mut reader, file_len, cur) {
                    Ok(pp) => {
                        if pp.previous_partition == 0 {
                            break;
                        }
                        let prev = run_in_bytes.saturating_add(pp.previous_partition);
                        if prev >= cur || prev < run_in_bytes {
                            break;
                        }
                        cur = prev;
                    }
                    Err(_) => break,
                }
            }
            partition_offsets.sort_unstable();
            partition_offsets.dedup();
        }

        // Load all Partition Packs and their Header Metadata / Index Table Segments
        let mut partitions = Vec::with_capacity(partition_offsets.len());
        let mut best_metadata: Option<MxfHeaderMetadata> = None;
        let mut index_segments = Vec::new();

        for (p_idx, &p_off) in partition_offsets.iter().enumerate() {
            let mut pp = Self::read_partition_at(&mut reader, file_len, p_off)?;
            let next_part_off = partition_offsets
                .get(p_idx + 1)
                .copied()
                .unwrap_or(file_len);

            // Walk past any leading Fill items right after the Partition Pack
            let mut cursor = pp.after_pack_offset;
            reader
                .seek(SeekFrom::Start(cursor))
                .map_err(|e| format!("Seek partition {p_idx}: {e}"))?;
            while cursor < next_part_off {
                let Some(klv) = read_klv_header(&mut reader, file_len)? else {
                    break;
                };
                if is_fill_key(klv.key) {
                    cursor = klv.next_offset();
                    reader
                        .seek(SeekFrom::Start(cursor))
                        .map_err(|e| format!("Skip fill: {e}"))?;
                } else {
                    break;
                }
            }

            // Read Header Metadata if present in this partition (Footer metadata supersedes open Header)
            if pp.header_byte_count > 0 {
                let meta_end = cursor
                    .saturating_add(pp.header_byte_count)
                    .min(next_part_off);
                let parsed = Self::parse_header_metadata_region(
                    &mut reader,
                    file_len,
                    cursor,
                    meta_end,
                    &pp,
                )?;
                // Prefer Closed/Complete or Footer metadata when it has richer duration
                let replace = match &best_metadata {
                    None => true,
                    Some(prev) => {
                        pp.kind == PartitionKind::Footer
                            || parsed.duration_edit_units > prev.duration_edit_units
                    }
                };
                if replace {
                    best_metadata = Some(parsed);
                }
                cursor = meta_end;
            }

            // Read Index Table Segments if present in this partition
            if pp.index_byte_count > 0 {
                let idx_end = cursor
                    .saturating_add(pp.index_byte_count)
                    .min(next_part_off);
                let mut pos = cursor;
                reader
                    .seek(SeekFrom::Start(pos))
                    .map_err(|e| format!("Seek index table: {e}"))?;
                while pos < idx_end {
                    let Some(klv) = read_klv_header(&mut reader, file_len)? else {
                        break;
                    };
                    if klv.key.matches_ignoring_version(&KEY_INDEX_TABLE_SEGMENT) {
                        let mut val = vec![0u8; klv.value_len as usize];
                        reader
                            .read_exact(&mut val)
                            .map_err(|e| format!("Read index segment: {e}"))?;
                        index_segments.push(IndexTableSegment::decode(&val)?);
                    } else {
                        reader
                            .seek(SeekFrom::Start(klv.next_offset()))
                            .map_err(|e| format!("Skip index fill: {e}"))?;
                    }
                    pos = klv.next_offset();
                }
                cursor = idx_end;
            }

            // Skip any trailing fill before essence data starts
            reader
                .seek(SeekFrom::Start(cursor))
                .map_err(|e| format!("Seek essence start: {e}"))?;
            while cursor < next_part_off {
                let Some(klv) = read_klv_header(&mut reader, file_len)? else {
                    break;
                };
                if is_fill_key(klv.key) {
                    cursor = klv.next_offset();
                    reader
                        .seek(SeekFrom::Start(cursor))
                        .map_err(|e| format!("Skip pre-essence fill: {e}"))?;
                } else {
                    break;
                }
            }
            pp.essence_start_offset = cursor;
            partitions.push(pp);
        }

        index_segments.sort_by_key(|s| s.index_start_position);

        let mut metadata = best_metadata.unwrap_or_default();
        if metadata.operational_pattern.is_zero() {
            metadata.operational_pattern = header_pp.operational_pattern;
        }
        if metadata.essence_containers.is_empty() {
            metadata.essence_containers = header_pp.essence_containers.clone();
        }
        // If duration in header metadata was 0 (open file), infer from index table
        if metadata.duration_edit_units == 0 && !index_segments.is_empty() {
            let total: i64 = index_segments
                .iter()
                .map(|s| {
                    if s.index_duration > 0 {
                        s.index_duration
                    } else {
                        s.index_entries.len() as i64
                    }
                })
                .sum();
            if total > 0 {
                metadata.duration_edit_units = total as u64;
            }
        }

        Ok(Self {
            reader,
            file_len,
            run_in_bytes,
            partitions,
            rip,
            metadata,
            index_segments,
            scanned_offsets: None,
        })
    }

    fn try_read_rip(reader: &mut BufReader<File>, file_len: u64) -> Vec<RipEntry> {
        if file_len < 24 {
            return Vec::new();
        }
        if reader.seek(SeekFrom::Start(file_len - 4)).is_err() {
            return Vec::new();
        }
        let mut len_buf = [0u8; 4];
        if reader.read_exact(&mut len_buf).is_err() {
            return Vec::new();
        }
        let rip_total = u64::from(u32::from_be_bytes(len_buf));
        if rip_total < 24 || rip_total > file_len {
            return Vec::new();
        }
        let rip_start = file_len - rip_total;
        if reader.seek(SeekFrom::Start(rip_start)).is_err() {
            return Vec::new();
        }
        let Ok(Some(klv)) = read_klv_header(reader, file_len) else {
            return Vec::new();
        };
        if !klv.key.matches_ignoring_version(&KEY_RANDOM_INDEX_PACK) {
            return Vec::new();
        }
        // Structural integrity check without artificial size caps:
        // KLV must end cleanly at EOF and contain N * 12-byte entries + 4-byte OverallLength.
        if klv.next_offset() != file_len || klv.value_len < 4 || (klv.value_len - 4) % 12 != 0 {
            return Vec::new();
        }
        let entry_count = ((klv.value_len - 4) / 12) as usize;
        // Stream-read RIP entries in bounded 64 KiB chunks so large RIPs do not
        // require an unbounded raw byte buffer.
        const CHUNK_ENTRIES: usize = 5120; // 61,440 bytes per chunk
        let mut entries = Vec::with_capacity(entry_count.min(65_536));
        let mut seen_offsets = HashSet::new();
        let mut chunk = vec![0u8; CHUNK_ENTRIES * 12];
        let mut remaining = entry_count;
        while remaining > 0 {
            let take = remaining.min(CHUNK_ENTRIES);
            let bytes = &mut chunk[..take * 12];
            if reader.read_exact(bytes).is_err() {
                return Vec::new();
            }
            for rec in bytes.chunks_exact(12) {
                let body_sid = u32::from_be_bytes([rec[0], rec[1], rec[2], rec[3]]);
                let byte_offset = u64::from_be_bytes([
                    rec[4], rec[5], rec[6], rec[7], rec[8], rec[9], rec[10], rec[11],
                ]);
                if byte_offset >= file_len {
                    return Vec::new();
                }
                if seen_offsets.insert(byte_offset) {
                    entries.push(RipEntry {
                        body_sid,
                        byte_offset,
                    });
                }
            }
            remaining -= take;
        }
        entries
    }

    fn read_partition_at(
        reader: &mut BufReader<File>,
        file_len: u64,
        offset: u64,
    ) -> R<PartitionPack> {
        reader
            .seek(SeekFrom::Start(offset))
            .map_err(|e| format!("Seek partition at {offset}: {e}"))?;
        let klv = read_klv_header(reader, file_len)?
            .ok_or_else(|| format!("Unexpected EOF reading partition pack at {offset}"))?;
        let (kind, status) = classify_partition_key(klv.key)
            .ok_or_else(|| format!("KLV at {offset} is not a Partition Pack: {:?}", klv.key))?;
        let mut val = vec![0u8; klv.value_len as usize];
        reader
            .read_exact(&mut val)
            .map_err(|e| format!("Read partition pack payload at {offset}: {e}"))?;
        PartitionPack::decode(kind, status, offset, klv.next_offset(), &val)
    }

    fn parse_header_metadata_region(
        reader: &mut BufReader<File>,
        file_len: u64,
        start: u64,
        end: u64,
        pp: &PartitionPack,
    ) -> R<MxfHeaderMetadata> {
        reader
            .seek(SeekFrom::Start(start))
            .map_err(|e| format!("Seek header metadata: {e}"))?;

        let mut meta = MxfHeaderMetadata {
            operational_pattern: pp.operational_pattern,
            essence_containers: pp.essence_containers.clone(),
            ..MxfHeaderMetadata::default()
        };

        let mut codec_private_tag: Option<u16> = None;

        #[derive(Default)]
        struct RawTrack {
            uid: Ul,
            track_id: u32,
            track_number: u32,
            track_name: String,
            edit_rate: Option<Rational>,
            sequence_uid: Ul,
        }
        #[derive(Default)]
        struct RawSeq {
            uid: Ul,
            data_def: Ul,
            duration: i64,
            components: Vec<Ul>,
        }
        #[derive(Default)]
        struct RawTc {
            uid: Ul,
            duration: i64,
            rounded_base: u16,
            start_tc: i64,
            drop_frame: bool,
        }
        #[derive(Default)]
        struct RawPicDesc {
            linked_track_id: u32,
            sample_rate: Option<Rational>,
            duration: i64,
            coding_ul: Ul,
            width: u32,
            height: u32,
            aspect_ratio: Option<Rational>,
            frame_layout: u8,
            component_depth: u32,
            horiz_subsampling: u32,
            vert_subsampling: u32,
            transfer_ul: Option<Ul>,
            primaries_ul: Option<Ul>,
            codec_private: Vec<u8>,
        }
        #[derive(Default)]
        struct RawSndDesc {
            linked_track_id: u32,
            duration: i64,
            sample_rate: u32,
            channels: u32,
            bits_per_sample: u32,
            compression_ul: Ul,
            codec_private: Vec<u8>,
        }

        let mut mat_track_uids: Vec<Ul> = Vec::new();
        let mut src_track_uids: Vec<Ul> = Vec::new();
        let mut tracks: BTreeMap<Ul, RawTrack> = BTreeMap::new();
        let mut seqs: BTreeMap<Ul, RawSeq> = BTreeMap::new();
        let mut tcs: BTreeMap<Ul, RawTc> = BTreeMap::new();
        let mut pic_descs: Vec<RawPicDesc> = Vec::new();
        let mut snd_descs: Vec<RawSndDesc> = Vec::new();

        let mut pos = start;
        while pos < end {
            let Some(klv) = read_klv_header(reader, file_len)? else {
                break;
            };
            if is_fill_key(klv.key) {
                pos = klv.next_offset();
                reader
                    .seek(SeekFrom::Start(pos))
                    .map_err(|e| format!("Skip metadata fill: {e}"))?;
                continue;
            }
            if klv.key.matches_ignoring_version(&KEY_PRIMER_PACK) {
                let mut val = vec![0u8; klv.value_len as usize];
                reader
                    .read_exact(&mut val)
                    .map_err(|e| format!("Read primer pack: {e}"))?;
                let primer = parse_primer_pack(&val);
                meta.primer_entries = primer.len();
                for (&tag, &ul) in &primer {
                    if ul.matches_ignoring_version(&UL_CODEC_PRIVATE_CONFIG) {
                        codec_private_tag = Some(tag);
                    }
                }
                pos = klv.next_offset();
                continue;
            }
            if klv.key.0[0..14] != METADATA_SET_PREFIX {
                pos = klv.next_offset();
                reader
                    .seek(SeekFrom::Start(pos))
                    .map_err(|e| format!("Skip non-metadata set: {e}"))?;
                continue;
            }
            let class_hi = klv.key.0[14];
            let mut val = vec![0u8; klv.value_len as usize];
            reader
                .read_exact(&mut val)
                .map_err(|e| format!("Read metadata set 0x{class_hi:02x}: {e}"))?;
            let items = parse_local_set(&val)?;
            match class_hi {
                0x2F => {
                    // Preface
                    for (tag, v) in items {
                        match tag {
                            0x3B02 if v.len() == 8 => {
                                meta.last_modified_date.copy_from_slice(v);
                            }
                            0x3B09 if v.len() == 16 => {
                                meta.operational_pattern = Ul(v.try_into().unwrap());
                            }
                            0x3B0A => {
                                let uls = decode_ul_batch(v);
                                if !uls.is_empty() {
                                    meta.essence_containers = uls;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                0x30 => {
                    // Identification
                    let mut id = MxfIdentificationInfo::default();
                    for (tag, v) in items {
                        match tag {
                            0x3C01 => id.company_name = decode_utf16be(v),
                            0x3C02 => id.product_name = decode_utf16be(v),
                            0x3C04 => id.version_string = decode_utf16be(v),
                            0x3C08 => id.platform = decode_utf16be(v),
                            0x3C06 if v.len() == 8 => id.modification_date.copy_from_slice(v),
                            _ => {}
                        }
                    }
                    meta.identification_fields.push(id);
                }
                0x36 => {
                    // MaterialPackage
                    for (tag, v) in items {
                        match tag {
                            0x4402 => meta.title = decode_utf16be(v),
                            0x4403 => mat_track_uids = decode_ul_batch(v),
                            0x4404 | 0x4405 if v.len() == 8 => {
                                if v.iter().any(|&b| b != 0) {
                                    meta.package_dates_nonzero = true;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                0x37 => {
                    // SourcePackage
                    for (tag, v) in items {
                        match tag {
                            0x4403 => src_track_uids = decode_ul_batch(v),
                            0x4404 | 0x4405 if v.len() == 8 => {
                                if v.iter().any(|&b| b != 0) {
                                    meta.package_dates_nonzero = true;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                0x3B => {
                    // TimelineTrack
                    let mut trk = RawTrack::default();
                    for (tag, v) in items {
                        match tag {
                            0x3C0A if v.len() == 16 => trk.uid = Ul(v.try_into().unwrap()),
                            0x4801 if v.len() == 4 => {
                                trk.track_id = u32::from_be_bytes(v.try_into().unwrap());
                            }
                            0x4804 if v.len() == 4 => {
                                trk.track_number = u32::from_be_bytes(v.try_into().unwrap());
                            }
                            0x4802 => trk.track_name = decode_utf16be(v),
                            0x4B01 if v.len() == 8 => trk.edit_rate = Some(read_rational(v)),
                            0x4803 if v.len() == 16 => {
                                trk.sequence_uid = Ul(v.try_into().unwrap());
                            }
                            _ => {}
                        }
                    }
                    tracks.insert(trk.uid, trk);
                }
                0x0F => {
                    // Sequence
                    let mut seq = RawSeq::default();
                    for (tag, v) in items {
                        match tag {
                            0x3C0A if v.len() == 16 => seq.uid = Ul(v.try_into().unwrap()),
                            0x0201 if v.len() == 16 => seq.data_def = Ul(v.try_into().unwrap()),
                            0x0202 if v.len() == 8 => {
                                seq.duration = i64::from_be_bytes(v.try_into().unwrap());
                            }
                            0x1001 => seq.components = decode_ul_batch(v),
                            _ => {}
                        }
                    }
                    seqs.insert(seq.uid, seq);
                }
                0x14 => {
                    // TimecodeComponent
                    let mut tc = RawTc::default();
                    for (tag, v) in items {
                        match tag {
                            0x3C0A if v.len() == 16 => tc.uid = Ul(v.try_into().unwrap()),
                            0x0202 if v.len() == 8 => {
                                tc.duration = i64::from_be_bytes(v.try_into().unwrap());
                            }
                            0x1501 if v.len() == 8 => {
                                tc.start_tc = i64::from_be_bytes(v.try_into().unwrap());
                            }
                            0x1502 if v.len() == 2 => {
                                tc.rounded_base = u16::from_be_bytes([v[0], v[1]]);
                            }
                            0x1503 if !v.is_empty() => tc.drop_frame = v[0] != 0,
                            _ => {}
                        }
                    }
                    tcs.insert(tc.uid, tc);
                }
                0x27 | 0x28 | 0x29 | 0x51 => {
                    // GenericPicture / CDCI / RGBA / MPEGVideo Descriptor
                    let mut pd = RawPicDesc {
                        component_depth: 8,
                        horiz_subsampling: 2,
                        vert_subsampling: 2,
                        ..RawPicDesc::default()
                    };
                    for (tag, v) in items {
                        if Some(tag) == codec_private_tag {
                            pd.codec_private = v.to_vec();
                            continue;
                        }
                        match tag {
                            0x3006 if v.len() == 4 => {
                                pd.linked_track_id = u32::from_be_bytes(v.try_into().unwrap());
                            }
                            0x3001 if v.len() == 8 => pd.sample_rate = Some(read_rational(v)),
                            0x3002 if v.len() == 8 => {
                                pd.duration = i64::from_be_bytes(v.try_into().unwrap());
                            }
                            0x3201 if v.len() == 16 => pd.coding_ul = Ul(v.try_into().unwrap()),
                            0x3203 if v.len() == 4 => {
                                pd.width = u32::from_be_bytes(v.try_into().unwrap());
                            }
                            0x3202 if v.len() == 4 => {
                                pd.height = u32::from_be_bytes(v.try_into().unwrap());
                            }
                            0x320E if v.len() == 8 => pd.aspect_ratio = Some(read_rational(v)),
                            0x320C if !v.is_empty() => pd.frame_layout = v[0],
                            0x3301 if v.len() == 4 => {
                                pd.component_depth = u32::from_be_bytes(v.try_into().unwrap());
                            }
                            0x3302 if v.len() == 4 => {
                                pd.horiz_subsampling = u32::from_be_bytes(v.try_into().unwrap());
                            }
                            0x3308 if v.len() == 4 => {
                                pd.vert_subsampling = u32::from_be_bytes(v.try_into().unwrap());
                            }
                            0x3210 if v.len() == 16 => {
                                pd.transfer_ul = Some(Ul(v.try_into().unwrap()));
                            }
                            0x3219 if v.len() == 16 => {
                                pd.primaries_ul = Some(Ul(v.try_into().unwrap()));
                            }
                            _ => {}
                        }
                    }
                    pic_descs.push(pd);
                }
                0x42 | 0x47 | 0x48 => {
                    // GenericSound / AES3 / WaveAudio Descriptor
                    let mut sd = RawSndDesc {
                        sample_rate: 48_000,
                        channels: 2,
                        bits_per_sample: 24,
                        ..RawSndDesc::default()
                    };
                    for (tag, v) in items {
                        if Some(tag) == codec_private_tag {
                            sd.codec_private = v.to_vec();
                            continue;
                        }
                        match tag {
                            0x3006 if v.len() == 4 => {
                                sd.linked_track_id = u32::from_be_bytes(v.try_into().unwrap());
                            }
                            0x3002 if v.len() == 8 => {
                                sd.duration = i64::from_be_bytes(v.try_into().unwrap());
                            }
                            0x3D03 if v.len() == 8 => {
                                let r = read_rational(v);
                                if r.den > 0 && r.num > 0 {
                                    sd.sample_rate = (r.num / r.den) as u32;
                                }
                            }
                            0x3D07 if v.len() == 4 => {
                                sd.channels = u32::from_be_bytes(v.try_into().unwrap());
                            }
                            0x3D01 if v.len() == 4 => {
                                sd.bits_per_sample = u32::from_be_bytes(v.try_into().unwrap());
                            }
                            0x3D06 if v.len() == 16 => {
                                sd.compression_ul = Ul(v.try_into().unwrap());
                            }
                            _ => {}
                        }
                    }
                    snd_descs.push(sd);
                }
                _ => {}
            }
            pos = klv.next_offset();
        }

        // Resolve MaterialPackage Timecode track
        for uid in mat_track_uids.iter().chain(src_track_uids.iter()) {
            let Some(trk) = tracks.get(uid) else { continue };
            let Some(seq) = seqs.get(&trk.sequence_uid) else { continue };
            if seq.data_def.matches_ignoring_version(&UL_DATA_DEF_TIMECODE)
                && meta.start_timecode.is_none()
            {
                for comp_uid in &seq.components {
                    if let Some(tc) = tcs.get(comp_uid) {
                        let base = if tc.rounded_base > 0 {
                            tc.rounded_base
                        } else {
                            trk.edit_rate
                                .map(|r| r.rounded_timecode_base())
                                .unwrap_or(25)
                        };
                        meta.timecode_base = base;
                        meta.start_timecode =
                            Some(SmpteTimecode::from_frame_number(tc.start_tc, base, tc.drop_frame));
                        if meta.edit_rate.is_none() {
                            meta.edit_rate = trk.edit_rate;
                        }
                        if tc.duration > 0 {
                            meta.duration_edit_units =
                                meta.duration_edit_units.max(tc.duration as u64);
                        }
                        break;
                    }
                }
            }
        }

        // Resolve SourcePackage tracks + Essence Descriptors
        let src_tracks: Vec<&RawTrack> = src_track_uids
            .iter()
            .filter_map(|u| tracks.get(u))
            .collect();

        if let Some(pd) = pic_descs.into_iter().next() {
            let linked = src_tracks
                .iter()
                .copied()
                .find(|t| t.track_id == pd.linked_track_id && pd.linked_track_id != 0)
                .or_else(|| {
                    src_tracks.iter().copied().find(|t| {
                        seqs.get(&t.sequence_uid)
                            .is_some_and(|s| s.data_def.matches_ignoring_version(&UL_DATA_DEF_PICTURE))
                    })
                });
            let edit_rate = pd
                .sample_rate
                .or_else(|| linked.and_then(|t| t.edit_rate))
                .or(meta.edit_rate)
                .unwrap_or(Rational::new(25, 1));
            meta.edit_rate = Some(edit_rate);
            let duration = pd.duration.max(
                linked
                    .and_then(|t| seqs.get(&t.sequence_uid))
                    .map(|s| s.duration)
                    .unwrap_or(0),
            );
            if duration > 0 {
                meta.duration_edit_units = meta.duration_edit_units.max(duration as u64);
            }
            let aspect_ratio = pd.aspect_ratio.unwrap_or_else(|| {
                if pd.width > 0 && pd.height > 0 {
                    Rational::new(pd.width as i32, pd.height as i32).normalized()
                } else {
                    Rational::new(16, 9)
                }
            });
            meta.video = Some(MxfParsedVideoTrack {
                track_id: linked.map(|t| t.track_id).unwrap_or(pd.linked_track_id),
                track_number: linked.map(|t| t.track_number).unwrap_or(0),
                track_name: linked
                    .map(|t| t.track_name.clone())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "Picture".to_owned()),
                codec: MxfVideoCodec::from_coding_ul(pd.coding_ul),
                coding_ul: pd.coding_ul,
                width: pd.width,
                height: pd.height,
                edit_rate,
                aspect_ratio,
                interlaced: pd.frame_layout == 1 || pd.frame_layout == 3,
                component_depth: pd.component_depth.max(8),
                horiz_subsampling: pd.horiz_subsampling.max(1),
                vert_subsampling: pd.vert_subsampling.max(1),
                color_space: MxfColorSpace::from_uls(pd.transfer_ul, pd.primaries_ul),
                duration,
                codec_private: pd.codec_private,
            });
        }

        let sound_src_tracks: Vec<&RawTrack> = src_tracks
            .iter()
            .copied()
            .filter(|t| {
                seqs.get(&t.sequence_uid)
                    .is_some_and(|s| s.data_def.matches_ignoring_version(&UL_DATA_DEF_SOUND))
            })
            .collect();

        for (idx, sd) in snd_descs.into_iter().enumerate() {
            let linked = src_tracks
                .iter()
                .copied()
                .find(|t| t.track_id == sd.linked_track_id && sd.linked_track_id != 0)
                .or_else(|| sound_src_tracks.get(idx).copied());
            let duration = sd.duration.max(
                linked
                    .and_then(|t| seqs.get(&t.sequence_uid))
                    .map(|s| s.duration)
                    .unwrap_or(0),
            );
            if duration > 0 {
                meta.duration_edit_units = meta.duration_edit_units.max(duration as u64);
            }
            let codec = MxfAudioCodec::from_compression_ul(sd.compression_ul, sd.bits_per_sample);
            meta.audio_tracks.push(MxfParsedAudioTrack {
                track_id: linked.map(|t| t.track_id).unwrap_or(sd.linked_track_id),
                track_number: linked.map(|t| t.track_number).unwrap_or(0),
                track_name: linked
                    .map(|t| t.track_name.clone())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| format!("Sound {}", idx + 1)),
                codec,
                compression_ul: sd.compression_ul,
                sample_rate: sd.sample_rate.max(1),
                channels: sd.channels.max(1),
                bits_per_sample: sd.bits_per_sample.max(8),
                duration,
                codec_private: sd.codec_private,
            });
        }

        Ok(meta)
    }

    pub fn metadata(&self) -> &MxfHeaderMetadata {
        &self.metadata
    }

    pub fn partitions(&self) -> &[PartitionPack] {
        &self.partitions
    }

    pub fn rip(&self) -> &[RipEntry] {
        &self.rip
    }

    pub fn index_segments(&self) -> &[IndexTableSegment] {
        &self.index_segments
    }

    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    pub fn edit_rate(&self) -> Rational {
        self.metadata
            .edit_rate
            .or_else(|| self.metadata.video.as_ref().map(|v| v.edit_rate))
            .or_else(|| self.index_segments.first().map(|s| s.index_edit_rate))
            .unwrap_or(Rational::new(25, 1))
    }

    pub fn start_timecode(&self) -> SmpteTimecode {
        self.metadata.start_timecode.unwrap_or(SmpteTimecode {
            hours: 0,
            minutes: 0,
            seconds: 0,
            frames: 0,
            drop_frame: false,
        })
    }

    pub fn edit_unit_count(&self) -> u64 {
        if self.metadata.duration_edit_units > 0 {
            return self.metadata.duration_edit_units;
        }
        let indexed: u64 = self
            .index_segments
            .iter()
            .map(|s| {
                if s.index_duration > 0 {
                    s.index_duration as u64
                } else {
                    s.index_entries.len() as u64
                }
            })
            .sum();
        indexed
    }

    pub fn duration_seconds(&self) -> f64 {
        let rate = self.edit_rate().as_f64();
        if rate <= 0.0 {
            0.0
        } else {
            self.edit_unit_count() as f64 / rate
        }
    }

    /// Translate an essence `stream_offset` (relative to BodySID=1 logical stream)
    /// into `(partition_index, physical_file_offset)`.
    fn stream_offset_to_file_offset(&self, stream_offset: u64) -> R<(usize, u64)> {
        let mut chosen: Option<(usize, &PartitionPack)> = None;
        for (idx, pp) in self.partitions.iter().enumerate() {
            if pp.body_sid != 0 && pp.body_offset <= stream_offset {
                chosen = Some((idx, pp));
            }
        }
        let (p_idx, pp) = chosen.ok_or_else(|| {
            format!("No MXF body partition covers stream offset {stream_offset}")
        })?;
        let file_offset = pp
            .essence_start_offset
            .saturating_add(stream_offset - pp.body_offset);
        if file_offset >= self.file_len {
            return Err(format!(
                "Resolved MXF essence offset {file_offset} exceeds file length {}",
                self.file_len
            ));
        }
        Ok((p_idx, file_offset))
    }

    /// Fallback linear body scan used only if an external MXF file lacks an Index Table.
    fn ensure_scanned_offsets(&mut self) -> R<&[(u64, u64)]> {
        if self.scanned_offsets.is_some() {
            return Ok(self.scanned_offsets.as_deref().unwrap_or(&[]));
        }
        let mut offsets = Vec::new();
        let part_count = self.partitions.len();
        for p_idx in 0..part_count {
            let pp = &self.partitions[p_idx];
            if pp.body_sid == 0 {
                continue;
            }
            let start = pp.essence_start_offset;
            let body_base = pp.body_offset;
            let end = self
                .partitions
                .get(p_idx + 1)
                .map(|next| next.file_offset)
                .unwrap_or(self.file_len);
            let mut pos = start;
            let mut seen_pic_in_cp = false;
            let mut seen_sys_in_cp = false;
            self.reader
                .seek(SeekFrom::Start(pos))
                .map_err(|e| format!("Scan essence partition: {e}"))?;
            while pos < end {
                let Some(klv) = read_klv_header(&mut self.reader, self.file_len)? else {
                    break;
                };
                if is_fill_key(klv.key) {
                    pos = klv.next_offset();
                    self.reader
                        .seek(SeekFrom::Start(pos))
                        .map_err(|e| format!("Skip scan fill: {e}"))?;
                    continue;
                }
                if classify_partition_key(klv.key).is_some()
                    || klv.key.matches_ignoring_version(&KEY_RANDOM_INDEX_PACK)
                {
                    break;
                }
                let starts_new = if is_system_item_key(klv.key) {
                    true
                } else if is_gc_picture_key(klv.key) {
                    !seen_sys_in_cp || seen_pic_in_cp
                } else if is_gc_sound_key(klv.key) {
                    self.metadata.video.is_none()
                        && !seen_sys_in_cp
                        && klv.key.0[15] == 0
                } else {
                    false
                };
                if starts_new {
                    offsets.push((pos, body_base + (pos - start)));
                    seen_sys_in_cp = is_system_item_key(klv.key);
                    seen_pic_in_cp = is_gc_picture_key(klv.key);
                } else if is_gc_picture_key(klv.key) {
                    seen_pic_in_cp = true;
                }
                pos = klv.next_offset();
                self.reader
                    .seek(SeekFrom::Start(pos))
                    .map_err(|e| format!("Advance scan: {e}"))?;
            }
        }
        self.scanned_offsets = Some(offsets);
        Ok(self.scanned_offsets.as_deref().unwrap_or(&[]))
    }

    /// Seek directly to `edit_unit` using the MXF Index Table (CBR or VBR), or
    /// fallback scanned essence map when no Index Table exists.
    pub fn seek_frame(&mut self, edit_unit: u64) -> R<MxfSeekResult> {
        let edit_rate = self.edit_rate();
        let tc_base = if self.metadata.timecode_base > 0 {
            self.metadata.timecode_base
        } else {
            edit_rate.rounded_timecode_base()
        };
        let start_tc = self.start_timecode();
        let tc = SmpteTimecode::from_frame_number(
            start_tc.to_frame_number(tc_base) + edit_unit as i64,
            tc_base,
            start_tc.drop_frame,
        );

        let eu_i64 = edit_unit as i64;
        for seg in &self.index_segments {
            let seg_len = if seg.is_cbr() {
                seg.index_duration
            } else if !seg.index_entries.is_empty() {
                seg.index_entries.len() as i64
            } else {
                seg.index_duration
            };
            if eu_i64 >= seg.index_start_position && eu_i64 < seg.index_start_position + seg_len {
                let local = (eu_i64 - seg.index_start_position) as usize;
                if seg.is_cbr() {
                    let stream_offset = (local as u64)
                        .saturating_mul(u64::from(seg.edit_unit_byte_count));
                    let (p_idx, file_offset) = self.stream_offset_to_file_offset(stream_offset)?;
                    return Ok(MxfSeekResult {
                        requested_edit_unit: edit_unit,
                        resolved_edit_unit: edit_unit,
                        keyframe_edit_unit: edit_unit,
                        file_offset,
                        stream_offset,
                        partition_index: p_idx,
                        flags: 0xC0,
                        timecode: tc,
                        via_index_table: true,
                        cbr_index: true,
                    });
                } else if let Some(entry) = seg.index_entries.get(local) {
                    let (p_idx, file_offset) =
                        self.stream_offset_to_file_offset(entry.stream_offset)?;
                    let kf_eu = (eu_i64 + i64::from(entry.key_frame_offset)).max(0) as u64;
                    return Ok(MxfSeekResult {
                        requested_edit_unit: edit_unit,
                        resolved_edit_unit: edit_unit,
                        keyframe_edit_unit: kf_eu,
                        file_offset,
                        stream_offset: entry.stream_offset,
                        partition_index: p_idx,
                        flags: entry.flags,
                        timecode: tc,
                        via_index_table: true,
                        cbr_index: false,
                    });
                }
            }
        }

        // Fallback if no index table covers this edit unit
        if self.index_segments.is_empty() {
            let offsets = self.ensure_scanned_offsets()?.to_vec();
            let Some(&(file_offset, stream_offset)) = offsets.get(edit_unit as usize) else {
                return Err(format!(
                    "Edit unit {edit_unit} is out of range (total {} edit units)",
                    offsets.len()
                ));
            };
            let p_idx = self
                .partitions
                .iter()
                .rposition(|p| p.file_offset <= file_offset)
                .unwrap_or(0);
            return Ok(MxfSeekResult {
                requested_edit_unit: edit_unit,
                resolved_edit_unit: edit_unit,
                keyframe_edit_unit: edit_unit,
                file_offset,
                stream_offset,
                partition_index: p_idx,
                flags: 0x80,
                timecode: tc,
                via_index_table: false,
                cbr_index: false,
            });
        }

        Err(format!(
            "Edit unit {edit_unit} is out of range (total {} edit units)",
            self.edit_unit_count()
        ))
    }

    /// Seek to the nearest preceding random-access keyframe for `edit_unit`.
    pub fn seek_keyframe(&mut self, edit_unit: u64) -> R<MxfSeekResult> {
        let target = self.seek_frame(edit_unit)?;
        if target.keyframe_edit_unit == target.resolved_edit_unit {
            return Ok(target);
        }
        let mut kf = self.seek_frame(target.keyframe_edit_unit)?;
        kf.requested_edit_unit = edit_unit;
        Ok(kf)
    }

    /// Seek by SMPTE ST 12-1 timecode (drop-frame or non-drop-frame) relative to `start_timecode`.
    pub fn seek_timecode(&mut self, target_tc: SmpteTimecode) -> R<MxfSeekResult> {
        let tc_base = if self.metadata.timecode_base > 0 {
            self.metadata.timecode_base
        } else {
            self.edit_rate().rounded_timecode_base()
        };
        let start_tc = self.start_timecode();
        let start_n = start_tc.to_frame_number(tc_base);
        let target_n = target_tc.to_frame_number(tc_base);
        if target_n < start_n {
            return Err(format!(
                "Requested timecode {} precedes MXF start timecode {}",
                target_tc.format(),
                start_tc.format()
            ));
        }
        self.seek_frame((target_n - start_n) as u64)
    }

    /// Seek by timestamp in milliseconds relative to start of file.
    pub fn seek_ms(&mut self, timestamp_ms: u64) -> R<MxfSeekResult> {
        let rate = self.edit_rate();
        let num = u128::from(rate.num.max(1) as u32);
        let den = u128::from(rate.den.max(1) as u32);
        let eu = ((u128::from(timestamp_ms) * num + (den * 500)) / (den * 1000)) as u64;
        let max_eu = self.edit_unit_count().saturating_sub(1);
        self.seek_frame(eu.min(max_eu))
    }

    /// Read the complete OP1a Content Package (optional System Item timecode,
    /// video frame payload, and all multi-track audio payloads) at `edit_unit`.
    pub fn read_content_package(&mut self, edit_unit: u64) -> R<MxfContentPackage> {
        let loc = self.seek_frame(edit_unit)?;
        let part_end = self
            .partitions
            .get(loc.partition_index + 1)
            .map(|p| p.file_offset)
            .unwrap_or(self.file_len);

        let mut cp = MxfContentPackage {
            edit_unit,
            timecode: Some(loc.timecode),
            keyframe: (loc.flags & 0x80) != 0,
            video: None,
            audio: vec![Vec::new(); self.metadata.audio_tracks.len()],
        };

        let mut pos = loc.file_offset;
        self.reader
            .seek(SeekFrom::Start(pos))
            .map_err(|e| format!("Seek content package {edit_unit}: {e}"))?;

        let mut started = false;
        let mut seen_sys = false;
        let mut seen_pic = false;
        let mut seen_audio_mask: Vec<bool> = vec![false; self.metadata.audio_tracks.len().max(1)];

        while pos < part_end {
            let Some(klv) = read_klv_header(&mut self.reader, self.file_len)? else {
                break;
            };
            if is_fill_key(klv.key) {
                pos = klv.next_offset();
                self.reader
                    .seek(SeekFrom::Start(pos))
                    .map_err(|e| format!("Skip CP fill: {e}"))?;
                continue;
            }
            if classify_partition_key(klv.key).is_some()
                || klv.key.matches_ignoring_version(&KEY_RANDOM_INDEX_PACK)
            {
                break;
            }

            if is_system_item_key(klv.key) {
                if started {
                    break; // Next Content Package starts here
                }
                started = true;
                seen_sys = true;
                let mut val = vec![0u8; klv.value_len as usize];
                self.reader
                    .read_exact(&mut val)
                    .map_err(|e| format!("Read System Item: {e}"))?;
                if let Some(sys_tc) = parse_system_metadata_pack_timecode(&val) {
                    cp.timecode = Some(sys_tc);
                }
                pos = klv.next_offset();
                continue;
            }

            if is_gc_picture_key(klv.key) {
                if seen_pic || (started && !seen_sys && seen_audio_mask.iter().any(|&b| b)) {
                    break;
                }
                started = true;
                seen_pic = true;
                let mut val = vec![0u8; klv.value_len as usize];
                self.reader
                    .read_exact(&mut val)
                    .map_err(|e| format!("Read Picture Element: {e}"))?;
                cp.video = Some(val);
                pos = klv.next_offset();
                continue;
            }

            if is_gc_sound_key(klv.key) {
                let tn = track_number_from_key(klv.key);
                let track_idx = self
                    .metadata
                    .audio_tracks
                    .iter()
                    .position(|t| t.track_number == tn)
                    .unwrap_or_else(|| usize::from(klv.key.0[15]));
                if track_idx < seen_audio_mask.len() && seen_audio_mask[track_idx] {
                    break; // Next Content Package starts here
                }
                started = true;
                if track_idx >= seen_audio_mask.len() {
                    seen_audio_mask.resize(track_idx + 1, false);
                }
                if track_idx >= cp.audio.len() {
                    cp.audio.resize_with(track_idx + 1, Vec::new);
                }
                seen_audio_mask[track_idx] = true;
                let mut val = vec![0u8; klv.value_len as usize];
                self.reader
                    .read_exact(&mut val)
                    .map_err(|e| format!("Read Sound Element {track_idx}: {e}"))?;
                cp.audio[track_idx] = val;
                pos = klv.next_offset();
                continue;
            }

            // Unknown/ancillary KLV within body: advance past it
            pos = klv.next_offset();
            self.reader
                .seek(SeekFrom::Start(pos))
                .map_err(|e| format!("Skip unknown KLV: {e}"))?;
        }

        Ok(cp)
    }

    /// Run a complete SMPTE ST 377-1 / ST 378 structural and zero-provenance audit.
    pub fn validate(&self, raw_bytes: Option<&[u8]>) -> MxfValidationReport {
        let mut findings = Vec::new();
        let has_header = self
            .partitions
            .first()
            .is_some_and(|p| p.kind == PartitionKind::Header);
        let has_footer = self
            .partitions
            .iter()
            .any(|p| p.kind == PartitionKind::Footer);
        let is_op1a = is_op1a_ul(self.metadata.operational_pattern);
        if !has_header {
            findings.push("missing MXF Header Partition Pack".to_owned());
        }
        if !is_op1a {
            findings.push(format!(
                "operational pattern {} is not SMPTE ST 378 OP1a",
                self.metadata.operational_pattern.to_hex()
            ));
        }
        if self.metadata.video.is_none() && self.metadata.audio_tracks.is_empty() {
            findings.push("MXF header metadata declares no picture or sound tracks".to_owned());
        }
        if self.metadata.last_modified_date.iter().any(|&b| b != 0) {
            findings.push("non-zero MXF Preface LastModifiedDate timestamp".to_owned());
        }
        if self.metadata.package_dates_nonzero {
            findings.push("non-zero MXF Package creation or modification timestamp".to_owned());
        }
        for id in &self.metadata.identification_fields {
            if !id.company_name.trim().is_empty() {
                findings.push(format!(
                    "MXF Identification carries company string: {}",
                    id.company_name
                ));
            }
            if !id.product_name.trim().is_empty() {
                findings.push(format!(
                    "MXF Identification carries product/encoder string: {}",
                    id.product_name
                ));
            }
            if !id.version_string.trim().is_empty() {
                findings.push(format!(
                    "MXF Identification carries version string: {}",
                    id.version_string
                ));
            }
            if !id.platform.trim().is_empty() {
                findings.push(format!(
                    "MXF Identification carries platform string: {}",
                    id.platform
                ));
            }
            if id.modification_date.iter().any(|&b| b != 0) {
                findings.push("non-zero MXF Identification ModificationDate".to_owned());
            }
        }
        if let Some(bytes) = raw_bytes {
            if let Err(err) = super::metadata::verify_clean_metadata(bytes) {
                findings.push(err);
            }
        }
        self.finish_validation_report(has_header, has_footer, is_op1a, findings)
    }

    /// Validate structural SMPTE ST 377-1 / ST 378 OP1a compliance AND scan the
    /// entire file in bounded (~1 MiB) streaming chunks for forbidden metadata
    /// or encoder strings, without ever loading the whole file into memory.
    pub fn validate_streaming(&mut self) -> MxfValidationReport {
        let mut report = self.validate(None);
        if self.reader.seek(SeekFrom::Start(0)).is_ok() {
            if let Err(err) =
                super::metadata::verify_no_forbidden_strings_streaming(&mut self.reader)
            {
                report.findings.push(err);
                report.clean_metadata = false;
            }
        }
        report
    }

    fn finish_validation_report(
        &self,
        has_header: bool,
        has_footer: bool,
        is_op1a: bool,
        findings: Vec<String>,
    ) -> MxfValidationReport {
        let indexed_edit_units: u64 = self
            .index_segments
            .iter()
            .map(|s| {
                if s.index_duration > 0 {
                    s.index_duration as u64
                } else {
                    s.index_entries.len() as u64
                }
            })
            .sum();
        let clean_metadata = findings.iter().all(|f| {
            !f.contains("Identification")
                && !f.contains("timestamp")
                && !f.contains("forbidden")
                && !f.contains("ModificationDate")
                && !f.contains("LastModifiedDate")
        });
        MxfValidationReport {
            valid_klv: has_header,
            is_op1a,
            has_header_partition: has_header,
            has_footer_partition: has_footer,
            has_rip: !self.rip.is_empty(),
            has_index_table: !self.index_segments.is_empty(),
            partition_count: self.partitions.len(),
            index_segment_count: self.index_segments.len(),
            indexed_edit_units,
            clean_metadata,
            findings,
        }
    }
}

// ---------------------------------------------------------------------------
// H.264 Annex-B <-> AVCC & Clean SEI Helpers for ST 381-3
// ---------------------------------------------------------------------------

/// Convert 4-byte length-prefixed AVCC sample to Annex-B (`00 00 00 01`) with
/// optional SPS/PPS prefix from `avcC` (for keyframes) and non-playback SEI stripped.
pub fn avcc_to_annexb_clean(sample: &[u8], avcc_config: Option<&[u8]>, prepend_params: bool) -> Vec<u8> {
    let stripped = h264::strip_non_playback_sei(sample);
    let mut out = Vec::with_capacity(stripped.len() + 128);
    if prepend_params {
        if let Some(avcc) = avcc_config {
            for nal in extract_avcc_param_nals(avcc) {
                out.extend_from_slice(&[0, 0, 0, 1]);
                out.extend_from_slice(&nal);
            }
        }
    }
    let mut pos = 0usize;
    while pos + 4 <= stripped.len() {
        let len = u32::from_be_bytes([
            stripped[pos],
            stripped[pos + 1],
            stripped[pos + 2],
            stripped[pos + 3],
        ]) as usize;
        pos += 4;
        if len == 0 || pos + len > stripped.len() {
            break;
        }
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(&stripped[pos..pos + len]);
        pos += len;
    }
    out
}

/// Convert Annex-B H.264 access unit to 4-byte length-prefixed AVCC and strip non-playback SEI.
pub fn annexb_to_avcc_clean(annexb: &[u8]) -> (Vec<u8>, Option<Vec<u8>>) {
    let nals = split_annexb_nals(annexb);
    let mut sps_list: Vec<&[u8]> = Vec::new();
    let mut pps_list: Vec<&[u8]> = Vec::new();
    let mut avcc_sample = Vec::with_capacity(annexb.len() + 32);
    for nal in nals {
        if nal.is_empty() {
            continue;
        }
        let ntype = nal[0] & 0x1F;
        if ntype == 7 {
            sps_list.push(nal);
        } else if ntype == 8 {
            pps_list.push(nal);
        }
        avcc_sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        avcc_sample.extend_from_slice(nal);
    }
    let cleaned = h264::strip_non_playback_sei(&avcc_sample);
    let avcc_record = if !sps_list.is_empty() && !pps_list.is_empty() {
        Some(build_avcc_record(&sps_list, &pps_list))
    } else {
        None
    };
    (cleaned, avcc_record)
}

/// Strip any non-playback SEI NALUs from an Annex-B H.264 frame while preserving Annex-B framing.
pub fn clean_h264_annexb_for_mxf(frame: &[u8]) -> Vec<u8> {
    if !looks_like_annexb(frame) {
        return avcc_to_annexb_clean(frame, None, false);
    }
    let (avcc, _) = annexb_to_avcc_clean(frame);
    avcc_to_annexb_clean(&avcc, None, false)
}

/// Strip non-playback SEI NALUs (such as encoder `user_data_unregistered`) from
/// an Annex-B HEVC access unit while preserving VPS/SPS/PPS/VCL/HDR SEI NALUs.
pub fn clean_hevc_annexb_for_mxf(frame: &[u8]) -> Vec<u8> {
    let nals = split_annexb_nals(frame);
    if nals.is_empty() {
        return frame.to_vec();
    }
    let mut hvcc = Vec::with_capacity(frame.len() + nals.len() * 4);
    for nal in nals {
        if nal.is_empty() {
            continue;
        }
        hvcc.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        hvcc.extend_from_slice(nal);
    }
    hevc::hvcc_to_annexb_clean(&hvcc, None, false)
}

fn looks_like_annexb(bytes: &[u8]) -> bool {
    bytes.starts_with(&[0, 0, 0, 1]) || bytes.starts_with(&[0, 0, 1])
}

fn split_annexb_nals(bytes: &[u8]) -> Vec<&[u8]> {
    let mut nals = Vec::new();
    let mut i = 0usize;
    while i + 3 <= bytes.len() {
        let start_len = if bytes[i..].starts_with(&[0, 0, 0, 1]) {
            4
        } else if bytes[i..].starts_with(&[0, 0, 1]) {
            3
        } else {
            i += 1;
            continue;
        };
        let nal_start = i + start_len;
        let mut j = nal_start;
        while j + 3 <= bytes.len() {
            if bytes[j..].starts_with(&[0, 0, 0, 1]) || bytes[j..].starts_with(&[0, 0, 1]) {
                break;
            }
            j += 1;
        }
        let nal_end = if j + 3 <= bytes.len() { j } else { bytes.len() };
        if nal_end > nal_start {
            nals.push(&bytes[nal_start..nal_end]);
        }
        i = nal_end;
    }
    nals
}

fn extract_avcc_param_nals(avcc: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    if avcc.len() < 7 || avcc[0] != 1 {
        return out;
    }
    let num_sps = usize::from(avcc[5] & 0x1F);
    let mut pos = 6usize;
    for _ in 0..num_sps {
        if pos + 2 > avcc.len() {
            return out;
        }
        let len = u16::from_be_bytes([avcc[pos], avcc[pos + 1]]) as usize;
        pos += 2;
        if pos + len > avcc.len() {
            return out;
        }
        out.push(avcc[pos..pos + len].to_vec());
        pos += len;
    }
    if pos >= avcc.len() {
        return out;
    }
    let num_pps = usize::from(avcc[pos]);
    pos += 1;
    for _ in 0..num_pps {
        if pos + 2 > avcc.len() {
            return out;
        }
        let len = u16::from_be_bytes([avcc[pos], avcc[pos + 1]]) as usize;
        pos += 2;
        if pos + len > avcc.len() {
            return out;
        }
        out.push(avcc[pos..pos + len].to_vec());
        pos += len;
    }
    out
}

fn build_avcc_record(sps_list: &[&[u8]], pps_list: &[&[u8]]) -> Vec<u8> {
    let first_sps = sps_list[0];
    let profile = first_sps.get(1).copied().unwrap_or(66);
    let compat = first_sps.get(2).copied().unwrap_or(0);
    let level = first_sps.get(3).copied().unwrap_or(31);
    let mut out = vec![1, profile, compat, level, 0xFF, 0xE0 | (sps_list.len().min(31) as u8)];
    for sps in sps_list.iter().take(31) {
        out.extend_from_slice(&(sps.len() as u16).to_be_bytes());
        out.extend_from_slice(sps);
    }
    out.push(pps_list.len().min(255) as u8);
    for pps in pps_list.iter().take(255) {
        out.extend_from_slice(&(pps.len() as u16).to_be_bytes());
        out.extend_from_slice(pps);
    }
    out
}

// ---------------------------------------------------------------------------
// Direct In-House Video & Audio Codec Integration
// ---------------------------------------------------------------------------

/// Native bit-depth and chroma representation of a decoded or input video frame,
/// preserving 10-bit precision and 4:2:2 chroma end-to-end without premature
/// truncation to 8-bit YUV420p.
#[derive(Clone, Debug)]
pub enum MxfNativeVideoFrame {
    Yuv420p8 {
        width: usize,
        height: usize,
        y: Vec<u8>,
        u: Vec<u8>,
        v: Vec<u8>,
    },
    Yuv422p8 {
        width: usize,
        height: usize,
        y: Vec<u8>,
        u: Vec<u8>,
        v: Vec<u8>,
    },
    Yuv420p10 {
        width: usize,
        height: usize,
        y10: Vec<u16>,
        u10: Vec<u16>,
        v10: Vec<u16>,
    },
    Yuv422p10 {
        width: usize,
        height: usize,
        y10: Vec<u16>,
        u10: Vec<u16>,
        v10: Vec<u16>,
    },
}

impl MxfNativeVideoFrame {
    pub fn width(&self) -> usize {
        match self {
            Self::Yuv420p8 { width, .. }
            | Self::Yuv422p8 { width, .. }
            | Self::Yuv420p10 { width, .. }
            | Self::Yuv422p10 { width, .. } => *width,
        }
    }

    pub fn height(&self) -> usize {
        match self {
            Self::Yuv420p8 { height, .. }
            | Self::Yuv422p8 { height, .. }
            | Self::Yuv420p10 { height, .. }
            | Self::Yuv422p10 { height, .. } => *height,
        }
    }

    pub fn bit_depth(&self) -> u8 {
        match self {
            Self::Yuv420p8 { .. } | Self::Yuv422p8 { .. } => 8,
            Self::Yuv420p10 { .. } | Self::Yuv422p10 { .. } => 10,
        }
    }

    pub fn is_422(&self) -> bool {
        matches!(self, Self::Yuv422p8 { .. } | Self::Yuv422p10 { .. })
    }

    /// Convert to 8-bit YUV420p when required by an 8-bit 4:2:0 target or preview.
    pub fn to_yuv420p8(&self) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        match self {
            Self::Yuv420p8 { y, u, v, .. } => (y.clone(), u.clone(), v.clone()),
            Self::Yuv422p8 { width, height, y, u, v } => {
                let cw = width / 2;
                let ch = height / 2;
                let mut u420 = Vec::with_capacity(cw * ch);
                let mut v420 = Vec::with_capacity(cw * ch);
                for row in 0..ch {
                    let r0 = row * 2;
                    let r1 = (r0 + 1).min(height.saturating_sub(1));
                    for x in 0..cw {
                        u420.push(((u16::from(u[r0 * cw + x]) + u16::from(u[r1 * cw + x]) + 1) / 2) as u8);
                        v420.push(((u16::from(v[r0 * cw + x]) + u16::from(v[r1 * cw + x]) + 1) / 2) as u8);
                    }
                }
                (y.clone(), u420, v420)
            }
            Self::Yuv420p10 { y10, u10, v10, .. } => (
                y10.iter().map(|&v| ((v.min(1023) + 2) >> 2).min(255) as u8).collect(),
                u10.iter().map(|&v| ((v.min(1023) + 2) >> 2).min(255) as u8).collect(),
                v10.iter().map(|&v| ((v.min(1023) + 2) >> 2).min(255) as u8).collect(),
            ),
            Self::Yuv422p10 { width, height, y10, u10, v10 } => {
                let y = y10.iter().map(|&v| ((v.min(1023) + 2) >> 2).min(255) as u8).collect();
                let cw = width / 2;
                let ch = height / 2;
                let mut u = Vec::with_capacity(cw * ch);
                let mut v = Vec::with_capacity(cw * ch);
                for row in 0..ch {
                    let r0 = row * 2;
                    let r1 = (r0 + 1).min(height.saturating_sub(1));
                    for x in 0..cw {
                        let cu = (u32::from(u10[r0 * cw + x]) + u32::from(u10[r1 * cw + x]) + 4) >> 3;
                        let cv = (u32::from(v10[r0 * cw + x]) + u32::from(v10[r1 * cw + x]) + 4) >> 3;
                        u.push(cu.min(255) as u8);
                        v.push(cv.min(255) as u8);
                    }
                }
                (y, u, v)
            }
        }
    }

    /// Convert to 10-bit 4:2:2 planes preserving native 10-bit / 4:2:2 detail whenever available.
    pub fn to_yuv422p10(&self) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
        match self {
            Self::Yuv422p10 { y10, u10, v10, .. } => (y10.clone(), u10.clone(), v10.clone()),
            Self::Yuv422p8 { y, u, v, .. } => (
                y.iter().map(|&b| u16::from(b) << 2).collect(),
                u.iter().map(|&b| u16::from(b) << 2).collect(),
                v.iter().map(|&b| u16::from(b) << 2).collect(),
            ),
            Self::Yuv420p10 { width, height, y10, u10, v10 } => {
                let cw = width / 2;
                let ch420 = (height / 2).max(1);
                let mut cb = vec![512u16; cw * height];
                let mut cr = vec![512u16; cw * height];
                for row in 0..*height {
                    let r0 = (row / 2).min(ch420 - 1);
                    let r1 = (r0 + 1).min(ch420 - 1);
                    let odd = (row & 1) == 1;
                    for x in 0..cw {
                        let u0 = u10[r0 * cw + x];
                        let u1 = u10[r1 * cw + x];
                        let v0 = v10[r0 * cw + x];
                        let v1 = v10[r1 * cw + x];
                        cb[row * cw + x] = if odd { (u0 + 3 * u1 + 2) / 4 } else { (3 * u0 + u1 + 2) / 4 };
                        cr[row * cw + x] = if odd { (v0 + 3 * v1 + 2) / 4 } else { (3 * v0 + v1 + 2) / 4 };
                    }
                }
                (y10.clone(), cb, cr)
            }
            Self::Yuv420p8 { width, height, y, u, v } => {
                let y10: Vec<u16> = y.iter().map(|&b| u16::from(b) << 2).collect();
                let cw = width / 2;
                let ch420 = (height / 2).max(1);
                let mut cb = vec![512u16; cw * height];
                let mut cr = vec![512u16; cw * height];
                for row in 0..*height {
                    let r0 = (row / 2).min(ch420 - 1);
                    let r1 = (r0 + 1).min(ch420 - 1);
                    let odd = (row & 1) == 1;
                    for x in 0..cw {
                        let u0 = u16::from(u[r0 * cw + x]) << 2;
                        let u1 = u16::from(u[r1 * cw + x]) << 2;
                        let v0 = u16::from(v[r0 * cw + x]) << 2;
                        let v1 = u16::from(v[r1 * cw + x]) << 2;
                        cb[row * cw + x] = if odd { (u0 + 3 * u1 + 2) / 4 } else { (3 * u0 + u1 + 2) / 4 };
                        cr[row * cw + x] = if odd { (v0 + 3 * v1 + 2) / 4 } else { (3 * v0 + v1 + 2) / 4 };
                    }
                }
                (y10, cb, cr)
            }
        }
    }

    /// Convert to 10-bit 4:2:0 planes preserving 10-bit luma/chroma precision.
    pub fn to_yuv420p10(&self) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
        match self {
            Self::Yuv420p10 { y10, u10, v10, .. } => (y10.clone(), u10.clone(), v10.clone()),
            Self::Yuv422p10 { width, height, y10, u10, v10 } => {
                let cw = width / 2;
                let ch = height / 2;
                let mut u = Vec::with_capacity(cw * ch);
                let mut v = Vec::with_capacity(cw * ch);
                for row in 0..ch {
                    let r0 = row * 2;
                    let r1 = (r0 + 1).min(height.saturating_sub(1));
                    for x in 0..cw {
                        u.push(((u32::from(u10[r0 * cw + x]) + u32::from(u10[r1 * cw + x]) + 1) / 2) as u16);
                        v.push(((u32::from(v10[r0 * cw + x]) + u32::from(v10[r1 * cw + x]) + 1) / 2) as u16);
                    }
                }
                (y10.clone(), u, v)
            }
            Self::Yuv420p8 { y, u, v, .. } => (
                y.iter().map(|&b| u16::from(b) << 2).collect(),
                u.iter().map(|&b| u16::from(b) << 2).collect(),
                v.iter().map(|&b| u16::from(b) << 2).collect(),
            ),
            Self::Yuv422p8 { .. } => {
                let (y8, u8p, v8p) = self.to_yuv420p8();
                (
                    y8.into_iter().map(|b| u16::from(b) << 2).collect(),
                    u8p.into_iter().map(|b| u16::from(b) << 2).collect(),
                    v8p.into_iter().map(|b| u16::from(b) << 2).collect(),
                )
            }
        }
    }

    /// Convert to 8-bit 4:2:2 planes preserving full vertical 4:2:2 chroma whenever available.
    pub fn to_yuv422p8(&self) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        match self {
            Self::Yuv422p8 { y, u, v, .. } => (y.clone(), u.clone(), v.clone()),
            Self::Yuv422p10 { y10, u10, v10, .. } => (
                y10.iter().map(|&v| ((v.min(1023) + 2) >> 2).min(255) as u8).collect(),
                u10.iter().map(|&v| ((v.min(1023) + 2) >> 2).min(255) as u8).collect(),
                v10.iter().map(|&v| ((v.min(1023) + 2) >> 2).min(255) as u8).collect(),
            ),
            Self::Yuv420p8 { width, height, y, u, v } => {
                let cw = width / 2;
                let ch420 = (height / 2).max(1);
                let mut u422 = Vec::with_capacity(cw * height);
                let mut v422 = Vec::with_capacity(cw * height);
                for row in 0..*height {
                    let crow = (row / 2).min(ch420 - 1);
                    u422.extend_from_slice(&u[crow * cw..(crow + 1) * cw]);
                    v422.extend_from_slice(&v[crow * cw..(crow + 1) * cw]);
                }
                (y.clone(), u422, v422)
            }
            Self::Yuv420p10 { width, height, y10, u10, v10 } => {
                let y: Vec<u8> = y10.iter().map(|&v| ((v.min(1023) + 2) >> 2).min(255) as u8).collect();
                let cw = width / 2;
                let ch420 = (height / 2).max(1);
                let mut u422 = Vec::with_capacity(cw * height);
                let mut v422 = Vec::with_capacity(cw * height);
                for row in 0..*height {
                    let crow = (row / 2).min(ch420 - 1);
                    for x in 0..cw {
                        u422.push(((u10[crow * cw + x].min(1023) + 2) >> 2).min(255) as u8);
                        v422.push(((v10[crow * cw + x].min(1023) + 2) >> 2).min(255) as u8);
                    }
                }
                (y, u422, v422)
            }
        }
    }
}

/// Decoded MXF video frame returned by `MxfReader::decode_video_frame`,
/// carrying both 8-bit preview planes (`y`, `u`, `v`) and native bit-depth /
/// chroma planes (`native`) without loss.
#[derive(Clone, Debug)]
pub struct DecodedMxfVideoFrame {
    pub edit_unit: u64,
    pub width: usize,
    pub height: usize,
    pub bit_depth: u8,
    pub chroma_422: bool,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
    pub native: MxfNativeVideoFrame,
    pub timecode: SmpteTimecode,
}

/// Decoded multi-channel PCM audio returned by `MxfReader::decode_audio_track`.
#[derive(Clone, Debug)]
pub struct DecodedMxfAudio {
    pub track_index: usize,
    pub track_name: String,
    pub sample_rate: u32,
    pub channels: u32,
    pub bits_per_sample: u32,
    /// Interleaved signed 16-bit PCM samples (`frames * channels`).
    pub pcm_i16: Vec<i16>,
    /// Interleaved signed 24-bit-in-i32 PCM samples (`-8_388_608..=8_388_607`).
    pub pcm_i32: Vec<i32>,
    /// Interleaved full-scale signed 32-bit PCM samples (`i32::MIN..=i32::MAX`)
    /// preserving full 16/24/32-bit and floating-point source precision.
    pub pcm_full_i32: Vec<i32>,
}

/// Encode interleaved full-scale signed 32-bit PCM (`i32::MIN..=i32::MAX`) into
/// MXF sound essence bytes (16/24/32-bit LE/BE) with zero precision loss.
pub fn encode_pcm_samples_full_i32(codec: MxfAudioCodec, samples: &[i32]) -> R<Vec<u8>> {
    match codec {
        MxfAudioCodec::Pcm16Le => {
            let mut out = Vec::with_capacity(samples.len() * 2);
            for &s in samples {
                let v = (s >> 16) as i16;
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        MxfAudioCodec::Pcm16Be => {
            let mut out = Vec::with_capacity(samples.len() * 2);
            for &s in samples {
                let v = (s >> 16) as i16;
                out.extend_from_slice(&v.to_be_bytes());
            }
            Ok(out)
        }
        MxfAudioCodec::Pcm24Le => {
            let mut out = Vec::with_capacity(samples.len() * 3);
            for &s in samples {
                let v = s >> 8;
                let b = v.to_le_bytes();
                out.extend_from_slice(&b[0..3]);
            }
            Ok(out)
        }
        MxfAudioCodec::Pcm24Be => {
            let mut out = Vec::with_capacity(samples.len() * 3);
            for &s in samples {
                let v = s >> 8;
                let b = v.to_be_bytes();
                out.extend_from_slice(&b[1..4]);
            }
            Ok(out)
        }
        MxfAudioCodec::Pcm32Le => {
            let mut out = Vec::with_capacity(samples.len() * 4);
            for &s in samples {
                out.extend_from_slice(&s.to_le_bytes());
            }
            Ok(out)
        }
        other => Err(format!("Codec {:?} is not uncompressed PCM", other)),
    }
}

/// Encode interleaved 24-bit-in-i32 PCM samples into MXF sound essence bytes.
pub fn encode_pcm_samples_i32(codec: MxfAudioCodec, samples: &[i32]) -> R<Vec<u8>> {
    let full: Vec<i32> = samples
        .iter()
        .map(|&s| s.clamp(-8_388_608, 8_388_607) << 8)
        .collect();
    encode_pcm_samples_full_i32(codec, &full)
}

/// Encode interleaved 16-bit PCM into MXF sound essence bytes (16/24/32-bit LE/BE).
pub fn encode_pcm_samples_i16(codec: MxfAudioCodec, samples: &[i16]) -> R<Vec<u8>> {
    let full: Vec<i32> = samples.iter().map(|&s| i32::from(s) << 16).collect();
    encode_pcm_samples_full_i32(codec, &full)
}

/// Decode uncompressed MXF PCM sound essence bytes into `(i16, i24_in_i32, full_i32)`.
pub fn decode_pcm_bytes_full(codec: MxfAudioCodec, bytes: &[u8]) -> R<(Vec<i16>, Vec<i32>, Vec<i32>)> {
    match codec {
        MxfAudioCodec::Pcm16Le => {
            let n = bytes.len() / 2;
            let mut out16 = Vec::with_capacity(n);
            let mut out24 = Vec::with_capacity(n);
            let mut out32 = Vec::with_capacity(n);
            for c in bytes.chunks_exact(2) {
                let v = i16::from_le_bytes([c[0], c[1]]);
                out16.push(v);
                out24.push(i32::from(v) << 8);
                out32.push(i32::from(v) << 16);
            }
            Ok((out16, out24, out32))
        }
        MxfAudioCodec::Pcm16Be => {
            let n = bytes.len() / 2;
            let mut out16 = Vec::with_capacity(n);
            let mut out24 = Vec::with_capacity(n);
            let mut out32 = Vec::with_capacity(n);
            for c in bytes.chunks_exact(2) {
                let v = i16::from_be_bytes([c[0], c[1]]);
                out16.push(v);
                out24.push(i32::from(v) << 8);
                out32.push(i32::from(v) << 16);
            }
            Ok((out16, out24, out32))
        }
        MxfAudioCodec::Pcm24Le => {
            let n = bytes.len() / 3;
            let mut out16 = Vec::with_capacity(n);
            let mut out24 = Vec::with_capacity(n);
            let mut out32 = Vec::with_capacity(n);
            for c in bytes.chunks_exact(3) {
                let sign = if (c[2] & 0x80) != 0 { 0xFF } else { 0x00 };
                let v24 = i32::from_le_bytes([c[0], c[1], c[2], sign]);
                out24.push(v24);
                out32.push(v24 << 8);
                out16.push((v24 >> 8) as i16);
            }
            Ok((out16, out24, out32))
        }
        MxfAudioCodec::Pcm24Be => {
            let n = bytes.len() / 3;
            let mut out16 = Vec::with_capacity(n);
            let mut out24 = Vec::with_capacity(n);
            let mut out32 = Vec::with_capacity(n);
            for c in bytes.chunks_exact(3) {
                let sign = if (c[0] & 0x80) != 0 { 0xFF } else { 0x00 };
                let v24 = i32::from_be_bytes([sign, c[0], c[1], c[2]]);
                out24.push(v24);
                out32.push(v24 << 8);
                out16.push((v24 >> 8) as i16);
            }
            Ok((out16, out24, out32))
        }
        MxfAudioCodec::Pcm32Le => {
            let n = bytes.len() / 4;
            let mut out16 = Vec::with_capacity(n);
            let mut out24 = Vec::with_capacity(n);
            let mut out32 = Vec::with_capacity(n);
            for c in bytes.chunks_exact(4) {
                let v = i32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                out32.push(v);
                out24.push(v >> 8);
                out16.push((v >> 16) as i16);
            }
            Ok((out16, out24, out32))
        }
        other => Err(format!("Codec {:?} is not uncompressed PCM", other)),
    }
}

/// Decode uncompressed MXF PCM sound essence bytes into `(i16, i24_in_i32)`.
pub fn decode_pcm_bytes(codec: MxfAudioCodec, bytes: &[u8]) -> R<(Vec<i16>, Vec<i32>)> {
    let (i16s, i24s, _) = decode_pcm_bytes_full(codec, bytes)?;
    Ok((i16s, i24s))
}

/// Pack 8-bit planar YUV422p into SMPTE ST 384 UYVY 4:2:2 uncompressed picture bytes
/// preserving full vertical chroma resolution.
pub fn encode_uncompressed_uyvy_422(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    width: usize,
    height: usize,
) -> R<Vec<u8>> {
    if width < 2 || height < 2 || width % 2 != 0 || height % 2 != 0 {
        return Err("Uncompressed YUV422 requires even dimensions >= 2x2".into());
    }
    let cw = width / 2;
    if y.len() < width * height || u.len() < cw * height || v.len() < cw * height {
        return Err("Uncompressed YUV422p input planes truncated".into());
    }
    let mut out = Vec::with_capacity(width * height * 2);
    for row in 0..height {
        for pair in 0..cw {
            let cb = u[row * cw + pair];
            let cr = v[row * cw + pair];
            let y0 = y[row * width + pair * 2];
            let y1 = y[row * width + pair * 2 + 1];
            out.extend_from_slice(&[cb, y0, cr, y1]);
        }
    }
    Ok(out)
}

/// Unpack SMPTE ST 384 UYVY 4:2:2 uncompressed picture bytes into native 8-bit planar YUV422p.
pub fn decode_uncompressed_uyvy_422(
    uyvy: &[u8],
    width: usize,
    height: usize,
) -> R<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    let expected = width * height * 2;
    if uyvy.len() < expected {
        return Err(format!(
            "Uncompressed UYVY frame truncated ({} < {expected})",
            uyvy.len()
        ));
    }
    let cw = width / 2;
    let mut y = vec![0u8; width * height];
    let mut u = vec![128u8; cw * height];
    let mut v = vec![128u8; cw * height];
    for row in 0..height {
        for pair in 0..cw {
            let off = (row * cw + pair) * 4;
            u[row * cw + pair] = uyvy[off];
            y[row * width + pair * 2] = uyvy[off + 1];
            v[row * cw + pair] = uyvy[off + 2];
            y[row * width + pair * 2 + 1] = uyvy[off + 3];
        }
    }
    Ok((y, u, v))
}

/// Pack 8-bit planar YUV420p into SMPTE ST 384 UYVY 4:2:2 uncompressed picture bytes.
pub fn encode_uncompressed_uyvy(y: &[u8], u: &[u8], v: &[u8], width: usize, height: usize) -> R<Vec<u8>> {
    if width < 2 || height < 2 || width % 2 != 0 || height % 2 != 0 {
        return Err("Uncompressed YUV422 requires even dimensions >= 2x2".into());
    }
    let cw = width / 2;
    let ch = height / 2;
    if y.len() < width * height || u.len() < cw * ch || v.len() < cw * ch {
        return Err("Uncompressed YUV422 input planes truncated".into());
    }
    let mut out = Vec::with_capacity(width * height * 2);
    for row in 0..height {
        let crow = row / 2;
        for pair in 0..cw {
            let cb = u[crow * cw + pair];
            let cr = v[crow * cw + pair];
            let y0 = y[row * width + pair * 2];
            let y1 = y[row * width + pair * 2 + 1];
            out.extend_from_slice(&[cb, y0, cr, y1]);
        }
    }
    Ok(out)
}

/// Unpack SMPTE ST 384 UYVY 4:2:2 uncompressed picture bytes into planar YUV420p.
pub fn decode_uncompressed_uyvy(
    uyvy: &[u8],
    width: usize,
    height: usize,
) -> R<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    let (y, u422, v422) = decode_uncompressed_uyvy_422(uyvy, width, height)?;
    let native = MxfNativeVideoFrame::Yuv422p8 {
        width,
        height,
        y,
        u: u422,
        v: v422,
    };
    Ok(native.to_yuv420p8())
}

impl MxfReader {
    /// Seek to `edit_unit` and decode the video frame using the integrated
    /// in-house video codec (H.264/AVC-Intra, ProRes 10-bit 4:2:2, MPEG-2,
    /// HEVC 8/10-bit, DV25, FFV1, or Uncompressed YUV 4:2:2), preserving
    /// native bit depth and chroma subsampling in `frame.native` alongside
    /// 8-bit preview planes.
    pub fn decode_video_frame(&mut self, edit_unit: u64) -> R<DecodedMxfVideoFrame> {
        let vid = self
            .metadata
            .video
            .clone()
            .ok_or_else(|| "MXF file contains no video track".to_owned())?;
        let codec = vid
            .codec
            .ok_or_else(|| format!("Unsupported MXF picture codec UL {}", vid.coding_ul.to_hex()))?;
        let target_loc = self.seek_frame(edit_unit)?;

        match codec {
            MxfVideoCodec::ProResProxy
            | MxfVideoCodec::ProResLt
            | MxfVideoCodec::ProRes422
            | MxfVideoCodec::ProRes422Hq => {
                let cp = self.read_content_package(edit_unit)?;
                let raw = cp
                    .video
                    .ok_or_else(|| format!("No video payload at edit unit {edit_unit}"))?;
                let decoded = prores::decode_prores_frame(&raw)?;
                let (y, u, v) = decoded.to_yuv420p_8bit();
                let w = decoded.width;
                let h = decoded.height;
                let native = MxfNativeVideoFrame::Yuv422p10 {
                    width: w,
                    height: h,
                    y10: decoded.y10,
                    u10: decoded.cb10,
                    v10: decoded.cr10,
                };
                Ok(DecodedMxfVideoFrame {
                    edit_unit,
                    width: w,
                    height: h,
                    bit_depth: 10,
                    chroma_422: true,
                    y,
                    u,
                    v,
                    native,
                    timecode: cp.timecode.unwrap_or(target_loc.timecode),
                })
            }
            MxfVideoCodec::Ffv1 => {
                let cp = self.read_content_package(edit_unit)?;
                let raw = cp
                    .video
                    .ok_or_else(|| format!("No video payload at edit unit {edit_unit}"))?;
                let config_rec = if !vid.codec_private.is_empty() {
                    vid.codec_private.clone()
                } else {
                    ffv1::Ffv1Config::yuv420p_8bit(vid.width as usize, vid.height as usize)
                        .configuration_record()
                };
                let (y, u, v) = ffv1::decode_ffv1_frame(
                    &config_rec,
                    &raw,
                    vid.width as usize,
                    vid.height as usize,
                )?;
                let w = vid.width as usize;
                let h = vid.height as usize;
                let native = MxfNativeVideoFrame::Yuv420p8 {
                    width: w,
                    height: h,
                    y: y.clone(),
                    u: u.clone(),
                    v: v.clone(),
                };
                Ok(DecodedMxfVideoFrame {
                    edit_unit,
                    width: w,
                    height: h,
                    bit_depth: 8,
                    chroma_422: false,
                    y,
                    u,
                    v,
                    native,
                    timecode: cp.timecode.unwrap_or(target_loc.timecode),
                })
            }
            MxfVideoCodec::UncompressedYuv422 => {
                let cp = self.read_content_package(edit_unit)?;
                let raw = cp
                    .video
                    .ok_or_else(|| format!("No video payload at edit unit {edit_unit}"))?;
                let w = vid.width as usize;
                let h = vid.height as usize;
                let (y422, u422, v422) = decode_uncompressed_uyvy_422(&raw, w, h)?;
                let native = MxfNativeVideoFrame::Yuv422p8 {
                    width: w,
                    height: h,
                    y: y422,
                    u: u422,
                    v: v422,
                };
                let (y, u, v) = native.to_yuv420p8();
                Ok(DecodedMxfVideoFrame {
                    edit_unit,
                    width: w,
                    height: h,
                    bit_depth: 8,
                    chroma_422: true,
                    y,
                    u,
                    v,
                    native,
                    timecode: cp.timecode.unwrap_or(target_loc.timecode),
                })
            }
            MxfVideoCodec::Hevc => {
                let start_eu = target_loc.keyframe_edit_unit.min(edit_unit);
                let mut stream = Vec::new();
                let mut last_tc = target_loc.timecode;
                for eu in start_eu..=edit_unit {
                    let cp = self.read_content_package(eu)?;
                    if let Some(raw) = cp.video {
                        if looks_like_annexb(&raw) {
                            stream.extend_from_slice(&raw);
                        } else {
                            let converted = hevc::hvcc_to_annexb_clean(
                                &raw,
                                (!vid.codec_private.is_empty()).then_some(vid.codec_private.as_slice()),
                                eu == start_eu,
                            );
                            stream.extend_from_slice(&converted);
                        }
                    }
                    last_tc = cp.timecode.unwrap_or(target_loc.timecode);
                }
                let (_, _, _, frames) = hevc::dec::decode_annexb_native(&stream)?;
                let idx = (edit_unit - start_eu) as usize;
                let pic = frames
                    .get(idx)
                    .or_else(|| frames.last())
                    .ok_or_else(|| "HEVC MXF GOP produced no decoded picture".to_owned())?;
                let native = if pic.depth > 8 {
                    MxfNativeVideoFrame::Yuv420p10 {
                        width: pic.width,
                        height: pic.height,
                        y10: pic.y.clone(),
                        u10: pic.u.clone(),
                        v10: pic.v.clone(),
                    }
                } else {
                    MxfNativeVideoFrame::Yuv420p8 {
                        width: pic.width,
                        height: pic.height,
                        y: pic.y.iter().map(|&v| v.min(255) as u8).collect(),
                        u: pic.u.iter().map(|&v| v.min(255) as u8).collect(),
                        v: pic.v.iter().map(|&v| v.min(255) as u8).collect(),
                    }
                };
                let (y, u, v) = native.to_yuv420p8();
                Ok(DecodedMxfVideoFrame {
                    edit_unit,
                    width: pic.width,
                    height: pic.height,
                    bit_depth: pic.depth,
                    chroma_422: false,
                    y,
                    u,
                    v,
                    native,
                    timecode: last_tc,
                })
            }
            MxfVideoCodec::Dv => {
                let cp = self.read_content_package(edit_unit)?;
                let raw = cp
                    .video
                    .ok_or_else(|| format!("No DV payload at edit unit {edit_unit}"))?;
                let dec = dv::decode_dv_frame(&raw)?;
                let native = MxfNativeVideoFrame::Yuv420p8 {
                    width: dec.width,
                    height: dec.height,
                    y: dec.y.clone(),
                    u: dec.u.clone(),
                    v: dec.v.clone(),
                };
                Ok(DecodedMxfVideoFrame {
                    edit_unit,
                    width: dec.width,
                    height: dec.height,
                    bit_depth: 8,
                    chroma_422: false,
                    y: dec.y,
                    u: dec.u,
                    v: dec.v,
                    native,
                    timecode: cp.timecode.unwrap_or(target_loc.timecode),
                })
            }
            MxfVideoCodec::H264 | MxfVideoCodec::AvcIntra => {
                let start_eu = target_loc.keyframe_edit_unit.min(edit_unit);
                let first_cp = self.read_content_package(start_eu)?;
                let first_raw = first_cp
                    .video
                    .ok_or_else(|| format!("No H.264 payload at keyframe {start_eu}"))?;
                let (first_avcc, inline_rec) = if looks_like_annexb(&first_raw) {
                    annexb_to_avcc_clean(&first_raw)
                } else {
                    (first_raw.clone(), None)
                };
                let avcc_rec = inline_rec
                    .or_else(|| (!vid.codec_private.is_empty()).then(|| vid.codec_private.clone()))
                    .ok_or_else(|| "H.264 MXF track lacks SPS/PPS avcC configuration".to_owned())?;
                let mut dec = BaselineH264Decoder::from_avcc(&avcc_rec)?;
                let mut last_frame = dec.decode_avcc_sample(&first_avcc)?;
                let mut last_tc = first_cp.timecode.unwrap_or(target_loc.timecode);
                for eu in (start_eu + 1)..=edit_unit {
                    let cp = self.read_content_package(eu)?;
                    let raw = cp
                        .video
                        .ok_or_else(|| format!("No H.264 payload at edit unit {eu}"))?;
                    let sample = if looks_like_annexb(&raw) {
                        annexb_to_avcc_clean(&raw).0
                    } else {
                        raw
                    };
                    last_frame = dec.decode_avcc_sample(&sample)?;
                    last_tc = cp.timecode.unwrap_or(target_loc.timecode);
                }
                let native = MxfNativeVideoFrame::Yuv420p8 {
                    width: last_frame.width,
                    height: last_frame.height,
                    y: last_frame.y.clone(),
                    u: last_frame.u.clone(),
                    v: last_frame.v.clone(),
                };
                Ok(DecodedMxfVideoFrame {
                    edit_unit,
                    width: last_frame.width,
                    height: last_frame.height,
                    bit_depth: 8,
                    chroma_422: false,
                    y: last_frame.y,
                    u: last_frame.u,
                    v: last_frame.v,
                    native,
                    timecode: last_tc,
                })
            }
            MxfVideoCodec::Mpeg2 => {
                let start_eu = target_loc.keyframe_edit_unit.min(edit_unit);
                let mut es = Vec::new();
                let mut last_tc = target_loc.timecode;
                for eu in start_eu..=edit_unit {
                    let cp = self.read_content_package(eu)?;
                    if let Some(raw) = cp.video {
                        es.extend_from_slice(&raw);
                    }
                    last_tc = cp.timecode.unwrap_or(target_loc.timecode);
                }
                let frames = mpeg2::decode_mpeg2(&es)
                    .map_err(|e| format!("Decode MPEG-2 MXF GOP: {e}"))?;
                let idx = (edit_unit - start_eu) as usize;
                let pic = frames
                    .get(idx)
                    .or_else(|| frames.last())
                    .ok_or_else(|| "MPEG-2 MXF GOP produced no decoded picture".to_owned())?;
                let native = MxfNativeVideoFrame::Yuv420p8 {
                    width: pic.width,
                    height: pic.height,
                    y: pic.y.clone(),
                    u: pic.cb.clone(),
                    v: pic.cr.clone(),
                };
                Ok(DecodedMxfVideoFrame {
                    edit_unit,
                    width: pic.width,
                    height: pic.height,
                    bit_depth: 8,
                    chroma_422: false,
                    y: pic.y.clone(),
                    u: pic.cb.clone(),
                    v: pic.cr.clone(),
                    native,
                    timecode: last_tc,
                })
            }
        }
    }

    /// Decode an entire audio track (or edit unit range) using the integrated
    /// in-house audio codecs (PCM 16/24/32 LE/BE, AC-3, AAC-LC, MP2, FLAC),
    /// preserving full 24-bit and 32-bit sample precision in `pcm_full_i32`.
    pub fn decode_audio_track(
        &mut self,
        track_index: usize,
        start_edit_unit: u64,
        count: Option<u64>,
    ) -> R<DecodedMxfAudio> {
        let track = self
            .metadata
            .audio_tracks
            .get(track_index)
            .cloned()
            .ok_or_else(|| {
                format!(
                    "MXF audio track index {track_index} out of range (file has {} audio tracks)",
                    self.metadata.audio_tracks.len()
                )
            })?;
        let total = self.edit_unit_count();
        let end = count
            .map(|c| start_edit_unit.saturating_add(c).min(total))
            .unwrap_or(total);

        let mut raw_packets: Vec<Vec<u8>> = Vec::new();
        let mut concat = Vec::new();
        for eu in start_edit_unit..end {
            let cp = self.read_content_package(eu)?;
            if let Some(pkt) = cp.audio.get(track_index) {
                if !pkt.is_empty() {
                    concat.extend_from_slice(pkt);
                    raw_packets.push(pkt.clone());
                }
            }
        }

        let (pcm_i16, pcm_i32, pcm_full_i32) = match track.codec {
            MxfAudioCodec::Pcm16Le
            | MxfAudioCodec::Pcm24Le
            | MxfAudioCodec::Pcm32Le
            | MxfAudioCodec::Pcm16Be
            | MxfAudioCodec::Pcm24Be => decode_pcm_bytes_full(track.codec, &concat)?,
            MxfAudioCodec::Ac3 => {
                let decoded = ac3::decode_pcm(&concat)?;
                let frames = decoded.planes.first().map(|p| p.len()).unwrap_or(0);
                let ch = decoded.planes.len();
                let mut i16_out = Vec::with_capacity(frames * ch);
                let mut i24_out = Vec::with_capacity(frames * ch);
                let mut i32_out = Vec::with_capacity(frames * ch);
                for f in 0..frames {
                    for plane in &decoded.planes {
                        let v16 = plane.get(f).copied().unwrap_or(0i16);
                        i16_out.push(v16);
                        i24_out.push(i32::from(v16) << 8);
                        i32_out.push(i32::from(v16) << 16);
                    }
                }
                (i16_out, i24_out, i32_out)
            }
            MxfAudioCodec::Aac => {
                let floats = aac_lc::decode_audio_with_rate(
                    &raw_packets,
                    track.channels as usize,
                    track.sample_rate,
                )?;
                floats_to_pcm_triple(floats)
            }
            MxfAudioCodec::Mp2 => {
                let decoded = mp2::decode_pcm(&concat)?;
                floats_to_pcm_triple(decoded.samples)
            }
            MxfAudioCodec::Flac => {
                let decoded = crate::audio_codecs::flac::decode_flac(&concat)?;
                floats_to_pcm_triple(decoded.samples)
            }
        };

        Ok(DecodedMxfAudio {
            track_index,
            track_name: track.track_name,
            sample_rate: track.sample_rate,
            channels: track.channels,
            bits_per_sample: track.bits_per_sample,
            pcm_i16,
            pcm_i32,
            pcm_full_i32,
        })
    }
}

fn floats_to_pcm_triple(floats: Vec<f32>) -> (Vec<i16>, Vec<i32>, Vec<i32>) {
    let mut i16_out = Vec::with_capacity(floats.len());
    let mut i24_out = Vec::with_capacity(floats.len());
    let mut i32_out = Vec::with_capacity(floats.len());
    for s in floats {
        let clamped = f64::from(s.clamp(-1.0, 1.0));
        i16_out.push((clamped * 32767.0).round() as i16);
        i24_out.push((clamped * 8_388_607.0).round() as i32);
        i32_out.push((clamped * 2_147_483_647.0).round() as i32);
    }
    (i16_out, i24_out, i32_out)
}

fn mxf_color_to_itu_codes(cs: MxfColorSpace) -> (u8, u8, u8) {
    match cs {
        MxfColorSpace::Bt709 => (1, 1, 1),
        MxfColorSpace::Bt601 => (6, 6, 6),
        MxfColorSpace::PqBt2020 => (9, 16, 9),
        MxfColorSpace::HlgBt2020 => (9, 18, 9),
        MxfColorSpace::Bt2020Sdr => (9, 14, 9),
    }
}

fn mxf_color_to_prores(cs: MxfColorSpace) -> ProResColorInfo {
    let (primaries, transfer, matrix) = mxf_color_to_itu_codes(cs);
    ProResColorInfo {
        primaries,
        transfer,
        matrix,
        interlace_mode: 0,
    }
}

/// High-precision audio input buffer (16-bit, full 32-bit, or f32) so
/// transcoding never truncates 24-bit/32-bit/float sources to 16-bit.
#[derive(Clone, Copy)]
pub enum MxfAudioSamples<'a> {
    I16(&'a [i16]),
    FullI32(&'a [i32]),
    F32(&'a [f32]),
}

impl<'a> MxfAudioSamples<'a> {
    pub fn len(&self) -> usize {
        match self {
            Self::I16(s) => s.len(),
            Self::FullI32(s) => s.len(),
            Self::F32(s) => s.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn to_full_i32_range(&self, start: usize, end: usize) -> Vec<i32> {
        let end = end.min(self.len());
        if start >= end {
            return Vec::new();
        }
        match self {
            Self::I16(s) => s[start..end].iter().map(|&v| i32::from(v) << 16).collect(),
            Self::FullI32(s) => s[start..end].to_vec(),
            Self::F32(s) => s[start..end]
                .iter()
                .map(|&v| (f64::from(v.clamp(-1.0, 1.0)) * 2_147_483_647.0).round() as i32)
                .collect(),
        }
    }

    pub fn to_f32_all(&self) -> Vec<f32> {
        match self {
            Self::I16(s) => s.iter().map(|&v| f32::from(v) / 32768.0).collect(),
            Self::FullI32(s) => s.iter().map(|&v| (v as f64 / 2_147_483_648.0) as f32).collect(),
            Self::F32(s) => s.to_vec(),
        }
    }

    pub fn to_i16_all(&self) -> Vec<i16> {
        match self {
            Self::I16(s) => s.to_vec(),
            Self::FullI32(s) => s.iter().map(|&v| (v >> 16) as i16).collect(),
            Self::F32(s) => s
                .iter()
                .map(|&v| (v.clamp(-1.0, 1.0) * 32767.0).round() as i16)
                .collect(),
        }
    }
}

/// High-precision audio track descriptor for streaming MXF encoding.
pub struct MxfHighPrecisionAudioTrack<'a> {
    pub track_name: String,
    pub codec: MxfAudioCodec,
    pub sample_rate: u32,
    pub channels: u32,
    pub samples: MxfAudioSamples<'a>,
}

/// Compute codec-private header bytes and effective output dimensions for a
/// video track BEFORE streaming frames into `MxfWriter::create`.
pub fn prepare_mxf_video_track_spec(
    video_codec: MxfVideoCodec,
    width: u32,
    height: u32,
    edit_rate: Rational,
    bitrate_kbps: u32,
    color_space: MxfColorSpace,
    input_bit_depth: u8,
) -> R<MxfVideoTrackSpec> {
    let fps_int = edit_rate.rounded_timecode_base().max(1) as u32;
    let (eff_w, eff_h) = if video_codec == MxfVideoCodec::Dv {
        let (_, dw, dh) = dv::dv_standard_geometry(
            edit_rate.num.max(1) as u32,
            edit_rate.den.max(1) as u32,
            height,
        );
        (dw, dh)
    } else {
        (width, height)
    };
    let mut vspec = MxfVideoTrackSpec::new(video_codec, eff_w, eff_h, edit_rate);
    vspec.color_space = color_space;
    match video_codec {
        MxfVideoCodec::H264 | MxfVideoCodec::AvcIntra => {
            let mut hcfg = H264EncoderConfig::new(
                eff_w as usize,
                eff_h as usize,
                fps_int,
                bitrate_kbps.max(250),
            );
            if video_codec == MxfVideoCodec::AvcIntra {
                hcfg.keyframe_interval = 1;
            }
            let enc = RealH264Encoder::with_config(hcfg);
            vspec.codec_private = enc.avcc_record();
        }
        MxfVideoCodec::Ffv1 => {
            let enc = Ffv1Encoder::new(eff_w as usize, eff_h as usize);
            vspec.codec_private = enc.codec_private;
        }
        MxfVideoCodec::Hevc => {
            let depth = if input_bit_depth > 8 { 10 } else { 8 };
            vspec.component_depth = u32::from(depth);
            let (p, t, m) = mxf_color_to_itu_codes(color_space);
            vspec.codec_private = hevc::build_hevc_hvcc(
                eff_w as usize,
                eff_h as usize,
                depth,
                edit_rate.num.max(1) as u32,
                edit_rate.den.max(1) as u32,
                p,
                t,
                m,
            )?;
        }
        _ => {}
    }
    Ok(vspec)
}

/// Encode a bounded batch of native-precision frames in parallel across CPU
/// cores (per R4/R16), returning `(payload, is_keyframe)` in deterministic order.
#[allow(clippy::too_many_arguments)]
pub fn encode_native_frame_batch_parallel(
    frames: &[MxfNativeVideoFrame],
    start_edit_unit: usize,
    video_codec: MxfVideoCodec,
    edit_rate: Rational,
    bitrate_kbps: u32,
    color_space: MxfColorSpace,
    avcc_record: &[u8],
    workers: usize,
) -> R<Vec<(Vec<u8>, bool)>> {
    encode_native_frame_batch_parallel_with_policy(
        frames,
        start_edit_unit,
        video_codec,
        edit_rate,
        bitrate_kbps,
        color_space,
        avcc_record,
        workers,
        resource_mode_to_memory_policy(crate::memory_budget::shared_config().mode),
    )
}

fn resource_mode_to_memory_policy(mode: crate::memory_budget::ResourceMode) -> MemoryPolicy {
    match mode {
        crate::memory_budget::ResourceMode::Standard => MemoryPolicy::Standard,
        crate::memory_budget::ResourceMode::Performance => MemoryPolicy::Performance,
        crate::memory_budget::ResourceMode::Yolo => MemoryPolicy::Yolo,
    }
}

/// Encode a bounded batch of native-precision frames in parallel across CPU
/// cores using the active runtime `MemoryPolicy`.
#[allow(clippy::too_many_arguments)]
pub fn encode_native_frame_batch_parallel_with_policy(
    frames: &[MxfNativeVideoFrame],
    start_edit_unit: usize,
    video_codec: MxfVideoCodec,
    edit_rate: Rational,
    bitrate_kbps: u32,
    color_space: MxfColorSpace,
    avcc_record: &[u8],
    workers: usize,
    memory_policy: MemoryPolicy,
) -> R<Vec<(Vec<u8>, bool)>> {
    if frames.is_empty() {
        return Ok(Vec::new());
    }
    let eff_workers = workers.max(1).min(frames.len());
    let fps_num = edit_rate.num.max(1) as u32;
    let fps_den = edit_rate.den.max(1) as u32;
    let fps_int = edit_rate.rounded_timecode_base().max(1) as u32;
    let (primaries, transfer, matrix) = mxf_color_to_itu_codes(color_space);

    // Inter-frame H.264 encodes independent GOPs of `gop_size` frames in parallel
    // across CPU cores so multi-GOP streams parallelize cleanly without
    // fragmenting short clips into artificial 1-3 frame GOPs.
    if video_codec == MxfVideoCodec::H264 {
        let w = frames[0].width();
        let h = frames[0].height();
        let frame_us = if edit_rate.num > 0 && edit_rate.den > 0 {
            (u64::from(fps_den) * 1_000_000) / u64::from(fps_num)
        } else {
            40_000
        };
        let gop_size = fps_int.max(12) as usize;
        let chunk_size = frames.len().div_ceil(eff_workers).max(gop_size);
        let topo = ComputeTopology::discover(memory_policy, false);
        let mut results: Vec<R<Vec<(Vec<u8>, bool)>>> = vec![Ok(Vec::new()); frames.chunks(chunk_size).len()];
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (c_idx, chunk) in frames.chunks(chunk_size).enumerate() {
                let base_eu = start_edit_unit + c_idx * chunk_size;
                let topo_ref = &topo;
                handles.push(scope.spawn(move || -> R<Vec<(Vec<u8>, bool)>> {
                    let hcfg = H264EncoderConfig::new(w, h, fps_int, bitrate_kbps.max(250));
                    let mut enc = RealH264Encoder::with_config(hcfg);
                    let rec = if avcc_record.is_empty() {
                        enc.avcc_record()
                    } else {
                        avcc_record.to_vec()
                    };
                    let mut out = Vec::with_capacity(chunk.len());
                    for (local_i, frame) in chunk.iter().enumerate() {
                        let eu = base_eu + local_i;
                        let force_idr = local_i == 0;
                        let (y, u, v) = frame.to_yuv420p8();
                        let (cf, _) = enc.try_encode_yuv420p(
                            topo_ref,
                            &y,
                            &u,
                            &v,
                            (eu as u64).saturating_mul(frame_us),
                            force_idr,
                        )?;
                        let annexb = avcc_to_annexb_clean(&cf.avcc_sample, Some(&rec), cf.keyframe);
                        out.push((annexb, cf.keyframe));
                    }
                    Ok(out)
                }));
            }
            for (slot, h) in results.iter_mut().zip(handles) {
                *slot = match h.join() {
                    Ok(res) => res,
                    Err(_) => Err("H.264 worker thread panicked".to_owned()),
                };
            }
        });
        let mut flat = Vec::with_capacity(frames.len());
        for part in results {
            flat.extend(part?);
        }
        return Ok(flat);
    }

    // All-intra codecs (AVC-Intra, ProRes, MPEG-2, HEVC, DV, FFV1, Uncompressed):
    // every frame is 100% independent — encode in parallel across CPU cores!
    let encode_one = |idx: usize, frame: &MxfNativeVideoFrame| -> R<(Vec<u8>, bool)> {
        let w = frame.width();
        let h = frame.height();
        let eu = start_edit_unit + idx;
        match video_codec {
            MxfVideoCodec::AvcIntra => {
                let mut hcfg = H264EncoderConfig::new(w, h, fps_int, bitrate_kbps.max(250));
                hcfg.keyframe_interval = 1;
                let mut enc = RealH264Encoder::with_config(hcfg);
                let rec = if avcc_record.is_empty() {
                    enc.avcc_record()
                } else {
                    avcc_record.to_vec()
                };
                let topo = ComputeTopology::discover(memory_policy, false);
                let (y, u, v) = frame.to_yuv420p8();
                let frame_us = (u64::from(fps_den) * 1_000_000) / u64::from(fps_num.max(1));
                let (cf, _) = enc.try_encode_yuv420p(
                    &topo,
                    &y,
                    &u,
                    &v,
                    (eu as u64).saturating_mul(frame_us),
                    true,
                )?;
                let annexb = avcc_to_annexb_clean(&cf.avcc_sample, Some(&rec), true);
                Ok((annexb, true))
            }
            MxfVideoCodec::ProResProxy
            | MxfVideoCodec::ProResLt
            | MxfVideoCodec::ProRes422
            | MxfVideoCodec::ProRes422Hq => {
                let profile = video_codec.prores_profile().unwrap_or(ProResProfile::Standard);
                let enc = ProResEncoder::new(w, h, profile)
                    .with_fps(edit_rate.to_u32_pair())
                    .with_color(mxf_color_to_prores(color_space));
                let data = match frame {
                    MxfNativeVideoFrame::Yuv422p10 { y10, u10, v10, .. } => {
                        enc.encode_yuv422p10(y10, u10, v10)?
                    }
                    MxfNativeVideoFrame::Yuv422p8 { .. } | MxfNativeVideoFrame::Yuv420p10 { .. } => {
                        let (y10, cb10, cr10) = frame.to_yuv422p10();
                        enc.encode_yuv422p10(&y10, &cb10, &cr10)?
                    }
                    MxfNativeVideoFrame::Yuv420p8 { y, u, v, .. } => {
                        enc.encode_yuv420p_checked(y, u, v)?
                    }
                };
                Ok((data, true))
            }
            MxfVideoCodec::Ffv1 => {
                let mut enc = Ffv1Encoder::new(w, h);
                let (y, u, v) = frame.to_yuv420p8();
                Ok((enc.encode_yuv420p(&y, &u, &v), true))
            }
            MxfVideoCodec::UncompressedYuv422 => {
                let (y, u, v) = frame.to_yuv422p8();
                let data = encode_uncompressed_uyvy_422(&y, &u, &v, w, h)?;
                Ok((data, true))
            }
            MxfVideoCodec::Mpeg2 => {
                let (y, u, v) = frame.to_yuv420p8();
                let es = mpeg2::encode_mpeg2_intra_frame(
                    &y,
                    &u,
                    &v,
                    w,
                    h,
                    fps_num,
                    fps_den,
                    bitrate_kbps,
                    eu as u32,
                )?;
                Ok((es, true))
            }
            MxfVideoCodec::Hevc => {
                let data = if frame.bit_depth() > 8 {
                    let (y10, u10, v10) = frame.to_yuv420p10();
                    hevc::encode_annexb_idr_yuv420p10(
                        &y10, &u10, &v10, w, h, fps_num, fps_den, primaries, transfer, matrix,
                    )?
                } else {
                    let (y, u, v) = frame.to_yuv420p8();
                    hevc::encode_annexb_idr_yuv420p(
                        &y, &u, &v, w, h, fps_num, fps_den, primaries, transfer, matrix,
                    )?
                };
                Ok((data, true))
            }
            MxfVideoCodec::Dv => {
                let (y, u, v) = frame.to_yuv420p8();
                let (dif, _, _) = dv::encode_dv_frame_yuv420p(&y, &u, &v, w, h, fps_num, fps_den)?;
                Ok((dif, true))
            }
            MxfVideoCodec::H264 => unreachable!(),
        }
    };

    if eff_workers <= 1 {
        return frames
            .iter()
            .enumerate()
            .map(|(i, f)| encode_one(i, f))
            .collect();
    }

    let mut out: Vec<R<(Vec<u8>, bool)>> = (0..frames.len()).map(|_| Ok((Vec::new(), true))).collect();
    let chunk_size = frames.len().div_ceil(eff_workers);
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for (c_idx, out_chunk) in out.chunks_mut(chunk_size).enumerate() {
            let base = c_idx * chunk_size;
            let in_chunk = &frames[base..base + out_chunk.len()];
            let encode_ref = &encode_one;
            handles.push(scope.spawn(move || {
                for (local_i, (dst, frame)) in out_chunk.iter_mut().zip(in_chunk.iter()).enumerate() {
                    *dst = encode_ref(base + local_i, frame);
                }
            }));
        }
        for h in handles {
            let _ = h.join();
        }
    });
    out.into_iter().collect()
}

/// Prepare one MXF audio track spec and per-edit-unit encoded packets from
/// high-precision PCM samples (preserving 16/24/32-bit/f32 precision and
/// supporting PCM 16/24/32 LE/BE, AC-3, AAC, MP2, and FLAC).
pub fn prepare_mxf_audio_track_packets(
    inp: &MxfHighPrecisionAudioTrack<'_>,
    total_edit_units: usize,
    edit_rate: Rational,
) -> R<(MxfAudioTrackSpec, Vec<Vec<u8>>)> {
    let mut spec = MxfAudioTrackSpec::new(
        inp.track_name.clone(),
        inp.codec,
        inp.sample_rate,
        inp.channels,
    );
    let ch = inp.channels.max(1) as usize;
    let mut track_pkts = vec![Vec::new(); total_edit_units.max(1)];

    if inp.codec.is_pcm() {
        let mut cursor_frames = 0usize;
        let avail_frames = inp.samples.len() / ch;
        for (eu, slot) in track_pkts.iter_mut().enumerate() {
            let need = audio_samples_for_edit_unit(inp.sample_rate, edit_rate, eu as u64);
            let mut slice_buf = vec![0i32; need * ch];
            if cursor_frames < avail_frames {
                let take = need.min(avail_frames - cursor_frames);
                let chunk = inp
                    .samples
                    .to_full_i32_range(cursor_frames * ch, (cursor_frames + take) * ch);
                slice_buf[..chunk.len()].copy_from_slice(&chunk);
            }
            cursor_frames += need;
            *slot = encode_pcm_samples_full_i32(inp.codec, &slice_buf)?;
        }
    } else if inp.codec == MxfAudioCodec::Ac3 {
        let pcm_f32 = inp.samples.to_f32_all();
        let ac3_stream = ac3::encode_pcm(&pcm_f32, ch, inp.sample_rate, 192)?;
        let split = ac3::split_syncframes(&ac3_stream);
        let total_ac3 = split.frames.len();
        for (i, af) in split.frames.into_iter().enumerate() {
            let eu = ((i * track_pkts.len()) / total_ac3.max(1)).min(track_pkts.len() - 1);
            track_pkts[eu].extend_from_slice(&af);
        }
    } else if inp.codec == MxfAudioCodec::Aac {
        let aac_enc = AacEncoder::new(inp.sample_rate, inp.channels as u16, 192);
        spec.codec_private = aac_enc.audio_specific_config().to_vec();
        let mut padded = inp.samples.to_i16_all();
        let frame_samples = 1024 * ch;
        if padded.len() % frame_samples != 0 {
            padded.resize(padded.len().div_ceil(frame_samples) * frame_samples, 0);
        }
        let aac_frames: Vec<Vec<u8>> = aac_enc
            .encode_pcm(&padded, 0)
            .into_iter()
            .map(|f| f.data)
            .collect();
        let total_aac = aac_frames.len();
        for (i, af) in aac_frames.into_iter().enumerate() {
            let eu = ((i * track_pkts.len()) / total_aac.max(1)).min(track_pkts.len() - 1);
            track_pkts[eu].extend_from_slice(&af);
        }
    } else if inp.codec == MxfAudioCodec::Mp2 {
        let pcm_f32 = inp.samples.to_f32_all();
        let mp2_br = if ch == 1 { 128 } else { 256 };
        let mp2_stream = mp2::encode_pcm(&pcm_f32, ch, inp.sample_rate, mp2_br)?;
        let split = mp2::split_syncframes(&mp2_stream);
        let total_mp2 = split.frames.len();
        for (i, af) in split.frames.into_iter().enumerate() {
            let eu = ((i * track_pkts.len()) / total_mp2.max(1)).min(track_pkts.len() - 1);
            track_pkts[eu].extend_from_slice(&af);
        }
    } else if inp.codec == MxfAudioCodec::Flac {
        let pcm_f32 = inp.samples.to_f32_all();
        let pcm_track = crate::audio_codecs::PcmTrack::new(inp.sample_rate, ch, pcm_f32);
        let flac_bytes = crate::audio_codecs::flac::encode_flac(&pcm_track)?;
        if let Some(first) = track_pkts.first_mut() {
            *first = flac_bytes;
        }
    }
    Ok((spec, track_pkts))
}

/// Incremental PCM audio chunk source producing interleaved full-scale signed
/// 32-bit PCM samples (`i32::MIN..=i32::MAX`) on demand so MXF wrapping and
/// transcoding never buffer entire audio tracks in memory.
pub trait MxfPcmChunkSource {
    /// Pull up to `max_frames` interleaved audio frames (`frames * channels` samples).
    /// Returning an empty `Vec` signals end-of-stream.
    fn pull_interleaved_i32(&mut self, max_frames: usize) -> R<Vec<i32>>;
}

/// Runtime options governing MXF batching and parallelism from R16 memory-budget
/// settings and explicit user CLI/RPC/UI overrides.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MxfEncodeOptions {
    /// Explicit R16 resource mode override (`None` = use active process `memory_budget` mode).
    pub resource_mode: Option<crate::memory_budget::ResourceMode>,
    /// Explicit batch size in frames (`None` or `Some(0)` = automatic from active memory budget).
    pub batch_frames: Option<usize>,
    /// Explicit worker thread count (`None` or `Some(0)` = automatic all usable CPU cores).
    pub workers: Option<usize>,
}

/// Resolved runtime batching and worker plan derived from the active R16
/// [`crate::memory_budget::BudgetPolicy`] and optional user overrides.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MxfBatchPlan {
    pub mode: crate::memory_budget::ResourceMode,
    pub workers: usize,
    pub batch_frames: usize,
    pub batch_memory_budget_bytes: u64,
    pub uncapped_yolo: bool,
}

/// Resolve the active system-memory R16 budget policy for MXF encoding.
pub fn resolve_mxf_budget_policy(
    mode_override: Option<crate::memory_budget::ResourceMode>,
) -> crate::memory_budget::BudgetPolicy {
    match mode_override {
        Some(mode) => crate::memory_budget::system_policy_for(mode),
        None => crate::memory_budget::shared_system_policy(),
    }
}

/// Compute the MXF frame batch plan from the active R16 [`crate::memory_budget::BudgetPolicy`],
/// frame geometry, optional known frame count, and optional runtime overrides.
///
/// - **Standard**: scales proportionally with the 50% Standard ceiling (or user-configured
///   `Ceiling::Bytes`) so streaming stays well within the Standard resident memory budget.
/// - **Performance**: raises the batch memory budget toward the usable Performance ceiling
///   while preserving the OS/driver reservation.
/// - **YOLO**: lifts all software memory and frame-count caps (`UNBOUNDED_CEILING`) and
///   sizes batches to use available host RAM and all CPU cores without artificial throttling.
pub fn compute_mxf_batch_plan(
    policy: &crate::memory_budget::BudgetPolicy,
    width: u32,
    height: u32,
    input_bit_depth: u8,
    total_frames: Option<usize>,
    requested_batch_frames: Option<usize>,
    requested_workers: Option<usize>,
) -> MxfBatchPlan {
    use crate::memory_budget::{Ceiling, ResourceMode, UNBOUNDED_CEILING};

    let workers = requested_workers
        .filter(|&w| w > 0)
        .unwrap_or_else(crate::memory_budget::host_cpu_cores)
        .max(1);
    let bytes_per_frame = u64::from(width.max(1))
        .saturating_mul(u64::from(height.max(1)))
        .saturating_mul(if input_bit_depth > 8 { 4 } else { 2 })
        .max(1);

    let explicit_batch = requested_batch_frames.filter(|&n| n > 0);
    let ceiling = policy.system_ceiling();

    match policy.mode {
        ResourceMode::Yolo => {
            let usable_ram = if policy.capacity.system_available > 0 {
                policy.capacity.system_available
            } else {
                policy.capacity.system_total
            };
            let auto_frames = if let Some(req) = explicit_batch {
                req
            } else if usable_ram > 0 {
                let ram_frames = (usable_ram / bytes_per_frame).max(workers as u64);
                let capped_by_total = match total_frames {
                    Some(t) if t > 0 => ram_frames.min(t as u64),
                    _ => ram_frames,
                };
                (capped_by_total.min(usize::MAX as u64) as usize).max(1)
            } else {
                total_frames
                    .filter(|&t| t > 0)
                    .unwrap_or(usize::MAX)
                    .max(1)
            };
            MxfBatchPlan {
                mode: ResourceMode::Yolo,
                workers,
                batch_frames: auto_frames,
                batch_memory_budget_bytes: UNBOUNDED_CEILING,
                uncapped_yolo: true,
            }
        }
        ResourceMode::Standard | ResourceMode::Performance => {
            let is_perf = policy.mode == ResourceMode::Performance;
            let budget = if ceiling == UNBOUNDED_CEILING {
                if is_perf {
                    512u64 << 20
                } else {
                    64u64 << 20
                }
            } else {
                let share_div = match (is_perf, policy.ceiling) {
                    (false, Ceiling::Bytes(_)) => 4u64,
                    (false, _) => 32u64,
                    (true, Ceiling::Bytes(_)) => 2u64,
                    (true, _) => 4u64,
                };
                (ceiling / share_div).max(bytes_per_frame).min(ceiling)
            };

            let max_by_ceiling = if ceiling == UNBOUNDED_CEILING {
                usize::MAX
            } else {
                ((ceiling / bytes_per_frame).max(1).min(usize::MAX as u64)) as usize
            };

            let frames = if let Some(req) = explicit_batch {
                req.min(max_by_ceiling).max(1)
            } else {
                let from_budget = ((budget / bytes_per_frame).max(1).min(usize::MAX as u64)) as usize;
                match total_frames {
                    Some(t) if t > 0 => from_budget.min(t).max(1),
                    _ => from_budget.max(1),
                }
            };

            MxfBatchPlan {
                mode: policy.mode,
                workers,
                batch_frames: frames,
                batch_memory_budget_bytes: budget,
                uncapped_yolo: false,
            }
        }
    }
}

/// Streaming per-edit-unit PCM/compressed audio track feeder so production MXF
/// transcoding never retains all encoded audio packets or full decoded audio
/// tracks in memory at once.
pub enum MxfStreamingAudioTrack {
    Pcm {
        codec: MxfAudioCodec,
        sample_rate: u32,
        channels: usize,
        samples_full_i32: Vec<i32>,
        cursor_frames: usize,
    },
    StreamingPcm {
        codec: MxfAudioCodec,
        sample_rate: u32,
        channels: usize,
        source: Box<dyn MxfPcmChunkSource>,
        pending: VecDeque<i32>,
        eof: bool,
    },
    StreamingAc3 {
        sample_rate: u32,
        channels: usize,
        source: Box<dyn MxfPcmChunkSource>,
        encoder: Box<ac3::Ac3StreamEncoder>,
        pending: VecDeque<i32>,
        eof: bool,
        flushed: bool,
    },
    StreamingMp2 {
        sample_rate: u32,
        channels: usize,
        source: Box<dyn MxfPcmChunkSource>,
        encoder: Box<mp2::Mp2Encoder>,
        pending: VecDeque<f32>,
        eof: bool,
        flushed: bool,
    },
    StreamingAac {
        sample_rate: u32,
        channels: usize,
        source: Box<dyn MxfPcmChunkSource>,
        encoder: Box<AacEncoder>,
        pending: VecDeque<i16>,
        eof: bool,
        flushed: bool,
    },
    PreEncoded {
        packets: Vec<Vec<u8>>,
    },
}

impl MxfStreamingAudioTrack {
    pub fn from_high_precision(
        inp: MxfHighPrecisionAudioTrack<'_>,
        total_edit_units: usize,
        edit_rate: Rational,
    ) -> R<(MxfAudioTrackSpec, Self)> {
        if inp.codec.is_pcm() {
            let spec = MxfAudioTrackSpec::new(
                inp.track_name,
                inp.codec,
                inp.sample_rate,
                inp.channels,
            );
            let samples_full_i32 = inp.samples.to_full_i32_range(0, inp.samples.len());
            Ok((
                spec,
                Self::Pcm {
                    codec: inp.codec,
                    sample_rate: inp.sample_rate,
                    channels: inp.channels.max(1) as usize,
                    samples_full_i32,
                    cursor_frames: 0,
                },
            ))
        } else {
            let (spec, packets) = prepare_mxf_audio_track_packets(&inp, total_edit_units, edit_rate)?;
            Ok((spec, Self::PreEncoded { packets }))
        }
    }

    /// Construct a truly streaming MXF audio track backed by an incremental
    /// [`MxfPcmChunkSource`] without buffering the entire track in RAM.
    pub fn from_stream_source(
        track_name: String,
        codec: MxfAudioCodec,
        sample_rate: u32,
        channels: u32,
        mut source: Box<dyn MxfPcmChunkSource>,
    ) -> R<(MxfAudioTrackSpec, Self)> {
        let ch = channels.max(1) as usize;
        let mut spec = MxfAudioTrackSpec::new(track_name, codec, sample_rate, channels.max(1));
        if codec.is_pcm() {
            return Ok((
                spec,
                Self::StreamingPcm {
                    codec,
                    sample_rate,
                    channels: ch,
                    source,
                    pending: VecDeque::new(),
                    eof: false,
                },
            ));
        }
        match codec {
            MxfAudioCodec::Ac3 => {
                let encoder = Box::new(ac3::Ac3StreamEncoder::new(sample_rate, ch, 192)?);
                Ok((
                    spec,
                    Self::StreamingAc3 {
                        sample_rate,
                        channels: ch,
                        source,
                        encoder,
                        pending: VecDeque::new(),
                        eof: false,
                        flushed: false,
                    },
                ))
            }
            MxfAudioCodec::Mp2 => {
                let mp2_br = if ch == 1 { 128 } else { 256 };
                let encoder = Box::new(mp2::Mp2Encoder::new(sample_rate, ch, mp2_br)?);
                Ok((
                    spec,
                    Self::StreamingMp2 {
                        sample_rate,
                        channels: ch,
                        source,
                        encoder,
                        pending: VecDeque::new(),
                        eof: false,
                        flushed: false,
                    },
                ))
            }
            MxfAudioCodec::Aac => {
                let encoder = Box::new(AacEncoder::new(sample_rate, ch as u16, 192));
                spec.codec_private = encoder.audio_specific_config().to_vec();
                Ok((
                    spec,
                    Self::StreamingAac {
                        sample_rate,
                        channels: ch,
                        source,
                        encoder,
                        pending: VecDeque::new(),
                        eof: false,
                        flushed: false,
                    },
                ))
            }
            MxfAudioCodec::Flac => {
                // FLAC inside MXF is stored as a complete FLAC stream element in EU 0.
                let mut pcm_f32 = Vec::new();
                loop {
                    let chunk = source.pull_interleaved_i32(4096)?;
                    if chunk.is_empty() {
                        break;
                    }
                    pcm_f32.extend(chunk.into_iter().map(|s| (f64::from(s) / 2_147_483_648.0) as f32));
                }
                let pcm_track = crate::audio_codecs::PcmTrack::new(sample_rate, ch, pcm_f32);
                let flac_bytes = crate::audio_codecs::flac::encode_flac(&pcm_track)?;
                Ok((
                    spec,
                    Self::PreEncoded {
                        packets: vec![flac_bytes],
                    },
                ))
            }
            _ => unreachable!(),
        }
    }

    pub fn next_edit_unit_bytes(&mut self, edit_unit: u64, edit_rate: Rational) -> R<Vec<u8>> {
        match self {
            Self::Pcm {
                codec,
                sample_rate,
                channels,
                samples_full_i32,
                cursor_frames,
            } => {
                let ch = *channels;
                let need = audio_samples_for_edit_unit(*sample_rate, edit_rate, edit_unit);
                let mut slice_buf = vec![0i32; need * ch];
                let avail_frames = samples_full_i32.len() / ch;
                if *cursor_frames < avail_frames {
                    let take = need.min(avail_frames - *cursor_frames);
                    slice_buf[..take * ch].copy_from_slice(
                        &samples_full_i32[*cursor_frames * ch..(*cursor_frames + take) * ch],
                    );
                }
                *cursor_frames += need;
                encode_pcm_samples_full_i32(*codec, &slice_buf)
            }
            Self::StreamingPcm {
                codec,
                sample_rate,
                channels,
                source,
                pending,
                eof,
            } => {
                let ch = *channels;
                let need_frames = audio_samples_for_edit_unit(*sample_rate, edit_rate, edit_unit);
                let need_samples = need_frames * ch;
                while pending.len() < need_samples && !*eof {
                    let missing_frames = (need_samples - pending.len()).div_ceil(ch);
                    let chunk = source.pull_interleaved_i32(missing_frames)?;
                    if chunk.is_empty() {
                        *eof = true;
                    } else {
                        pending.extend(chunk);
                    }
                }
                let mut slice_buf = vec![0i32; need_samples];
                let take = need_samples.min(pending.len());
                for slot in slice_buf.iter_mut().take(take) {
                    *slot = pending.pop_front().unwrap_or(0);
                }
                encode_pcm_samples_full_i32(*codec, &slice_buf)
            }
            Self::StreamingAc3 {
                sample_rate,
                channels,
                source,
                encoder,
                pending,
                eof,
                ..
            } => {
                let ch = *channels;
                let need_frames = audio_samples_for_edit_unit(*sample_rate, edit_rate, edit_unit);
                let need_samples = need_frames * ch;
                while pending.len() < need_samples && !*eof {
                    let missing_frames = (need_samples - pending.len()).div_ceil(ch);
                    let chunk = source.pull_interleaved_i32(missing_frames)?;
                    if chunk.is_empty() {
                        *eof = true;
                    } else {
                        pending.extend(chunk);
                    }
                }
                let take = need_samples.min(pending.len());
                let mut f32_buf = Vec::with_capacity(take);
                for _ in 0..take {
                    let s = pending.pop_front().unwrap_or(0);
                    f32_buf.push((f64::from(s) / 2_147_483_648.0) as f32);
                }
                let mut out = Vec::new();
                if !f32_buf.is_empty() {
                    let enc_sr = encoder.sample_rate();
                    let to_push = if enc_sr != *sample_rate {
                        crate::audio_codecs::resample_f32(&f32_buf, ch, *sample_rate, enc_sr)
                    } else {
                        f32_buf
                    };
                    for (frame, _) in encoder.push_f32(&to_push)? {
                        out.extend_from_slice(&frame);
                    }
                }
                Ok(out)
            }
            Self::StreamingMp2 {
                sample_rate,
                channels,
                source,
                encoder,
                pending,
                eof,
                ..
            } => {
                let ch = *channels;
                let need_frames = audio_samples_for_edit_unit(*sample_rate, edit_rate, edit_unit);
                let need_samples = need_frames * ch;
                while pending.len() < need_samples && !*eof {
                    let missing_frames = (need_samples - pending.len()).div_ceil(ch);
                    let chunk = source.pull_interleaved_i32(missing_frames)?;
                    if chunk.is_empty() {
                        *eof = true;
                    } else {
                        pending.extend(
                            chunk
                                .into_iter()
                                .map(|s| (f64::from(s) / 2_147_483_648.0) as f32),
                        );
                    }
                }
                let frame_samples = 1152 * ch;
                let mut out = Vec::new();
                let mut consumed = 0usize;
                while pending.len() >= frame_samples && consumed < need_samples {
                    let block: Vec<f32> = pending.drain(..frame_samples).collect();
                    out.extend_from_slice(&encoder.encode_frame(&block));
                    consumed += frame_samples;
                }
                Ok(out)
            }
            Self::StreamingAac {
                sample_rate,
                channels,
                source,
                encoder,
                pending,
                eof,
                ..
            } => {
                let ch = *channels;
                let need_frames = audio_samples_for_edit_unit(*sample_rate, edit_rate, edit_unit);
                let need_samples = need_frames * ch;
                while pending.len() < need_samples && !*eof {
                    let missing_frames = (need_samples - pending.len()).div_ceil(ch);
                    let chunk = source.pull_interleaved_i32(missing_frames)?;
                    if chunk.is_empty() {
                        *eof = true;
                    } else {
                        pending.extend(chunk.into_iter().map(|s| (s >> 16) as i16));
                    }
                }
                let frame_samples = 1024 * ch;
                let mut out = Vec::new();
                let mut consumed = 0usize;
                while pending.len() >= frame_samples && consumed < need_samples {
                    let block: Vec<i16> = pending.drain(..frame_samples).collect();
                    for af in encoder.encode_pcm(&block, 0) {
                        out.extend_from_slice(&af.data);
                    }
                    consumed += frame_samples;
                }
                Ok(out)
            }
            Self::PreEncoded { packets } => Ok(packets
                .get_mut(edit_unit as usize)
                .map(std::mem::take)
                .unwrap_or_default()),
        }
    }

    /// Flush any remaining buffered samples in compressed streaming audio tracks
    /// on the final edit unit so trailing audio is never dropped.
    pub fn flush_remaining_bytes(&mut self) -> R<Vec<u8>> {
        match self {
            Self::StreamingAc3 {
                sample_rate,
                channels,
                source,
                encoder,
                pending,
                eof,
                flushed,
            } => {
                if *flushed {
                    return Ok(Vec::new());
                }
                *flushed = true;
                let ch = *channels;
                let mut out = Vec::new();
                while !*eof {
                    let chunk = source.pull_interleaved_i32(1536)?;
                    if chunk.is_empty() {
                        *eof = true;
                    } else {
                        pending.extend(chunk);
                    }
                    if pending.len() >= 1536 * ch {
                        let f32_buf: Vec<f32> = pending
                            .drain(..)
                            .map(|s| (f64::from(s) / 2_147_483_648.0) as f32)
                            .collect();
                        let enc_sr = encoder.sample_rate();
                        let to_push = if enc_sr != *sample_rate {
                            crate::audio_codecs::resample_f32(&f32_buf, ch, *sample_rate, enc_sr)
                        } else {
                            f32_buf
                        };
                        for (frame, _) in encoder.push_f32(&to_push)? {
                            out.extend_from_slice(&frame);
                        }
                    }
                }
                if !pending.is_empty() {
                    let f32_buf: Vec<f32> = pending
                        .drain(..)
                        .map(|s| (f64::from(s) / 2_147_483_648.0) as f32)
                        .collect();
                    let enc_sr = encoder.sample_rate();
                    let to_push = if enc_sr != *sample_rate {
                        crate::audio_codecs::resample_f32(&f32_buf, ch, *sample_rate, enc_sr)
                    } else {
                        f32_buf
                    };
                    for (frame, _) in encoder.push_f32(&to_push)? {
                        out.extend_from_slice(&frame);
                    }
                }
                for (frame, _) in encoder.flush()? {
                    out.extend_from_slice(&frame);
                }
                Ok(out)
            }
            Self::StreamingMp2 {
                channels,
                encoder,
                pending,
                flushed,
                ..
            } => {
                if *flushed {
                    return Ok(Vec::new());
                }
                *flushed = true;
                let frame_samples = 1152 * *channels;
                let mut out = Vec::new();
                while pending.len() >= frame_samples {
                    let block: Vec<f32> = pending.drain(..frame_samples).collect();
                    out.extend_from_slice(&encoder.encode_frame(&block));
                }
                if !pending.is_empty() {
                    let mut block: Vec<f32> = pending.drain(..).collect();
                    block.resize(frame_samples, 0.0);
                    out.extend_from_slice(&encoder.encode_frame(&block));
                }
                Ok(out)
            }
            Self::StreamingAac {
                channels,
                encoder,
                pending,
                flushed,
                ..
            } => {
                if *flushed {
                    return Ok(Vec::new());
                }
                *flushed = true;
                let frame_samples = 1024 * *channels;
                let mut out = Vec::new();
                while pending.len() >= frame_samples {
                    let block: Vec<i16> = pending.drain(..frame_samples).collect();
                    for af in encoder.encode_pcm(&block, 0) {
                        out.extend_from_slice(&af.data);
                    }
                }
                if !pending.is_empty() {
                    let mut block: Vec<i16> = pending.drain(..).collect();
                    block.resize(frame_samples, 0);
                    for af in encoder.encode_pcm(&block, 0) {
                        out.extend_from_slice(&af.data);
                    }
                }
                Ok(out)
            }
            _ => Ok(Vec::new()),
        }
    }
}

/// High-Level In-House Codec Muxing Helper
/// Input frame for high-level MXF OP1a encoding with in-house codecs.
pub struct MxfYuv420pFrame<'a> {
    pub y: &'a [u8],
    pub u: &'a [u8],
    pub v: &'a [u8],
}

/// Input PCM audio track for high-level MXF OP1a encoding.
pub struct MxfPcmTrackInput<'a> {
    pub track_name: String,
    pub codec: MxfAudioCodec,
    pub sample_rate: u32,
    pub channels: u32,
    /// Interleaved 16-bit PCM samples (`total_frames * channels`).
    pub pcm_i16: &'a [i16],
}

/// Encode planar YUV420p frames and 0..N PCM audio tracks directly into a
/// compliant MXF OP1a file using Disc Library's in-house Rust codecs,
/// streaming bounded batches across CPU cores without retaining all encoded
/// video frames in memory.
#[allow(clippy::too_many_arguments)]
pub fn encode_yuv420p_to_mxf(
    output: &Path,
    width: u32,
    height: u32,
    edit_rate: Rational,
    video_codec: MxfVideoCodec,
    bitrate_kbps: u32,
    color_space: MxfColorSpace,
    start_timecode: SmpteTimecode,
    kag_size: u32,
    index_mode: IndexMode,
    body_partition_interval_frames: u32,
    include_system_item: bool,
    write_rip: bool,
    title: &str,
    frames: &[MxfYuv420pFrame<'_>],
    audio_inputs: &[MxfPcmTrackInput<'_>],
) -> R<MxfWriteSummary> {
    if frames.is_empty() {
        return Err("At least one video frame is required to encode MXF OP1a".into());
    }
    let hp_audio: Vec<MxfHighPrecisionAudioTrack<'_>> = audio_inputs
        .iter()
        .map(|inp| MxfHighPrecisionAudioTrack {
            track_name: inp.track_name.clone(),
            codec: inp.codec,
            sample_rate: inp.sample_rate,
            channels: inp.channels,
            samples: MxfAudioSamples::I16(inp.pcm_i16),
        })
        .collect();
    encode_native_frames_to_mxf(
        output,
        width,
        height,
        edit_rate,
        video_codec,
        bitrate_kbps,
        color_space,
        start_timecode,
        kag_size,
        index_mode,
        body_partition_interval_frames,
        include_system_item,
        write_rip,
        title,
        frames.len(),
        8,
        |start, count| {
            Ok((start..start + count)
                .map(|i| MxfNativeVideoFrame::Yuv420p8 {
                    width: width as usize,
                    height: height as usize,
                    y: frames[i].y.to_vec(),
                    u: frames[i].u.to_vec(),
                    v: frames[i].v.to_vec(),
                })
                .collect())
        },
        hp_audio,
    )
}

/// Streaming, multicore MXF OP1a encoder consuming runtime-budget-sized batches
/// of native video frames (8-bit/10-bit, 4:2:0/4:2:2) and high-precision audio tracks.
#[allow(clippy::too_many_arguments)]
pub fn encode_native_frames_to_mxf<F>(
    output: &Path,
    width: u32,
    height: u32,
    edit_rate: Rational,
    video_codec: MxfVideoCodec,
    bitrate_kbps: u32,
    color_space: MxfColorSpace,
    start_timecode: SmpteTimecode,
    kag_size: u32,
    index_mode: IndexMode,
    body_partition_interval_frames: u32,
    include_system_item: bool,
    write_rip: bool,
    title: &str,
    total_frames: usize,
    input_bit_depth: u8,
    fetch_batch: F,
    audio_inputs: Vec<MxfHighPrecisionAudioTrack<'_>>,
) -> R<MxfWriteSummary>
where
    F: FnMut(usize, usize) -> R<Vec<MxfNativeVideoFrame>>,
{
    if total_frames == 0 {
        return Err("At least one video frame is required to encode MXF OP1a".into());
    }
    let mut audio_streams = Vec::with_capacity(audio_inputs.len());
    for inp in audio_inputs {
        audio_streams.push(MxfStreamingAudioTrack::from_high_precision(
            inp,
            total_frames,
            edit_rate,
        )?);
    }
    let (summary, _plan) = encode_streaming_to_mxf_with_plan(
        output,
        width,
        height,
        edit_rate,
        video_codec,
        bitrate_kbps,
        color_space,
        start_timecode,
        kag_size,
        index_mode,
        body_partition_interval_frames,
        include_system_item,
        write_rip,
        title,
        Some(total_frames),
        input_bit_depth,
        MxfEncodeOptions::default(),
        fetch_batch,
        audio_streams,
    )?;
    Ok(summary)
}

/// Fully streaming, multicore MXF OP1a encoder supporting both known-length and
/// unknown-length (single-pass EOF-terminated) video and audio streams with
/// runtime R16 memory-mode-aware batch sizing (Standard, Performance, YOLO).
#[allow(clippy::too_many_arguments)]
pub fn encode_streaming_to_mxf_with_plan<F>(
    output: &Path,
    width: u32,
    height: u32,
    edit_rate: Rational,
    video_codec: MxfVideoCodec,
    bitrate_kbps: u32,
    color_space: MxfColorSpace,
    start_timecode: SmpteTimecode,
    kag_size: u32,
    index_mode: IndexMode,
    body_partition_interval_frames: u32,
    include_system_item: bool,
    write_rip: bool,
    title: &str,
    total_frames: Option<usize>,
    input_bit_depth: u8,
    options: MxfEncodeOptions,
    mut fetch_batch: F,
    audio_tracks_with_streams: Vec<(MxfAudioTrackSpec, MxfStreamingAudioTrack)>,
) -> R<(MxfWriteSummary, MxfBatchPlan)>
where
    F: FnMut(usize, usize) -> R<Vec<MxfNativeVideoFrame>>,
{
    if total_frames == Some(0) {
        return Err("At least one video frame is required to encode MXF OP1a".into());
    }

    let policy = resolve_mxf_budget_policy(options.resource_mode);
    let plan = compute_mxf_batch_plan(
        &policy,
        width,
        height,
        input_bit_depth,
        total_frames,
        options.batch_frames,
        options.workers,
    );
    let memory_policy = resource_mode_to_memory_policy(plan.mode);

    let vspec = prepare_mxf_video_track_spec(
        video_codec,
        width,
        height,
        edit_rate,
        bitrate_kbps,
        color_space,
        input_bit_depth,
    )?;
    let avcc_record = vspec.codec_private.clone();

    let mut audio_specs = Vec::with_capacity(audio_tracks_with_streams.len());
    let mut audio_streams = Vec::with_capacity(audio_tracks_with_streams.len());
    for (spec, stream) in audio_tracks_with_streams {
        audio_specs.push(spec);
        audio_streams.push(stream);
    }

    let mut writer = MxfWriter::create(
        output,
        MxfWriterConfig {
            title: title.to_owned(),
            video: Some(vspec),
            audio_tracks: audio_specs,
            start_timecode,
            kag_size,
            index_mode,
            body_partition_interval_frames,
            include_system_item,
            write_rip,
        },
    )?;

    let batch_size = plan.batch_frames.max(1);
    let mut cursor = 0usize;
    // Hold a 1-frame lookahead so compressed streaming audio encoders can flush
    // their trailing syncframes cleanly onto the exact final edit unit.
    let mut deferred_last: Option<(u64, Vec<u8>, bool)> = None;

    let write_one = |writer: &mut MxfWriter,
                     audio_streams: &mut [MxfStreamingAudioTrack],
                     eu: u64,
                     vbytes: &[u8],
                     is_kf: bool,
                     flush_tail: bool|
     -> R<()> {
        let mut ap_owned = Vec::with_capacity(audio_streams.len());
        for st in audio_streams.iter_mut() {
            let mut bytes = st.next_edit_unit_bytes(eu, edit_rate)?;
            if flush_tail {
                let tail = st.flush_remaining_bytes()?;
                bytes.extend_from_slice(&tail);
            }
            ap_owned.push(bytes);
        }
        let ap_refs: Vec<&[u8]> = ap_owned.iter().map(Vec::as_slice).collect();
        writer.write_content_package(Some(vbytes), &ap_refs, is_kf)?;
        Ok(())
    };

    loop {
        let count = match total_frames {
            Some(total) => {
                if cursor >= total {
                    break;
                }
                batch_size.min(total - cursor)
            }
            None => batch_size,
        };
        let batch_frames = fetch_batch(cursor, count)?;
        if batch_frames.is_empty() {
            break;
        }
        let got = batch_frames.len();
        let encoded = encode_native_frame_batch_parallel_with_policy(
            &batch_frames,
            cursor,
            video_codec,
            edit_rate,
            bitrate_kbps,
            color_space,
            &avcc_record,
            plan.workers,
            memory_policy,
        )?;
        // Drop decoded raw batch immediately before writing.
        drop(batch_frames);

        if let Some((prev_eu, prev_v, prev_kf)) = deferred_last.take() {
            write_one(&mut writer, &mut audio_streams, prev_eu, &prev_v, prev_kf, false)?;
        }

        let last_idx = encoded.len().saturating_sub(1);
        for (local_i, (vbytes, is_kf)) in encoded.into_iter().enumerate() {
            let eu = (cursor + local_i) as u64;
            if local_i == last_idx {
                deferred_last = Some((eu, vbytes, is_kf));
            } else {
                write_one(&mut writer, &mut audio_streams, eu, &vbytes, is_kf, false)?;
            }
        }
        cursor += got;
        if total_frames.is_none() && got < count {
            break;
        }
    }

    if let Some((last_eu, last_v, last_kf)) = deferred_last.take() {
        write_one(&mut writer, &mut audio_streams, last_eu, &last_v, last_kf, true)?;
    } else {
        return Err("At least one video frame is required to encode MXF OP1a".into());
    }

    let summary = writer.finish()?;
    Ok((summary, plan))
}

/// Fast signature check for MXF Header Partition Pack (with optional Run-In up to 65536 bytes).
pub fn is_mxf_bytes(bytes: &[u8]) -> bool {
    let limit = bytes.len().min(65536 + HEADER_PARTITION_PREFIX.len());
    bytes[..limit]
        .windows(HEADER_PARTITION_PREFIX.len())
        .any(|w| w == HEADER_PARTITION_PREFIX)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(tag: &str) -> std::path::PathBuf {
        crate::media_pipeline::scratch_dir("disc-mxf-unit", tag)
    }

    #[test]
    fn ber_round_trip_short_and_long_forms() {
        for &val in &[0u64, 1, 127, 128, 255, 256, 65535, 65536, 16_777_215, 16_777_216, 1_000_000_000] {
            let enc = encode_ber(val);
            let (dec, used) = decode_ber_slice(&enc).expect("decode ber");
            assert_eq!(dec, val);
            assert_eq!(used, enc.len());
        }
        assert!(decode_ber_slice(&[0x80]).is_err());
        assert!(decode_ber_slice(&[0x89, 0, 0, 0, 0, 0, 0, 0, 0, 1]).is_err());
    }

    #[test]
    fn smpte_12m_timecode_ndf_and_drop_frame_round_trip() {
        // Non-drop-frame 25 fps
        let tc = SmpteTimecode::parse("01:02:03:24").expect("parse ndf");
        assert!(!tc.drop_frame);
        let n = tc.to_frame_number(25);
        assert_eq!(SmpteTimecode::from_frame_number(n, 25, false), tc);
        let bcd = tc.to_smpte12m_bytes();
        assert_eq!(SmpteTimecode::from_smpte12m_bytes(&bcd), tc);

        // Drop-frame 29.97 fps: minute boundary drops frames 00 and 01 except every 10th minute
        let before_min = SmpteTimecode::parse("00:00:59;29").expect("parse df");
        let f_before = before_min.to_frame_number(30);
        let at_min = SmpteTimecode::from_frame_number(f_before + 1, 30, true);
        assert_eq!(at_min.format(), "00:01:00;02");

        // 10th minute does NOT drop
        let before_10 = SmpteTimecode::parse("00:09:59;29").expect("parse df 10");
        let f_10 = before_10.to_frame_number(30);
        let at_10 = SmpteTimecode::from_frame_number(f_10 + 1, 30, true);
        assert_eq!(at_10.format(), "00:10:00;00");

        // Verify exact 5-frame NTSC 29.97 audio cadence = 8008 samples at 48 kHz
        let rate = Rational::new(30000, 1001);
        let cadence: Vec<usize> = (0..5)
            .map(|i| audio_samples_for_edit_unit(48_000, rate, i))
            .collect();
        assert_eq!(cadence.iter().sum::<usize>(), 8008);
    }

    #[test]
    fn mxf_op1a_cbr_and_vbr_write_read_seek_and_clean_audit() {
        let dir = scratch("cbr-vbr");
        let path_vbr = dir.join("vbr_multi.mxf");
        let w = 64usize;
        let h = 48usize;
        let mut frames_data = Vec::new();
        for f in 0..8usize {
            let y = vec![(32 + f * 20) as u8; w * h];
            let u = vec![128u8; (w / 2) * (h / 2)];
            let v = vec![128u8; (w / 2) * (h / 2)];
            frames_data.push((y, u, v));
        }
        let refs: Vec<MxfYuv420pFrame<'_>> = frames_data
            .iter()
            .map(|(y, u, v)| MxfYuv420pFrame { y, u, v })
            .collect();
        let pcm1: Vec<i16> = (0..(48_000 * 2))
            .map(|i| ((i as f64 * 0.05).sin() * 12000.0) as i16)
            .collect();
        let pcm2: Vec<i16> = (0..(48_000 * 2))
            .map(|i| ((i as f64 * 0.11).sin() * 8000.0) as i16)
            .collect();
        let audio = vec![
            MxfPcmTrackInput {
                track_name: "Mix L/R".into(),
                codec: MxfAudioCodec::Pcm24Le,
                sample_rate: 48_000,
                channels: 2,
                pcm_i16: &pcm1,
            },
            MxfPcmTrackInput {
                track_name: "Commentary".into(),
                codec: MxfAudioCodec::Pcm16Le,
                sample_rate: 48_000,
                channels: 2,
                pcm_i16: &pcm2,
            },
        ];

        let summary = encode_yuv420p_to_mxf(
            &path_vbr,
            w as u32,
            h as u32,
            Rational::new(25, 1),
            MxfVideoCodec::ProRes422,
            50_000,
            MxfColorSpace::Bt709,
            SmpteTimecode::parse("01:00:00:00").unwrap(),
            512,
            IndexMode::Vbr,
            4,
            true,
            true,
            "Unit Test Reel",
            &refs,
            &audio,
        )
        .expect("write vbr mxf");
        assert_eq!(summary.edit_units, 8);
        assert!(summary.partition_count >= 3); // Header + Body + Footer
        assert!(!summary.index_cbr);

        let raw = std::fs::read(&path_vbr).expect("read raw");
        let mut reader = MxfReader::open(&path_vbr).expect("open mxf");
        let report = reader.validate(Some(&raw));
        assert!(report.is_valid(), "validation findings: {:?}", report.findings);
        assert_eq!(reader.metadata().audio_tracks.len(), 2);
        assert_eq!(reader.start_timecode().format(), "01:00:00:00");

        // Seek by timecode to frame 5 (01:00:00:05) across body partition boundary
        let seek = reader
            .seek_timecode(SmpteTimecode::parse("01:00:00:05").unwrap())
            .expect("seek tc");
        assert_eq!(seek.resolved_edit_unit, 5);
        assert!(seek.via_index_table);
        let decoded = reader.decode_video_frame(5).expect("decode prores frame 5");
        assert_eq!(decoded.width, w);
        assert_eq!(decoded.height, h);
        let mean_y = decoded.y.iter().map(|&b| u64::from(b)).sum::<u64>() / decoded.y.len() as u64;
        assert!((mean_y as i64 - (32 + 5 * 20) as i64).abs() <= 4, "mean_y={mean_y}");

        // Verify both audio tracks decode cleanly
        let trk0 = reader.decode_audio_track(0, 0, Some(8)).expect("audio 0");
        let trk1 = reader.decode_audio_track(1, 0, Some(8)).expect("audio 1");
        assert_eq!(trk0.pcm_i16.len(), 8 * 1920 * 2);
        assert_eq!(trk1.pcm_i16.len(), 8 * 1920 * 2);
        assert_eq!(&trk1.pcm_i16[..32], &pcm2[..32]);

        // Test CBR Index Table with Uncompressed YUV422
        let path_cbr = dir.join("cbr.mxf");
        let cbr_sum = encode_yuv420p_to_mxf(
            &path_cbr,
            w as u32,
            h as u32,
            Rational::new(25, 1),
            MxfVideoCodec::UncompressedYuv422,
            0,
            MxfColorSpace::Bt709,
            SmpteTimecode::parse("02:00:00:00").unwrap(),
            512,
            IndexMode::Cbr,
            0,
            true,
            true,
            "",
            &refs[..4],
            &audio[..1],
        )
        .expect("write cbr mxf");
        assert!(cbr_sum.index_cbr);
        let mut cbr_reader = MxfReader::open(&path_cbr).expect("open cbr");
        let cbr_seek = cbr_reader.seek_frame(3).expect("seek cbr 3");
        assert!(cbr_seek.cbr_index);
        assert!(cbr_seek.via_index_table);
        let cbr_frame = cbr_reader.decode_video_frame(3).expect("decode cbr 3");
        assert_eq!(cbr_frame.y, frames_data[3].0);

        // Verify corrupt/cyclic footer partition link and invalid RIP trailer terminate cleanly
        let mut corrupt_bytes = std::fs::read(&path_vbr).expect("read vbr");
        // Corrupt the 4-byte RIP OverallLength trailer to exceed file_len (must fall back safely)
        let n = corrupt_bytes.len();
        corrupt_bytes[n - 4..n].copy_from_slice(&(u32::MAX).to_be_bytes());
        let corrupt_rip_path = dir.join("corrupt_rip.mxf");
        std::fs::write(&corrupt_rip_path, &corrupt_bytes).expect("write corrupt rip");
        let mut corrupt_reader = MxfReader::open(&corrupt_rip_path).expect("open via footer chain");
        assert!(corrupt_reader.rip().is_empty());
        assert!(corrupt_reader.partitions().len() >= 3);
        let s_corrupt = corrupt_reader.seek_frame(5).expect("seek without rip");
        assert_eq!(s_corrupt.resolved_edit_unit, 5);
        assert!(corrupt_reader.validate_streaming().clean_metadata);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mxf_batch_plan_follows_runtime_memory_modes_and_uncapped_yolo() {
        use crate::memory_budget::{
            BudgetPolicy, Ceiling, MemoryCapacity, ResourceMode, DEFAULT_RESERVE_BYTES,
            UNBOUNDED_CEILING,
        };

        // 32 GiB host with 24 GiB currently available; 4K 10-bit frames (~33.1 MiB each).
        let cap = MemoryCapacity::new(32u64 << 30, 24u64 << 30, 0, 0, false);
        let std_pol = BudgetPolicy::new(ResourceMode::Standard, cap);
        let perf_pol = BudgetPolicy::new(ResourceMode::Performance, cap);
        let yolo_pol = BudgetPolicy::new(ResourceMode::Yolo, cap);

        let std_plan = compute_mxf_batch_plan(&std_pol, 3840, 2160, 10, Some(500), None, Some(8));
        let perf_plan = compute_mxf_batch_plan(&perf_pol, 3840, 2160, 10, Some(500), None, Some(8));
        let yolo_plan = compute_mxf_batch_plan(&yolo_pol, 3840, 2160, 10, Some(500), None, Some(8));

        assert_eq!(std_plan.mode, ResourceMode::Standard);
        assert_eq!(perf_plan.mode, ResourceMode::Performance);
        assert_eq!(yolo_plan.mode, ResourceMode::Yolo);
        assert!(!std_plan.uncapped_yolo);
        assert!(!perf_plan.uncapped_yolo);
        assert!(yolo_plan.uncapped_yolo);
        assert_eq!(yolo_plan.batch_memory_budget_bytes, UNBOUNDED_CEILING);

        // Standard scales proportionally (~512 MiB on 32 GiB host -> ~16 frames),
        // Performance raises dramatically (~7.5 GiB -> > 200 frames, exceeding old 64-frame cap),
        // YOLO lifts all software caps and uses available RAM for all 500 frames!
        assert!(
            std_plan.batch_frames < perf_plan.batch_frames,
            "Performance ({}) must exceed Standard ({})",
            perf_plan.batch_frames,
            std_plan.batch_frames
        );
        assert!(
            perf_plan.batch_frames > 64,
            "Performance must not be capped at 64 frames (got {})",
            perf_plan.batch_frames
        );
        assert_eq!(
            yolo_plan.batch_frames, 500,
            "YOLO must use available RAM without 64 MiB / 64-frame cap"
        );

        // Tight configured ceiling restricts Standard/Performance, but YOLO ignores software ceiling!
        let tight_std = BudgetPolicy::with_ceiling(
            ResourceMode::Standard,
            cap,
            DEFAULT_RESERVE_BYTES,
            Ceiling::Bytes(128 << 20),
        );
        let tight_yolo = BudgetPolicy::with_ceiling(
            ResourceMode::Yolo,
            cap,
            DEFAULT_RESERVE_BYTES,
            Ceiling::Bytes(128 << 20),
        );
        let p_tight_std =
            compute_mxf_batch_plan(&tight_std, 3840, 2160, 10, Some(500), None, Some(8));
        let p_tight_yolo =
            compute_mxf_batch_plan(&tight_yolo, 3840, 2160, 10, Some(500), None, Some(8));
        assert!(
            p_tight_std.batch_frames <= 4,
            "Tight 128 MiB ceiling must bound 4K 10-bit Standard batch (got {})",
            p_tight_std.batch_frames
        );
        assert_eq!(
            p_tight_yolo.batch_frames, 500,
            "YOLO must ignore software ceiling and use available host RAM"
        );

        // Unmeasured host memory + unknown stream length (e.g. MPEG-2 ES / Matroska):
        // YOLO must not impose an artificial workers*64 software fallback limit,
        // while still honoring an explicit runtime-configured batch_frames override.
        let unmeasured_cap = MemoryCapacity::new(0, 0, 0, 0, false);
        let unmeasured_yolo = BudgetPolicy::new(ResourceMode::Yolo, unmeasured_cap);
        let p_unmeasured_unknown =
            compute_mxf_batch_plan(&unmeasured_yolo, 1920, 1080, 8, None, None, Some(8));
        assert!(p_unmeasured_unknown.uncapped_yolo);
        assert_eq!(p_unmeasured_unknown.batch_memory_budget_bytes, UNBOUNDED_CEILING);
        assert_eq!(
            p_unmeasured_unknown.batch_frames,
            usize::MAX,
            "YOLO with unmeasured memory and unknown total_frames must have no artificial software batch limit"
        );
        let p_unmeasured_explicit =
            compute_mxf_batch_plan(&unmeasured_yolo, 1920, 1080, 8, None, Some(12), Some(8));
        assert_eq!(
            p_unmeasured_explicit.batch_frames, 12,
            "Explicit runtime batch_frames override must remain respected in YOLO"
        );
    }
}
