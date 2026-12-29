//! Pure-Rust DVD-Video (`VIDEO_TS`) authoring engine.
//!
//! Produces spec-compliant `VIDEO_TS/VIDEO_TS.IFO`, `VIDEO_TS.BUP`,
//! `VIDEO_TS.VOB` (interactive chapter menu with PCI button table, still MPEG-2
//! frame, and RLE-encoded subpicture highlight), `VTS_01_0.IFO`, `VTS_01_0.BUP`,
//! `VTS_01_1.VOB` (split automatically at the DVD 1 GiB VOB boundary), and
//! `AUDIO_TS/`, plus optional ISO 9660 + UDF bridge packaging.

use super::aac_dec::{open_mp4_media_stream, DecodedMp4Audio, DecodedMp4VideoFrame};
use super::cdda::{
    decode_audio_file, reject_output_source_collision, reject_path_traversal, resample_to_stereo,
    validate_directory_output_path, validate_new_iso_path, AtomicDirStager, DecodedPcm,
};
use super::iso_udf::{
    sha256_file, verify_iso_image, write_iso_image, DiscFilesystem, ImageInputEntry, ImagePayload,
    IsoImageReceipt, IsoImageSpec, SECTOR_SIZE,
};
use crate::media_pipeline::ac3;
use crate::media_pipeline::compute::ComputeTopology;
use crate::media_pipeline::h264::compute_psnr_db;
use crate::media_pipeline::mp2;
use crate::media_pipeline::mpeg2;
use crate::media_pipeline::scale::{rescale_yuv420p, Resampler};
use crate::media_pipeline::types::MemoryPolicy;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::f64::consts::{FRAC_1_SQRT_2, PI};
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Maximum size of a single DVD-Video VOB file (1 GiB minus 1 sector = 1,073,739,776 bytes).
const MAX_VOB_BYTES: usize = 1_073_739_776;
/// DVD-Video clock rate (90 kHz).
const PTS_HZ: u64 = 90_000;

/// DVD-Video display aspect ratio.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DvdAspect {
    Ratio4x3,
    Ratio16x9,
}

impl DvdAspect {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim() {
            "4:3" | "4x3" => Ok(Self::Ratio4x3),
            "16:9" | "16x9" => Ok(Self::Ratio16x9),
            other => Err(format!(
                "Unsupported DVD aspect ratio {other:?}; expected \"16:9\" or \"4:3\""
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ratio4x3 => "4:3",
            Self::Ratio16x9 => "16:9",
        }
    }
}

/// DVD-Video audio stream coding carried in VTS_01_1.VOB and VTS_01_0.IFO.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DvdAudioCoding {
    Ac3,
    Lpcm48k16,
    MpegAudio,
}

impl DvdAudioCoding {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ac3 => "ac3",
            Self::Lpcm48k16 => "lpcm",
            Self::MpegAudio => "mpeg",
        }
    }

    fn ifo_coding_bits(self) -> u8 {
        match self {
            Self::Ac3 => 0,
            Self::MpegAudio => 2,
            Self::Lpcm48k16 => 4,
        }
    }
}

/// One authored chapter entry in a DVD-Video title.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DvdChapterSpec {
    pub start_ms: u64,
    pub title: String,
}

/// Input specification for authoring a DVD-Video structure.
#[derive(Debug, Clone)]
pub struct DvdAuthorSpec {
    pub source_video: PathBuf,
    pub source_audio: Option<PathBuf>,
    pub volume_label: String,
    pub menu_title: String,
    pub aspect: DvdAspect,
    pub audio_language: String,
    pub chapters: Vec<DvdChapterSpec>,
    pub include_menu: bool,
    pub iso_output: Option<PathBuf>,
    pub filesystem: DiscFilesystem,
    pub finalize: bool,
}

/// Authored chapter cell metadata recorded in the receipt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DvdChapterReceipt {
    pub chapter_number: u16,
    pub title: String,
    pub cell_id: u8,
    pub first_sector: u32,
    pub last_sector: u32,
    pub start_ms: u64,
    pub duration_ms: u64,
}

/// Complete receipt returned after authoring a DVD-Video structure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DvdAuthorReceipt {
    pub output_dir: PathBuf,
    pub video_ts_dir: PathBuf,
    pub volume_label: String,
    pub menu_title: String,
    pub aspect: String,
    pub width: u16,
    pub height: u16,
    pub audio_coding: Option<String>,
    pub total_vob_sectors: u32,
    pub duration_ms: u64,
    pub chapters: Vec<DvdChapterReceipt>,
    pub file_sha256: BTreeMap<String, String>,
    pub iso_receipt: Option<IsoImageReceipt>,
}

/// Verification report returned by independent DVD-Video structural and decoded-content validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedDvdReport {
    pub video_ts_dir: PathBuf,
    pub vmg_valid: bool,
    pub vts_valid: bool,
    pub bup_matches_ifo: bool,
    pub menu_vob_sectors: u32,
    pub title_vob_sectors: u32,
    pub title_count: u16,
    pub chapter_count: u16,
    pub cell_count: u8,
    pub nav_pack_count: u32,
    pub file_sha256: BTreeMap<String, String>,
    pub verified: bool,
}

// ---------------------------------------------------------------------------
// Whole-picture MPEG-2 Representation & Orthonormal 8x8 DCT + Table B-14 Encoder
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Mpeg2PictureChunk {
    bytes: Vec<u8>,
    pts_ms: u64,
    dts_ms: u64,
    duration_ms: u64,
}

struct PreparedMedia {
    pictures: Vec<Mpeg2PictureChunk>,
    width: u16,
    height: u16,
    aspect: DvdAspect,
    dvd_fps: u8,
    duration_ms: u64,
    audio_es: Option<(DvdAudioCoding, Vec<u8>, u8)>,
}

const MPEG2_ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

const MPEG2_DEFAULT_INTRA_MATRIX: [i32; 64] = [
    8, 16, 19, 22, 26, 27, 29, 34, 16, 16, 22, 24, 27, 29, 34, 37, 19, 22, 26, 27, 29, 34, 34, 38,
    22, 22, 26, 27, 29, 34, 37, 40, 22, 26, 27, 29, 32, 35, 40, 48, 26, 27, 29, 32, 35, 40, 48, 58,
    26, 27, 29, 34, 38, 46, 56, 69, 27, 29, 35, 38, 46, 56, 69, 83,
];

/// High-frequency Table B-14 AC VLC entries `(code, bits, run, abs_level)`;
/// any `(run, level)` outside this fast table uses the 24-bit ISO/IEC 13818-2 Escape code.
const MPEG2_SHORT_B14: &[(u32, u8, u8, i32)] = &[
    (0b11, 2, 0, 1),
    (0b011, 3, 1, 1),
    (0b0100, 4, 0, 2),
    (0b0101, 4, 2, 1),
    (0b00101, 5, 0, 3),
    (0b00111, 5, 3, 1),
    (0b00110, 5, 4, 1),
    (0b000110, 6, 1, 2),
    (0b000111, 6, 5, 1),
    (0b000101, 6, 6, 1),
    (0b000100, 6, 7, 1),
    (0b0000110, 7, 0, 4),
    (0b0000100, 7, 2, 2),
    (0b0000111, 7, 8, 1),
    (0b0000101, 7, 9, 1),
    (0b00100110, 8, 0, 5),
    (0b00100001, 8, 0, 6),
    (0b00100101, 8, 1, 3),
    (0b00100100, 8, 3, 2),
    (0b00100111, 8, 10, 1),
    (0b00100011, 8, 11, 1),
    (0b00100010, 8, 12, 1),
    (0b00100000, 8, 13, 1),
];

fn dct_basis_8x8() -> &'static [[f64; 8]; 8] {
    static BASIS: OnceLock<[[f64; 8]; 8]> = OnceLock::new();
    BASIS.get_or_init(|| {
        std::array::from_fn(|x| {
            std::array::from_fn(|u| {
                let c = if u == 0 { FRAC_1_SQRT_2 } else { 1.0 };
                c * (((2 * x + 1) * u) as f64 * PI / 16.0).cos() / 2.0
            })
        })
    })
}

fn forward_dct_8x8(block: &[u8; 64]) -> [f64; 64] {
    let b = dct_basis_8x8();
    let mut tmp = [[0.0f64; 8]; 8];
    for y in 0..8 {
        for u in 0..8 {
            let mut s = 0.0f64;
            for x in 0..8 {
                s += f64::from(block[y * 8 + x]) * b[x][u];
            }
            tmp[y][u] = s;
        }
    }
    let mut out = [0.0f64; 64];
    for v in 0..8 {
        for u in 0..8 {
            let mut s = 0.0f64;
            for y in 0..8 {
                s += b[y][v] * tmp[y][u];
            }
            out[v * 8 + u] = s;
        }
    }
    out
}

struct Mpeg2BitBuf {
    out: Vec<u8>,
    cur: u8,
    n: u8,
}

impl Mpeg2BitBuf {
    fn with_capacity(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            cur: 0,
            n: 0,
        }
    }

    #[inline]
    fn put(&mut self, val: u32, count: u8) {
        for i in (0..count).rev() {
            self.cur = (self.cur << 1) | (((val >> i) & 1) as u8);
            self.n += 1;
            if self.n == 8 {
                self.out.push(self.cur);
                self.cur = 0;
                self.n = 0;
            }
        }
    }

    #[inline]
    fn align(&mut self) {
        if self.n > 0 {
            self.cur <<= 8 - self.n;
            self.out.push(self.cur);
            self.cur = 0;
            self.n = 0;
        }
    }

    #[inline]
    fn start_code(&mut self, code: u8) {
        self.align();
        self.out.extend_from_slice(&[0x00, 0x00, 0x01, code]);
    }
}

fn write_dc_vlc(bw: &mut Mpeg2BitBuf, diff: i32, luma: bool) {
    const LUMA: [(u32, u8); 10] = [
        (0b100, 3),
        (0b00, 2),
        (0b01, 2),
        (0b101, 3),
        (0b110, 3),
        (0b1110, 4),
        (0b11110, 5),
        (0b111110, 6),
        (0b1111110, 7),
        (0b11111110, 8),
    ];
    const CHROMA: [(u32, u8); 10] = [
        (0b00, 2),
        (0b01, 2),
        (0b10, 2),
        (0b110, 3),
        (0b1110, 4),
        (0b11110, 5),
        (0b111110, 6),
        (0b1111110, 7),
        (0b11111110, 8),
        (0b111111110, 9),
    ];
    let clamped = diff.clamp(-255, 255);
    let abs = clamped.unsigned_abs();
    let mut size = 0u8;
    while (1u32 << size) <= abs && size < 9 {
        size += 1;
    }
    let (code, bits) = if luma {
        LUMA[size as usize]
    } else {
        CHROMA[size as usize]
    };
    bw.put(code, bits);
    if size > 0 {
        let v = if clamped > 0 {
            clamped as u32
        } else {
            (clamped + (1 << size) - 1) as u32
        };
        bw.put(v, size);
    }
}

fn write_ac_run_level(bw: &mut Mpeg2BitBuf, run: u8, level: i32) {
    let abs_lvl = level.abs();
    for &(code, nbits, r, l) in MPEG2_SHORT_B14 {
        if r == run && l == abs_lvl {
            bw.put(code, nbits);
            bw.put(u32::from(level < 0), 1);
            return;
        }
    }
    // ISO/IEC 13818-2 Table B-16 24-bit Escape: 000001 (6) + run (6) + signed_level (12).
    let lvl = level.clamp(-2047, 2047);
    let signed12 = (lvl as i16 as u16) & 0x0FFF;
    bw.put(0b000001, 6);
    bw.put(u32::from(run & 0x3F), 6);
    bw.put(u32::from(signed12), 12);
}

fn encode_intra_block_8x8(
    bw: &mut Mpeg2BitBuf,
    plane: &[u8],
    stride: usize,
    plane_w: usize,
    plane_h: usize,
    bx: usize,
    by: usize,
    luma: bool,
    dc_pred: &mut i32,
    qscale: i32,
) {
    let mut blk = [128u8; 64];
    for dy in 0..8 {
        let sy = (by + dy).min(plane_h.saturating_sub(1));
        let row_off = sy * stride;
        for dx in 0..8 {
            let sx = (bx + dx).min(plane_w.saturating_sub(1));
            blk[dy * 8 + dx] = plane[row_off + sx];
        }
    }
    let dct = forward_dct_8x8(&blk);
    let dc_val = (dct[0] / 8.0).round().clamp(0.0, 255.0) as i32;
    let dc_diff = dc_val - *dc_pred;
    *dc_pred = dc_val;
    write_dc_vlc(bw, dc_diff, luma);

    let mut run = 0u8;
    for &idx in MPEG2_ZIGZAG.iter().skip(1) {
        let denom = f64::from(MPEG2_DEFAULT_INTRA_MATRIX[idx] * qscale);
        let level = ((dct[idx] * 16.0) / denom).round() as i32;
        let level = level.clamp(-2047, 2047);
        if level == 0 {
            run += 1;
        } else {
            write_ac_run_level(bw, run, level);
            run = 0;
        }
    }
    bw.put(0b10, 2); // End of Block (Table B-14)
}

fn write_mpeg2_sequence_headers(
    bw: &mut Mpeg2BitBuf,
    w: u16,
    h: u16,
    aspect: DvdAspect,
    fps_code: u8,
) {
    bw.start_code(0xB3);
    bw.put(u32::from(w) & 0xFFF, 12);
    bw.put(u32::from(h) & 0xFFF, 12);
    bw.put(
        match aspect {
            DvdAspect::Ratio4x3 => 2,
            DvdAspect::Ratio16x9 => 3,
        },
        4,
    );
    bw.put(u32::from(fps_code & 0x0F), 4);
    bw.put(20_000, 18); // bit_rate_value (8.0 Mbps ceiling)
    bw.put(1, 1); // marker_bit
    bw.put(112, 10); // vbv_buffer_size_value (DVD standard 224 KiB)
    bw.put(0, 1); // constrained_parameters_flag
    bw.put(0, 1); // load_intra_quantiser_matrix
    bw.put(0, 1); // load_non_intra_quantiser_matrix
    bw.align();

    bw.start_code(0xB5);
    bw.put(1, 4); // Sequence_Extension
    bw.put(0x48, 8); // Main Profile @ Main Level
    bw.put(1, 1); // progressive_sequence = 1
    bw.put(1, 2); // chroma_format = 4:2:0
    bw.put(u32::from(w) >> 12, 2);
    bw.put(u32::from(h) >> 12, 2);
    bw.put(0, 12); // bit_rate_extension
    bw.put(1, 1); // marker
    bw.put(0, 8); // vbv_buffer_size_extension
    bw.put(0, 1); // low_delay
    bw.put(0, 2); // frame_rate_extension_n
    bw.put(0, 5); // frame_rate_extension_d
    bw.align();
}

fn write_mpeg2_gop_header(bw: &mut Mpeg2BitBuf, frame_idx: usize, fps_nom: u32) {
    let fps = fps_nom.max(1);
    let f = frame_idx as u32;
    let secs = f / fps;
    bw.start_code(0xB8);
    bw.put(0, 1); // drop_frame_flag
    bw.put((secs / 3600) % 24, 5);
    bw.put((secs / 60) % 60, 6);
    bw.put(1, 1); // marker
    bw.put(secs % 60, 6);
    bw.put(f % fps, 6);
    bw.put(1, 1); // closed_gop = 1
    bw.put(0, 1); // broken_link = 0
    bw.align();
}

/// Encode real YUV420p frames into individual MPEG-2 Intra picture chunks (zero frame drops),
/// parallelized deterministically across available CPU cores.
fn encode_mpeg2_yuv420p_pictures(
    frames: &[DecodedMp4VideoFrame],
    width: u16,
    height: u16,
    aspect: DvdAspect,
    fps_code: u8,
    fps_nom: u32,
    chapter_entry_frames: &[usize],
) -> Vec<Mpeg2PictureChunk> {
    encode_mpeg2_yuv420p_pictures_with_qscale(
        frames,
        width,
        height,
        aspect,
        fps_code,
        fps_nom,
        chapter_entry_frames,
        3,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_mpeg2_yuv420p_pictures_window(
    frames: &[DecodedMp4VideoFrame],
    width: u16,
    height: u16,
    aspect: DvdAspect,
    fps_code: u8,
    fps_nom: u32,
    chapter_entry_frames: &[usize],
    qscale: u8,
    global_start_idx: usize,
    total_stream_frames: usize,
    gop_start_idx: &mut usize,
    topo: &ComputeTopology,
) -> Vec<Mpeg2PictureChunk> {
    let coded_w = usize::from(width.max(16).next_multiple_of(16));
    let coded_h = usize::from(height.max(16).next_multiple_of(16));
    let src_w = usize::from(width);
    let src_h = usize::from(height);
    let mb_w = coded_w / 16;
    let mb_h = coded_h / 16;
    let qscale_code = u32::from(qscale.clamp(1, 8));
    let qscale_val = i32::from(qscale.clamp(1, 8));

    // Precompute GOP flags and temporal references deterministically across streaming windows.
    let mut frame_plan = Vec::with_capacity(frames.len());
    for local_idx in 0..frames.len() {
        let gidx = global_start_idx + local_idx;
        let force_gop = gidx == 0
            || gidx.saturating_sub(*gop_start_idx) >= 15
            || chapter_entry_frames.contains(&gidx);
        if force_gop {
            *gop_start_idx = gidx;
        }
        let temp_ref = (gidx.saturating_sub(*gop_start_idx) & 0x3FF) as u32;
        frame_plan.push((local_idx, gidx, force_gop, temp_ref));
    }

    let total = frames.len();
    let src_cw = (src_w / 2).max(1);
    let src_ch = (src_h / 2).max(1);

    let encode_one =
        |(local_idx, gidx, force_gop, temp_ref): (usize, usize, bool, u32)| -> Mpeg2PictureChunk {
            let frame = &frames[local_idx];
            let mut bw = Mpeg2BitBuf::with_capacity((coded_w * coded_h) / 3 + 256);
            if force_gop {
                write_mpeg2_sequence_headers(&mut bw, width, height, aspect, fps_code);
                write_mpeg2_gop_header(&mut bw, gidx, fps_nom);
            }

            // Picture Header
            bw.start_code(0x00);
            bw.put(temp_ref, 10);
            bw.put(1, 3); // I-picture
            bw.put(0xFFFF, 16); // vbv_delay
            bw.put(0, 1); // extra_bit_picture
            bw.align();

            // Picture Coding Extension
            bw.start_code(0xB5);
            bw.put(8, 4);
            bw.put(0xFF, 8);
            bw.put(0xFF, 8);
            bw.put(0, 2); // 8-bit DC precision
            bw.put(3, 2); // frame picture
            bw.put(0, 1); // top_field_first = 0 (progressive sequence)
            bw.put(1, 1); // frame_pred_frame_dct = 1
            bw.put(0, 1); // concealment_motion_vectors = 0
            bw.put(1, 1); // q_scale_type = 1 (nonlinear; codes 1..=8 => qscale 1..=8)
            bw.put(0, 1); // intra_vlc_format = 0 (Table B-14)
            bw.put(0, 1); // alternate_scan = 0 (zigzag)
            bw.put(0, 1); // repeat_first_field = 0
            bw.put(1, 1); // chroma_420_type = 1
            bw.put(1, 1); // progressive_frame = 1
            bw.put(0, 1); // composite_display_flag = 0
            bw.align();

            for mb_y in 0..mb_h {
                bw.start_code((mb_y + 1) as u8);
                bw.put(qscale_code, 5);
                bw.put(0, 1); // extra_bit_slice = 0
                let mut dc_pred = [128i32; 3];

                for mb_x in 0..mb_w {
                    bw.put(1, 1); // macroblock_address_increment = 1
                    bw.put(1, 1); // Intra MB (no quant override)

                    let lx = mb_x * 16;
                    let ly = mb_y * 16;
                    for (ox, oy) in [(0, 0), (8, 0), (0, 8), (8, 8)] {
                        encode_intra_block_8x8(
                            &mut bw,
                            &frame.y,
                            src_w,
                            src_w,
                            src_h,
                            lx + ox,
                            ly + oy,
                            true,
                            &mut dc_pred[0],
                            qscale_val,
                        );
                    }
                    encode_intra_block_8x8(
                        &mut bw,
                        &frame.u,
                        src_cw,
                        src_cw,
                        src_ch,
                        mb_x * 8,
                        mb_y * 8,
                        false,
                        &mut dc_pred[1],
                        qscale_val,
                    );
                    encode_intra_block_8x8(
                        &mut bw,
                        &frame.v,
                        src_cw,
                        src_cw,
                        src_ch,
                        mb_x * 8,
                        mb_y * 8,
                        false,
                        &mut dc_pred[2],
                        qscale_val,
                    );
                }
                bw.align();
            }

            if gidx + 1 == total_stream_frames {
                bw.start_code(0xB7); // Sequence_End_Code at final picture only
            }

            Mpeg2PictureChunk {
                bytes: bw.out,
                pts_ms: frame.pts_ms,
                dts_ms: frame.pts_ms,
                duration_ms: frame.duration_ms,
            }
        };

    let worker_cap = match topo.memory.policy {
        MemoryPolicy::Yolo => topo.cpu_cores,
        MemoryPolicy::Standard | MemoryPolicy::Performance => topo.cpu_cores.min(8),
    };
    let workers = topo.active_workers(total).min(worker_cap).max(1);
    if workers <= 1 || total <= 2 {
        return frame_plan.into_iter().map(encode_one).collect();
    }

    let chunk_size = total.div_ceil(workers);
    std::thread::scope(|scope| {
        let handles: Vec<_> = frame_plan
            .chunks(chunk_size)
            .map(|slice| {
                scope.spawn(move || slice.iter().copied().map(encode_one).collect::<Vec<_>>())
            })
            .collect();
        let mut out = Vec::with_capacity(total);
        for h in handles {
            out.extend(h.join().expect("mpeg2 worker thread"));
        }
        out
    })
}

#[allow(clippy::too_many_arguments)]
fn encode_mpeg2_yuv420p_pictures_with_qscale(
    frames: &[DecodedMp4VideoFrame],
    width: u16,
    height: u16,
    aspect: DvdAspect,
    fps_code: u8,
    fps_nom: u32,
    chapter_entry_frames: &[usize],
    qscale: u8,
) -> Vec<Mpeg2PictureChunk> {
    let topo = super::active_compute_topology();
    let mut gop_start = 0usize;
    encode_mpeg2_yuv420p_pictures_window(
        frames,
        width,
        height,
        aspect,
        fps_code,
        fps_nom,
        chapter_entry_frames,
        qscale,
        0,
        frames.len(),
        &mut gop_start,
        &topo,
    )
}

/// Pure-Rust MPEG-2 Video Intra-frame elementary stream generator with real spatial & temporal content.
pub fn build_mpeg2_es(
    width: u16,
    height: u16,
    aspect: DvdAspect,
    frame_count: u32,
    luma_dc: u8,
) -> Vec<u8> {
    let w = width.max(16).next_multiple_of(16);
    let h = height.max(16).next_multiple_of(16);
    let uw = usize::from(w);
    let uh = usize::from(h);
    let cw = uw / 2;
    let ch = uh / 2;
    let count = frame_count.max(1) as usize;
    let center = i32::from(luma_dc.clamp(40, 210));

    let mut frames = Vec::with_capacity(count);
    for f in 0..count {
        let mut y = vec![0u8; uw * uh];
        let mut u = vec![128u8; cw * ch];
        let mut v = vec![128u8; cw * ch];
        for py in 0..uh {
            for px in 0..uw {
                let gx = ((px * 96) / uw.max(1)) as i32 - 48;
                let gy = ((py * 64) / uh.max(1)) as i32 - 32;
                let wave = (((px + f * 6) ^ (py + f * 4)) & 31) as i32 - 16;
                y[py * uw + px] = (center + gx / 2 + gy / 2 + wave).clamp(16, 235) as u8;
            }
        }
        for py in 0..ch {
            for px in 0..cw {
                u[py * cw + px] = (96 + ((px * 3 + f * 5) % 64)) as u8;
                v[py * cw + px] = (160 - ((py * 3 + f * 4) % 64)) as u8;
            }
        }
        let pts_ms = ((f as u64) * 1000) / 30;
        let next_ms = (((f + 1) as u64) * 1000) / 30;
        frames.push(DecodedMp4VideoFrame {
            y,
            u,
            v,
            pts_ms,
            duration_ms: (next_ms - pts_ms).max(1),
        });
    }

    let chunks = encode_mpeg2_yuv420p_pictures(&frames, w, h, aspect, 4, 30, &[0]);
    let total_len: usize = chunks.iter().map(|c| c.bytes.len()).sum();
    let mut out = Vec::with_capacity(total_len);
    for c in chunks {
        out.extend_from_slice(&c.bytes);
    }
    out
}

// ---------------------------------------------------------------------------
// Real input media inspection & MPEG-2 / MP4 / Audio extraction
// ---------------------------------------------------------------------------

fn parse_mpeg2_seq_header(es: &[u8]) -> Option<(u16, u16, DvdAspect, f64)> {
    let pos = es.windows(4).position(|w| w == [0x00, 0x00, 0x01, 0xB3])?;
    if pos + 12 > es.len() {
        return None;
    }
    let b4 = u16::from(es[pos + 4]);
    let b5 = u16::from(es[pos + 5]);
    let b6 = u16::from(es[pos + 6]);
    let mut width = (b4 << 4) | (b5 >> 4);
    let mut height = ((b5 & 0x0F) << 8) | b6;
    let aspect = match es[pos + 7] >> 4 {
        3 => DvdAspect::Ratio16x9,
        _ => DvdAspect::Ratio4x3,
    };
    let mut fps = match es[pos + 7] & 0x0F {
        1 => 24000.0 / 1001.0,
        2 => 24.0,
        3 => 25.0,
        4 => 30000.0 / 1001.0,
        5 => 30.0,
        6 => 50.0,
        7 => 60000.0 / 1001.0,
        8 => 60.0,
        _ => 30000.0 / 1001.0,
    };
    // Check optional Sequence_Extension (0x000001B5, id=1) following sequence header.
    let search_end = (pos + 160).min(es.len());
    if let Some(rel) = es[pos + 12..search_end]
        .windows(4)
        .position(|w| w == [0x00, 0x00, 0x01, 0xB5])
    {
        let ext = pos + 12 + rel;
        if ext + 10 <= es.len() && (es[ext + 4] >> 4) == 1 {
            let w_ext = u16::from(((es[ext + 5] & 0x01) << 1) | (es[ext + 6] >> 7));
            let h_ext = u16::from((es[ext + 6] >> 5) & 0x03);
            width |= w_ext << 12;
            height |= h_ext << 12;
            let fr_n = u32::from((es[ext + 9] >> 5) & 0x03) + 1;
            let fr_d = u32::from(es[ext + 9] & 0x1F) + 1;
            fps = (fps * f64::from(fr_n)) / f64::from(fr_d);
        }
    }
    if width == 0 || height == 0 {
        return None;
    }
    Some((width, height, aspect, fps))
}

/// True iff `(w, h)` is a legal DVD-Video resolution for the declared TV standard (`dvd_fps`: 25=PAL, 30=NTSC).
pub fn is_legal_dvd_resolution(w: u16, h: u16, dvd_fps: u8) -> bool {
    if dvd_fps == 25 {
        matches!((w, h), (720, 576) | (704, 576) | (352, 576) | (352, 288))
    } else {
        matches!((w, h), (720, 480) | (704, 480) | (352, 480) | (352, 240))
    }
}

/// Target Full-D1 legal DVD-Video resolution for the given TV standard (`dvd_fps`: 25=PAL, 30=NTSC).
pub fn legal_dvd_target_size(dvd_fps: u8) -> (u16, u16) {
    if dvd_fps == 25 {
        (720, 576)
    } else {
        (720, 480)
    }
}

fn dvd_ifo_resolution_bits(w: u16, h: u16) -> u16 {
    match (w, h) {
        (720, 480 | 576) => 0b00 << 3,
        (704, 480 | 576) => 0b01 << 3,
        (352, 480 | 576) => 0b10 << 3,
        (352, 240 | 288) => 0b11 << 3,
        _ => 0b00 << 3,
    }
}

/// Split an MPEG-2 video elementary stream into whole picture chunks without ever cutting mid-picture,
/// deriving accurate display-order PTS (from GOP + picture `temporal_reference`) and decode-order DTS.
fn split_mpeg2_es_into_pictures(es: &[u8], fps: f64) -> Vec<Mpeg2PictureChunk> {
    let mut sc_offsets = Vec::new();
    let mut i = 0usize;
    while i + 4 <= es.len() {
        if es[i] == 0x00 && es[i + 1] == 0x00 && es[i + 2] == 0x01 {
            sc_offsets.push((i, es[i + 3]));
            i += 4;
        } else {
            i += 1;
        }
    }

    // Group leading Sequence (0xB3) / GOP (0xB8) headers with the Picture (0x00) they precede.
    let mut pic_entries: Vec<(usize, usize, bool)> = Vec::new();
    let mut pending_hdr_start: Option<usize> = None;
    let mut saw_gop = false;
    for &(off, code) in &sc_offsets {
        match code {
            0xB3 | 0xB8 => {
                if pending_hdr_start.is_none() {
                    pending_hdr_start = Some(off);
                }
                if code == 0xB8 {
                    saw_gop = true;
                }
            }
            0x00 => {
                let start = pending_hdr_start.take().unwrap_or(off);
                pic_entries.push((start, off, saw_gop));
                saw_gop = false;
            }
            _ => {}
        }
    }

    if pic_entries.is_empty() {
        return vec![Mpeg2PictureChunk {
            bytes: es.to_vec(),
            pts_ms: 0,
            dts_ms: 0,
            duration_ms: 33,
        }];
    }

    let safe_fps = if fps > 1.0 { fps } else { 29.97 };
    let mut chunks = Vec::with_capacity(pic_entries.len());
    let mut gop_base = 0usize;
    let mut prev_has_reorder = false;

    // Detect if any picture carries B-frame reordering (`temporal_reference` != gop index).
    let mut display_indices = Vec::with_capacity(pic_entries.len());
    for (idx, &(_, pic_off, is_gop)) in pic_entries.iter().enumerate() {
        if is_gop {
            gop_base = idx;
        }
        let tref = if pic_off + 6 <= es.len() {
            ((usize::from(es[pic_off + 4]) << 2) | (usize::from(es[pic_off + 5]) >> 6)) & 0x3FF
        } else {
            idx - gop_base
        };
        if gop_base + tref != idx {
            prev_has_reorder = true;
        }
        display_indices.push(gop_base + tref);
    }

    // When B-frame reordering is present, add a 1-frame presentation delay so PTS >= DTS always holds.
    let reorder_shift = if prev_has_reorder { 1usize } else { 0usize };

    for (idx, &(start, _, _)) in pic_entries.iter().enumerate() {
        let end = pic_entries.get(idx + 1).map_or(es.len(), |p| p.0);
        let disp_idx = display_indices[idx] + reorder_shift;
        let pts_ms = (((disp_idx as f64) * 1000.0) / safe_fps).round() as u64;
        let dts_ms = (((idx as f64) * 1000.0) / safe_fps).round() as u64;
        let next_ms = ((((disp_idx + 1) as f64) * 1000.0) / safe_fps).round() as u64;
        chunks.push(Mpeg2PictureChunk {
            bytes: es[start..end].to_vec(),
            pts_ms,
            dts_ms: dts_ms.min(pts_ms),
            duration_ms: next_ms.saturating_sub(pts_ms).max(1),
        });
    }
    chunks
}

/// Parse the payload start offset inside a PES packet body (`bytes[pos + 6 .. payload_end]`),
/// handling BOTH ISO/IEC 13818-1 MPEG-2 PES headers and ISO/IEC 11172-1 MPEG-1 PES headers.
fn parse_ps_pes_payload_offset(body: &[u8]) -> Option<usize> {
    let first = *body.first()?;
    if (first & 0xC0) == 0x80 {
        // MPEG-2 PES header: 2 flag bytes + 1 header_data_length byte + optional header bytes.
        if body.len() < 3 {
            return None;
        }
        let end = 3 + usize::from(body[2]);
        if end <= body.len() {
            Some(end)
        } else {
            None
        }
    } else {
        // MPEG-1 PES header: stuffing 0xFF bytes, optional 2-byte STD buffer (01xxxxxx),
        // then PTS (0010xxxx = 5B), PTS+DTS (0011xxxx = 10B), or no timestamp (0x0F = 1B).
        let mut i = 0usize;
        while i < body.len() && body[i] == 0xFF {
            i += 1;
        }
        if i + 2 <= body.len() && (body[i] & 0xC0) == 0x40 {
            i += 2;
        }
        let tag = *body.get(i)?;
        let end = match tag >> 4 {
            0b0010 => i + 5,
            0b0011 => i + 10,
            _ if tag == 0x0F => i + 1,
            _ => return None,
        };
        if end <= body.len() {
            Some(end)
        } else {
            None
        }
    }
}

/// Demux video & audio elementary streams from an MPEG-1 or MPEG-2 Program Stream (`.mpg`/`.vob`).
fn demux_mpeg2_ps(
    bytes: &[u8],
) -> Result<(Vec<u8>, Option<(DvdAudioCoding, Vec<u8>, u8)>), String> {
    if bytes.len() < 12 || !bytes.windows(4).any(|w| w == [0x00, 0x00, 0x01, 0xBA]) {
        return Err(
            "Not a valid MPEG-2 Program Stream (missing 0x000001BA pack header)".to_owned(),
        );
    }
    let mut video_es = Vec::new();
    let mut audio_es = Vec::new();
    let mut audio_coding = None;
    let mut selected_video_id: Option<u8> = None;
    let mut selected_audio_id: Option<(u8, Option<u8>)> = None;
    let mut pos = 0usize;

    while pos + 4 <= bytes.len() {
        if bytes[pos..pos + 3] != [0x00, 0x00, 0x01] {
            pos += 1;
            continue;
        }
        let code = bytes[pos + 3];
        if code == 0xBA {
            if pos + 5 > bytes.len() {
                break;
            }
            if bytes[pos + 4] & 0xC0 == 0x40 {
                // MPEG-2 pack header (14 bytes + pack_stuffing_length)
                if pos + 14 > bytes.len() {
                    break;
                }
                let stuff = (bytes[pos + 13] & 0x07) as usize;
                pos += 14 + stuff;
            } else if bytes[pos + 4] & 0xF0 == 0x20 {
                // MPEG-1 pack header (12 bytes)
                if pos + 12 > bytes.len() {
                    break;
                }
                pos += 12;
            } else {
                pos += 4;
            }
            continue;
        }
        if code == 0xB9 {
            break;
        }
        if !matches!(code, 0xBB..=0xFF) || pos + 6 > bytes.len() {
            pos += 4;
            continue;
        }
        let pes_len = u16::from_be_bytes([bytes[pos + 4], bytes[pos + 5]]) as usize;
        let payload_end = if pes_len == 0 {
            if (0xE0..=0xEF).contains(&code) {
                // Unbounded video PES packet: scan until the next Program Stream packet header.
                let mut scan = pos + 6;
                while scan + 4 <= bytes.len() {
                    if bytes[scan..scan + 3] == [0x00, 0x00, 0x01]
                        && matches!(bytes[scan + 3], 0xB9..=0xFF)
                    {
                        break;
                    }
                    scan += 1;
                }
                scan.min(bytes.len())
            } else {
                pos += 6;
                continue;
            }
        } else {
            (pos + 6 + pes_len).min(bytes.len())
        };

        if matches!(code, 0xE0..=0xEF | 0xC0..=0xDF | 0xBD) && pos + 7 <= payload_end {
            let body = &bytes[pos + 6..payload_end];
            if let Some(rel_start) = parse_ps_pes_payload_offset(body) {
                let data = &body[rel_start..];
                if !data.is_empty() {
                    if (0xE0..=0xEF).contains(&code) {
                        let wanted = *selected_video_id.get_or_insert(code);
                        if code == wanted {
                            video_es.extend_from_slice(data);
                        }
                    } else if (0xC0..=0xDF).contains(&code) {
                        let key = (code, None);
                        let wanted = *selected_audio_id.get_or_insert(key);
                        if key == wanted {
                            audio_coding = Some(DvdAudioCoding::MpegAudio);
                            audio_es.extend_from_slice(data);
                        }
                    } else if code == 0xBD {
                        let sub = data[0];
                        if (0x80..=0x87).contains(&sub) && data.len() > 4 {
                            let key = (code, Some(sub));
                            let wanted = *selected_audio_id.get_or_insert(key);
                            if key == wanted {
                                audio_coding = Some(DvdAudioCoding::Ac3);
                                audio_es.extend_from_slice(&data[4..]);
                            }
                        } else if (0xA0..=0xA7).contains(&sub) && data.len() > 7 {
                            let key = (code, Some(sub));
                            let wanted = *selected_audio_id.get_or_insert(key);
                            if key == wanted {
                                audio_coding = Some(DvdAudioCoding::Lpcm48k16);
                                audio_es.extend_from_slice(&data[7..]);
                            }
                        }
                    }
                }
            }
        }
        pos = payload_end;
    }

    if video_es.is_empty() {
        return Err("MPEG-2 Program Stream contains no video elementary stream".to_owned());
    }
    let audio = audio_coding
        .filter(|_| !audio_es.is_empty())
        .map(|c| (c, audio_es, 2u8));
    Ok((video_es, audio))
}

fn pcm_to_dvd_lpcm_be16(pcm: &DecodedPcm) -> Result<(DvdAudioCoding, Vec<u8>, u8), String> {
    let stereo_48k = resample_to_stereo(pcm, 48_000);
    if stereo_48k.is_empty() {
        return Err("Audio track resampled to zero 48 kHz frames".to_owned());
    }
    let mut lpcm = Vec::with_capacity(stereo_48k.len() * 4);
    for &[l, r] in &stereo_48k {
        let li = (f64::from(l) * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
        let ri = (f64::from(r) * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
        lpcm.extend_from_slice(&li.to_be_bytes());
        lpcm.extend_from_slice(&ri.to_be_bytes());
    }
    Ok((DvdAudioCoding::Lpcm48k16, lpcm, 2))
}

fn prepare_audio_source(path: &Path) -> Result<(DvdAudioCoding, Vec<u8>, u8), String> {
    let bytes =
        fs::read(path).map_err(|e| format!("Cannot read audio source {}: {e}", path.display()))?;
    if bytes.is_empty() {
        return Err(format!("Audio source {} is empty", path.display()));
    }
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "mp3" {
        let (_, _, _, _, clean_frames) = super::mp3_cd::verify_mp3_bytes(&bytes)
            .map_err(|e| format!("Invalid DVD MP3 audio source {}: {e}", path.display()))?;
        let pcm = super::mp3_dec::decode_mp3_bytes(clean_frames, path)
            .map_err(|e| format!("Unsupported DVD MP3 audio source {} ({e})", path.display()))?;
        return pcm_to_dvd_lpcm_be16(&pcm);
    }
    if bytes.len() >= 8 && bytes[0] == 0x0B && bytes[1] == 0x77 {
        let frames = ac3::split_syncframes(&bytes).frames;
        let synced_bytes: usize = frames.iter().map(Vec::len).sum();
        if frames.is_empty() || synced_bytes != bytes.len() {
            return Err(format!(
                "AC-3 audio {} contains invalid or truncated syncframes",
                path.display()
            ));
        }
        return Ok((DvdAudioCoding::Ac3, bytes, 2));
    }
    let pcm = decode_audio_file(path)
        .map_err(|e| format!("Unsupported DVD audio source {} ({e})", path.display()))?;
    pcm_to_dvd_lpcm_be16(&pcm)
}

fn select_mpeg2_fps_code(fps_num: u32, fps_den: u32) -> (u8, u32, u8) {
    let fps = f64::from(fps_num.max(1)) / f64::from(fps_den.max(1));
    let candidates: [(u8, f64, u32, u8); 8] = [
        (1, 24000.0 / 1001.0, 24, 30),
        (2, 24.0, 24, 30),
        (3, 25.0, 25, 25),
        (4, 30000.0 / 1001.0, 30, 30),
        (5, 30.0, 30, 30),
        (6, 50.0, 50, 25),
        (7, 60000.0 / 1001.0, 60, 30),
        (8, 60.0, 60, 30),
    ];
    let mut best = (4u8, 30u32, 30u8);
    let mut best_diff = f64::MAX;
    for (code, rate, nom, dvd_fps) in candidates {
        let d = (fps - rate).abs();
        if d < best_diff {
            best_diff = d;
            best = (code, nom, dvd_fps);
        }
    }
    best
}

fn validate_chapters(
    raw: &[DvdChapterSpec],
    duration_ms: u64,
) -> Result<Vec<DvdChapterSpec>, String> {
    if raw.is_empty() {
        return Ok(vec![DvdChapterSpec {
            start_ms: 0,
            title: "Chapter 1".to_owned(),
        }]);
    }
    if raw.len() > 99 {
        return Err(format!(
            "DVD-Video supports at most 99 chapters per title (got {})",
            raw.len()
        ));
    }
    for (idx, ch) in raw.iter().enumerate() {
        if idx > 0 && ch.start_ms <= raw[idx - 1].start_ms {
            return Err(format!(
                "Chapter {} start_ms ({}) must be strictly greater than previous chapter start_ms ({})",
                idx + 1,
                ch.start_ms,
                raw[idx - 1].start_ms
            ));
        }
        if ch.start_ms > 0 && ch.start_ms >= duration_ms {
            return Err(format!(
                "Chapter {} start_ms ({}) is at or beyond media duration ({duration_ms} ms)",
                idx + 1,
                ch.start_ms
            ));
        }
    }
    Ok(raw.to_vec())
}

fn find_nearest_picture_index(
    pictures: &[Mpeg2PictureChunk],
    target_ms: u64,
    min_idx: usize,
) -> usize {
    if target_ms == 0 || pictures.is_empty() {
        return min_idx.min(pictures.len().saturating_sub(1));
    }
    let mut best_idx = min_idx.min(pictures.len() - 1);
    let mut best_diff = u64::MAX;
    for (idx, pic) in pictures.iter().enumerate().skip(best_idx) {
        let d = pic.pts_ms.abs_diff(target_ms);
        if d < best_diff {
            best_diff = d;
            best_idx = idx;
        }
    }
    best_idx
}

/// Conform a decoded MPEG-2 elementary stream whose resolution is not a legal DVD-Video
/// resolution by decoding, bicubic-rescaling to Full-D1 NTSC (`720x480`) or PAL (`720x576`),
/// and re-encoding to DVD-compliant MPEG-2.
fn conform_mpeg2_es_to_legal_dvd(
    es: &[u8],
    src_w: u16,
    src_h: u16,
    aspect: DvdAspect,
    fps: f64,
    chapters: &[DvdChapterSpec],
) -> Result<(Vec<Mpeg2PictureChunk>, u16, u16, u8, u64), String> {
    let dfps = if (fps - 25.0).abs() < 0.6 || (fps - 50.0).abs() < 0.6 {
        25u8
    } else {
        30u8
    };
    if is_legal_dvd_resolution(src_w, src_h, dfps) {
        let pics = split_mpeg2_es_into_pictures(es, fps);
        let dur = pics
            .iter()
            .map(|p| p.pts_ms + p.duration_ms)
            .max()
            .unwrap_or(1000)
            .max(1);
        return Ok((pics, src_w, src_h, dfps, dur));
    }

    let decoded = mpeg2::decode_mpeg2(es)
        .map_err(|e| format!("Cannot decode non-DVD-resolution MPEG-2 ({src_w}x{src_h}): {e}"))?;
    if decoded.is_empty() {
        return Err("MPEG-2 video source decoded zero frames".to_owned());
    }
    let (target_w, target_h) = legal_dvd_target_size(dfps);
    let safe_fps = if fps > 1.0 { fps } else { f64::from(dfps) };
    let (fps_code, fps_nom, _) =
        select_mpeg2_fps_code((safe_fps * 100_100.0).round() as u32, 100_100);
    let topo = super::active_compute_topology();
    let dw = usize::from(target_w);
    let dh = usize::from(target_h);

    let scaled: Vec<DecodedMp4VideoFrame> = decoded
        .into_iter()
        .enumerate()
        .map(|(idx, f)| {
            let sw = f.width;
            let sh = f.height;
            let (y, u, v) = if sw == dw && sh == dh {
                (f.y, f.cb, f.cr)
            } else {
                rescale_yuv420p(
                    &topo,
                    Resampler::Bicubic,
                    &f.y,
                    &f.cb,
                    &f.cr,
                    sw,
                    sh,
                    dw,
                    dh,
                )
            };
            let pts_ms = (((idx as f64) * 1000.0) / safe_fps).round() as u64;
            let next_ms = ((((idx + 1) as f64) * 1000.0) / safe_fps).round() as u64;
            DecodedMp4VideoFrame {
                y,
                u,
                v,
                pts_ms,
                duration_ms: next_ms.saturating_sub(pts_ms).max(1),
            }
        })
        .collect();

    if !luma_planes_have_non_constant_signal(scaled.iter().map(|f| f.y.as_slice())) {
        return Err(
            "DVD VOB video verification failed: decoded frames contain synthetic constant-value luma"
                .to_owned(),
        );
    }

    let dur_ms = scaled
        .last()
        .map_or(1000, |f| (f.pts_ms + f.duration_ms).max(1));
    let chapters_checked = validate_chapters(chapters, dur_ms)?;
    let mut entry_frames = vec![0usize];
    let mut min_f = 0usize;
    for ch in &chapters_checked {
        let mut best = min_f.min(scaled.len() - 1);
        let mut best_d = u64::MAX;
        for (i, f) in scaled.iter().enumerate().skip(best) {
            let d = f.pts_ms.abs_diff(ch.start_ms);
            if d < best_d {
                best_d = d;
                best = i;
            }
        }
        entry_frames.push(best);
        min_f = (best + 1).min(scaled.len() - 1);
    }

    let pics = encode_mpeg2_yuv420p_pictures(
        &scaled,
        target_w,
        target_h,
        aspect,
        fps_code,
        fps_nom,
        &entry_frames,
    );
    if pics.len() != scaled.len() {
        return Err(format!(
            "Conformed DVD MPEG-2 frame count mismatch: input {} frames, encoded {}",
            scaled.len(),
            pics.len()
        ));
    }
    let recon0 = mpeg2::decode_mpeg2(&pics[0].bytes)
        .map_err(|e| format!("Conformed DVD MPEG-2 verification decode failed: {e}"))?;
    let first_recon = recon0
        .first()
        .ok_or_else(|| "Conformed DVD MPEG-2 frame 0 decoded zero frames".to_owned())?;
    let psnr0 = compute_psnr_db(&scaled[0].y, &first_recon.y);
    if psnr0 < 28.0 {
        return Err(format!(
            "Conformed DVD MPEG-2 fidelity check failed: frame 0 luma PSNR {psnr0:.2} dB < 28.0 dB"
        ));
    }

    Ok((pics, target_w, target_h, dfps, dur_ms))
}

fn sniff_dvd_source_prefix(path: &Path, max_bytes: usize) -> Result<Vec<u8>, String> {
    let mut f = File::open(path)
        .map_err(|e| format!("Cannot read video source {}: {e}", path.display()))?;
    let mut buf = vec![0u8; max_bytes];
    let n = f
        .read(&mut buf)
        .map_err(|e| format!("Cannot read video source {}: {e}", path.display()))?;
    buf.truncate(n);
    Ok(buf)
}

fn prepare_non_mp4_media(spec: &DvdAuthorSpec) -> Result<PreparedMedia, String> {
    let bytes = fs::read(&spec.source_video).map_err(|e| {
        format!(
            "Cannot read video source {}: {e}",
            spec.source_video.display()
        )
    })?;
    if bytes.is_empty() {
        return Err(format!(
            "Video source {} is empty",
            spec.source_video.display()
        ));
    }

    let (pictures, mut audio_es, width, height, aspect, dvd_fps, duration_ms) = if bytes
        .windows(4)
        .take(64)
        .any(|w| w == [0x00, 0x00, 0x01, 0xBA])
    {
        let (ves, aes) = demux_mpeg2_ps(&bytes)?;
        let (w, h, asp, fps) = parse_mpeg2_seq_header(&ves)
            .ok_or("MPEG-2 Program Stream missing valid video sequence header")?;
        let (pics, out_w, out_h, dfps, dur) =
            conform_mpeg2_es_to_legal_dvd(&ves, w, h, asp, fps, &spec.chapters)?;
        (pics, aes, out_w, out_h, asp, dfps, dur)
    } else if let Some((w, h, asp, fps)) = parse_mpeg2_seq_header(&bytes) {
        let (pics, out_w, out_h, dfps, dur) =
            conform_mpeg2_es_to_legal_dvd(&bytes, w, h, asp, fps, &spec.chapters)?;
        (pics, None, out_w, out_h, asp, dfps, dur)
    } else {
        return Err(format!(
            "Unsupported DVD video source {} (expected MPEG-2 .m2v/.mpg/.vob or .mp4)",
            spec.source_video.display()
        ));
    };

    if let Some(ref audio_path) = spec.source_audio {
        audio_es = Some(prepare_audio_source(audio_path)?);
    }

    Ok(PreparedMedia {
        pictures,
        width,
        height,
        aspect,
        dvd_fps,
        duration_ms,
        audio_es,
    })
}

// ---------------------------------------------------------------------------
// DVD-Video Pack, NAV Pack (PCI/DSI), PES, SPU, and IFO builders
// ---------------------------------------------------------------------------

fn write_pack_header(dst: &mut [u8], scr_90k: u64) {
    dst[0..4].copy_from_slice(&[0x00, 0x00, 0x01, 0xBA]);
    let s = scr_90k & ((1u64 << 33) - 1);
    dst[4] = 0x44 | (((s >> 30) as u8 & 0x07) << 3) | ((s >> 28) as u8 & 0x03);
    dst[5] = (s >> 20) as u8;
    dst[6] = (((s >> 15) as u8 & 0x1F) << 3) | 0x04 | ((s >> 13) as u8 & 0x03);
    dst[7] = (s >> 5) as u8;
    dst[8] = (((s as u8) & 0x1F) << 3) | 0x04;
    dst[9] = 0x01; // SCR ext = 0, marker = 1
                   // Program mux rate = 25200 (10.08 Mbps DVD-Video standard)
    dst[10] = 0x01;
    dst[11] = 0x89;
    dst[12] = 0xC3;
    dst[13] = 0xF8; // stuffing length = 0
}

fn encode_ts(dst: &mut [u8], prefix: u8, ts_90k: u64) {
    let p = ts_90k & ((1u64 << 33) - 1);
    dst[0] = (prefix & 0xF0) | 0x01 | (((p >> 30) as u8 & 0x07) << 1);
    dst[1] = (p >> 22) as u8;
    dst[2] = (((p >> 15) as u8 & 0x7F) << 1) | 0x01;
    dst[3] = (p >> 7) as u8;
    dst[4] = (((p as u8) & 0x7F) << 1) | 0x01;
}

fn to_bcd(v: u8) -> u8 {
    ((v / 10) << 4) | (v % 10)
}

fn encode_dvd_time_frames(total_frames: u64, dvd_fps: u8) -> [u8; 4] {
    let fps: u64 = if dvd_fps == 25 { 25 } else { 30 };
    let fps_flag: u8 = if dvd_fps == 25 { 0x40 } else { 0xC0 };
    let total_secs = total_frames / fps;
    let h = ((total_secs / 3600) % 99) as u8;
    let m = ((total_secs / 60) % 60) as u8;
    let s = (total_secs % 60) as u8;
    let f = (total_frames % fps) as u8;
    [to_bcd(h), to_bcd(m), to_bcd(s), fps_flag | to_bcd(f)]
}

fn encode_dvd_time_ms(ms: u64, dvd_fps: u8) -> [u8; 4] {
    let fps: u64 = if dvd_fps == 25 { 25 } else { 30 };
    let frames = (ms * fps + 500) / 1000;
    encode_dvd_time_frames(frames, dvd_fps)
}

#[allow(clippy::too_many_arguments)]
fn build_nav_pack(
    lbn: u32,
    vobu_start_pts: u32,
    vobu_end_pts: u32,
    vobu_ea_sectors: u32,
    vob_id: u16,
    cell_id: u8,
    cell_elapsed_ms: u64,
    dvd_fps: u8,
    menu_buttons: Option<u8>,
) -> [u8; SECTOR_SIZE] {
    let mut s = [0u8; SECTOR_SIZE];
    write_pack_header(&mut s, u64::from(vobu_start_pts).saturating_sub(900));

    // System Header (0x000001BB, length 18, offsets 14..38)
    s[14..18].copy_from_slice(&[0x00, 0x00, 0x01, 0xBB]);
    s[18..20].copy_from_slice(&18u16.to_be_bytes());
    s[20..26].copy_from_slice(&[0x80, 0xC4, 0xE1, 0x04, 0xE1, 0x7F]);
    s[26..38].copy_from_slice(&[
        0xB9, 0xE0, 0xE8, 0xB8, 0xC0, 0x20, 0xBD, 0xE0, 0x3A, 0xBF, 0xE0, 0x02,
    ]);

    // PCI Packet: Private Stream 2 (0x000001BF, length 980, substream 0x00) at offset 38..1024
    s[38..42].copy_from_slice(&[0x00, 0x00, 0x01, 0xBF]);
    s[42..44].copy_from_slice(&980u16.to_be_bytes());
    s[44] = 0x00; // PCI substream ID
    let pci = 45;
    s[pci..pci + 4].copy_from_slice(&lbn.to_be_bytes()); // nv_pck_lbn
    s[pci + 12..pci + 16].copy_from_slice(&vobu_start_pts.to_be_bytes());
    s[pci + 16..pci + 20].copy_from_slice(&vobu_end_pts.to_be_bytes());
    s[pci + 24..pci + 28].copy_from_slice(&encode_dvd_time_ms(cell_elapsed_ms, dvd_fps));

    // Highlight Information (HLI) inside PCI at pci + 0x5E (offset 139) for menu VOBs.
    if let Some(count) = menu_buttons {
        let hli = pci + 0x5E;
        s[hli..hli + 2].copy_from_slice(&1u16.to_be_bytes()); // hli_ss = new highlight
        s[hli + 2..hli + 6].copy_from_slice(&vobu_start_pts.to_be_bytes());
        s[hli + 6..hli + 10].copy_from_slice(&0xFFFF_FFFFu32.to_be_bytes()); // still
        s[hli + 10..hli + 14].copy_from_slice(&0xFFFF_FFFFu32.to_be_bytes());
        s[hli + 14] = 0x10; // 1 button group (4:3/16:9)
        s[hli + 16] = 1; // btn_ofn
        s[hli + 17] = count; // btn_ns
        s[hli + 18] = count; // nsl_btn_ns
        s[hli + 20] = 0; // fosl_btnn
        s[hli + 21] = 0; // foac_btnn

        let col = hli + 22;
        s[col..col + 4].copy_from_slice(&[0x12, 0x30, 0xFF, 0xF0]);
        s[col + 4..col + 8].copy_from_slice(&[0x23, 0x10, 0xFF, 0xF0]);

        let btn_base = hli + 46;
        for i in 0..count {
            let b = btn_base + usize::from(i) * 18;
            if b + 18 > 1024 {
                break;
            }
            let x1: u16 = 72;
            let x2: u16 = 648;
            let y1: u16 = 136 + u16::from(i) * 32;
            let y2: u16 = (y1 + 26).min(if dvd_fps == 25 { 560 } else { 468 });
            let w0 = (1u32 << 22) | ((u32::from(x1) & 0x3FF) << 12) | (u32::from(x2) & 0x3FF);
            let w1 = ((u32::from(y1) & 0x3FF) << 12) | (u32::from(y2) & 0x3FF);
            s[b] = (w0 >> 16) as u8;
            s[b + 1] = (w0 >> 8) as u8;
            s[b + 2] = w0 as u8;
            s[b + 3] = (w1 >> 16) as u8;
            s[b + 4] = (w1 >> 8) as u8;
            s[b + 5] = w1 as u8;
            let up = if i == 0 { count } else { i };
            let down = if i + 1 == count { 1 } else { i + 2 };
            s[b + 6] = up & 0x3F;
            s[b + 7] = down & 0x3F;
            s[b + 8] = i + 1;
            s[b + 9] = i + 1;
            // DVD-Video VM JumpVTS_PTT (0x30 0x05):
            //   bytes 2..3 (lower 10 bits) = pttn (1-based chapter number)
            //   byte 4 (lower 7 bits)      = vtsn (1-based VTS number = 1)
            //   byte 5 (lower 7 bits)      = vts_ttn (1-based title within VTS = 1)
            s[b + 10..b + 18].copy_from_slice(&[0x30, 0x05, 0x00, i + 1, 0x01, 0x01, 0x00, 0x00]);
        }
    }

    // DSI Packet: Private Stream 2 (0x000001BF, length 1018, substream 0x01) at offset 1024..2048
    s[1024..1028].copy_from_slice(&[0x00, 0x00, 0x01, 0xBF]);
    s[1028..1030].copy_from_slice(&1018u16.to_be_bytes());
    s[1030] = 0x01; // DSI substream ID
    let dsi = 1031;
    s[dsi..dsi + 4].copy_from_slice(&vobu_start_pts.to_be_bytes()); // nv_pck_scr
    s[dsi + 4..dsi + 8].copy_from_slice(&lbn.to_be_bytes()); // nv_pck_lbn
    s[dsi + 8..dsi + 12].copy_from_slice(&vobu_ea_sectors.to_be_bytes()); // vobu_ea
    s[dsi + 24..dsi + 26].copy_from_slice(&vob_id.to_be_bytes()); // vobu_vob_idn
    s[dsi + 27] = cell_id; // vobu_c_idn
    s[dsi + 28..dsi + 32].copy_from_slice(&encode_dvd_time_ms(cell_elapsed_ms, dvd_fps));

    s
}

/// Build one 2048-byte DVD PES pack sector carrying video, audio, or subpicture bytes,
/// padded cleanly to 2048 bytes with a Padding Stream (`0x000001BE`) when needed.
fn build_pes_sector(
    scr_90k: u64,
    stream_id: u8,
    pts_dts: Option<(u64, Option<u64>)>,
    sub_header: &[u8],
    payload: &[u8],
) -> [u8; SECTOR_SIZE] {
    let mut s = [0u8; SECTOR_SIZE];
    write_pack_header(&mut s, scr_90k);

    let (ts_flags, ts_len) = match pts_dts {
        Some((pts, Some(dts))) if dts < pts => (0xC0u8, 10usize),
        Some(_) => (0x80u8, 5usize),
        None => (0x00u8, 0usize),
    };
    let pes_hdr_total = 9 + ts_len;
    let total_data = sub_header.len() + payload.len();
    let pes_body_len = 3 + ts_len + total_data;

    let mut pos = 14usize;
    s[pos..pos + 3].copy_from_slice(&[0x00, 0x00, 0x01]);
    s[pos + 3] = stream_id;
    s[pos + 4..pos + 6].copy_from_slice(&(pes_body_len as u16).to_be_bytes());
    s[pos + 6] = 0x81; // MPEG-2 PES, unscrambled (bits 5..4 = 00)
    s[pos + 7] = ts_flags;
    s[pos + 8] = ts_len as u8;
    match pts_dts {
        Some((pts, Some(dts))) if dts < pts => {
            encode_ts(&mut s[pos + 9..pos + 14], 0x30, pts);
            encode_ts(&mut s[pos + 14..pos + 19], 0x10, dts);
        }
        Some((pts, _)) => {
            encode_ts(&mut s[pos + 9..pos + 14], 0x20, pts);
        }
        None => {}
    }
    pos += pes_hdr_total;
    s[pos..pos + sub_header.len()].copy_from_slice(sub_header);
    pos += sub_header.len();
    s[pos..pos + payload.len()].copy_from_slice(payload);
    pos += payload.len();

    let rem = SECTOR_SIZE - pos;
    if rem >= 6 {
        s[pos..pos + 4].copy_from_slice(&[0x00, 0x00, 0x01, 0xBE]);
        let pad_len = (rem - 6) as u16;
        s[pos + 4..pos + 6].copy_from_slice(&pad_len.to_be_bytes());
        s[pos + 6..SECTOR_SIZE].fill(0xFF);
    } else if rem > 0 {
        let extra = rem;
        let data_start = 14 + pes_hdr_total;
        s.copy_within(data_start..pos, data_start + extra);
        s[data_start..data_start + extra].fill(0xFF);
        s[14 + 8] = (ts_len + extra) as u8;
        let new_pes_len = (pes_body_len + extra) as u16;
        s[14 + 4..14 + 6].copy_from_slice(&new_pes_len.to_be_bytes());
    }

    s
}

/// Build a valid DVD Subpicture Unit (SPU) for a chapter menu highlight overlay.
fn build_menu_spu_packet() -> Vec<u8> {
    let mut spu = vec![0u8; 4];
    let top_field_off = spu.len() as u16;
    for _ in 0..8 {
        spu.extend_from_slice(&[0x01, 0x01]);
    }
    let bot_field_off = spu.len() as u16;
    for _ in 0..8 {
        spu.extend_from_slice(&[0x01, 0x01]);
    }
    let dcsqt_off = spu.len() as u16;
    spu.extend_from_slice(&0u16.to_be_bytes());
    spu.extend_from_slice(&dcsqt_off.to_be_bytes());
    spu.push(0x00);
    spu.extend_from_slice(&[0x03, 0x12, 0x30]);
    spu.extend_from_slice(&[0x04, 0xFF, 0xF0]);
    spu.extend_from_slice(&[0x05, 0x05, 0x00, 0x8F, 0x05, 0x00, 0x5F]);
    spu.push(0x06);
    spu.extend_from_slice(&top_field_off.to_be_bytes());
    spu.extend_from_slice(&bot_field_off.to_be_bytes());
    spu.push(0xFF);
    if spu.len() % 2 != 0 {
        spu.push(0xFF);
    }
    let total = spu.len() as u16;
    spu[0..2].copy_from_slice(&total.to_be_bytes());
    spu[2..4].copy_from_slice(&dcsqt_off.to_be_bytes());
    spu
}

/// Clean built-in 8x8 monochrome bitmap font for DVD menu title and chapter text rasterization.
fn menu_glyph_8x8(ch: char) -> [u8; 8] {
    match ch.to_ascii_uppercase() {
        ' ' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        '!' => [0x18, 0x18, 0x18, 0x18, 0x18, 0x00, 0x18, 0x00],
        '"' => [0x66, 0x66, 0x24, 0x00, 0x00, 0x00, 0x00, 0x00],
        '#' => [0x36, 0x36, 0x7F, 0x36, 0x7F, 0x36, 0x36, 0x00],
        '&' => [0x38, 0x6C, 0x38, 0x76, 0xDC, 0xCC, 0x76, 0x00],
        '\'' => [0x18, 0x18, 0x30, 0x00, 0x00, 0x00, 0x00, 0x00],
        '(' => [0x0C, 0x18, 0x30, 0x30, 0x30, 0x18, 0x0C, 0x00],
        ')' => [0x30, 0x18, 0x0C, 0x0C, 0x0C, 0x18, 0x30, 0x00],
        '+' => [0x00, 0x18, 0x18, 0x7E, 0x18, 0x18, 0x00, 0x00],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x30],
        '-' => [0x00, 0x00, 0x00, 0x7E, 0x00, 0x00, 0x00, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x00],
        '/' => [0x06, 0x0C, 0x18, 0x30, 0x60, 0x40, 0x00, 0x00],
        ':' => [0x00, 0x18, 0x18, 0x00, 0x18, 0x18, 0x00, 0x00],
        '?' => [0x3C, 0x66, 0x06, 0x0C, 0x18, 0x00, 0x18, 0x00],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x7E, 0x00],
        '0' => [0x3C, 0x66, 0x6E, 0x76, 0x66, 0x66, 0x3C, 0x00],
        '1' => [0x18, 0x38, 0x18, 0x18, 0x18, 0x18, 0x7E, 0x00],
        '2' => [0x3C, 0x66, 0x06, 0x1C, 0x30, 0x60, 0x7E, 0x00],
        '3' => [0x3C, 0x66, 0x06, 0x1C, 0x06, 0x66, 0x3C, 0x00],
        '4' => [0x0C, 0x1C, 0x3C, 0x6C, 0x7E, 0x0C, 0x0C, 0x00],
        '5' => [0x7E, 0x60, 0x7C, 0x06, 0x06, 0x66, 0x3C, 0x00],
        '6' => [0x1C, 0x30, 0x60, 0x7C, 0x66, 0x66, 0x3C, 0x00],
        '7' => [0x7E, 0x66, 0x0C, 0x18, 0x18, 0x18, 0x18, 0x00],
        '8' => [0x3C, 0x66, 0x66, 0x3C, 0x66, 0x66, 0x3C, 0x00],
        '9' => [0x3C, 0x66, 0x66, 0x3E, 0x06, 0x0C, 0x38, 0x00],
        'A' => [0x18, 0x3C, 0x66, 0x66, 0x7E, 0x66, 0x66, 0x00],
        'B' => [0x7C, 0x66, 0x66, 0x7C, 0x66, 0x66, 0x7C, 0x00],
        'C' => [0x3C, 0x66, 0x60, 0x60, 0x60, 0x66, 0x3C, 0x00],
        'D' => [0x78, 0x6C, 0x66, 0x66, 0x66, 0x6C, 0x78, 0x00],
        'E' => [0x7E, 0x60, 0x60, 0x7C, 0x60, 0x60, 0x7E, 0x00],
        'F' => [0x7E, 0x60, 0x60, 0x7C, 0x60, 0x60, 0x60, 0x00],
        'G' => [0x3C, 0x66, 0x60, 0x6E, 0x66, 0x66, 0x3E, 0x00],
        'H' => [0x66, 0x66, 0x66, 0x7E, 0x66, 0x66, 0x66, 0x00],
        'I' => [0x3C, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00],
        'J' => [0x1E, 0x0C, 0x0C, 0x0C, 0x6C, 0x6C, 0x38, 0x00],
        'K' => [0x66, 0x6C, 0x78, 0x70, 0x78, 0x6C, 0x66, 0x00],
        'L' => [0x60, 0x60, 0x60, 0x60, 0x60, 0x60, 0x7E, 0x00],
        'M' => [0x63, 0x77, 0x7F, 0x6B, 0x63, 0x63, 0x63, 0x00],
        'N' => [0x66, 0x76, 0x7E, 0x7E, 0x6E, 0x66, 0x66, 0x00],
        'O' => [0x3C, 0x66, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x00],
        'P' => [0x7C, 0x66, 0x66, 0x7C, 0x60, 0x60, 0x60, 0x00],
        'Q' => [0x3C, 0x66, 0x66, 0x66, 0x6A, 0x6C, 0x36, 0x00],
        'R' => [0x7C, 0x66, 0x66, 0x7C, 0x6C, 0x66, 0x66, 0x00],
        'S' => [0x3C, 0x66, 0x60, 0x3C, 0x06, 0x66, 0x3C, 0x00],
        'T' => [0x7E, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00],
        'U' => [0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x00],
        'V' => [0x66, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x18, 0x00],
        'W' => [0x63, 0x63, 0x63, 0x6B, 0x7F, 0x77, 0x63, 0x00],
        'X' => [0x66, 0x66, 0x3C, 0x18, 0x3C, 0x66, 0x66, 0x00],
        'Y' => [0x66, 0x66, 0x66, 0x3C, 0x18, 0x18, 0x18, 0x00],
        'Z' => [0x7E, 0x06, 0x0C, 0x18, 0x30, 0x60, 0x7E, 0x00],
        _ => [0x3C, 0x42, 0x5A, 0x5A, 0x42, 0x3C, 0x00, 0x00],
    }
}

fn fill_rect_yuv(
    y: &mut [u8],
    u: &mut [u8],
    v: &mut [u8],
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    rw: usize,
    rh: usize,
    yv: u8,
    uv: u8,
    vv: u8,
) {
    let cw = w / 2;
    let x1 = (x0 + rw).min(w);
    let y1 = (y0 + rh).min(h);
    for py in y0..y1 {
        let row = py * w;
        for px in x0..x1 {
            y[row + px] = yv;
        }
    }
    for cy in (y0 / 2)..(y1.div_ceil(2).min(h / 2)) {
        let crow = cy * cw;
        for cx in (x0 / 2)..(x1.div_ceil(2).min(cw)) {
            u[crow + cx] = uv;
            v[crow + cx] = vv;
        }
    }
}

fn draw_text_yuv(
    y: &mut [u8],
    u: &mut [u8],
    v: &mut [u8],
    w: usize,
    h: usize,
    text: &str,
    x: usize,
    y0: usize,
    scale: usize,
    luma_fg: u8,
    u_fg: u8,
    v_fg: u8,
) {
    let s = scale.max(1);
    let step = 8 * s;
    let cw = w / 2;
    for (ci, ch) in text.chars().enumerate() {
        let gx0 = x + ci * step;
        if gx0 + step > w {
            break;
        }
        let rows = menu_glyph_8x8(ch);
        // Subtle drop shadow (+s/2 offset) for broadcast readability.
        let shadow_off = (s / 2).max(1);
        for (ry, &bits) in rows.iter().enumerate() {
            for rx in 0..8usize {
                if (bits & (0x80 >> rx)) != 0 {
                    for sy in 0..s {
                        let py = y0 + ry * s + sy + shadow_off;
                        if py < h {
                            for sx in 0..s {
                                let px = gx0 + rx * s + sx + shadow_off;
                                if px < w {
                                    y[py * w + px] = 16;
                                }
                            }
                        }
                    }
                }
            }
        }
        for (ry, &bits) in rows.iter().enumerate() {
            for rx in 0..8usize {
                if (bits & (0x80 >> rx)) != 0 {
                    for sy in 0..s {
                        let py = y0 + ry * s + sy;
                        if py < h {
                            for sx in 0..s {
                                let px = gx0 + rx * s + sx;
                                if px < w {
                                    y[py * w + px] = luma_fg;
                                    u[(py / 2) * cw + (px / 2)] = u_fg;
                                    v[(py / 2) * cw + (px / 2)] = v_fg;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

fn render_menu_frame_yuv420p(
    w: usize,
    h: usize,
    menu_title: &str,
    chapters: &[DvdChapterSpec],
) -> DecodedMp4VideoFrame {
    let cw = w / 2;
    let ch = h / 2;
    let mut y = vec![32u8; w * h];
    let mut u = vec![148u8; cw * ch];
    let mut v = vec![118u8; cw * ch];

    // Subtle deep studio vertical gradient background.
    for py in 0..h {
        let y_bg = (26 + (py * 24) / h.max(1)).min(52) as u8;
        let row = py * w;
        for px in 0..w {
            let vignette = if px < 40 || px + 40 >= w { 4u8 } else { 0u8 };
            y[row + px] = y_bg.saturating_sub(vignette).max(18);
        }
    }

    // Header band and crisp gold rule.
    fill_rect_yuv(&mut y, &mut u, &mut v, w, h, 0, 0, w, 108, 22, 152, 114);
    fill_rect_yuv(
        &mut y,
        &mut u,
        &mut v,
        w,
        h,
        64,
        108,
        w - 128,
        3,
        196,
        94,
        152,
    );

    // Centered `menu_title` rendered with built-in 8x8 bitmap font (3x = 24px tall, fallback 2x for long titles).
    let title = if menu_title.trim().is_empty() {
        "MAIN MENU"
    } else {
        menu_title.trim()
    };
    let max_chars_3x = (w - 96) / 24;
    let (title_scale, title_chars) = if title.chars().count() <= max_chars_3x {
        (3usize, title.chars().count())
    } else {
        let max_2x = (w - 96) / 16;
        (2usize, title.chars().count().min(max_2x))
    };
    let title_trimmed: String = title.chars().take(title_chars).collect();
    let title_px_w = title_chars * 8 * title_scale;
    let title_x = (w.saturating_sub(title_px_w)) / 2;
    let title_y = if title_scale == 3 { 42 } else { 46 };
    draw_text_yuv(
        &mut y,
        &mut u,
        &mut v,
        w,
        h,
        &title_trimmed,
        title_x,
        title_y,
        title_scale,
        235,
        128,
        128,
    );

    // Chapter buttons aligned with PCI highlight rectangles (x=72..648, y=136+i*32, h=26).
    for (idx, chap) in chapters.iter().enumerate() {
        let bx = 72usize;
        let by = 136 + idx * 32;
        let bw = 576usize;
        let bh = 26usize;
        if by + bh + 8 > h {
            break;
        }
        // Subtle button plate + left accent pip.
        fill_rect_yuv(&mut y, &mut u, &mut v, w, h, bx, by, bw, bh, 48, 144, 120);
        fill_rect_yuv(&mut y, &mut u, &mut v, w, h, bx, by, 6, bh, 200, 96, 152);
        let label = if chap.title.trim().is_empty() {
            format!("{:02}. CHAPTER {}", idx + 1, idx + 1)
        } else {
            format!("{:02}. {}", idx + 1, chap.title.trim())
        };
        let clipped: String = label.chars().take(33).collect();
        draw_text_yuv(
            &mut y,
            &mut u,
            &mut v,
            w,
            h,
            &clipped,
            bx + 18,
            by + 5,
            2,
            228,
            128,
            128,
        );
    }

    DecodedMp4VideoFrame {
        y,
        u,
        v,
        pts_ms: 0,
        duration_ms: 1000,
    }
}

fn build_menu_vob(
    aspect: DvdAspect,
    dvd_fps: u8,
    menu_title: &str,
    chapters: &[DvdChapterSpec],
) -> Result<Vec<[u8; SECTOR_SIZE]>, String> {
    let max_menu_buttons = if dvd_fps == 25 { 12usize } else { 10usize };
    if chapters.is_empty() || chapters.len() > max_menu_buttons {
        let standard = if dvd_fps == 25 { "PAL" } else { "NTSC" };
        return Err(format!(
            "DVD chapter menu supports 1..={max_menu_buttons} chapter buttons for {standard} video (got {}); reduce chapters or set include_menu to false",
            chapters.len()
        ));
    }
    let (w, h) = legal_dvd_target_size(dvd_fps);
    let (fps_code, fps_nom) = if dvd_fps == 25 {
        (3u8, 25u32)
    } else {
        (4u8, 30u32)
    };
    let button_count = chapters.len() as u8;
    let frame = render_menu_frame_yuv420p(usize::from(w), usize::from(h), menu_title, chapters);
    let chunks = encode_mpeg2_yuv420p_pictures_with_qscale(
        &[frame],
        w,
        h,
        aspect,
        fps_code,
        fps_nom,
        &[0],
        2,
    );
    let still_es = chunks
        .into_iter()
        .next()
        .map(|c| c.bytes)
        .unwrap_or_default();
    let spu = build_menu_spu_packet();

    let max_vid = SECTOR_SIZE - 14 - 19 - 6;
    let vid_chunks: Vec<&[u8]> = still_es.chunks(max_vid).collect();
    let total_sectors = 1 + vid_chunks.len() + 1;
    let mut sectors = Vec::with_capacity(total_sectors);

    sectors.push(build_nav_pack(
        0,
        90_000,
        180_000,
        (total_sectors - 1) as u32,
        1,
        1,
        0,
        dvd_fps,
        Some(button_count),
    ));
    for (i, chunk) in vid_chunks.iter().enumerate() {
        let pts = if i == 0 { Some((90_000, None)) } else { None };
        sectors.push(build_pes_sector(
            90_000 + (i as u64) * 300,
            0xE0,
            pts,
            &[],
            chunk,
        ));
    }
    sectors.push(build_pes_sector(
        90_000 + (vid_chunks.len() as u64) * 300,
        0xBD,
        Some((90_000, None)),
        &[0x20],
        &spu,
    ));
    Ok(sectors)
}

#[derive(Debug, Clone, Copy)]
struct AuthoredCellInfo {
    cell_id: u8,
    first_sector: u32,
    last_sector: u32,
    start_ms: u64,
    duration_ms: u64,
    bcd_frames: u64,
}

enum PreparedDvdAudio {
    Lpcm48k16 {
        raw: Vec<u8>,
    },
    Ac3 {
        frames: Vec<Vec<u8>>,
    },
    MpegAudio {
        frames: Vec<Vec<u8>>,
        sample_rate: u32,
        raw_fallback: Vec<u8>,
    },
}

impl PreparedDvdAudio {
    fn from_tuple(audio_es: &(DvdAudioCoding, Vec<u8>, u8)) -> Self {
        match audio_es.0 {
            DvdAudioCoding::Lpcm48k16 => Self::Lpcm48k16 {
                raw: audio_es.1.clone(),
            },
            DvdAudioCoding::Ac3 => Self::Ac3 {
                frames: ac3::split_syncframes(&audio_es.1).frames,
            },
            DvdAudioCoding::MpegAudio => {
                let split = mp2::split_syncframes(&audio_es.1);
                let sr = split
                    .frames
                    .first()
                    .and_then(|f| mp2::parse_frame_header(f))
                    .map_or(48_000, |info| info.sample_rate.max(1));
                Self::MpegAudio {
                    frames: split.frames,
                    sample_rate: sr,
                    raw_fallback: audio_es.1.clone(),
                }
            }
        }
    }
}

/// Streaming DVD-Video VOB writer emitting 2048-byte packs directly into `VTS_01_1..9.VOB`
/// with automatic 1 GiB DVD-Video VOB file splitting and seek-back NAV pack patching.
struct VobStreamWriter {
    video_ts_dir: PathBuf,
    max_sectors_per_vob: u32,
    files: Vec<(String, PathBuf, File)>,
    total_sectors: u32,
    nav_lbas: Vec<u32>,
}

impl VobStreamWriter {
    fn new(video_ts_dir: PathBuf) -> Self {
        Self {
            video_ts_dir,
            max_sectors_per_vob: (MAX_VOB_BYTES / SECTOR_SIZE) as u32,
            files: Vec::new(),
            total_sectors: 0,
            nav_lbas: Vec::new(),
        }
    }

    fn ensure_file_for_part(&mut self, part_idx: usize) -> Result<usize, String> {
        while self.files.len() <= part_idx {
            let num = self.files.len() + 1;
            if num > 9 {
                return Err(
                    "DVD-Video VTS_01 title VOB exceeds maximum 9-file (~9 GiB) DVD-9 limit"
                        .to_owned(),
                );
            }
            let name = format!("VTS_01_{num}.VOB");
            let path = self.video_ts_dir.join(&name);
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(&path)
                .map_err(|e| format!("Create {}: {e}", path.display()))?;
            self.files.push((name, path, file));
        }
        Ok(part_idx)
    }

    fn write_sector(&mut self, sector: &[u8; SECTOR_SIZE]) -> Result<u32, String> {
        let global_sector = self.total_sectors;
        let part_idx = (global_sector / self.max_sectors_per_vob) as usize;
        let local_sector = global_sector % self.max_sectors_per_vob;
        let idx = self.ensure_file_for_part(part_idx)?;
        let f = &mut self.files[idx].2;
        f.seek(SeekFrom::Start(
            u64::from(local_sector) * SECTOR_SIZE as u64,
        ))
        .map_err(|e| format!("Seek VOB sector {global_sector}: {e}"))?;
        f.write_all(sector)
            .map_err(|e| format!("Write VOB sector {global_sector}: {e}"))?;
        self.total_sectors = self
            .total_sectors
            .checked_add(1)
            .ok_or_else(|| "DVD-Video VOB sector count overflow".to_owned())?;
        Ok(global_sector)
    }

    fn patch_sector(
        &mut self,
        global_sector: u32,
        sector: &[u8; SECTOR_SIZE],
    ) -> Result<(), String> {
        let part_idx = (global_sector / self.max_sectors_per_vob) as usize;
        let local_sector = global_sector % self.max_sectors_per_vob;
        let f = &mut self
            .files
            .get_mut(part_idx)
            .ok_or_else(|| format!("VOB part {part_idx} missing for NAV patch"))?
            .2;
        f.seek(SeekFrom::Start(
            u64::from(local_sector) * SECTOR_SIZE as u64,
        ))
        .map_err(|e| format!("Seek NAV sector {global_sector}: {e}"))?;
        f.write_all(sector)
            .map_err(|e| format!("Patch NAV sector {global_sector}: {e}"))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn write_vobu_span(
        &mut self,
        cell_id: u8,
        span_start_ms: u64,
        span_end_ms: u64,
        total_duration_ms: u64,
        dvd_fps: u8,
        pictures: &[Mpeg2PictureChunk],
        audio: Option<&PreparedDvdAudio>,
    ) -> Result<(u32, u32), String> {
        let max_vid = SECTOR_SIZE - 14 - 19 - 6;
        let max_mpeg_aud = SECTOR_SIZE - 14 - 14 - 6;

        let first_sector = self.write_sector(&[0u8; SECTOR_SIZE])?;
        self.nav_lbas.push(first_sector);
        let start_pts = ((span_start_ms * PTS_HZ) / 1000 + PTS_HZ) as u32;
        let end_pts = ((span_end_ms.max(span_start_ms + 1) * PTS_HZ) / 1000 + PTS_HZ) as u32;

        struct PendingPack<'a> {
            sort_ts: u64,
            seq: usize,
            stream_id: u8,
            pts_dts: Option<(u64, Option<u64>)>,
            sub: [u8; 7],
            sub_len: usize,
            payload: &'a [u8],
        }

        let mut pending: Vec<PendingPack<'_>> = Vec::new();
        let mut seq = 0usize;

        for pic in pictures {
            let pic_pts = (pic.pts_ms * PTS_HZ) / 1000 + PTS_HZ;
            let pic_dts = (pic.dts_ms * PTS_HZ) / 1000 + PTS_HZ;
            let dts_opt = if pic_dts < pic_pts {
                Some(pic_dts)
            } else {
                None
            };
            let sort_ts = pic_dts.min(pic_pts);
            for (ci, chunk) in pic.bytes.chunks(max_vid).enumerate() {
                pending.push(PendingPack {
                    sort_ts,
                    seq,
                    stream_id: 0xE0,
                    pts_dts: if ci == 0 {
                        Some((pic_pts, dts_opt))
                    } else {
                        None
                    },
                    sub: [0u8; 7],
                    sub_len: 0,
                    payload: chunk,
                });
                seq += 1;
            }
        }

        if let Some(aud) = audio {
            match aud {
                PreparedDvdAudio::Lpcm48k16 { raw } => {
                    let total_samples = raw.len() / 4;
                    let s0 = (((u128::from(span_start_ms) * 48_000 + 500) / 1000) as usize)
                        .min(total_samples);
                    let s1 = if span_end_ms >= total_duration_ms {
                        total_samples
                    } else {
                        (((u128::from(span_end_ms) * 48_000 + 500) / 1000) as usize)
                            .min(total_samples)
                    };
                    if s0 < s1 {
                        let mut cur_sample = s0;
                        while cur_sample < s1 {
                            let take_samples = (s1 - cur_sample).min(480);
                            let chunk = &raw[cur_sample * 4..(cur_sample + take_samples) * 4];
                            let lpcm_frames = take_samples.div_ceil(80).clamp(1, 63) as u8;
                            let sub = [0xA0u8, lpcm_frames, 0x00, 0x04, 0x00, 0x01, 0x80];
                            let a_pts = PTS_HZ + ((cur_sample as u64) * PTS_HZ) / 48_000;
                            pending.push(PendingPack {
                                sort_ts: a_pts,
                                seq,
                                stream_id: 0xBD,
                                pts_dts: Some((a_pts, None)),
                                sub,
                                sub_len: 7,
                                payload: chunk,
                            });
                            seq += 1;
                            cur_sample += take_samples;
                        }
                    }
                }
                PreparedDvdAudio::Ac3 { frames } => {
                    let f0 = (((u128::from(span_start_ms) * 48_000) / (1536 * 1000)) as usize)
                        .min(frames.len());
                    let f1 = if span_end_ms >= total_duration_ms {
                        frames.len()
                    } else {
                        (((u128::from(span_end_ms) * 48_000) / (1536 * 1000)) as usize)
                            .min(frames.len())
                    };
                    let max_ac3_pack = SECTOR_SIZE - 14 - 14 - 4 - 6;
                    for (rel_idx, frame) in frames[f0..f1].iter().enumerate() {
                        let frame_idx = f0 + rel_idx;
                        let a_pts = PTS_HZ + (frame_idx as u64) * 2880;
                        for (ci, chunk) in frame.chunks(max_ac3_pack).enumerate() {
                            let (pts_dts, sub4) = if ci == 0 {
                                (Some((a_pts, None)), [0x80u8, 0x01, 0x00, 0x01])
                            } else {
                                (None, [0x80u8, 0x00, 0x00, 0x00])
                            };
                            let mut sub = [0u8; 7];
                            sub[..4].copy_from_slice(&sub4);
                            pending.push(PendingPack {
                                sort_ts: a_pts,
                                seq,
                                stream_id: 0xBD,
                                pts_dts,
                                sub,
                                sub_len: 4,
                                payload: chunk,
                            });
                            seq += 1;
                        }
                    }
                }
                PreparedDvdAudio::MpegAudio {
                    frames,
                    sample_rate,
                    raw_fallback,
                } => {
                    if !frames.is_empty() {
                        let sr_u128 = u128::from((*sample_rate).max(1));
                        let f0 = (((u128::from(span_start_ms) * sr_u128) / (1152 * 1000)) as usize)
                            .min(frames.len());
                        let f1 = if span_end_ms >= total_duration_ms {
                            frames.len()
                        } else {
                            (((u128::from(span_end_ms) * sr_u128) / (1152 * 1000)) as usize)
                                .min(frames.len())
                        };
                        for (rel_idx, frame) in frames[f0..f1].iter().enumerate() {
                            let frame_idx = f0 + rel_idx;
                            let a_pts = PTS_HZ
                                + ((frame_idx as u64) * 1152 * PTS_HZ)
                                    / u64::from((*sample_rate).max(1));
                            for (ci, chunk) in frame.chunks(max_mpeg_aud).enumerate() {
                                pending.push(PendingPack {
                                    sort_ts: a_pts,
                                    seq,
                                    stream_id: 0xC0,
                                    pts_dts: if ci == 0 { Some((a_pts, None)) } else { None },
                                    sub: [0u8; 7],
                                    sub_len: 0,
                                    payload: chunk,
                                });
                                seq += 1;
                            }
                        }
                    } else {
                        let a0 = ((raw_fallback.len() as u128 * u128::from(span_start_ms))
                            / u128::from(total_duration_ms.max(1)))
                            as usize;
                        let a1 = if span_end_ms >= total_duration_ms {
                            raw_fallback.len()
                        } else {
                            ((raw_fallback.len() as u128 * u128::from(span_end_ms))
                                / u128::from(total_duration_ms.max(1)))
                                as usize
                        };
                        if a0 < a1 && a1 <= raw_fallback.len() {
                            for (ai, chunk) in raw_fallback[a0..a1].chunks(max_mpeg_aud).enumerate()
                            {
                                pending.push(PendingPack {
                                    sort_ts: u64::from(start_pts),
                                    seq,
                                    stream_id: 0xC0,
                                    pts_dts: if ai == 0 {
                                        Some((u64::from(start_pts), None))
                                    } else {
                                        None
                                    },
                                    sub: [0u8; 7],
                                    sub_len: 0,
                                    payload: chunk,
                                });
                                seq += 1;
                            }
                        }
                    }
                }
            }
        }

        pending.sort_by_key(|p| (p.sort_ts, p.seq));
        let mut scr = u64::from(start_pts).saturating_sub(750);
        for p in pending {
            let max_scr = p.sort_ts.saturating_sub(90);
            if scr > max_scr {
                scr = max_scr;
            } else if max_scr.saturating_sub(scr) > 45_000 {
                scr = max_scr.saturating_sub(4500);
            }
            let sec = build_pes_sector(scr, p.stream_id, p.pts_dts, &p.sub[..p.sub_len], p.payload);
            self.write_sector(&sec)?;
            scr = scr.saturating_add(146);
        }

        let last_sector = self.total_sectors - 1;
        let nav = build_nav_pack(
            first_sector,
            start_pts,
            end_pts,
            last_sector - first_sector,
            1,
            cell_id,
            span_start_ms,
            dvd_fps,
            None,
        );
        self.patch_sector(first_sector, &nav)?;
        Ok((first_sector, last_sector))
    }

    fn finish(mut self) -> Result<(u32, Vec<u32>, Vec<(String, PathBuf)>), String> {
        let mut out_files = Vec::with_capacity(self.files.len());
        for (name, path, mut file) in self.files.drain(..) {
            file.flush()
                .map_err(|e| format!("Flush {}: {e}", path.display()))?;
            out_files.push((name, path));
        }
        Ok((self.total_sectors, self.nav_lbas, out_files))
    }
}

fn find_nearest_timing_index(timings: &[(u64, u64)], target_ms: u64, min_idx: usize) -> usize {
    if target_ms == 0 || timings.is_empty() {
        return min_idx.min(timings.len().saturating_sub(1));
    }
    let mut best_idx = min_idx.min(timings.len() - 1);
    let mut best_diff = u64::MAX;
    for (idx, &(pts_ms, _)) in timings.iter().enumerate().skip(best_idx) {
        let d = pts_ms.abs_diff(target_ms);
        if d < best_diff {
            best_diff = d;
            best_idx = idx;
        }
    }
    best_idx
}

fn stream_non_mp4_vob_cells(
    media: &PreparedMedia,
    chapters: &[DvdChapterSpec],
    writer: &mut VobStreamWriter,
) -> Result<Vec<AuthoredCellInfo>, String> {
    let num_cells = chapters.len();
    let audio = media.audio_es.as_ref().map(PreparedDvdAudio::from_tuple);

    let mut entry_pics = Vec::with_capacity(num_cells);
    let mut min_pic = 0usize;
    for ch in chapters {
        let idx = find_nearest_picture_index(&media.pictures, ch.start_ms, min_pic);
        entry_pics.push(idx);
        min_pic = idx;
    }

    if chapters[0].start_ms > 0 && entry_pics[0] > 0 {
        let _ = writer.write_vobu_span(
            1,
            0,
            chapters[0].start_ms,
            media.duration_ms,
            media.dvd_fps,
            &media.pictures[0..entry_pics[0]],
            audio.as_ref(),
        )?;
    }

    let fps_u64 = u64::from(media.dvd_fps);
    let cum_bcd_frame = |ms: u64| -> u64 { (ms * fps_u64 + 500) / 1000 };
    let mut cells = Vec::with_capacity(num_cells);

    for idx in 0..num_cells {
        let cell_id = (idx + 1) as u8;
        let span_start_ms = chapters[idx].start_ms;
        let span_end_ms = if idx + 1 < num_cells {
            chapters[idx + 1].start_ms
        } else {
            media.duration_ms
        };
        let p_start = if idx == 0 && chapters[0].start_ms == 0 {
            0
        } else {
            entry_pics[idx]
        };
        let p_end = if idx + 1 < num_cells {
            entry_pics[idx + 1].max(p_start)
        } else {
            media.pictures.len()
        };
        let slice = if p_start < p_end {
            &media.pictures[p_start..p_end]
        } else if let Some(first) = media.pictures.first() {
            std::slice::from_ref(first)
        } else {
            &[]
        };

        let (first_sector, last_sector) = writer.write_vobu_span(
            cell_id,
            span_start_ms,
            span_end_ms,
            media.duration_ms,
            media.dvd_fps,
            slice,
            audio.as_ref(),
        )?;

        let dur_ms = span_end_ms.saturating_sub(span_start_ms).max(1);
        let f_start = cum_bcd_frame(span_start_ms);
        let f_end = cum_bcd_frame(span_end_ms);
        let bcd_frames = f_end.saturating_sub(f_start).max(1);

        cells.push(AuthoredCellInfo {
            cell_id,
            first_sector,
            last_sector,
            start_ms: span_start_ms,
            duration_ms: dur_ms,
            bcd_frames,
        });
    }
    Ok(cells)
}

fn build_vmg_ifo(chapters: u16, menu_vob_sectors: u32, aspect: DvdAspect, dvd_fps: u8) -> Vec<u8> {
    let ifo_sectors = 4u32;
    let last_vmg_sector = ifo_sectors + menu_vob_sectors + ifo_sectors - 1;
    let mut buf = vec![0u8; (ifo_sectors as usize) * SECTOR_SIZE];

    buf[0..12].copy_from_slice(b"DVDVIDEO-VMG");
    buf[0x0C..0x10].copy_from_slice(&last_vmg_sector.to_be_bytes());
    buf[0x1C..0x20].copy_from_slice(&(ifo_sectors - 1).to_be_bytes());
    buf[0x20..0x22].copy_from_slice(&0x0011u16.to_be_bytes());
    buf[0x26..0x28].copy_from_slice(&1u16.to_be_bytes());
    buf[0x28..0x2A].copy_from_slice(&1u16.to_be_bytes());
    buf[0x2A] = 1;
    buf[0x3E..0x40].copy_from_slice(&1u16.to_be_bytes());
    buf[0x80..0x84].copy_from_slice(&(SECTOR_SIZE as u32 - 1).to_be_bytes());
    if menu_vob_sectors > 0 {
        buf[0xC0..0xC4].copy_from_slice(&ifo_sectors.to_be_bytes());
    }
    buf[0xC4..0xC8].copy_from_slice(&1u32.to_be_bytes());
    buf[0xC8..0xCC].copy_from_slice(&2u32.to_be_bytes());
    buf[0xD0..0xD4].copy_from_slice(&3u32.to_be_bytes());

    let aspect_bits: u16 = match aspect {
        DvdAspect::Ratio4x3 => 0b00 << 10,
        DvdAspect::Ratio16x9 => 0b11 << 10,
    };
    let pal_bit: u16 = if dvd_fps == 25 { 1 << 12 } else { 0 };
    let vid_attr: u16 = (0b01 << 14) | pal_bit | aspect_bits;
    buf[0x100..0x102].copy_from_slice(&vid_attr.to_be_bytes());

    // Sector 1: TT_SRPT (1 title in VTS 1)
    let tt = SECTOR_SIZE;
    buf[tt..tt + 2].copy_from_slice(&1u16.to_be_bytes());
    buf[tt + 4..tt + 8].copy_from_slice(&(8 + 12 - 1u32).to_be_bytes());
    let e = tt + 8;
    buf[e] = 0x3C;
    buf[e + 1] = 1;
    buf[e + 2..e + 4].copy_from_slice(&chapters.to_be_bytes());
    buf[e + 6] = 1;
    buf[e + 7] = 1;
    buf[e + 8..e + 12]
        .copy_from_slice(&(ifo_sectors + menu_vob_sectors + ifo_sectors).to_be_bytes());

    // Sector 2: VMGM_PGCI_UT
    let ut = 2 * SECTOR_SIZE;
    let menu_cmd: [u8; 8] = [0x30, 0x02, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00];
    let cmd_bytes = 8usize;
    let pgc_len = 0xEC + 8 + cmd_bytes + if menu_vob_sectors > 0 { 2 + 24 + 4 } else { 0 };
    buf[ut..ut + 2].copy_from_slice(&1u16.to_be_bytes());
    buf[ut + 4..ut + 8].copy_from_slice(&((16 + 16 + pgc_len - 1) as u32).to_be_bytes());
    buf[ut + 8..ut + 10].copy_from_slice(b"en");
    buf[ut + 12..ut + 16].copy_from_slice(&16u32.to_be_bytes());

    let lu = ut + 16;
    buf[lu..lu + 2].copy_from_slice(&1u16.to_be_bytes());
    buf[lu + 4..lu + 8].copy_from_slice(&((16 + pgc_len - 1) as u32).to_be_bytes());
    buf[lu + 8] = 0x82;
    buf[lu + 12..lu + 16].copy_from_slice(&16u32.to_be_bytes());

    let pgc = lu + 16;
    if menu_vob_sectors > 0 {
        buf[pgc + 2] = 1;
        buf[pgc + 3] = 1;
        buf[pgc + 4..pgc + 8].copy_from_slice(&encode_dvd_time_ms(1000, dvd_fps));
    }
    write_default_clut(&mut buf[pgc + 0xA4..pgc + 0xE4]);
    buf[pgc + 0xE4..pgc + 0xE6].copy_from_slice(&0xECu16.to_be_bytes());
    let cmd_pos = pgc + 0xEC;
    if menu_vob_sectors > 0 {
        // When a rendered menu VOB is present, keep pre-commands empty so compliant players
        // display VIDEO_TS.VOB and pause on its infinite-still cell; place JumpTT 1 in
        // post-commands as a fallback if playback exits the menu without a button press.
        buf[cmd_pos..cmd_pos + 2].copy_from_slice(&0u16.to_be_bytes()); // nr_of_pre_cmds
        buf[cmd_pos + 2..cmd_pos + 4].copy_from_slice(&1u16.to_be_bytes()); // nr_of_post_cmds
    } else {
        // Without a menu VOB, jump directly to Title 1 via pre-command.
        buf[cmd_pos..cmd_pos + 2].copy_from_slice(&1u16.to_be_bytes()); // nr_of_pre_cmds
        buf[cmd_pos + 2..cmd_pos + 4].copy_from_slice(&0u16.to_be_bytes()); // nr_of_post_cmds
    }
    buf[cmd_pos + 6..cmd_pos + 8].copy_from_slice(&((8 + cmd_bytes - 1) as u16).to_be_bytes());
    buf[cmd_pos + 8..cmd_pos + 16].copy_from_slice(&menu_cmd);

    if menu_vob_sectors > 0 {
        let pgm_off = 0xEC + 8 + cmd_bytes;
        buf[pgc + 0xE6..pgc + 0xE8].copy_from_slice(&(pgm_off as u16).to_be_bytes());
        buf[pgc + pgm_off] = 1; // Program 1 -> Cell 1 (padded to even boundary)

        let cpb_off = pgm_off + 2;
        buf[pgc + 0xE8..pgc + 0xEA].copy_from_slice(&(cpb_off as u16).to_be_bytes());
        let cp = pgc + cpb_off;
        buf[cp + 2] = 0xFF; // still_time = 0xFF (infinite still until user selects a button)
        buf[cp + 4..cp + 8].copy_from_slice(&encode_dvd_time_ms(1000, dvd_fps));
        buf[cp + 8..cp + 12].copy_from_slice(&0u32.to_be_bytes());
        buf[cp + 12..cp + 16].copy_from_slice(&0u32.to_be_bytes());
        buf[cp + 16..cp + 20].copy_from_slice(&0u32.to_be_bytes());
        buf[cp + 20..cp + 24].copy_from_slice(&(menu_vob_sectors - 1).to_be_bytes());

        let cpos_off = cpb_off + 24;
        buf[pgc + 0xEA..pgc + 0xEC].copy_from_slice(&(cpos_off as u16).to_be_bytes());
        buf[pgc + cpos_off..pgc + cpos_off + 2].copy_from_slice(&1u16.to_be_bytes());
        buf[pgc + cpos_off + 3] = 1;
    }

    // Sector 3: VTS_ATRT
    let atrt = 3 * SECTOR_SIZE;
    buf[atrt..atrt + 2].copy_from_slice(&1u16.to_be_bytes());
    buf[atrt + 4..atrt + 8].copy_from_slice(&(12 + 0x308 - 1u32).to_be_bytes());
    buf[atrt + 8..atrt + 12].copy_from_slice(&12u32.to_be_bytes());
    buf[atrt + 12..atrt + 16].copy_from_slice(&(0x308 - 1u32).to_be_bytes());
    buf[atrt + 16 + 0x200..atrt + 16 + 0x202].copy_from_slice(&vid_attr.to_be_bytes());

    buf
}

fn write_default_clut(dst: &mut [u8]) {
    const PALETTE: [[u8; 4]; 16] = [
        [0, 0x10, 0x80, 0x80],
        [0, 0xEB, 0x80, 0x80],
        [0, 0xD2, 0x92, 0x10],
        [0, 0x51, 0xF0, 0x5A],
        [0, 0x91, 0x22, 0x36],
        [0, 0x29, 0x6E, 0xF0],
        [0, 0xAA, 0x10, 0xA6],
        [0, 0x6A, 0xDE, 0xCA],
        [0, 0x80, 0x80, 0x80],
        [0, 0xB4, 0x80, 0x80],
        [0, 0x4C, 0x80, 0x80],
        [0, 0xC8, 0x90, 0x40],
        [0, 0x70, 0xB0, 0x60],
        [0, 0x60, 0x60, 0xB0],
        [0, 0xA0, 0x70, 0x90],
        [0, 0xF0, 0x80, 0x80],
    ];
    for (i, entry) in PALETTE.iter().enumerate() {
        dst[i * 4..i * 4 + 4].copy_from_slice(entry);
    }
}

fn build_vts_ifo(
    width: u16,
    height: u16,
    aspect: DvdAspect,
    dvd_fps: u8,
    audio_info: Option<(DvdAudioCoding, u8, &str)>,
    cells: &[AuthoredCellInfo],
    nav_lbas: &[u32],
    title_vob_sectors: u32,
) -> Vec<u8> {
    let mut pgcit = vec![0u8; 16];
    pgcit[0..2].copy_from_slice(&1u16.to_be_bytes());
    pgcit[8] = 0x81;
    pgcit[12..16].copy_from_slice(&16u32.to_be_bytes());

    let mut pgc = vec![0u8; 0xEC];
    let ch_count = cells.len().min(99) as u8;
    pgc[2] = ch_count;
    pgc[3] = ch_count;
    let total_bcd_frames: u64 = cells.iter().map(|c| c.bcd_frames).sum();
    pgc[4..8].copy_from_slice(&encode_dvd_time_frames(total_bcd_frames, dvd_fps));
    if audio_info.is_some() {
        pgc[0x0C..0x0E].copy_from_slice(&0x8000u16.to_be_bytes());
    }
    write_default_clut(&mut pgc[0xA4..0xE4]);

    let pgm_off = pgc.len() as u16;
    pgc[0xE6..0xE8].copy_from_slice(&pgm_off.to_be_bytes());
    for i in 0..ch_count {
        pgc.push(i + 1);
    }
    if pgc.len() % 2 != 0 {
        pgc.push(0);
    }

    let cpb_off = pgc.len() as u16;
    pgc[0xE8..0xEA].copy_from_slice(&cpb_off.to_be_bytes());
    for c in cells {
        let mut entry = [0u8; 24];
        entry[0] = 0x02;
        entry[4..8].copy_from_slice(&encode_dvd_time_frames(c.bcd_frames, dvd_fps));
        entry[8..12].copy_from_slice(&c.first_sector.to_be_bytes());
        entry[12..16].copy_from_slice(&c.first_sector.to_be_bytes());
        entry[16..20].copy_from_slice(&c.first_sector.to_be_bytes());
        entry[20..24].copy_from_slice(&c.last_sector.to_be_bytes());
        pgc.extend_from_slice(&entry);
    }

    let cpos_off = pgc.len() as u16;
    pgc[0xEA..0xEC].copy_from_slice(&cpos_off.to_be_bytes());
    for c in cells {
        pgc.extend_from_slice(&1u16.to_be_bytes());
        pgc.push(0);
        pgc.push(c.cell_id);
    }

    pgcit.extend_from_slice(&pgc);
    let pgcit_end = (pgcit.len() - 1) as u32;
    pgcit[4..8].copy_from_slice(&pgcit_end.to_be_bytes());

    let mut cadt = vec![0u8; 8 + cells.len() * 12];
    cadt[0..2].copy_from_slice(&1u16.to_be_bytes());
    let cadt_end = (cadt.len() - 1) as u32;
    cadt[4..8].copy_from_slice(&cadt_end.to_be_bytes());
    for (i, c) in cells.iter().enumerate() {
        let off = 8 + i * 12;
        cadt[off..off + 2].copy_from_slice(&1u16.to_be_bytes());
        cadt[off + 2] = c.cell_id;
        cadt[off + 4..off + 8].copy_from_slice(&c.first_sector.to_be_bytes());
        cadt[off + 8..off + 12].copy_from_slice(&c.last_sector.to_be_bytes());
    }

    let mut admap = vec![0u8; 4 + nav_lbas.len() * 4];
    let admap_end = (admap.len() - 1) as u32;
    admap[0..4].copy_from_slice(&admap_end.to_be_bytes());
    for (i, &lba) in nav_lbas.iter().enumerate() {
        admap[4 + i * 4..8 + i * 4].copy_from_slice(&lba.to_be_bytes());
    }

    let pgcit_sectors = pgcit.len().div_ceil(SECTOR_SIZE).max(1);
    let cadt_sectors = cadt.len().div_ceil(SECTOR_SIZE).max(1);
    let admap_sectors = admap.len().div_ceil(SECTOR_SIZE).max(1);
    let pgcit_sec = 2usize;
    let cadt_sec = pgcit_sec + pgcit_sectors;
    let admap_sec = cadt_sec + cadt_sectors;
    let ifo_sectors = admap_sec + admap_sectors;
    let last_vts_sector = (ifo_sectors as u32) + title_vob_sectors + (ifo_sectors as u32) - 1;

    let mut buf = vec![0u8; ifo_sectors * SECTOR_SIZE];
    buf[0..12].copy_from_slice(b"DVDVIDEO-VTS");
    buf[0x0C..0x10].copy_from_slice(&last_vts_sector.to_be_bytes());
    buf[0x1C..0x20].copy_from_slice(&((ifo_sectors - 1) as u32).to_be_bytes());
    buf[0x20..0x22].copy_from_slice(&0x0011u16.to_be_bytes());
    buf[0x80..0x84].copy_from_slice(&(SECTOR_SIZE as u32 - 1).to_be_bytes());
    buf[0xC4..0xC8].copy_from_slice(&(ifo_sectors as u32).to_be_bytes());
    buf[0xC8..0xCC].copy_from_slice(&1u32.to_be_bytes());
    buf[0xCC..0xD0].copy_from_slice(&(pgcit_sec as u32).to_be_bytes());
    buf[0xE0..0xE4].copy_from_slice(&(cadt_sec as u32).to_be_bytes());
    buf[0xE4..0xE8].copy_from_slice(&(admap_sec as u32).to_be_bytes());

    let aspect_bits: u16 = match aspect {
        DvdAspect::Ratio4x3 => 0b00 << 10,
        DvdAspect::Ratio16x9 => 0b11 << 10,
    };
    let pal_bit: u16 = if dvd_fps == 25 { 1 << 12 } else { 0 };
    let res_bits: u16 = dvd_ifo_resolution_bits(width, height);
    let vid_attr: u16 = (0b01 << 14) | pal_bit | aspect_bits | res_bits;
    buf[0x200..0x202].copy_from_slice(&vid_attr.to_be_bytes());

    if let Some((coding, channels, lang)) = audio_info {
        buf[0x202..0x204].copy_from_slice(&1u16.to_be_bytes());
        buf[0x204] = (coding.ifo_coding_bits() << 5) | (0b01 << 2);
        buf[0x205] = channels.saturating_sub(1) & 0x07;
        let lb = lang.as_bytes();
        buf[0x206] = *lb.first().unwrap_or(&b'e');
        buf[0x207] = *lb.get(1).unwrap_or(&b'n');
        buf[0x209] = 1;
    }

    let ptt = SECTOR_SIZE;
    buf[ptt..ptt + 2].copy_from_slice(&1u16.to_be_bytes());
    let ptt_data_off = 12usize;
    buf[ptt + 8..ptt + 12].copy_from_slice(&(ptt_data_off as u32).to_be_bytes());
    for ch in 1..=u16::from(ch_count) {
        let p = ptt + ptt_data_off + usize::from(ch - 1) * 4;
        buf[p..p + 2].copy_from_slice(&1u16.to_be_bytes());
        buf[p + 2..p + 4].copy_from_slice(&ch.to_be_bytes());
    }
    let ptt_end = (ptt_data_off + usize::from(ch_count) * 4 - 1) as u32;
    buf[ptt + 4..ptt + 8].copy_from_slice(&ptt_end.to_be_bytes());

    buf[pgcit_sec * SECTOR_SIZE..pgcit_sec * SECTOR_SIZE + pgcit.len()].copy_from_slice(&pgcit);
    buf[cadt_sec * SECTOR_SIZE..cadt_sec * SECTOR_SIZE + cadt.len()].copy_from_slice(&cadt);
    buf[admap_sec * SECTOR_SIZE..admap_sec * SECTOR_SIZE + admap.len()].copy_from_slice(&admap);

    buf
}

/// Author a complete, byte-valid DVD-Video `VIDEO_TS/` (+ `AUDIO_TS/` and optional `.iso`)
/// using bounded R16 streaming MP4 decode/encode, R20 compute topology, and direct disk VOB output.
pub fn author_dvd_video(
    spec: &DvdAuthorSpec,
    output_dir: &Path,
    on_progress: &mut dyn FnMut(&str, u64, u64),
) -> Result<DvdAuthorReceipt, String> {
    validate_directory_output_path(output_dir, "author_dvd")?;
    reject_path_traversal(&spec.source_video, "source")?;
    reject_output_source_collision(output_dir, &spec.source_video, "Output path")?;
    if let Some(ref aud) = spec.source_audio {
        reject_path_traversal(aud, "source")?;
        reject_output_source_collision(output_dir, aud, "Output path")?;
    }
    if let Some(ref iso_path) = spec.iso_output {
        reject_output_source_collision(iso_path, &spec.source_video, "iso_output")?;
        if let Some(ref aud) = spec.source_audio {
            reject_output_source_collision(iso_path, aud, "iso_output")?;
        }
        validate_new_iso_path(iso_path, "iso_output")?;
        if iso_path == output_dir {
            return Err("iso_output must differ from the DVD VIDEO_TS output directory".to_owned());
        }
    }

    on_progress("preparing_dvd_media", 0, 4);
    let prefix = sniff_dvd_source_prefix(&spec.source_video, 64)?;
    if prefix.is_empty() {
        return Err(format!(
            "Video source {} is empty",
            spec.source_video.display()
        ));
    }

    let stager = AtomicDirStager::new(output_dir)?;
    let staged_video_ts = stager.path().join("VIDEO_TS");
    let staged_audio_ts = stager.path().join("AUDIO_TS");
    fs::create_dir_all(&staged_video_ts)
        .map_err(|e| format!("Cannot create {}: {e}", staged_video_ts.display()))?;
    fs::create_dir_all(&staged_audio_ts)
        .map_err(|e| format!("Cannot create {}: {e}", staged_audio_ts.display()))?;

    let mut vob_writer = VobStreamWriter::new(staged_video_ts.clone());

    let (width, height, aspect, dvd_fps, duration_ms, audio_meta_owned, chapters_in, cells) =
        if prefix.len() >= 12 && &prefix[4..8] == b"ftyp" {
            let mut mp4_stream = open_mp4_media_stream(&spec.source_video)?;
            let src_w = mp4_stream.width();
            let src_h = mp4_stream.height();
            let (fps_code, fps_nom, dfps) =
                select_mpeg2_fps_code(mp4_stream.fps_num(), mp4_stream.fps_den());
            let (target_w, target_h) = if is_legal_dvd_resolution(src_w, src_h, dfps) {
                (src_w, src_h)
            } else {
                legal_dvd_target_size(dfps)
            };
            let dur_ms = mp4_stream.duration_ms().max(1);
            let chapters_checked = validate_chapters(&spec.chapters, dur_ms)?;

            if spec.include_menu {
                let max_menu_buttons = if dfps == 25 { 12usize } else { 10usize };
                if chapters_checked.len() > max_menu_buttons {
                    let standard = if dfps == 25 { "PAL" } else { "NTSC" };
                    return Err(format!(
                        "DVD chapter menu supports 1..={max_menu_buttons} chapter buttons for {standard} video (got {}); reduce chapters or set include_menu to false",
                        chapters_checked.len()
                    ));
                }
            }

            let mut audio_es = match mp4_stream.take_audio() {
                Some(DecodedMp4Audio::Ac3Frames48k {
                    raw_bytes,
                    channels,
                }) => Some((DvdAudioCoding::Ac3, raw_bytes, channels.max(1))),
                Some(DecodedMp4Audio::Pcm(pcm)) => Some(pcm_to_dvd_lpcm_be16(&pcm)?),
                None => None,
            };
            if let Some(ref audio_path) = spec.source_audio {
                audio_es = Some(prepare_audio_source(audio_path)?);
            }
            let audio_meta = audio_es.as_ref().map(|(c, _, ch)| (*c, *ch));
            let prepared_audio = audio_es.as_ref().map(PreparedDvdAudio::from_tuple);

            let timings = mp4_stream.display_timings().to_vec();
            let total_frames = timings.len();
            let mut entry_pics = Vec::with_capacity(chapters_checked.len());
            let mut min_pic = 0usize;
            for ch in &chapters_checked {
                let idx = find_nearest_timing_index(&timings, ch.start_ms, min_pic);
                entry_pics.push(idx);
                min_pic = idx;
            }
            let mut gop_entry_frames = vec![0usize];
            for &idx in &entry_pics {
                if !gop_entry_frames.contains(&idx) {
                    gop_entry_frames.push(idx);
                }
            }

            let topo = super::active_compute_topology();
            let batch_len =
                super::active_streaming_frame_batch_len(target_w, target_h, topo.cpu_cores);
            let sw = usize::from(src_w);
            let sh = usize::from(src_h);
            let dw = usize::from(target_w);
            let dh = usize::from(target_h);

            on_progress("muxing_vob", 1, 4);
            let mut gop_start = 0usize;
            let mut stream_cursor = 0usize;
            let mut first_pic_saved: Option<Mpeg2PictureChunk> = None;

            let mut stream_frame_range_to_vob = |cell_id: u8,
                                                 range_start_f: usize,
                                                 range_end_f: usize,
                                                 span_start_ms: u64,
                                                 span_end_ms: u64|
             -> Result<(u32, u32), String> {
                if range_start_f >= range_end_f {
                    let fallback = first_pic_saved
                        .as_ref()
                        .ok_or_else(|| "DVD stream contains zero video frames".to_owned())?;
                    return vob_writer.write_vobu_span(
                        cell_id,
                        span_start_ms,
                        span_end_ms,
                        dur_ms,
                        dfps,
                        std::slice::from_ref(fallback),
                        prepared_audio.as_ref(),
                    );
                }
                let mut cell_first: Option<u32> = None;
                let mut cell_last: u32 = 0;
                let mut cur_f = range_start_f;
                let mut cur_ms = span_start_ms;
                while cur_f < range_end_f {
                    let want = (range_end_f - cur_f).min(batch_len);
                    let raw_batch = mp4_stream.next_batch(want)?;
                    if raw_batch.len() != want {
                        return Err(format!(
                            "MP4 video stream ended early (expected {want} frames at index {cur_f}, got {})",
                            raw_batch.len()
                        ));
                    }
                    let scaled_batch: Vec<DecodedMp4VideoFrame> = if sw == dw && sh == dh {
                        raw_batch
                    } else {
                        raw_batch
                            .into_iter()
                            .map(|f| {
                                let (y, u, v) = rescale_yuv420p(
                                    &topo,
                                    Resampler::Bicubic,
                                    &f.y,
                                    &f.u,
                                    &f.v,
                                    sw,
                                    sh,
                                    dw,
                                    dh,
                                );
                                DecodedMp4VideoFrame {
                                    y,
                                    u,
                                    v,
                                    pts_ms: f.pts_ms,
                                    duration_ms: f.duration_ms,
                                }
                            })
                            .collect()
                    };

                    let pics = encode_mpeg2_yuv420p_pictures_window(
                        &scaled_batch,
                        target_w,
                        target_h,
                        spec.aspect,
                        fps_code,
                        fps_nom,
                        &gop_entry_frames,
                        4,
                        stream_cursor,
                        total_frames,
                        &mut gop_start,
                        &topo,
                    );
                    if stream_cursor == 0 {
                        let recon0 = mpeg2::decode_mpeg2(&pics[0].bytes).map_err(|e| {
                            format!("Encoded DVD MPEG-2 verification decode failed: {e}")
                        })?;
                        let first_r = recon0
                            .first()
                            .ok_or_else(|| "DVD MPEG-2 frame 0 decoded zero frames".to_owned())?;
                        let psnr0 = compute_psnr_db(&scaled_batch[0].y, &first_r.y);
                        if psnr0 < 28.0 {
                            return Err(format!(
                                "DVD MPEG-2 fidelity check failed: frame 0 luma PSNR {psnr0:.2} dB < 28.0 dB"
                            ));
                        }
                        first_pic_saved = Some(pics[0].clone());
                    }

                    let next_f = cur_f + want;
                    let sub_end_ms = if next_f >= range_end_f {
                        span_end_ms
                    } else {
                        timings
                            .get(next_f)
                            .map_or(span_end_ms, |&(p, _)| p.max(cur_ms + 1).min(span_end_ms))
                    };
                    let (fs, ls) = vob_writer.write_vobu_span(
                        cell_id,
                        cur_ms,
                        sub_end_ms,
                        dur_ms,
                        dfps,
                        &pics,
                        prepared_audio.as_ref(),
                    )?;
                    if cell_first.is_none() {
                        cell_first = Some(fs);
                    }
                    cell_last = ls;
                    stream_cursor += want;
                    cur_f = next_f;
                    cur_ms = sub_end_ms;
                }
                Ok((cell_first.unwrap_or(0), cell_last))
            };

            if chapters_checked[0].start_ms > 0 && entry_pics[0] > 0 {
                let _ = stream_frame_range_to_vob(
                    1,
                    0,
                    entry_pics[0],
                    0,
                    chapters_checked[0].start_ms,
                )?;
            }

            let fps_u64 = u64::from(dfps);
            let cum_bcd_frame = |ms: u64| -> u64 { (ms * fps_u64 + 500) / 1000 };
            let num_cells = chapters_checked.len();
            let mut authored_cells = Vec::with_capacity(num_cells);

            for idx in 0..num_cells {
                let cell_id = (idx + 1) as u8;
                let span_start_ms = chapters_checked[idx].start_ms;
                let span_end_ms = if idx + 1 < num_cells {
                    chapters_checked[idx + 1].start_ms
                } else {
                    dur_ms
                };
                let p_start = if idx == 0 && chapters_checked[0].start_ms == 0 {
                    0
                } else {
                    entry_pics[idx]
                };
                let p_end = if idx + 1 < num_cells {
                    entry_pics[idx + 1].max(p_start)
                } else {
                    total_frames
                };
                let (first_sector, last_sector) =
                    stream_frame_range_to_vob(cell_id, p_start, p_end, span_start_ms, span_end_ms)?;

                let cell_dur_ms = span_end_ms.saturating_sub(span_start_ms).max(1);
                let f_start = cum_bcd_frame(span_start_ms);
                let f_end = cum_bcd_frame(span_end_ms);
                let bcd_frames = f_end.saturating_sub(f_start).max(1);
                authored_cells.push(AuthoredCellInfo {
                    cell_id,
                    first_sector,
                    last_sector,
                    start_ms: span_start_ms,
                    duration_ms: cell_dur_ms,
                    bcd_frames,
                });
            }

            (
                target_w,
                target_h,
                spec.aspect,
                dfps,
                dur_ms,
                audio_meta,
                chapters_checked,
                authored_cells,
            )
        } else {
            let media = prepare_non_mp4_media(spec)?;
            let chapters_checked = validate_chapters(&spec.chapters, media.duration_ms)?;
            on_progress("muxing_vob", 1, 4);
            let authored_cells =
                stream_non_mp4_vob_cells(&media, &chapters_checked, &mut vob_writer)?;
            let audio_meta = media.audio_es.as_ref().map(|(c, _, ch)| (*c, *ch));
            (
                media.width,
                media.height,
                media.aspect,
                media.dvd_fps,
                media.duration_ms,
                audio_meta,
                chapters_checked,
                authored_cells,
            )
        };

    let (total_vob_sectors, nav_lbas, vob_files) = vob_writer.finish()?;

    let menu_sectors = if spec.include_menu {
        build_menu_vob(aspect, dvd_fps, &spec.menu_title, &chapters_in)?
    } else {
        Vec::new()
    };

    let mut file_sha256 = BTreeMap::new();
    let mut iso_entries = Vec::new();
    iso_entries.push(ImageInputEntry {
        disc_path: "AUDIO_TS".to_owned(),
        payload: ImagePayload::EmptyDir,
    });

    let vmg_ifo = build_vmg_ifo(
        cells.len() as u16,
        menu_sectors.len() as u32,
        aspect,
        dvd_fps,
    );
    for name in ["VIDEO_TS.IFO", "VIDEO_TS.BUP"] {
        let p = staged_video_ts.join(name);
        fs::write(&p, &vmg_ifo).map_err(|e| format!("Write {}: {e}", p.display()))?;
        let rel = format!("VIDEO_TS/{name}");
        file_sha256.insert(rel.clone(), format!("{:x}", Sha256::digest(&vmg_ifo)));
        iso_entries.push(ImageInputEntry {
            disc_path: rel,
            payload: ImagePayload::File(p),
        });
    }

    if !menu_sectors.is_empty() {
        let p = staged_video_ts.join("VIDEO_TS.VOB");
        let mut f = File::create(&p).map_err(|e| format!("Create {}: {e}", p.display()))?;
        for s in &menu_sectors {
            f.write_all(s)
                .map_err(|e| format!("Write {}: {e}", p.display()))?;
        }
        f.flush()
            .map_err(|e| format!("Flush {}: {e}", p.display()))?;
        let rel = "VIDEO_TS/VIDEO_TS.VOB".to_owned();
        file_sha256.insert(rel.clone(), sha256_file(&p)?);
        iso_entries.push(ImageInputEntry {
            disc_path: rel,
            payload: ImagePayload::File(p),
        });
    }

    let audio_meta = audio_meta_owned.map(|(c, ch)| {
        let lang = if spec.audio_language.trim().len() >= 2 {
            spec.audio_language.trim()
        } else {
            "en"
        };
        (c, ch, lang)
    });
    let vts_ifo = build_vts_ifo(
        width,
        height,
        aspect,
        dvd_fps,
        audio_meta,
        &cells,
        &nav_lbas,
        total_vob_sectors,
    );
    for name in ["VTS_01_0.IFO", "VTS_01_0.BUP"] {
        let p = staged_video_ts.join(name);
        fs::write(&p, &vts_ifo).map_err(|e| format!("Write {}: {e}", p.display()))?;
        let rel = format!("VIDEO_TS/{name}");
        file_sha256.insert(rel.clone(), format!("{:x}", Sha256::digest(&vts_ifo)));
        iso_entries.push(ImageInputEntry {
            disc_path: rel,
            payload: ImagePayload::File(p),
        });
    }

    for (vob_name, p) in vob_files {
        let rel = format!("VIDEO_TS/{vob_name}");
        file_sha256.insert(rel.clone(), sha256_file(&p)?);
        iso_entries.push(ImageInputEntry {
            disc_path: rel,
            payload: ImagePayload::File(p),
        });
    }

    on_progress("verifying_dvd", 2, 4);
    let _ = verify_dvd_video_dir(stager.path())?;

    let iso_receipt = if let Some(ref iso_path) = spec.iso_output {
        on_progress("packaging_dvd_iso", 3, 4);
        let iso_spec = IsoImageSpec {
            volume_label: spec.volume_label.clone(),
            filesystem: spec.filesystem,
            entries: iso_entries,
            finalize: spec.finalize,
        };
        let r = write_iso_image(&iso_spec, iso_path, on_progress)?;
        if let Err(e) = verify_iso_image(iso_path) {
            let _ = fs::remove_file(iso_path);
            return Err(e);
        }
        Some(r)
    } else {
        None
    };

    if let Err(e) = stager.commit() {
        if let Some(ref iso_path) = spec.iso_output {
            let _ = fs::remove_file(iso_path);
        }
        return Err(e);
    }

    on_progress("authoring_dvd_complete", 4, 4);

    let chapter_receipts: Vec<DvdChapterReceipt> = cells
        .iter()
        .enumerate()
        .map(|(i, c)| DvdChapterReceipt {
            chapter_number: (i + 1) as u16,
            title: chapters_in
                .get(i)
                .map(|ch| ch.title.clone())
                .unwrap_or_else(|| format!("Chapter {}", i + 1)),
            cell_id: c.cell_id,
            first_sector: c.first_sector,
            last_sector: c.last_sector,
            start_ms: c.start_ms,
            duration_ms: c.duration_ms,
        })
        .collect();

    Ok(DvdAuthorReceipt {
        output_dir: output_dir.to_path_buf(),
        video_ts_dir: output_dir.join("VIDEO_TS"),
        volume_label: spec.volume_label.clone(),
        menu_title: spec.menu_title.clone(),
        aspect: aspect.as_str().to_owned(),
        width,
        height,
        audio_coding: audio_meta_owned.map(|(c, _)| c.as_str().to_owned()),
        total_vob_sectors,
        duration_ms,
        chapters: chapter_receipts,
        file_sha256,
        iso_receipt,
    })
}

pub(crate) fn luma_planes_have_non_constant_signal<'a, I>(planes: I) -> bool
where
    I: IntoIterator<Item = &'a [u8]>,
{
    let mut global_min = u8::MAX;
    let mut global_max = u8::MIN;
    let mut checked = 0usize;
    for plane in planes {
        if plane.is_empty() {
            continue;
        }
        checked += 1;
        for &px in plane {
            global_min = global_min.min(px);
            global_max = global_max.max(px);
        }
        if global_max.saturating_sub(global_min) >= 4 {
            return true;
        }
    }
    checked > 0 && global_max > global_min
}

/// Independently validate an authored `VIDEO_TS` directory structure, IFO/BUP pairs,
/// PGC tables (via `crate::title_set`), VOB pack alignment, NAV packs, real decoded
/// MPEG-2 video pixels (rejecting synthetic constant-grey spoofs), real audio payload,
/// and SHA-256 digests.
pub fn verify_dvd_video_dir(root: &Path) -> Result<VerifiedDvdReport, String> {
    let video_ts = if root.join("VIDEO_TS").is_dir() {
        root.join("VIDEO_TS")
    } else {
        root.to_path_buf()
    };
    let vmg_ifo_path = video_ts.join("VIDEO_TS.IFO");
    let vmg_bup_path = video_ts.join("VIDEO_TS.BUP");
    let vts_ifo_path = video_ts.join("VTS_01_0.IFO");
    let vts_bup_path = video_ts.join("VTS_01_0.BUP");
    let vob1_path = video_ts.join("VTS_01_1.VOB");

    let vmg_ifo =
        fs::read(&vmg_ifo_path).map_err(|e| format!("Missing {}: {e}", vmg_ifo_path.display()))?;
    let vmg_bup =
        fs::read(&vmg_bup_path).map_err(|e| format!("Missing {}: {e}", vmg_bup_path.display()))?;
    let vts_ifo =
        fs::read(&vts_ifo_path).map_err(|e| format!("Missing {}: {e}", vts_ifo_path.display()))?;
    let vts_bup =
        fs::read(&vts_bup_path).map_err(|e| format!("Missing {}: {e}", vts_bup_path.display()))?;

    if vmg_ifo.len() < SECTOR_SIZE || &vmg_ifo[0..12] != b"DVDVIDEO-VMG" {
        return Err("VIDEO_TS.IFO lacks valid DVDVIDEO-VMG header".to_owned());
    }
    if vts_ifo.len() < SECTOR_SIZE || &vts_ifo[0..12] != b"DVDVIDEO-VTS" {
        return Err("VTS_01_0.IFO lacks valid DVDVIDEO-VTS header".to_owned());
    }
    let bup_matches_ifo = vmg_ifo == vmg_bup && vts_ifo == vts_bup;
    if !bup_matches_ifo {
        return Err("DVD-Video BUP backup files do not match their IFO originals".to_owned());
    }

    let tt_sec = u32::from_be_bytes(vmg_ifo[0xC4..0xC8].try_into().unwrap()) as usize;
    let tt_base = tt_sec * SECTOR_SIZE;
    if tt_base + 20 > vmg_ifo.len() {
        return Err("VIDEO_TS.IFO TT_SRPT out of bounds".to_owned());
    }
    let title_count = u16::from_be_bytes([vmg_ifo[tt_base], vmg_ifo[tt_base + 1]]);
    let chapter_count = u16::from_be_bytes([vmg_ifo[tt_base + 10], vmg_ifo[tt_base + 11]]);

    let vts_parsed = crate::title_set::VtsIfo::parse(&vts_ifo)?;
    let first_pgc = vts_parsed
        .pgc(0)
        .map_err(|e| format!("VTS_01_0.IFO PGC 1 invalid: {e}"))?;
    let cell_count = first_pgc.cells().len() as u8;
    if cell_count == 0 {
        return Err("VTS_01_0.IFO PGC 1 contains zero cells".to_owned());
    }

    // Stream-verify all VTS_01_1..9.VOB title spans in bounded 64 KiB chunks (never concatenating whole VOBs in RAM).
    if !vob1_path.is_file() {
        return Err(format!("Missing {}", vob1_path.display()));
    }
    const VERIFY_CHUNK_SECTORS: usize = 32; // 64 KiB
    const MAX_VERIFY_VIDEO_ES_BYTES: usize = 16 * 1024 * 1024;
    const MAX_VERIFY_AUDIO_ES_BYTES: usize = 4 * 1024 * 1024;

    let mut title_vob_sectors = 0u32;
    let mut nav_pack_count = 0u32;
    let mut chunk_buf = vec![0u8; VERIFY_CHUNK_SECTORS * SECTOR_SIZE];
    let mut demux_ves = Vec::new();
    let mut demux_aes_bytes = Vec::new();
    let mut demux_audio_coding: Option<DvdAudioCoding> = None;
    let mut selected_video_id: Option<u8> = None;
    let mut selected_audio_id: Option<(u8, Option<u8>)> = None;
    let mut video_window_closed = false;
    let mut audio_window_closed = false;

    for part in 1..=9u8 {
        let p = video_ts.join(format!("VTS_01_{part}.VOB"));
        if !p.is_file() {
            break;
        }
        let f = File::open(&p).map_err(|e| format!("Open {}: {e}", p.display()))?;
        let file_len = f
            .metadata()
            .map_err(|e| format!("Stat {}: {e}", p.display()))?
            .len();
        if file_len == 0 || file_len % SECTOR_SIZE as u64 != 0 {
            return Err(format!(
                "{} size {file_len} is not a non-empty multiple of 2048 bytes",
                p.display()
            ));
        }
        let mut reader = BufReader::with_capacity(256 * 1024, f);
        let mut rem = file_len;
        while rem > 0 {
            let want = (rem as usize).min(chunk_buf.len());
            reader
                .read_exact(&mut chunk_buf[..want])
                .map_err(|e| format!("Read {}: {e}", p.display()))?;
            rem -= want as u64;

            for sec in chunk_buf[..want].chunks_exact(SECTOR_SIZE) {
                let idx = title_vob_sectors;
                if sec[0..4] != [0x00, 0x00, 0x01, 0xBA] {
                    return Err(format!(
                        "VTS_01 VOB sector {idx} missing MPEG-2 pack start code 0x000001BA"
                    ));
                }
                if sec[38..42] == [0x00, 0x00, 0x01, 0xBF]
                    && sec[44] == 0x00
                    && sec[1024..1028] == [0x00, 0x00, 0x01, 0xBF]
                    && sec[1030] == 0x01
                {
                    nav_pack_count += 1;
                    if nav_pack_count > 1 && demux_ves.len() >= 1024 * 1024 {
                        video_window_closed = true;
                    }
                    if nav_pack_count > 1 && demux_aes_bytes.len() >= 256 * 1024 {
                        audio_window_closed = true;
                    }
                } else if !video_window_closed || !audio_window_closed {
                    let stuff = usize::from(sec[13] & 0x07);
                    let mut pos = 14 + stuff;
                    while pos + 6 <= SECTOR_SIZE {
                        if sec[pos..pos + 3] != [0x00, 0x00, 0x01] {
                            pos += 1;
                            continue;
                        }
                        let code = sec[pos + 3];
                        if code == 0xBE || code == 0xBF || code == 0xBB {
                            let plen = u16::from_be_bytes([sec[pos + 4], sec[pos + 5]]) as usize;
                            pos = (pos + 6 + plen).min(SECTOR_SIZE);
                            continue;
                        }
                        if !matches!(code, 0xC0..=0xDF | 0xE0..=0xEF | 0xBD) {
                            pos += 4;
                            continue;
                        }
                        let pes_len = u16::from_be_bytes([sec[pos + 4], sec[pos + 5]]) as usize;
                        let payload_end = if pes_len == 0 {
                            SECTOR_SIZE
                        } else {
                            (pos + 6 + pes_len).min(SECTOR_SIZE)
                        };
                        if pos + 7 <= payload_end {
                            let body = &sec[pos + 6..payload_end];
                            if let Some(rel_start) = parse_ps_pes_payload_offset(body) {
                                let data = &body[rel_start..];
                                if !data.is_empty() {
                                    if (0xE0..=0xEF).contains(&code) && !video_window_closed {
                                        let wanted = *selected_video_id.get_or_insert(code);
                                        if code == wanted {
                                            if demux_ves.len() + data.len()
                                                <= MAX_VERIFY_VIDEO_ES_BYTES
                                            {
                                                demux_ves.extend_from_slice(data);
                                            } else {
                                                video_window_closed = true;
                                            }
                                        }
                                    } else if (0xC0..=0xDF).contains(&code) && !audio_window_closed
                                    {
                                        let key = (code, None);
                                        let wanted = *selected_audio_id.get_or_insert(key);
                                        if key == wanted {
                                            demux_audio_coding = Some(DvdAudioCoding::MpegAudio);
                                            if demux_aes_bytes.len() + data.len()
                                                <= MAX_VERIFY_AUDIO_ES_BYTES
                                            {
                                                demux_aes_bytes.extend_from_slice(data);
                                            } else {
                                                audio_window_closed = true;
                                            }
                                        }
                                    } else if code == 0xBD && !audio_window_closed {
                                        let sub = data[0];
                                        if (0x80..=0x87).contains(&sub) && data.len() > 4 {
                                            let key = (code, Some(sub));
                                            let wanted = *selected_audio_id.get_or_insert(key);
                                            if key == wanted {
                                                demux_audio_coding = Some(DvdAudioCoding::Ac3);
                                                let pay = &data[4..];
                                                if demux_aes_bytes.len() + pay.len()
                                                    <= MAX_VERIFY_AUDIO_ES_BYTES
                                                {
                                                    demux_aes_bytes.extend_from_slice(pay);
                                                } else {
                                                    audio_window_closed = true;
                                                }
                                            }
                                        } else if (0xA0..=0xA7).contains(&sub) && data.len() > 7 {
                                            let key = (code, Some(sub));
                                            let wanted = *selected_audio_id.get_or_insert(key);
                                            if key == wanted {
                                                demux_audio_coding =
                                                    Some(DvdAudioCoding::Lpcm48k16);
                                                let pay = &data[7..];
                                                if demux_aes_bytes.len() + pay.len()
                                                    <= MAX_VERIFY_AUDIO_ES_BYTES
                                                {
                                                    demux_aes_bytes.extend_from_slice(pay);
                                                } else {
                                                    audio_window_closed = true;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        pos = payload_end;
                    }
                }
                title_vob_sectors = title_vob_sectors
                    .checked_add(1)
                    .ok_or_else(|| "VTS_01 VOB sector count overflow".to_owned())?;
            }
        }
    }
    if nav_pack_count == 0 {
        return Err("VTS_01 VOB contains zero valid DVD Navigation Packs (PCI/DSI)".to_owned());
    }
    for cell in first_pgc.cells() {
        if cell.last_sector >= title_vob_sectors {
            return Err(format!(
                "IFO cell last_sector {} exceeds VTS_01 VOB sectors ({title_vob_sectors})",
                cell.last_sector
            ));
        }
    }
    if demux_ves.is_empty() {
        return Err("DVD VOB contains no video elementary stream".to_owned());
    }
    let demux_aes = demux_audio_coding
        .filter(|_| !demux_aes_bytes.is_empty())
        .map(|c| (c, demux_aes_bytes, 2u8));

    // Decode bounded MPEG-2 video & audio window from VTS_01 VOB and enforce legal DVD resolution & non-constant signal.
    let decoded_frames = mpeg2::decode_mpeg2(&demux_ves)
        .map_err(|e| format!("DVD VOB MPEG-2 decode failed during verification: {e}"))?;
    if decoded_frames.is_empty() {
        return Err("DVD VOB decoded zero video frames".to_owned());
    }
    let vts_vid_attr = u16::from_be_bytes([vts_ifo[0x200], vts_ifo[0x201]]);
    let expected_dvd_fps: u8 = if (vts_vid_attr & (1 << 12)) != 0 {
        25
    } else {
        30
    };
    let vob_w = decoded_frames[0].width as u16;
    let vob_h = decoded_frames[0].height as u16;
    if !is_legal_dvd_resolution(vob_w, vob_h, expected_dvd_fps) {
        return Err(format!(
            "DVD VOB resolution {vob_w}x{vob_h} is not a legal DVD-Video resolution for {} fps standard",
            expected_dvd_fps
        ));
    }
    if !luma_planes_have_non_constant_signal(decoded_frames.iter().map(|f| f.y.as_slice())) {
        return Err(
            "DVD VOB video verification failed: decoded frames contain synthetic constant-value luma"
                .to_owned(),
        );
    }

    let declared_audio_streams = u16::from_be_bytes([vts_ifo[0x202], vts_ifo[0x203]]);
    if declared_audio_streams > 0 {
        let Some((coding, ref aud_payload, _)) = demux_aes else {
            return Err(
                "VTS_01_0.IFO declares an audio track, but VTS_01 VOB carries zero audio packets"
                    .to_owned(),
            );
        };
        match coding {
            DvdAudioCoding::Lpcm48k16 => {
                if aud_payload.len() < 4 || aud_payload.len() % 4 != 0 {
                    return Err(format!(
                        "DVD LPCM audio payload length {} is misaligned for 16-bit stereo PCM",
                        aud_payload.len()
                    ));
                }
            }
            DvdAudioCoding::Ac3 => {
                let syncs = ac3::split_syncframes(aud_payload).frames;
                if syncs.is_empty() {
                    return Err("DVD AC-3 audio stream contains zero valid syncframes".to_owned());
                }
            }
            DvdAudioCoding::MpegAudio => {
                let mp2_dec = mp2::decode_pcm(aud_payload)
                    .map_err(|e| format!("DVD MPEG audio verification decode failed: {e}"))?;
                if mp2_dec.samples.is_empty() {
                    return Err("DVD MPEG audio stream decoded zero samples".to_owned());
                }
            }
        }
    }

    let menu_vob_path = video_ts.join("VIDEO_TS.VOB");
    let menu_vob_sectors = if menu_vob_path.is_file() {
        let mb = fs::read(&menu_vob_path)
            .map_err(|e| format!("Read {}: {e}", menu_vob_path.display()))?;
        if mb.len() % SECTOR_SIZE != 0 {
            return Err("VIDEO_TS.VOB is not 2048-byte sector aligned".to_owned());
        }
        let (menu_ves, _) = demux_mpeg2_ps(&mb)?;
        let menu_frames = mpeg2::decode_mpeg2(&menu_ves)
            .map_err(|e| format!("DVD menu VIDEO_TS.VOB MPEG-2 decode failed: {e}"))?;
        if menu_frames.is_empty() {
            return Err("VIDEO_TS.VOB decoded zero video frames".to_owned());
        }
        let mw = menu_frames[0].width as u16;
        let mh = menu_frames[0].height as u16;
        if !is_legal_dvd_resolution(mw, mh, expected_dvd_fps) {
            return Err(format!(
                "VIDEO_TS.VOB menu resolution {mw}x{mh} is not a legal DVD-Video resolution"
            ));
        }
        if !luma_planes_have_non_constant_signal(menu_frames.iter().map(|f| f.y.as_slice())) {
            return Err("VIDEO_TS.VOB menu frame contains constant-value luma".to_owned());
        }
        (mb.len() / SECTOR_SIZE) as u32
    } else {
        0
    };

    let mut file_sha256 = BTreeMap::new();
    for entry in fs::read_dir(&video_ts)
        .map_err(|e| format!("List {}: {e}", video_ts.display()))?
        .flatten()
    {
        let p = entry.path();
        if p.is_file() {
            let name = entry.file_name().to_string_lossy().into_owned();
            file_sha256.insert(format!("VIDEO_TS/{name}"), sha256_file(&p)?);
        }
    }

    Ok(VerifiedDvdReport {
        video_ts_dir: video_ts,
        vmg_valid: true,
        vts_valid: true,
        bup_matches_ifo,
        menu_vob_sectors,
        title_vob_sectors,
        title_count,
        chapter_count,
        cell_count,
        nav_pack_count,
        file_sha256,
        verified: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vmg_ifo_menu_pgc_displays_menu_with_infinite_still_and_post_cmd_fallback() {
        let with_menu = build_vmg_ifo(4, 12, DvdAspect::Ratio16x9, 30);
        let pgc = 2 * SECTOR_SIZE + 32;
        assert_eq!(with_menu[pgc + 2], 1, "menu PGC has 1 program");
        assert_eq!(with_menu[pgc + 3], 1, "menu PGC has 1 cell");

        let cmd_off = u16::from_be_bytes([with_menu[pgc + 0xE4], with_menu[pgc + 0xE5]]) as usize;
        let pre_cmds = u16::from_be_bytes([with_menu[pgc + cmd_off], with_menu[pgc + cmd_off + 1]]);
        let post_cmds =
            u16::from_be_bytes([with_menu[pgc + cmd_off + 2], with_menu[pgc + cmd_off + 3]]);
        assert_eq!(
            pre_cmds, 0,
            "menu PGC must have 0 pre-commands so players display VIDEO_TS.VOB"
        );
        assert_eq!(
            post_cmds, 1,
            "menu PGC must place JumpTT 1 in post-commands"
        );
        assert_eq!(
            &with_menu[pgc + cmd_off + 8..pgc + cmd_off + 16],
            &[0x30, 0x02, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00]
        );

        let pgm_off = u16::from_be_bytes([with_menu[pgc + 0xE6], with_menu[pgc + 0xE7]]) as usize;
        assert_ne!(pgm_off, 0, "menu PGC must include PGC_PGMAP");
        assert_eq!(with_menu[pgc + pgm_off], 1);

        let cpb_off = u16::from_be_bytes([with_menu[pgc + 0xE8], with_menu[pgc + 0xE9]]) as usize;
        let cp = pgc + cpb_off;
        assert_eq!(
            with_menu[cp + 2],
            0xFF,
            "menu cell must set infinite still_time (0xFF)"
        );
        assert_eq!(
            u32::from_be_bytes(with_menu[cp + 8..cp + 12].try_into().unwrap()),
            0
        );
        assert_eq!(
            u32::from_be_bytes(with_menu[cp + 20..cp + 24].try_into().unwrap()),
            11
        );

        // Without menu VOB, pre-command JumpTT 1 runs immediately.
        let no_menu = build_vmg_ifo(4, 0, DvdAspect::Ratio16x9, 30);
        let pre_no_menu = u16::from_be_bytes([no_menu[pgc + cmd_off], no_menu[pgc + cmd_off + 1]]);
        let post_no_menu =
            u16::from_be_bytes([no_menu[pgc + cmd_off + 2], no_menu[pgc + cmd_off + 3]]);
        assert_eq!(pre_no_menu, 1);
        assert_eq!(post_no_menu, 0);
    }

    #[test]
    fn nav_pack_menu_buttons_encode_jumpvts_ptt_with_spec_operand_order() {
        let nav = build_nav_pack(0, 10, 90_000, 180_000, 0, 1, 1, 30, Some(5));
        let pci = 45usize;
        let hli = pci + 0x5E;
        let btn_base = hli + 46;
        assert_eq!(nav[hli + 17], 5);
        for i in 0..5u8 {
            let b = btn_base + usize::from(i) * 18;
            let cmd = &nav[b + 10..b + 18];
            assert_eq!(
                cmd,
                &[0x30, 0x05, 0x00, i + 1, 0x01, 0x01, 0x00, 0x00],
                "button {} must encode JumpVTS_PTT(pttn={}, vtsn=1, vts_ttn=1)",
                i + 1,
                i + 1
            );
        }
    }
}
