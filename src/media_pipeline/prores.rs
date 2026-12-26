//! Pure-Rust SMPTE RDD 36 10-bit 4:2:2 intraframe mezzanine video codec
//! (ProRes 422 Proxy, LT, Standard, and HQ: `apco`, `apcs`, `apcn`, `apch`).
//!
//! Every frame is an independent intra-coded access unit wrapped in the
//! standard `icpf` frame container with explicit 8x8 luma and chroma
//! quantization matrices, progressive 4:2:2 slice partitioning (1/2/4/8
//! macroblocks per slice), 10-bit 8x8 DCT, and adaptive Golomb-Rice /
//! Exp-Golomb DC and AC entropy coding.
//!
//! Zero external libraries, zero unsafe code, and deterministic slice-parallel
//! encoding and decoding with byte-identical output for any worker count.

use crate::media_pipeline::compute::ComputeTopology;

type R<T> = Result<T, String>;

/// SMPTE RDD 36 progressive 8x8 coefficient scan table (Table 9).
const PROGRESSIVE_SCAN: [usize; 64] = [
     0,  1,  8,  9,  2,  3, 10, 11,
    16, 17, 24, 25, 18, 19, 26, 27,
     4,  5, 12, 20, 13,  6,  7, 14,
    21, 28, 29, 22, 15, 23, 30, 31,
    32, 33, 40, 48, 41, 34, 35, 42,
    49, 56, 57, 50, 43, 36, 37, 44,
    51, 58, 59, 52, 45, 38, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

/// First DC codeword descriptor (`rice=5, exp=6, switch=0`).
const FIRST_DC_CB: u8 = 0xB8;
/// Adaptive DC delta codeword table indexed by `prev_code.min(6)`.
const DC_CODEBOOK: [u8; 7] = [0x04, 0x28, 0x28, 0x4D, 0x4D, 0x70, 0x70];
/// Adaptive AC zero-run codeword table indexed by `prev_run.min(15)`.
const RUN_TO_CB: [u8; 16] = [
    0x06, 0x06, 0x05, 0x05, 0x04, 0x29, 0x29, 0x29,
    0x29, 0x28, 0x28, 0x28, 0x28, 0x28, 0x28, 0x4C,
];
/// Adaptive AC level codeword table indexed by `prev_level.min(9)`.
const LEV_TO_CB: [u8; 10] = [
    0x04, 0x0A, 0x05, 0x06, 0x04, 0x28, 0x28, 0x28, 0x28, 0x4C,
];

/// Quantization matrix for ProRes 422 Proxy (`apco`).
const QMAT_PROXY: [u8; 64] = [
     4,  7,  9, 11, 13, 14, 15, 63,
     7,  7, 11, 12, 14, 15, 63, 63,
     9, 11, 13, 14, 15, 63, 63, 63,
    11, 11, 13, 14, 63, 63, 63, 63,
    11, 13, 14, 63, 63, 63, 63, 63,
    13, 14, 63, 63, 63, 63, 63, 63,
    13, 63, 63, 63, 63, 63, 63, 63,
    63, 63, 63, 63, 63, 63, 63, 63,
];

/// Quantization matrix for ProRes 422 LT (`apcs`).
const QMAT_LT: [u8; 64] = [
     4,  5,  6,  7,  9, 11, 13, 15,
     5,  5,  7,  8, 11, 13, 15, 17,
     6,  7,  9, 11, 13, 15, 15, 17,
     7,  7,  9, 11, 13, 15, 17, 19,
     7,  9, 11, 13, 14, 16, 19, 23,
     9, 11, 13, 14, 16, 19, 23, 29,
     9, 11, 13, 15, 17, 21, 28, 35,
    11, 13, 16, 17, 21, 28, 35, 41,
];

/// Quantization matrix for ProRes 422 Standard (`apcn`).
const QMAT_STANDARD: [u8; 64] = [
     4,  4,  5,  5,  6,  7,  7,  9,
     4,  4,  5,  6,  7,  7,  9,  9,
     5,  5,  6,  7,  7,  9,  9, 10,
     5,  5,  6,  7,  7,  9,  9, 10,
     5,  6,  7,  7,  8,  9, 10, 12,
     6,  7,  7,  8,  9, 10, 12, 15,
     6,  7,  7,  9, 10, 11, 14, 17,
     7,  7,  9, 10, 11, 14, 17, 21,
];

/// Quantization matrix for ProRes 422 HQ (`apch`).
const QMAT_HQ: [u8; 64] = [4; 64];

/// Supported SMPTE RDD 36 4:2:2 mezzanine profiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProResProfile {
    /// ProRes 422 Proxy (`apco`).
    Proxy,
    /// ProRes 422 LT (`apcs`).
    Lt,
    /// ProRes 422 Standard (`apcn`).
    Standard,
    /// ProRes 422 HQ (`apch`).
    Hq,
}

impl ProResProfile {
    /// QuickTime / ISO BMFF FourCC for this profile.
    pub const fn fourcc(self) -> [u8; 4] {
        match self {
            Self::Proxy => *b"apco",
            Self::Lt => *b"apcs",
            Self::Standard => *b"apcn",
            Self::Hq => *b"apch",
        }
    }

    /// Parse a FourCC (`apco`, `apcs`, `apcn`, `apch`) into a profile.
    pub fn from_fourcc(tag: &[u8; 4]) -> Option<Self> {
        match tag {
            b"apco" => Some(Self::Proxy),
            b"apcs" => Some(Self::Lt),
            b"apcn" => Some(Self::Standard),
            b"apch" => Some(Self::Hq),
            _ => None,
        }
    }

    /// Human-readable neutral codec descriptor for container metadata.
    pub const fn compressor_name(self) -> &'static str {
        match self {
            Self::Proxy => "ProRes 422 Proxy",
            Self::Lt => "ProRes 422 LT",
            Self::Standard => "ProRes 422",
            Self::Hq => "ProRes 422 HQ",
        }
    }

    /// Standard 8x8 quantization matrix for this profile.
    pub const fn qmat(self) -> &'static [u8; 64] {
        match self {
            Self::Proxy => &QMAT_PROXY,
            Self::Lt => &QMAT_LT,
            Self::Standard => &QMAT_STANDARD,
            Self::Hq => &QMAT_HQ,
        }
    }

    /// Default slice quantization scale for this profile (the profile quant
    /// matrix already carries the profile's frequency-weighting curve).
    pub const fn default_qscale(self) -> u8 {
        match self {
            Self::Proxy => 4,
            Self::Lt => 4,
            Self::Standard => 3,
            Self::Hq => 2,
        }
    }

    /// Target bits per macroblock used to choose slice qscale within profile bounds.
    pub const fn target_bits_per_mb(self) -> usize {
        match self {
            Self::Proxy => 320,
            Self::Lt => 640,
            Self::Standard => 920,
            Self::Hq => 1440,
        }
    }
}

/// Configuration for the pure-Rust SMPTE RDD 36 ProRes 422 encoder.
#[derive(Clone, Debug)]
pub struct ProResEncoder {
    pub width: usize,
    pub height: usize,
    pub fps: (u32, u32),
    pub profile: ProResProfile,
    pub color_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
    pub qscale: u8,
}

impl ProResEncoder {
    pub fn new(
        width: usize,
        height: usize,
        fps: (u32, u32),
        profile: ProResProfile,
        color_primaries: u8,
        transfer_characteristics: u8,
        matrix_coefficients: u8,
    ) -> Self {
        Self {
            width,
            height,
            fps: (fps.0.max(1), fps.1.max(1)),
            profile,
            color_primaries,
            transfer_characteristics,
            matrix_coefficients,
            qscale: profile.default_qscale(),
        }
    }

    /// QuickTime FourCC for this encoder's configured profile.
    pub fn fourcc(&self) -> [u8; 4] {
        self.profile.fourcc()
    }

    /// Encode one top-down 16-bit RGBA frame (`width * height` pixels of `[R, G, B, A]`)
    /// directly into native 10-bit 4:2:2 SMPTE RDD 36 ProRes without any intermediate
    /// 8-bit quantization or 4:2:0 vertical chroma subsampling loss.
    pub fn encode_rgba16(&self, topo: &ComputeTopology, rgba16: &[[u16; 4]]) -> R<Vec<u8>> {
        let pixels = self
            .width
            .checked_mul(self.height)
            .ok_or("ProRes dimensions overflow")?;
        if rgba16.len() < pixels {
            return Err("ProRes encoder received truncated RGBA16 buffer".into());
        }
        let cw = self.width.div_ceil(2);
        let (kr, kb) = match self.matrix_coefficients {
            1 => (0.2126f64, 0.0722f64),
            9 => (0.2627f64, 0.0593f64),
            _ => (0.2990f64, 0.1140f64),
        };
        let kg = 1.0 - kr - kb;
        let mut y10 = vec![512u16; pixels];
        let mut cb10 = vec![512u16; cw * self.height];
        let mut cr10 = vec![512u16; cw * self.height];
        for row in 0..self.height {
            let row_px = row * self.width;
            let row_c = row * cw;
            for cx in 0..cw {
                let x0 = cx * 2;
                let x1 = (x0 + 1).min(self.width - 1);
                let p0 = rgba16[row_px + x0];
                let p1 = rgba16[row_px + x1];
                let (r0, g0, b0) = (
                    f64::from(p0[0]) / 65535.0,
                    f64::from(p0[1]) / 65535.0,
                    f64::from(p0[2]) / 65535.0,
                );
                let (r1, g1, b1) = (
                    f64::from(p1[0]) / 65535.0,
                    f64::from(p1[1]) / 65535.0,
                    f64::from(p1[2]) / 65535.0,
                );

                let y0_n = kr * r0 + kg * g0 + kb * b0;
                let y1_n = kr * r1 + kg * g1 + kb * b1;
                y10[row_px + x0] = (64.0 + y0_n * 876.0).round().clamp(64.0, 940.0) as u16;
                if x1 != x0 {
                    y10[row_px + x1] = (64.0 + y1_n * 876.0).round().clamp(64.0, 940.0) as u16;
                }

                let r_avg = (r0 + r1) * 0.5;
                let g_avg = (g0 + g1) * 0.5;
                let b_avg = (b0 + b1) * 0.5;
                let y_avg = kr * r_avg + kg * g_avg + kb * b_avg;
                let cb_n = (b_avg - y_avg) / (2.0 * (1.0 - kb));
                let cr_n = (r_avg - y_avg) / (2.0 * (1.0 - kr));
                cb10[row_c + cx] = (512.0 + cb_n * 896.0).round().clamp(64.0, 960.0) as u16;
                cr10[row_c + cx] = (512.0 + cr_n * 896.0).round().clamp(64.0, 960.0) as u16;
            }
        }
        self.encode_yuv422_10bit(topo, &y10, &cb10, &cr10)
    }

    /// Encode one top-down BGRA8888 frame directly into native 10-bit 4:2:2
    /// SMPTE RDD 36 ProRes without any 4:2:0 vertical chroma subsampling loss.
    pub fn encode_bgra(&self, topo: &ComputeTopology, bgra: &[u8]) -> R<Vec<u8>> {
        let pixels = self
            .width
            .checked_mul(self.height)
            .ok_or("ProRes dimensions overflow")?;
        if bgra.len() < pixels * 4 {
            return Err("ProRes encoder received truncated BGRA buffer".into());
        }
        let cw = self.width.div_ceil(2);
        let (kr, kb) = match self.matrix_coefficients {
            1 => (0.2126f64, 0.0722f64),
            9 => (0.2627f64, 0.0593f64),
            _ => (0.2990f64, 0.1140f64),
        };
        let kg = 1.0 - kr - kb;
        let mut y10 = vec![512u16; pixels];
        let mut cb10 = vec![512u16; cw * self.height];
        let mut cr10 = vec![512u16; cw * self.height];
        for row in 0..self.height {
            let row_px = row * self.width;
            let row_c = row * cw;
            for cx in 0..cw {
                let x0 = cx * 2;
                let x1 = (x0 + 1).min(self.width - 1);
                let p0 = (row_px + x0) * 4;
                let p1 = (row_px + x1) * 4;
                let (r0, g0, b0) = (f64::from(bgra[p0 + 2]), f64::from(bgra[p0 + 1]), f64::from(bgra[p0]));
                let (r1, g1, b1) = (f64::from(bgra[p1 + 2]), f64::from(bgra[p1 + 1]), f64::from(bgra[p1]));

                let y0_n = (kr * r0 + kg * g0 + kb * b0) / 255.0;
                let y1_n = (kr * r1 + kg * g1 + kb * b1) / 255.0;
                y10[row_px + x0] = (64.0 + y0_n * 876.0).round().clamp(64.0, 940.0) as u16;
                if x1 != x0 {
                    y10[row_px + x1] = (64.0 + y1_n * 876.0).round().clamp(64.0, 940.0) as u16;
                }

                let r_avg = (r0 + r1) * 0.5 / 255.0;
                let g_avg = (g0 + g1) * 0.5 / 255.0;
                let b_avg = (b0 + b1) * 0.5 / 255.0;
                let y_avg = kr * r_avg + kg * g_avg + kb * b_avg;
                let cb_n = (b_avg - y_avg) / (2.0 * (1.0 - kb));
                let cr_n = (r_avg - y_avg) / (2.0 * (1.0 - kr));
                cb10[row_c + cx] = (512.0 + cb_n * 896.0).round().clamp(64.0, 960.0) as u16;
                cr10[row_c + cx] = (512.0 + cr_n * 896.0).round().clamp(64.0, 960.0) as u16;
            }
        }
        self.encode_yuv422_10bit(topo, &y10, &cb10, &cr10)
    }

    /// Encode one planar YUV 4:2:0 8-bit frame into a complete SMPTE RDD 36
    /// 10-bit 4:2:2 intraframe access unit (promoting 4:2:0 chroma to 4:2:2
    /// with vertical linear interpolation and 8-to-10-bit precision expansion).
    pub fn encode_yuv420p(
        &self,
        topo: &ComputeTopology,
        y: &[u8],
        u: &[u8],
        v: &[u8],
    ) -> R<Vec<u8>> {
        let pixels = self
            .width
            .checked_mul(self.height)
            .ok_or("ProRes dimensions overflow")?;
        let cw = self.width.div_ceil(2);
        let ch_420 = self.height.div_ceil(2);
        if y.len() < pixels || u.len() < cw * ch_420 || v.len() < cw * ch_420 {
            return Err("ProRes encoder received truncated YUV420p planes".into());
        }
        let mut y10 = vec![512u16; pixels];
        for (dst, &src) in y10.iter_mut().zip(&y[..pixels]) {
            *dst = (u16::from(src) << 2) | (u16::from(src) >> 6);
        }
        let mut cb10 = vec![512u16; cw * self.height];
        let mut cr10 = vec![512u16; cw * self.height];
        for row in 0..self.height {
            let r0 = (row / 2).min(ch_420 - 1);
            let r1 = if row % 2 == 0 {
                r0
            } else {
                (r0 + 1).min(ch_420 - 1)
            };
            let dst_off = row * cw;
            let src0 = r0 * cw;
            let src1 = r1 * cw;
            for col in 0..cw {
                let u0 = (u16::from(u[src0 + col]) << 2) | (u16::from(u[src0 + col]) >> 6);
                let u1 = (u16::from(u[src1 + col]) << 2) | (u16::from(u[src1 + col]) >> 6);
                let v0 = (u16::from(v[src0 + col]) << 2) | (u16::from(v[src0 + col]) >> 6);
                let v1 = (u16::from(v[src1 + col]) << 2) | (u16::from(v[src1 + col]) >> 6);
                cb10[dst_off + col] = (u0 + u1 + 1) >> 1;
                cr10[dst_off + col] = (v0 + v1 + 1) >> 1;
            }
        }
        self.encode_yuv422_10bit(topo, &y10, &cb10, &cr10)
    }

    /// Encode one planar 10-bit 4:2:2 picture (`y10`: `w * h`, `cb10`/`cr10`: `ceil(w/2) * h`)
    /// into a complete SMPTE RDD 36 intraframe access unit.
    pub fn encode_yuv422_10bit(
        &self,
        topo: &ComputeTopology,
        y10: &[u16],
        cb10: &[u16],
        cr10: &[u16],
    ) -> R<Vec<u8>> {
        if self.width < 16 || self.height < 16 || self.width > u16::MAX as usize || self.height > u16::MAX as usize {
            return Err("ProRes requires picture dimensions between 16 and 65535".into());
        }
        let cw = self.width.div_ceil(2);
        if y10.len() < self.width * self.height || cb10.len() < cw * self.height || cr10.len() < cw * self.height {
            return Err("ProRes 10-bit 4:2:2 plane length is too small".into());
        }

        let mb_w = self.width.div_ceil(16);
        let mb_h = self.height.div_ceil(16);
        let slice_widths = row_slice_widths(mb_w, 8);
        let slices_per_row = slice_widths.len();
        let total_slices = mb_h * slices_per_row;
        if total_slices > u16::MAX as usize {
            return Err("ProRes slice count exceeds 16-bit header capacity".into());
        }

        let qmat = self.profile.qmat();
        let base_qscale = self.qscale.clamp(1, 128);
        let target_bits_per_mb = self.profile.target_bits_per_mb();
        let workers = topo.active_workers(mb_h).max(1);

        // Encode every macroblock row independently (deterministic raster slice order)
        // using safe scoped slices with zero unsafe code.
        let mut slice_blobs: Vec<Vec<u8>> = vec![Vec::new(); total_slices];
        let rows_per_band = mb_h.div_ceil(workers).max(1);
        let width = self.width;
        let height = self.height;
        let slice_widths_ref = &slice_widths;
        let slices_per_band = rows_per_band * slices_per_row;

        if workers <= 1 || mb_h <= rows_per_band {
            for mby in 0..mb_h {
                let mut mb_col = 0usize;
                for (si, &sw) in slice_widths_ref.iter().enumerate() {
                    slice_blobs[mby * slices_per_row + si] = encode_slice(
                        y10,
                        cb10,
                        cr10,
                        width,
                        height,
                        cw,
                        mb_col,
                        mby,
                        sw,
                        qmat,
                        base_qscale,
                        target_bits_per_mb,
                    );
                    mb_col += sw;
                }
            }
        } else {
            std::thread::scope(|scope| {
                for (band, chunk) in slice_blobs.chunks_mut(slices_per_band).enumerate() {
                    let y_start = band * rows_per_band;
                    let y_end = (y_start + rows_per_band).min(mb_h);
                    scope.spawn(move || {
                        for mby in y_start..y_end {
                            let local_row = mby - y_start;
                            let mut mb_col = 0usize;
                            for (si, &sw) in slice_widths_ref.iter().enumerate() {
                                chunk[local_row * slices_per_row + si] = encode_slice(
                                    y10,
                                    cb10,
                                    cr10,
                                    width,
                                    height,
                                    cw,
                                    mb_col,
                                    mby,
                                    sw,
                                    qmat,
                                    base_qscale,
                                    target_bits_per_mb,
                                );
                                mb_col += sw;
                            }
                        }
                    });
                }
            });
        }

        let slice_data_bytes: usize = slice_blobs.iter().map(Vec::len).sum();
        let pic_header_bytes = 8usize;
        let slice_table_bytes = total_slices * 2;
        let picture_size = pic_header_bytes + slice_table_bytes + slice_data_bytes;
        let frame_header_size: u16 = 148;
        let frame_size = 8 + usize::from(frame_header_size) + picture_size;

        let mut out = Vec::with_capacity(frame_size);
        // Frame container atom (`frame_size`, `icpf`).
        out.extend_from_slice(&(frame_size as u32).to_be_bytes());
        out.extend_from_slice(b"icpf");
        // Frame header (148 bytes: 20 fixed + 64 luma qmat + 64 chroma qmat).
        out.extend_from_slice(&frame_header_size.to_be_bytes());
        out.extend_from_slice(&0u16.to_be_bytes()); // version = 0 (4:2:2)
        out.extend_from_slice(b"disc"); // neutral creator identifier
        out.extend_from_slice(&(self.width as u16).to_be_bytes());
        out.extend_from_slice(&(self.height as u16).to_be_bytes());
        out.push(0x80); // chroma_format = 2 (4:2:2), interlace_mode = 0 (progressive)
        let fr_code = frame_rate_code(self.fps);
        out.push((1u8 << 4) | (fr_code & 0x0F)); // aspect 1:1 + frame rate code
        out.push(self.color_primaries);
        out.push(self.transfer_characteristics);
        out.push(self.matrix_coefficients);
        out.push(0x40); // source_format = 4 (4:2:2), alpha_channel_type = 0
        out.push(0x00); // reserved
        out.push(0x03); // load_luma_quant_matrix = 1, load_chroma_quant_matrix = 1
        out.extend_from_slice(qmat);
        out.extend_from_slice(qmat);

        // Picture header (8 bytes).
        out.push((pic_header_bytes as u8) << 3);
        out.extend_from_slice(&(picture_size as u32).to_be_bytes());
        out.extend_from_slice(&(total_slices as u16).to_be_bytes());
        out.push(3u8 << 4); // log2(desired_slice_width_mbs = 8) = 3, log2(slice_height = 1) = 0

        // Slice size table (u16 BE per slice).
        for blob in &slice_blobs {
            let sz = u16::try_from(blob.len()).map_err(|_| "ProRes slice exceeded 65535 bytes")?;
            out.extend_from_slice(&sz.to_be_bytes());
        }
        // Slice payloads in raster order.
        for blob in slice_blobs {
            out.extend_from_slice(&blob);
        }
        debug_assert_eq!(out.len(), frame_size);
        Ok(out)
    }
}

/// Decoded SMPTE RDD 36 picture (8-bit RGB24 plus header metadata).
#[derive(Clone, Debug)]
pub struct DecodedProResFrame {
    pub width: usize,
    pub height: usize,
    pub chroma_format: u8,
    pub slice_count: usize,
    pub rgb24: Vec<u8>,
}

/// Decoded SMPTE RDD 36 picture preserving full 10-bit 4:2:2 precision as
/// 16-bit RGBA plus 8-bit RGB24 display samples and raw 10-bit YCbCr planes.
#[derive(Clone, Debug)]
pub struct DecodedProResFrame16 {
    pub width: usize,
    pub height: usize,
    pub chroma_format: u8,
    pub slice_count: usize,
    pub y10: Vec<u16>,
    pub cb10: Vec<u16>,
    pub cr10: Vec<u16>,
    pub rgb24: Vec<u8>,
    pub rgba16: Vec<[u16; 4]>,
}

struct DecodedProResPlanes {
    width: usize,
    height: usize,
    chroma_format: u8,
    matrix: u8,
    slice_count: usize,
    y10: Vec<u16>,
    cb10: Vec<u16>,
    cr10: Vec<u16>,
}

fn decode_frame_planes_10bit(data: &[u8]) -> R<DecodedProResPlanes> {
    if data.len() < 28 || &data[4..8] != b"icpf" {
        return Err("Not a valid SMPTE RDD 36 ProRes frame".into());
    }
    let declared_size = u32::from_be_bytes([data[0], data[1], data[2], data[3]]) as usize;
    if declared_size > data.len() || declared_size < 28 {
        return Err("Truncated ProRes frame container".into());
    }
    let hdr_size = u16::from_be_bytes([data[8], data[9]]) as usize;
    if hdr_size < 20 || 8 + hdr_size > declared_size {
        return Err("Invalid ProRes frame header size".into());
    }
    let width = u16::from_be_bytes([data[16], data[17]]) as usize;
    let height = u16::from_be_bytes([data[18], data[19]]) as usize;
    if width == 0 || height == 0 {
        return Err("ProRes frame has zero dimensions".into());
    }
    let flags = data[20];
    let chroma_format = (flags >> 6) & 0x03;
    if chroma_format != 2 {
        return Err(format!("Unsupported ProRes chroma format code {chroma_format} (expected 4:2:2)"));
    }
    let matrix = data[24];
    let qflags = data[27];
    let mut q_cursor = 28usize;
    let luma_qmat: [u8; 64] = if (qflags & 0x02) != 0 {
        if q_cursor + 64 > 8 + hdr_size {
            return Err("Truncated ProRes luma quantization matrix".into());
        }
        let mut m = [4u8; 64];
        m.copy_from_slice(&data[q_cursor..q_cursor + 64]);
        q_cursor += 64;
        m
    } else {
        [4u8; 64]
    };
    let chroma_qmat: [u8; 64] = if (qflags & 0x01) != 0 {
        if q_cursor + 64 > 8 + hdr_size {
            return Err("Truncated ProRes chroma quantization matrix".into());
        }
        let mut m = [4u8; 64];
        m.copy_from_slice(&data[q_cursor..q_cursor + 64]);
        m
    } else {
        luma_qmat
    };

    let pic_start = 8 + hdr_size;
    if pic_start + 8 > declared_size {
        return Err("Truncated ProRes picture header".into());
    }
    let pic_hdr_size = (data[pic_start] >> 3) as usize;
    if pic_hdr_size < 8 || pic_start + pic_hdr_size > declared_size {
        return Err("Invalid ProRes picture header size".into());
    }
    let slice_count = u16::from_be_bytes([data[pic_start + 5], data[pic_start + 6]]) as usize;
    let log2_sw = (data[pic_start + 7] >> 4) as u32;
    let max_slice_mbs = 1usize.checked_shl(log2_sw).unwrap_or(8).clamp(1, 8);
    let table_start = pic_start + pic_hdr_size;
    let table_end = table_start
        .checked_add(slice_count.checked_mul(2).ok_or("ProRes slice table overflow")?)
        .ok_or("ProRes slice table overflow")?;
    if table_end > declared_size {
        return Err("Truncated ProRes slice size table".into());
    }

    let mb_w = width.div_ceil(16);
    let mb_h = height.div_ceil(16);
    let slice_widths = row_slice_widths(mb_w, max_slice_mbs);
    if slice_count != mb_h * slice_widths.len() {
        return Err(format!(
            "ProRes slice count mismatch: header has {slice_count}, geometry expects {}",
            mb_h * slice_widths.len()
        ));
    }

    let cw = width.div_ceil(2);
    let mut y10 = vec![512u16; width * height];
    let mut cb10 = vec![512u16; cw * height];
    let mut cr10 = vec![512u16; cw * height];

    let mut payload_pos = table_end;
    let mut slice_idx = 0usize;
    for mby in 0..mb_h {
        let mut mb_col = 0usize;
        for &sw in &slice_widths {
            let sz_off = table_start + slice_idx * 2;
            let slice_len = u16::from_be_bytes([data[sz_off], data[sz_off + 1]]) as usize;
            if slice_len < 6 || payload_pos + slice_len > declared_size {
                return Err("Truncated ProRes slice payload".into());
            }
            let slice = &data[payload_pos..payload_pos + slice_len];
            decode_slice(
                slice,
                sw,
                &luma_qmat,
                &chroma_qmat,
                mb_col,
                mby,
                width,
                height,
                cw,
                &mut y10,
                &mut cb10,
                &mut cr10,
            )?;
            payload_pos += slice_len;
            mb_col += sw;
            slice_idx += 1;
        }
    }

    Ok(DecodedProResPlanes {
        width,
        height,
        chroma_format,
        matrix,
        slice_count,
        y10,
        cb10,
        cr10,
    })
}

/// Decode one SMPTE RDD 36 ProRes 422 frame preserving full 10-bit precision
/// into both 16-bit RGBA and 8-bit RGB24 buffers.
pub fn decode_frame_rgba16(data: &[u8]) -> R<DecodedProResFrame16> {
    let p = decode_frame_planes_10bit(data)?;
    let cw = p.width.div_ceil(2);
    let pixels = p.width * p.height;
    let mut rgb24 = vec![0u8; pixels * 3];
    let mut rgba16 = vec![[0u16, 0, 0, u16::MAX]; pixels];
    for row in 0..p.height {
        for col in 0..p.width {
            let y10 = f64::from(p.y10[row * p.width + col]);
            let cb10 = f64::from(p.cb10[row * cw + (col / 2).min(cw - 1)]);
            let cr10 = f64::from(p.cr10[row * cw + (col / 2).min(cw - 1)]);
            let (r16, g16, b16) = yuv10_to_rgb16(y10, cb10, cr10, p.matrix);
            let idx = row * p.width + col;
            rgba16[idx] = [r16, g16, b16, u16::MAX];
            let at = idx * 3;
            rgb24[at] = ((u32::from(r16) * 255 + 32767) / 65535) as u8;
            rgb24[at + 1] = ((u32::from(g16) * 255 + 32767) / 65535) as u8;
            rgb24[at + 2] = ((u32::from(b16) * 255 + 32767) / 65535) as u8;
        }
    }
    Ok(DecodedProResFrame16 {
        width: p.width,
        height: p.height,
        chroma_format: p.chroma_format,
        slice_count: p.slice_count,
        y10: p.y10,
        cb10: p.cb10,
        cr10: p.cr10,
        rgb24,
        rgba16,
    })
}

/// Decode one SMPTE RDD 36 ProRes 422 frame into RGB24 pixels.
pub fn decode_frame_rgb24(data: &[u8]) -> R<DecodedProResFrame> {
    let p = decode_frame_planes_10bit(data)?;
    let cw = p.width.div_ceil(2);
    let mut rgb24 = vec![0u8; p.width * p.height * 3];
    for row in 0..p.height {
        for col in 0..p.width {
            let y_val = f64::from(p.y10[row * p.width + col]) / 4.0;
            let cb_val = f64::from(p.cb10[row * cw + (col / 2).min(cw - 1)]) / 4.0;
            let cr_val = f64::from(p.cr10[row * cw + (col / 2).min(cw - 1)]) / 4.0;
            let (r, g, b) = yuv_to_rgb8(y_val, cb_val, cr_val, p.matrix);
            let at = (row * p.width + col) * 3;
            rgb24[at] = r;
            rgb24[at + 1] = g;
            rgb24[at + 2] = b;
        }
    }

    Ok(DecodedProResFrame {
        width: p.width,
        height: p.height,
        chroma_format: p.chroma_format,
        slice_count: p.slice_count,
        rgb24,
    })
}

fn yuv10_to_rgb16(y10: f64, cb10: f64, cr10: f64, matrix: u8) -> (u16, u16, u16) {
    let y_n = (y10 - 64.0) / 876.0;
    let u_n = (cb10 - 512.0) / 896.0;
    let v_n = (cr10 - 512.0) / 896.0;
    let (kr, kb) = match matrix {
        1 => (0.2126, 0.0722), // BT.709
        9 => (0.2627, 0.0593), // BT.2020
        _ => (0.2990, 0.1140), // BT.601
    };
    let kg = 1.0 - kr - kb;
    let r = (y_n + 2.0 * (1.0 - kr) * v_n).clamp(0.0, 1.0) * 65535.0;
    let b = (y_n + 2.0 * (1.0 - kb) * u_n).clamp(0.0, 1.0) * 65535.0;
    let g = (y_n - (2.0 * kr * (1.0 - kr) / kg) * v_n - (2.0 * kb * (1.0 - kb) / kg) * u_n)
        .clamp(0.0, 1.0)
        * 65535.0;
    (r.round() as u16, g.round() as u16, b.round() as u16)
}

fn yuv_to_rgb8(y: f64, cb: f64, cr: f64, matrix: u8) -> (u8, u8, u8) {
    let y_c = (y - 16.0).max(0.0) * (255.0 / 219.0);
    let u = (cb - 128.0) * (255.0 / 224.0);
    let v = (cr - 128.0) * (255.0 / 224.0);
    let (kr, kb) = match matrix {
        1 => (0.2126, 0.0722), // BT.709
        9 => (0.2627, 0.0593), // BT.2020
        _ => (0.2990, 0.1140), // BT.601
    };
    let kg = 1.0 - kr - kb;
    let r = y_c + 2.0 * (1.0 - kr) * v;
    let b = y_c + 2.0 * (1.0 - kb) * u;
    let g = y_c - (2.0 * kr * (1.0 - kr) / kg) * v - (2.0 * kb * (1.0 - kb) / kg) * u;
    (
        r.round().clamp(0.0, 255.0) as u8,
        g.round().clamp(0.0, 255.0) as u8,
        b.round().clamp(0.0, 255.0) as u8,
    )
}

fn frame_rate_code(fps: (u32, u32)) -> u8 {
    let r = f64::from(fps.0) / f64::from(fps.1.max(1));
    const RATES: [(f64, u8); 8] = [
        (24000.0 / 1001.0, 1),
        (24.0, 2),
        (25.0, 3),
        (30000.0 / 1001.0, 4),
        (30.0, 5),
        (50.0, 6),
        (60000.0 / 1001.0, 7),
        (60.0, 8),
    ];
    for &(target, code) in &RATES {
        if (r - target).abs() <= 0.02 {
            return code;
        }
    }
    0
}

/// Partition one macroblock row into SMPTE RDD 36 power-of-two slice widths.
fn row_slice_widths(mb_w: usize, max_slice_mbs: usize) -> Vec<usize> {
    let mut widths = Vec::new();
    let mut rem = mb_w;
    let mut step = max_slice_mbs.min(8).max(1);
    while rem > 0 {
        while rem >= step {
            widths.push(step);
            rem -= step;
        }
        step >>= 1;
        if step == 0 {
            break;
        }
    }
    widths
}

fn decode_qscale(raw: u8) -> i32 {
    if raw <= 128 {
        i32::from(raw.max(1))
    } else {
        128 + (i32::from(raw) - 128) * 4
    }
}

/// Precomputed 8x8 orthonormal cosine matrix `C[k][n] = alpha(k) * cos((2n+1)*k*pi/16)`.
fn dct_basis() -> [[f64; 8]; 8] {
    let mut c = [[0.0f64; 8]; 8];
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    for k in 0..8 {
        let alpha = if k == 0 { inv_sqrt2 } else { 1.0 } * 0.5;
        for n in 0..8 {
            c[k][n] = alpha * (((2 * n + 1) * k) as f64 * std::f64::consts::PI / 16.0).cos();
        }
    }
    c
}

fn forward_dct_8x8(samples: &[f64; 64]) -> [f64; 64] {
    let basis = dct_basis();
    let mut tmp = [0.0f64; 64];
    for y in 0..8 {
        for u in 0..8 {
            let mut sum = 0.0;
            for x in 0..8 {
                sum += samples[y * 8 + x] * basis[u][x];
            }
            tmp[y * 8 + u] = sum;
        }
    }
    let mut out = [0.0f64; 64];
    for v in 0..8 {
        for u in 0..8 {
            let mut sum = 0.0;
            for y in 0..8 {
                sum += basis[v][y] * tmp[y * 8 + u];
            }
            // Scale by 8 to match SMPTE RDD 36 Section 7.2 coefficient scaling.
            out[v * 8 + u] = sum * 8.0;
        }
    }
    out
}

fn inverse_dct_8x8(coeffs: &[f64; 64]) -> [f64; 64] {
    let basis = dct_basis();
    let mut tmp = [0.0f64; 64];
    for v in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0;
            for u in 0..8 {
                sum += (coeffs[v * 8 + u] / 8.0) * basis[u][x];
            }
            tmp[v * 8 + x] = sum;
        }
    }
    let mut out = [0.0f64; 64];
    for y in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0;
            for v in 0..8 {
                sum += basis[v][y] * tmp[v * 8 + x];
            }
            out[y * 8 + x] = sum;
        }
    }
    out
}

struct BitOut {
    bytes: Vec<u8>,
    acc: u64,
    bits: u32,
}

impl BitOut {
    fn new() -> Self {
        Self {
            bytes: Vec::with_capacity(256),
            acc: 0,
            bits: 0,
        }
    }

    #[inline]
    fn put(&mut self, value: u32, count: u32) {
        if count == 0 {
            return;
        }
        let mask = if count >= 32 { u32::MAX } else { (1u32 << count) - 1 };
        self.acc = (self.acc << count) | u64::from(value & mask);
        self.bits += count;
        while self.bits >= 8 {
            self.bits -= 8;
            self.bytes.push((self.acc >> self.bits) as u8);
        }
    }

    fn put_zeros(&mut self, mut count: u32) {
        while count > 24 {
            self.put(0, 24);
            count -= 24;
        }
        if count > 0 {
            self.put(0, count);
        }
    }

    fn encode_codeword(&mut self, val: u32, cb: u8) {
        let rice_order = u32::from(cb >> 5);
        let exp_order = u32::from((cb >> 2) & 7);
        let switch_bits = u32::from(cb & 3);
        let first_exp = (switch_bits + 1) << rice_order;
        if val < first_exp {
            let q = val >> rice_order;
            self.put_zeros(q);
            self.put(1, 1);
            if rice_order > 0 {
                self.put(val, rice_order);
            }
        } else {
            let adj = val - first_exp + (1u32 << exp_order);
            let adj_bits = 32 - adj.leading_zeros();
            let zeros = (adj_bits - exp_order - 1) + (switch_bits + 1);
            self.put_zeros(zeros);
            self.put(adj, adj_bits);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.bytes.push((self.acc << (8 - self.bits)) as u8);
        }
        self.bytes
    }
}

struct BitIn<'a> {
    bytes: &'a [u8],
    bit_pos: usize,
    total_bits: usize,
}

impl<'a> BitIn<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            bit_pos: 0,
            total_bits: bytes.len() * 8,
        }
    }

    #[inline]
    fn bits_left(&self) -> usize {
        self.total_bits.saturating_sub(self.bit_pos)
    }

    #[inline]
    fn read_bit(&mut self) -> Option<u32> {
        if self.bit_pos >= self.total_bits {
            return None;
        }
        let byte = self.bytes[self.bit_pos >> 3];
        let shift = 7 - (self.bit_pos & 7);
        self.bit_pos += 1;
        Some(u32::from((byte >> shift) & 1))
    }

    #[inline]
    fn read_bits(&mut self, count: u32) -> Option<u32> {
        if count == 0 {
            return Some(0);
        }
        if self.bits_left() < count as usize {
            return None;
        }
        let mut out = 0u32;
        for _ in 0..count {
            out = (out << 1) | self.read_bit()?;
        }
        Some(out)
    }

    fn decode_codeword(&mut self, cb: u8) -> Option<u32> {
        let rice_order = u32::from(cb >> 5);
        let exp_order = u32::from((cb >> 2) & 7);
        let switch_bits = u32::from(cb & 3);
        let mut q = 0u32;
        loop {
            let bit = self.read_bit()?;
            if bit == 1 {
                break;
            }
            q += 1;
            if q > 28 {
                return None;
            }
        }
        if q <= switch_bits {
            let rem = self.read_bits(rice_order)?;
            Some((q << rice_order) | rem)
        } else {
            let rem_bits = (q - (switch_bits + 1)) + exp_order;
            if rem_bits > 28 {
                return None;
            }
            let tail = self.read_bits(rem_bits)?;
            let adj = (1u32 << rem_bits) | tail;
            let first_exp = (switch_bits + 1) << rice_order;
            adj.checked_sub(1u32 << exp_order)
                .and_then(|v| v.checked_add(first_exp))
        }
    }
}

#[inline]
fn signed_to_code(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}

#[inline]
fn code_to_signed(c: u32) -> i32 {
    ((c >> 1) as i32) ^ -((c & 1) as i32)
}

fn encode_plane_coeffs(blocks: &[[i32; 64]]) -> Vec<u8> {
    let mut bw = BitOut::new();
    // 1. Differential DC coding across all blocks in the slice.
    let first_dc = blocks[0][0];
    bw.encode_codeword(signed_to_code(first_dc), FIRST_DC_CB);
    let mut prev_dc = first_dc;
    let mut prev_code = 5u32;
    let mut sign = 0i32;
    for blk in &blocks[1..] {
        let diff = blk[0] - prev_dc;
        let delta = (diff ^ sign) - sign;
        let code = signed_to_code(delta);
        let cb = DC_CODEBOOK[prev_code.min(6) as usize];
        bw.encode_codeword(code, cb);
        if code != 0 {
            sign ^= -((code & 1) as i32);
        } else {
            sign = 0;
        }
        prev_code = code;
        prev_dc = blk[0];
    }

    // 2. Interleaved AC (run, level) coding in SMPTE RDD 36 progressive scan order.
    let mut prev_run = 4usize;
    let mut prev_level = 2usize;
    let mut run = 0u32;
    for &scan_idx in &PROGRESSIVE_SCAN[1..] {
        for blk in blocks {
            let level = blk[scan_idx];
            if level == 0 {
                run += 1;
            } else {
                bw.encode_codeword(run, RUN_TO_CB[prev_run.min(15)]);
                let abs_level = level.unsigned_abs();
                bw.encode_codeword(abs_level - 1, LEV_TO_CB[prev_level.min(9)]);
                bw.put(u32::from(level < 0), 1);
                prev_run = run as usize;
                prev_level = abs_level as usize;
                run = 0;
            }
        }
    }
    bw.finish()
}

fn decode_plane_coeffs(payload: &[u8], block_count: usize) -> R<Vec<[i32; 64]>> {
    let mut br = BitIn::new(payload);
    let mut blocks = vec![[0i32; 64]; block_count];
    if block_count == 0 {
        return Ok(blocks);
    }
    let first_code = br
        .decode_codeword(FIRST_DC_CB)
        .ok_or("Truncated ProRes first DC codeword")?;
    let mut prev_dc = code_to_signed(first_code);
    blocks[0][0] = prev_dc;
    let mut prev_code = 5u32;
    let mut sign = 0i32;
    for blk in &mut blocks[1..] {
        let cb = DC_CODEBOOK[prev_code.min(6) as usize];
        let code = br
            .decode_codeword(cb)
            .ok_or("Truncated ProRes DC delta codeword")?;
        if code != 0 {
            sign ^= -((code & 1) as i32);
        } else {
            sign = 0;
        }
        let mag = ((code + 1) >> 1) as i32;
        let diff = (mag ^ sign) - sign;
        prev_dc = prev_dc.saturating_add(diff);
        blk[0] = prev_dc;
        prev_code = code;
    }

    let mut prev_run = 4usize;
    let mut prev_level = 2usize;
    let total_ac = block_count * 63;
    let mut pos = 0usize;
    while pos < total_ac && br.bits_left() > 0 {
        let Some(run) = br.decode_codeword(RUN_TO_CB[prev_run.min(15)]) else {
            break;
        };
        pos = match pos.checked_add(run as usize) {
            Some(p) if p < total_ac => p,
            _ => break,
        };
        let Some(level_m1) = br.decode_codeword(LEV_TO_CB[prev_level.min(9)]) else {
            break;
        };
        let Some(neg) = br.read_bit() else {
            break;
        };
        let abs_level = level_m1 + 1;
        let level = if neg != 0 {
            -(abs_level as i32)
        } else {
            abs_level as i32
        };
        let scan_pos = 1 + (pos / block_count);
        let blk_idx = pos % block_count;
        blocks[blk_idx][PROGRESSIVE_SCAN[scan_pos]] = level;
        prev_run = run as usize;
        prev_level = abs_level as usize;
        pos += 1;
    }
    Ok(blocks)
}

#[allow(clippy::too_many_arguments)]
fn extract_block_10bit(
    plane: &[u16],
    stride: usize,
    height: usize,
    x0: usize,
    y0: usize,
) -> [f64; 64] {
    let mut block = [0.0f64; 64];
    for dy in 0..8 {
        let sy = (y0 + dy).min(height - 1);
        for dx in 0..8 {
            let sx = (x0 + dx).min(stride - 1);
            block[dy * 8 + dx] = f64::from(plane[sy * stride + sx]) - 512.0;
        }
    }
    block
}

fn quantize_block(dct: &[f64; 64], qmat: &[u8; 64], qscale: i32) -> [i32; 64] {
    let mut q = [0i32; 64];
    for i in 0..64 {
        let step = f64::from(i32::from(qmat[i]) * qscale) * 0.25;
        q[i] = (dct[i] / step.max(0.25)).round() as i32;
    }
    q
}

fn dequantize_block(q: &[i32; 64], qmat: &[u8; 64], qscale: i32) -> [f64; 64] {
    let mut dct = [0.0f64; 64];
    for i in 0..64 {
        let step = f64::from(i32::from(qmat[i]) * qscale) * 0.25;
        dct[i] = f64::from(q[i]) * step;
    }
    dct
}

#[allow(clippy::too_many_arguments)]
fn encode_slice(
    y10: &[u16],
    cb10: &[u16],
    cr10: &[u16],
    width: usize,
    height: usize,
    cw: usize,
    mb_col: usize,
    mb_row: usize,
    slice_mbs: usize,
    qmat: &[u8; 64],
    base_qscale: u8,
    target_bits_per_mb: usize,
) -> Vec<u8> {
    // Compute forward 8x8 DCTs once for this slice (4 Y, 2 Cb, 2 Cr blocks per MB).
    let mut y_dcts = Vec::with_capacity(slice_mbs * 4);
    let mut cb_dcts = Vec::with_capacity(slice_mbs * 2);
    let mut cr_dcts = Vec::with_capacity(slice_mbs * 2);
    for m in 0..slice_mbs {
        let bx = (mb_col + m) * 16;
        let by = mb_row * 16;
        y_dcts.push(forward_dct_8x8(&extract_block_10bit(y10, width, height, bx, by)));
        y_dcts.push(forward_dct_8x8(&extract_block_10bit(y10, width, height, bx + 8, by)));
        y_dcts.push(forward_dct_8x8(&extract_block_10bit(y10, width, height, bx, by + 8)));
        y_dcts.push(forward_dct_8x8(&extract_block_10bit(y10, width, height, bx + 8, by + 8)));
        let cx = (mb_col + m) * 8;
        cb_dcts.push(forward_dct_8x8(&extract_block_10bit(cb10, cw, height, cx, by)));
        cb_dcts.push(forward_dct_8x8(&extract_block_10bit(cb10, cw, height, cx, by + 8)));
        cr_dcts.push(forward_dct_8x8(&extract_block_10bit(cr10, cw, height, cx, by)));
        cr_dcts.push(forward_dct_8x8(&extract_block_10bit(cr10, cw, height, cx, by + 8)));
    }

    let max_slice_bytes = ((target_bits_per_mb * slice_mbs) / 8).clamp(512, 60_000);
    let mut chosen_q = base_qscale.clamp(1, 128);
    let (y_bytes, cb_bytes, cr_bytes) = loop {
        let qs = i32::from(chosen_q);
        let y_q: Vec<[i32; 64]> = y_dcts.iter().map(|d| quantize_block(d, qmat, qs)).collect();
        let cb_q: Vec<[i32; 64]> = cb_dcts.iter().map(|d| quantize_block(d, qmat, qs)).collect();
        let cr_q: Vec<[i32; 64]> = cr_dcts.iter().map(|d| quantize_block(d, qmat, qs)).collect();
        let yb = encode_plane_coeffs(&y_q);
        let cbb = encode_plane_coeffs(&cb_q);
        let crb = encode_plane_coeffs(&cr_q);
        let total = 6 + yb.len() + cbb.len() + crb.len();
        if (total <= max_slice_bytes && total <= 65_000) || chosen_q >= 128 {
            break (yb, cbb, crb);
        }
        chosen_q = (chosen_q.saturating_add((chosen_q / 2).max(2))).min(128);
    };

    let mut slice = Vec::with_capacity(6 + y_bytes.len() + cb_bytes.len() + cr_bytes.len());
    slice.push(6u8 << 3); // slice_header_size = 6 bytes
    slice.push(chosen_q);
    slice.extend_from_slice(&(y_bytes.len() as u16).to_be_bytes());
    slice.extend_from_slice(&(cb_bytes.len() as u16).to_be_bytes());
    slice.extend_from_slice(&y_bytes);
    slice.extend_from_slice(&cb_bytes);
    slice.extend_from_slice(&cr_bytes);
    slice
}

#[allow(clippy::too_many_arguments)]
fn store_block_10bit(
    plane: &mut [u16],
    stride: usize,
    height: usize,
    x0: usize,
    y0: usize,
    block: &[f64; 64],
) {
    for dy in 0..8 {
        let sy = y0 + dy;
        if sy >= height {
            break;
        }
        for dx in 0..8 {
            let sx = x0 + dx;
            if sx >= stride {
                break;
            }
            plane[sy * stride + sx] = (block[dy * 8 + dx] + 512.0).round().clamp(0.0, 1023.0) as u16;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_slice(
    slice: &[u8],
    slice_mbs: usize,
    luma_qmat: &[u8; 64],
    chroma_qmat: &[u8; 64],
    mb_col: usize,
    mb_row: usize,
    width: usize,
    height: usize,
    cw: usize,
    y10: &mut [u16],
    cb10: &mut [u16],
    cr10: &mut [u16],
) -> R<()> {
    let hdr_size = (slice[0] >> 3) as usize;
    if hdr_size < 6 || hdr_size > slice.len() {
        return Err("Invalid ProRes slice header size".into());
    }
    let qscale = decode_qscale(slice[1]);
    let y_size = u16::from_be_bytes([slice[2], slice[3]]) as usize;
    let cb_size = u16::from_be_bytes([slice[4], slice[5]]) as usize;
    let y_start = hdr_size;
    let cb_start = y_start.checked_add(y_size).ok_or("ProRes slice Y overflow")?;
    let cr_start = cb_start.checked_add(cb_size).ok_or("ProRes slice Cb overflow")?;
    if cr_start > slice.len() {
        return Err("ProRes slice plane lengths exceed slice bounds".into());
    }

    let y_blocks = decode_plane_coeffs(&slice[y_start..cb_start], slice_mbs * 4)?;
    let cb_blocks = decode_plane_coeffs(&slice[cb_start..cr_start], slice_mbs * 2)?;
    let cr_blocks = decode_plane_coeffs(&slice[cr_start..], slice_mbs * 2)?;

    for m in 0..slice_mbs {
        let bx = (mb_col + m) * 16;
        let by = mb_row * 16;
        let offsets = [(0, 0), (8, 0), (0, 8), (8, 8)];
        for (bi, (ox, oy)) in offsets.iter().enumerate() {
            let dct = dequantize_block(&y_blocks[m * 4 + bi], luma_qmat, qscale);
            let px = inverse_dct_8x8(&dct);
            store_block_10bit(y10, width, height, bx + ox, by + oy, &px);
        }
        let cx = (mb_col + m) * 8;
        for bi in 0..2 {
            let oy = bi * 8;
            let cb_px = inverse_dct_8x8(&dequantize_block(&cb_blocks[m * 2 + bi], chroma_qmat, qscale));
            let cr_px = inverse_dct_8x8(&dequantize_block(&cr_blocks[m * 2 + bi], chroma_qmat, qscale));
            store_block_10bit(cb10, cw, height, cx, by + oy, &cb_px);
            store_block_10bit(cr10, cw, height, cx, by + oy, &cr_px);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_pipeline::color::rgb24_to_yuv420p_bt709;
    use crate::media_pipeline::types::MemoryPolicy;

    #[test]
    fn codeword_roundtrip_is_bijective_across_all_rdd36_codebooks() {
        let codebooks = [FIRST_DC_CB, 0x04, 0x05, 0x06, 0x0A, 0x28, 0x29, 0x4C, 0x4D, 0x70];
        for &cb in &codebooks {
            let mut bw = BitOut::new();
            let values: Vec<u32> = (0..40).chain([63, 64, 127, 255, 511, 1023, 2048]).collect();
            for &v in &values {
                bw.encode_codeword(v, cb);
            }
            let bytes = bw.finish();
            let mut br = BitIn::new(&bytes);
            for &expected in &values {
                let got = br.decode_codeword(cb).expect("codeword decodes");
                assert_eq!(got, expected, "mismatch for cb=0x{cb:02x}");
            }
        }
    }

    #[test]
    fn prores_all_four_profiles_encode_and_decode_accurately() {
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (w, h) = (64usize, 48usize);
        // Smooth natural colour ramp (no artificial 1-pixel wrap cliffs).
        let mut rgb = vec![0u8; w * h * 3];
        let mut bgra = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let r = (24 + x * 2 + y) as u8;
                let g = (28 + (w - 1 - x) * 2 + y) as u8;
                let b = (36 + x + (h - 1 - y) * 3) as u8;
                let i = (y * w + x) * 3;
                rgb[i] = r;
                rgb[i + 1] = g;
                rgb[i + 2] = b;
                let j = (y * w + x) * 4;
                bgra[j] = b;
                bgra[j + 1] = g;
                bgra[j + 2] = r;
                bgra[j + 3] = 255;
            }
        }
        let (y_p, u_p, v_p) = rgb24_to_yuv420p_bt709(&rgb, w, h).unwrap();

        let mut hq_psnr = 0.0;
        let mut proxy_bytes = 0usize;
        let mut hq_bytes = 0usize;
        for profile in [
            ProResProfile::Proxy,
            ProResProfile::Lt,
            ProResProfile::Standard,
            ProResProfile::Hq,
        ] {
            let enc = ProResEncoder::new(w, h, (25, 1), profile, 1, 1, 1);
            // Verify both native 4:2:2 BGRA path and planar 4:2:0 path.
            let frame_422 = enc.encode_bgra(&topo, &bgra).unwrap();
            let frame_420 = enc.encode_yuv420p(&topo, &y_p, &u_p, &v_p).unwrap();
            assert_eq!(&frame_422[4..8], b"icpf");
            assert_eq!(&frame_420[4..8], b"icpf");
            let decoded = decode_frame_rgb24(&frame_422).unwrap();
            assert_eq!((decoded.width, decoded.height, decoded.chroma_format), (w, h, 2));
            let mse: f64 = rgb
                .iter()
                .zip(&decoded.rgb24)
                .map(|(&a, &b)| {
                    let d = f64::from(a) - f64::from(b);
                    d * d
                })
                .sum::<f64>()
                / rgb.len() as f64;
            let psnr = if mse == 0.0 {
                99.0
            } else {
                10.0 * (255.0 * 255.0 / mse).log10()
            };
            assert!(
                psnr >= 35.0,
                "ProRes {profile:?} PSNR too low: {psnr:.2} dB"
            );
            if profile == ProResProfile::Hq {
                hq_psnr = psnr;
                hq_bytes = frame_422.len();
            }
            if profile == ProResProfile::Proxy {
                proxy_bytes = frame_422.len();
            }
        }
        assert!(hq_psnr >= 42.0, "ProRes HQ PSNR should be >= 42 dB, got {hq_psnr:.2}");
        assert!(hq_bytes >= proxy_bytes, "ProRes HQ ({hq_bytes} B) should carry >= Proxy ({proxy_bytes} B)");
    }
}
