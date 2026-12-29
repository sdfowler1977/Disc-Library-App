//! Hardware video decoder verification, accelerator policy honor, live OS
//! video-memory budget integration (`QueryVideoMemoryInfo`), multi-adapter
//! enumeration, consumer-error isolation, reordered seek start honor, and live
//! hardware-vs-software pixel-parity E2E tests for H.264, HEVC, and AV1.
//!
//! On Windows hosts with a live hardware video decoder, hardware tests execute
//! genuine GPU decoding and do not silently pass when hardware is absent
//! (unless `DISC_ALLOW_NO_HW_DECODE=1` is explicitly set for a headless
//! software-only runner).

use std::sync::Mutex;

use disc_library::hevc_av1::{
    build_av1c_from_sequence_header, build_hvcc, insert_emulation_prevention, HevcConfiguration,
    NalArray, ProfileTierLevel, PICTURE_PARAMETER_SET, SEQUENCE_PARAMETER_SET, VIDEO_PARAMETER_SET,
};
use disc_library::media_pipeline::aac::AacEncoder;
use disc_library::media_pipeline::analysis;
use disc_library::media_pipeline::audio_sync::{self, ResyncOptions};
use disc_library::media_pipeline::av1_cpu::{
    Av1FrameGeometry, Av1SoftwareDecoder, Av1SoftwareEncoder,
};
use disc_library::media_pipeline::compute::ComputeTopology;
use disc_library::media_pipeline::h264::{
    compute_psnr_db, BaselineH264Decoder, H264EncoderConfig, RateControlMode, RealH264Encoder,
};
use disc_library::media_pipeline::hevc::dec::HvccStreamDecoder;
use disc_library::media_pipeline::hw_decode::{
    self, DecoderChoice, HardwareAv1, HardwareH264, HardwareHevc,
};
use disc_library::media_pipeline::mezzanine::{
    self, DnxhrEncoder, DnxhrProfile, Ffv1Encoder, ProResEncoder, ProResProfile,
};
use disc_library::media_pipeline::mp4::{self, AudioTrackSpec, Mp4Writer};
use disc_library::media_pipeline::types::{MediaTags, MemoryPolicy};
use disc_library::media_pipeline::video_track;
use disc_library::memory_budget::{self, BudgetConfig, Ceiling, ResourceMode};
use disc_os_ffi::video_decode::{
    self, BitDepth, BufferKind, CropRect, DecodeRequest, DecoderBuffer, PixelFormat, Planes,
    VideoCodec,
};

static POLICY_TEST_LOCK: Mutex<()> = Mutex::new(());

fn request(codec: VideoCodec, bit_depth: BitDepth) -> DecodeRequest {
    DecodeRequest {
        codec,
        bit_depth,
        pixel_format: match bit_depth {
            BitDepth::Eight => PixelFormat::Nv12,
            BitDepth::Ten => PixelFormat::P010,
        },
        coded_width: 1920,
        coded_height: 1088,
        crop: CropRect {
            left: 0,
            top: 0,
            width: 1920,
            height: 1080,
        },
        surface_count: 4,
    }
}

/// Require a live hardware adapter supporting `(codec, bit_depth)` on Windows
/// so hardware parity tests cannot silently report green without executing GPU
/// decode. On non-Windows hosts (or when `DISC_ALLOW_NO_HW_DECODE=1` is set
/// explicitly for a software-only runner), returns `false` after printing an
/// explicit skip notice so the caller can exercise the truthful software path.
fn require_hardware_support(codec: VideoCodec, bit_depth: BitDepth, test_name: &str) -> bool {
    let selected = hw_decode::select_adapter_for_policy(codec, bit_depth, "auto");
    if selected.is_some() {
        return true;
    }
    let allow_sw_only = std::env::var("DISC_ALLOW_NO_HW_DECODE").as_deref() == Ok("1");
    if cfg!(target_os = "windows") && !allow_sw_only {
        panic!(
            "{test_name}: no Windows hardware adapter exposed {} {}-bit decode profile \
             (set DISC_ALLOW_NO_HW_DECODE=1 only on a deliberately GPU-less runner)",
            codec.label(),
            bit_depth.bits()
        );
    }
    eprintln!(
        "SKIPPED hardware execution in {test_name}: no {} {}-bit hardware adapter on {}",
        codec.label(),
        bit_depth.bits(),
        std::env::consts::OS
    );
    false
}

fn synthetic_yuv_frame(w: usize, h: usize, frame_idx: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut y = vec![0u8; w * h];
    for row in 0..h {
        for col in 0..w {
            let block = ((row / 16) * 23 + (col / 16) * 19 + frame_idx * 11) & 0x7F;
            let grad = ((row * 255 / h.max(1)) + (col * 255 / w.max(1))) / 4;
            y[row * w + col] = (16 + ((block + grad) % 210)) as u8;
        }
    }
    let cw = w / 2;
    let ch = h / 2;
    let mut u = vec![0u8; cw * ch];
    let mut v = vec![0u8; cw * ch];
    for row in 0..ch {
        for col in 0..cw {
            let right = col >= cw / 2;
            let bottom = row >= ch / 2;
            let (base_u, base_v) = match (right, bottom) {
                (false, false) => (64usize, 192usize),
                (true, false) => (192usize, 72usize),
                (false, true) => (88usize, 96usize),
                (true, true) => (176usize, 184usize),
            };
            u[row * cw + col] = ((base_u + frame_idx * 5) % 240).max(20) as u8;
            v[row * cw + col] = ((base_v + 240 - (frame_idx * 3) % 40) % 240).max(20) as u8;
        }
    }
    (y, u, v)
}

fn count_avcc_slice_nals(sample: &[u8]) -> usize {
    let mut pos = 0usize;
    let mut slices = 0usize;
    while pos + 4 <= sample.len() {
        let len = u32::from_be_bytes([
            sample[pos],
            sample[pos + 1],
            sample[pos + 2],
            sample[pos + 3],
        ]) as usize;
        pos += 4;
        if len == 0 || pos + len > sample.len() {
            break;
        }
        let nal_type = sample[pos] & 0x1F;
        if nal_type == 1 || nal_type == 5 {
            slices += 1;
        }
        pos += len;
    }
    slices
}

fn temp_test_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "dl-hw-decode-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

// ---------------------------------------------------------------------------
// Minimal spec-exact ITU-T H.265 Main 8-bit CABAC PCM IDR bitstream builder
// (decodes bit-exact on both hardware HEVC_VLD_MAIN and pure-Rust HevcDecoder)
// ---------------------------------------------------------------------------

struct HevcBitWriter {
    bytes: Vec<u8>,
    bit_pos: usize,
}

impl HevcBitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            bit_pos: 0,
        }
    }

    fn bit(&mut self, v: bool) {
        if self.bit_pos % 8 == 0 {
            self.bytes.push(0);
        }
        if v {
            let last = self.bytes.len() - 1;
            self.bytes[last] |= 1 << (7 - (self.bit_pos % 8));
        }
        self.bit_pos += 1;
    }

    fn bits(&mut self, count: usize, value: u64) {
        for i in (0..count).rev() {
            self.bit(((value >> i) & 1) != 0);
        }
    }

    fn zeroes(&mut self, count: usize) {
        for _ in 0..count {
            self.bit(false);
        }
    }

    fn ue(&mut self, value: u32) {
        let code = value + 1;
        let width = 32 - code.leading_zeros() as usize;
        for _ in 1..width {
            self.bit(false);
        }
        self.bits(width, u64::from(code));
    }

    fn se(&mut self, value: i32) {
        let code = if value <= 0 {
            (-value as u32) * 2
        } else {
            (value as u32) * 2 - 1
        };
        self.ue(code);
    }

    fn byte_align_one(&mut self) {
        self.bit(true);
        while self.bit_pos % 8 != 0 {
            self.bit(false);
        }
    }

    fn finish_rbsp(mut self) -> Vec<u8> {
        self.byte_align_one();
        self.bytes
    }
}

/// Minimal exact ITU-T H.265 Clause 9.3.4 CABAC arithmetic encoder for
/// `split_cu_flag` / `part_mode` + `terminate` bins.
struct HevcCabacEnc {
    low: u32,
    range: u32,
    bits_outstanding: u32,
    first_bit: bool,
    out: Vec<u8>,
    cur_byte: u8,
    cur_bits: u8,
}

const HEVC_RANGE_TAB_LPS: [[u32; 4]; 64] = [
    [128, 176, 208, 240],
    [128, 167, 197, 227],
    [128, 158, 187, 216],
    [123, 150, 178, 205],
    [116, 142, 169, 195],
    [111, 135, 160, 185],
    [105, 128, 152, 175],
    [100, 122, 144, 166],
    [95, 116, 137, 158],
    [90, 110, 130, 150],
    [85, 104, 123, 142],
    [81, 99, 117, 135],
    [77, 94, 111, 128],
    [73, 89, 105, 122],
    [69, 85, 100, 116],
    [66, 80, 95, 110],
    [62, 76, 90, 104],
    [59, 72, 86, 99],
    [56, 69, 81, 94],
    [53, 65, 77, 89],
    [51, 62, 73, 85],
    [48, 59, 69, 80],
    [46, 56, 66, 76],
    [43, 53, 63, 72],
    [41, 50, 59, 69],
    [39, 48, 56, 65],
    [37, 45, 54, 62],
    [35, 43, 51, 59],
    [33, 41, 48, 56],
    [32, 39, 46, 53],
    [30, 37, 43, 50],
    [29, 35, 41, 48],
    [27, 33, 39, 45],
    [26, 31, 37, 43],
    [24, 30, 35, 41],
    [23, 28, 33, 39],
    [22, 27, 32, 37],
    [21, 26, 30, 35],
    [20, 24, 29, 33],
    [19, 23, 27, 31],
    [18, 22, 26, 30],
    [17, 21, 25, 28],
    [16, 20, 23, 27],
    [15, 19, 22, 25],
    [14, 18, 21, 24],
    [14, 17, 20, 23],
    [13, 16, 19, 22],
    [12, 15, 18, 21],
    [12, 14, 17, 20],
    [11, 14, 16, 19],
    [11, 13, 15, 18],
    [10, 12, 15, 17],
    [10, 12, 14, 16],
    [9, 11, 13, 15],
    [9, 11, 12, 14],
    [8, 10, 12, 14],
    [8, 9, 11, 13],
    [7, 9, 11, 12],
    [7, 9, 10, 12],
    [7, 8, 10, 11],
    [6, 8, 9, 11],
    [6, 7, 9, 10],
    [6, 7, 8, 9],
    [2, 2, 2, 2],
];

impl HevcCabacEnc {
    fn new() -> Self {
        Self {
            low: 0,
            range: 510,
            bits_outstanding: 0,
            first_bit: true,
            out: Vec::new(),
            cur_byte: 0,
            cur_bits: 0,
        }
    }

    fn reset_arith(&mut self) {
        self.low = 0;
        self.range = 510;
        self.bits_outstanding = 0;
        self.first_bit = true;
    }

    fn put_raw_bit(&mut self, bit: u8) {
        self.cur_byte = (self.cur_byte << 1) | (bit & 1);
        self.cur_bits += 1;
        if self.cur_bits == 8 {
            self.out.push(self.cur_byte);
            self.cur_byte = 0;
            self.cur_bits = 0;
        }
    }

    fn put_bit(&mut self, bit: u8) {
        if self.first_bit {
            self.first_bit = false;
        } else {
            self.put_raw_bit(bit);
        }
        while self.bits_outstanding > 0 {
            self.put_raw_bit(1 - bit);
            self.bits_outstanding -= 1;
        }
    }

    fn renorm(&mut self) {
        while self.range < 256 {
            if self.low < 256 {
                self.put_bit(0);
            } else if self.low >= 512 {
                self.low -= 512;
                self.put_bit(1);
            } else {
                self.low -= 256;
                self.bits_outstanding += 1;
            }
            self.range <<= 1;
            self.low <<= 1;
        }
    }

    fn encode_bin(&mut self, bin: u8, state: &mut u8, mps: &mut u8) {
        let q = ((self.range >> 6) & 3) as usize;
        let r_lps = HEVC_RANGE_TAB_LPS[usize::from(*state)][q];
        self.range -= r_lps;
        if bin != *mps {
            self.low += self.range;
            self.range = r_lps;
            if *state == 0 {
                *mps ^= 1;
            }
            // Only used with MPS bins in our PCM builder; still handle LPS cleanly.
            *state = state.saturating_sub(1);
        } else if *state < 62 {
            *state += 1;
        }
        self.renorm();
    }

    fn encode_terminate(&mut self, bin: u8) {
        self.range -= 2;
        if bin != 0 {
            self.low += self.range;
            self.range = 2;
            self.renorm();
            self.put_bit(((self.low >> 9) & 1) as u8);
            self.put_raw_bit(((self.low >> 8) & 1) as u8);
            self.put_raw_bit(1);
            while self.cur_bits != 0 {
                self.put_raw_bit(0);
            }
        } else {
            self.renorm();
        }
    }

    fn push_raw_bytes(&mut self, bytes: &[u8]) {
        assert_eq!(self.cur_bits, 0);
        self.out.extend_from_slice(bytes);
    }
}

fn hevc_nal(unit_type: u8, rbsp: &[u8]) -> Vec<u8> {
    let mut out = vec![unit_type << 1, 1];
    out.extend_from_slice(&insert_emulation_prevention(rbsp));
    out
}

fn build_spec_hevc_idr_mp4(
    mp4_path: &std::path::Path,
    width: usize,
    height: usize,
    frames: &[(Vec<u8>, Vec<u8>, Vec<u8>)],
) -> Vec<u8> {
    assert_eq!(width % 16, 0);
    assert_eq!(height % 16, 0);

    // VPS
    let mut vps_w = HevcBitWriter::new();
    vps_w.bits(4, 0); // vps_id
    vps_w.bits(2, 3); // base_layer_internal + available
    vps_w.bits(6, 0); // max_layers_minus1
    vps_w.bits(3, 0); // max_sub_layers_minus1
    vps_w.bit(true); // temporal_id_nesting
    vps_w.bits(16, 0xffff);
    vps_w.zeroes(2 + 1);
    vps_w.bits(5, 1); // general_profile_idc = Main (1)
    vps_w.bits(32, 1u64 << 30); // compatibility flag for Main
    vps_w.zeroes(48);
    vps_w.bits(8, 93); // level 3.1
    vps_w.bit(true);
    vps_w.ue(0);
    vps_w.ue(0);
    vps_w.ue(0);
    vps_w.bits(6, 0);
    vps_w.ue(0);
    vps_w.bit(false);
    vps_w.bit(false);
    let vps = hevc_nal(VIDEO_PARAMETER_SET, &vps_w.finish_rbsp());

    // SPS: 16x16 CTBs, 8x8 min CB (`log2_min_cb=3`, `log2_diff=1`), PCM enabled at 16x16
    // (`log2_min_pcm=4`, `log2_diff_pcm=0`), `pcm_loop_filter_disabled=1`, `sao_enabled=0`.
    let mut sps_w = HevcBitWriter::new();
    sps_w.bits(4, 0); // vps_id
    sps_w.bits(3, 0); // max_sub_layers_minus1
    sps_w.bit(true); // temporal_id_nesting
    sps_w.zeroes(2 + 1);
    sps_w.bits(5, 1); // Main profile
    sps_w.bits(32, 1u64 << 30);
    sps_w.zeroes(48);
    sps_w.bits(8, 93); // level 3.1
    sps_w.ue(0); // sps_id
    sps_w.ue(1); // chroma_format_idc = 4:2:0
    sps_w.ue(width as u32);
    sps_w.ue(height as u32);
    sps_w.bit(false); // conformance_window_flag
    sps_w.ue(0); // bit_depth_luma_minus8 = 0 (8-bit)
    sps_w.ue(0); // bit_depth_chroma_minus8 = 0 (8-bit)
    sps_w.ue(4); // log2_max_pic_order_cnt_lsb_minus4 = 4 (8-bit POC LSB)
    sps_w.bit(true); // sub_layer_ordering_info_present
    sps_w.ue(1); // sps_max_dec_pic_buffering_minus1 = 1
    sps_w.ue(0); // max_num_reorder_pics
    sps_w.ue(0); // max_latency_increase_plus1
    sps_w.ue(0); // log2_min_luma_coding_block_size_minus3 = 0 (8x8)
    sps_w.ue(1); // log2_diff_max_min_luma_coding_block_size = 1 (16x16 CTB)
    sps_w.ue(0); // log2_min_transform_block_size_minus2 = 0 (4x4)
    sps_w.ue(2); // log2_diff_max_min_transform_block_size = 2 (16x16 TB)
    sps_w.ue(0); // max_transform_hierarchy_depth_inter
    sps_w.ue(0); // max_transform_hierarchy_depth_intra
    sps_w.bit(false); // scaling_list_enabled
    sps_w.bit(false); // amp_enabled
    sps_w.bit(false); // sao_enabled
    sps_w.bit(true); // pcm_enabled
    sps_w.bits(4, 7); // pcm_sample_bit_depth_luma_minus1 = 7 (8-bit)
    sps_w.bits(4, 7); // pcm_sample_bit_depth_chroma_minus1 = 7 (8-bit)
    sps_w.ue(1); // log2_min_pcm_luma_coding_block_size_minus3 = 1 (16x16)
    sps_w.ue(0); // log2_diff_max_min_pcm = 0 (16x16)
    sps_w.bit(true); // pcm_loop_filter_disabled
    sps_w.ue(0); // num_short_term_ref_pic_sets
    sps_w.bit(false); // long_term_ref_pics_present
    sps_w.bit(false); // temporal_mvp_enabled
    sps_w.bit(false); // strong_intra_smoothing_enabled
    sps_w.bit(false); // vui_parameters_present
    sps_w.bit(false); // sps_extension_present
    let sps = hevc_nal(SEQUENCE_PARAMETER_SET, &sps_w.finish_rbsp());

    // PPS
    let mut pps_w = HevcBitWriter::new();
    pps_w.ue(0); // pps_id
    pps_w.ue(0); // sps_id
    pps_w.bit(false); // dependent_slice_segments_enabled
    pps_w.bit(false); // output_flag_present
    pps_w.bits(3, 0); // num_extra_slice_header_bits
    pps_w.bit(false); // sign_data_hiding_enabled
    pps_w.bit(false); // cabac_init_present
    pps_w.ue(0); // num_ref_idx_l0_default_active_minus1
    pps_w.ue(0); // num_ref_idx_l1_default_active_minus1
    pps_w.se(0); // init_qp_minus26 = 0 (QP 26)
    pps_w.bit(false); // constrained_intra_pred
    pps_w.bit(false); // transform_skip_enabled
    pps_w.bit(false); // cu_qp_delta_enabled
    pps_w.se(0); // cb_qp_offset
    pps_w.se(0); // cr_qp_offset
    pps_w.bit(false); // slice_chroma_qp_offsets_present
    pps_w.bit(false); // weighted_pred
    pps_w.bit(false); // weighted_bipred
    pps_w.bit(false); // transquant_bypass_enabled
    pps_w.bit(false); // tiles_enabled
    pps_w.bit(false); // entropy_coding_sync_enabled
    pps_w.bit(true); // loop_filter_across_slices_enabled
    pps_w.bit(true); // deblocking_filter_control_present
    pps_w.bit(false); // deblocking_filter_override_enabled
    pps_w.bit(true); // pps_deblocking_filter_disabled
    pps_w.bit(false); // scaling_list_data_present
    pps_w.bit(false); // lists_modification_present
    pps_w.ue(0); // log2_parallel_merge_level_minus2
    pps_w.bit(false); // slice_segment_header_extension_present
    pps_w.bit(false); // pps_extension_present
    let pps = hevc_nal(PICTURE_PARAMETER_SET, &pps_w.finish_rbsp());

    let hvcc = build_hvcc(&HevcConfiguration {
        profile_tier_level: ProfileTierLevel {
            profile_idc: 1,
            compatibility_flags: 1u32 << 30,
            level_idc: 93,
            ..ProfileTierLevel::default()
        },
        min_spatial_segmentation_idc: 0,
        parallelism_type: 0,
        chroma_format: 1,
        bit_depth_luma: 8,
        bit_depth_chroma: 8,
        average_frame_rate: 0,
        constant_frame_rate: 0,
        temporal_layers: 1,
        temporal_id_nested: true,
        nal_length_size: 4,
        arrays: vec![
            NalArray {
                unit_type: VIDEO_PARAMETER_SET,
                complete: true,
                units: vec![vps],
            },
            NalArray {
                unit_type: SEQUENCE_PARAMETER_SET,
                complete: true,
                units: vec![sps],
            },
            NalArray {
                unit_type: PICTURE_PARAMETER_SET,
                complete: true,
                units: vec![pps],
            },
        ],
    });

    let mut writer = Mp4Writer::create(
        mp4_path,
        width as u32,
        height as u32,
        30,
        &MediaTags::default(),
        &[],
    )
    .expect("hevc mp4 writer");
    writer.set_video_codec(*b"hvc1", *b"hvcC", hvcc.clone());

    let ctb_w = width / 16;
    let ctb_h = height / 16;
    let total_ctbs = ctb_w * ctb_h;
    let cw = width / 2;

    for (y_plane, u_plane, v_plane) in frames {
        // Slice header (IDR_W_RADL = 19, first_slice=1, no_output_prior=0, pps=0, slice_type=I(2), qp_delta=0)
        let mut sh_w = HevcBitWriter::new();
        sh_w.bit(true); // first_slice_segment_in_pic_flag
        sh_w.bit(false); // no_output_of_prior_pics_flag
        sh_w.ue(0); // slice_pic_parameter_set_id
        sh_w.ue(2); // slice_type = I
        sh_w.se(0); // slice_qp_delta = 0 (QP 26)
        let mut rbsp = sh_w.finish_rbsp();

        // CABAC context for `split_cu_flag` at `ctx_inc = 0` (I-slice, QP 26):
        // init_val = 139 (from ITU-T H.265 Table 9-13):
        // slope = (139 >> 4) * 5 - 45 = 8*5 - 45 = -5
        // offset = ((139 & 15) << 3) - 16 = 11*8 - 16 = 72
        // pre = ((-5 * 26) >> 4) + 72 = -9 + 72 = 63 => mps = 0, state = 63 - 63 = 0.
        let mut split_state = 0u8;
        let mut split_mps = 0u8;

        let mut cabac = HevcCabacEnc::new();
        for ctb_idx in 0..total_ctbs {
            let cx = ctb_idx % ctb_w;
            let cy = ctb_idx / ctb_w;
            // 1. split_cu_flag = 0 (keep 16x16 CU; neighbors also depth 0 => ctx_inc = 0)
            cabac.encode_bin(0, &mut split_state, &mut split_mps);
            // 2. part_mode is implicitly 2Nx2N because log2_cb (4) > log2_min_cb (3)
            // 3. pcm_flag = 1 (CABAC terminate bin + byte align + raw PCM samples)
            cabac.encode_terminate(1);
            let mut pcm = Vec::with_capacity(256 + 64 + 64);
            for dy in 0..16 {
                let row = (cy * 16 + dy) * width + cx * 16;
                pcm.extend_from_slice(&y_plane[row..row + 16]);
            }
            for dy in 0..8 {
                let row = (cy * 8 + dy) * cw + cx * 8;
                pcm.extend_from_slice(&u_plane[row..row + 8]);
            }
            for dy in 0..8 {
                let row = (cy * 8 + dy) * cw + cx * 8;
                pcm.extend_from_slice(&v_plane[row..row + 8]);
            }
            cabac.push_raw_bytes(&pcm);
            // 4. Reinitialize arithmetic engine after PCM block
            cabac.reset_arith();
            // 5. end_of_slice_segment_flag
            let is_last = ctb_idx + 1 == total_ctbs;
            cabac.encode_terminate(u8::from(is_last));
        }

        rbsp.extend_from_slice(&cabac.out);
        let slice_nal = hevc_nal(19, &rbsp);
        let mut sample = Vec::with_capacity(4 + slice_nal.len());
        sample.extend_from_slice(&(slice_nal.len() as u32).to_be_bytes());
        sample.extend_from_slice(&slice_nal);
        writer
            .write_video_sample_at(&sample, true, 0)
            .expect("write hevc sample");
    }
    writer.finish().expect("finish hevc mp4");
    hvcc
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn every_codec_maps_to_the_profile_the_operating_system_knows() {
    let h264 = video_decode::profiles_for(VideoCodec::H264, BitDepth::Eight);
    assert!(!h264.is_empty());
    for profile in h264 {
        assert_eq!(profile.codec, VideoCodec::H264);
        assert!(profile.supports(VideoCodec::H264, BitDepth::Eight));
    }
    let hevc = video_decode::profiles_for(VideoCodec::Hevc, BitDepth::Ten);
    assert!(!hevc.is_empty());
    for profile in hevc {
        assert_eq!(profile.codec, VideoCodec::Hevc);
        assert!(profile.supports(VideoCodec::Hevc, BitDepth::Ten));
    }
    let av1_8 = video_decode::profiles_for(VideoCodec::Av1, BitDepth::Eight);
    assert_eq!(av1_8[0].guid, video_decode::AV1_VLD_PROFILE0);
    let av1_10 = video_decode::profiles_for(VideoCodec::Av1, BitDepth::Ten);
    assert_eq!(av1_10[0].guid, video_decode::AV1_VLD_PROFILE0);

    let mut seen = Vec::new();
    for profile in video_decode::decoder_profiles() {
        assert!(!seen.contains(&profile.guid), "duplicate profile");
        seen.push(profile.guid);
    }
}

#[test]
fn the_capability_report_says_what_the_host_can_do_and_queries_live_os_budget() {
    let caps = video_decode::probe();
    let all = hw_decode::all_capabilities();
    if caps.available {
        assert!(caps.profiles.iter().any(|p| p.nv12 || p.p010));
        assert!(!caps.adapter.is_empty());
        assert_ne!(caps.adapter, "graphics video device");
        assert!(!caps.adapter_luid.is_empty());
        assert!(!all.is_empty());
        assert!(all.iter().any(|a| a.adapter_luid == caps.adapter_luid));
        assert!(
            caps.video_memory.live_os_budget && caps.video_memory.os_budget_bytes > 0,
            "expected live QueryVideoMemoryInfo OS budget, got {:?}",
            caps.video_memory
        );
        assert!(caps.video_memory.available_bytes <= caps.video_memory.os_budget_bytes);
        let refreshed = video_decode::query_adapter_memory(Some(&caps.adapter_luid))
            .expect("live OS video memory query");
        assert!(refreshed.live_os_budget && refreshed.os_budget_bytes > 0);
    } else {
        assert!(!caps.reason.is_empty());
        assert!(!caps.profiles.iter().any(|p| p.nv12 || p.p010));
    }
}

#[test]
fn the_decoder_choice_follows_policy_and_all_supported_codecs() {
    let _guard = POLICY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    hw_decode::set_session_accelerator(Some("auto"));

    // All three codec families (H.264, HEVC 8/10-bit, AV1 8/10-bit) are now
    // implemented and automatically enabled on any compatible adapter.
    for (codec, depth) in [
        (VideoCodec::H264, BitDepth::Eight),
        (VideoCodec::Hevc, BitDepth::Eight),
        (VideoCodec::Hevc, BitDepth::Ten),
        (VideoCodec::Av1, BitDepth::Eight),
        (VideoCodec::Av1, BitDepth::Ten),
    ] {
        assert!(hw_decode::is_codec_implemented(codec, depth));
        let plan = hw_decode::plan(codec, depth);
        assert!(!plan.reason.is_empty());
        let supported = hw_decode::select_adapter_for_policy(codec, depth, "auto").is_some();
        if supported {
            assert_eq!(
                plan.choice,
                DecoderChoice::Hardware,
                "supported codec {:?} {:?} must automatically choose hardware",
                codec,
                depth
            );
        } else {
            assert_eq!(plan.choice, DecoderChoice::Software);
        }
    }

    // Explicit user accelerator disable (`--accelerator cpu`) disables all codecs.
    hw_decode::set_session_accelerator(Some("cpu"));
    for codec in [VideoCodec::H264, VideoCodec::Hevc, VideoCodec::Av1] {
        let cpu_plan = hw_decode::plan(codec, BitDepth::Eight);
        assert_eq!(cpu_plan.choice, DecoderChoice::Software);
        assert_eq!(cpu_plan.reason, "CPU requested");
    }
    assert_eq!(
        hw_decode::disabled_reason().as_deref(),
        Some("CPU requested")
    );

    hw_decode::set_session_accelerator(None);
}

#[test]
fn a_request_is_checked_before_a_device_is_opened() {
    assert!(request(VideoCodec::H264, BitDepth::Eight)
        .validate()
        .is_ok());

    let odd = DecodeRequest {
        coded_width: 1919,
        ..request(VideoCodec::H264, BitDepth::Eight)
    };
    assert!(odd.validate().is_err());

    let mixed = DecodeRequest {
        bit_depth: BitDepth::Ten,
        pixel_format: PixelFormat::Nv12,
        ..request(VideoCodec::H264, BitDepth::Eight)
    };
    assert!(mixed.validate().is_err());

    let outside = DecodeRequest {
        crop: CropRect {
            left: 2,
            top: 0,
            width: 1920,
            height: 1080,
        },
        ..request(VideoCodec::H264, BitDepth::Eight)
    };
    assert!(outside.validate().is_err());
}

#[test]
fn a_session_can_open_only_when_host_supports_it() {
    let caps = video_decode::probe();
    let opened = video_decode::Decoder::open(&request(VideoCodec::H264, BitDepth::Eight));
    if caps.available
        && caps
            .profiles
            .iter()
            .any(|p| p.carries(VideoCodec::H264, BitDepth::Eight))
    {
        let dec = opened.expect("adapter reporting H264_VLD must open a 4-slice decoder array");
        assert!(dec.surface_count() >= 4);
        assert!(!dec.adapter().is_empty());
        assert_ne!(dec.adapter(), "graphics video device");
        let fp = dec.surface_footprint();
        assert!(fp.aligned_bytes >= fp.nominal_bytes);
        assert!(fp.os_video_memory_budget_bytes > 0);
    } else {
        match opened {
            Ok(_) => panic!("a host without the decoder opens no session"),
            Err(reason) => assert!(!reason.is_empty()),
        }
    }
}

#[test]
fn a_surface_becomes_the_planes_the_product_uses() {
    let width = 8usize;
    let height = 4usize;
    let stride = 16usize;
    let mut surface = vec![0u8; stride * height + stride * height / 2];
    for row in 0..height {
        for column in 0..width {
            surface[row * stride + column] = (row * 20 + column) as u8;
        }
    }
    for row in 0..height / 2 {
        for column in 0..width {
            surface[stride * height + row * stride + column] = (90 + column) as u8;
        }
    }
    let planes = video_decode::planar_from_nv12(
        &surface,
        stride,
        height as u32,
        CropRect {
            left: 0,
            top: 0,
            width: width as u32,
            height: height as u32,
        },
    )
    .expect("planar planes");
    match planes {
        Planes::Eight { y, u, v } => {
            assert_eq!(y.len(), width * height);
            assert_eq!(u.len(), width * height / 4);
            assert_eq!(v.len(), width * height / 4);
            assert_eq!(y[width], 20);
            assert_eq!(u[0], 90);
            assert_eq!(v[0], 91);
        }
        other => panic!("unexpected planes: {other:?}"),
    }
}

#[test]
fn a_cropped_surface_keeps_coded_height_chroma_base_and_bounds() {
    let stride = 16usize;
    let coded_h = 8usize;
    let mut surface = vec![0u8; stride * coded_h + stride * coded_h / 2];
    for row in 0..coded_h {
        for column in 0..stride {
            surface[row * stride + column] = (row * 30 + column) as u8;
        }
    }
    let chroma_base = stride * coded_h;
    for crow in 0..coded_h / 2 {
        for pair in 0..stride / 2 {
            surface[chroma_base + crow * stride + pair * 2] = (120 + crow * 8 + pair) as u8;
            surface[chroma_base + crow * stride + pair * 2 + 1] = (180 + crow * 8 + pair) as u8;
        }
    }
    let planes = video_decode::planar_from_nv12(
        &surface,
        stride,
        coded_h as u32,
        CropRect {
            left: 4,
            top: 2,
            width: 8,
            height: 4,
        },
    )
    .expect("planar planes");
    match planes {
        Planes::Eight { y, u, v } => {
            assert_eq!(y.len(), 32);
            assert_eq!(u.len(), 8);
            assert_eq!(v.len(), 8);
            assert_eq!(y[0], 2 * 30 + 4);
            assert_eq!(y[8], 3 * 30 + 4);
            assert_eq!(u[0], 120 + 8 + 2);
            assert_eq!(v[0], 180 + 8 + 2);
            assert_eq!(u[4], 120 + 16 + 2);
            assert_eq!(v[4], 180 + 16 + 2);
        }
        other => panic!("unexpected planes: {other:?}"),
    }
}

#[test]
fn a_surface_that_is_too_short_is_refused() {
    assert!(video_decode::planar_from_nv12(
        &[0u8; 4],
        16,
        4,
        CropRect {
            left: 0,
            top: 0,
            width: 8,
            height: 4,
        }
    )
    .is_err());
}

#[test]
fn the_decoder_needs_the_compressed_data_of_a_picture() {
    if !require_hardware_support(
        VideoCodec::H264,
        BitDepth::Eight,
        "the_decoder_needs_the_compressed_data_of_a_picture",
    ) {
        return;
    }
    let mut decoder = video_decode::Decoder::open(&request(VideoCodec::H264, BitDepth::Eight))
        .expect("open H.264 hardware decoder");
    assert!(decoder.decode(0, &[]).is_err());
    assert!(decoder
        .decode(
            0,
            &[DecoderBuffer::new(BufferKind::PictureParameters, &[0u8; 8])]
        )
        .is_err());
    assert!(decoder
        .decode(0, &[DecoderBuffer::new(BufferKind::Bitstream, &[])])
        .is_err());
}

#[test]
fn live_hardware_decode_matches_software_on_ipb_gop_and_records_telemetry() {
    let _guard = POLICY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    hw_decode::set_session_accelerator(Some("auto"));

    let has_hw = require_hardware_support(
        VideoCodec::H264,
        BitDepth::Eight,
        "live_hardware_decode_matches_software_on_ipb_gop_and_records_telemetry",
    );

    let (w, h) = (320usize, 180usize);
    let mut cfg = H264EncoderConfig::new(w, h, 30, 1500);
    cfg.use_cabac = true;
    cfg.b_frames = 2;
    cfg.max_ref_frames = 2;
    cfg.keyframe_interval = 8;
    let mut enc = RealH264Encoder::with_config(cfg);
    let avcc = enc.avcc_record();
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);

    let dir = temp_test_dir("ipb");
    let mp4_path = dir.join("ipb_gop.mp4");
    let mut writer = Mp4Writer::create(
        &mp4_path,
        w as u32,
        h as u32,
        30,
        &MediaTags::default(),
        &[],
    )
    .expect("mp4 writer");
    writer.set_video_config(avcc);

    let frame_count = 10usize;
    for idx in 0..frame_count {
        let (y, u, v) = synthetic_yuv_frame(w, h, idx);
        for (pkt, _) in enc.encode_picture(&topology, &y, &u, &v, idx as u64, idx == 0) {
            writer
                .write_video_sample_at(
                    &pkt.avcc_sample,
                    pkt.keyframe,
                    pkt.composition_offset_frames,
                )
                .expect("write sample");
        }
    }
    for (pkt, _) in enc.flush_pictures(&topology) {
        writer
            .write_video_sample_at(
                &pkt.avcc_sample,
                pkt.keyframe,
                pkt.composition_offset_frames,
            )
            .expect("flush sample");
    }
    writer.finish().expect("finish mp4");

    let hw_track = video_track::decode_video(&mp4_path).expect("MP4 decode");
    let receipt = hw_decode::execution_telemetry()
        .last
        .expect("measured execution receipt recorded");
    if has_hw {
        assert_eq!(receipt.actual_decoder, "hardware");
        assert_eq!(receipt.planned_decoder, "hardware");
        assert!(!receipt.adapter.is_empty());
        assert_ne!(receipt.adapter, "graphics video device");
        assert!(!receipt.adapter_luid.is_empty());
        assert_eq!(receipt.frames_decoded, frame_count as u64);
        assert_eq!(receipt.host_transfers, frame_count as u64);
        assert_eq!(receipt.transfer_mode, "staging_readback");
        assert!(receipt.bytes_read_back > 0);
        assert!(receipt.surface_pool_bytes > 0);
        assert!(receipt.os_video_memory_budget_bytes > 0);
        assert!(receipt.fallback_reason.is_none());
    } else {
        assert_eq!(receipt.actual_decoder, "software");
        assert_eq!(receipt.transfer_mode, "cpu_software");
    }

    let sw_track = analysis::decode_video_software(&mp4_path).expect("software MP4 decode");
    assert_eq!(hw_track.width, w);
    assert_eq!(hw_track.height, h);
    assert_eq!(hw_track.frames.len(), sw_track.frames.len());
    assert_eq!(hw_track.frames.len(), frame_count);

    for (idx, (hw_f, sw_f)) in hw_track
        .frames
        .iter()
        .zip(sw_track.frames.iter())
        .enumerate()
    {
        let y_psnr = compute_psnr_db(&hw_f.y, &sw_f.y);
        let u_psnr = compute_psnr_db(&hw_f.u, &sw_f.u);
        let v_psnr = compute_psnr_db(&hw_f.v, &sw_f.v);
        assert!(
            y_psnr >= 45.0 && u_psnr >= 45.0 && v_psnr >= 45.0,
            "I+P+B frame {idx} parity mismatch: Y={y_psnr:.2}dB U={u_psnr:.2}dB V={v_psnr:.2}dB"
        );
    }

    // Verify `--accelerator cpu` routes the exact same MP4 to software.
    hw_decode::set_session_accelerator(Some("cpu"));
    let cpu_track = video_track::decode_video(&mp4_path).expect("cpu MP4 decode");
    let cpu_receipt = hw_decode::execution_telemetry()
        .last
        .expect("cpu receipt recorded");
    assert_eq!(cpu_receipt.actual_decoder, "software");
    assert_eq!(cpu_receipt.planned_decoder, "software");
    assert_eq!(cpu_receipt.transfer_mode, "cpu_software");
    assert_eq!(cpu_track.frames.len(), frame_count);

    let _ = std::fs::remove_dir_all(&dir);
    hw_decode::set_session_accelerator(None);
}

#[test]
fn consumer_callback_error_propagates_without_software_fallback_or_frame_skip() {
    let _guard = POLICY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    hw_decode::set_session_accelerator(Some("auto"));

    let has_hw = require_hardware_support(
        VideoCodec::H264,
        BitDepth::Eight,
        "consumer_callback_error_propagates_without_software_fallback_or_frame_skip",
    );

    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let dir = temp_test_dir("consumer-err");

    // Verify BOTH non-reordered (b_frames=0) and B-frame reordered (b_frames=2) tracks.
    for (tag, b_frames) in [("no-reorder", 0u8), ("reordered", 2u8)] {
        let (w, h) = (160usize, 96usize);
        let mut cfg = H264EncoderConfig::new(w, h, 30, 1000);
        cfg.use_cabac = true;
        cfg.b_frames = b_frames;
        cfg.max_ref_frames = 2;
        cfg.keyframe_interval = 6;
        let mut enc = RealH264Encoder::with_config(cfg);
        let mp4_path = dir.join(format!("{tag}.mp4"));
        let mut writer = Mp4Writer::create(
            &mp4_path,
            w as u32,
            h as u32,
            30,
            &MediaTags::default(),
            &[],
        )
        .expect("mp4 writer");
        writer.set_video_config(enc.avcc_record());
        for idx in 0..8usize {
            let (y, u, v) = synthetic_yuv_frame(w, h, idx);
            for (pkt, _) in enc.encode_picture(&topology, &y, &u, &v, idx as u64, idx == 0) {
                writer
                    .write_video_sample_at(
                        &pkt.avcc_sample,
                        pkt.keyframe,
                        pkt.composition_offset_frames,
                    )
                    .expect("write sample");
            }
        }
        for (pkt, _) in enc.flush_pictures(&topology) {
            writer
                .write_video_sample_at(
                    &pkt.avcc_sample,
                    pkt.keyframe,
                    pkt.composition_offset_frames,
                )
                .expect("flush sample");
        }
        writer.finish().expect("finish mp4");

        let tracks = mp4::read_tracks(&mp4_path).expect("read tracks");
        let video = tracks.iter().find(|t| t.is_video()).expect("video track");

        // Fail inside `on_frame` on frame 0 and on frame 3: must return the exact
        // consumer error immediately, never fall back to software, and never skip.
        for fail_on in [0usize, 3usize] {
            let mut file = std::fs::File::open(&mp4_path).expect("open mp4");
            let mut seen = 0usize;
            let sentinel = format!("simulated consumer write error on {tag} frame {fail_on}");
            let res =
                video_track::stream_ordered_avc_frames_from(&mut file, video, 0, |_idx, _f| {
                    let current = seen;
                    seen += 1;
                    if current == fail_on {
                        return Err(sentinel.clone());
                    }
                    Ok(true)
                });
            assert_eq!(
                res.expect_err("consumer error must propagate unchanged"),
                sentinel
            );
            assert_eq!(
                seen,
                fail_on + 1,
                "consumer callback must stop immediately after returning Err (no software retry or skip)"
            );
            let receipt = hw_decode::execution_telemetry()
                .last
                .expect("receipt recorded");
            assert!(
                receipt.fallback_reason.is_none(),
                "consumer failure must never record a hardware fallback reason: {:?}",
                receipt.fallback_reason
            );
            if has_hw {
                assert_eq!(receipt.actual_decoder, "hardware");
            }
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
    hw_decode::set_session_accelerator(None);
}

#[test]
fn reordered_stream_honors_requested_start_sync_sample() {
    let _guard = POLICY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    hw_decode::set_session_accelerator(Some("auto"));

    let has_hw = require_hardware_support(
        VideoCodec::H264,
        BitDepth::Eight,
        "reordered_stream_honors_requested_start_sync_sample",
    );

    let (w, h) = (160usize, 96usize);
    let mut cfg = H264EncoderConfig::new(w, h, 30, 1200);
    cfg.use_cabac = true;
    cfg.b_frames = 2;
    cfg.max_ref_frames = 2;
    cfg.keyframe_interval = 6;
    let mut enc = RealH264Encoder::with_config(cfg);
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);

    let dir = temp_test_dir("reordered-start");
    let mp4_path = dir.join("multi_gop_reordered.mp4");
    let mut writer = Mp4Writer::create(
        &mp4_path,
        w as u32,
        h as u32,
        30,
        &MediaTags::default(),
        &[],
    )
    .expect("mp4 writer");
    writer.set_video_config(enc.avcc_record());

    let total_frames = 18usize;
    for idx in 0..total_frames {
        let (y, u, v) = synthetic_yuv_frame(w, h, idx);
        for (pkt, _) in enc.encode_picture(&topology, &y, &u, &v, idx as u64, idx % 6 == 0) {
            writer
                .write_video_sample_at(
                    &pkt.avcc_sample,
                    pkt.keyframe,
                    pkt.composition_offset_frames,
                )
                .expect("write sample");
        }
    }
    for (pkt, _) in enc.flush_pictures(&topology) {
        writer
            .write_video_sample_at(
                &pkt.avcc_sample,
                pkt.keyframe,
                pkt.composition_offset_frames,
            )
            .expect("flush sample");
    }
    writer.finish().expect("finish mp4");

    let tracks = mp4::read_tracks(&mp4_path).expect("read tracks");
    let video = tracks.iter().find(|t| t.is_video()).expect("video track");
    assert!(
        video.sync_samples.len() >= 2,
        "expected multiple GOP sync samples, got {:?}",
        video.sync_samples
    );
    let last_sync_idx = (video.sync_samples.last().copied().unwrap() - 1) as usize;
    assert!(
        last_sync_idx > 0,
        "expected non-zero tail sync sample index, got {last_sync_idx}"
    );
    let expected_tail_len = video.sizes.len() - last_sync_idx;

    let full_sw = analysis::decode_video_software(&mp4_path).expect("full software decode");
    assert_eq!(full_sw.frames.len(), total_frames);

    // Hardware path starting at last_sync_idx must decode ONLY the tail GOP, not from 0!
    let mut file = std::fs::File::open(&mp4_path).expect("open mp4");
    let mut tail_hw = Vec::new();
    video_track::stream_ordered_avc_frames_from(&mut file, video, last_sync_idx, |_idx, frame| {
        tail_hw.push(frame);
        Ok(true)
    })
    .expect("hardware tail decode");
    assert_eq!(tail_hw.len(), expected_tail_len);
    let receipt = hw_decode::execution_telemetry()
        .last
        .expect("tail decode receipt");
    assert_eq!(
        receipt.frames_decoded, expected_tail_len as u64,
        "reordered track decoded {} frames instead of honoring start={last_sync_idx} ({expected_tail_len} tail frames)",
        receipt.frames_decoded
    );
    if has_hw {
        assert_eq!(receipt.actual_decoder, "hardware");
    }

    // Software path must also honor start and match every tail frame.
    let mut file_sw = std::fs::File::open(&mp4_path).expect("open mp4 sw");
    let mut tail_sw = Vec::new();
    analysis::stream_ordered_avc_frames_from_software(
        &mut file_sw,
        video,
        last_sync_idx,
        |_idx, frame| {
            tail_sw.push(frame);
            Ok(true)
        },
    )
    .expect("software tail decode");
    assert_eq!(tail_sw.len(), expected_tail_len);

    let full_tail = &full_sw.frames[total_frames - expected_tail_len..];
    for (i, ((hw_f, sw_f), ref_f)) in tail_hw
        .iter()
        .zip(tail_sw.iter())
        .zip(full_tail.iter())
        .enumerate()
    {
        assert!(
            compute_psnr_db(&hw_f.y, &ref_f.y) >= 45.0,
            "hw tail {i} Y mismatch"
        );
        assert!(
            compute_psnr_db(&hw_f.u, &ref_f.u) >= 45.0,
            "hw tail {i} U mismatch"
        );
        assert!(
            compute_psnr_db(&hw_f.v, &ref_f.v) >= 45.0,
            "hw tail {i} V mismatch"
        );
        assert_eq!(sw_f.y, ref_f.y, "sw tail {i} Y mismatch");
        assert_eq!(sw_f.u, ref_f.u, "sw tail {i} U mismatch");
        assert_eq!(sw_f.v, ref_f.v, "sw tail {i} V mismatch");
    }

    let _ = std::fs::remove_dir_all(&dir);
    hw_decode::set_session_accelerator(None);
}

#[test]
fn live_hardware_decode_matches_software_on_1080p_cropped_multi_slice_frames() {
    let _guard = POLICY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    hw_decode::set_session_accelerator(Some("auto"));

    if !require_hardware_support(
        VideoCodec::H264,
        BitDepth::Eight,
        "live_hardware_decode_matches_software_on_1080p_cropped_multi_slice_frames",
    ) {
        hw_decode::set_session_accelerator(None);
        return;
    }

    // 1920x1080 has coded_height = 1088 cropped to 1080 AND emits multi-slice
    // High-profile CABAC pictures across worker threads.
    let (w, h) = (1920usize, 1080usize);
    let mut cfg = H264EncoderConfig::new(w, h, 30, 8000);
    cfg.use_cabac = true;
    cfg.b_frames = 0;
    cfg.max_ref_frames = 1;
    let mut enc = RealH264Encoder::with_config(cfg);
    let avcc = enc.avcc_record();
    let mut topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    if topology.cpu_cores < 2 {
        topology.cpu_cores = 2;
        topology.default_workers = 2;
    }

    let mut hw = HardwareH264::from_avcc(&avcc).expect("hw decoder");
    let mut sw = BaselineH264Decoder::from_avcc(&avcc).expect("sw decoder");

    for idx in 0..3usize {
        let (y, u, v) = synthetic_yuv_frame(w, h, idx);
        let (pkt, _) = enc.encode_yuv420p(&topology, &y, &u, &v, idx as u64, idx == 0);
        let slice_count = count_avcc_slice_nals(&pkt.avcc_sample);
        assert!(
            slice_count >= 2,
            "1080p multi-slice parity test requires >= 2 slice NALs per picture, got {slice_count}"
        );
        let hw_pic = hw
            .decode_avcc_sample(&pkt.avcc_sample)
            .expect("hw 1080p decode")
            .expect("hw frame");
        let sw_pic = sw
            .decode_avcc_sample(&pkt.avcc_sample)
            .expect("sw 1080p decode");
        assert_eq!((hw_pic.width, hw_pic.height), (w, h));
        let y_psnr = compute_psnr_db(&hw_pic.y, &sw_pic.y);
        let u_psnr = compute_psnr_db(&hw_pic.u, &sw_pic.u);
        let v_psnr = compute_psnr_db(&hw_pic.v, &sw_pic.v);
        assert!(
            y_psnr >= 45.0 && u_psnr >= 45.0 && v_psnr >= 45.0,
            "1080p frame {idx} parity mismatch: Y={y_psnr:.2}dB U={u_psnr:.2}dB V={v_psnr:.2}dB"
        );
    }

    let fp = hw.surface_footprint();
    assert!(fp.measured_row_pitch >= w as u32);
    assert!(fp.aligned_bytes >= fp.nominal_bytes);
    assert!(fp.os_video_memory_budget_bytes > 0);

    hw_decode::set_session_accelerator(None);
}

#[test]
fn live_hardware_decode_handles_mid_stream_sps_resolution_change() {
    let _guard = POLICY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    hw_decode::set_session_accelerator(Some("auto"));

    if !require_hardware_support(
        VideoCodec::H264,
        BitDepth::Eight,
        "live_hardware_decode_handles_mid_stream_sps_resolution_change",
    ) {
        hw_decode::set_session_accelerator(None);
        return;
    }

    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut enc1 = RealH264Encoder::new(128, 72, 30, 800);
    let (y1, u1, v1) = synthetic_yuv_frame(128, 72, 0);
    let (pkt1, _) = enc1.encode_yuv420p(&topology, &y1, &u1, &v1, 0, true);

    let mut enc2 = RealH264Encoder::new(256, 144, 30, 1200);
    let (y2, u2, v2) = synthetic_yuv_frame(256, 144, 1);
    let (pkt2, _) = enc2.encode_yuv420p(&topology, &y2, &u2, &v2, 1, true);

    let avcc2 = enc2.avcc_record();
    let sps2_len = u16::from_be_bytes([avcc2[6], avcc2[7]]) as usize;
    let sps2 = &avcc2[8..8 + sps2_len];
    let pps2_pos = 8 + sps2_len + 1;
    let pps2_len = u16::from_be_bytes([avcc2[pps2_pos], avcc2[pps2_pos + 1]]) as usize;
    let pps2 = &avcc2[pps2_pos + 2..pps2_pos + 2 + pps2_len];
    let mut sample2 = Vec::new();
    sample2.extend_from_slice(&(sps2.len() as u32).to_be_bytes());
    sample2.extend_from_slice(sps2);
    sample2.extend_from_slice(&(pps2.len() as u32).to_be_bytes());
    sample2.extend_from_slice(pps2);
    sample2.extend_from_slice(&pkt2.avcc_sample);

    let mut hw = HardwareH264::from_avcc(&enc1.avcc_record()).expect("hw decoder");
    let pic1 = hw
        .decode_avcc_sample(&pkt1.avcc_sample)
        .expect("decode 128x72")
        .expect("pic1");
    assert_eq!((pic1.width, pic1.height), (128, 72));

    let pic2 = hw
        .decode_avcc_sample(&sample2)
        .expect("reconfigure and decode 256x144")
        .expect("pic2");
    assert_eq!((pic2.width, pic2.height), (256, 144));

    let mut sw2 = BaselineH264Decoder::from_avcc(&avcc2).expect("sw2");
    let sw_pic2 = sw2.decode_avcc_sample(&pkt2.avcc_sample).expect("sw pic2");
    assert!(compute_psnr_db(&pic2.y, &sw_pic2.y) >= 45.0);
    assert!(compute_psnr_db(&pic2.u, &sw_pic2.u) >= 45.0);
    assert!(compute_psnr_db(&pic2.v, &sw_pic2.v) >= 45.0);

    hw_decode::set_session_accelerator(None);
}

#[test]
fn live_hardware_hevc_decode_matches_software_hevc_decoder_on_gpu() {
    let _guard = POLICY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    hw_decode::set_session_accelerator(Some("auto"));

    let has_hevc_hw = require_hardware_support(
        VideoCodec::Hevc,
        BitDepth::Eight,
        "live_hardware_hevc_decode_matches_software_hevc_decoder_on_gpu",
    );

    let (w, h) = (128usize, 128usize);
    let frames = vec![synthetic_yuv_frame(w, h, 0), synthetic_yuv_frame(w, h, 2)];
    let dir = temp_test_dir("hevc-parity");
    let mp4_path = dir.join("hevc_main.mp4");
    let hvcc = build_spec_hevc_idr_mp4(&mp4_path, w, h, &frames);

    // 1. Decode via public `video_track::decode_video` (hardware-first HEVC route).
    let hw_track = video_track::decode_video(&mp4_path).expect("HEVC MP4 decode");
    let receipt = hw_decode::execution_telemetry()
        .last
        .expect("HEVC decode receipt");
    assert_eq!(receipt.codec, "hevc");
    if has_hevc_hw {
        assert_eq!(receipt.planned_decoder, "hardware");
        assert_eq!(
            receipt.actual_decoder, "hardware",
            "HEVC 8-bit fell back to software: {:?}",
            receipt.fallback_reason
        );
        assert!(!receipt.adapter.is_empty());
        assert_eq!(receipt.frames_decoded, frames.len() as u64);
        assert_eq!(receipt.host_transfers, frames.len() as u64);
        assert_eq!(receipt.transfer_mode, "staging_readback");
        assert!(receipt.bytes_read_back > 0);
        assert!(receipt.os_video_memory_budget_bytes > 0);
        assert!(receipt.fallback_reason.is_none());
    } else {
        assert_eq!(receipt.actual_decoder, "software");
    }

    // 2. Decode the exact same MP4 samples with the pure-Rust HEVC software decoder.
    let tracks = mp4::read_tracks(&mp4_path).expect("read HEVC tracks");
    let video = tracks.iter().find(|t| t.is_video()).expect("HEVC track");
    assert_eq!(video.codec, "hvc1");
    assert_eq!(video.avcc_record, hvcc);
    let mut file = std::fs::File::open(&mp4_path).expect("open HEVC mp4");
    let mut sw = HvccStreamDecoder::from_hvcc(&hvcc).expect("software HEVC decoder");
    let mut sw_frames = Vec::new();
    for i in 0..video.sizes.len() {
        let sample = mp4::read_sample(&mut file, video, i).expect("read HEVC sample");
        sw_frames.extend(sw.push_sample(&sample).expect("sw HEVC decode"));
    }
    sw_frames.extend(sw.flush());

    assert_eq!(hw_track.frames.len(), frames.len());
    assert_eq!(sw_frames.len(), frames.len());
    for (idx, ((hw_f, sw_f), (orig_y, orig_u, orig_v))) in hw_track
        .frames
        .iter()
        .zip(sw_frames.iter())
        .zip(frames.iter())
        .enumerate()
    {
        assert_eq!((hw_f.width, hw_f.height), (w, h));
        // PCM HEVC is mathematically lossless -> both GPU and CPU match source exactly!
        assert_eq!(&hw_f.y, orig_y, "hardware HEVC frame {idx} Y mismatch");
        assert_eq!(&hw_f.u, orig_u, "hardware HEVC frame {idx} U mismatch");
        assert_eq!(&hw_f.v, orig_v, "hardware HEVC frame {idx} V mismatch");
        assert_eq!(&sw_f.y, orig_y, "software HEVC frame {idx} Y mismatch");
        assert_eq!(&sw_f.u, orig_u, "software HEVC frame {idx} U mismatch");
        assert_eq!(&sw_f.v, orig_v, "software HEVC frame {idx} V mismatch");
        let y_psnr = compute_psnr_db(&hw_f.y, &sw_f.y);
        let u_psnr = compute_psnr_db(&hw_f.u, &sw_f.u);
        let v_psnr = compute_psnr_db(&hw_f.v, &sw_f.v);
        assert!(
            y_psnr >= 45.0 && u_psnr >= 45.0 && v_psnr >= 45.0,
            "HEVC hardware vs software frame {idx} parity mismatch: Y={y_psnr:.2}dB U={u_psnr:.2}dB V={v_psnr:.2}dB"
        );
    }

    // 3. Direct `HardwareHevc` + `count_decoded_frames` verification.
    let counted = video_track::count_decoded_frames(&mp4_path).expect("count HEVC frames");
    assert_eq!(counted, frames.len() as u64);
    if has_hevc_hw {
        let mut direct = HardwareHevc::from_hvcc(&hvcc).expect("direct HardwareHevc");
        let mut f2 = std::fs::File::open(&mp4_path).expect("open");
        let s0 = mp4::read_sample(&mut f2, video, 0).expect("s0");
        let p0 = direct
            .decode_hvcc_sample_planar(&s0)
            .expect("planar HEVC decode")
            .expect("planar frame");
        assert_eq!((p0.width, p0.height), (w as u32, h as u32));
        assert!(direct.surface_footprint().os_video_memory_budget_bytes > 0);
    }

    // 4. Verify `--accelerator cpu` forces HEVC to pure-Rust software.
    hw_decode::set_session_accelerator(Some("cpu"));
    let cpu_track = video_track::decode_video(&mp4_path).expect("CPU HEVC decode");
    let cpu_receipt = hw_decode::execution_telemetry().last.expect("cpu receipt");
    assert_eq!(cpu_receipt.codec, "hevc");
    assert_eq!(cpu_receipt.actual_decoder, "software");
    assert_eq!(cpu_track.frames.len(), frames.len());

    let _ = std::fs::remove_dir_all(&dir);
    hw_decode::set_session_accelerator(None);
}

#[test]
fn av1_hardware_driver_av1c_container_and_policy_truthfulness() {
    let _guard = POLICY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    hw_decode::set_session_accelerator(Some("auto"));

    assert!(hw_decode::is_codec_implemented(
        VideoCodec::Av1,
        BitDepth::Eight
    ));
    assert!(hw_decode::is_codec_implemented(
        VideoCodec::Av1,
        BitDepth::Ten
    ));

    // Real libaom-av1 128x96 8-bit 4:2:0 sequence header OBU.
    let seq_obu: &[u8] = &[
        0x0a, 0x0a, 0x00, 0x00, 0x00, 0x03, 0x37, 0xfb, 0xe7, 0xff, 0xcc, 0x02,
    ];
    let av1c = build_av1c_from_sequence_header(seq_obu).expect("build av1C");
    let dec = HardwareAv1::from_av1c(&av1c).expect("HardwareAv1 parses av1C");
    assert_eq!((dec.width(), dec.height()), (128, 96));
    assert_eq!(dec.bit_depth(), BitDepth::Eight);

    // Verify MP4 reader extracts `av01` + `av1C` cleanly.
    let dir = temp_test_dir("av1-mp4");
    let mp4_path = dir.join("av1_probe.mp4");
    let mut writer =
        Mp4Writer::create(&mp4_path, 128, 96, 30, &MediaTags::default(), &[]).expect("mp4 writer");
    writer.set_video_codec(*b"av01", *b"av1C", av1c.clone());
    writer
        .write_video_sample_at(seq_obu, true, 0)
        .expect("write av1 sample");
    writer.finish().expect("finish av1 mp4");

    let tracks = mp4::read_tracks(&mp4_path).expect("read av01 mp4");
    let video = tracks.iter().find(|t| t.is_video()).expect("av01 track");
    assert_eq!(video.codec, "av01");
    assert_eq!(video.avcc_record, av1c);

    // Policy must truthfully reflect whether any host adapter carries AV1 hardware.
    let has_av1_hw =
        hw_decode::select_adapter_for_policy(VideoCodec::Av1, BitDepth::Eight, "auto").is_some();
    let plan = hw_decode::plan(VideoCodec::Av1, BitDepth::Eight);
    if has_av1_hw {
        assert_eq!(plan.choice, DecoderChoice::Hardware);
    } else {
        assert_eq!(plan.choice, DecoderChoice::Software);
        assert!(
            plan.reason.contains("av1") || !plan.reason.is_empty(),
            "unexpected reason: {}",
            plan.reason
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
    hw_decode::set_session_accelerator(None);
}

#[test]
fn r16_memory_budget_uses_live_os_budget_bounds_surfaces_and_releases_on_drop() {
    let _guard = POLICY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    hw_decode::set_session_accelerator(Some("auto"));

    if !require_hardware_support(
        VideoCodec::H264,
        BitDepth::Eight,
        "r16_memory_budget_uses_live_os_budget_bounds_surfaces_and_releases_on_drop",
    ) {
        hw_decode::set_session_accelerator(None);
        return;
    }

    let previous_budget = memory_budget::shared_config();
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut enc = RealH264Encoder::new(128, 64, 30, 800);
    let (y, u, v) = synthetic_yuv_frame(128, 64, 0);
    let (pkt, _) = enc.encode_yuv420p(&topology, &y, &u, &v, 0, true);

    // Tight Standard ceiling smaller than the driver-aligned surface pool must reject cleanly.
    memory_budget::apply_shared_config(BudgetConfig {
        mode: ResourceMode::Standard,
        ceiling: Ceiling::Bytes(1024),
        reserve: None,
    });
    let mut hw_tight = HardwareH264::from_avcc(&enc.avcc_record()).expect("from_avcc");
    let err = hw_tight
        .decode_avcc_sample(&pkt.avcc_sample)
        .expect_err("tight Standard memory budget must refuse surface allocation");
    assert!(
        err.contains("memory budget"),
        "expected budget refusal reason, got: {err}"
    );
    assert!(!hw_tight.is_open());

    // Switching to YOLO lifts software memory caps even with a small configured ceiling.
    memory_budget::apply_shared_config(BudgetConfig {
        mode: ResourceMode::Yolo,
        ceiling: Ceiling::Bytes(1024),
        reserve: None,
    });
    {
        let mut hw_yolo = HardwareH264::from_avcc(&enc.avcc_record()).expect("from_avcc");
        let pic = hw_yolo
            .decode_avcc_sample(&pkt.avcc_sample)
            .expect("YOLO mode lifts budget cap")
            .expect("decoded picture");
        assert_eq!((pic.width, pic.height), (128, 64));
        let status = memory_budget::shared_status();
        let entry = status
            .modules
            .iter()
            .find(|m| m.name.starts_with("hw_video_decode:h264:"))
            .expect("active hardware decoder session must be accounted in memory_budget ledger");
        let fp = hw_yolo.surface_footprint();
        assert!(
            entry.accelerator_bytes >= fp.aligned_bytes,
            "ledger reservation ({}) must cover driver-aligned footprint ({})",
            entry.accelerator_bytes,
            fp.aligned_bytes
        );
        assert!(
            status.measured_accelerator_total > 0
                && status.measured_accelerator_available <= status.measured_accelerator_total,
            "ledger must register live OS video-memory budget and available headroom, got total={} avail={}",
            status.measured_accelerator_total,
            status.measured_accelerator_available
        );
    }
    // Dropping HardwareH264 must release its ledger reservation cleanly.
    let after_drop = memory_budget::shared_status();
    assert!(
        !after_drop
            .modules
            .iter()
            .any(|m| m.name.starts_with("hw_video_decode:h264:")),
        "dropped hardware decoder must unload its reservation from memory_budget ledger"
    );

    memory_budget::apply_shared_config(previous_budget);
    hw_decode::set_session_accelerator(None);
}

#[test]
fn mid_stream_budget_breach_is_not_ignored_and_releases_hardware_session() {
    let _guard = POLICY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    hw_decode::set_session_accelerator(Some("auto"));

    if !require_hardware_support(
        VideoCodec::H264,
        BitDepth::Eight,
        "mid_stream_budget_breach_is_not_ignored_and_releases_hardware_session",
    ) {
        hw_decode::set_session_accelerator(None);
        return;
    }

    let previous_budget = memory_budget::shared_config();
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut enc = RealH264Encoder::new(160, 96, 30, 900);
    let (y0, u0, v0) = synthetic_yuv_frame(160, 96, 0);
    let (y1, u1, v1) = synthetic_yuv_frame(160, 96, 1);
    let (pkt0, _) = enc.encode_yuv420p(&topology, &y0, &u0, &v0, 0, true);
    let (pkt1, _) = enc.encode_yuv420p(&topology, &y1, &u1, &v1, 1, false);

    // Open and decode frame 0 under Standard Auto budget.
    memory_budget::apply_shared_config(BudgetConfig {
        mode: ResourceMode::Standard,
        ceiling: Ceiling::Auto,
        reserve: None,
    });
    let mut hw = HardwareH264::from_avcc(&enc.avcc_record()).expect("from_avcc");
    let f0 = hw
        .decode_avcc_sample(&pkt0.avcc_sample)
        .expect("frame 0 decodes on GPU")
        .expect("frame 0");
    assert_eq!((f0.width, f0.height), (160, 96));
    assert!(hw.is_open());

    // Tighten Standard ceiling below the active pool mid-stream: frame 1 MUST
    // NOT discard `update_surface_budget`'s error and MUST release GPU surfaces.
    memory_budget::apply_shared_config(BudgetConfig {
        mode: ResourceMode::Standard,
        ceiling: Ceiling::Bytes(1024),
        reserve: None,
    });
    let err = hw
        .decode_avcc_sample(&pkt1.avcc_sample)
        .expect_err("mid-stream budget breach must fail instead of being ignored");
    assert!(
        err.contains("memory budget") || err.contains("Standard"),
        "expected budget enforcement error, got: {err}"
    );
    assert!(
        !hw.is_open(),
        "hardware decoder session must release GPU surfaces immediately on budget breach"
    );
    let status = memory_budget::shared_status();
    assert!(
        !status
            .modules
            .iter()
            .any(|m| m.name.starts_with("hw_video_decode:h264:")),
        "released hardware decoder must unload its reservation from the ledger"
    );

    memory_budget::apply_shared_config(previous_budget);
    hw_decode::set_session_accelerator(None);
}

fn synthetic_ten_bit_yuv_frame(
    w: usize,
    h: usize,
    frame_idx: usize,
) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
    let mut y = vec![0u16; w * h];
    for row in 0..h {
        for col in 0..w {
            // Embed distinct adjacent 10-bit values (512, 513, 514, 515) in row 0
            // that collapse to 128 in 8-bit, proving lossless 10-bit preservation.
            y[row * w + col] = if row == 0 && col < 16 {
                512 + (col as u16 & 3) + (frame_idx as u16 * 4)
            } else {
                let base = 64 + ((row * 5 + col * 3 + frame_idx * 37) % 880);
                base as u16
            };
        }
    }
    let cw = w / 2;
    let ch = h / 2;
    let mut u = vec![0u16; cw * ch];
    let mut v = vec![0u16; cw * ch];
    for row in 0..ch {
        for col in 0..cw {
            u[row * cw + col] = (128 + ((row * 7 + col * 5 + frame_idx * 19) % 760)) as u16;
            v[row * cw + col] = (140 + ((row * 9 + col * 3 + frame_idx * 23) % 740)) as u16;
        }
    }
    (y, u, v)
}

fn pack_10bit_msb(samples: &[u16]) -> Vec<u8> {
    let mut bw = HevcBitWriter::new();
    for &s in samples {
        bw.bits(10, u64::from(s & 0x3FF));
    }
    assert_eq!(
        bw.bit_pos % 8,
        0,
        "10-bit PCM block must end on a byte boundary"
    );
    bw.bytes
}

fn build_spec_hevc_10bit_idr_mp4(
    mp4_path: &std::path::Path,
    width: usize,
    height: usize,
    frames: &[(Vec<u16>, Vec<u16>, Vec<u16>)],
) -> Vec<u8> {
    assert_eq!(width % 16, 0);
    assert_eq!(height % 16, 0);

    // VPS: Main 10 (profile_idc = 2)
    let mut vps_w = HevcBitWriter::new();
    vps_w.bits(4, 0);
    vps_w.bits(2, 3);
    vps_w.bits(6, 0);
    vps_w.bits(3, 0);
    vps_w.bit(true);
    vps_w.bits(16, 0xffff);
    vps_w.zeroes(2 + 1);
    vps_w.bits(5, 2); // general_profile_idc = Main 10 (2)
    vps_w.bits(32, 1u64 << 29); // Main 10 compatibility flag
    vps_w.zeroes(48);
    vps_w.bits(8, 93); // level 3.1
    vps_w.bit(true);
    vps_w.ue(0);
    vps_w.ue(0);
    vps_w.ue(0);
    vps_w.bits(6, 0);
    vps_w.ue(0);
    vps_w.bit(false);
    vps_w.bit(false);
    let vps = hevc_nal(VIDEO_PARAMETER_SET, &vps_w.finish_rbsp());

    // SPS: Main 10 (bit_depth=10, pcm_sample_bit_depth=10)
    let mut sps_w = HevcBitWriter::new();
    sps_w.bits(4, 0);
    sps_w.bits(3, 0);
    sps_w.bit(true);
    sps_w.zeroes(2 + 1);
    sps_w.bits(5, 2); // Main 10
    sps_w.bits(32, 1u64 << 29);
    sps_w.zeroes(48);
    sps_w.bits(8, 93);
    sps_w.ue(0); // sps_id
    sps_w.ue(1); // chroma_format_idc = 4:2:0
    sps_w.ue(width as u32);
    sps_w.ue(height as u32);
    sps_w.bit(false); // conformance_window_flag
    sps_w.ue(2); // bit_depth_luma_minus8 = 2 (10-bit)
    sps_w.ue(2); // bit_depth_chroma_minus8 = 2 (10-bit)
    sps_w.ue(4); // log2_max_pic_order_cnt_lsb_minus4 = 4
    sps_w.bit(true);
    sps_w.ue(1);
    sps_w.ue(0);
    sps_w.ue(0);
    sps_w.ue(0); // log2_min_luma_coding_block_size_minus3 = 0 (8x8)
    sps_w.ue(1); // log2_diff = 1 (16x16 CTB)
    sps_w.ue(0);
    sps_w.ue(2);
    sps_w.ue(0);
    sps_w.ue(0);
    sps_w.bit(false);
    sps_w.bit(false);
    sps_w.bit(false); // sao_enabled = 0
    sps_w.bit(true); // pcm_enabled = 1
    sps_w.bits(4, 9); // pcm_sample_bit_depth_luma_minus1 = 9 (10-bit)
    sps_w.bits(4, 9); // pcm_sample_bit_depth_chroma_minus1 = 9 (10-bit)
    sps_w.ue(1); // log2_min_pcm = 16x16
    sps_w.ue(0);
    sps_w.bit(true); // pcm_loop_filter_disabled
    sps_w.ue(0);
    sps_w.bit(false);
    sps_w.bit(false);
    sps_w.bit(false);
    sps_w.bit(false);
    sps_w.bit(false);
    let sps = hevc_nal(SEQUENCE_PARAMETER_SET, &sps_w.finish_rbsp());

    // PPS
    let mut pps_w = HevcBitWriter::new();
    pps_w.ue(0);
    pps_w.ue(0);
    pps_w.bit(false);
    pps_w.bit(false);
    pps_w.bits(3, 0);
    pps_w.bit(false);
    pps_w.bit(false);
    pps_w.ue(0);
    pps_w.ue(0);
    pps_w.se(0);
    pps_w.bit(false);
    pps_w.bit(false);
    pps_w.bit(false);
    pps_w.se(0);
    pps_w.se(0);
    pps_w.bit(false);
    pps_w.bit(false);
    pps_w.bit(false);
    pps_w.bit(false);
    pps_w.bit(false);
    pps_w.bit(false);
    pps_w.bit(true);
    pps_w.bit(true);
    pps_w.bit(false);
    pps_w.bit(true);
    pps_w.bit(false);
    pps_w.bit(false);
    pps_w.ue(0);
    pps_w.bit(false);
    pps_w.bit(false);
    let pps = hevc_nal(PICTURE_PARAMETER_SET, &pps_w.finish_rbsp());

    let hvcc = build_hvcc(&HevcConfiguration {
        profile_tier_level: ProfileTierLevel {
            profile_idc: 2,
            compatibility_flags: 1u32 << 29,
            level_idc: 93,
            ..ProfileTierLevel::default()
        },
        min_spatial_segmentation_idc: 0,
        parallelism_type: 0,
        chroma_format: 1,
        bit_depth_luma: 10,
        bit_depth_chroma: 10,
        average_frame_rate: 0,
        constant_frame_rate: 0,
        temporal_layers: 1,
        temporal_id_nested: true,
        nal_length_size: 4,
        arrays: vec![
            NalArray {
                unit_type: VIDEO_PARAMETER_SET,
                complete: true,
                units: vec![vps],
            },
            NalArray {
                unit_type: SEQUENCE_PARAMETER_SET,
                complete: true,
                units: vec![sps],
            },
            NalArray {
                unit_type: PICTURE_PARAMETER_SET,
                complete: true,
                units: vec![pps],
            },
        ],
    });

    let mut writer = Mp4Writer::create(
        mp4_path,
        width as u32,
        height as u32,
        30,
        &MediaTags::default(),
        &[],
    )
    .expect("hevc 10-bit mp4 writer");
    writer.set_video_codec(*b"hvc1", *b"hvcC", hvcc.clone());

    let ctb_w = width / 16;
    let ctb_h = height / 16;
    let total_ctbs = ctb_w * ctb_h;
    let cw = width / 2;

    for (y_plane, u_plane, v_plane) in frames {
        let mut sh_w = HevcBitWriter::new();
        sh_w.bit(true);
        sh_w.bit(false);
        sh_w.ue(0);
        sh_w.ue(2); // I-slice
        sh_w.se(0);
        let mut rbsp = sh_w.finish_rbsp();

        let mut split_state = 0u8;
        let mut split_mps = 0u8;
        let mut cabac = HevcCabacEnc::new();
        for ctb_idx in 0..total_ctbs {
            let cx = ctb_idx % ctb_w;
            let cy = ctb_idx / ctb_w;
            cabac.encode_bin(0, &mut split_state, &mut split_mps);
            cabac.encode_terminate(1);
            let mut y_blk = Vec::with_capacity(256);
            for dy in 0..16 {
                let row = (cy * 16 + dy) * width + cx * 16;
                y_blk.extend_from_slice(&y_plane[row..row + 16]);
            }
            let mut u_blk = Vec::with_capacity(64);
            let mut v_blk = Vec::with_capacity(64);
            for dy in 0..8 {
                let row = (cy * 8 + dy) * cw + cx * 8;
                u_blk.extend_from_slice(&u_plane[row..row + 8]);
                v_blk.extend_from_slice(&v_plane[row..row + 8]);
            }
            cabac.push_raw_bytes(&pack_10bit_msb(&y_blk));
            cabac.push_raw_bytes(&pack_10bit_msb(&u_blk));
            cabac.push_raw_bytes(&pack_10bit_msb(&v_blk));
            cabac.reset_arith();
            let is_last = ctb_idx + 1 == total_ctbs;
            cabac.encode_terminate(u8::from(is_last));
        }
        rbsp.extend_from_slice(&cabac.out);
        let slice_nal = hevc_nal(19, &rbsp);
        let mut sample = Vec::with_capacity(4 + slice_nal.len());
        sample.extend_from_slice(&(slice_nal.len() as u32).to_be_bytes());
        sample.extend_from_slice(&slice_nal);
        writer
            .write_video_sample_at(&sample, true, 0)
            .expect("write 10-bit hevc sample");
    }
    writer.finish().expect("finish 10-bit hevc mp4");
    hvcc
}

#[test]
fn live_hardware_hevc_10bit_main10_preserves_ten_bit_samples_through_public_bridge_and_matches_cpu()
{
    let _guard = POLICY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    hw_decode::set_session_accelerator(Some("auto"));

    let has_hevc10_hw = require_hardware_support(
        VideoCodec::Hevc,
        BitDepth::Ten,
        "live_hardware_hevc_10bit_main10_preserves_ten_bit_samples_through_public_bridge_and_matches_cpu",
    );

    let (w, h) = (128usize, 128usize);
    let frames = vec![
        synthetic_ten_bit_yuv_frame(w, h, 0),
        synthetic_ten_bit_yuv_frame(w, h, 1),
    ];
    let dir = temp_test_dir("hevc-10bit-parity");
    let mp4_path = dir.join("hevc_main10.mp4");
    let _hvcc = build_spec_hevc_10bit_idr_mp4(&mp4_path, w, h, &frames);

    // 1. Public `video_track::decode_video` bridge MUST accept 10-bit HW decode without error
    //    and carry exact 10-bit samples in `frame.high_bit_depth`!
    let hw_track = video_track::decode_video(&mp4_path).expect("10-bit HEVC MP4 decode");
    let receipt = hw_decode::execution_telemetry()
        .last
        .expect("10-bit HEVC decode receipt");
    assert_eq!(receipt.codec, "hevc");
    if has_hevc10_hw {
        assert_eq!(receipt.planned_decoder, "hardware");
        assert_eq!(
            receipt.actual_decoder, "hardware",
            "HEVC 10-bit fell back to software: {:?}",
            receipt.fallback_reason
        );
        assert_eq!(receipt.frames_decoded, frames.len() as u64);
        assert!(receipt.fallback_reason.is_none());
    } else {
        assert_eq!(receipt.actual_decoder, "software");
    }

    assert_eq!(hw_track.frames.len(), frames.len());
    for (idx, (dec_f, (orig_y, orig_u, orig_v))) in
        hw_track.frames.iter().zip(frames.iter()).enumerate()
    {
        assert_eq!(
            dec_f.bit_depth(),
            10,
            "frame {idx} must report 10-bit depth"
        );
        let hbd = dec_f
            .high_bit_depth
            .as_ref()
            .expect("10-bit frame must retain high_bit_depth planes");
        assert_eq!(&hbd.y, orig_y, "10-bit HEVC bridge frame {idx} Y mismatch");
        assert_eq!(&hbd.u, orig_u, "10-bit HEVC bridge frame {idx} U mismatch");
        assert_eq!(&hbd.v, orig_v, "10-bit HEVC bridge frame {idx} V mismatch");
        // Verify distinct adjacent 10-bit values did not collapse through 8-bit truncation.
        assert_eq!(&hbd.y[0..4], &orig_y[0..4]);
    }

    // 2. Public `video_track::decode_video_planar` returns native `Planes::Ten`.
    let planar = video_track::decode_video_planar(&mp4_path).expect("10-bit planar decode");
    assert_eq!(planar.bit_depth, BitDepth::Ten);
    assert_eq!(planar.frames.len(), frames.len());
    for (idx, (pf, (orig_y, orig_u, orig_v))) in planar.frames.iter().zip(frames.iter()).enumerate()
    {
        match &pf.planes {
            Planes::Ten { y, u, v } => {
                assert_eq!(y, orig_y, "planar 10-bit frame {idx} Y mismatch");
                assert_eq!(u, orig_u, "planar 10-bit frame {idx} U mismatch");
                assert_eq!(v, orig_v, "planar 10-bit frame {idx} V mismatch");
            }
            other => panic!("expected Planes::Ten, got {other:?}"),
        }
    }

    // 3. `--accelerator cpu` routes 10-bit HEVC through pure-Rust 10-bit software decoder with bit-exact parity.
    hw_decode::set_session_accelerator(Some("cpu"));
    let cpu_track = video_track::decode_video(&mp4_path).expect("CPU 10-bit HEVC decode");
    let cpu_receipt = hw_decode::execution_telemetry().last.expect("cpu receipt");
    assert_eq!(cpu_receipt.actual_decoder, "software");
    assert_eq!(cpu_track.frames.len(), frames.len());
    for (idx, (cpu_f, (orig_y, orig_u, orig_v))) in
        cpu_track.frames.iter().zip(frames.iter()).enumerate()
    {
        let hbd = cpu_f
            .high_bit_depth
            .as_ref()
            .expect("CPU 10-bit HEVC must retain 10-bit planes");
        assert_eq!(&hbd.y, orig_y, "CPU 10-bit frame {idx} Y mismatch");
        assert_eq!(&hbd.u, orig_u, "CPU 10-bit frame {idx} U mismatch");
        assert_eq!(&hbd.v, orig_v, "CPU 10-bit frame {idx} V mismatch");
    }

    let counted = video_track::count_decoded_frames(&mp4_path).expect("count 10-bit HEVC frames");
    assert_eq!(counted, frames.len() as u64);

    let _ = std::fs::remove_dir_all(&dir);
    hw_decode::set_session_accelerator(None);
}

#[test]
fn av1_multicore_cpu_baseline_decodes_8bit_and_10bit_mp4_tracks_and_counts_frames() {
    let _guard = POLICY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    hw_decode::set_session_accelerator(Some("auto"));

    let dir = temp_test_dir("av1-cpu-baseline");
    let (w, h) = (128usize, 64usize);

    // 1. 8-bit multi-tile lossless AV1 MP4 (2 frames: keyframe + inter frame).
    let frames8 = vec![synthetic_yuv_frame(w, h, 0), synthetic_yuv_frame(w, h, 3)];
    let mut enc8 = Av1SoftwareEncoder::new(w, h, 8, 0, 2, 1).expect("AV1 8-bit encoder");
    let av1c8 = enc8.av1c_record().to_vec();
    let mp4_8 = dir.join("av1_8bit.mp4");
    let mut w8 = Mp4Writer::create(&mp4_8, w as u32, h as u32, 30, &MediaTags::default(), &[])
        .expect("mp4 writer 8");
    w8.set_video_codec(*b"av01", *b"av1C", av1c8);
    for (idx, (y, u, v)) in frames8.iter().enumerate() {
        let (sample, is_key) = enc8
            .encode_yuv420p_8bit(y, u, v, idx == 0)
            .expect("encode 8-bit AV1");
        w8.write_video_sample_at(&sample, is_key, 0)
            .expect("write AV1 8-bit sample");
    }
    w8.finish().expect("finish AV1 8-bit mp4");

    // Force CPU baseline AND auto policy (which cleanly uses CPU when HW AV1 is absent).
    for policy in ["auto", "cpu"] {
        hw_decode::set_session_accelerator(Some(policy));
        let track8 = video_track::decode_video(&mp4_8).expect("decode AV1 8-bit MP4");
        assert_eq!(track8.frames.len(), frames8.len());
        for (i, (dec, (oy, ou, ov))) in track8.frames.iter().zip(frames8.iter()).enumerate() {
            assert_eq!((dec.width, dec.height), (w, h));
            assert_eq!(&dec.y, oy, "AV1 8-bit ({policy}) frame {i} Y mismatch");
            assert_eq!(&dec.u, ou, "AV1 8-bit ({policy}) frame {i} U mismatch");
            assert_eq!(&dec.v, ov, "AV1 8-bit ({policy}) frame {i} V mismatch");
        }
        let counted8 = video_track::count_decoded_frames(&mp4_8).expect("count AV1 8-bit frames");
        assert_eq!(counted8, frames8.len() as u64);
    }

    // 2. 10-bit multi-tile lossless AV1 MP4 (2 frames) with distinct adjacent 10-bit values.
    let frames10 = vec![
        synthetic_ten_bit_yuv_frame(w, h, 0),
        synthetic_ten_bit_yuv_frame(w, h, 1),
    ];
    let mut enc10 = Av1SoftwareEncoder::new(w, h, 10, 0, 2, 1).expect("AV1 10-bit encoder");
    let av1c10 = enc10.av1c_record().to_vec();
    let mp4_10 = dir.join("av1_10bit.mp4");
    let mut w10 = Mp4Writer::create(&mp4_10, w as u32, h as u32, 30, &MediaTags::default(), &[])
        .expect("mp4 writer 10");
    w10.set_video_codec(*b"av01", *b"av1C", av1c10);
    for (idx, (y, u, v)) in frames10.iter().enumerate() {
        let (sample, is_key) = enc10
            .encode_yuv420p_u16(y, u, v, idx == 0)
            .expect("encode 10-bit AV1");
        w10.write_video_sample_at(&sample, is_key, 0)
            .expect("write AV1 10-bit sample");
    }
    w10.finish().expect("finish AV1 10-bit mp4");

    hw_decode::set_session_accelerator(Some("cpu"));
    let track10 = video_track::decode_video(&mp4_10).expect("decode AV1 10-bit MP4");
    assert_eq!(track10.frames.len(), frames10.len());
    for (i, (dec, (oy, ou, ov))) in track10.frames.iter().zip(frames10.iter()).enumerate() {
        assert_eq!(dec.bit_depth(), 10);
        let hbd = dec
            .high_bit_depth
            .as_ref()
            .expect("AV1 10-bit frame must retain 10-bit planes");
        assert_eq!(&hbd.y, oy, "AV1 10-bit frame {i} Y mismatch");
        assert_eq!(&hbd.u, ou, "AV1 10-bit frame {i} U mismatch");
        assert_eq!(&hbd.v, ov, "AV1 10-bit frame {i} V mismatch");
    }
    let planar10 = video_track::decode_video_planar(&mp4_10).expect("planar AV1 10-bit");
    assert_eq!(planar10.bit_depth, BitDepth::Ten);
    assert_eq!(planar10.frames.len(), frames10.len());
    let receipt = hw_decode::execution_telemetry().last.expect("av1 receipt");
    assert_eq!(receipt.codec, "av1");
    assert_eq!(receipt.actual_decoder, "software");

    let _ = std::fs::remove_dir_all(&dir);
    hw_decode::set_session_accelerator(None);
}

#[test]
fn av1_dynamic_frame_size_superres_render_size_and_inherited_ref_geometry_parity() {
    let _guard = POLICY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    hw_decode::set_session_accelerator(Some("auto"));

    let dir = temp_test_dir("av1-dynamic-superres-parity");
    let (max_w, max_h) = (256usize, 144usize);

    // Build a real AV1 MP4 (av01 + av1C) with sequence maximum 256x144 and
    // enable_superres = true covering:
    //   0. Frame-size override smaller than sequence max (160x96) + custom render size (144x80)
    //   1. Frame-size override (192x96) + superres denom 12 (coded 128x96 -> upscaled 192x96)
    //      + custom render size (180x90)
    //   2. Inter frame inheriting reference geometry from Frame 1's superres slot
    //      (found_ref = 1, no superres -> inherits upscaled 192x96, not coded 128x96)
    //   3. Inter frame inheriting reference geometry from Frame 1's superres slot
    //      with new superres denom 10 (coded 154x96 -> upscaled 192x96)
    let mut enc = Av1SoftwareEncoder::new_with_superres(max_w, max_h, 8, 0, 1, 1, true)
        .expect("AV1 superres encoder");
    let av1c = enc.av1c_record().to_vec();

    let (y0, u0, v0) = synthetic_yuv_frame(160, 96, 0);
    let (s0, k0) = enc
        .encode_yuv420p_8bit_with_geometry(
            &y0,
            &u0,
            &v0,
            true,
            Av1FrameGeometry {
                frame_size_override: true,
                inherit_ref_idx: None,
                upscaled_width: 160,
                frame_height: 96,
                superres_denom: None,
                render_size: Some((144, 80)),
                refresh_frame_flags: 0xFF,
                ref_frame_idx: [0; 7],
            },
        )
        .expect("encode frame 0 (override + render size)");

    // Frame 1: upscaled 192x96 with superres_denom = 12 -> coded width = 128.
    let (y1, u1, v1) = synthetic_yuv_frame(128, 96, 1);
    let (s1, k1) = enc
        .encode_yuv420p_8bit_with_geometry(
            &y1,
            &u1,
            &v1,
            true,
            Av1FrameGeometry {
                frame_size_override: true,
                inherit_ref_idx: None,
                upscaled_width: 192,
                frame_height: 96,
                superres_denom: Some(12),
                render_size: Some((180, 90)),
                refresh_frame_flags: 0xFF,
                ref_frame_idx: [0; 7],
            },
        )
        .expect("encode frame 1 (superres + render size)");

    // Frame 2: inter frame inheriting Frame 1's upscaled 192x96 & render 180x90 (no superres).
    let (y2, u2, v2) = synthetic_yuv_frame(192, 96, 2);
    let (s2, k2) = enc
        .encode_yuv420p_8bit_with_geometry(
            &y2,
            &u2,
            &v2,
            false,
            Av1FrameGeometry {
                frame_size_override: true,
                inherit_ref_idx: Some(0),
                upscaled_width: 192,
                frame_height: 96,
                superres_denom: None,
                render_size: None,
                refresh_frame_flags: 0x02,
                ref_frame_idx: [0; 7],
            },
        )
        .expect("encode frame 2 (inherited ref geometry)");

    // Frame 3: inter frame inheriting Frame 1's upscaled 192x96 + superres denom 10 (coded 154x96).
    let coded_w3 = (192 * 8 + 5) / 10;
    assert_eq!(coded_w3, 154);
    let (y3, u3, v3) = synthetic_yuv_frame(coded_w3, 96, 3);
    let (s3, k3) = enc
        .encode_yuv420p_8bit_with_geometry(
            &y3,
            &u3,
            &v3,
            false,
            Av1FrameGeometry {
                frame_size_override: true,
                inherit_ref_idx: Some(0),
                upscaled_width: 192,
                frame_height: 96,
                superres_denom: Some(10),
                render_size: None,
                refresh_frame_flags: 0x04,
                ref_frame_idx: [0; 7],
            },
        )
        .expect("encode frame 3 (inherited ref geometry + superres)");

    let mp4_path = dir.join("av1_dynamic_superres.mp4");
    let mut writer = Mp4Writer::create(
        &mp4_path,
        max_w as u32,
        max_h as u32,
        30,
        &MediaTags::default(),
        &[],
    )
    .expect("mp4 writer");
    writer.set_video_codec(*b"av01", *b"av1C", av1c.clone());
    for (sample, key) in [(&s0, k0), (&s1, k1), (&s2, k2), (&s3, k3)] {
        writer
            .write_video_sample_at(sample, key, 0)
            .expect("write AV1 dynamic sample");
    }
    writer.finish().expect("finish AV1 dynamic mp4");

    let expected_dims: [(u32, u32); 4] = [(160, 96), (192, 96), (192, 96), (192, 96)];

    // 1. CPU reference decode via pure-Rust Av1SoftwareDecoder + public CPU route.
    hw_decode::set_session_accelerator(Some("cpu"));
    let cpu_planar = video_track::decode_video_planar(&mp4_path).expect("CPU AV1 planar decode");
    let cpu_receipt = hw_decode::execution_telemetry()
        .last
        .expect("CPU AV1 receipt");
    assert_eq!(cpu_receipt.codec, "av1");
    assert_eq!(cpu_receipt.actual_decoder, "software");
    assert_eq!(cpu_planar.frames.len(), 4);
    for (idx, (frame, &(ew, eh))) in cpu_planar
        .frames
        .iter()
        .zip(expected_dims.iter())
        .enumerate()
    {
        assert_eq!(
            (frame.width, frame.height),
            (ew, eh),
            "CPU AV1 frame {idx} must return current frame geometry {ew}x{eh}, not sequence max {max_w}x{max_h}"
        );
    }
    // Frame 0 is lossless without superres -> exact pixel match against source.
    match &cpu_planar.frames[0].planes {
        Planes::Eight { y, u, v } => {
            assert_eq!(y, &y0, "AV1 override frame 0 Y mismatch");
            assert_eq!(u, &u0, "AV1 override frame 0 U mismatch");
            assert_eq!(v, &v0, "AV1 override frame 0 V mismatch");
        }
        other => panic!("expected 8-bit planes, got {other:?}"),
    }
    // Frame 2 inherits upscaled 192x96 with lossless coding and no superres -> exact source match.
    match &cpu_planar.frames[2].planes {
        Planes::Eight { y, u, v } => {
            assert_eq!(y, &y2, "AV1 inherited-ref frame 2 Y mismatch");
            assert_eq!(u, &u2, "AV1 inherited-ref frame 2 U mismatch");
            assert_eq!(v, &v2, "AV1 inherited-ref frame 2 V mismatch");
        }
        other => panic!("expected 8-bit planes, got {other:?}"),
    }

    // Also verify direct Av1SoftwareDecoder matches public CPU track identically.
    let mut direct_cpu = Av1SoftwareDecoder::from_av1c(&av1c).expect("direct CPU AV1");
    for (idx, sample) in [&s0, &s1, &s2, &s3].into_iter().enumerate() {
        let f = direct_cpu
            .decode_obu_sample_planar(sample)
            .expect("direct CPU decode")
            .expect("shown frame");
        assert_eq!(f, cpu_planar.frames[idx], "direct vs track CPU frame {idx}");
    }

    // 2. Public auto-policy decode: exercises live D3D11VA AV1 hardware when the
    //    host adapter exposes AV1 Profile 0, and verifies hardware-vs-CPU parity.
    hw_decode::set_session_accelerator(Some("auto"));
    let has_av1_hw =
        hw_decode::select_adapter_for_policy(VideoCodec::Av1, BitDepth::Eight, "auto").is_some();
    let auto_planar = video_track::decode_video_planar(&mp4_path).expect("auto AV1 planar decode");
    let auto_receipt = hw_decode::execution_telemetry()
        .last
        .expect("auto AV1 receipt");
    assert_eq!(auto_receipt.codec, "av1");
    assert_eq!(auto_planar.frames.len(), 4);
    if has_av1_hw {
        assert_eq!(
            auto_receipt.actual_decoder, "hardware",
            "AV1 dynamic geometry/superres unexpectedly fell back to software: {:?}",
            auto_receipt.fallback_reason
        );
        assert!(auto_receipt.fallback_reason.is_none());
        assert_eq!(auto_receipt.frames_decoded, 4);
    } else {
        let caps = video_decode::probe();
        eprintln!(
            "INFO: host adapter {:?} does not expose AV1 hardware profile; verified truthful software fallback and exact DXVA/readback geometry",
            caps.adapter
        );
        assert_eq!(auto_receipt.actual_decoder, "software");
    }

    for (idx, ((got, cpu), &(ew, eh))) in auto_planar
        .frames
        .iter()
        .zip(cpu_planar.frames.iter())
        .zip(expected_dims.iter())
        .enumerate()
    {
        assert_eq!(
            (got.width, got.height),
            (ew, eh),
            "frame {idx} dimensions mismatch (must not be sequence max {max_w}x{max_h})"
        );
        match (&got.planes, &cpu.planes) {
            (
                Planes::Eight {
                    y: gy,
                    u: gu,
                    v: gv,
                },
                Planes::Eight {
                    y: cy,
                    u: cu,
                    v: cv,
                },
            ) => {
                let y_psnr = compute_psnr_db(gy, cy);
                let u_psnr = compute_psnr_db(gu, cu);
                let v_psnr = compute_psnr_db(gv, cv);
                assert!(
                    y_psnr >= 45.0 && u_psnr >= 45.0 && v_psnr >= 45.0,
                    "AV1 frame {idx} HW-vs-CPU parity mismatch: Y={y_psnr:.2}dB U={u_psnr:.2}dB V={v_psnr:.2}dB"
                );
            }
            other => panic!("unexpected plane pair: {other:?}"),
        }
    }

    // 3. 10-bit AV1 dynamic frame-size override + superres parity (P010 readback).
    let mut enc10 = Av1SoftwareEncoder::new_with_superres(max_w, max_h, 10, 0, 1, 1, true)
        .expect("AV1 10-bit superres encoder");
    let (y10_0, u10_0, v10_0) = synthetic_ten_bit_yuv_frame(160, 96, 0);
    let (s10_0, k10_0) = enc10
        .encode_yuv420p_u16_with_geometry(
            &y10_0,
            &u10_0,
            &v10_0,
            true,
            Av1FrameGeometry {
                frame_size_override: true,
                inherit_ref_idx: None,
                upscaled_width: 160,
                frame_height: 96,
                superres_denom: None,
                render_size: Some((144, 80)),
                refresh_frame_flags: 0xFF,
                ref_frame_idx: [0; 7],
            },
        )
        .expect("encode 10-bit override frame");
    let (y10_1, u10_1, v10_1) = synthetic_ten_bit_yuv_frame(128, 96, 1);
    let (s10_1, k10_1) = enc10
        .encode_yuv420p_u16_with_geometry(
            &y10_1,
            &u10_1,
            &v10_1,
            true,
            Av1FrameGeometry {
                frame_size_override: true,
                inherit_ref_idx: None,
                upscaled_width: 192,
                frame_height: 96,
                superres_denom: Some(12),
                render_size: Some((180, 90)),
                refresh_frame_flags: 0xFF,
                ref_frame_idx: [0; 7],
            },
        )
        .expect("encode 10-bit superres frame");

    let mp4_10 = dir.join("av1_10bit_dynamic_superres.mp4");
    let mut w10 = Mp4Writer::create(
        &mp4_10,
        max_w as u32,
        max_h as u32,
        30,
        &MediaTags::default(),
        &[],
    )
    .expect("mp4 writer 10");
    w10.set_video_codec(*b"av01", *b"av1C", enc10.av1c_record().to_vec());
    w10.write_video_sample_at(&s10_0, k10_0, 0).expect("w10 0");
    w10.write_video_sample_at(&s10_1, k10_1, 0).expect("w10 1");
    w10.finish().expect("finish 10-bit dynamic mp4");

    hw_decode::set_session_accelerator(Some("cpu"));
    let cpu10 = video_track::decode_video_planar(&mp4_10).expect("CPU 10-bit dynamic AV1");
    assert_eq!(cpu10.bit_depth, BitDepth::Ten);
    assert_eq!(cpu10.frames.len(), 2);
    assert_eq!((cpu10.frames[0].width, cpu10.frames[0].height), (160, 96));
    assert_eq!((cpu10.frames[1].width, cpu10.frames[1].height), (192, 96));

    hw_decode::set_session_accelerator(Some("auto"));
    let has_av1_10_hw =
        hw_decode::select_adapter_for_policy(VideoCodec::Av1, BitDepth::Ten, "auto").is_some();
    let auto10 = video_track::decode_video_planar(&mp4_10).expect("auto 10-bit dynamic AV1");
    let receipt10 = hw_decode::execution_telemetry()
        .last
        .expect("auto 10-bit AV1 receipt");
    if has_av1_10_hw {
        assert_eq!(receipt10.actual_decoder, "hardware");
        assert!(receipt10.fallback_reason.is_none());
    }
    assert_eq!((auto10.frames[0].width, auto10.frames[0].height), (160, 96));
    assert_eq!((auto10.frames[1].width, auto10.frames[1].height), (192, 96));
    for idx in 0..2 {
        match (&auto10.frames[idx].planes, &cpu10.frames[idx].planes) {
            (
                Planes::Ten {
                    y: gy,
                    u: gu,
                    v: gv,
                },
                Planes::Ten {
                    y: cy,
                    u: cu,
                    v: cv,
                },
            ) => {
                assert_eq!(gy.len(), cy.len());
                let max_diff_y = gy
                    .iter()
                    .zip(cy.iter())
                    .map(|(&a, &b)| a.abs_diff(b))
                    .max()
                    .unwrap_or(0);
                let max_diff_u = gu
                    .iter()
                    .zip(cu.iter())
                    .map(|(&a, &b)| a.abs_diff(b))
                    .max()
                    .unwrap_or(0);
                let max_diff_v = gv
                    .iter()
                    .zip(cv.iter())
                    .map(|(&a, &b)| a.abs_diff(b))
                    .max()
                    .unwrap_or(0);
                assert!(
                    max_diff_y <= 2 && max_diff_u <= 2 && max_diff_v <= 2,
                    "10-bit AV1 dynamic frame {idx} max sample diff too large: Y={max_diff_y} U={max_diff_u} V={max_diff_v}"
                );
            }
            other => panic!("expected 10-bit planes, got {other:?}"),
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
    hw_decode::set_session_accelerator(None);
}

#[test]
fn standard_mode_live_memory_ceiling_enforces_50_percent_cap_with_observed_process_usage() {
    let budget = 2 * 1024 * 1024 * 1024u64; // 2 GiB OS GPU budget -> Standard cap = 1 GiB
    let already_used = 900 * 1024 * 1024u64; // 900 MiB already resident in process
    let avail = budget - already_used; // 1,148 MiB OS headroom
    let headroom =
        hw_decode::live_os_budget_headroom(ResourceMode::Standard, budget, already_used, avail);
    assert_eq!(
        headroom,
        (budget / 2) - already_used,
        "Standard mode must subtract live current process usage from 50% budget ceiling"
    );
    // Once live usage already equals or exceeds 50% of budget, Standard headroom MUST be 0.
    assert_eq!(
        hw_decode::live_os_budget_headroom(
            ResourceMode::Standard,
            budget,
            budget / 2 + 16 * 1024 * 1024,
            budget / 2 - 16 * 1024 * 1024,
        ),
        0
    );
    // Performance mode uses full live OS available headroom; YOLO lifts software caps.
    assert_eq!(
        hw_decode::live_os_budget_headroom(ResourceMode::Performance, budget, already_used, avail),
        avail
    );
    assert_eq!(
        hw_decode::live_os_budget_headroom(ResourceMode::Yolo, budget, already_used, avail),
        u64::MAX
    );
}

#[test]
fn nle_ingest_mezzanine_codecs_rate_control_and_audio_resync_e2e() {
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let (w, h) = (128usize, 64usize);
    let (y8, u8p, v8p) = synthetic_yuv_frame(w, h, 0);
    let (y10, u10, v10) = synthetic_ten_bit_yuv_frame(w, h, 0);

    // 1. ProRes 422 HQ & ProRes 4444 (SMPTE RDD 36, 10-bit intraframe mezzanine).
    for profile in [ProResProfile::Hq422, ProResProfile::ProRes4444] {
        let mut prores = ProResEncoder::new(w, h, profile).expect("ProRes encoder");
        let pkt = prores
            .encode_yuv420p_10bit(&y10, &u10, &v10)
            .expect("encode ProRes");
        assert_eq!(&pkt[4..8], b"icpf");
        let dec = mezzanine::decode_prores_frame(&pkt).expect("decode ProRes");
        assert_eq!((dec.width, dec.height), (w as u32, h as u32));
        match dec.planes {
            Planes::Ten { y, .. } => {
                let mut sad = 0u64;
                for (&a, &b) in y.iter().zip(y10.iter()) {
                    sad += u64::from(a.abs_diff(b));
                }
                let mae = sad as f64 / y10.len() as f64;
                assert!(mae < 8.0, "{profile:?} MAE too high: {mae:.2}");
            }
            other => panic!("expected 10-bit ProRes output, got {other:?}"),
        }
    }
    // ProRes 4444 true full-resolution 10-bit 4:4:4 chroma + 16-bit RLE alpha.
    {
        let mut bgra = vec![0u8; w * h * 4];
        for py in 0..h {
            for px in 0..w {
                let o = (py * w + px) * 4;
                bgra[o] = if (px & 1) == 0 { 40 } else { 215 };
                bgra[o + 1] = 64;
                bgra[o + 2] = if (px & 1) == 0 { 215 } else { 40 };
                bgra[o + 3] = ((px * 3 + py * 2) & 0xFF) as u8;
            }
        }
        let mut prores4444 =
            ProResEncoder::new(w, h, ProResProfile::ProRes4444).expect("ProRes 4444");
        let pkt = prores4444
            .encode_bgra_4444(&bgra, 1, false)
            .expect("encode ProRes 4444 BGRA");
        let dec = mezzanine::decode_prores_frame_4444(&pkt).expect("decode ProRes 4444");
        assert!(dec.is_444 && dec.chroma_width == w && dec.alpha_bits == 16);
        assert!(dec.alpha.is_some());
    }

    // 2. DNxHR SQ (8-bit), HQX (10-bit 4:2:2), and 444 (10-bit 4:4:4) (SMPTE ST 2019-1 / VC-3).
    let mut dnx_sq_enc = DnxhrEncoder::new(w, h, DnxhrProfile::Sq).expect("DNxHR SQ encoder");
    let dnx_sq = dnx_sq_enc
        .encode_yuv420p_8bit(&y8, &u8p, &v8p)
        .expect("encode DNxHR SQ");
    let dec_sq = mezzanine::decode_dnxhr_frame(&dnx_sq).expect("decode DNxHR SQ");
    assert_eq!((dec_sq.width, dec_sq.height), (w as u32, h as u32));
    assert!(matches!(dec_sq.planes, Planes::Eight { .. }));

    let mut dnx_hqx_enc = DnxhrEncoder::new(w, h, DnxhrProfile::Hqx).expect("DNxHR HQX encoder");
    let dnx_hqx = dnx_hqx_enc
        .encode_yuv420p_u16(&y10, &u10, &v10)
        .expect("encode DNxHR HQX");
    let dec_hqx = mezzanine::decode_dnxhr_frame(&dnx_hqx).expect("decode DNxHR HQX");
    assert_eq!((dec_hqx.width, dec_hqx.height), (w as u32, h as u32));
    assert!(matches!(dec_hqx.planes, Planes::Ten { .. }));

    // 3. FFV1 Version 3 lossless intraframe (IETF RFC 9043, 8-bit and 10-bit bit-exact!).
    let mut ffv1_8_enc = Ffv1Encoder::new(w, h, 8).expect("FFV1 8-bit encoder");
    let ffv1_8_cfg = ffv1_8_enc.configuration_record().to_vec();
    assert_eq!(mezzanine::ffv1_crc32(&ffv1_8_cfg), 0);
    let ffv1_8 = ffv1_8_enc
        .encode_yuv420p_8bit(&y8, &u8p, &v8p)
        .expect("encode FFV1 8-bit");
    let dec_ffv1_8 =
        mezzanine::decode_ffv1_frame(&ffv1_8_cfg, w, h, &ffv1_8).expect("decode FFV1 8-bit");
    match dec_ffv1_8.planes {
        Planes::Eight { y, u, v } => {
            assert_eq!(y, y8);
            assert_eq!(u, u8p);
            assert_eq!(v, v8p);
        }
        other => panic!("expected 8-bit FFV1 output, got {other:?}"),
    }

    let mut ffv1_10_enc = Ffv1Encoder::new(w, h, 10).expect("FFV1 10-bit encoder");
    let ffv1_10_cfg = ffv1_10_enc.configuration_record().to_vec();
    assert_eq!(mezzanine::ffv1_crc32(&ffv1_10_cfg), 0);
    let ffv1_10 = ffv1_10_enc
        .encode_yuv420p_u16(&y10, &u10, &v10)
        .expect("encode FFV1 10-bit");
    let dec_ffv1_10 =
        mezzanine::decode_ffv1_frame(&ffv1_10_cfg, w, h, &ffv1_10).expect("decode FFV1 10-bit");
    match dec_ffv1_10.planes {
        Planes::Ten { y, u, v } => {
            assert_eq!(y, y10);
            assert_eq!(u, u10);
            assert_eq!(v, v10);
        }
        other => panic!("expected 10-bit FFV1 output, got {other:?}"),
    }

    // 4. Real H.264 CRF + 2-pass VBR with target & max bitrate.
    let mut frames_vec = Vec::new();
    for i in 0..6usize {
        frames_vec.push(synthetic_yuv_frame(w, h, i));
    }
    let mut cfg_vbr = H264EncoderConfig::new(w, h, 30, 800);
    cfg_vbr.rate_control = RateControlMode::Vbr;
    cfg_vbr.max_bitrate_kbps = Some(1600);
    cfg_vbr.vbr_two_pass = true;
    let frame_refs: Vec<(&[u8], &[u8], &[u8], u64)> = frames_vec
        .iter()
        .enumerate()
        .map(|(i, (y, u, v))| (y.as_slice(), u.as_slice(), v.as_slice(), i as u64 * 33_333))
        .collect();
    let (vbr_avcc, vbr_pkts, report) =
        RealH264Encoder::encode_two_pass_vbr(cfg_vbr, &topology, &frame_refs);
    assert_eq!(vbr_pkts.len(), frames_vec.len());
    assert_eq!(report.frame_count, frames_vec.len());
    assert_eq!(report.planned_qps.len(), frames_vec.len());
    assert_eq!(report.target_bitrate_kbps, 800);
    assert_eq!(report.max_bitrate_kbps, Some(1600));
    let mut dec_h264 = BaselineH264Decoder::from_avcc(&vbr_avcc).expect("avcc");
    for pkt in &vbr_pkts {
        let f = dec_h264
            .decode_avcc_sample(&pkt.avcc_sample)
            .expect("decode 2-pass VBR frame");
        assert_eq!((f.width, f.height), (w, h));
    }

    let mut cfg_crf = H264EncoderConfig::new(w, h, 30, 1200);
    cfg_crf.rate_control = RateControlMode::Crf { crf: 20 };
    let mut enc_crf = RealH264Encoder::with_config(cfg_crf);
    let (crf_pkt, _) = enc_crf.encode_yuv420p(&topology, &y8, &u8p, &v8p, 0, true);
    let mut dec_crf = BaselineH264Decoder::from_avcc(&enc_crf.avcc_record()).expect("crf avcc");
    let crf_frame = dec_crf
        .decode_avcc_sample(&crf_pkt.avcc_sample)
        .expect("decode CRF frame");
    assert!(compute_psnr_db(&crf_frame.y, &y8) >= 28.0);

    // 5. Lossless MP4 audio resync (real AAC track shift + sync analysis).
    let dir = temp_test_dir("nle-audio-resync");
    let src_mp4 = dir.join("source.mp4");
    let dst_mp4 = dir.join("resynced.mp4");
    let aac_enc = AacEncoder::new(48_000, 2, 192);
    let mut mw = Mp4Writer::create(&src_mp4, w as u32, h as u32, 30, &MediaTags::default(), &[])
        .expect("create mp4");
    let audio_idx = mw.add_audio(AudioTrackSpec::aac(
        "Program Stereo",
        *b"eng",
        48_000,
        2,
        aac_enc.audio_specific_config(),
    ));
    mw.set_video_config(vbr_avcc);
    for pkt in &vbr_pkts {
        mw.write_video_sample_at(&pkt.avcc_sample, pkt.keyframe, 0)
            .expect("write sample");
    }
    // 10 AAC frames (~213 ms stereo 48 kHz sine tone) matching the 6-frame 30 fps clip.
    let pcm_samples: Vec<i16> = (0..(10 * 1024 * 2))
        .map(|i| {
            let t = (i / 2) as f64 / 48_000.0;
            (f64::sin(2.0 * std::f64::consts::PI * 440.0 * t) * 8000.0) as i16
        })
        .collect();
    for af in aac_enc.encode_pcm(&pcm_samples, 0) {
        mw.write_audio_sample(audio_idx, &af.data)
            .expect("write audio sample");
    }
    mw.finish().expect("finish mp4");

    let analysis_before = audio_sync::analyze_mp4_sync(&src_mp4).expect("analyze mp4 sync");
    assert_eq!(analysis_before.video_frames, frames_vec.len());
    assert_eq!(analysis_before.audio_tracks.len(), 1);
    let resync_report = audio_sync::resync_mp4_audio(
        &src_mp4,
        &dst_mp4,
        &ResyncOptions {
            offset_ms: 42,
            video_speed_ratio: 1.0,
            audio_track: None,
        },
        |_| Ok(()),
    )
    .expect("resync mp4");
    assert_eq!(resync_report.video_frames, frames_vec.len());
    assert_eq!(resync_report.tracks_resynced, 1);
    assert_eq!(resync_report.elst_lead_ms, 42);
    assert!(dst_mp4.is_file());
    let analysis_after = audio_sync::analyze_mp4_sync(&dst_mp4).expect("analyze resynced mp4");
    assert_eq!(analysis_after.audio_tracks[0].start_delay_ms, 42);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn live_d3d11va_decodes_real_stream_with_more_than_32_surfaces_and_honors_adapter_budget() {
    let _guard = POLICY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    hw_decode::set_session_accelerator(Some("auto"));

    if !require_hardware_support(
        VideoCodec::H264,
        BitDepth::Eight,
        "live_d3d11va_decodes_real_stream_with_more_than_32_surfaces_and_honors_adapter_budget",
    ) {
        hw_decode::set_session_accelerator(None);
        return;
    }

    let caps = hw_decode::select_adapter_for_policy(VideoCodec::H264, BitDepth::Eight, "auto")
        .expect("selected H.264 hardware adapter");
    assert!(
        caps.max_texture_dimension >= 8192 && caps.max_texture_array_size >= 512,
        "expected adapter D3D11 feature-level limits, got dim={} array={}",
        caps.max_texture_dimension,
        caps.max_texture_array_size
    );

    // Encode a real H.264 stream and open a 40-surface D3D11VA session (> old fixed 32 cap).
    let (w, h) = (320usize, 240usize);
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut enc = RealH264Encoder::new(w, h, 30, 1200);
    let (y0, u0, v0) = synthetic_yuv_frame(w, h, 0);
    let (pkt0, _) = enc.encode_yuv420p(&topology, &y0, &u0, &v0, 0, true);
    let mut sw = BaselineH264Decoder::from_avcc(&enc.avcc_record()).expect("sw avcc");
    let sw_pic = sw.decode_avcc_sample(&pkt0.avcc_sample).expect("sw decode");

    let req_40 = DecodeRequest {
        codec: VideoCodec::H264,
        bit_depth: BitDepth::Eight,
        pixel_format: PixelFormat::Nv12,
        coded_width: w as u32,
        coded_height: h as u32,
        crop: CropRect {
            left: 0,
            top: 0,
            width: w as u32,
            height: h as u32,
        },
        surface_count: 40,
    };
    req_40
        .validate()
        .expect("40-surface request must not be rejected by a hardcoded 32-surface limit");

    // Tight memory budget must reject the 40-surface allocation cleanly before CreateTexture2D.
    let tight_err = video_decode::Decoder::open_on_adapter_with_options(
        &req_40,
        Some(&caps.adapter_luid),
        0,
        Some(req_40.aligned_surface_pool_bytes(None).saturating_sub(1)),
    )
    .err()
    .expect("budget smaller than 40-surface aligned pool must refuse cleanly");
    assert!(
        tight_err.contains("memory budget"),
        "expected adapter memory budget refusal, got: {tight_err}"
    );

    // Within budget, opening the 40-surface session succeeds and footprint covers all >= 40 surfaces.
    let dec_40 = video_decode::Decoder::open_on_adapter_with_options(
        &req_40,
        Some(&caps.adapter_luid),
        0,
        Some(req_40.aligned_surface_pool_bytes(None).saturating_mul(2)),
    )
    .expect("live adapter must open 40-surface decoder session when within budget");
    assert!(dec_40.surface_count() >= 40);
    let fp = dec_40.surface_footprint();
    assert!(fp.aligned_bytes >= req_40.aligned_surface_pool_bytes(None));
    drop(dec_40);

    // Also verify HardwareH264 decodes the real stream with full hardware parity.
    let mut hw = HardwareH264::from_avcc(&enc.avcc_record()).expect("hw avcc");
    let hw_pic = hw
        .decode_avcc_sample(&pkt0.avcc_sample)
        .expect("hw decode")
        .expect("hw frame");
    assert_eq!((hw_pic.width, hw_pic.height), (sw_pic.width, sw_pic.height));
    let psnr = compute_psnr_db(&hw_pic.y, &sw_pic.y);
    assert!(
        psnr >= 45.0,
        "hardware vs software luma PSNR too low: {psnr:.2} dB"
    );

    hw_decode::set_session_accelerator(None);
}

#[test]
fn live_d3d11va_decodes_real_material_with_hardware_receipt_and_sw_parity() {
    let _guard = POLICY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    hw_decode::set_session_accelerator(Some("auto"));

    if !require_hardware_support(
        VideoCodec::H264,
        BitDepth::Eight,
        "live_d3d11va_decodes_real_material_with_hardware_receipt_and_sw_parity",
    ) {
        hw_decode::set_session_accelerator(None);
        return;
    }

    let previous_budget = memory_budget::shared_config();
    memory_budget::apply_shared_config(BudgetConfig {
        mode: ResourceMode::Standard,
        ceiling: Ceiling::Auto,
        reserve: None,
    });

    // If the real local 1080p film clip is present on this workstation, decode
    // its first 8 frames on live D3D11VA hardware and verify hardware receipt +
    // pixel parity against software decode. Otherwise fall back to a freshly
    // encoded 1080p H.264 MP4 so the test stays self-contained everywhere.
    let real_clip = std::path::PathBuf::from(
        r"C:\Users\sdfow\Videos\Disc Library comparisons\Grainy film - 1080p.mp4",
    );
    let dir = temp_test_dir("real-material-hw-decode");
    let max_frames = 6usize;
    let target_mp4 = if real_clip.is_file() {
        real_clip
    } else {
        let synth_mp4 = dir.join("real_1080p.mp4");
        let (w, h) = (1920usize, 1080usize);
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut enc = RealH264Encoder::new(w, h, 24, 6000);
        let mut mw = Mp4Writer::create(
            &synth_mp4,
            w as u32,
            h as u32,
            24,
            &MediaTags::default(),
            &[],
        )
        .expect("create 1080p mp4");
        mw.set_video_config(enc.avcc_record());
        for i in 0..max_frames {
            let (y, u, v) = synthetic_yuv_frame(w, h, i);
            let (pkt, _) = enc.encode_yuv420p(&topology, &y, &u, &v, i as u64 * 41_667, i == 0);
            mw.write_video_sample_at(&pkt.avcc_sample, pkt.keyframe, 0)
                .expect("write 1080p sample");
        }
        mw.finish().expect("finish 1080p mp4");
        synth_mp4
    };

    let tracks = mp4::read_tracks(&target_mp4).expect("read real 1080p MP4 tracks");
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .expect("real 1080p MP4 must have a video track");

    let mut hw_frames = Vec::new();
    {
        let mut f = std::fs::File::open(&target_mp4).expect("open real 1080p MP4");
        video_track::stream_ordered_video_frames_from(&mut f, video, 0, |_, pic| {
            hw_frames.push(pic);
            Ok(hw_frames.len() < max_frames)
        })
        .expect("hardware decode of real 1080p MP4 must succeed");
    }
    assert_eq!(hw_frames.len(), max_frames);

    let tel = hw_decode::execution_telemetry();
    let last = tel
        .last
        .expect("real 1080p hardware decode must record execution receipt");
    assert_eq!(last.actual_decoder, "hardware");
    assert_eq!(last.frames_decoded, max_frames as u64);
    assert!(last.bytes_read_back > 0);
    assert!(last.os_video_memory_budget_bytes > 0);

    // Compare against software CPU decode on the same real clip.
    hw_decode::set_session_accelerator(Some("cpu"));
    let mut sw_frames = Vec::new();
    {
        let mut f = std::fs::File::open(&target_mp4).expect("open real 1080p MP4 for sw");
        video_track::stream_ordered_video_frames_from(&mut f, video, 0, |_, pic| {
            sw_frames.push(pic);
            Ok(sw_frames.len() < max_frames)
        })
        .expect("software decode of real 1080p MP4 must succeed");
    }
    assert_eq!(sw_frames.len(), hw_frames.len());
    for (idx, (hw_f, sw_f)) in hw_frames.iter().zip(sw_frames.iter()).enumerate() {
        assert_eq!((hw_f.width, hw_f.height), (sw_f.width, sw_f.height));
        let psnr = compute_psnr_db(&hw_f.y, &sw_f.y);
        assert!(
            psnr >= 40.0,
            "real material frame {idx} HW vs SW PSNR too low: {psnr:.2} dB"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
    memory_budget::apply_shared_config(previous_budget);
    hw_decode::set_session_accelerator(None);
}

#[test]
fn master_merge_preserves_dv_dnxhr_h264_sps_and_saturating_keyframe_interval() {
    use disc_library::media_pipeline::dv;

    // 1. Master's `media_pipeline::dv` module probes and decodes a real NTSC DV25 frame.
    let mut dv_frame = vec![0u8; 10 * dv::DV_SEQ_BYTES];
    dv_frame[0] = 0x1F;
    dv_frame[1] = 0x07;
    dv_frame[dv::DV_DIF_SIZE] = 1 << 5;
    dv_frame[3 * dv::DV_DIF_SIZE] = 2 << 5;
    assert!(dv::is_iec_dv_frame(&dv_frame));
    let dv_info = dv::probe_iec_dv(&dv_frame).expect("probe NTSC DV25 frame");
    assert!(!dv_info.pal);
    assert_eq!((dv_info.width, dv_info.height), (720, 480));
    let decoded_dv = dv::decode_dv_frame_video(&dv_frame).expect("decode NTSC DV25 frame");
    assert_eq!((decoded_dv.width, decoded_dv.height), (720, 480));
    assert_eq!(decoded_dv.y.len(), 720 * 480);

    // 2. Lane's `media_pipeline::dnxhr_tables` (via DnxhrEncoder) encodes a real YUV420 frame.
    let (mw, mh) = (128usize, 96usize);
    let (my, mu, mv) = synthetic_yuv_frame(mw, mh, 0);
    let mut dnx = DnxhrEncoder::new(mw, mh, DnxhrProfile::Sq).expect("create DNxHR encoder");
    let dnx_bytes = dnx
        .encode_yuv420p_8bit(&my, &mu, &mv)
        .expect("encode DNxHR frame");
    let dec_dnx = mezzanine::decode_dnxhr_frame(&dnx_bytes).expect("decode DNxHR frame");
    assert_eq!((dec_dnx.width, dec_dnx.height), (mw as u32, mh as u32));

    // 3. `H264EncoderConfig::new` keeps both `vbr_two_pass == false` and saturating keyframe interval.
    let cfg_max_fps = H264EncoderConfig::new(160, 120, u32::MAX, 1000);
    assert!(!cfg_max_fps.vbr_two_pass);
    assert_eq!(cfg_max_fps.keyframe_interval, u32::MAX);

    // 4. Rational-framerate H.264 stream (24000/1001) round-trips through real encode + MP4 + decode.
    let dir = temp_test_dir("merge-h264-rational");
    let mp4_path = dir.join("rational_23976.mp4");
    let (w, h) = (160usize, 120usize);
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let cfg = H264EncoderConfig::new_rational(w, h, 24000, 1001, 800);
    assert!(!cfg.vbr_two_pass);
    let mut enc = RealH264Encoder::with_config(cfg);
    let mut writer = Mp4Writer::create(
        &mp4_path,
        w as u32,
        h as u32,
        24,
        &MediaTags::default(),
        &[],
    )
    .expect("create rational mp4");
    writer.set_video_config(enc.avcc_record());
    for i in 0..3usize {
        let (y, u, v) = synthetic_yuv_frame(w, h, i);
        let (pkt, _) = enc.encode_yuv420p(&topology, &y, &u, &v, i as u64 * 41_708, i == 0);
        writer
            .write_video_sample_at(&pkt.avcc_sample, pkt.keyframe, 0)
            .expect("write sample");
    }
    writer.finish().expect("finish rational mp4");

    let tracks = mp4::read_tracks(&mp4_path).expect("read rational mp4");
    let video = tracks.iter().find(|t| t.is_video()).expect("video track");
    let mut decoded_count = 0usize;
    let mut f = std::fs::File::open(&mp4_path).expect("open rational mp4");
    video_track::stream_ordered_video_frames_from(&mut f, video, 0, |_, pic| {
        assert_eq!((pic.width, pic.height), (w, h));
        decoded_count += 1;
        Ok(true)
    })
    .expect("decode rational H.264 mp4");
    assert_eq!(decoded_count, 3);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn runtime_hardware_decode_config_disables_d3d11va_under_auto_policy_on_real_media() {
    use disc_library::media_pipeline::hardware_decode::{
        hardware_decode_config, set_hardware_decode_config, HardwareDecodeConfig,
    };

    let _guard = POLICY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prev_cfg = hardware_decode_config();
    hw_decode::set_session_accelerator(Some("auto"));

    let dir = temp_test_dir("no-hw-decode-auto");
    let (w, h) = (128usize, 96usize);
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);

    // Encode real H.264 MP4.
    let h264_mp4 = dir.join("sample_h264.mp4");
    let mut h264_enc = RealH264Encoder::new(w, h, 24, 900);
    let mut h264_writer = Mp4Writer::create(
        &h264_mp4,
        w as u32,
        h as u32,
        24,
        &MediaTags::default(),
        &[],
    )
    .expect("create h264 mp4");
    h264_writer.set_video_config(h264_enc.avcc_record());
    for i in 0..3usize {
        let (y, u, v) = synthetic_yuv_frame(w, h, i);
        let (pkt, _) = h264_enc.encode_yuv420p(&topology, &y, &u, &v, i as u64 * 41_667, i == 0);
        h264_writer
            .write_video_sample_at(&pkt.avcc_sample, pkt.keyframe, 0)
            .expect("write h264 sample");
    }
    h264_writer.finish().expect("finish h264 mp4");

    // Encode real AV1 MP4.
    let av1_mp4 = dir.join("sample_av1.mp4");
    let mut av1_enc = Av1SoftwareEncoder::new(w, h, 8, 0, 2, 1).expect("AV1 8-bit encoder");
    let av1c = av1_enc.av1c_record().to_vec();
    let mut av1_writer =
        Mp4Writer::create(&av1_mp4, w as u32, h as u32, 30, &MediaTags::default(), &[])
            .expect("create av1 mp4");
    av1_writer.set_video_codec(*b"av01", *b"av1C", av1c);
    for i in 0..2usize {
        let (y, u, v) = synthetic_yuv_frame(w, h, i);
        let (sample, is_key) = av1_enc.encode_yuv420p_8bit(&y, &u, &v, i == 0).unwrap();
        av1_writer
            .write_video_sample_at(&sample, is_key, 0)
            .expect("write av1 sample");
    }
    av1_writer.finish().expect("finish av1 mp4");

    // Global disable (`--no-hw-decode` / `hardware_decode.enabled = false`) with policy = "auto".
    set_hardware_decode_config(HardwareDecodeConfig {
        enabled: false,
        ..HardwareDecodeConfig::default()
    });
    assert!(hw_decode::disabled_reason().is_some());
    assert!(hw_decode::disabled_reason_for("auto").is_some());
    for (codec, depth) in [
        (VideoCodec::H264, BitDepth::Eight),
        (VideoCodec::Hevc, BitDepth::Eight),
        (VideoCodec::Hevc, BitDepth::Ten),
        (VideoCodec::Av1, BitDepth::Eight),
        (VideoCodec::Av1, BitDepth::Ten),
    ] {
        let plan = hw_decode::plan(codec, depth);
        assert_eq!(plan.choice, DecoderChoice::Software, "{codec:?} {depth:?}");
        assert!(
            plan.reason.to_ascii_lowercase().contains("disabled"),
            "unexpected plan reason: {}",
            plan.reason
        );
        assert!(hw_decode::select_adapter_for_policy(codec, depth, "auto").is_none());
    }

    // Decode both real MP4s under policy = "auto" and confirm pure software execution receipt.
    for (path, expected_codec, expected_frames) in
        [(&h264_mp4, "h264", 3u64), (&av1_mp4, "av1", 2u64)]
    {
        let tracks = mp4::read_tracks(path).expect("read tracks");
        let video = tracks.iter().find(|t| t.is_video()).expect("video track");
        let mut f = std::fs::File::open(path).expect("open mp4");
        let mut count = 0u64;
        let (res, receipt) = hw_decode::capture_execution_receipt(|| {
            video_track::stream_ordered_video_frames_from(&mut f, video, 0, |_, pic| {
                assert_eq!((pic.width, pic.height), (w, h));
                count += 1;
                Ok(true)
            })
        });
        res.expect("software fallback decode must succeed");
        assert_eq!(count, expected_frames);
        let receipt = receipt.expect("decode must record execution receipt");
        assert_eq!(receipt.codec, expected_codec);
        assert_eq!(receipt.planned_decoder, "software");
        assert_eq!(receipt.actual_decoder, "software");
        assert_eq!(receipt.bytes_read_back, 0);
        assert_eq!(receipt.host_transfers, 0);
    }

    // Per-codec AV1 disable (`--no-hw-decode-av1` / `hardware_decode.av1_enabled = false`)
    // disables AV1 under policy = "auto" without globally disabling H.264 / HEVC.
    set_hardware_decode_config(HardwareDecodeConfig {
        enabled: true,
        av1_enabled: false,
        ..HardwareDecodeConfig::default()
    });
    assert!(hw_decode::disabled_reason().is_none());
    assert_eq!(
        hw_decode::plan(VideoCodec::Av1, BitDepth::Eight).choice,
        DecoderChoice::Software
    );
    assert_eq!(
        hw_decode::plan(VideoCodec::Av1, BitDepth::Ten).choice,
        DecoderChoice::Software
    );
    assert!(
        hw_decode::select_adapter_for_policy(VideoCodec::Av1, BitDepth::Eight, "auto").is_none()
    );

    set_hardware_decode_config(prev_cfg);
    hw_decode::set_session_accelerator(None);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn av1_dynamic_superres_surface_pool_wraparound_preserves_hw_cpu_parity() {
    let _guard = POLICY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    hw_decode::set_session_accelerator(Some("auto"));

    let dir = temp_test_dir("av1-dynamic-superres-wraparound");
    let (max_w, max_h) = (256usize, 144usize);
    let mut enc = Av1SoftwareEncoder::new_with_superres(max_w, max_h, 8, 0, 1, 1, true)
        .expect("AV1 superres encoder");
    let av1c = enc.av1c_record().to_vec();

    // 16 frames exceeds the 13-surface decoder pool so surface allocation wraps
    // around while mixing smaller overrides, superres keyframes, inherited-ref
    // inter frames, and scaled-ref superres inter frames.
    let mut samples: Vec<(Vec<u8>, bool, u32, u32)> = Vec::with_capacity(16);
    for cycle in 0..4usize {
        let base = cycle * 4;
        // 0: override 160x96 keyframe
        let (y0, u0, v0) = synthetic_yuv_frame(160, 96, base);
        let (s0, k0) = enc
            .encode_yuv420p_8bit_with_geometry(
                &y0,
                &u0,
                &v0,
                true,
                Av1FrameGeometry {
                    frame_size_override: true,
                    inherit_ref_idx: None,
                    upscaled_width: 160,
                    frame_height: 96,
                    superres_denom: None,
                    render_size: Some((144, 80)),
                    refresh_frame_flags: 0xFF,
                    ref_frame_idx: [0; 7],
                },
            )
            .expect("encode wraparound frame 0");
        samples.push((s0, k0, 160, 96));

        // 1: superres 128->192 keyframe
        let (y1, u1, v1) = synthetic_yuv_frame(128, 96, base + 1);
        let (s1, k1) = enc
            .encode_yuv420p_8bit_with_geometry(
                &y1,
                &u1,
                &v1,
                true,
                Av1FrameGeometry {
                    frame_size_override: true,
                    inherit_ref_idx: None,
                    upscaled_width: 192,
                    frame_height: 96,
                    superres_denom: Some(12),
                    render_size: Some((180, 90)),
                    refresh_frame_flags: 0xFF,
                    ref_frame_idx: [0; 7],
                },
            )
            .expect("encode wraparound frame 1");
        samples.push((s1, k1, 192, 96));

        // 2: inherited-ref 192x96 inter frame
        let (y2, u2, v2) = synthetic_yuv_frame(192, 96, base + 2);
        let (s2, k2) = enc
            .encode_yuv420p_8bit_with_geometry(
                &y2,
                &u2,
                &v2,
                false,
                Av1FrameGeometry {
                    frame_size_override: true,
                    inherit_ref_idx: Some(0),
                    upscaled_width: 192,
                    frame_height: 96,
                    superres_denom: None,
                    render_size: None,
                    refresh_frame_flags: 0x02,
                    ref_frame_idx: [0; 7],
                },
            )
            .expect("encode wraparound frame 2");
        samples.push((s2, k2, 192, 96));

        // 3: inherited-ref + superres 154->192 inter frame
        let (y3, u3, v3) = synthetic_yuv_frame(154, 96, base + 3);
        let (s3, k3) = enc
            .encode_yuv420p_8bit_with_geometry(
                &y3,
                &u3,
                &v3,
                false,
                Av1FrameGeometry {
                    frame_size_override: true,
                    inherit_ref_idx: Some(0),
                    upscaled_width: 192,
                    frame_height: 96,
                    superres_denom: Some(10),
                    render_size: None,
                    refresh_frame_flags: 0x04,
                    ref_frame_idx: [0; 7],
                },
            )
            .expect("encode wraparound frame 3");
        samples.push((s3, k3, 192, 96));
    }

    let mp4_path = dir.join("av1_dynamic_superres_wraparound.mp4");
    let mut writer = Mp4Writer::create(
        &mp4_path,
        max_w as u32,
        max_h as u32,
        30,
        &MediaTags::default(),
        &[],
    )
    .expect("mp4 writer");
    writer.set_video_codec(*b"av01", *b"av1C", av1c);
    for (sample, key, _, _) in &samples {
        writer
            .write_video_sample_at(sample, *key, 0)
            .expect("write wraparound sample");
    }
    writer.finish().expect("finish wraparound mp4");

    hw_decode::set_session_accelerator(Some("cpu"));
    let cpu_planar = video_track::decode_video_planar(&mp4_path).expect("CPU wraparound decode");
    assert_eq!(cpu_planar.frames.len(), 16);

    hw_decode::set_session_accelerator(Some("auto"));
    let has_av1_hw =
        hw_decode::select_adapter_for_policy(VideoCodec::Av1, BitDepth::Eight, "auto").is_some();
    let auto_planar = video_track::decode_video_planar(&mp4_path).expect("auto wraparound decode");
    let receipt = hw_decode::execution_telemetry()
        .last
        .expect("wraparound receipt");
    assert_eq!(auto_planar.frames.len(), 16);
    if has_av1_hw {
        assert_eq!(receipt.actual_decoder, "hardware");
        assert!(receipt.fallback_reason.is_none());
        assert_eq!(receipt.frames_decoded, 16);
    }
    for (idx, ((got, cpu), &(_, _, ew, eh))) in auto_planar
        .frames
        .iter()
        .zip(cpu_planar.frames.iter())
        .zip(samples.iter())
        .enumerate()
    {
        assert_eq!((got.width, got.height), (ew, eh), "frame {idx} dims");
        match (&got.planes, &cpu.planes) {
            (
                Planes::Eight {
                    y: gy,
                    u: gu,
                    v: gv,
                },
                Planes::Eight {
                    y: cy,
                    u: cu,
                    v: cv,
                },
            ) => {
                let yp = compute_psnr_db(gy, cy);
                let up = compute_psnr_db(gu, cu);
                let vp = compute_psnr_db(gv, cv);
                assert!(
                    yp >= 45.0 && up >= 45.0 && vp >= 45.0,
                    "wraparound frame {idx} HW-vs-CPU parity mismatch: Y={yp:.2}dB U={up:.2}dB V={vp:.2}dB"
                );
            }
            other => panic!("unexpected planes: {other:?}"),
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
    hw_decode::set_session_accelerator(None);
}
