//! Hardware HEVC (ITU-T H.265) 8-bit Main and 10-bit Main 10 video decoder.
//!
//! Parses VPS/SPS/PPS/slice headers using the product's own HEVC syntax parser,
//! computes ITU-T H.265 picture order counts and short/long-term reference
//! picture sets, packs exact `DXVA_PicParams_HEVC` (232 bytes),
//! `DXVA_Qmatrix_HEVC` (1000 bytes in diagonal scan order), and
//! `DXVA_Slice_HEVC_Short` (10 bytes) buffers, reserves live OS video-memory
//! budgets via R16, and drives the operating system's hardware video decoder.

use disc_os_ffi::video_decode::{
    self, BitDepth, BufferKind, CropRect, DecodeRequest, DecoderBuffer, PixelFormat, PlanarFrame,
    SurfaceFootprint, VideoCodec,
};

use crate::hevc_av1::{
    parse_hvcc, parse_nal_header, remove_emulation_prevention, PICTURE_PARAMETER_SET,
    SEQUENCE_PARAMETER_SET, VIDEO_PARAMETER_SET,
};
use crate::hevc_root::hevc::syntax::{
    parse_pps, parse_slice_header, parse_sps_any_depth, HevcPps, HevcSps, ScalingListData,
    SliceHeader, SLICE_I,
};
use crate::media_pipeline::h264::DecodedYuvFrame;

use super::{
    active_accelerator_policy, plan_for_policy, reserve_surface_budget, select_adapter_for_policy,
    to_yuv_frame, update_surface_budget, BudgetReservation, DecoderChoice, Writer,
};

/// Diagonal up-right 4x4 scan x/y coordinates (ITU-T H.265 Table 6-1).
const DIAG_SCAN_4X4_X: [usize; 16] = [0, 0, 1, 0, 1, 2, 0, 1, 2, 3, 1, 2, 3, 2, 3, 3];
const DIAG_SCAN_4X4_Y: [usize; 16] = [0, 1, 0, 2, 1, 0, 3, 2, 1, 0, 3, 2, 1, 3, 2, 3];

/// Diagonal up-right 8x8 scan x/y coordinates (ITU-T H.265 Table 6-1).
const DIAG_SCAN_8X8_X: [usize; 64] = [
    0, 0, 1, 0, 1, 2, 0, 1, 2, 3, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3,
    4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 7, 2, 3, 4, 5, 6, 7, 3, 4, 5, 6, 7, 4, 5, 6, 7, 5, 6, 7, 6, 7, 7,
];
const DIAG_SCAN_8X8_Y: [usize; 64] = [
    0, 1, 0, 2, 1, 0, 3, 2, 1, 0, 4, 3, 2, 1, 0, 5, 4, 3, 2, 1, 0, 6, 5, 4, 3, 2, 1, 0, 7, 6, 5, 4,
    3, 2, 1, 0, 7, 6, 5, 4, 3, 2, 1, 7, 6, 5, 4, 3, 2, 7, 6, 5, 4, 3, 7, 6, 5, 4, 7, 6, 5, 7, 6, 7,
];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct HevcReference {
    poc: i32,
    surface: u8,
    is_long_term: bool,
}

#[derive(Clone, Copy, Debug, Default)]
struct HevcPocState {
    prev_tid0_poc_lsb: u32,
    prev_tid0_poc_msb: i32,
}

/// Hardware decoder for HEVC (H.265) 8-bit Main and 10-bit Main 10 streams.
pub struct HardwareHevc {
    decoder: Option<video_decode::Decoder>,
    budget: Option<BudgetReservation>,
    surfaces: u32,
    next_surface_hint: u32,
    nal_length_size: usize,
    sps_list: Vec<Option<HevcSps>>,
    pps_list: Vec<Option<HevcPps>>,
    dpb: Vec<HevcReference>,
    poc_state: HevcPocState,
    feedback_number: u32,
    width: usize,
    height: usize,
    bit_depth: BitDepth,
    frames_decoded: u64,
    bytes_read_back: u64,
    host_transfers: u64,
}

impl HardwareHevc {
    /// Start a hardware decoder for an HEVC stream.
    pub fn new() -> Self {
        Self {
            decoder: None,
            budget: None,
            surfaces: 0,
            next_surface_hint: 0,
            nal_length_size: 4,
            sps_list: vec![None; 16],
            pps_list: vec![None; 64],
            dpb: Vec::new(),
            poc_state: HevcPocState::default(),
            feedback_number: 0,
            width: 0,
            height: 0,
            bit_depth: BitDepth::Eight,
            frames_decoded: 0,
            bytes_read_back: 0,
            host_transfers: 0,
        }
    }

    /// Start a hardware decoder and load parameter sets from an `hvcC` record.
    pub fn from_hvcc(hvcc: &[u8]) -> Result<Self, String> {
        let cfg = parse_hvcc(hvcc)?;
        let mut decoder = Self::new();
        decoder.nal_length_size = usize::from(cfg.nal_length_size.clamp(1, 4));
        for arr in &cfg.arrays {
            for nal in &arr.units {
                decoder.ingest_param_nal(nal)?;
            }
        }
        Ok(decoder)
    }

    /// Whether a hardware decoder session is currently open.
    pub fn is_open(&self) -> bool {
        self.decoder.is_some()
    }

    /// Visible width of decoded pictures.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Visible height of decoded pictures.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Active bit depth (8-bit Main or 10-bit Main 10).
    pub fn bit_depth(&self) -> BitDepth {
        self.bit_depth
    }

    /// Adapter name reported by the open hardware session.
    pub fn adapter(&self) -> &str {
        self.decoder.as_ref().map_or("", |dec| dec.adapter())
    }

    /// Adapter LUID reported by the open hardware session.
    pub fn adapter_luid(&self) -> &str {
        self.decoder.as_ref().map_or("", |dec| dec.adapter_luid())
    }

    /// Whether the open hardware session uses unified physical memory.
    pub fn unified_memory(&self) -> bool {
        self.decoder
            .as_ref()
            .is_some_and(|dec| dec.unified_memory())
    }

    /// Total frames successfully decoded by this session.
    pub fn frames_decoded(&self) -> u64 {
        self.frames_decoded
    }

    /// Total planar bytes read back by this session.
    pub fn bytes_read_back(&self) -> u64 {
        self.bytes_read_back
    }

    /// Total host staging readback transfers performed by this session.
    pub fn host_transfers(&self) -> u64 {
        self.host_transfers
    }

    /// Current surface footprint (nominal, driver-aligned, and OS-measured residency).
    pub fn surface_footprint(&self) -> SurfaceFootprint {
        self.decoder
            .as_ref()
            .map_or_else(SurfaceFootprint::default, |dec| dec.surface_footprint())
    }

    /// Surface pool bytes currently reserved in the R16 ledger.
    pub fn surface_pool_bytes(&self) -> u64 {
        self.budget.as_ref().map_or(0, |b| b.surface_pool_bytes)
    }

    /// Decode one length-prefixed `hvcC` access unit into an 8-bit `DecodedYuvFrame`.
    pub fn decode_hvcc_sample(&mut self, sample: &[u8]) -> Result<Option<DecodedYuvFrame>, String> {
        let Some(frame) = self.decode_hvcc_sample_planar(sample)? else {
            return Ok(None);
        };
        to_yuv_frame(&frame).map(Some)
    }

    /// Decode one length-prefixed `hvcC` access unit into full-precision 8-bit or
    /// 10-bit planar samples (`PlanarFrame`).
    pub fn decode_hvcc_sample_planar(
        &mut self,
        sample: &[u8],
    ) -> Result<Option<PlanarFrame>, String> {
        let nals = split_hevc_sample(sample, self.nal_length_size);
        if nals.is_empty() {
            return Err("HEVC access unit holds no NAL units".into());
        }
        self.decode_nals_planar(&nals)
    }

    /// Decode one Annex-B HEVC access unit into full-precision 8-bit or 10-bit
    /// planar samples (`PlanarFrame`).
    pub fn decode_annexb_access_unit_planar(
        &mut self,
        au: &[u8],
    ) -> Result<Option<PlanarFrame>, String> {
        let nals = split_annex_b_hevc_nals(au);
        if nals.is_empty() {
            return Err("HEVC Annex-B access unit holds no NAL units".into());
        }
        self.decode_nals_planar(&nals)
    }

    fn ingest_param_nal(&mut self, nal: &[u8]) -> Result<(), String> {
        if nal.len() < 2 {
            return Ok(());
        }
        let hdr = parse_nal_header(nal)?;
        match hdr.unit_type {
            VIDEO_PARAMETER_SET => Ok(()),
            SEQUENCE_PARAMETER_SET => {
                let rbsp = remove_emulation_prevention(&nal[2..]);
                let sps = parse_sps_any_depth(&rbsp)?;
                let id = sps.sps_id as usize;
                self.width = sps.width - sps.crop_left - sps.crop_right;
                self.height = sps.height - sps.crop_top - sps.crop_bottom;
                self.bit_depth = if sps.bit_depth_luma_minus8 >= 2 {
                    BitDepth::Ten
                } else {
                    BitDepth::Eight
                };
                if id < self.sps_list.len() {
                    self.sps_list[id] = Some(sps);
                }
                Ok(())
            }
            PICTURE_PARAMETER_SET => {
                let rbsp = remove_emulation_prevention(&nal[2..]);
                let pps = parse_pps(&rbsp, &self.sps_list)?;
                let id = pps.pps_id as usize;
                if id < self.pps_list.len() {
                    self.pps_list[id] = Some(pps);
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn decode_nals_planar(&mut self, nals: &[&[u8]]) -> Result<Option<PlanarFrame>, String> {
        let mut slice_nals: Vec<(&[u8], u8, u8)> = Vec::new();
        for &nal in nals {
            if nal.len() < 2 {
                continue;
            }
            let hdr = parse_nal_header(nal)?;
            match hdr.unit_type {
                VIDEO_PARAMETER_SET | SEQUENCE_PARAMETER_SET | PICTURE_PARAMETER_SET => {
                    self.ingest_param_nal(nal)?;
                }
                0..=23 => {
                    slice_nals.push((nal, hdr.unit_type, hdr.temporal_id));
                }
                _ => {}
            }
        }
        if slice_nals.is_empty() {
            return Ok(None);
        }

        // Parse every slice header upfront so IntraPicFlag and validation are
        // complete before touching session or DPB state.
        let mut parsed_slices: Vec<SliceHeader> = Vec::with_capacity(slice_nals.len());
        let mut prev_indep: Option<SliceHeader> = None;
        for (idx, &(nal, unit_type, temporal_id)) in slice_nals.iter().enumerate() {
            let rbsp = remove_emulation_prevention(&nal[2..]);
            let sh = parse_slice_header(
                &rbsp,
                unit_type,
                temporal_id,
                &self.sps_list,
                &self.pps_list,
                prev_indep.as_ref(),
            )?;
            if idx == 0 && !sh.first_slice_in_pic {
                return Err(
                    "HEVC access unit does not begin with first_slice_segment_in_pic".into(),
                );
            }
            if idx > 0 && sh.first_slice_in_pic {
                return Err("HEVC access unit contains more than one picture".into());
            }
            if !sh.dependent_slice {
                prev_indep = Some(sh.clone());
            }
            parsed_slices.push(sh);
        }

        let first_sh = parsed_slices[0].clone();
        let all_slices_intra = parsed_slices.iter().all(|s| s.slice_type == SLICE_I);
        let pps = self
            .pps_list
            .get(first_sh.pps_id as usize)
            .and_then(|p| p.as_ref())
            .ok_or("HEVC stream references missing PPS")?
            .clone();
        let sps = self
            .sps_list
            .get(pps.sps_id as usize)
            .and_then(|s| s.as_ref())
            .ok_or("HEVC PPS references missing SPS")?
            .clone();

        let mut bitstream = Vec::new();
        let mut slice_places: Vec<(u32, u32)> = Vec::with_capacity(slice_nals.len());
        for &(nal, _, _) in &slice_nals {
            let start = bitstream.len() as u32;
            bitstream.extend_from_slice(&[0, 0, 1]);
            bitstream.extend_from_slice(nal);
            slice_places.push((start, bitstream.len() as u32 - start));
        }

        // Pad compressed bitstream to 128-byte DXVA boundary.
        let padding = (128 - bitstream.len() % 128) % 128;
        if padding > 0 {
            bitstream.extend(std::iter::repeat(0u8).take(padding));
            if let Some(last) = slice_places.last_mut() {
                last.1 += padding as u32;
            }
        }

        let is_idr = first_sh.nal_unit_type == 19 || first_sh.nal_unit_type == 20;
        self.open_session_for(&sps, bitstream.len(), is_idr)?;

        let mut next_poc_state = self.poc_state;
        let poc = compute_hevc_poc(&mut next_poc_state, &first_sh, &sps);
        let active_dpb: &[HevcReference] = if is_idr { &[] } else { &self.dpb };
        let rps = build_hevc_rps(&first_sh, &sps, poc, active_dpb);
        let place = self.next_surface(&rps.retained)?;
        let next_feedback = self.feedback_number.wrapping_add(1).max(1);

        let parameters = hevc_picture_parameters(
            &first_sh,
            &sps,
            &pps,
            poc,
            place,
            &rps,
            all_slices_intra,
            next_feedback,
        );
        let qmatrix = if sps.scaling_list_enabled {
            let sl = if pps.scaling_list_present {
                &pps.scaling_list
            } else {
                &sps.scaling_list
            };
            Some(hevc_qmatrix_buffer(sl))
        } else {
            None
        };

        let mut slice_control = Vec::with_capacity(slice_places.len() * 10);
        for &(location, length) in &slice_places {
            slice_control.extend_from_slice(&hevc_slice_control_entry(location, length));
        }

        let Some(decoder) = self.decoder.as_mut() else {
            return Err("the HEVC hardware decoder is not open".into());
        };
        let mut buffers = Vec::with_capacity(4);
        buffers.push(DecoderBuffer::new(
            BufferKind::PictureParameters,
            &parameters,
        ));
        if let Some(ref qm) = qmatrix {
            buffers.push(DecoderBuffer::new(
                BufferKind::InverseQuantizationMatrix,
                qm,
            ));
        }
        buffers.push(DecoderBuffer::new(BufferKind::Bitstream, &bitstream));
        buffers.push(DecoderBuffer::new(BufferKind::SliceControl, &slice_control));

        let frame = decoder.decode(u32::from(place), &buffers)?;
        let footprint = decoder.surface_footprint();
        if let Some(ref mut reservation) = self.budget {
            if let Err(err) =
                update_surface_budget(reservation, footprint.effective_reserved_bytes())
            {
                self.release_session();
                return Err(err);
            }
        }

        // Commit state strictly after hardware decode succeeds.
        self.poc_state = next_poc_state;
        self.feedback_number = next_feedback;
        if self.surfaces > 0 {
            self.next_surface_hint = (u32::from(place) + 1) % self.surfaces;
        }
        let mut next_dpb = rps.retained;
        next_dpb.push(HevcReference {
            poc,
            surface: place,
            is_long_term: false,
        });
        let max_dpb = (usize::from(sps.sps_max_dec_pic_buffering_minus1) + 1).clamp(1, 15);
        while next_dpb.len() > max_dpb {
            next_dpb.remove(0);
        }
        self.dpb = next_dpb;
        self.width = frame.width as usize;
        self.height = frame.height as usize;
        self.frames_decoded = self.frames_decoded.saturating_add(1);
        self.bytes_read_back = self.bytes_read_back.saturating_add(frame.byte_len() as u64);
        self.host_transfers = self.host_transfers.saturating_add(1);
        Ok(Some(frame))
    }

    fn release_session(&mut self) {
        self.decoder = None;
        self.budget = None;
        self.dpb.clear();
        self.surfaces = 0;
        self.next_surface_hint = 0;
    }

    fn open_session_for(
        &mut self,
        sps: &HevcSps,
        min_bitstream_bytes: usize,
        allow_bitstream_reopen: bool,
    ) -> Result<(), String> {
        if sps.chroma_format_idc != 1 {
            return Err(format!(
                "HEVC hardware decoder requires 4:2:0 chroma (got chroma_format_idc={})",
                sps.chroma_format_idc
            ));
        }
        let bit_depth = match sps.bit_depth_luma_minus8 {
            0 => BitDepth::Eight,
            2 => BitDepth::Ten,
            other => {
                return Err(format!(
                    "HEVC hardware decoder supports 8-bit and 10-bit streams (got {}-bit)",
                    other + 8
                ))
            }
        };
        if sps.bit_depth_chroma_minus8 != sps.bit_depth_luma_minus8 {
            return Err("HEVC hardware decoder requires matching luma and chroma bit depth".into());
        }
        let pixel_format = match bit_depth {
            BitDepth::Eight => PixelFormat::Nv12,
            BitDepth::Ten => PixelFormat::P010,
        };

        let policy = active_accelerator_policy();
        let dec_plan = plan_for_policy(VideoCodec::Hevc, bit_depth, &policy);
        if dec_plan.choice != DecoderChoice::Hardware {
            return Err(dec_plan.reason);
        }

        let needed_surfaces = u32::from(sps.sps_max_dec_pic_buffering_minus1).clamp(1, 15) + 3;
        let coded_width = sps.width as u32;
        let coded_height = sps.height as u32;
        let crop = CropRect {
            left: sps.crop_left as u32,
            top: sps.crop_top as u32,
            width: (sps.width - sps.crop_left - sps.crop_right) as u32,
            height: (sps.height - sps.crop_top - sps.crop_bottom) as u32,
        };

        if let Some(existing) = &self.decoder {
            let req = existing.request();
            let (surf_w, surf_h) = existing.surface_dimensions();
            let surf_bs_cap = u64::from(surf_w)
                .saturating_mul(u64::from(surf_h))
                .saturating_mul(3)
                / 2;
            let bitstream_fits =
                !allow_bitstream_reopen || (min_bitstream_bytes as u64) <= surf_bs_cap;
            if req.bit_depth == bit_depth
                && req.coded_width == coded_width
                && req.coded_height == coded_height
                && req.crop == crop
                && self.surfaces >= needed_surfaces
                && bitstream_fits
            {
                return Ok(());
            }
            self.release_session();
        }

        let request = DecodeRequest {
            codec: VideoCodec::Hevc,
            bit_depth,
            pixel_format,
            coded_width,
            coded_height,
            crop,
            surface_count: needed_surfaces,
        };
        request.validate()?;

        let selected_caps = select_adapter_for_policy(VideoCodec::Hevc, bit_depth, &policy)
            .ok_or_else(|| {
                "no compatible hardware adapter supports this HEVC profile".to_owned()
            })?;
        let target_luid =
            (!selected_caps.adapter_luid.is_empty()).then_some(selected_caps.adapter_luid.as_str());
        let mut reservation = reserve_surface_budget(&request, &selected_caps)?;

        let decoder = video_decode::Decoder::open_on_adapter_with_options(
            &request,
            target_luid,
            min_bitstream_bytes,
            reservation.max_pool_bytes,
        )?;
        let actual_surfaces = decoder.surface_count();
        let footprint = decoder.surface_footprint();
        let effective_bytes = footprint.effective_reserved_bytes();
        if let Err(err) = update_surface_budget(&mut reservation, effective_bytes) {
            drop(decoder);
            drop(reservation);
            return Err(err);
        }

        self.surfaces = actual_surfaces;
        self.next_surface_hint = 0;
        self.bit_depth = bit_depth;
        self.decoder = Some(decoder);
        self.budget = Some(reservation);
        Ok(())
    }

    fn next_surface(&self, active_dpb: &[HevcReference]) -> Result<u8, String> {
        // DXVA_PicEntry_HEVC::Index7Bits uses 0..=126; 0x7F (127) marks invalid.
        let addressable = self.surfaces.min(127);
        if addressable == 0 {
            return Err("the HEVC hardware decoder has no allocated surfaces".into());
        }
        let start = self.next_surface_hint % addressable;
        for offset in 0..addressable {
            let candidate = ((start + offset) % addressable) as u8;
            if !active_dpb.iter().any(|pic| pic.surface == candidate) {
                return Ok(candidate);
            }
        }
        Err("all HEVC hardware decoder surfaces are currently held as active references".into())
    }
}

impl Default for HardwareHevc {
    fn default() -> Self {
        Self::new()
    }
}

struct ResolvedHevcRps {
    ref_pic_list: [u8; 15],
    poc_list: [i32; 15],
    st_curr_before: [u8; 8],
    st_curr_after: [u8; 8],
    lt_curr: [u8; 8],
    retained: Vec<HevcReference>,
}

fn compute_hevc_poc(state: &mut HevcPocState, sh: &SliceHeader, sps: &HevcSps) -> i32 {
    let is_idr = sh.nal_unit_type == 19 || sh.nal_unit_type == 20;
    if is_idr {
        state.prev_tid0_poc_lsb = 0;
        state.prev_tid0_poc_msb = 0;
        return 0;
    }
    let max_lsb = 1i32 << sps.log2_max_poc_lsb;
    let lsb = sh.poc_lsb as i32;
    let prev_lsb = state.prev_tid0_poc_lsb as i32;
    let msb = if lsb < prev_lsb && (prev_lsb - lsb) >= (max_lsb / 2) {
        state.prev_tid0_poc_msb + max_lsb
    } else if lsb > prev_lsb && (lsb - prev_lsb) > (max_lsb / 2) {
        state.prev_tid0_poc_msb - max_lsb
    } else {
        state.prev_tid0_poc_msb
    };
    let poc = msb + lsb;
    let is_rasl_radl_slnr = matches!(sh.nal_unit_type, 0 | 2 | 4 | 6 | 7 | 8 | 9 | 10 | 12 | 14);
    if sh.temporal_id == 0 && !is_rasl_radl_slnr {
        state.prev_tid0_poc_lsb = sh.poc_lsb;
        state.prev_tid0_poc_msb = msb;
    }
    poc
}

fn build_hevc_rps(
    sh: &SliceHeader,
    sps: &HevcSps,
    poc: i32,
    dpb: &[HevcReference],
) -> ResolvedHevcRps {
    let mut out = ResolvedHevcRps {
        ref_pic_list: [0xFF; 15],
        poc_list: [0; 15],
        st_curr_before: [0xFF; 8],
        st_curr_after: [0xFF; 8],
        lt_curr: [0xFF; 8],
        retained: Vec::new(),
    };
    if sh.nal_unit_type == 19 || sh.nal_unit_type == 20 {
        return out;
    }

    let mut add_ref = |target_ref: HevcReference| -> Option<u8> {
        if let Some(pos) = out
            .retained
            .iter()
            .position(|existing| existing.surface == target_ref.surface)
        {
            return Some(pos as u8);
        }
        if out.retained.len() >= 15 {
            return None;
        }
        let idx = out.retained.len();
        // DXVA_PicEntry_HEVC: bit 7 (AssociatedFlag) marks long-term references.
        out.ref_pic_list[idx] =
            (target_ref.surface & 0x7F) | if target_ref.is_long_term { 0x80 } else { 0 };
        out.poc_list[idx] = target_ref.poc;
        out.retained.push(target_ref);
        Some(idx as u8)
    };

    let mut before_cnt = 0usize;
    for (idx, &delta) in sh.st_rps.delta_poc_s0.iter().enumerate() {
        let target_poc = poc + delta;
        let used = sh.st_rps.used_s0.get(idx).copied().unwrap_or(false);
        if let Some(found) = dpb.iter().find(|r| r.poc == target_poc) {
            let mut r = *found;
            r.is_long_term = false;
            if let Some(slot) = add_ref(r) {
                if used && before_cnt < 8 {
                    out.st_curr_before[before_cnt] = slot;
                    before_cnt += 1;
                }
            }
        }
    }

    let mut after_cnt = 0usize;
    for (idx, &delta) in sh.st_rps.delta_poc_s1.iter().enumerate() {
        let target_poc = poc + delta;
        let used = sh.st_rps.used_s1.get(idx).copied().unwrap_or(false);
        if let Some(found) = dpb.iter().find(|r| r.poc == target_poc) {
            let mut r = *found;
            r.is_long_term = false;
            if let Some(slot) = add_ref(r) {
                if used && after_cnt < 8 {
                    out.st_curr_after[after_cnt] = slot;
                    after_cnt += 1;
                }
            }
        }
    }

    let max_lsb = 1i32 << sps.log2_max_poc_lsb;
    let lsb_mask = (max_lsb - 1) as u32;
    let mut lt_cnt = 0usize;
    let mut prev_delta_msb = 0u32;
    for &(lt_lsb, used, delta_msb_cycle) in &sh.lt_pocs {
        let found = if let Some(cycle) = delta_msb_cycle {
            prev_delta_msb = prev_delta_msb.wrapping_add(cycle);
            let target_poc =
                poc - (prev_delta_msb as i32) * max_lsb - (sh.poc_lsb as i32) + (lt_lsb as i32);
            dpb.iter().find(|r| r.poc == target_poc)
        } else {
            prev_delta_msb = 0;
            dpb.iter().find(|r| (r.poc as u32 & lsb_mask) == lt_lsb)
        };
        if let Some(existing) = found {
            let mut r = *existing;
            r.is_long_term = true;
            if let Some(slot) = add_ref(r) {
                if used && lt_cnt < 8 {
                    out.lt_curr[lt_cnt] = slot;
                    lt_cnt += 1;
                }
            }
        }
    }

    out
}

/// Build the exact 232-byte packed `DXVA_PicParams_HEVC` structure (`#pragma pack(push, 1)`).
#[allow(clippy::too_many_arguments)]
fn hevc_picture_parameters(
    sh: &SliceHeader,
    sps: &HevcSps,
    pps: &HevcPps,
    poc: i32,
    surface: u8,
    rps: &ResolvedHevcRps,
    all_slices_intra: bool,
    status_report_feedback_number: u32,
) -> Vec<u8> {
    let mut w = Writer::default();
    // 0..2: PicWidthInMinCbsY
    w.u16(sps.min_cb_width as u16);
    // 2..4: PicHeightInMinCbsY
    w.u16(sps.min_cb_height as u16);
    // 4..6: wFormatAndSequenceInfoFlags
    let mut seq_flags = 0u16;
    seq_flags |= u16::from(sps.chroma_format_idc & 3);
    // separate_colour_plane_flag = 0 (bit 2)
    seq_flags |= u16::from(sps.bit_depth_luma_minus8 & 7) << 3;
    seq_flags |= u16::from(sps.bit_depth_chroma_minus8 & 7) << 6;
    seq_flags |= u16::from(sps.log2_max_poc_lsb.saturating_sub(4) & 15) << 9;
    seq_flags |= u16::from(sps.max_num_reorder_pics == 0) << 13; // NoPicReorderingFlag
                                                                 // NoBiPredFlag = 0 (bit 14), ReservedBits1 = 0 (bit 15)
    w.u16(seq_flags);
    // 6: CurrPic (DXVA_PicEntry_HEVC: Index7Bits | AssociatedFlag=0)
    w.u8(surface & 0x7F);
    // 7: sps_max_dec_pic_buffering_minus1
    w.u8(sps.sps_max_dec_pic_buffering_minus1);
    // 8: log2_min_luma_coding_block_size_minus3
    w.u8(sps.log2_min_cb_size.saturating_sub(3));
    // 9: log2_diff_max_min_luma_coding_block_size
    w.u8(sps.log2_ctb_size.saturating_sub(sps.log2_min_cb_size));
    // 10: log2_min_transform_block_size_minus2
    w.u8(sps.log2_min_tb_size.saturating_sub(2));
    // 11: log2_diff_max_min_transform_block_size
    w.u8(sps.log2_max_tb_size.saturating_sub(sps.log2_min_tb_size));
    // 12: max_transform_hierarchy_depth_inter
    w.u8(sps.max_tb_depth_inter);
    // 13: max_transform_hierarchy_depth_intra
    w.u8(sps.max_tb_depth_intra);
    // 14: num_short_term_ref_pic_sets
    w.u8(sps.st_rps.len().min(64) as u8);
    // 15: num_long_term_ref_pics_sps
    w.u8(sps.lt_ref_pic_poc_lsb_sps.len().min(32) as u8);
    // 16: num_ref_idx_l0_default_active_minus1
    w.u8(pps.num_ref_idx_l0_default_active.saturating_sub(1).min(14) as u8);
    // 17: num_ref_idx_l1_default_active_minus1
    w.u8(pps.num_ref_idx_l1_default_active.saturating_sub(1).min(14) as u8);
    // 18: init_qp_minus26
    w.i8(pps.init_qp_minus26 as i8);
    // 19: ucNumDeltaPocsOfRefRpsIdx
    w.u8(sh.st_rps.ref_rps_num_delta_pocs);
    // 20..22: wNumBitsForShortTermRPSInSlice
    w.u16(sh.st_rps_bits_in_slice);
    // 22..24: ReservedBits2
    w.u16(0);

    // 24..28: dwCodingParamToolFlags
    let mut tool_flags = 0u32;
    tool_flags |= u32::from(sps.scaling_list_enabled);
    tool_flags |= u32::from(sps.amp_enabled) << 1;
    tool_flags |= u32::from(sps.sao_enabled) << 2;
    tool_flags |= u32::from(sps.pcm_enabled) << 3;
    if sps.pcm_enabled {
        tool_flags |= u32::from(sps.pcm_bit_depth_luma.saturating_sub(1) & 15) << 4;
        tool_flags |= u32::from(sps.pcm_bit_depth_chroma.saturating_sub(1) & 15) << 8;
        tool_flags |= u32::from(sps.log2_min_pcm_cb_size.saturating_sub(3) & 3) << 12;
        tool_flags |= u32::from(
            sps.log2_max_pcm_cb_size
                .saturating_sub(sps.log2_min_pcm_cb_size)
                & 3,
        ) << 14;
    }
    tool_flags |= u32::from(sps.pcm_loop_filter_disabled) << 16;
    tool_flags |= u32::from(sps.lt_ref_pics_present) << 17;
    tool_flags |= u32::from(sps.temporal_mvp_enabled) << 18;
    tool_flags |= u32::from(sps.strong_intra_smoothing_enabled) << 19;
    tool_flags |= u32::from(pps.dependent_slices_enabled) << 20;
    tool_flags |= u32::from(pps.output_flag_present) << 21;
    tool_flags |= u32::from(pps.num_extra_slice_header_bits & 7) << 22;
    tool_flags |= u32::from(pps.sign_data_hiding_enabled) << 25;
    tool_flags |= u32::from(pps.cabac_init_present) << 26;
    w.u32(tool_flags);

    // 28..32: dwCodingSettingPicturePropertyFlags
    let is_irap = (16..=23).contains(&sh.nal_unit_type);
    let is_idr = sh.nal_unit_type == 19 || sh.nal_unit_type == 20;
    let mut prop_flags = 0u32;
    prop_flags |= u32::from(pps.constrained_intra_pred);
    prop_flags |= u32::from(pps.transform_skip_enabled) << 1;
    prop_flags |= u32::from(pps.cu_qp_delta_enabled) << 2;
    prop_flags |= u32::from(pps.slice_chroma_qp_offsets_present) << 3;
    prop_flags |= u32::from(pps.weighted_pred) << 4;
    prop_flags |= u32::from(pps.weighted_bipred) << 5;
    prop_flags |= u32::from(pps.transquant_bypass_enabled) << 6;
    prop_flags |= u32::from(pps.tiles_enabled) << 7;
    prop_flags |= u32::from(pps.entropy_coding_sync_enabled) << 8;
    prop_flags |= u32::from(pps.uniform_spacing_flag) << 9;
    prop_flags |= u32::from(pps.loop_filter_across_tiles_enabled) << 10;
    prop_flags |= u32::from(pps.loop_filter_across_slices_enabled) << 11;
    prop_flags |= u32::from(pps.deblocking_override_enabled) << 12;
    prop_flags |= u32::from(pps.deblocking_disabled) << 13;
    prop_flags |= u32::from(pps.lists_modification_present) << 14;
    prop_flags |= u32::from(pps.slice_header_extension_present) << 15;
    prop_flags |= u32::from(is_irap) << 16;
    prop_flags |= u32::from(is_idr) << 17;
    prop_flags |= u32::from(all_slices_intra) << 18;
    w.u32(prop_flags);

    // 32: pps_cb_qp_offset
    w.i8(pps.cb_qp_offset as i8);
    // 33: pps_cr_qp_offset
    w.i8(pps.cr_qp_offset as i8);
    // 34: num_tile_columns_minus1
    let num_cols_m1 = if pps.tiles_enabled {
        pps.tile_col_widths.len().saturating_sub(1).min(19) as u8
    } else {
        0
    };
    w.u8(num_cols_m1);
    // 35: num_tile_rows_minus1
    let num_rows_m1 = if pps.tiles_enabled {
        pps.tile_row_heights.len().saturating_sub(1).min(21) as u8
    } else {
        0
    };
    w.u8(num_rows_m1);
    // 36..74: column_width_minus1[19]
    for i in 0..19 {
        let val = if pps.tiles_enabled && !pps.uniform_spacing_flag {
            pps.tile_col_widths
                .get(i)
                .copied()
                .unwrap_or(1)
                .saturating_sub(1)
        } else if pps.tiles_enabled {
            pps.tile_col_widths
                .get(i)
                .copied()
                .unwrap_or(1)
                .saturating_sub(1)
        } else {
            0
        };
        w.u16(val);
    }
    // 74..116: row_height_minus1[21]
    for i in 0..21 {
        let val = if pps.tiles_enabled {
            pps.tile_row_heights
                .get(i)
                .copied()
                .unwrap_or(1)
                .saturating_sub(1)
        } else {
            0
        };
        w.u16(val);
    }
    // 116: diff_cu_qp_delta_depth
    w.u8(pps.diff_cu_qp_delta_depth);
    // 117: pps_beta_offset_div2
    w.i8(pps.beta_offset_div2 as i8);
    // 118: pps_tc_offset_div2
    w.i8(pps.tc_offset_div2 as i8);
    // 119: log2_parallel_merge_level_minus2
    w.u8(pps.log2_parallel_merge_level.saturating_sub(2));
    // 120..124: CurrPicOrderCntVal
    w.i32(poc);
    // 124..139: RefPicList[15]
    w.bytes(&rps.ref_pic_list);
    // 139: ReservedBits5
    w.u8(0);
    // 140..200: PicOrderCntValList[15]
    for &p in &rps.poc_list {
        w.i32(p);
    }
    // 200..208: RefPicSetStCurrBefore[8]
    w.bytes(&rps.st_curr_before);
    // 208..216: RefPicSetStCurrAfter[8]
    w.bytes(&rps.st_curr_after);
    // 216..224: RefPicSetLtCurr[8]
    w.bytes(&rps.lt_curr);
    // 224..226: ReservedBits6
    w.u16(0);
    // 226..228: ReservedBits7
    w.u16(0);
    // 228..232: StatusReportFeedbackNumber
    w.u32(status_report_feedback_number.max(1));
    w.finish()
}

/// Build the exact 1000-byte packed `DXVA_Qmatrix_HEVC` buffer in up-right
/// diagonal scan order (`ucScalingLists0[6][16]`, `ucScalingLists1[6][64]`,
/// `ucScalingLists2[6][64]`, `ucScalingLists3[2][64]`, `DCCoefSizeID2[6]`,
/// `DCCoefSizeID3[2]`).
pub(crate) fn hevc_qmatrix_buffer(sl: &ScalingListData) -> [u8; 1000] {
    let mut out = [0u8; 1000];
    let mut pos = 0usize;
    // ucScalingLists0[6][16] (4x4, up-right diagonal scan)
    for matrix_id in 0..6 {
        for j in 0..16 {
            let src = DIAG_SCAN_4X4_Y[j] * 4 + DIAG_SCAN_4X4_X[j];
            out[pos] = sl.sl[0][matrix_id][src];
            pos += 1;
        }
    }
    // ucScalingLists1[6][64] (8x8, up-right diagonal scan)
    for matrix_id in 0..6 {
        for j in 0..64 {
            let src = DIAG_SCAN_8X8_Y[j] * 8 + DIAG_SCAN_8X8_X[j];
            out[pos] = sl.sl[1][matrix_id][src];
            pos += 1;
        }
    }
    // ucScalingLists2[6][64] (16x16, up-right diagonal scan)
    for matrix_id in 0..6 {
        for j in 0..64 {
            let src = DIAG_SCAN_8X8_Y[j] * 8 + DIAG_SCAN_8X8_X[j];
            out[pos] = sl.sl[2][matrix_id][src];
            pos += 1;
        }
    }
    // ucScalingLists3[2][64] (32x32, matrixId 0 and 3, up-right diagonal scan)
    for idx in 0..2 {
        let matrix_id = idx * 3;
        for j in 0..64 {
            let src = DIAG_SCAN_8X8_Y[j] * 8 + DIAG_SCAN_8X8_X[j];
            out[pos] = sl.sl[3][matrix_id][src];
            pos += 1;
        }
    }
    // ucScalingListDCCoefSizeID2[6]
    for matrix_id in 0..6 {
        out[pos] = sl.sl_dc[0][matrix_id];
        pos += 1;
    }
    // ucScalingListDCCoefSizeID3[2] (matrixId 0 and 3)
    for idx in 0..2 {
        out[pos] = sl.sl_dc[1][idx * 3];
        pos += 1;
    }
    debug_assert_eq!(pos, 1000);
    out
}

/// Exact 10-byte packed `DXVA_Slice_HEVC_Short` entry (`#pragma pack(push, 1)`).
pub(crate) fn hevc_slice_control_entry(location: u32, length: u32) -> [u8; 10] {
    let mut entry = [0u8; 10];
    entry[0..4].copy_from_slice(&location.to_le_bytes());
    entry[4..8].copy_from_slice(&length.to_le_bytes());
    entry[8..10].copy_from_slice(&0u16.to_le_bytes());
    entry
}

fn split_hevc_sample(sample: &[u8], nal_length_size: usize) -> Vec<&[u8]> {
    let mut nals = Vec::new();
    let mut pos = 0usize;
    let mut framed = (1..=4).contains(&nal_length_size) && !sample.is_empty();
    while framed && pos < sample.len() {
        if pos + nal_length_size > sample.len() {
            framed = false;
            break;
        }
        let mut len = 0usize;
        for i in 0..nal_length_size {
            len = (len << 8) | usize::from(sample[pos + i]);
        }
        if len < 2 || pos + nal_length_size + len > sample.len() {
            framed = false;
            break;
        }
        nals.push(&sample[pos + nal_length_size..pos + nal_length_size + len]);
        pos += nal_length_size + len;
    }
    if !framed || nals.is_empty() {
        nals = split_annex_b_hevc_nals(sample);
    }
    nals
}

fn split_annex_b_hevc_nals(data: &[u8]) -> Vec<&[u8]> {
    let mut starts = Vec::new();
    let mut i = 0usize;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            starts.push((i, i + 3));
            i += 3;
        } else if i + 4 <= data.len()
            && data[i] == 0
            && data[i + 1] == 0
            && data[i + 2] == 0
            && data[i + 3] == 1
        {
            starts.push((i, i + 4));
            i += 4;
        } else {
            i += 1;
        }
    }
    let mut out = Vec::with_capacity(starts.len());
    for idx in 0..starts.len() {
        let start = starts[idx].1;
        let mut end = starts.get(idx + 1).map_or(data.len(), |s| s.0);
        while end > start && data[end - 1] == 0 {
            end -= 1;
        }
        if end >= start + 2 {
            out.push(&data[start..end]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hevc_root::hevc::syntax::ShortTermRps;

    #[test]
    fn hevc_pic_params_and_qmatrix_match_dxva_spec_sizes() {
        let sps = HevcSps {
            sps_id: 0,
            chroma_format_idc: 1,
            bit_depth_luma_minus8: 2,
            bit_depth_chroma_minus8: 2,
            sps_max_dec_pic_buffering_minus1: 4,
            width: 1920,
            height: 1088,
            bit_depth: 10,
            color: (None, None, None, None),
            crop_left: 0,
            crop_right: 0,
            crop_top: 0,
            crop_bottom: 8,
            log2_max_poc_lsb: 8,
            max_num_reorder_pics: 2,
            log2_min_cb_size: 3,
            log2_ctb_size: 6,
            log2_min_tb_size: 2,
            log2_max_tb_size: 5,
            max_tb_depth_inter: 2,
            max_tb_depth_intra: 2,
            scaling_list_enabled: true,
            scaling_list: ScalingListData::default_lists(),
            amp_enabled: true,
            sao_enabled: true,
            pcm_enabled: false,
            pcm_bit_depth_luma: 8,
            pcm_bit_depth_chroma: 8,
            log2_min_pcm_cb_size: 3,
            log2_max_pcm_cb_size: 3,
            pcm_loop_filter_disabled: false,
            st_rps: Vec::new(),
            lt_ref_pics_present: false,
            lt_ref_pic_poc_lsb_sps: Vec::new(),
            used_by_curr_pic_lt_sps: Vec::new(),
            temporal_mvp_enabled: true,
            strong_intra_smoothing_enabled: true,
            frame_rate: None,
            ctb_width: 30,
            ctb_height: 17,
            min_cb_width: 240,
            min_cb_height: 136,
        };
        let pps = HevcPps {
            pps_id: 0,
            sps_id: 0,
            dependent_slices_enabled: false,
            output_flag_present: false,
            num_extra_slice_header_bits: 0,
            sign_data_hiding_enabled: true,
            cabac_init_present: false,
            num_ref_idx_l0_default_active: 2,
            num_ref_idx_l1_default_active: 1,
            init_qp_minus26: -2,
            constrained_intra_pred: false,
            transform_skip_enabled: true,
            cu_qp_delta_enabled: true,
            diff_cu_qp_delta_depth: 1,
            cb_qp_offset: -1,
            cr_qp_offset: 1,
            slice_chroma_qp_offsets_present: false,
            weighted_pred: false,
            weighted_bipred: false,
            transquant_bypass_enabled: false,
            tiles_enabled: false,
            entropy_coding_sync_enabled: false,
            uniform_spacing_flag: true,
            tile_col_widths: vec![30],
            tile_row_heights: vec![17],
            tile_col_bd: vec![0, 30],
            tile_row_bd: vec![0, 17],
            loop_filter_across_tiles_enabled: true,
            loop_filter_across_slices_enabled: true,
            deblocking_override_enabled: false,
            deblocking_disabled: false,
            beta_offset_div2: 0,
            tc_offset_div2: 0,
            scaling_list_present: false,
            scaling_list: ScalingListData::default_lists(),
            lists_modification_present: false,
            log2_parallel_merge_level: 2,
            slice_header_extension_present: false,
        };
        let sh = SliceHeader {
            nal_unit_type: 19,
            temporal_id: 0,
            first_slice_in_pic: true,
            dependent_slice: false,
            pps_id: 0,
            slice_segment_addr: 0,
            slice_addr: 0,
            slice_type: SLICE_I,
            pic_output_flag: true,
            poc_lsb: 0,
            st_rps: ShortTermRps::default(),
            st_rps_bits_in_slice: 0,
            lt_pocs: Vec::new(),
            temporal_mvp_enabled: false,
            sao_luma_flag: true,
            sao_chroma_flag: true,
            num_ref_idx_l0_active: 1,
            num_ref_idx_l1_active: 1,
            list_mod_l0: None,
            list_mod_l1: None,
            mvd_l1_zero_flag: false,
            cabac_init_flag: false,
            collocated_from_l0: true,
            collocated_ref_idx: 0,
            pred_weight: Default::default(),
            max_num_merge_cand: 5,
            slice_qp_y: 24,
            slice_cb_qp_offset: 0,
            slice_cr_qp_offset: 0,
            deblocking_disabled: false,
            beta_offset_div2: 0,
            tc_offset_div2: 0,
            loop_filter_across_slices: true,
            entry_point_offsets: Vec::new(),
            payload_byte_offset: 0,
        };
        let rps = build_hevc_rps(&sh, &sps, 0, &[]);
        let params = hevc_picture_parameters(&sh, &sps, &pps, 0, 2, &rps, true, 5);
        assert_eq!(params.len(), 232);
        assert_eq!(&params[0..2], &240u16.to_le_bytes());
        assert_eq!(&params[2..4], &136u16.to_le_bytes());
        // 10-bit 4:2:0: chroma=1, bit_depth_luma_minus8=2 (<<3), bit_depth_chroma_minus8=2 (<<6), log2_max_poc_lsb_minus4=4 (<<9)
        let seq_flags = u16::from_le_bytes([params[4], params[5]]);
        assert_eq!(seq_flags & 3, 1);
        assert_eq!((seq_flags >> 3) & 7, 2);
        assert_eq!((seq_flags >> 6) & 7, 2);
        assert_eq!((seq_flags >> 9) & 15, 4);
        assert_eq!(params[6], 2);
        let prop_flags = u32::from_le_bytes([params[28], params[29], params[30], params[31]]);
        // IrapPicFlag (16), IdrPicFlag (17), IntraPicFlag (18) all set for IDR I-slice
        assert_ne!(prop_flags & (1 << 16), 0);
        assert_ne!(prop_flags & (1 << 17), 0);
        assert_ne!(prop_flags & (1 << 18), 0);
        assert_eq!(params[124], 0xFF);
        assert_eq!(&params[228..232], &5u32.to_le_bytes());

        let qm = hevc_qmatrix_buffer(&sps.scaling_list);
        assert_eq!(qm.len(), 1000);
        assert!(qm[..96].iter().all(|&b| b == 16));
        assert_eq!(hevc_slice_control_entry(0, 128).len(), 10);

        // Verify DXVA_PicEntry_HEVC AssociatedFlag (0x80) distinguishes
        // long-term references from short-term references in RefPicList.
        let mut sh_refs = sh.clone();
        sh_refs.nal_unit_type = 1; // TRAIL_R (non-IDR)
        sh_refs.poc_lsb = 4;
        sh_refs.st_rps.delta_poc_s0 = vec![-2];
        sh_refs.st_rps.used_s0 = vec![true];
        sh_refs.lt_pocs = vec![(0, true, None)];
        let dpb = vec![
            HevcReference {
                poc: 2,
                surface: 3,
                is_long_term: false,
            },
            HevcReference {
                poc: 0,
                surface: 5,
                is_long_term: true,
            },
        ];
        let rps_refs = build_hevc_rps(&sh_refs, &sps, 4, &dpb);
        assert_eq!(
            rps_refs.ref_pic_list[0], 3,
            "short-term ref must keep AssociatedFlag=0"
        );
        assert_eq!(
            rps_refs.ref_pic_list[1],
            5 | 0x80,
            "long-term ref must set DXVA_PicEntry_HEVC AssociatedFlag=0x80"
        );
    }
}
