//! Choosing and driving the operating system's hardware video decoder.
//!
//! The product asks the operating system what it can decode, picks the
//! decoder that fits the stream, and falls back to its own decoder whenever
//! the hardware cannot take the stream. Every answer carries the reason, so
//! a report never claims a hardware decode that did not happen.

use std::sync::OnceLock;

use disc_os_ffi::d3d11va::{
    self, BitDepth, BufferKind, DecodeRequest, DecoderBuffer, PixelFormat, PlanarFrame, Planes,
    VideoCodec,
};

use crate::media_pipeline::h264::{
    ebsp_to_rbsp, parse_pps_rbsp, parse_slice_header, parse_sps_rbsp, DecodedYuvFrame, MmcoOp,
    PpsData, SliceHeader, SpsData,
};

/// Which decoder decodes a stream.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DecoderChoice {
    /// The operating system's hardware decoder.
    Hardware,
    /// The product's own decoder.
    Software,
}

/// The decision about a stream, and the reason behind it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecoderPlan {
    /// The decoder that will run.
    pub choice: DecoderChoice,
    /// Why that decoder was picked.
    pub reason: String,
}

/// What the operating system offers for hardware video decoding.
pub fn capabilities() -> &'static d3d11va::Capabilities {
    static CACHED: OnceLock<d3d11va::Capabilities> = OnceLock::new();
    CACHED.get_or_init(d3d11va::probe)
}

/// Pick the decoder for a stream.
///
/// The hardware decoder is used whenever the adapter offers a profile for the
/// codec and the bit depth, and the product has not asked for the software
/// decoder alone. Otherwise the product's own decoder runs and the reason
/// says why.
pub fn plan(codec: VideoCodec, bit_depth: BitDepth) -> DecoderPlan {
    let caps = capabilities();
    if !caps.available {
        return DecoderPlan {
            choice: DecoderChoice::Software,
            reason: caps.reason.clone(),
        };
    }
    let offered = caps
        .profiles
        .iter()
        .find(|profile| profile.carries(codec, bit_depth));
    let Some(offered) = offered else {
        return DecoderPlan {
            choice: DecoderChoice::Software,
            reason: format!(
                "the adapter offers no {} {} bit decoder profile",
                codec.label(),
                bit_depth.bits()
            ),
        };
    };
    if !offered.nv12 && !offered.p010 {
        return DecoderPlan {
            choice: DecoderChoice::Software,
            reason: format!(
                "the adapter cannot write {} pictures into a surface",
                codec.label()
            ),
        };
    }
    DecoderPlan {
        choice: DecoderChoice::Hardware,
        reason: format!(
            "the adapter decodes {} {} bit pictures",
            codec.label(),
            bit_depth.bits()
        ),
    }
}

/// The picture the operating system's decoder is asked to produce.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Reference {
    /// The frame number of the picture.
    frame_num: i32,
    /// The long term index of the picture, when it has one.
    long_term_idx: Option<u32>,
    /// The picture order count of the picture.
    poc: i32,
    /// The surface the picture lives on.
    surface: u8,
}

/// The picture order counters carried between pictures.
#[derive(Clone, Copy, Debug, Default)]
struct PictureOrder {
    msb: i32,
    lsb: i32,
    frame_num: i32,
    frame_num_offset: i32,
}

/// One slice of the stream with the parameter sets it belongs to.
struct Slice {
    /// The header of the slice.
    sh: SliceHeader,
    /// The sequence parameter set of the picture.
    sps: SpsData,
    /// The picture parameter set of the slice.
    pps: PpsData,
}

/// The picture an access unit holds.
struct Picture {
    /// The header of the first slice of the picture.
    sh: SliceHeader,
    /// The sequence parameter set of the picture.
    sps: SpsData,
    /// The picture order count of the picture.
    poc: i32,
    /// The surface the picture is written into.
    surface: u8,
}

/// The hardware decoder for H.264 streams.
///
/// The decoder keeps the reference pictures of the stream the way the
/// product's own decoder does, so both decoders see the same stream in the
/// same order.
pub struct HardwareH264 {
    decoder: Option<d3d11va::Decoder>,
    surfaces: u32,
    nal_length_size: usize,
    sps_list: Vec<Option<SpsData>>,
    pps_list: Vec<Option<PpsData>>,
    active_sps_id: usize,
    dpb: Vec<Reference>,
    next_pic_id: i32,
    order: PictureOrder,
    width: usize,
    height: usize,
}

impl HardwareH264 {
    /// Start a hardware decoder for an H.264 stream.
    pub fn new() -> Self {
        HardwareH264 {
            decoder: None,
            surfaces: 0,
            nal_length_size: 4,
            sps_list: vec![None; 32],
            pps_list: vec![None; 256],
            active_sps_id: 0,
            dpb: Vec::new(),
            next_pic_id: 1,
            order: PictureOrder::default(),
            width: 0,
            height: 0,
        }
    }

    /// Start a hardware decoder and read the parameter sets of a stream.
    ///
    /// The parameter sets of the stream carry the size of the pictures and
    /// the number of references, which the decoder needs before it can open
    /// a session.
    pub fn from_avcc(avcc: &[u8]) -> Result<Self, String> {
        let mut decoder = HardwareH264::new();
        if avcc.len() < 7 {
            return Err("the stream record is too short".into());
        }
        decoder.nal_length_size = usize::from(avcc[4] & 0x03) + 1;
        let number_of_sps = usize::from(avcc[5] & 0x1F);
        let mut position = 6usize;
        for _ in 0..number_of_sps {
            if position + 2 > avcc.len() {
                return Err("the stream record is truncated".into());
            }
            let length = u16::from_be_bytes([avcc[position], avcc[position + 1]]) as usize;
            position += 2;
            if position + length > avcc.len() {
                return Err("the stream record is truncated".into());
            }
            decoder.ingest_sps(&avcc[position..position + length])?;
            position += length;
        }
        if position >= avcc.len() {
            return Err("the stream record holds no picture parameters".into());
        }
        let number_of_pps = usize::from(avcc[position]);
        position += 1;
        for _ in 0..number_of_pps {
            if position + 2 > avcc.len() {
                return Err("the stream record is truncated".into());
            }
            let length = u16::from_be_bytes([avcc[position], avcc[position + 1]]) as usize;
            position += 2;
            if position + length > avcc.len() {
                return Err("the stream record is truncated".into());
            }
            decoder.ingest_pps(&avcc[position..position + length])?;
            position += length;
        }
        Ok(decoder)
    }

    /// Whether a decoder session is open.
    pub fn is_open(&self) -> bool {
        self.decoder.is_some()
    }

    /// The width of the pictures the decoder produces.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The height of the pictures the decoder produces.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Decode one access unit with the operating system's decoder.
    ///
    /// The first access unit of a stream carries the parameter sets, so the
    /// session is opened once they are known. A stream the hardware decoder
    /// cannot take is reported with the reason, and the caller falls back to
    /// the product's own decoder.
    pub fn decode_avcc_sample(
        &mut self,
        sample: &[u8],
    ) -> Result<Option<DecodedYuvFrame>, String> {
        let nals = split_sample(sample, self.nal_length_size);
        if nals.is_empty() {
            return Err("the access unit holds no data".into());
        }
        let mut slices = Vec::new();
        for &nal in &nals {
            if nal.is_empty() {
                continue;
            }
            match nal[0] & 0x1F {
                7 => self.ingest_sps(nal)?,
                8 => self.ingest_pps(nal)?,
                1 | 5 => slices.push(nal),
                _ => {}
            }
        }
        if slices.is_empty() {
            return Ok(None);
        }
        self.open_session()?;
        let mut bitstream = Vec::new();
        let mut slice_places: Vec<(u32, u32)> = Vec::new();
        let mut parameters = Vec::new();
        let mut surface = 0u32;
        let mut picture: Option<Picture> = None;
        for &nal in &slices {
            let slice = self.slice_of(nal)?;
            if slice.sh.first_mb == 0 {
                if picture.is_some() {
                    return Err("the access unit holds more than one picture".into());
                }
                let (poc, top_poc, bottom_poc) = compute_poc(&mut self.order, &slice.sh, &slice.sps);
                let place = self.next_surface();
                parameters = picture_parameters(
                    &slice.sh,
                    &slice.sps,
                    &slice.pps,
                    top_poc,
                    bottom_poc,
                    place,
                    &self.dpb,
                );
                surface = u32::from(place);
                picture = Some(Picture {
                    sh: slice.sh,
                    sps: slice.sps,
                    poc,
                    surface: place,
                });
            } else if picture.is_none() {
                return Err("the access unit starts with a slice that is not a picture".into());
            }
            let start = bitstream.len() as u32;
            bitstream.extend_from_slice(&[0, 0, 1]);
            bitstream.extend_from_slice(nal);
            slice_places.push((start, bitstream.len() as u32 - start));
        }
        if parameters.is_empty() {
            return Ok(None);
        }
        if let Some(picture) = picture {
            self.store_in_dpb(&picture.sh, &picture.sps, picture.poc, picture.surface);
        }
        // The driver reads whole blocks, so the compressed data is padded to
        // a block boundary the way the interface expects.
        let padding = (128 - bitstream.len() % 128) % 128;
        if padding > 0 {
            bitstream.extend(std::iter::repeat(0u8).take(padding));
            if let Some(last) = slice_places.last_mut() {
                last.1 += padding as u32;
            }
        }
        let mut slice_control = Vec::with_capacity(slice_places.len() * 12);
        for (location, length) in &slice_places {
            slice_control.extend_from_slice(&slice_control_entry(*location, *length));
        }
        let Some(decoder) = self.decoder.as_mut() else {
            return Err("the hardware decoder is not open".into());
        };
        let buffers = [
            DecoderBuffer {
                kind: BufferKind::PictureParameters,
                payload: &parameters,
            },
            DecoderBuffer {
                kind: BufferKind::Bitstream,
                payload: &bitstream,
            },
            DecoderBuffer {
                kind: BufferKind::SliceControl,
                payload: &slice_control,
            },
        ];
        let frame = decoder.decode(surface, &buffers)?;
        let picture = to_yuv_frame(&frame)?;
        self.width = frame.width as usize;
        self.height = frame.height as usize;
        Ok(Some(picture))
    }

    /// Read a sequence parameter set.
    fn ingest_sps(&mut self, nal: &[u8]) -> Result<(), String> {
        let rbsp = ebsp_to_rbsp(nal);
        let sps = parse_sps_rbsp(&rbsp)?;
        let sps_id = sps.sps_id;
        self.width = sps.width;
        self.height = sps.height;
        self.active_sps_id = sps_id;
        self.sps_list[sps_id] = Some(sps);
        Ok(())
    }

    /// Read a picture parameter set.
    fn ingest_pps(&mut self, nal: &[u8]) -> Result<(), String> {
        let rbsp = ebsp_to_rbsp(nal);
        let pps = parse_pps_rbsp(&rbsp, &self.sps_list)?;
        let pps_id = pps.pps_id;
        self.pps_list[pps_id] = Some(pps);
        Ok(())
    }

    /// Open the decoder session once the stream size is known.
    fn open_session(&mut self) -> Result<(), String> {
        if self.decoder.is_some() {
            return Ok(());
        }
        let sps = self
            .sps_list
            .get(self.active_sps_id)
            .and_then(|sps| sps.as_ref())
            .ok_or("the stream has no sequence parameter set")?;
        if sps.frame_mbs_only == false {
            return Err("the hardware decoder does not take field pictures".into());
        }
        let surfaces = sps.max_num_ref_frames.clamp(1, 14) as u32 + 2;
        let coded_width = (sps.mb_w * 16) as u32;
        let coded_height = (sps.frame_mb_h * 16) as u32;
        let crop = d3d11va::CropRect {
            left: sps.crop_x as u32,
            top: sps.crop_y as u32,
            width: sps.width as u32,
            height: sps.height as u32,
        };
        let request = DecodeRequest {
            codec: VideoCodec::H264,
            bit_depth: BitDepth::Eight,
            pixel_format: PixelFormat::Nv12,
            coded_width,
            coded_height,
            crop,
            surface_count: surfaces,
        };
        let decoder = d3d11va::Decoder::open(&request)?;
        self.surfaces = surfaces;
        self.decoder = Some(decoder);
        Ok(())
    }

    /// Read one slice of the stream.
    fn slice_of(&self, nal: &[u8]) -> Result<Slice, String> {
        let is_idr = (nal[0] & 0x1F) == 5;
        let nal_ref_idc = nal[0] >> 5;
        let rbsp = ebsp_to_rbsp(nal);
        let (sh, _br) = parse_slice_header(
            &rbsp,
            is_idr,
            nal_ref_idc,
            &self.pps_list,
            &self.sps_list,
        )?;
        if sh.field_pic {
            return Err("the hardware decoder does not take field pictures".into());
        }
        let pps = self
            .pps_list
            .get(sh.pps_id)
            .and_then(|pps| pps.as_ref())
            .ok_or("the stream has no picture parameter set")?
            .clone();
        let sps = self
            .sps_list
            .get(pps.sps_id)
            .and_then(|sps| sps.as_ref())
            .ok_or("the stream has no sequence parameter set")?
            .clone();
        Ok(Slice { sh, sps, pps })
    }

    /// The surface the next picture is decoded into.
    fn next_surface(&self) -> u8 {
        if self.surfaces == 0 {
            return 0;
        }
        (self.next_pic_id as u32 % self.surfaces) as u8
    }

    /// Keep the picture for later reference.
    fn store_in_dpb(&mut self, sh: &SliceHeader, sps: &SpsData, poc: i32, surface: u8) {
        if sh.nal_ref_idc == 0 {
            return;
        }
        self.next_pic_id = self.next_pic_id.wrapping_add(1).max(1);
        let max_fn = 1i32 << sps.frame_num_bits;
        let pic_num_of = |frame_num: i32| {
            if frame_num > sh.frame_num {
                frame_num - max_fn
            } else {
                frame_num
            }
        };
        if sh.is_idr {
            self.dpb.clear();
            self.dpb.push(Reference {
                frame_num: sh.frame_num,
                long_term_idx: if sh.long_term_idr { Some(0) } else { None },
                poc,
                surface,
            });
            return;
        }
        let mut current_long_term = None;
        if !sh.mmco.is_empty() {
            for op in &sh.mmco {
                match *op {
                    MmcoOp::UnmarkShort(diff_m1) => {
                        let target = sh.frame_num - (diff_m1 as i32 + 1);
                        self.dpb.retain(|pic| {
                            !(pic.long_term_idx.is_none()
                                && pic_num_of(pic.frame_num) == target)
                        });
                    }
                    MmcoOp::UnmarkLong(lt) => {
                        self.dpb.retain(|pic| pic.long_term_idx != Some(lt));
                    }
                    MmcoOp::AssignLong {
                        diff_minus1,
                        lt_idx,
                    } => {
                        self.dpb.retain(|pic| pic.long_term_idx != Some(lt_idx));
                        let target = sh.frame_num - (diff_minus1 as i32 + 1);
                        if let Some(pic) = self.dpb.iter_mut().find(|pic| {
                            pic.long_term_idx.is_none()
                                && pic_num_of(pic.frame_num) == target
                        }) {
                            pic.long_term_idx = Some(lt_idx);
                        }
                    }
                    MmcoOp::MaxLongIdxPlus1(max_p1) => {
                        self.dpb.retain(|pic| match pic.long_term_idx {
                            Some(lt) => lt < max_p1,
                            None => true,
                        });
                    }
                    MmcoOp::ClearAll => self.dpb.clear(),
                    MmcoOp::CurrentToLong(lt) => {
                        self.dpb.retain(|pic| pic.long_term_idx != Some(lt));
                        current_long_term = Some(lt);
                    }
                }
            }
        } else {
            let max_refs = sps.max_num_ref_frames.max(1);
            if self.dpb.len() >= max_refs {
                let oldest = self
                    .dpb
                    .iter()
                    .enumerate()
                    .filter(|(_, pic)| pic.long_term_idx.is_none())
                    .min_by_key(|(_, pic)| pic_num_of(pic.frame_num))
                    .map(|(index, _)| index);
                match oldest {
                    Some(index) => {
                        self.dpb.remove(index);
                    }
                    None => {
                        self.dpb.remove(0);
                    }
                }
            }
        }
        self.dpb.push(Reference {
            frame_num: sh.frame_num,
            long_term_idx: current_long_term,
            poc,
            surface,
        });
    }
}

/// The picture order count of a picture, and of its two fields.
fn compute_poc(order: &mut PictureOrder, sh: &SliceHeader, sps: &SpsData) -> (i32, i32, i32) {
    let max_fn = 1i32 << sps.frame_num_bits;
    let has_mmco5 = sh.mmco.iter().any(|op| matches!(op, MmcoOp::ClearAll));
    if sh.is_idr {
        order.msb = 0;
        order.lsb = 0;
        order.frame_num = 0;
        order.frame_num_offset = 0;
    }
    let (top_poc, bottom_poc) = match sps.poc_type {
        0 => {
            let max_lsb = 1i32 << sps.poc_lsb_bits;
            let lsb = sh.poc_lsb as i32;
            let msb = if lsb < order.lsb && (order.lsb - lsb) >= (max_lsb / 2) {
                order.msb + max_lsb
            } else if lsb > order.lsb && (lsb - order.lsb) > (max_lsb / 2) {
                order.msb - max_lsb
            } else {
                order.msb
            };
            let top = msb + lsb;
            let bottom = if sh.field_pic {
                top
            } else {
                top + sh.delta_poc_bottom
            };
            if sh.nal_ref_idc != 0 {
                if has_mmco5 {
                    order.msb = 0;
                    order.lsb = if sh.field_pic && sh.bottom_field { 0 } else { top };
                } else {
                    order.msb = msb;
                    order.lsb = lsb;
                }
            }
            (top, bottom)
        }
        1 => {
            let frame_num_offset = if sh.is_idr {
                0
            } else if sh.frame_num < order.frame_num {
                order.frame_num_offset + max_fn
            } else {
                order.frame_num_offset
            };
            let cycle_len = sps.poc_cycle_offsets.len() as i32;
            let mut absolute = if cycle_len != 0 {
                frame_num_offset + sh.frame_num
            } else {
                0
            };
            if sh.nal_ref_idc == 0 && absolute > 0 {
                absolute -= 1;
            }
            let expected = if absolute > 0 && cycle_len > 0 {
                let per_cycle: i32 = sps.poc_cycle_offsets.iter().sum();
                let cycle = (absolute - 1) / cycle_len;
                let rest = ((absolute - 1) % cycle_len) as usize;
                cycle * per_cycle + sps.poc_cycle_offsets[..=rest].iter().sum::<i32>()
            } else {
                0
            } + if sh.nal_ref_idc == 0 {
                sps.offset_for_non_ref_pic
            } else {
                0
            };
            let top = expected + sh.delta_poc[0];
            let bottom = top + sps.offset_for_top_to_bottom_field + sh.delta_poc[1];
            order.frame_num = if has_mmco5 { 0 } else { sh.frame_num };
            order.frame_num_offset = if has_mmco5 { 0 } else { frame_num_offset };
            (top, bottom)
        }
        _ => {
            let frame_num_offset = if sh.is_idr {
                0
            } else if sh.frame_num < order.frame_num {
                order.frame_num_offset + max_fn
            } else {
                order.frame_num_offset
            };
            let value = if sh.is_idr {
                0
            } else if sh.nal_ref_idc == 0 {
                2 * (frame_num_offset + sh.frame_num) - 1
            } else {
                2 * (frame_num_offset + sh.frame_num)
            };
            order.frame_num = if has_mmco5 { 0 } else { sh.frame_num };
            order.frame_num_offset = if has_mmco5 { 0 } else { frame_num_offset };
            (value, value)
        }
    };
    let poc = if sh.field_pic {
        if sh.bottom_field {
            bottom_poc
        } else {
            top_poc
        }
    } else {
        top_poc.min(bottom_poc)
    };
    (poc, top_poc, bottom_poc)
}

/// The picture parameters of a picture, in the form the interface expects.
///
/// The reference list holds the short term pictures of the stream first, in
/// the order the driver builds its list from, and the long term pictures
/// after them.
fn picture_parameters(
    sh: &SliceHeader,
    sps: &SpsData,
    pps: &PpsData,
    top_poc: i32,
    bottom_poc: i32,
    surface: u8,
    dpb: &[Reference],
) -> Vec<u8> {
    let mut writer = Writer::default();
    writer.u16((sps.mb_w as u16).saturating_sub(1));
    writer.u16((sps.frame_mb_h as u16).saturating_sub(1));
    writer.u8(surface);
    writer.u8(sps.max_num_ref_frames.min(255) as u8);
    let mut fields = 0u16;
    fields |= u16::from(sh.nal_ref_idc != 0) << 6;
    fields |= u16::from(pps.constrained_intra_pred) << 7;
    fields |= u16::from(pps.weighted_pred) << 8;
    fields |= u16::from(pps.weighted_bipred_idc & 3) << 9;
    fields |= 1u16 << 11;
    fields |= u16::from(sps.frame_mbs_only) << 12;
    fields |= u16::from(pps.transform_8x8_mode) << 13;
    fields |= 1u16 << 15;
    fields |= ((sps.chroma_format_idc & 3) as u16) << 4;
    writer.u16(fields);
    writer.u8(0);
    writer.u8(0);
    writer.u16(3);
    writer.u32(1);
    let mut short: Vec<&Reference> = dpb.iter().filter(|pic| pic.long_term_idx.is_none()).collect();
    let max_fn = 1i32 << sps.frame_num_bits;
    let pic_num_of = |pic: &Reference| {
        if pic.frame_num > sh.frame_num {
            pic.frame_num - max_fn
        } else {
            pic.frame_num
        }
    };
    short.sort_by(|a, b| pic_num_of(b).cmp(&pic_num_of(a)));
    let mut long: Vec<&Reference> = dpb.iter().filter(|pic| pic.long_term_idx.is_some()).collect();
    long.sort_by_key(|pic| pic.long_term_idx.unwrap_or(0));
    let mut used = 0u32;
    let mut entries = Vec::new();
    for pic in short.iter().chain(long.iter()) {
        if entries.len() == 16 {
            break;
        }
        used |= 3u32 << (2 * entries.len());
        entries.push((pic.surface, pic.poc, pic.frame_num));
    }
    for index in 0..16 {
        match entries.get(index) {
            Some((surface, _, _)) => {
                writer.u8(*surface);
            }
            None => writer.u8(0xff),
        }
    }
    writer.i32(top_poc);
    writer.i32(bottom_poc);
    for index in 0..16 {
        match entries.get(index) {
            Some((_, poc, _)) => {
                writer.i32(*poc);
                writer.i32(*poc);
            }
            None => {
                writer.i32(0);
                writer.i32(0);
            }
        }
    }
    writer.i8(pps.pic_init_qp_minus26 as i8);
    writer.i8(pps.chroma_qp_offset_u as i8);
    writer.i8(pps.chroma_qp_offset_v as i8);
    writer.u8(1);
    writer.i8(pps.pic_init_qp_minus26 as i8);
    writer.u8(pps.num_ref_l0_default_minus1.min(255) as u8);
    writer.u8(pps.num_ref_l1_default_minus1.min(255) as u8);
    writer.u8(0);
    for index in 0..16 {
        match entries.get(index) {
            Some((_, _, frame_num)) => writer.u16(*frame_num as u16),
            None => writer.u16(0),
        }
    }
    writer.u32(used);
    writer.u16(0);
    writer.u16(sh.frame_num as u16);
    writer.u8(sps.frame_num_bits.saturating_sub(4).min(255) as u8);
    writer.u8(sps.poc_type.min(255) as u8);
    if sps.poc_type == 0 {
        writer.u8(sps.poc_lsb_bits.saturating_sub(4).min(255) as u8);
    } else {
        writer.u8(0);
    }
    writer.u8(u8::from(sps.delta_pic_order_always_zero));
    writer.u8(u8::from(sps.direct_8x8_inference));
    writer.u8(u8::from(pps.entropy_coding_mode));
    writer.u8(0);
    writer.u8(0);
    writer.u8(0);
    writer.u8(u8::from(pps.deblock_control_present));
    writer.u8(u8::from(pps.redundant_pic_cnt_present));
    writer.u8(0);
    writer.u16(0);
    writer.bytes(&[0u8; 810]);
    writer.finish()
}

/// The place of one slice inside the compressed data.
///
/// The entries of the slice control are read as a table, so every entry
/// takes the room the structure takes, padding included.
fn slice_control_entry(location: u32, length: u32) -> Vec<u8> {
    let mut writer = Writer::default();
    writer.u32(location);
    writer.u32(length);
    writer.u16(0);
    writer.u16(0);
    writer.finish()
}

/// The bytes of a structure, written in the order the interface expects.
#[derive(Default)]
struct Writer {
    bytes: Vec<u8>,
}

impl Writer {
    fn u8(&mut self, value: u8) {
        self.bytes.push(value);
    }

    fn u16(&mut self, value: u16) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn u32(&mut self, value: u32) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn i8(&mut self, value: i8) {
        self.bytes.push(value as u8);
    }

    fn i32(&mut self, value: i32) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn bytes(&mut self, value: &[u8]) {
        self.bytes.extend_from_slice(value);
    }

    fn finish(self) -> Vec<u8> {
        self.bytes
    }
}

/// Split an access unit into its NAL units.
fn split_sample(sample: &[u8], nal_length_size: usize) -> Vec<&[u8]> {
    let mut nals = Vec::new();
    let mut position = 0usize;
    let mut framed = nal_length_size >= 1 && nal_length_size <= 4 && !sample.is_empty();
    while framed && position < sample.len() {
        if position + nal_length_size > sample.len() {
            framed = false;
            break;
        }
        let mut length = 0usize;
        for index in 0..nal_length_size {
            length = (length << 8) | usize::from(sample[position + index]);
        }
        if length == 0 || position + nal_length_size + length > sample.len() {
            framed = false;
            break;
        }
        nals.push(&sample[position + nal_length_size..position + nal_length_size + length]);
        position += nal_length_size + length;
    }
    if !framed || nals.is_empty() {
        nals = disc_os_ffi::h264_annexb::split_annex_b_nalus(sample);
    }
    nals
}

/// Turn a decoded picture into the product's picture form.
fn to_yuv_frame(frame: &PlanarFrame) -> Result<DecodedYuvFrame, String> {
    match &frame.planes {
        Planes::Eight { y, u, v } => Ok(DecodedYuvFrame {
            width: frame.width as usize,
            height: frame.height as usize,
            y: y.clone(),
            u: u.clone(),
            v: v.clone(),
            field_order: crate::media_pipeline::h264::H264FieldOrder::Progressive,
        }),
        Planes::Ten { .. } => Err("the hardware decoder returned ten bit pictures".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plan_names_the_decoder_and_the_reason() {
        let caps = capabilities();
        let software = plan(VideoCodec::H264, BitDepth::Eight);
        if caps.available {
            assert!(!software.reason.is_empty());
        } else {
            assert_eq!(software.choice, DecoderChoice::Software);
            assert_eq!(software.reason, caps.reason);
        }
    }

    #[test]
    fn a_picture_parameter_block_has_the_size_the_interface_expects() {
        let sps = SpsData {
            sps_id: 0,
            chroma_format_idc: 1,
            frame_num_bits: 4,
            poc_type: 0,
            poc_lsb_bits: 4,
            delta_pic_order_always_zero: false,
            offset_for_non_ref_pic: 0,
            offset_for_top_to_bottom_field: 0,
            poc_cycle_offsets: Vec::new(),
            max_num_ref_frames: 4,
            mb_w: 3,
            frame_mb_h: 3,
            frame_mbs_only: true,
            mbaff: false,
            direct_8x8_inference: true,
            crop_x: 0,
            crop_y: 0,
            width: 48,
            height: 48,
            seq_scaling_present: false,
            scale4x4: [[16u8; 16]; 6],
            scale8x8: [[16u8; 64]; 2],
            cpb_dpb_delays_present: false,
            cpb_removal_delay_bits: 0,
            dpb_output_delay_bits: 0,
            pic_struct_present: false,
        };
        let pps = PpsData {
            pps_id: 0,
            sps_id: 0,
            entropy_coding_mode: false,
            bottom_field_pic_order_present: false,
            num_ref_l0_default_minus1: 0,
            num_ref_l1_default_minus1: 0,
            weighted_pred: false,
            weighted_bipred_idc: 0,
            pic_init_qp_minus26: 0,
            chroma_qp_offset_u: 0,
            chroma_qp_offset_v: 0,
            deblock_control_present: true,
            constrained_intra_pred: false,
            redundant_pic_cnt_present: false,
            transform_8x8_mode: false,
            scale4x4: [[16u8; 16]; 6],
            scale8x8: [[16u8; 64]; 2],
        };
        let sh = SliceHeader {
            first_mb: 0,
            slice_type: 0,
            pps_id: 0,
            frame_num: 3,
            field_pic: false,
            bottom_field: false,
            is_idr: true,
            nal_ref_idc: 3,
            poc_lsb: 0,
            delta_poc_bottom: 0,
            delta_poc: [0, 0],
            direct_spatial: true,
            num_ref_l0: 1,
            num_ref_l1: 0,
            rplm_l0: Vec::new(),
            rplm_l1: Vec::new(),
            luma_log2_wd: 0,
            chroma_log2_wd: 0,
            has_explicit_weights: false,
            weights_l0: Vec::new(),
            weights_l1: Vec::new(),
            long_term_idr: false,
            mmco: Vec::new(),
            cabac_init_idc: 0,
            slice_qp: 26,
            deblock_idc: 0,
            alpha_off: 0,
            beta_off: 0,
        };
        let dpb = vec![Reference {
            frame_num: 2,
            long_term_idx: None,
            poc: 8,
            surface: 3,
        }];
        let parameters = picture_parameters(&sh, &sps, &pps, 8, 8, 1, &dpb);
        // The picture parameters hold the frame size, the current picture,
        // sixteen reference entries, their picture order counts, the frame
        // numbers and the slice group map.
        assert_eq!(parameters.len(), 1040);
        assert_eq!(&parameters[0..2], &2u16.to_le_bytes());
        assert_eq!(&parameters[2..4], &2u16.to_le_bytes());
        assert_eq!(parameters[4], 1);
        assert_eq!(parameters[16], 3);
        assert_eq!(parameters[17], 0xff);
        assert_eq!(parameters[32], 8);
    }

    #[test]
    fn a_slice_control_entry_holds_the_place_and_the_length() {
        let entry = slice_control_entry(16, 512);
        assert_eq!(entry.len(), 12);
        assert_eq!(&entry[0..4], &16u32.to_le_bytes());
        assert_eq!(&entry[4..8], &512u32.to_le_bytes());
    }
}
