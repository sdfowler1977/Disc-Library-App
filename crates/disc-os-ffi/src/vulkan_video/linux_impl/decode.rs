//! The Vulkan Video hardware H.264 and AV1 decoder.
//!
//! Drives the dedicated `VK_QUEUE_VIDEO_DECODE_BIT_KHR` queue family using
//! Khronos Vulkan 1.3 (`synchronization2` enabled) + `VK_KHR_video_queue` +
//! `VK_KHR_video_decode_queue` + `VK_KHR_video_decode_h264` /
//! `VK_KHR_video_decode_av1`:
//! - Chains `VkVideoDecodeCapabilitiesKHR` and the codec capabilities struct
//!   (`VkVideoDecodeH264CapabilitiesKHR` / `VkVideoDecodeAV1CapabilitiesKHR`)
//!   when querying capabilities per `VUID-vkGetPhysicalDeviceVideoCapabilitiesKHR-pVideoProfile-07183`.
//! - Uses Vulkan 1.3 Synchronization2 (`vkCmdPipelineBarrier2` and
//!   `vkQueueSubmit2`) with explicit `VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR`
//!   and `VK_ACCESS_2_VIDEO_DECODE_WRITE_BIT_KHR` dependencies before transfer
//!   readback on both single-queue and split-queue topologies.
//! - On split-queue topologies (where the decode queue family lacks
//!   `VK_QUEUE_TRANSFER_BIT`), performs full exclusive queue-family ownership
//!   release/acquire transfers across decode and transfer queues chained by
//!   binary semaphores (`decode_done_sem` and `transfer_done_sem`).
//! - Supports both `DPB_AND_OUTPUT_COINCIDE` and `DPB_AND_OUTPUT_DISTINCT`
//!   (plus distinct output for AV1 frames with `apply_grain` enabled) with
//!   `VK_IMAGE_TILING_OPTIMAL` NV12 (8-bit) and P010 (10-bit) images copied
//!   into a host-visible staging buffer via `vkCmdCopyImageToBuffer`.
//! - Implements full H.264 slice-only Annex-B submission with multi-reference
//!   DPB + POC tracking AND full AV1 sequence/frame/tile submission with
//!   8-slot reference buffer tracking and `show_existing_frame` readback.

use super::*;
#[allow(unused_imports)]
pub use crate::vulkan_video::{
    unpack_2plane_16_to_yuv, unpack_2plane_8_to_yuv, unpack_3plane_to_yuv, unpack_mono_to_yuv,
    unpack_nv12_to_yuv420p, unpack_p010_to_yuv420p, unpack_p012_to_yuv420p, DecodedPicture,
};
use crate::vulkan_video::av1::{
    Av1DecodeParser, Av1DecodeSequence, Av1ParsedFrame, StdVideoDecodeAV1PictureInfoFlags,
    StdVideoDecodeAV1ReferenceInfo, VkVideoDecodeAV1CapabilitiesKHR,
    VkVideoDecodeAV1DpbSlotInfoKHR, VkVideoDecodeAV1PictureInfoKHR,
    VkVideoDecodeAV1ProfileInfoKHR, VkVideoDecodeAV1SessionParametersCreateInfoKHR,
    STD_VIDEO_AV1_FRAME_TYPE_KEY, STD_VIDEO_AV1_NUM_REF_FRAMES,
    STD_VIDEO_AV1_PROFILE_PROFESSIONAL, STD_VIDEO_AV1_REFS_PER_FRAME,
    VK_MAX_VIDEO_AV1_REFERENCES_PER_FRAME,
};
use crate::vulkan_video::h264::{
    parse_slice_header_with_state, H264ParameterSets, H264PocState,
    StdVideoDecodeH264PictureInfo, StdVideoDecodeH264PictureInfoFlags,
    StdVideoDecodeH264ReferenceInfo, StdVideoDecodeH264ReferenceInfoFlags,
    StdVideoH264PictureParameterSet, StdVideoH264SequenceParameterSet,
};
use std::ffi::CString;

/// The structure the H.264 decode profile carries.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoDecodeH264ProfileInfoKHR {
    /// The structure type.
    pub s_type: u32,
    /// The next structure in the chain.
    pub p_next: *const c_void,
    /// The profile of the stream (`StdVideoH264ProfileIdc`).
    pub std_profile_idc: u32,
    /// Picture layout (`VK_VIDEO_DECODE_H264_PICTURE_LAYOUT_PROGRESSIVE_KHR = 0`).
    pub picture_layout: u32,
}

/// The structure the H.264 decode operation carries.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoDecodeH264PictureInfoKHR {
    /// The structure type.
    pub s_type: u32,
    /// The next structure in the chain.
    pub p_next: *const c_void,
    /// The picture information.
    pub p_std_picture_info: *const StdVideoDecodeH264PictureInfo,
    /// The number of slices the access unit holds.
    pub slice_count: u32,
    /// The byte offset of every slice in the bitstream buffer.
    pub p_slice_offsets: *const u32,
}

/// The structure one H.264 decode slot carries.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoDecodeH264DpbSlotInfoKHR {
    /// The structure type.
    pub s_type: u32,
    /// The next structure in the chain.
    pub p_next: *const c_void,
    /// The reference information.
    pub p_std_reference_info: *const StdVideoDecodeH264ReferenceInfo,
}

/// The parameter sets an H.264 decode session carries.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoDecodeH264SessionParametersAddInfoKHR {
    /// The structure type.
    pub s_type: u32,
    /// The next structure in the chain.
    pub p_next: *const c_void,
    /// The number of sequence parameter sets.
    pub std_sps_count: u32,
    /// The sequence parameter sets.
    pub p_std_spss: *const StdVideoH264SequenceParameterSet,
    /// The number of picture parameter sets.
    pub std_pps_count: u32,
    /// The picture parameter sets.
    pub p_std_ppss: *const StdVideoH264PictureParameterSet,
}

/// The parameter sets an H.264 decode session is created with.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoDecodeH264SessionParametersCreateInfoKHR {
    /// The structure type.
    pub s_type: u32,
    /// The next structure in the chain.
    pub p_next: *const c_void,
    /// The largest number of sequence parameter sets the session carries.
    pub max_std_sps_count: u32,
    /// The largest number of picture parameter sets the session carries.
    pub max_std_pps_count: u32,
    /// The parameter sets themselves.
    pub p_parameters_add_info: *const VkVideoDecodeH264SessionParametersAddInfoKHR,
}

/// The structure the decode operation carries.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoDecodeInfoKHR {
    /// The structure type.
    pub s_type: u32,
    /// The next structure in the chain.
    pub p_next: *const c_void,
    /// Reserved for future use.
    pub flags: u32,
    /// The buffer the compressed bitstream is read from.
    pub src_buffer: u64,
    /// The offset the compressed bitstream starts at.
    pub src_buffer_offset: u64,
    /// The length of the compressed bitstream.
    pub src_buffer_range: u64,
    /// The picture resource the picture is written to.
    pub dst_picture_resource: VkVideoPictureResourceInfoKHR,
    /// The slot the picture is written to.
    pub p_setup_reference_slot: *const VkVideoReferenceSlotInfoKHR,
    /// The number of reference slots the picture uses.
    pub reference_slot_count: u32,
    /// The reference slots the picture uses.
    pub p_reference_slots: *const VkVideoReferenceSlotInfoKHR,
}

/// The structure the decode usage carries.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoDecodeUsageInfoKHR {
    /// The structure type.
    pub s_type: u32,
    /// The next structure in the chain.
    pub p_next: *const c_void,
    /// The ways the decoded pictures are used.
    pub video_usage_hints: u32,
}

/// The decode usage that keeps the pictures for further processing.
pub const VK_VIDEO_DECODE_USAGE_TRANSCODING_BIT_KHR: u32 = 0x0000_0001;
/// The structure type of the H.264 decode profile.
pub const VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_PROFILE_INFO_KHR: u32 = 1_000_040_003;
/// The structure type of the H.264 decode picture information.
pub const VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_PICTURE_INFO_KHR: u32 = 1_000_040_001;
/// The structure type of the H.264 decode slot information.
pub const VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_DPB_SLOT_INFO_KHR: u32 = 1_000_040_006;
/// The structure type of the H.264 decode session parameters.
pub const VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_SESSION_PARAMETERS_CREATE_INFO_KHR: u32 =
    1_000_040_004;
/// The structure type of the H.264 decode session parameter sets.
pub const VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_SESSION_PARAMETERS_ADD_INFO_KHR: u32 = 1_000_040_005;
/// The structure type of the decode operation.
pub const VK_STRUCTURE_TYPE_VIDEO_DECODE_INFO_KHR: u32 = 1_000_024_000;
/// The structure type of the decode usage.
pub const VK_STRUCTURE_TYPE_VIDEO_DECODE_USAGE_INFO_KHR: u32 = 1_000_024_002;
/// The image usage a decoded picture carries.
pub const VK_IMAGE_USAGE_VIDEO_DECODE_DST_BIT_KHR: u32 = 0x0000_0400;
/// The image usage a decoded picture buffer carries.
pub const VK_IMAGE_USAGE_VIDEO_DECODE_DPB_BIT_KHR: u32 = 0x0000_1000;
/// The buffer usage a compressed bitstream carries.
pub const VK_BUFFER_USAGE_VIDEO_DECODE_SRC_BIT_KHR: u32 = 0x0000_2000;

/// Raw `VkPhysicalDeviceProperties` buffer (`sizeof == 824`, `deviceName` at offset 20).
#[repr(C, align(8))]
struct VkPhysicalDevicePropertiesRaw {
    bytes: [u8; 824],
}

impl VkPhysicalDevicePropertiesRaw {
    fn device_name(&self) -> String {
        let name_bytes = &self.bytes[20..276];
        let end = name_bytes.iter().position(|&b| b == 0).unwrap_or(name_bytes.len());
        String::from_utf8_lossy(&name_bytes[..end]).into_owned()
    }
}

/// Raw `VkPhysicalDeviceProperties2` wrapper (`sizeof == 840` on 64-bit) used to
/// chain `VkPhysicalDeviceDriverProperties` for driver quirk detection.
#[repr(C)]
struct VkPhysicalDeviceProperties2Raw {
    s_type: u32,
    p_next: *mut c_void,
    properties: VkPhysicalDevicePropertiesRaw,
}

/// Extract ONLY VCL H.264 slice NAL units (NAL types 1 and 5) from an AVCC or
/// Annex-B access unit, omitting SPS/PPS/SEI/AUD/filler per Vulkan Video
/// decode requirements, and record each slice's byte offset in the resulting
/// Annex-B buffer.
///
/// Returns `(bitstream_bytes, slice_offsets, first_slice_nal_bytes)`.
pub fn extract_slice_only_bitstream(sample: &[u8]) -> Result<(Vec<u8>, Vec<u32>, Vec<u8>), String> {
    let mut raw_nalus: Vec<&[u8]> = Vec::new();
    let mut at = 0usize;
    let mut valid_avcc = false;
    while at + 4 <= sample.len() {
        let length = u32::from_be_bytes([
            sample[at],
            sample[at + 1],
            sample[at + 2],
            sample[at + 3],
        ]) as usize;
        if length == 0 || at + 4 + length > sample.len() {
            break;
        }
        raw_nalus.push(&sample[at + 4..at + 4 + length]);
        at += 4 + length;
        valid_avcc = true;
    }
    if !valid_avcc || at != sample.len() {
        raw_nalus = crate::h264_annexb::split_annex_b_nalus(sample);
    }

    let mut bitstream = Vec::with_capacity(sample.len() + 16);
    let mut slice_offsets = Vec::new();
    let mut first_slice: Option<Vec<u8>> = None;

    for unit in raw_nalus {
        if unit.is_empty() {
            continue;
        }
        let nal_type = unit[0] & 0x1F;
        if nal_type != 1 && nal_type != 5 {
            continue;
        }
        let offset = u32::try_from(bitstream.len())
            .map_err(|_| "H.264 slice bitstream exceeds u32 offset range".to_string())?;
        slice_offsets.push(offset);
        bitstream.extend_from_slice(&[0, 0, 0, 1]);
        bitstream.extend_from_slice(unit);
        if first_slice.is_none() {
            first_slice = Some(unit.to_vec());
        }
    }

    let first = first_slice.ok_or_else(|| "The access unit carries no H.264 slice".to_string())?;
    Ok((bitstream, slice_offsets, first))
}

/// Active decoded picture reference held in a Vulkan DPB slot (H.264).
#[derive(Clone, Copy, Debug)]
struct ActiveDpbRef {
    slot: usize,
    frame_num: u16,
    pic_order_cnt: [i32; 2],
    field_pic_flag: bool,
    bottom_field_flag: bool,
}

/// Per-session AV1 DPB & parser state owned by `VulkanVideoDecoder`.
struct Av1DecodeState {
    parser: Av1DecodeParser,
    /// Raw OBU bytes of the `StdVideoAV1SequenceHeader` currently bound into
    /// `VulkanVideoDecoder::session_params`. When an in-band
    /// `OBU_SEQUENCE_HEADER` differs from `av1C` extradata (as SVT-AV1 emits),
    /// `session_params` is rebuilt before decoding the new sequence.
    active_seq_obu: Vec<u8>,
    /// Sequence profile bound to the open Vulkan Video session (`0/1/2`).
    session_profile: u32,
    /// Whether the Vulkan decode session was created with `film_grain_support`.
    film_grain_enabled: bool,
    /// Maps each of the 8 AV1 logical reference buffers to its Vulkan DPB slot.
    ref_dpb_map: [Option<usize>; STD_VIDEO_AV1_NUM_REF_FRAMES],
    /// Per Vulkan DPB slot reference descriptor (`StdVideoDecodeAV1ReferenceInfo`).
    slot_ref_info: Vec<Option<StdVideoDecodeAV1ReferenceInfo>>,
    /// Per Vulkan DPB slot decoded picture cache (used for `show_existing_frame`
    /// when `DPB_AND_OUTPUT_DISTINCT` prevents copying directly from DPB images).
    slot_cached_pic: Vec<Option<DecodedPicture>>,
    /// Per Vulkan DPB slot coded dimensions (for `show_existing_frame` readback).
    slot_extent: Vec<(u32, u32)>,
}

impl Av1DecodeState {
    /// Resolve the Vulkan DPB slot, coded extent, and optional distinct-mode
    /// cached picture for a `show_existing_frame` directive.
    fn resolve_show_existing(
        &self,
        frame_to_show_map_idx: usize,
    ) -> Result<(usize, u32, u32, Option<DecodedPicture>), String> {
        let Some(slot) = self.ref_dpb_map[frame_to_show_map_idx] else {
            return Err(format!(
                "AV1 show_existing_frame references unmapped DPB slot {frame_to_show_map_idx}"
            ));
        };
        let (w, h) = self.slot_extent[slot];
        Ok((slot, w, h, self.slot_cached_pic[slot].clone()))
    }

    /// Apply AV1 §5.9.2 / §7.20 reference-buffer refresh after displaying a
    /// `show_existing_frame`: when `refresh_key_frame` is true, all eight AV1
    /// logical reference slots (`0..8`) are mapped to `dpb_slot` and stale
    /// per-slot metadata on unreferenced DPB slots is cleared.
    ///
    /// `VulkanVideoDecoder::dpb_slot_active` is intentionally left untouched
    /// because those DPB slots remain active inside `VkVideoSessionKHR` until
    /// overwritten or reset.
    fn commit_show_existing(&mut self, dpb_slot: usize, refresh_key_frame: bool) {
        if !refresh_key_frame {
            return;
        }
        self.ref_dpb_map = [Some(dpb_slot); STD_VIDEO_AV1_NUM_REF_FRAMES];
        for s in 0..self.slot_ref_info.len() {
            if s != dpb_slot {
                self.slot_ref_info[s] = None;
                self.slot_cached_pic[s] = None;
            }
        }
    }
}

/// The handles the decoder owns.
pub struct VulkanVideoDecoder {
    device: P,
    instance: P,
    queue: P,
    transfer_queue: P,
    decode_q_family: u32,
    transfer_q_family: u32,
    cmd_pool: u64,
    cmd_buf: P,
    reacquire_cmd_buf: P,
    transfer_cmd_pool: u64,
    transfer_cmd_buf: P,
    fence: u64,
    transfer_fence: u64,
    reacquire_fence: u64,
    decode_done_sem: u64,
    transfer_done_sem: u64,
    session: u64,
    session_params: u64,
    session_mems: Vec<u64>,
    src_buf: u64,
    src_mem: u64,
    src_size: u64,
    staging_buf: u64,
    staging_mem: u64,
    staging_size: u64,
    dpb_imgs: Vec<u64>,
    dpb_mems: Vec<u64>,
    dpb_views: Vec<u64>,
    dpb_layout_ready: Vec<bool>,
    dpb_slot_active: Vec<bool>,
    layered_dpb: bool,
    dpb_slot_count: usize,
    dst_img: u64,
    dst_mem: u64,
    dst_view: u64,
    dst_layout_ready: bool,
    coincide: bool,
    format_spec: VulkanDecodeFormatSpec,
    quirk_av1_offset: bool,
    width: u32,
    height: u32,
    min_bitstream_size_align: u64,
    max_active_refs: usize,
    codec: VideoCodec,
    device_name: String,
    session_initialized: bool,
    next_dpb_cursor: usize,
    active_refs: Vec<ActiveDpbRef>,
    poc_state: H264PocState,
    av1: Option<Av1DecodeState>,
    fns: DecodeFns,
    destroy: DestroyFns,
}

// SAFETY: Vulkan Video session, command buffers, semaphores, and mapped
// resources are exclusively owned by one decoder instance.
unsafe impl Send for VulkanVideoDecoder {}

/// The entry points the decoder calls for every picture.
struct DecodeFns {
    create_vsp: FnCreateVideoParams,
    cmd_begin_video: FnCmdBeginVideo,
    cmd_control_video: FnCmdControlVideo,
    cmd_decode_video: FnCmdDecodeVideo,
    cmd_end_video: FnCmdEndVideo,
    cmd_pipeline_barrier2: FnCmdPipelineBarrier2,
    cmd_copy_image_to_buffer: FnCmdCopyImageToBuffer,
    reset_fences: FnResetFences,
    reset_cmd_buf: FnResetCmdBuf,
    begin_cmd_buf: FnBeginCmdBuf,
    end_cmd_buf: FnEndCmdBuf,
    queue_submit2: FnQueueSubmit2,
    wait_for_fences: FnWaitForFences,
    map_mem: FnMapMem,
    unmap_mem: FnUnmapMem,
}

/// The entry points the decoder releases its handles with.
struct DestroyFns {
    destroy_instance: FnDestroyInstance,
    destroy_device: FnDestroyDevice,
    destroy_cmd_pool: FnDestroyCmdPool,
    destroy_fence: FnDestroyFence,
    destroy_semaphore: FnDestroySemaphore,
    destroy_buffer: FnDestroyBuffer,
    free_mem: FnFreeMem,
    destroy_image: FnDestroyImage,
    destroy_image_view: FnDestroyImageView,
    destroy_video_session: FnDestroyVideoSession,
    destroy_video_params: FnDestroyVideoParams,
}

fn align_up_u64(value: u64, align: u64) -> u64 {
    let a = align.max(1);
    let rem = value % a;
    if rem == 0 { value } else { value + (a - rem) }
}

fn align_up_u32(value: u32, align: u32) -> u32 {
    let a = align.max(1);
    let rem = value % a;
    if rem == 0 { value } else { value.saturating_add(a - rem) }
}

/// Shared Vulkan instance/device/session bootstrap used by both H.264 and AV1 decode.
struct SelectedDecodeDevice {
    instance: P,
    destroy_instance: FnDestroyInstance,
    get_mem_props: FnGetMemProps,
    create_device: FnCreateDevice,
    get_dev_proc: FnGetDevProc,
    phys_dev: P,
    device_name: String,
    decode_q_family: u32,
    transfer_q_family: u32,
    caps: VkVideoCapabilitiesKHR,
    dec_caps: VkVideoDecodeCapabilitiesKHR,
    accepted_h264_prof: u32,
    format_spec: VulkanDecodeFormatSpec,
    film_grain_enabled: bool,
    quirk_av1_offset: bool,
}

enum DecodeProfileSetup<'a> {
    H264 { std_profile_idc: u32 },
    Av1 { seq: &'a Av1DecodeSequence },
}

fn select_decode_device(
    width: u32,
    height: u32,
    candidates: &[VulkanDecodeFormatSpec],
    setup: DecodeProfileSetup<'_>,
) -> Result<SelectedDecodeDevice, String> {
    let Some(&primary_spec) = candidates.first() else {
        return Err("No candidate Vulkan Video pixel formats for decode".into());
    };
    let lib = vk_open().ok_or("libvulkan.so.1 not present")?;
    let get_inst_sym =
        vk_sym(lib, "vkGetInstanceProcAddr").ok_or("Missing vkGetInstanceProcAddr")?;
    let create_inst_sym = vk_sym(lib, "vkCreateInstance").ok_or("Missing vkCreateInstance")?;
    let get_inst: FnGetInstProc = unsafe { std::mem::transmute(get_inst_sym) };
    let create_inst: FnCreateInstance = unsafe { std::mem::transmute(create_inst_sym) };

    let app_name = CString::new("DiscLibrary").unwrap();
    let app_info = VkApplicationInfo {
        s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
        p_next: null(),
        p_application_name: app_name.as_ptr(),
        application_version: 1,
        p_engine_name: app_name.as_ptr(),
        engine_version: 1,
        api_version: VK_API_VERSION_1_3,
    };
    let inst_ci = VkInstanceCreateInfo {
        s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        p_next: null(),
        flags: 0,
        p_application_info: &app_info,
        enabled_layer_count: 0,
        pp_enabled_layer_names: null(),
        enabled_extension_count: 0,
        pp_enabled_extension_names: null(),
    };
    let mut instance = null_mut();
    let inst_res = unsafe { create_inst(&inst_ci, null_mut(), &mut instance) };
    if inst_res != VK_SUCCESS || instance.is_null() {
        return Err(format!("vkCreateInstance(1.3) failed (VkResult={inst_res})"));
    }

    let destroy_name = CString::new("vkDestroyInstance").unwrap();
    let destroy_p = unsafe { get_inst(instance, destroy_name.as_ptr()) };
    if destroy_p.is_null() {
        return Err("Missing vkDestroyInstance".into());
    }
    let destroy_instance: FnDestroyInstance = unsafe { std::mem::transmute(destroy_p) };

    macro_rules! inst_fn {
        ($name:literal, $ty:ty) => {{
            let cname = CString::new($name).unwrap();
            let p = unsafe { get_inst(instance, cname.as_ptr()) };
            if p.is_null() {
                unsafe { destroy_instance(instance, null_mut()) };
                return Err(format!("Missing Vulkan instance symbol {}", $name));
            }
            unsafe { std::mem::transmute::<P, $ty>(p) }
        }};
    }
    let enum_phys: FnEnumPhysDevs = inst_fn!("vkEnumeratePhysicalDevices", FnEnumPhysDevs);
    let get_phys_props: FnGetPhysDevProps =
        inst_fn!("vkGetPhysicalDeviceProperties", FnGetPhysDevProps);
    let get_phys_props2_p =
        unsafe { get_inst(instance, c"vkGetPhysicalDeviceProperties2".as_ptr()) };
    let get_phys_props2: Option<FnGetPhysDevProps2> = (!get_phys_props2_p.is_null())
        .then(|| unsafe { std::mem::transmute(get_phys_props2_p) });
    let enum_dev_exts: FnEnumDevExts =
        inst_fn!("vkEnumerateDeviceExtensionProperties", FnEnumDevExts);
    let get_qf2: FnGetQueueFamilies2 = inst_fn!(
        "vkGetPhysicalDeviceQueueFamilyProperties2",
        FnGetQueueFamilies2
    );
    let get_mem_props: FnGetMemProps =
        inst_fn!("vkGetPhysicalDeviceMemoryProperties", FnGetMemProps);
    let create_device: FnCreateDevice = inst_fn!("vkCreateDevice", FnCreateDevice);
    let get_dev_proc: FnGetDevProc = inst_fn!("vkGetDeviceProcAddr", FnGetDevProc);
    let get_video_caps_p =
        unsafe { get_inst(instance, c"vkGetPhysicalDeviceVideoCapabilitiesKHR".as_ptr()) };
    if get_video_caps_p.is_null() {
        unsafe { destroy_instance(instance, null_mut()) };
        return Err("Vulkan driver does not expose vkGetPhysicalDeviceVideoCapabilitiesKHR".into());
    }
    let get_video_caps: FnGetVideoCaps = unsafe { std::mem::transmute(get_video_caps_p) };
    let get_video_fmt_props_p =
        unsafe { get_inst(instance, c"vkGetPhysicalDeviceVideoFormatPropertiesKHR".as_ptr()) };
    let get_video_fmt_props: Option<FnGetVideoFormatProps> = (!get_video_fmt_props_p.is_null())
        .then(|| unsafe { std::mem::transmute(get_video_fmt_props_p) });

    let (required_codec_ext, required_op_bit) = match setup {
        DecodeProfileSetup::H264 { .. } => (
            "VK_KHR_video_decode_h264",
            VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR,
        ),
        DecodeProfileSetup::Av1 { .. } => (
            "VK_KHR_video_decode_av1",
            VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR,
        ),
    };
    let usage_info = VkVideoDecodeUsageInfoKHR {
        s_type: VK_STRUCTURE_TYPE_VIDEO_DECODE_USAGE_INFO_KHR,
        p_next: null(),
        video_usage_hints: VK_VIDEO_DECODE_USAGE_TRANSCODING_BIT_KHR,
    };

    let mut dev_count = 0u32;
    let _ = unsafe { enum_phys(instance, &mut dev_count, null_mut()) };
    if dev_count == 0 {
        unsafe { destroy_instance(instance, null_mut()) };
        return Err("No Vulkan physical devices available".into());
    }
    let mut phys_devs = vec![null_mut(); dev_count as usize];
    let enum_res = unsafe { enum_phys(instance, &mut dev_count, phys_devs.as_mut_ptr()) };
    if enum_res != VK_SUCCESS {
        unsafe { destroy_instance(instance, null_mut()) };
        return Err(format!("vkEnumeratePhysicalDevices failed (VkResult={enum_res})"));
    }

    let mut reasons: Vec<String> = Vec::new();
    for &pd in &phys_devs {
        let mut quirk_av1_offset = false;
        let dev_name = if let Some(get_props2) = get_phys_props2 {
            let mut driver_props: VkPhysicalDeviceDriverProperties = unsafe { std::mem::zeroed() };
            driver_props.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
            let mut props2 = VkPhysicalDeviceProperties2Raw {
                s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                p_next: (&mut driver_props as *mut VkPhysicalDeviceDriverProperties).cast(),
                properties: VkPhysicalDevicePropertiesRaw { bytes: [0u8; 824] },
            };
            unsafe { get_props2(pd, (&mut props2 as *mut VkPhysicalDeviceProperties2Raw).cast()) };
            quirk_av1_offset = nvidia_av1_order_hint_offset_quirk(
                driver_props.driver_id,
                driver_props.conformance_version,
            );
            props2.properties.device_name()
        } else {
            let mut raw_props = VkPhysicalDevicePropertiesRaw { bytes: [0u8; 824] };
            unsafe {
                get_phys_props(
                    pd,
                    (&mut raw_props as *mut VkPhysicalDevicePropertiesRaw).cast(),
                );
            }
            raw_props.device_name()
        };

        let mut ext_count = 0u32;
        if unsafe { enum_dev_exts(pd, null(), &mut ext_count, null_mut()) } != VK_SUCCESS
            || ext_count == 0
        {
            continue;
        }
        let mut exts = vec![
            VkExtensionProperties {
                extension_name: [0; 256],
                spec_version: 0,
            };
            ext_count as usize
        ];
        if unsafe { enum_dev_exts(pd, null(), &mut ext_count, exts.as_mut_ptr()) } != VK_SUCCESS {
            continue;
        }
        let has_ext = |want: &str| {
            exts.iter().any(|e| {
                let end = e.extension_name.iter().position(|&b| b == 0).unwrap_or(256);
                std::str::from_utf8(&e.extension_name[..end]).ok() == Some(want)
            })
        };
        if !has_ext("VK_KHR_video_queue")
            || !has_ext("VK_KHR_video_decode_queue")
            || !has_ext(required_codec_ext)
        {
            reasons.push(format!("{dev_name}: missing {required_codec_ext} extensions"));
            continue;
        }

        let mut qf_count = 0u32;
        unsafe { get_qf2(pd, &mut qf_count, null_mut()) };
        if qf_count == 0 {
            continue;
        }
        let video = vec![
            VkQueueFamilyVideoPropertiesKHR {
                s_type: VK_STRUCTURE_TYPE_QUEUE_FAMILY_VIDEO_PROPERTIES_KHR,
                p_next: null_mut(),
                video_codec_operations: 0,
            };
            qf_count as usize
        ];
        let mut families = vec![
            VkQueueFamilyProperties2KHR {
                s_type: VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2,
                p_next: null_mut(),
                queue_family_properties: VkQueueFamilyProperties {
                    queue_flags: 0,
                    queue_count: 0,
                    timestamp_valid_bits: 0,
                    min_image_transfer_granularity: VkExtent3D {
                        width: 0,
                        height: 0,
                        depth: 0,
                    },
                },
            };
            qf_count as usize
        ];
        for idx in 0..qf_count as usize {
            families[idx].p_next = (&video[idx] as *const VkQueueFamilyVideoPropertiesKHR)
                .cast::<c_void>()
                .cast_mut();
        }
        unsafe { get_qf2(pd, &mut qf_count, families.as_mut_ptr()) };

        let Some(decode_qf) = families.iter().zip(video.iter()).position(|(f, v)| {
            (f.queue_family_properties.queue_flags & VK_QUEUE_VIDEO_DECODE_BIT_KHR) != 0
                && (v.video_codec_operations & required_op_bit) != 0
                && f.queue_family_properties.queue_count > 0
        }) else {
            reasons.push(format!(
                "{dev_name}: no queue family exposes {required_codec_ext} decode operation"
            ));
            continue;
        };
        let decode_has_transfer = (families[decode_qf].queue_family_properties.queue_flags
            & VK_QUEUE_TRANSFER_BIT)
            != 0;
        let transfer_qf = if decode_has_transfer {
            decode_qf
        } else if let Some(tq) = families.iter().position(|f| {
            (f.queue_family_properties.queue_flags
                & (VK_QUEUE_TRANSFER_BIT | VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT))
                != 0
                && f.queue_family_properties.queue_count > 0
        }) {
            tq
        } else {
            reasons.push(format!("{dev_name}: no transfer-capable queue family"));
            continue;
        };

        let cap_result: Option<(
            VkVideoCapabilitiesKHR,
            VkVideoDecodeCapabilitiesKHR,
            u32,
            bool,
            VulkanDecodeFormatSpec,
        )> = match setup {
            DecodeProfileSetup::H264 { std_profile_idc } => {
                let mut try_profiles = vec![std_profile_idc];
                if std_profile_idc == 66 {
                    try_profiles.push(77);
                }
                let mut found = None;
                let mut last_vk_err = VK_SUCCESS;
                for &prof_idc in &try_profiles {
                    let try_h264_prof = VkVideoDecodeH264ProfileInfoKHR {
                        s_type: VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_PROFILE_INFO_KHR,
                        p_next: (&usage_info as *const VkVideoDecodeUsageInfoKHR).cast(),
                        std_profile_idc: prof_idc,
                        picture_layout: 0,
                    };
                    let try_profile = VkVideoProfileInfoKHR {
                        s_type: VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR,
                        p_next: (&try_h264_prof as *const VkVideoDecodeH264ProfileInfoKHR).cast(),
                        video_codec_operation: VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR,
                        chroma_subsampling: primary_spec.chroma_subsampling_bit,
                        luma_bit_depth: primary_spec.bit_depth_bit,
                        chroma_bit_depth: primary_spec.bit_depth_bit,
                    };
                    let mut h264_caps: VkVideoDecodeH264CapabilitiesKHR =
                        unsafe { std::mem::zeroed() };
                    h264_caps.s_type = VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_CAPABILITIES_KHR;
                    let mut dec_caps: VkVideoDecodeCapabilitiesKHR = unsafe { std::mem::zeroed() };
                    dec_caps.s_type = VK_STRUCTURE_TYPE_VIDEO_DECODE_CAPABILITIES_KHR;
                    dec_caps.p_next =
                        (&mut h264_caps as *mut VkVideoDecodeH264CapabilitiesKHR).cast();
                    let mut caps: VkVideoCapabilitiesKHR = unsafe { std::mem::zeroed() };
                    caps.s_type = VK_STRUCTURE_TYPE_VIDEO_CAPABILITIES_KHR;
                    caps.p_next = (&mut dec_caps as *mut VkVideoDecodeCapabilitiesKHR).cast();
                    let res = unsafe { get_video_caps(pd, &try_profile, &mut caps) };
                    if res == VK_SUCCESS {
                        if let Some(chosen_spec) = select_supported_video_format(
                            get_video_fmt_props,
                            pd,
                            &try_profile,
                            &dec_caps,
                            candidates,
                        ) {
                            found = Some((caps, dec_caps, prof_idc, false, chosen_spec));
                            break;
                        }
                    } else {
                        last_vk_err = res;
                    }
                }
                if found.is_none() {
                    reasons.push(format!(
                        "{dev_name}: vkGetPhysicalDeviceVideoCapabilitiesKHR(H.264 profile {std_profile_idc}) failed (VkResult={last_vk_err})"
                    ));
                }
                found
            }
            DecodeProfileSetup::Av1 { seq } => {
                let wants_grain = seq.header.sequence_header.flags.get(
                    crate::vulkan_video::av1::StdVideoAV1SequenceHeaderFlags::FILM_GRAIN_PARAMS_PRESENT,
                );
                let fg_attempts: &[bool] = if wants_grain { &[true, false] } else { &[false] };
                let mut found = None;
                let mut last_vk_err = VK_SUCCESS;
                for &fg_on in fg_attempts {
                    let av1_prof = VkVideoDecodeAV1ProfileInfoKHR {
                        s_type: VK_STRUCTURE_TYPE_VIDEO_DECODE_AV1_PROFILE_INFO_KHR,
                        p_next: (&usage_info as *const VkVideoDecodeUsageInfoKHR).cast(),
                        std_profile: seq.header.sequence_header.seq_profile,
                        film_grain_support: u32::from(fg_on),
                    };
                    let try_profile = VkVideoProfileInfoKHR {
                        s_type: VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR,
                        p_next: (&av1_prof as *const VkVideoDecodeAV1ProfileInfoKHR).cast(),
                        video_codec_operation: VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR,
                        chroma_subsampling: primary_spec.chroma_subsampling_bit,
                        luma_bit_depth: primary_spec.bit_depth_bit,
                        chroma_bit_depth: if primary_spec.mono_chrome {
                            0
                        } else {
                            primary_spec.bit_depth_bit
                        },
                    };
                    let mut av1_caps: VkVideoDecodeAV1CapabilitiesKHR =
                        unsafe { std::mem::zeroed() };
                    av1_caps.s_type = VK_STRUCTURE_TYPE_VIDEO_DECODE_AV1_CAPABILITIES_KHR;
                    let mut dec_caps: VkVideoDecodeCapabilitiesKHR = unsafe { std::mem::zeroed() };
                    dec_caps.s_type = VK_STRUCTURE_TYPE_VIDEO_DECODE_CAPABILITIES_KHR;
                    dec_caps.p_next =
                        (&mut av1_caps as *mut VkVideoDecodeAV1CapabilitiesKHR).cast();
                    let mut caps: VkVideoCapabilitiesKHR = unsafe { std::mem::zeroed() };
                    caps.s_type = VK_STRUCTURE_TYPE_VIDEO_CAPABILITIES_KHR;
                    caps.p_next = (&mut dec_caps as *mut VkVideoDecodeCapabilitiesKHR).cast();
                    let res = unsafe { get_video_caps(pd, &try_profile, &mut caps) };
                    if res == VK_SUCCESS {
                        if let Some(chosen_spec) = select_supported_video_format(
                            get_video_fmt_props,
                            pd,
                            &try_profile,
                            &dec_caps,
                            candidates,
                        ) {
                            found = Some((caps, dec_caps, 0, fg_on, chosen_spec));
                            break;
                        }
                    } else {
                        last_vk_err = res;
                    }
                }
                if found.is_none() {
                    reasons.push(format!(
                        "{dev_name}: vkGetPhysicalDeviceVideoCapabilitiesKHR(AV1 profile {}, {}-bit) failed or no matching format (VkResult={last_vk_err})",
                        seq.header.sequence_header.seq_profile,
                        seq.bit_depth
                    ));
                }
                found
            }
        };

        let Some((caps, dec_caps, accepted_h264_prof, film_grain_enabled, format_spec)) =
            cap_result
        else {
            continue;
        };
        if width < caps.min_coded_extent.width
            || height < caps.min_coded_extent.height
            || (caps.max_coded_extent.width > 0 && width > caps.max_coded_extent.width)
            || (caps.max_coded_extent.height > 0 && height > caps.max_coded_extent.height)
        {
            reasons.push(format!(
                "{dev_name}: coded extent {width}x{height} outside driver bounds {}x{}..={}x{}",
                caps.min_coded_extent.width,
                caps.min_coded_extent.height,
                caps.max_coded_extent.width,
                caps.max_coded_extent.height
            ));
            continue;
        }
        return Ok(SelectedDecodeDevice {
            instance,
            destroy_instance,
            get_mem_props,
            create_device,
            get_dev_proc,
            phys_dev: pd,
            device_name: dev_name,
            decode_q_family: decode_qf as u32,
            transfer_q_family: transfer_qf as u32,
            caps,
            dec_caps,
            accepted_h264_prof,
            format_spec,
            film_grain_enabled,
            quirk_av1_offset,
        });
    }

    unsafe { destroy_instance(instance, null_mut()) };
    let detail = if reasons.is_empty() {
        format!("No Vulkan physical device supports {required_codec_ext}")
    } else {
        reasons.join("; ")
    };
    Err(detail)
}

/// Query `vkGetPhysicalDeviceVideoFormatPropertiesKHR` for DPB and DST usages
/// and return the first candidate format advertised by the driver.
fn select_supported_video_format(
    get_fmt: Option<FnGetVideoFormatProps>,
    pd: P,
    profile: &VkVideoProfileInfoKHR,
    dec_caps: &VkVideoDecodeCapabilitiesKHR,
    candidates: &[VulkanDecodeFormatSpec],
) -> Option<VulkanDecodeFormatSpec> {
    let Some(get_fmt) = get_fmt else {
        return candidates.first().copied();
    };
    let prof_list = VkVideoProfileListInfoKHR {
        s_type: VK_STRUCTURE_TYPE_VIDEO_PROFILE_LIST_INFO_KHR,
        p_next: null(),
        profile_count: 1,
        p_profiles: profile,
    };
    let has_distinct =
        (dec_caps.flags & VK_VIDEO_DECODE_CAPABILITY_DPB_AND_OUTPUT_DISTINCT_BIT_KHR) != 0;
    let has_coincide =
        (dec_caps.flags & VK_VIDEO_DECODE_CAPABILITY_DPB_AND_OUTPUT_COINCIDE_BIT_KHR) != 0;
    let query_usage = |usage: u32| -> Option<Vec<u32>> {
        let info = VkPhysicalDeviceVideoFormatInfoKHR {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_FORMAT_INFO_KHR,
            p_next: (&prof_list as *const VkVideoProfileListInfoKHR).cast(),
            image_usage: usage,
        };
        let mut count = 0u32;
        if unsafe { get_fmt(pd, &info, &mut count, null_mut()) } != VK_SUCCESS || count == 0 {
            return None;
        }
        let mut props: Vec<VkVideoFormatPropertiesKHR> = (0..count)
            .map(|_| {
                let mut p: VkVideoFormatPropertiesKHR = unsafe { std::mem::zeroed() };
                p.s_type = VK_STRUCTURE_TYPE_VIDEO_FORMAT_PROPERTIES_KHR;
                p
            })
            .collect();
        if unsafe { get_fmt(pd, &info, &mut count, props.as_mut_ptr()) } != VK_SUCCESS {
            return None;
        }
        Some(props.into_iter().map(|p| p.format).collect())
    };
    if has_distinct {
        let dpb_fmts = query_usage(VK_IMAGE_USAGE_VIDEO_DECODE_DPB_BIT_KHR)?;
        let dst_fmts = query_usage(
            VK_IMAGE_USAGE_VIDEO_DECODE_DST_BIT_KHR | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        )
        .or_else(|| query_usage(VK_IMAGE_USAGE_VIDEO_DECODE_DST_BIT_KHR))?;
        candidates
            .iter()
            .copied()
            .find(|c| dpb_fmts.contains(&c.vk_format) && dst_fmts.contains(&c.vk_format))
    } else if has_coincide {
        let fmts = query_usage(
            VK_IMAGE_USAGE_VIDEO_DECODE_DPB_BIT_KHR
                | VK_IMAGE_USAGE_VIDEO_DECODE_DST_BIT_KHR
                | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        )
        .or_else(|| {
            query_usage(
                VK_IMAGE_USAGE_VIDEO_DECODE_DPB_BIT_KHR | VK_IMAGE_USAGE_VIDEO_DECODE_DST_BIT_KHR,
            )
        })?;
        candidates
            .iter()
            .copied()
            .find(|c| fmts.contains(&c.vk_format))
    } else {
        candidates.first().copied()
    }
}

impl VulkanVideoDecoder {
    /// Open a hardware decoder for H.264 on a Vulkan Video physical device.
    ///
    /// For AV1 streams, call [`VulkanVideoDecoder::open_av1`] with the parsed
    /// [`Av1DecodeSequence`].
    pub fn open(
        codec: VideoCodec,
        width: u32,
        height: u32,
        sets: &H264ParameterSets,
    ) -> Result<Self, String> {
        if codec == VideoCodec::Av1 {
            return Err(
                "Use VulkanVideoDecoder::open_av1(sequence) to open an AV1 hardware decode session"
                    .into(),
            );
        }
        if codec != VideoCodec::H264 {
            return Err(format!(
                "Vulkan Video hardware decoder does not implement {:?} (H.264 and AV1 supported)",
                codec
            ));
        }
        if width < 16 || height < 16 || width % 2 != 0 || height % 2 != 0 {
            return Err(format!("Invalid Vulkan Video decode dimensions: {width}x{height}"));
        }
        let Some(first_sps) = sets.sequence.first() else {
            return Err("The stream carries no H.264 sequence parameter set".into());
        };
        if sets.picture.is_empty() {
            return Err("The stream carries no H.264 picture parameter set".into());
        }
        if first_sps.chroma_format_idc != 1
            || first_sps.bit_depth_luma_minus8 != 0
            || first_sps.bit_depth_chroma_minus8 != 0
        {
            return Err("Vulkan Video H.264 decoder requires 8-bit 4:2:0 streams".into());
        }
        if !first_sps
            .flags
            .get(crate::vulkan_video::h264::StdVideoH264SpsFlags::FRAME_MBS_ONLY)
        {
            return Err(
                "Vulkan Video H.264 progressive decoder does not accept interlaced/MBAFF streams"
                    .into(),
            );
        }
        if first_sps.flags.get(
            crate::vulkan_video::h264::StdVideoH264SpsFlags::SEQ_SCALING_MATRIX_PRESENT,
        ) || sets.picture.iter().any(|p| {
            p.flags.get(
                crate::vulkan_video::h264::StdVideoH264PpsFlags::PIC_SCALING_MATRIX_PRESENT,
            )
        }) {
            return Err(
                "Vulkan Video H.264 decoder defers custom scaling-matrix streams to software".into(),
            );
        }

        let std_profile_idc = match first_sps.profile_idc {
            66 => 66,
            77 => 77,
            100 => 100,
            _ => 77,
        };
        let candidates = vulkan_decode_candidate_formats(8, true, true, false)?;
        let sel = select_decode_device(
            width,
            height,
            &candidates,
            DecodeProfileSetup::H264 { std_profile_idc },
        )?;
        let usage_info = VkVideoDecodeUsageInfoKHR {
            s_type: VK_STRUCTURE_TYPE_VIDEO_DECODE_USAGE_INFO_KHR,
            p_next: null(),
            video_usage_hints: VK_VIDEO_DECODE_USAGE_TRANSCODING_BIT_KHR,
        };
        let h264_prof = VkVideoDecodeH264ProfileInfoKHR {
            s_type: VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_PROFILE_INFO_KHR,
            p_next: (&usage_info as *const VkVideoDecodeUsageInfoKHR).cast(),
            std_profile_idc: sel.accepted_h264_prof,
            picture_layout: 0,
        };
        let profile = VkVideoProfileInfoKHR {
            s_type: VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR,
            p_next: (&h264_prof as *const VkVideoDecodeH264ProfileInfoKHR).cast(),
            video_codec_operation: VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR,
            chroma_subsampling: sel.format_spec.chroma_subsampling_bit,
            luma_bit_depth: sel.format_spec.bit_depth_bit,
            chroma_bit_depth: sel.format_spec.bit_depth_bit,
        };

        let requested_refs = usize::from(first_sps.max_num_ref_frames).max(1);
        let max_active_refs = requested_refs
            .min(sel.caps.max_active_reference_pictures.max(1) as usize)
            .min(16);
        let max_dpb_slots = (max_active_refs + 1)
            .max(2)
            .min(sel.caps.max_dpb_slots.max(1) as usize)
            .min(17);

        let add_info = VkVideoDecodeH264SessionParametersAddInfoKHR {
            s_type: VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_SESSION_PARAMETERS_ADD_INFO_KHR,
            p_next: null(),
            std_sps_count: sets.sequence.len() as u32,
            p_std_spss: sets.sequence.as_ptr(),
            std_pps_count: sets.picture.len() as u32,
            p_std_ppss: sets.picture.as_ptr(),
        };
        let params_ci = VkVideoDecodeH264SessionParametersCreateInfoKHR {
            s_type: VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_SESSION_PARAMETERS_CREATE_INFO_KHR,
            p_next: null(),
            max_std_sps_count: sets.sequence.len().max(1) as u32,
            max_std_pps_count: sets.picture.len().max(1) as u32,
            p_parameters_add_info: &add_info,
        };

        Self::init_session(
            sel,
            VideoCodec::H264,
            "VK_KHR_video_decode_h264",
            &profile,
            (&params_ci as *const VkVideoDecodeH264SessionParametersCreateInfoKHR).cast(),
            width,
            height,
            false,
            max_active_refs,
            max_dpb_slots,
            None,
        )
    }

    /// Open a hardware decoder for AV1 (`VK_KHR_video_decode_av1`) on a Vulkan
    /// Video physical device. Supports Main (0), High (1), and Professional (2)
    /// profiles at 8/10/12-bit across 4:0:0/4:2:0/4:2:2/4:4:4 whenever the
    /// physical GPU driver advertises capability for that profile and format.
    pub fn open_av1(seq: &Av1DecodeSequence) -> Result<Self, String> {
        let width = seq.width;
        let height = seq.height;
        if width < 16
            || height < 16
            || (seq.subsampling_x && !seq.mono_chrome && width % 2 != 0)
            || (seq.subsampling_y && !seq.mono_chrome && height % 2 != 0)
        {
            return Err(format!(
                "Invalid Vulkan Video AV1 decode dimensions: {width}x{height}"
            ));
        }
        if seq.header.sequence_header.seq_profile > STD_VIDEO_AV1_PROFILE_PROFESSIONAL {
            return Err(format!(
                "Unsupported AV1 profile {}",
                seq.header.sequence_header.seq_profile
            ));
        }
        let candidates = vulkan_decode_candidate_formats(
            seq.bit_depth,
            seq.subsampling_x,
            seq.subsampling_y,
            seq.mono_chrome,
        )?;
        let sel = select_decode_device(width, height, &candidates, DecodeProfileSetup::Av1 { seq })?;
        let film_grain_enabled = sel.film_grain_enabled;
        let usage_info = VkVideoDecodeUsageInfoKHR {
            s_type: VK_STRUCTURE_TYPE_VIDEO_DECODE_USAGE_INFO_KHR,
            p_next: null(),
            video_usage_hints: VK_VIDEO_DECODE_USAGE_TRANSCODING_BIT_KHR,
        };
        let av1_prof = VkVideoDecodeAV1ProfileInfoKHR {
            s_type: VK_STRUCTURE_TYPE_VIDEO_DECODE_AV1_PROFILE_INFO_KHR,
            p_next: (&usage_info as *const VkVideoDecodeUsageInfoKHR).cast(),
            std_profile: seq.header.sequence_header.seq_profile,
            film_grain_support: u32::from(film_grain_enabled),
        };
        let profile = VkVideoProfileInfoKHR {
            s_type: VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR,
            p_next: (&av1_prof as *const VkVideoDecodeAV1ProfileInfoKHR).cast(),
            video_codec_operation: VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR,
            chroma_subsampling: sel.format_spec.chroma_subsampling_bit,
            luma_bit_depth: sel.format_spec.bit_depth_bit,
            chroma_bit_depth: if sel.format_spec.mono_chrome {
                0
            } else {
                sel.format_spec.bit_depth_bit
            },
        };

        let max_active_refs = STD_VIDEO_AV1_REFS_PER_FRAME
            .min(sel.caps.max_active_reference_pictures.max(1) as usize);
        let max_dpb_slots = (STD_VIDEO_AV1_NUM_REF_FRAMES + 1)
            .min(sel.caps.max_dpb_slots.max(1) as usize)
            .max(2);

        let std_seq = seq.header.std_sequence_header();
        let av1_params_ci = VkVideoDecodeAV1SessionParametersCreateInfoKHR {
            s_type: VK_STRUCTURE_TYPE_VIDEO_DECODE_AV1_SESSION_PARAMETERS_CREATE_INFO_KHR,
            p_next: null(),
            p_std_sequence_header: &std_seq,
        };
        let av1_state = Av1DecodeState {
            parser: Av1DecodeParser::new(seq.clone()),
            active_seq_obu: seq.header.obu.clone(),
            session_profile: seq.header.sequence_header.seq_profile,
            film_grain_enabled,
            ref_dpb_map: [None; STD_VIDEO_AV1_NUM_REF_FRAMES],
            slot_ref_info: vec![None; max_dpb_slots],
            slot_cached_pic: vec![None; max_dpb_slots],
            slot_extent: vec![(width, height); max_dpb_slots],
        };

        Self::init_session(
            sel,
            VideoCodec::Av1,
            "VK_KHR_video_decode_av1",
            &profile,
            (&av1_params_ci as *const VkVideoDecodeAV1SessionParametersCreateInfoKHR).cast(),
            width,
            height,
            film_grain_enabled,
            max_active_refs,
            max_dpb_slots,
            Some(av1_state),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn init_session(
        sel: SelectedDecodeDevice,
        codec: VideoCodec,
        codec_ext_name: &str,
        profile: &VkVideoProfileInfoKHR,
        session_params_p_next: *const c_void,
        width: u32,
        height: u32,
        need_distinct_dst_for_grain: bool,
        max_active_refs: usize,
        max_dpb_slots: usize,
        av1_state: Option<Av1DecodeState>,
    ) -> Result<Self, String> {
        let SelectedDecodeDevice {
            instance,
            destroy_instance,
            get_mem_props,
            create_device,
            get_dev_proc,
            phys_dev,
            device_name,
            decode_q_family,
            transfer_q_family,
            caps,
            dec_caps,
            format_spec,
            quirk_av1_offset,
            ..
        } = sel;

        let vk_fmt = format_spec.vk_format;
        let bytes_per_sample = format_spec.bytes_per_sample;
        let priority = 1.0f32;
        let mut queue_cis = vec![VkDeviceQueueCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            p_next: null(),
            flags: 0,
            queue_family_index: decode_q_family,
            queue_count: 1,
            p_queue_priorities: &priority,
        }];
        if transfer_q_family != decode_q_family {
            queue_cis.push(VkDeviceQueueCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                p_next: null(),
                flags: 0,
                queue_family_index: transfer_q_family,
                queue_count: 1,
                p_queue_priorities: &priority,
            });
        }
        let ext_video_queue = CString::new("VK_KHR_video_queue").unwrap();
        let ext_decode_queue = CString::new("VK_KHR_video_decode_queue").unwrap();
        let ext_decode_codec = CString::new(codec_ext_name).unwrap();
        let dev_exts = [
            ext_video_queue.as_ptr(),
            ext_decode_queue.as_ptr(),
            ext_decode_codec.as_ptr(),
        ];
        // Vulkan 1.3 requires `VkPhysicalDeviceSynchronization2Features::synchronization2 = VK_TRUE`
        // to invoke `vkCmdPipelineBarrier2` and `vkQueueSubmit2` with video-decode stages/accesses.
        let mut sync2_features = VkPhysicalDeviceSynchronization2Features {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES,
            p_next: null_mut(),
            synchronization2: 1,
        };
        let dev_ci = VkDeviceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            p_next: (&mut sync2_features as *mut VkPhysicalDeviceSynchronization2Features).cast(),
            flags: 0,
            queue_create_info_count: queue_cis.len() as u32,
            p_queue_create_infos: queue_cis.as_ptr(),
            enabled_layer_count: 0,
            pp_enabled_layer_names: null(),
            enabled_extension_count: dev_exts.len() as u32,
            pp_enabled_extension_names: dev_exts.as_ptr(),
            p_enabled_features: null(),
        };
        let mut device = null_mut();
        let dev_res = unsafe { create_device(phys_dev, &dev_ci, null_mut(), &mut device) };
        if dev_res != VK_SUCCESS || device.is_null() {
            unsafe { destroy_instance(instance, null_mut()) };
            return Err(format!(
                "vkCreateDevice for Vulkan Video {codec:?} decode on {device_name} failed (VkResult={dev_res})"
            ));
        }

        let destroy_dev_name = CString::new("vkDestroyDevice").unwrap();
        let destroy_dev_p = unsafe { get_dev_proc(device, destroy_dev_name.as_ptr()) };
        if destroy_dev_p.is_null() {
            unsafe { destroy_instance(instance, null_mut()) };
            return Err("Missing vkDestroyDevice".into());
        }
        let destroy_device: FnDestroyDevice = unsafe { std::mem::transmute(destroy_dev_p) };

        macro_rules! dev_fn {
            ($name:literal, $ty:ty) => {{
                let cname = CString::new($name).unwrap();
                let p = unsafe { get_dev_proc(device, cname.as_ptr()) };
                if p.is_null() {
                    unsafe {
                        destroy_device(device, null_mut());
                        destroy_instance(instance, null_mut());
                    }
                    return Err(format!("Missing Vulkan device symbol {}", $name));
                }
                unsafe { std::mem::transmute::<P, $ty>(p) }
            }};
        }
        let get_queue: FnGetDeviceQueue = dev_fn!("vkGetDeviceQueue", FnGetDeviceQueue);
        let create_cmd_pool: FnCreateCmdPool = dev_fn!("vkCreateCommandPool", FnCreateCmdPool);
        let alloc_cmd_bufs: FnAllocCmdBufs = dev_fn!("vkAllocateCommandBuffers", FnAllocCmdBufs);
        let create_fence: FnCreateFence = dev_fn!("vkCreateFence", FnCreateFence);
        let create_semaphore: FnCreateSemaphore = dev_fn!("vkCreateSemaphore", FnCreateSemaphore);
        let create_buffer: FnCreateBuffer = dev_fn!("vkCreateBuffer", FnCreateBuffer);
        let get_buf_reqs: FnGetBufMemReqs =
            dev_fn!("vkGetBufferMemoryRequirements", FnGetBufMemReqs);
        let bind_buf_mem: FnBindBufMem = dev_fn!("vkBindBufferMemory", FnBindBufMem);
        let create_image: FnCreateImage = dev_fn!("vkCreateImage", FnCreateImage);
        let get_img_reqs: FnGetImgMemReqs =
            dev_fn!("vkGetImageMemoryRequirements", FnGetImgMemReqs);
        let bind_img_mem: FnBindImgMem = dev_fn!("vkBindImageMemory", FnBindImgMem);
        let create_view: FnCreateImageView = dev_fn!("vkCreateImageView", FnCreateImageView);
        let alloc_mem: FnAllocMem = dev_fn!("vkAllocateMemory", FnAllocMem);
        let free_mem: FnFreeMem = dev_fn!("vkFreeMemory", FnFreeMem);
        let map_mem: FnMapMem = dev_fn!("vkMapMemory", FnMapMem);
        let unmap_mem: FnUnmapMem = dev_fn!("vkUnmapMemory", FnUnmapMem);
        let create_vs: FnCreateVideoSession =
            dev_fn!("vkCreateVideoSessionKHR", FnCreateVideoSession);
        let get_vs_reqs: FnGetVideoMemReqs =
            dev_fn!("vkGetVideoSessionMemoryRequirementsKHR", FnGetVideoMemReqs);
        let bind_vs_mem: FnBindVideoMem =
            dev_fn!("vkBindVideoSessionMemoryKHR", FnBindVideoMem);
        let create_vsp: FnCreateVideoParams =
            dev_fn!("vkCreateVideoSessionParametersKHR", FnCreateVideoParams);
        let cmd_begin_video: FnCmdBeginVideo =
            dev_fn!("vkCmdBeginVideoCodingKHR", FnCmdBeginVideo);
        let cmd_control_video: FnCmdControlVideo =
            dev_fn!("vkCmdControlVideoCodingKHR", FnCmdControlVideo);
        let cmd_decode_video: FnCmdDecodeVideo =
            dev_fn!("vkCmdDecodeVideoKHR", FnCmdDecodeVideo);
        let cmd_end_video: FnCmdEndVideo = dev_fn!("vkCmdEndVideoCodingKHR", FnCmdEndVideo);
        let cmd_pipeline_barrier2: FnCmdPipelineBarrier2 =
            dev_fn!("vkCmdPipelineBarrier2", FnCmdPipelineBarrier2);
        let cmd_copy_image_to_buffer: FnCmdCopyImageToBuffer =
            dev_fn!("vkCmdCopyImageToBuffer", FnCmdCopyImageToBuffer);
        let reset_fences: FnResetFences = dev_fn!("vkResetFences", FnResetFences);
        let reset_cmd_buf: FnResetCmdBuf = dev_fn!("vkResetCommandBuffer", FnResetCmdBuf);
        let begin_cmd_buf: FnBeginCmdBuf = dev_fn!("vkBeginCommandBuffer", FnBeginCmdBuf);
        let end_cmd_buf: FnEndCmdBuf = dev_fn!("vkEndCommandBuffer", FnEndCmdBuf);
        let queue_submit2: FnQueueSubmit2 = dev_fn!("vkQueueSubmit2", FnQueueSubmit2);
        let wait_for_fences: FnWaitForFences = dev_fn!("vkWaitForFences", FnWaitForFences);
        let destroy_cmd_pool: FnDestroyCmdPool = dev_fn!("vkDestroyCommandPool", FnDestroyCmdPool);
        let destroy_fence: FnDestroyFence = dev_fn!("vkDestroyFence", FnDestroyFence);
        let destroy_semaphore: FnDestroySemaphore =
            dev_fn!("vkDestroySemaphore", FnDestroySemaphore);
        let destroy_buffer: FnDestroyBuffer = dev_fn!("vkDestroyBuffer", FnDestroyBuffer);
        let destroy_image: FnDestroyImage = dev_fn!("vkDestroyImage", FnDestroyImage);
        let destroy_image_view: FnDestroyImageView =
            dev_fn!("vkDestroyImageView", FnDestroyImageView);
        let destroy_video_session: FnDestroyVideoSession =
            dev_fn!("vkDestroyVideoSessionKHR", FnDestroyVideoSession);
        let destroy_video_params: FnDestroyVideoParams =
            dev_fn!("vkDestroyVideoSessionParametersKHR", FnDestroyVideoParams);

        let mut mem_props = unsafe { std::mem::zeroed() };
        unsafe { get_mem_props(phys_dev, &mut mem_props) };

        let mut queue = null_mut();
        unsafe { get_queue(device, decode_q_family, 0, &mut queue) };
        let mut transfer_queue = queue;
        if transfer_q_family != decode_q_family {
            unsafe { get_queue(device, transfer_q_family, 0, &mut transfer_queue) };
        }

        // Prefer DPB_AND_OUTPUT_DISTINCT whenever advertised so DPB reference images
        // remain permanently in VIDEO_DECODE_DPB_KHR on `decode_q_family` without
        // repeated cross-queue ownership transfers (matching FFmpeg vulkan_decode.c).
        let has_distinct =
            (dec_caps.flags & VK_VIDEO_DECODE_CAPABILITY_DPB_AND_OUTPUT_DISTINCT_BIT_KHR) != 0;
        let has_coincide =
            (dec_caps.flags & VK_VIDEO_DECODE_CAPABILITY_DPB_AND_OUTPUT_COINCIDE_BIT_KHR) != 0;
        let coincide = !has_distinct && has_coincide;
        let layered_dpb =
            (caps.flags & VK_VIDEO_CAPABILITY_SEPARATE_REFERENCE_IMAGES_BIT_KHR) == 0;
        let allocate_dst_img = !coincide || need_distinct_dst_for_grain;

        let mut decoder = VulkanVideoDecoder {
            device,
            instance,
            queue,
            transfer_queue,
            decode_q_family,
            transfer_q_family,
            cmd_pool: 0,
            cmd_buf: null_mut(),
            reacquire_cmd_buf: null_mut(),
            transfer_cmd_pool: 0,
            transfer_cmd_buf: null_mut(),
            fence: 0,
            transfer_fence: 0,
            reacquire_fence: 0,
            decode_done_sem: 0,
            transfer_done_sem: 0,
            session: 0,
            session_params: 0,
            session_mems: Vec::new(),
            src_buf: 0,
            src_mem: 0,
            src_size: 0,
            staging_buf: 0,
            staging_mem: 0,
            staging_size: 0,
            dpb_imgs: Vec::with_capacity(if layered_dpb { 1 } else { max_dpb_slots }),
            dpb_mems: Vec::with_capacity(if layered_dpb { 1 } else { max_dpb_slots }),
            dpb_views: Vec::with_capacity(if layered_dpb { 1 } else { max_dpb_slots }),
            dpb_layout_ready: vec![false; if layered_dpb { 1 } else { max_dpb_slots }],
            dpb_slot_active: vec![false; max_dpb_slots],
            layered_dpb,
            dpb_slot_count: max_dpb_slots,
            dst_img: 0,
            dst_mem: 0,
            dst_view: 0,
            dst_layout_ready: false,
            coincide,
            format_spec,
            quirk_av1_offset,
            width,
            height,
            min_bitstream_size_align: caps.min_bitstream_buffer_size_alignment.max(1),
            max_active_refs,
            codec,
            device_name,
            session_initialized: false,
            next_dpb_cursor: 0,
            active_refs: Vec::with_capacity(max_active_refs + 1),
            poc_state: H264PocState::default(),
            av1: av1_state,
            fns: DecodeFns {
                create_vsp,
                cmd_begin_video,
                cmd_control_video,
                cmd_decode_video,
                cmd_end_video,
                cmd_pipeline_barrier2,
                cmd_copy_image_to_buffer,
                reset_fences,
                reset_cmd_buf,
                begin_cmd_buf,
                end_cmd_buf,
                queue_submit2,
                wait_for_fences,
                map_mem,
                unmap_mem,
            },
            destroy: DestroyFns {
                destroy_instance,
                destroy_device,
                destroy_cmd_pool,
                destroy_fence,
                destroy_semaphore,
                destroy_buffer,
                free_mem,
                destroy_image,
                destroy_image_view,
                destroy_video_session,
                destroy_video_params,
            },
        };

        // Command pool, command buffer(s), fences, and split-queue semaphores.
        let cp_ci = VkCommandPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            p_next: null(),
            flags: 0x02, // VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT
            queue_family_index: decode_q_family,
        };
        if unsafe { create_cmd_pool(device, &cp_ci, null_mut(), &mut decoder.cmd_pool) } != VK_SUCCESS
        {
            return Err("vkCreateCommandPool for Vulkan Video decode failed".into());
        }
        let cb_ai = VkCommandBufferAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            p_next: null(),
            command_pool: decoder.cmd_pool,
            level: 0,
            command_buffer_count: 1,
        };
        if unsafe { alloc_cmd_bufs(device, &cb_ai, &mut decoder.cmd_buf) } != VK_SUCCESS {
            return Err("vkAllocateCommandBuffers for Vulkan Video decode failed".into());
        }
        let f_ci = VkFenceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            p_next: null(),
            flags: 0,
        };
        if unsafe { create_fence(device, &f_ci, null_mut(), &mut decoder.fence) } != VK_SUCCESS {
            return Err("vkCreateFence for Vulkan Video decode failed".into());
        }
        if transfer_q_family != decode_q_family {
            if unsafe { alloc_cmd_bufs(device, &cb_ai, &mut decoder.reacquire_cmd_buf) }
                != VK_SUCCESS
            {
                return Err("vkAllocateCommandBuffers for Vulkan Video reacquire failed".into());
            }
            let tcp_ci = VkCommandPoolCreateInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                p_next: null(),
                flags: 0x02,
                queue_family_index: transfer_q_family,
            };
            if unsafe { create_cmd_pool(device, &tcp_ci, null_mut(), &mut decoder.transfer_cmd_pool) }
                != VK_SUCCESS
            {
                return Err("vkCreateCommandPool for Vulkan Video transfer failed".into());
            }
            let tcb_ai = VkCommandBufferAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                p_next: null(),
                command_pool: decoder.transfer_cmd_pool,
                level: 0,
                command_buffer_count: 1,
            };
            if unsafe { alloc_cmd_bufs(device, &tcb_ai, &mut decoder.transfer_cmd_buf) }
                != VK_SUCCESS
            {
                return Err("vkAllocateCommandBuffers for Vulkan Video transfer failed".into());
            }
            if unsafe { create_fence(device, &f_ci, null_mut(), &mut decoder.transfer_fence) }
                != VK_SUCCESS
                || unsafe { create_fence(device, &f_ci, null_mut(), &mut decoder.reacquire_fence) }
                    != VK_SUCCESS
            {
                return Err("vkCreateFence for split-queue Vulkan Video decode failed".into());
            }
            let sem_ci = VkSemaphoreCreateInfo {
                s_type: VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
                p_next: null(),
                flags: 0,
            };
            if unsafe {
                create_semaphore(device, &sem_ci, null_mut(), &mut decoder.decode_done_sem)
            } != VK_SUCCESS
                || unsafe {
                    create_semaphore(device, &sem_ci, null_mut(), &mut decoder.transfer_done_sem)
                } != VK_SUCCESS
            {
                return Err("vkCreateSemaphore for split-queue Vulkan Video decode failed".into());
            }
        }

        // Video session.
        let vs_ci = VkVideoSessionCreateInfoKHR {
            s_type: VK_STRUCTURE_TYPE_VIDEO_SESSION_CREATE_INFO_KHR,
            p_next: null(),
            queue_family_index: decode_q_family,
            flags: 0,
            p_video_profile: profile,
            picture_format: vk_fmt,
            max_coded_extent: VkExtent2D { width, height },
            reference_picture_format: vk_fmt,
            max_dpb_slots: max_dpb_slots as u32,
            max_active_reference_pictures: max_active_refs as u32,
            p_std_header_version: &caps.std_header_version,
        };
        let vs_res = unsafe { create_vs(device, &vs_ci, null_mut(), &mut decoder.session) };
        if vs_res != VK_SUCCESS {
            return Err(format!(
                "vkCreateVideoSessionKHR for {codec:?} decode failed (VkResult={vs_res})"
            ));
        }

        let mut req_count = 0u32;
        let _ = unsafe { get_vs_reqs(device, decoder.session, &mut req_count, null_mut()) };
        if req_count > 0 {
            let mut reqs: Vec<VkVideoSessionMemoryRequirementsKHR> = (0..req_count)
                .map(|_| VkVideoSessionMemoryRequirementsKHR {
                    s_type: VK_STRUCTURE_TYPE_VIDEO_SESSION_MEMORY_REQUIREMENTS_KHR,
                    p_next: null_mut(),
                    memory_bind_index: 0,
                    memory_requirements: VkMemoryRequirements {
                        size: 0,
                        alignment: 0,
                        memory_type_bits: 0,
                    },
                })
                .collect();
            if unsafe { get_vs_reqs(device, decoder.session, &mut req_count, reqs.as_mut_ptr()) }
                != VK_SUCCESS
            {
                return Err("vkGetVideoSessionMemoryRequirementsKHR failed".into());
            }
            let mut binds = Vec::with_capacity(reqs.len());
            for r in &reqs {
                let mt = find_memory_type(&mem_props, r.memory_requirements.memory_type_bits, 0)
                    .ok_or("No matching Vulkan memory type for the video session")?;
                let ai = VkMemoryAllocateInfo {
                    s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                    p_next: null(),
                    allocation_size: r.memory_requirements.size,
                    memory_type_index: mt,
                };
                let mut mem = 0u64;
                if unsafe { alloc_mem(device, &ai, null_mut(), &mut mem) } != VK_SUCCESS {
                    return Err("vkAllocateMemory for the video session failed".into());
                }
                decoder.session_mems.push(mem);
                binds.push(VkBindVideoSessionMemoryInfoKHR {
                    s_type: VK_STRUCTURE_TYPE_BIND_VIDEO_SESSION_MEMORY_INFO_KHR,
                    p_next: null(),
                    memory_bind_index: r.memory_bind_index,
                    memory: mem,
                    memory_offset: 0,
                    memory_size: r.memory_requirements.size,
                });
            }
            if unsafe { bind_vs_mem(device, decoder.session, binds.len() as u32, binds.as_ptr()) }
                != VK_SUCCESS
            {
                return Err("vkBindVideoSessionMemoryKHR failed".into());
            }
        }

        let vsp_ci = VkVideoSessionParametersCreateInfoKHR {
            s_type: VK_STRUCTURE_TYPE_VIDEO_SESSION_PARAMETERS_CREATE_INFO_KHR,
            p_next: session_params_p_next,
            flags: 0,
            video_session_parameters_template: 0,
            video_session: decoder.session,
        };
        let vsp_res = unsafe { create_vsp(device, &vsp_ci, null_mut(), &mut decoder.session_params) };
        if vsp_res != VK_SUCCESS {
            return Err(format!(
                "vkCreateVideoSessionParametersKHR for {codec:?} decode failed (VkResult={vsp_res})"
            ));
        }

        let prof_list = VkVideoProfileListInfoKHR {
            s_type: VK_STRUCTURE_TYPE_VIDEO_PROFILE_LIST_INFO_KHR,
            p_next: null(),
            profile_count: 1,
            p_profiles: profile,
        };

        // Compressed bitstream source buffer (must chain VkVideoProfileListInfoKHR).
        let raw_src_size = u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| "Vulkan Video bitstream buffer size overflow".to_string())?
            .max(1 << 20);
        decoder.src_size = align_up_u64(raw_src_size, decoder.min_bitstream_size_align.max(4096));
        let buf_ci = VkBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            p_next: (&prof_list as *const VkVideoProfileListInfoKHR).cast(),
            flags: 0,
            size: decoder.src_size,
            usage: VK_BUFFER_USAGE_VIDEO_DECODE_SRC_BIT_KHR,
            sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
            queue_family_index_count: 0,
            p_queue_family_indices: null(),
        };
        if unsafe { create_buffer(device, &buf_ci, null_mut(), &mut decoder.src_buf) } != VK_SUCCESS
        {
            return Err("vkCreateBuffer(VIDEO_DECODE_SRC) failed".into());
        }
        let mut breqs = VkMemoryRequirements {
            size: 0,
            alignment: 0,
            memory_type_bits: 0,
        };
        unsafe { get_buf_reqs(device, decoder.src_buf, &mut breqs) };
        let b_mt = find_memory_type(
            &mem_props,
            breqs.memory_type_bits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )
        .ok_or("No host-visible Vulkan memory for the compressed bitstream")?;
        let bai = VkMemoryAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            p_next: null(),
            allocation_size: breqs.size,
            memory_type_index: b_mt,
        };
        if unsafe { alloc_mem(device, &bai, null_mut(), &mut decoder.src_mem) } != VK_SUCCESS
            || unsafe { bind_buf_mem(device, decoder.src_buf, decoder.src_mem, 0) } != VK_SUCCESS
        {
            return Err("Allocate/bind Vulkan bitstream buffer memory failed".into());
        }

        // Host-visible staging buffer for monochrome / 2-plane / 3-plane readback
        // via vkCmdCopyImageToBuffer with 256-byte aligned plane offsets.
        let y_bytes = u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|v| v.checked_mul(bytes_per_sample as u64))
            .ok_or_else(|| "Vulkan Video luma staging size overflow".to_string())?;
        let chroma_w = if format_spec.mono_chrome {
            0u64
        } else if format_spec.subsampling_x {
            u64::from(width.div_ceil(2))
        } else {
            u64::from(width)
        };
        let chroma_h = if format_spec.mono_chrome {
            0u64
        } else if format_spec.subsampling_y {
            u64::from(height.div_ceil(2))
        } else {
            u64::from(height)
        };
        let staging_total = match format_spec.layout {
            VulkanDecodePlaneLayout::Monochrome => align_up_u64(y_bytes, 256),
            VulkanDecodePlaneLayout::SemiPlanar2 => {
                let p1_off = align_up_u64(y_bytes, 256);
                let uv_bytes = chroma_w
                    .checked_mul(2)
                    .and_then(|v| v.checked_mul(chroma_h))
                    .and_then(|v| v.checked_mul(bytes_per_sample as u64))
                    .ok_or_else(|| "Vulkan Video semi-planar staging size overflow".to_string())?;
                p1_off
                    .checked_add(uv_bytes)
                    .ok_or_else(|| "Vulkan Video staging buffer total overflow".to_string())?
            }
            VulkanDecodePlaneLayout::Planar3 => {
                let p1_off = align_up_u64(y_bytes, 256);
                let plane_bytes = chroma_w
                    .checked_mul(chroma_h)
                    .and_then(|v| v.checked_mul(bytes_per_sample as u64))
                    .ok_or_else(|| "Vulkan Video 3-plane staging size overflow".to_string())?;
                let p2_off = align_up_u64(
                    p1_off
                        .checked_add(plane_bytes)
                        .ok_or_else(|| "Vulkan Video staging plane 1 overflow".to_string())?,
                    256,
                );
                p2_off
                    .checked_add(plane_bytes)
                    .ok_or_else(|| "Vulkan Video staging buffer total overflow".to_string())?
            }
        };
        decoder.staging_size = align_up_u64(staging_total.max(256), 256);
        let stg_ci = VkBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            p_next: null(),
            flags: 0,
            size: decoder.staging_size,
            usage: VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
            queue_family_index_count: 0,
            p_queue_family_indices: null(),
        };
        if unsafe { create_buffer(device, &stg_ci, null_mut(), &mut decoder.staging_buf) }
            != VK_SUCCESS
        {
            return Err("vkCreateBuffer(staging readback) failed".into());
        }
        let mut sreqs = VkMemoryRequirements {
            size: 0,
            alignment: 0,
            memory_type_bits: 0,
        };
        unsafe { get_buf_reqs(device, decoder.staging_buf, &mut sreqs) };
        let s_mt = find_memory_type(
            &mem_props,
            sreqs.memory_type_bits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )
        .ok_or("No host-visible Vulkan memory for staging readback buffer")?;
        let sai = VkMemoryAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            p_next: null(),
            allocation_size: sreqs.size,
            memory_type_index: s_mt,
        };
        if unsafe { alloc_mem(device, &sai, null_mut(), &mut decoder.staging_mem) } != VK_SUCCESS
            || unsafe { bind_buf_mem(device, decoder.staging_buf, decoder.staging_mem, 0) }
                != VK_SUCCESS
        {
            return Err("Allocate/bind Vulkan staging readback buffer failed".into());
        }

        // Align allocated VkImage extent up to `picture_access_granularity` (and
        // even on subsampled axes) per Vulkan Video spec, while `coded_extent`
        // keeps the exact coded picture dimensions.
        let gran_w = caps.picture_access_granularity.width.max(1);
        let gran_h = caps.picture_access_granularity.height.max(1);
        let mut img_w = align_up_u32(width, gran_w);
        let mut img_h = align_up_u32(height, gran_h);
        if format_spec.subsampling_x && !format_spec.mono_chrome {
            img_w = align_up_u32(img_w, 2);
        }
        if format_spec.subsampling_y && !format_spec.mono_chrome {
            img_h = align_up_u32(img_h, 2);
        }

        // Helper to allocate an OPTIMAL YCbCr/monochrome image + view bound to `profile`.
        let create_optimal_img = |usage: u32, layers: u32| -> Result<(u64, u64, u64), String> {
            let layer_count = layers.max(1);
            let img_ci = VkImageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                p_next: (&prof_list as *const VkVideoProfileListInfoKHR).cast(),
                flags: 0,
                image_type: 1, // VK_IMAGE_TYPE_2D
                format: vk_fmt,
                extent: VkExtent3D {
                    width: img_w,
                    height: img_h,
                    depth: 1,
                },
                mip_levels: 1,
                array_layers: layer_count,
                samples: 1,
                tiling: 0, // VK_IMAGE_TILING_OPTIMAL
                usage,
                sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
                queue_family_index_count: 0,
                p_queue_family_indices: null(),
                initial_layout: VK_IMAGE_LAYOUT_UNDEFINED,
            };
            let mut img = 0u64;
            let ir = unsafe { create_image(device, &img_ci, null_mut(), &mut img) };
            if ir != VK_SUCCESS {
                return Err(format!(
                    "vkCreateImage(Vulkan Video decode OPTIMAL) failed (VkResult={ir})"
                ));
            }
            let mut ireqs = VkMemoryRequirements {
                size: 0,
                alignment: 0,
                memory_type_bits: 0,
            };
            unsafe { get_img_reqs(device, img, &mut ireqs) };
            let mt = find_memory_type(&mem_props, ireqs.memory_type_bits, 0)
                .ok_or("No matching Vulkan memory for decoded picture image")?;
            let iai = VkMemoryAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                p_next: null(),
                allocation_size: ireqs.size,
                memory_type_index: mt,
            };
            let mut mem = 0u64;
            if unsafe { alloc_mem(device, &iai, null_mut(), &mut mem) } != VK_SUCCESS
                || unsafe { bind_img_mem(device, img, mem, 0) } != VK_SUCCESS
            {
                unsafe {
                    if mem != 0 {
                        free_mem(device, mem, null_mut());
                    }
                    destroy_image(device, img, null_mut());
                }
                return Err("Allocate/bind Vulkan decoded picture memory failed".into());
            }
            let view_ci = VkImageViewCreateInfo {
                s_type: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                p_next: null(),
                flags: 0,
                image: img,
                view_type: if layer_count > 1 {
                    VK_IMAGE_VIEW_TYPE_2D_ARRAY
                } else {
                    1 // VK_IMAGE_VIEW_TYPE_2D
                },
                format: vk_fmt,
                components: [0; 4],
                subresource_range: VkImageSubresourceRange {
                    aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count,
                },
            };
            let mut view = 0u64;
            if unsafe { create_view(device, &view_ci, null_mut(), &mut view) } != VK_SUCCESS {
                unsafe {
                    destroy_image(device, img, null_mut());
                    free_mem(device, mem, null_mut());
                }
                return Err("vkCreateImageView(Vulkan Video decode) failed".into());
            }
            Ok((img, mem, view))
        };

        let dpb_usage = if coincide {
            VK_IMAGE_USAGE_VIDEO_DECODE_DPB_BIT_KHR
                | VK_IMAGE_USAGE_VIDEO_DECODE_DST_BIT_KHR
                | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
        } else {
            VK_IMAGE_USAGE_VIDEO_DECODE_DPB_BIT_KHR
        };
        if layered_dpb {
            let (img, mem, view) = create_optimal_img(dpb_usage, max_dpb_slots as u32)?;
            decoder.dpb_imgs.push(img);
            decoder.dpb_mems.push(mem);
            decoder.dpb_views.push(view);
        } else {
            for _ in 0..max_dpb_slots {
                let (img, mem, view) = create_optimal_img(dpb_usage, 1)?;
                decoder.dpb_imgs.push(img);
                decoder.dpb_mems.push(mem);
                decoder.dpb_views.push(view);
            }
        }
        if allocate_dst_img {
            let (img, mem, view) = create_optimal_img(
                VK_IMAGE_USAGE_VIDEO_DECODE_DST_BIT_KHR | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                1,
            )?;
            decoder.dst_img = img;
            decoder.dst_mem = mem;
            decoder.dst_view = view;
        }

        Ok(decoder)
    }

    /// Resolve `(image, image_view, base_array_layer)` for a logical DPB slot.
    fn dpb_slot_binding(&self, slot_idx: usize) -> (u64, u64, u32) {
        if self.layered_dpb {
            (self.dpb_imgs[0], self.dpb_views[0], slot_idx as u32)
        } else {
            (self.dpb_imgs[slot_idx], self.dpb_views[slot_idx], 0)
        }
    }

    /// The codec the decoder carries.
    pub fn codec(&self) -> VideoCodec {
        self.codec
    }

    /// The physical Vulkan device name backing this decoder session.
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Allocate a DPB slot that is not currently held by an active H.264 reference.
    fn pick_dpb_slot(&mut self) -> usize {
        let count = self.dpb_slot_count;
        for offset in 0..count {
            let candidate = (self.next_dpb_cursor + offset) % count;
            if !self.active_refs.iter().any(|r| r.slot == candidate) {
                self.next_dpb_cursor = (candidate + 1) % count;
                return candidate;
            }
        }
        let evicted = self.active_refs.remove(0).slot;
        self.next_dpb_cursor = (evicted + 1) % count;
        evicted
    }

    /// Pick a Vulkan DPB slot for an AV1 frame that is not held by any active
    /// AV1 reference buffer (or, if a constrained driver offers <= 8 slots, a
    /// slot not referenced by the current frame).
    fn pick_av1_dpb_slot(&mut self, used_by_current: &[usize]) -> usize {
        let count = self.dpb_slot_count;
        let ref_map = self
            .av1
            .as_ref()
            .map(|a| a.ref_dpb_map)
            .unwrap_or([None; STD_VIDEO_AV1_NUM_REF_FRAMES]);
        for offset in 0..count {
            let candidate = (self.next_dpb_cursor + offset) % count;
            if !ref_map.contains(&Some(candidate)) {
                self.next_dpb_cursor = (candidate + 1) % count;
                return candidate;
            }
        }
        for offset in 0..count {
            let candidate = (self.next_dpb_cursor + offset) % count;
            if !used_by_current.contains(&candidate) {
                self.next_dpb_cursor = (candidate + 1) % count;
                return candidate;
            }
        }
        let fallback = self.next_dpb_cursor % count;
        self.next_dpb_cursor = (fallback + 1) % count;
        fallback
    }

    /// Upload compressed bitstream bytes + zero alignment padding into `src_mem`.
    fn upload_bitstream(&self, bytes: &[u8]) -> Result<u64, String> {
        let aligned_range = align_up_u64(bytes.len() as u64, self.min_bitstream_size_align);
        if aligned_range > self.src_size {
            return Err(format!(
                "{:?} bitstream ({aligned_range} bytes) exceeds decode buffer ({})",
                self.codec, self.src_size
            ));
        }
        let mut ptr = null_mut();
        if unsafe { (self.fns.map_mem)(self.device, self.src_mem, 0, aligned_range, 0, &mut ptr) }
            != VK_SUCCESS
            || ptr.is_null()
        {
            return Err("vkMapMemory(bitstream) failed".into());
        }
        unsafe {
            let dst = ptr as *mut u8;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
            let pad = aligned_range as usize - bytes.len();
            if pad > 0 {
                std::ptr::write_bytes(dst.add(bytes.len()), 0, pad);
            }
            (self.fns.unmap_mem)(self.device, self.src_mem);
        }
        Ok(aligned_range)
    }

    /// Record optional session reset + decode command, then execute Synchronization2
    /// readback (single-queue or full split-queue ownership release/acquire with
    /// binary semaphores) and unpack monochrome / 2-plane / 3-plane YCbCr into a
    /// native-bit-depth [`DecodedPicture`].
    ///
    /// When `readback` is `None`, submits only the decode pass on the decode queue
    /// (used for AV1 non-displayed reference frames when `coincide == true`).
    fn execute_decode_and_readback(
        &mut self,
        need_reset: bool,
        bitstream_range: u64,
        decode_op: Option<(&[VkVideoReferenceSlotInfoKHR], &VkVideoDecodeInfoKHR)>,
        readback: Option<(u64, u32, u32, u32, u32)>, // (output_img, output_video_layout, base_array_layer, out_w, out_h)
    ) -> Result<Option<DecodedPicture>, String> {
        let beg = VkCommandBufferBeginInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            p_next: null(),
            flags: 0x01, // ONE_TIME_SUBMIT
            p_inheritance_info: null(),
        };

        let mut init_barriers = Vec::new();
        for idx in 0..self.dpb_imgs.len() {
            if !self.dpb_layout_ready[idx] {
                let layers = if self.layered_dpb {
                    self.dpb_slot_count as u32
                } else {
                    1
                };
                init_barriers.push(decode_init_image_barrier_layers(
                    self.dpb_imgs[idx],
                    VK_IMAGE_LAYOUT_VIDEO_DECODE_DPB_KHR,
                    layers,
                ));
                self.dpb_layout_ready[idx] = true;
            }
        }
        if self.dst_img != 0 && !self.dst_layout_ready {
            init_barriers.push(decode_init_image_barrier(
                self.dst_img,
                VK_IMAGE_LAYOUT_VIDEO_DECODE_DST_KHR,
            ));
            self.dst_layout_ready = true;
        }

        let spec = self.format_spec;
        let bps = spec.bytes_per_sample as u64;
        let copy_plan = readback.map(|(_, _, base_layer, out_w, out_h)| {
            let y_bytes = u64::from(out_w) * u64::from(out_h) * bps;
            let cw = if spec.mono_chrome {
                0
            } else if spec.subsampling_x {
                out_w.div_ceil(2)
            } else {
                out_w
            };
            let ch = if spec.mono_chrome {
                0
            } else if spec.subsampling_y {
                out_h.div_ceil(2)
            } else {
                out_h
            };
            let mut regions = Vec::with_capacity(3);
            let p1_offset = align_up_u64(y_bytes, 256);
            let mut p2_offset = 0u64;
            match spec.layout {
                VulkanDecodePlaneLayout::Monochrome => {
                    regions.push(VkBufferImageCopy {
                        buffer_offset: 0,
                        buffer_row_length: 0,
                        buffer_image_height: 0,
                        image_subresource: VkImageSubresourceLayers {
                            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                            mip_level: 0,
                            base_array_layer: base_layer,
                            layer_count: 1,
                        },
                        image_offset: VkOffset3D { x: 0, y: 0, z: 0 },
                        image_extent: VkExtent3D {
                            width: out_w,
                            height: out_h,
                            depth: 1,
                        },
                    });
                }
                VulkanDecodePlaneLayout::SemiPlanar2 => {
                    regions.push(VkBufferImageCopy {
                        buffer_offset: 0,
                        buffer_row_length: 0,
                        buffer_image_height: 0,
                        image_subresource: VkImageSubresourceLayers {
                            aspect_mask: VK_IMAGE_ASPECT_PLANE_0_BIT,
                            mip_level: 0,
                            base_array_layer: base_layer,
                            layer_count: 1,
                        },
                        image_offset: VkOffset3D { x: 0, y: 0, z: 0 },
                        image_extent: VkExtent3D {
                            width: out_w,
                            height: out_h,
                            depth: 1,
                        },
                    });
                    regions.push(VkBufferImageCopy {
                        buffer_offset: p1_offset,
                        buffer_row_length: 0,
                        buffer_image_height: 0,
                        image_subresource: VkImageSubresourceLayers {
                            aspect_mask: VK_IMAGE_ASPECT_PLANE_1_BIT,
                            mip_level: 0,
                            base_array_layer: base_layer,
                            layer_count: 1,
                        },
                        image_offset: VkOffset3D { x: 0, y: 0, z: 0 },
                        image_extent: VkExtent3D {
                            width: cw,
                            height: ch,
                            depth: 1,
                        },
                    });
                }
                VulkanDecodePlaneLayout::Planar3 => {
                    let c_bytes = u64::from(cw) * u64::from(ch) * bps;
                    p2_offset = align_up_u64(p1_offset + c_bytes, 256);
                    regions.push(VkBufferImageCopy {
                        buffer_offset: 0,
                        buffer_row_length: 0,
                        buffer_image_height: 0,
                        image_subresource: VkImageSubresourceLayers {
                            aspect_mask: VK_IMAGE_ASPECT_PLANE_0_BIT,
                            mip_level: 0,
                            base_array_layer: base_layer,
                            layer_count: 1,
                        },
                        image_offset: VkOffset3D { x: 0, y: 0, z: 0 },
                        image_extent: VkExtent3D {
                            width: out_w,
                            height: out_h,
                            depth: 1,
                        },
                    });
                    regions.push(VkBufferImageCopy {
                        buffer_offset: p1_offset,
                        buffer_row_length: 0,
                        buffer_image_height: 0,
                        image_subresource: VkImageSubresourceLayers {
                            aspect_mask: VK_IMAGE_ASPECT_PLANE_1_BIT,
                            mip_level: 0,
                            base_array_layer: base_layer,
                            layer_count: 1,
                        },
                        image_offset: VkOffset3D { x: 0, y: 0, z: 0 },
                        image_extent: VkExtent3D {
                            width: cw,
                            height: ch,
                            depth: 1,
                        },
                    });
                    regions.push(VkBufferImageCopy {
                        buffer_offset: p2_offset,
                        buffer_row_length: 0,
                        buffer_image_height: 0,
                        image_subresource: VkImageSubresourceLayers {
                            aspect_mask: VK_IMAGE_ASPECT_PLANE_2_BIT,
                            mip_level: 0,
                            base_array_layer: base_layer,
                            layer_count: 1,
                        },
                        image_offset: VkOffset3D { x: 0, y: 0, z: 0 },
                        image_extent: VkExtent3D {
                            width: cw,
                            height: ch,
                            depth: 1,
                        },
                    });
                }
            }
            (regions, p1_offset as usize, p2_offset as usize, cw as usize)
        });

        let split_queue = self.decode_q_family != self.transfer_q_family;

        unsafe {
            let _ = (self.fns.reset_fences)(self.device, 1, &self.fence);
            let _ = (self.fns.reset_cmd_buf)(self.cmd_buf, 0);
            if (self.fns.begin_cmd_buf)(self.cmd_buf, &beg) != VK_SUCCESS {
                return Err("vkBeginCommandBuffer failed".into());
            }

            // Explicit Synchronization2 ordering before video coding:
            // 1) Initial image layout transitions (UNDEFINED -> DPB/DST)
            // 2) Decode-to-decode memory dependency (critical after hidden ref frames)
            // 3) Host-to-decode bitstream visibility barrier on `src_buf`
            let pre_mem = decode_to_decode_memory_barrier();
            let pre_buf = decode_bitstream_upload_barrier(self.src_buf, bitstream_range);
            let pre_dep = VkDependencyInfo {
                s_type: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                p_next: null(),
                dependency_flags: 0,
                memory_barrier_count: if decode_op.is_some() { 1 } else { 0 },
                p_memory_barriers: if decode_op.is_some() { &pre_mem } else { null() },
                buffer_memory_barrier_count: if decode_op.is_some() && bitstream_range > 0 {
                    1
                } else {
                    0
                },
                p_buffer_memory_barriers: if decode_op.is_some() && bitstream_range > 0 {
                    &pre_buf
                } else {
                    null()
                },
                image_memory_barrier_count: init_barriers.len() as u32,
                p_image_memory_barriers: if init_barriers.is_empty() {
                    null()
                } else {
                    init_barriers.as_ptr()
                },
            };
            if pre_dep.memory_barrier_count > 0
                || pre_dep.buffer_memory_barrier_count > 0
                || pre_dep.image_memory_barrier_count > 0
            {
                (self.fns.cmd_pipeline_barrier2)(self.cmd_buf, &pre_dep);
            }

            if need_reset {
                let reset_begin = VkVideoBeginCodingInfoKHR {
                    s_type: VK_STRUCTURE_TYPE_VIDEO_BEGIN_CODING_INFO_KHR,
                    p_next: null(),
                    flags: 0,
                    video_session: self.session,
                    video_session_parameters: self.session_params,
                    reference_slot_count: 0,
                    p_reference_slots: null(),
                };
                let reset_ctrl = VkVideoCodingControlInfoKHR {
                    s_type: VK_STRUCTURE_TYPE_VIDEO_CODING_CONTROL_INFO_KHR,
                    p_next: null(),
                    flags: VK_VIDEO_CODING_CONTROL_RESET_BIT_KHR,
                };
                let reset_end = VkVideoEndCodingInfoKHR {
                    s_type: VK_STRUCTURE_TYPE_VIDEO_END_CODING_INFO_KHR,
                    p_next: null(),
                    flags: 0,
                };
                (self.fns.cmd_begin_video)(self.cmd_buf, &reset_begin);
                (self.fns.cmd_control_video)(self.cmd_buf, &reset_ctrl);
                (self.fns.cmd_end_video)(self.cmd_buf, &reset_end);
                self.session_initialized = true;
            }

            if let Some((begin_slots, decode_info)) = decode_op {
                let begin_coding = VkVideoBeginCodingInfoKHR {
                    s_type: VK_STRUCTURE_TYPE_VIDEO_BEGIN_CODING_INFO_KHR,
                    p_next: null(),
                    flags: 0,
                    video_session: self.session,
                    video_session_parameters: self.session_params,
                    reference_slot_count: begin_slots.len() as u32,
                    p_reference_slots: if begin_slots.is_empty() {
                        null()
                    } else {
                        begin_slots.as_ptr()
                    },
                };
                let end_coding = VkVideoEndCodingInfoKHR {
                    s_type: VK_STRUCTURE_TYPE_VIDEO_END_CODING_INFO_KHR,
                    p_next: null(),
                    flags: 0,
                };
                (self.fns.cmd_begin_video)(self.cmd_buf, &begin_coding);
                (self.fns.cmd_decode_video)(self.cmd_buf, decode_info);
                (self.fns.cmd_end_video)(self.cmd_buf, &end_coding);
            }

            if let (Some((output_img, output_video_layout, base_layer, _, _)), Some((regions, _, _, _))) =
                (readback, copy_plan.as_ref())
            {
                let stg_host_barrier =
                    decode_staging_readback_barrier(self.staging_buf, self.staging_size);
                if !split_queue {
                    // Single-queue Synchronization2 barrier: VIDEO_DECODE_WRITE -> TRANSFER_READ.
                    let mut to_src = decode_single_queue_to_transfer_barrier(
                        output_img,
                        output_video_layout,
                    );
                    to_src.subresource_range.base_array_layer = base_layer;
                    let dep_to_src = VkDependencyInfo {
                        s_type: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                        p_next: null(),
                        dependency_flags: 0,
                        memory_barrier_count: 0,
                        p_memory_barriers: null(),
                        buffer_memory_barrier_count: 0,
                        p_buffer_memory_barriers: null(),
                        image_memory_barrier_count: 1,
                        p_image_memory_barriers: &to_src,
                    };
                    (self.fns.cmd_pipeline_barrier2)(self.cmd_buf, &dep_to_src);

                    (self.fns.cmd_copy_image_to_buffer)(
                        self.cmd_buf,
                        output_img,
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        self.staging_buf,
                        regions.len() as u32,
                        regions.as_ptr(),
                    );

                    let mut back_to_video = decode_single_queue_restore_barrier(
                        output_img,
                        output_video_layout,
                    );
                    back_to_video.subresource_range.base_array_layer = base_layer;
                    let dep_restore = VkDependencyInfo {
                        s_type: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                        p_next: null(),
                        dependency_flags: 0,
                        memory_barrier_count: 0,
                        p_memory_barriers: null(),
                        buffer_memory_barrier_count: 1,
                        p_buffer_memory_barriers: &stg_host_barrier,
                        image_memory_barrier_count: 1,
                        p_image_memory_barriers: &back_to_video,
                    };
                    (self.fns.cmd_pipeline_barrier2)(self.cmd_buf, &dep_restore);

                    if (self.fns.end_cmd_buf)(self.cmd_buf) != VK_SUCCESS {
                        return Err("vkEndCommandBuffer failed".into());
                    }
                    let cb_info = VkCommandBufferSubmitInfo {
                        s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
                        p_next: null(),
                        command_buffer: self.cmd_buf,
                        device_mask: 0,
                    };
                    let submit = VkSubmitInfo2 {
                        s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
                        p_next: null(),
                        flags: 0,
                        wait_semaphore_info_count: 0,
                        p_wait_semaphore_infos: null(),
                        command_buffer_info_count: 1,
                        p_command_buffer_infos: &cb_info,
                        signal_semaphore_info_count: 0,
                        p_signal_semaphore_infos: null(),
                    };
                    let sub_res = (self.fns.queue_submit2)(self.queue, 1, &submit, self.fence);
                    if sub_res != VK_SUCCESS {
                        return Err(format!(
                            "vkQueueSubmit2(Vulkan Video decode) failed (VkResult={sub_res})"
                        ));
                    }
                    let wait_res =
                        (self.fns.wait_for_fences)(self.device, 1, &self.fence, 1, 2_000_000_000);
                    if wait_res != VK_SUCCESS {
                        return Err(format!(
                            "vkWaitForFences(Vulkan Video decode) failed (VkResult={wait_res})"
                        ));
                    }
                } else {
                    // Split-queue exclusive ownership transfer:
                    // 1. Decode queue: video decode + release barrier -> signals decode_done_sem.
                    let mut release_to_xfer = decode_split_queue_release_to_transfer(
                        output_img,
                        output_video_layout,
                        self.decode_q_family,
                        self.transfer_q_family,
                    );
                    release_to_xfer.subresource_range.base_array_layer = base_layer;
                    let dep_rel1 = VkDependencyInfo {
                        s_type: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                        p_next: null(),
                        dependency_flags: 0,
                        memory_barrier_count: 0,
                        p_memory_barriers: null(),
                        buffer_memory_barrier_count: 0,
                        p_buffer_memory_barriers: null(),
                        image_memory_barrier_count: 1,
                        p_image_memory_barriers: &release_to_xfer,
                    };
                    (self.fns.cmd_pipeline_barrier2)(self.cmd_buf, &dep_rel1);
                    if (self.fns.end_cmd_buf)(self.cmd_buf) != VK_SUCCESS {
                        return Err("vkEndCommandBuffer(decode) failed".into());
                    }

                    // 2. Transfer queue: acquire barrier + copy + host visibility + release back.
                    let extra_fences = [self.transfer_fence, self.reacquire_fence];
                    let _ = (self.fns.reset_fences)(self.device, 2, extra_fences.as_ptr());
                    let _ = (self.fns.reset_cmd_buf)(self.transfer_cmd_buf, 0);
                    if (self.fns.begin_cmd_buf)(self.transfer_cmd_buf, &beg) != VK_SUCCESS {
                        return Err("vkBeginCommandBuffer(transfer) failed".into());
                    }
                    let mut acquire_xfer = decode_split_queue_acquire_for_transfer(
                        output_img,
                        output_video_layout,
                        self.decode_q_family,
                        self.transfer_q_family,
                    );
                    acquire_xfer.subresource_range.base_array_layer = base_layer;
                    let dep_acq1 = VkDependencyInfo {
                        s_type: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                        p_next: null(),
                        dependency_flags: 0,
                        memory_barrier_count: 0,
                        p_memory_barriers: null(),
                        buffer_memory_barrier_count: 0,
                        p_buffer_memory_barriers: null(),
                        image_memory_barrier_count: 1,
                        p_image_memory_barriers: &acquire_xfer,
                    };
                    (self.fns.cmd_pipeline_barrier2)(self.transfer_cmd_buf, &dep_acq1);

                    (self.fns.cmd_copy_image_to_buffer)(
                        self.transfer_cmd_buf,
                        output_img,
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        self.staging_buf,
                        regions.len() as u32,
                        regions.as_ptr(),
                    );

                    let mut release_to_dec = decode_split_queue_release_to_decode(
                        output_img,
                        output_video_layout,
                        self.transfer_q_family,
                        self.decode_q_family,
                    );
                    release_to_dec.subresource_range.base_array_layer = base_layer;
                    let dep_rel2 = VkDependencyInfo {
                        s_type: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                        p_next: null(),
                        dependency_flags: 0,
                        memory_barrier_count: 0,
                        p_memory_barriers: null(),
                        buffer_memory_barrier_count: 1,
                        p_buffer_memory_barriers: &stg_host_barrier,
                        image_memory_barrier_count: 1,
                        p_image_memory_barriers: &release_to_dec,
                    };
                    (self.fns.cmd_pipeline_barrier2)(self.transfer_cmd_buf, &dep_rel2);
                    if (self.fns.end_cmd_buf)(self.transfer_cmd_buf) != VK_SUCCESS {
                        return Err("vkEndCommandBuffer(transfer) failed".into());
                    }

                    // 3. Decode queue: acquire ownership back so DPB/DST stays owned by decode queue.
                    let _ = (self.fns.reset_cmd_buf)(self.reacquire_cmd_buf, 0);
                    if (self.fns.begin_cmd_buf)(self.reacquire_cmd_buf, &beg) != VK_SUCCESS {
                        return Err("vkBeginCommandBuffer(reacquire) failed".into());
                    }
                    let mut acquire_dec = decode_split_queue_acquire_for_decode(
                        output_img,
                        output_video_layout,
                        self.transfer_q_family,
                        self.decode_q_family,
                    );
                    acquire_dec.subresource_range.base_array_layer = base_layer;
                    let dep_acq2 = VkDependencyInfo {
                        s_type: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                        p_next: null(),
                        dependency_flags: 0,
                        memory_barrier_count: 0,
                        p_memory_barriers: null(),
                        buffer_memory_barrier_count: 0,
                        p_buffer_memory_barriers: null(),
                        image_memory_barrier_count: 1,
                        p_image_memory_barriers: &acquire_dec,
                    };
                    (self.fns.cmd_pipeline_barrier2)(self.reacquire_cmd_buf, &dep_acq2);
                    if (self.fns.end_cmd_buf)(self.reacquire_cmd_buf) != VK_SUCCESS {
                        return Err("vkEndCommandBuffer(reacquire) failed".into());
                    }

                    // Submit all 3 chained stages via binary semaphores.
                    let dec_cb = VkCommandBufferSubmitInfo {
                        s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
                        p_next: null(),
                        command_buffer: self.cmd_buf,
                        device_mask: 0,
                    };
                    let sig_dec = decode_semaphore_submit_info(
                        self.decode_done_sem,
                        VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR,
                    );
                    let sub1 = VkSubmitInfo2 {
                        s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
                        p_next: null(),
                        flags: 0,
                        wait_semaphore_info_count: 0,
                        p_wait_semaphore_infos: null(),
                        command_buffer_info_count: 1,
                        p_command_buffer_infos: &dec_cb,
                        signal_semaphore_info_count: 1,
                        p_signal_semaphore_infos: &sig_dec,
                    };
                    let r1 = (self.fns.queue_submit2)(self.queue, 1, &sub1, self.fence);
                    if r1 != VK_SUCCESS {
                        return Err(format!(
                            "vkQueueSubmit2(split decode release) failed (VkResult={r1})"
                        ));
                    }

                    let xfer_cb = VkCommandBufferSubmitInfo {
                        s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
                        p_next: null(),
                        command_buffer: self.transfer_cmd_buf,
                        device_mask: 0,
                    };
                    let wait_dec = decode_semaphore_submit_info(
                        self.decode_done_sem,
                        VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    );
                    let sig_xfer = decode_semaphore_submit_info(
                        self.transfer_done_sem,
                        VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    );
                    let sub2 = VkSubmitInfo2 {
                        s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
                        p_next: null(),
                        flags: 0,
                        wait_semaphore_info_count: 1,
                        p_wait_semaphore_infos: &wait_dec,
                        command_buffer_info_count: 1,
                        p_command_buffer_infos: &xfer_cb,
                        signal_semaphore_info_count: 1,
                        p_signal_semaphore_infos: &sig_xfer,
                    };
                    let r2 = (self.fns.queue_submit2)(
                        self.transfer_queue,
                        1,
                        &sub2,
                        self.transfer_fence,
                    );
                    if r2 != VK_SUCCESS {
                        let _ = (self.fns.wait_for_fences)(
                            self.device,
                            1,
                            &self.fence,
                            1,
                            2_000_000_000,
                        );
                        return Err(format!(
                            "vkQueueSubmit2(split transfer copy) failed (VkResult={r2})"
                        ));
                    }

                    let reacq_cb = VkCommandBufferSubmitInfo {
                        s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
                        p_next: null(),
                        command_buffer: self.reacquire_cmd_buf,
                        device_mask: 0,
                    };
                    let wait_xfer = decode_semaphore_submit_info(
                        self.transfer_done_sem,
                        VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR,
                    );
                    let sub3 = VkSubmitInfo2 {
                        s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
                        p_next: null(),
                        flags: 0,
                        wait_semaphore_info_count: 1,
                        p_wait_semaphore_infos: &wait_xfer,
                        command_buffer_info_count: 1,
                        p_command_buffer_infos: &reacq_cb,
                        signal_semaphore_info_count: 0,
                        p_signal_semaphore_infos: null(),
                    };
                    let r3 = (self.fns.queue_submit2)(
                        self.queue,
                        1,
                        &sub3,
                        self.reacquire_fence,
                    );
                    if r3 != VK_SUCCESS {
                        let partial = [self.fence, self.transfer_fence];
                        let _ = (self.fns.wait_for_fences)(
                            self.device,
                            2,
                            partial.as_ptr(),
                            1,
                            2_000_000_000,
                        );
                        return Err(format!(
                            "vkQueueSubmit2(split decode reacquire) failed (VkResult={r3})"
                        ));
                    }

                    let all_fences = [self.fence, self.transfer_fence, self.reacquire_fence];
                    let wait_res = (self.fns.wait_for_fences)(
                        self.device,
                        all_fences.len() as u32,
                        all_fences.as_ptr(),
                        1,
                        2_000_000_000,
                    );
                    if wait_res != VK_SUCCESS {
                        return Err(format!(
                            "vkWaitForFences(split Vulkan Video decode/transfer) failed (VkResult={wait_res})"
                        ));
                    }
                }
            } else {
                // Decode-only pass (no staging transfer readback required).
                if (self.fns.end_cmd_buf)(self.cmd_buf) != VK_SUCCESS {
                    return Err("vkEndCommandBuffer failed".into());
                }
                let cb_info = VkCommandBufferSubmitInfo {
                    s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
                    p_next: null(),
                    command_buffer: self.cmd_buf,
                    device_mask: 0,
                };
                let submit = VkSubmitInfo2 {
                    s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
                    p_next: null(),
                    flags: 0,
                    wait_semaphore_info_count: 0,
                    p_wait_semaphore_infos: null(),
                    command_buffer_info_count: 1,
                    p_command_buffer_infos: &cb_info,
                    signal_semaphore_info_count: 0,
                    p_signal_semaphore_infos: null(),
                };
                let sub_res = (self.fns.queue_submit2)(self.queue, 1, &submit, self.fence);
                if sub_res != VK_SUCCESS {
                    return Err(format!(
                        "vkQueueSubmit2(Vulkan Video decode) failed (VkResult={sub_res})"
                    ));
                }
                let wait_res =
                    (self.fns.wait_for_fences)(self.device, 1, &self.fence, 1, 2_000_000_000);
                if wait_res != VK_SUCCESS {
                    return Err(format!(
                        "vkWaitForFences(Vulkan Video decode) failed (VkResult={wait_res})"
                    ));
                }
                return Ok(None);
            }
        }

        let (Some((_, _, _, out_w, out_h)), Some((_, p1_offset, p2_offset, cw))) =
            (readback, copy_plan)
        else {
            return Ok(None);
        };
        let width = out_w as usize;
        let height = out_h as usize;
        let mut stg_ptr = null_mut();
        if unsafe {
            (self.fns.map_mem)(
                self.device,
                self.staging_mem,
                0,
                self.staging_size,
                0,
                &mut stg_ptr,
            )
        } != VK_SUCCESS
            || stg_ptr.is_null()
        {
            return Err("vkMapMemory(staging decoded picture) failed".into());
        }
        let picture = {
            let buf = unsafe {
                std::slice::from_raw_parts(stg_ptr as *const u8, self.staging_size as usize)
            };
            let y_pitch = width * spec.bytes_per_sample;
            match spec.layout {
                VulkanDecodePlaneLayout::Monochrome => {
                    unpack_mono_to_yuv(buf, width, height, spec, 0, y_pitch)
                }
                VulkanDecodePlaneLayout::SemiPlanar2 => {
                    if spec.bit_depth == 8 {
                        let uv_pitch = cw * 2;
                        unpack_2plane_8_to_yuv(
                            buf,
                            width,
                            height,
                            spec.subsampling_x,
                            spec.subsampling_y,
                            0,
                            y_pitch,
                            p1_offset,
                            uv_pitch,
                        )
                    } else {
                        let uv_pitch = cw * 4;
                        unpack_2plane_16_to_yuv(
                            buf,
                            width,
                            height,
                            spec.bit_depth,
                            spec.msb_shift,
                            spec.subsampling_x,
                            spec.subsampling_y,
                            0,
                            y_pitch,
                            p1_offset,
                            uv_pitch,
                        )
                    }
                }
                VulkanDecodePlaneLayout::Planar3 => {
                    let c_pitch = cw * spec.bytes_per_sample;
                    unpack_3plane_to_yuv(
                        buf,
                        width,
                        height,
                        spec,
                        0,
                        y_pitch,
                        p1_offset,
                        c_pitch,
                        p2_offset,
                        c_pitch,
                    )
                }
            }
        };
        unsafe {
            (self.fns.unmap_mem)(self.device, self.staging_mem);
        }
        Ok(Some(picture?))
    }

    /// Decode one H.264 access unit into a planar YUV 4:2:0 picture.
    pub fn decode(
        &mut self,
        sample: &[u8],
        sets: &H264ParameterSets,
    ) -> Result<DecodedPicture, String> {
        if self.codec != VideoCodec::H264 {
            return Err(format!(
                "VulkanVideoDecoder::decode called on a {:?} session",
                self.codec
            ));
        }
        let (slice_stream, slice_offsets, first_slice_nal) = extract_slice_only_bitstream(sample)?;
        let header = parse_slice_header_with_state(&first_slice_nal, sets, &mut self.poc_state)?;
        let aligned_range = self.upload_bitstream(&slice_stream)?;

        let need_reset = !self.session_initialized || header.idr_pic_flag;
        if need_reset {
            self.dpb_slot_active.fill(false);
        }
        if header.idr_pic_flag {
            self.active_refs.clear();
        }

        let setup_slot_idx = self.pick_dpb_slot();

        let mut std_flags = StdVideoDecodeH264PictureInfoFlags::default();
        std_flags.set(
            StdVideoDecodeH264PictureInfoFlags::FIELD_PIC_FLAG,
            header.field_pic_flag,
        );
        std_flags.set(StdVideoDecodeH264PictureInfoFlags::IS_INTRA, header.is_intra);
        std_flags.set(
            StdVideoDecodeH264PictureInfoFlags::IDR_PIC_FLAG,
            header.idr_pic_flag,
        );
        std_flags.set(
            StdVideoDecodeH264PictureInfoFlags::BOTTOM_FIELD_FLAG,
            header.bottom_field_flag,
        );
        std_flags.set(
            StdVideoDecodeH264PictureInfoFlags::IS_REFERENCE,
            header.is_reference,
        );
        let std_picture = StdVideoDecodeH264PictureInfo {
            flags: std_flags,
            seq_parameter_set_id: header.seq_parameter_set_id,
            pic_parameter_set_id: header.pic_parameter_set_id,
            reserved1: 0,
            reserved2: 0,
            frame_num: header.frame_num,
            idr_pic_id: header.idr_pic_id,
            pic_order_cnt: header.pic_order_cnt,
        };

        let mut setup_flags = StdVideoDecodeH264ReferenceInfoFlags::default();
        if header.field_pic_flag {
            if header.bottom_field_flag {
                setup_flags.set(StdVideoDecodeH264ReferenceInfoFlags::BOTTOM_FIELD_FLAG, true);
            } else {
                setup_flags.set(StdVideoDecodeH264ReferenceInfoFlags::TOP_FIELD_FLAG, true);
            }
        }
        let setup_reference = StdVideoDecodeH264ReferenceInfo {
            flags: setup_flags,
            frame_num: header.frame_num,
            reserved: 0,
            pic_order_cnt: header.pic_order_cnt,
        };
        let setup_slot_info = VkVideoDecodeH264DpbSlotInfoKHR {
            s_type: VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_DPB_SLOT_INFO_KHR,
            p_next: null(),
            p_std_reference_info: &setup_reference,
        };

        let active_snapshot: Vec<ActiveDpbRef> = if header.idr_pic_flag {
            Vec::new()
        } else {
            self.active_refs
                .iter()
                .rev()
                .take(self.max_active_refs)
                .copied()
                .collect()
        };
        let mut ref_std_infos: Vec<StdVideoDecodeH264ReferenceInfo> =
            Vec::with_capacity(active_snapshot.len());
        let mut ref_resources: Vec<VkVideoPictureResourceInfoKHR> =
            Vec::with_capacity(active_snapshot.len());
        for r in &active_snapshot {
            let mut flags = StdVideoDecodeH264ReferenceInfoFlags::default();
            if r.field_pic_flag {
                if r.bottom_field_flag {
                    flags.set(StdVideoDecodeH264ReferenceInfoFlags::BOTTOM_FIELD_FLAG, true);
                } else {
                    flags.set(StdVideoDecodeH264ReferenceInfoFlags::TOP_FIELD_FLAG, true);
                }
            }
            ref_std_infos.push(StdVideoDecodeH264ReferenceInfo {
                flags,
                frame_num: r.frame_num,
                reserved: 0,
                pic_order_cnt: r.pic_order_cnt,
            });
            let (_, ref_view, ref_layer) = self.dpb_slot_binding(r.slot);
            ref_resources.push(VkVideoPictureResourceInfoKHR {
                s_type: VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
                p_next: null(),
                coded_offset: VkOffset2D { x: 0, y: 0 },
                coded_extent: VkExtent2D {
                    width: self.width,
                    height: self.height,
                },
                base_array_layer: ref_layer,
                image_view_binding: ref_view,
            });
        }
        let ref_dpb_infos: Vec<VkVideoDecodeH264DpbSlotInfoKHR> = ref_std_infos
            .iter()
            .map(|std_ref| VkVideoDecodeH264DpbSlotInfoKHR {
                s_type: VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_DPB_SLOT_INFO_KHR,
                p_next: null(),
                p_std_reference_info: std_ref as *const StdVideoDecodeH264ReferenceInfo,
            })
            .collect();
        let ref_slots: Vec<VkVideoReferenceSlotInfoKHR> = active_snapshot
            .iter()
            .enumerate()
            .map(|(i, r)| VkVideoReferenceSlotInfoKHR {
                s_type: VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR,
                p_next: (&ref_dpb_infos[i] as *const VkVideoDecodeH264DpbSlotInfoKHR).cast(),
                slot_index: r.slot as i32,
                p_picture_resource: &ref_resources[i],
            })
            .collect();

        let (setup_img, setup_view, setup_layer) = self.dpb_slot_binding(setup_slot_idx);
        let setup_resource = VkVideoPictureResourceInfoKHR {
            s_type: VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
            p_next: null(),
            coded_offset: VkOffset2D { x: 0, y: 0 },
            coded_extent: VkExtent2D {
                width: self.width,
                height: self.height,
            },
            base_array_layer: setup_layer,
            image_view_binding: setup_view,
        };
        let dst_resource = if self.coincide {
            setup_resource
        } else {
            VkVideoPictureResourceInfoKHR {
                s_type: VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
                p_next: null(),
                coded_offset: VkOffset2D { x: 0, y: 0 },
                coded_extent: VkExtent2D {
                    width: self.width,
                    height: self.height,
                },
                base_array_layer: 0,
                image_view_binding: self.dst_view,
            }
        };
        let setup_slot = VkVideoReferenceSlotInfoKHR {
            s_type: VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR,
            p_next: (&setup_slot_info as *const VkVideoDecodeH264DpbSlotInfoKHR).cast(),
            slot_index: setup_slot_idx as i32,
            p_picture_resource: &setup_resource,
        };

        let mut begin_slots: Vec<VkVideoReferenceSlotInfoKHR> =
            Vec::with_capacity(ref_slots.len() + 1);
        for rs in &ref_slots {
            begin_slots.push(VkVideoReferenceSlotInfoKHR {
                s_type: VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR,
                p_next: null(),
                slot_index: rs.slot_index,
                p_picture_resource: rs.p_picture_resource,
            });
        }
        // Per Vulkan Video spec & FFmpeg vulkan_decode.c, the setup picture resource
        // is declared in VkVideoBeginCodingInfoKHR as an inactive resource (slotIndex = -1).
        begin_slots.push(VkVideoReferenceSlotInfoKHR {
            s_type: VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR,
            p_next: null(),
            slot_index: -1,
            p_picture_resource: &setup_resource,
        });

        let picture_info = VkVideoDecodeH264PictureInfoKHR {
            s_type: VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_PICTURE_INFO_KHR,
            p_next: null(),
            p_std_picture_info: &std_picture,
            slice_count: slice_offsets.len() as u32,
            p_slice_offsets: slice_offsets.as_ptr(),
        };
        let decode_info = VkVideoDecodeInfoKHR {
            s_type: VK_STRUCTURE_TYPE_VIDEO_DECODE_INFO_KHR,
            p_next: (&picture_info as *const VkVideoDecodeH264PictureInfoKHR).cast(),
            flags: 0,
            src_buffer: self.src_buf,
            src_buffer_offset: 0,
            src_buffer_range: aligned_range,
            dst_picture_resource: dst_resource,
            p_setup_reference_slot: &setup_slot,
            reference_slot_count: ref_slots.len() as u32,
            p_reference_slots: if ref_slots.is_empty() {
                null()
            } else {
                ref_slots.as_ptr()
            },
        };

        let (output_img, output_layer) = if self.coincide {
            (setup_img, setup_layer)
        } else {
            (self.dst_img, 0)
        };
        let output_video_layout = if self.coincide {
            VK_IMAGE_LAYOUT_VIDEO_DECODE_DPB_KHR
        } else {
            VK_IMAGE_LAYOUT_VIDEO_DECODE_DST_KHR
        };

        let picture = self
            .execute_decode_and_readback(
                need_reset,
                aligned_range,
                Some((&begin_slots, &decode_info)),
                Some((output_img, output_video_layout, output_layer, self.width, self.height)),
            )?
            .ok_or_else(|| "Vulkan Video H.264 decode produced no picture".to_string())?;

        self.dpb_slot_active[setup_slot_idx] = true;
        if header.is_reference {
            self.active_refs.push(ActiveDpbRef {
                slot: setup_slot_idx,
                frame_num: header.frame_num,
                pic_order_cnt: header.pic_order_cnt,
                field_pic_flag: header.field_pic_flag,
                bottom_field_flag: header.bottom_field_flag,
            });
            while self.active_refs.len() > self.max_active_refs {
                self.active_refs.remove(0);
            }
        }

        Ok(picture)
    }

    /// Rebuild `VkVideoSessionParametersKHR` whenever an in-band AV1
    /// `OBU_SEQUENCE_HEADER` updates sequence flags relative to `av1C` extradata
    /// (for example, SVT-AV1 writes minimal flags in `av1C` and enables
    /// `enable_intra_edge_filter`, `enable_interintra_compound`,
    /// `enable_warped_motion`, and `enable_cdef` in-band on the first keyframe).
    fn sync_av1_session_params(&mut self) -> Result<(), String> {
        let Some(av1) = self.av1.as_ref() else {
            return Err("AV1 decoder state missing".into());
        };
        let seq = av1.parser.sequence();
        if seq.header.obu == av1.active_seq_obu {
            return Ok(());
        }
        if seq.width > self.width
            || seq.height > self.height
            || seq.width < 16
            || seq.height < 16
            || (self.format_spec.subsampling_x && !self.format_spec.mono_chrome && seq.width % 2 != 0)
            || (self.format_spec.subsampling_y && !self.format_spec.mono_chrome && seq.height % 2 != 0)
        {
            return Err(format!(
                "In-band AV1 sequence header dimensions {}x{} exceed open Vulkan Video session {}x{}",
                seq.width, seq.height, self.width, self.height
            ));
        }
        if seq.header.sequence_header.seq_profile != av1.session_profile
            || seq.mono_chrome != self.format_spec.mono_chrome
            || (!seq.mono_chrome
                && (seq.subsampling_x != self.format_spec.subsampling_x
                    || seq.subsampling_y != self.format_spec.subsampling_y))
            || seq.bit_depth != self.format_spec.bit_depth
        {
            return Err(format!(
                "In-band AV1 sequence header format change (profile={}, {}-bit, mono={}, subsampling={}x{}) incompatible with open Vulkan Video session",
                seq.header.sequence_header.seq_profile,
                seq.bit_depth,
                seq.mono_chrome,
                seq.subsampling_x,
                seq.subsampling_y
            ));
        }
        let needs_grain = seq.header.sequence_header.flags.get(
            crate::vulkan_video::av1::StdVideoAV1SequenceHeaderFlags::FILM_GRAIN_PARAMS_PRESENT,
        );
        if needs_grain && !av1.film_grain_enabled {
            return Err(
                "In-band AV1 sequence header enables film grain on a Vulkan Video session opened without film_grain_support"
                    .into(),
            );
        }

        let std_seq = seq.header.std_sequence_header();
        let av1_params_ci = VkVideoDecodeAV1SessionParametersCreateInfoKHR {
            s_type: VK_STRUCTURE_TYPE_VIDEO_DECODE_AV1_SESSION_PARAMETERS_CREATE_INFO_KHR,
            p_next: null(),
            p_std_sequence_header: &std_seq,
        };
        let vsp_ci = VkVideoSessionParametersCreateInfoKHR {
            s_type: VK_STRUCTURE_TYPE_VIDEO_SESSION_PARAMETERS_CREATE_INFO_KHR,
            p_next: (&av1_params_ci as *const VkVideoDecodeAV1SessionParametersCreateInfoKHR).cast(),
            flags: 0,
            video_session_parameters_template: 0,
            video_session: self.session,
        };
        let mut new_params = 0u64;
        let vsp_res = unsafe {
            (self.fns.create_vsp)(self.device, &vsp_ci, null_mut(), &mut new_params)
        };
        if vsp_res != VK_SUCCESS {
            return Err(format!(
                "vkCreateVideoSessionParametersKHR(AV1 in-band sequence update) failed (VkResult={vsp_res})"
            ));
        }
        let old_params = self.session_params;
        self.session_params = new_params;
        if old_params != 0 {
            unsafe {
                (self.destroy.destroy_video_params)(self.device, old_params, null_mut());
            }
        }
        let new_obu = seq.header.obu.clone();
        if let Some(av1_mut) = self.av1.as_mut() {
            av1_mut.active_seq_obu = new_obu;
        }
        self.session_initialized = false;
        Ok(())
    }

    /// Decode one AV1 temporal unit (containing one or more coded frames and/or
    /// `show_existing_frame` directives) on the Vulkan Video AV1 decode queue.
    ///
    /// Returns every displayed picture emitted by the temporal unit in output
    /// order (empty when a temporal unit carries only non-shown reference frames).
    pub fn decode_av1(&mut self, temporal_unit: &[u8]) -> Result<Vec<DecodedPicture>, String> {
        if self.codec != VideoCodec::Av1 {
            return Err(format!(
                "VulkanVideoDecoder::decode_av1 called on a {:?} session",
                self.codec
            ));
        }
        let parsed_frames = {
            let av1 = self
                .av1
                .as_mut()
                .ok_or_else(|| "AV1 decoder state missing".to_string())?;
            av1.parser.parse_temporal_unit(temporal_unit)?
        };
        self.sync_av1_session_params()?;

        let mut outputs = Vec::new();
        for parsed in parsed_frames {
            match parsed {
                Av1ParsedFrame::ShowExisting {
                    frame_to_show_map_idx,
                    refresh_key_frame,
                } => {
                    let (dpb_slot, out_w, out_h, cached) = self
                        .av1
                        .as_ref()
                        .unwrap()
                        .resolve_show_existing(frame_to_show_map_idx)?;
                    if self.coincide {
                        let (dpb_img, _, dpb_layer) = self.dpb_slot_binding(dpb_slot);
                        let pic = self
                            .execute_decode_and_readback(
                                false,
                                0,
                                None,
                                Some((
                                    dpb_img,
                                    VK_IMAGE_LAYOUT_VIDEO_DECODE_DPB_KHR,
                                    dpb_layer,
                                    out_w,
                                    out_h,
                                )),
                            )?
                            .ok_or_else(|| {
                                "AV1 show_existing_frame GPU readback returned no picture"
                                    .to_string()
                            })?;
                        outputs.push(pic);
                    } else {
                        let pic = cached.ok_or_else(|| {
                            format!(
                                "AV1 show_existing_frame slot {frame_to_show_map_idx} has no cached distinct-mode picture"
                            )
                        })?;
                        outputs.push(pic);
                    }
                    self.av1
                        .as_mut()
                        .unwrap()
                        .commit_show_existing(dpb_slot, refresh_key_frame);
                }
                Av1ParsedFrame::Coded(frame) => {
                    if frame.frame_width > self.width
                        || frame.frame_height > self.height
                        || frame.frame_width < 16
                        || frame.frame_height < 16
                        || (self.format_spec.subsampling_x
                            && !self.format_spec.mono_chrome
                            && frame.frame_width % 2 != 0)
                        || (self.format_spec.subsampling_y
                            && !self.format_spec.mono_chrome
                            && frame.frame_height % 2 != 0)
                    {
                        return Err(format!(
                            "AV1 frame dimensions {}x{} incompatible with Vulkan Video session extent {}x{}",
                            frame.frame_width, frame.frame_height, self.width, self.height
                        ));
                    }
                    let apply_grain = frame
                        .flags
                        .get(StdVideoDecodeAV1PictureInfoFlags::APPLY_GRAIN);
                    if apply_grain && !self.av1.as_ref().unwrap().film_grain_enabled {
                        return Err(
                            "AV1 frame enables film grain on a Vulkan Video session without film_grain_support"
                                .into(),
                        );
                    }
                    let aligned_range = self.upload_bitstream(&frame.bitstream)?;

                    let is_key_reset = frame.frame_type == STD_VIDEO_AV1_FRAME_TYPE_KEY
                        && frame.refresh_frame_flags == 0xFF;
                    let need_reset = !self.session_initialized || is_key_reset;
                    if need_reset {
                        self.dpb_slot_active.fill(false);
                    }
                    if is_key_reset {
                        if let Some(av1) = self.av1.as_mut() {
                            av1.ref_dpb_map = [None; STD_VIDEO_AV1_NUM_REF_FRAMES];
                            av1.slot_ref_info.fill(None);
                            av1.slot_cached_pic.fill(None);
                        }
                    }

                    // Map AV1 reference names (LAST_FRAME..=ALTREF_FRAME) to Vulkan DPB slots
                    // and deduplicate slots for VkVideoDecodeInfoKHR::p_reference_slots.
                    let mut ref_name_slot_indices = [-1i32; VK_MAX_VIDEO_AV1_REFERENCES_PER_FRAME];
                    let mut unique_ref_slots: Vec<(usize, StdVideoDecodeAV1ReferenceInfo)> =
                        Vec::new();
                    if !frame.is_intra() {
                        let av1 = self.av1.as_ref().unwrap();
                        for name_idx in 0..STD_VIDEO_AV1_REFS_PER_FRAME {
                            let av1_ref_buf = usize::from(frame.ref_frame_idx[name_idx]);
                            if let Some(dpb_slot) = av1.ref_dpb_map[av1_ref_buf] {
                                ref_name_slot_indices[name_idx] = dpb_slot as i32;
                                if !unique_ref_slots.iter().any(|(s, _)| *s == dpb_slot) {
                                    let mut rinfo =
                                        av1.slot_ref_info[dpb_slot].unwrap_or_default();
                                    if self.quirk_av1_offset {
                                        rinfo.saved_order_hints =
                                            shift_av1_order_hints_for_quirk(rinfo.saved_order_hints);
                                    }
                                    unique_ref_slots.push((dpb_slot, rinfo));
                                }
                            }
                        }
                    }
                    let used_dpb_slots: Vec<usize> =
                        unique_ref_slots.iter().map(|(s, _)| *s).collect();
                    let setup_slot_idx = self.pick_av1_dpb_slot(&used_dpb_slots);

                    let std_tile_info = frame.tile_info.as_std();
                    let mut std_picture = frame.std_picture_info(&std_tile_info);
                    if self.quirk_av1_offset {
                        std_picture.order_hints =
                            shift_av1_order_hints_for_quirk(std_picture.order_hints);
                    }
                    let stored_ref_info = frame.reference_info();
                    // Per FFmpeg vulkan_av1.c (vk_av1_fill_pict is_current=1), the current
                    // setup reference info carries SavedOrderHints = [0; 8] while stored
                    // slot_ref_info retains the frame's OrderHints for subsequent references.
                    let mut setup_ref_info = stored_ref_info;
                    setup_ref_info.saved_order_hints = [0; STD_VIDEO_AV1_NUM_REF_FRAMES];
                    let setup_dpb_info = VkVideoDecodeAV1DpbSlotInfoKHR {
                        s_type: VK_STRUCTURE_TYPE_VIDEO_DECODE_AV1_DPB_SLOT_INFO_KHR,
                        p_next: null(),
                        p_std_reference_info: &setup_ref_info,
                    };

                    let mut ref_resources: Vec<VkVideoPictureResourceInfoKHR> =
                        Vec::with_capacity(unique_ref_slots.len());
                    for &(dpb_slot, _) in &unique_ref_slots {
                        let (rw, rh) = self.av1.as_ref().unwrap().slot_extent[dpb_slot];
                        let (_, ref_view, ref_layer) = self.dpb_slot_binding(dpb_slot);
                        ref_resources.push(VkVideoPictureResourceInfoKHR {
                            s_type: VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
                            p_next: null(),
                            coded_offset: VkOffset2D { x: 0, y: 0 },
                            coded_extent: VkExtent2D {
                                width: rw,
                                height: rh,
                            },
                            base_array_layer: ref_layer,
                            image_view_binding: ref_view,
                        });
                    }
                    let ref_dpb_infos: Vec<VkVideoDecodeAV1DpbSlotInfoKHR> = unique_ref_slots
                        .iter()
                        .map(|(_, rinfo)| VkVideoDecodeAV1DpbSlotInfoKHR {
                            s_type: VK_STRUCTURE_TYPE_VIDEO_DECODE_AV1_DPB_SLOT_INFO_KHR,
                            p_next: null(),
                            p_std_reference_info: rinfo as *const StdVideoDecodeAV1ReferenceInfo,
                        })
                        .collect();
                    let ref_slots: Vec<VkVideoReferenceSlotInfoKHR> = unique_ref_slots
                        .iter()
                        .enumerate()
                        .map(|(i, &(dpb_slot, _))| VkVideoReferenceSlotInfoKHR {
                            s_type: VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR,
                            p_next: (&ref_dpb_infos[i] as *const VkVideoDecodeAV1DpbSlotInfoKHR)
                                .cast(),
                            slot_index: dpb_slot as i32,
                            p_picture_resource: &ref_resources[i],
                        })
                        .collect();

                    let (setup_img, setup_view, setup_layer) =
                        self.dpb_slot_binding(setup_slot_idx);
                    let setup_resource = VkVideoPictureResourceInfoKHR {
                        s_type: VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
                        p_next: null(),
                        coded_offset: VkOffset2D { x: 0, y: 0 },
                        coded_extent: VkExtent2D {
                            width: frame.frame_width,
                            height: frame.frame_height,
                        },
                        base_array_layer: setup_layer,
                        image_view_binding: setup_view,
                    };
                    let use_distinct_dst = !self.coincide || apply_grain;
                    if use_distinct_dst && self.dst_img == 0 {
                        return Err(
                            "AV1 frame requires distinct decode output image (film grain) that was not allocated"
                                .into(),
                        );
                    }
                    let dst_resource = if use_distinct_dst {
                        VkVideoPictureResourceInfoKHR {
                            s_type: VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
                            p_next: null(),
                            coded_offset: VkOffset2D { x: 0, y: 0 },
                            coded_extent: VkExtent2D {
                                width: frame.frame_width,
                                height: frame.frame_height,
                            },
                            base_array_layer: 0,
                            image_view_binding: self.dst_view,
                        }
                    } else {
                        setup_resource
                    };
                    let setup_slot = VkVideoReferenceSlotInfoKHR {
                        s_type: VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR,
                        p_next: (&setup_dpb_info as *const VkVideoDecodeAV1DpbSlotInfoKHR).cast(),
                        slot_index: setup_slot_idx as i32,
                        p_picture_resource: &setup_resource,
                    };

                    // Always bind the setup slot in VkVideoBeginCodingInfoKHR as an inactive
                    // resource (slotIndex = -1) and attach p_setup_reference_slot, matching
                    // FFmpeg vulkan_decode.c / vulkan_av1.c and NVIDIA vk_video_samples.
                    let mut begin_slots: Vec<VkVideoReferenceSlotInfoKHR> =
                        Vec::with_capacity(ref_slots.len() + 1);
                    for rs in &ref_slots {
                        begin_slots.push(VkVideoReferenceSlotInfoKHR {
                            s_type: VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR,
                            p_next: null(),
                            slot_index: rs.slot_index,
                            p_picture_resource: rs.p_picture_resource,
                        });
                    }
                    begin_slots.push(VkVideoReferenceSlotInfoKHR {
                        s_type: VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR,
                        p_next: null(),
                        slot_index: -1,
                        p_picture_resource: &setup_resource,
                    });

                    let av1_pic_info = VkVideoDecodeAV1PictureInfoKHR {
                        s_type: VK_STRUCTURE_TYPE_VIDEO_DECODE_AV1_PICTURE_INFO_KHR,
                        p_next: null(),
                        p_std_picture_info: &std_picture,
                        reference_name_slot_indices: ref_name_slot_indices,
                        frame_header_offset: frame.frame_header_offset,
                        tile_count: frame.tile_offsets.len() as u32,
                        p_tile_offsets: frame.tile_offsets.as_ptr(),
                        p_tile_sizes: frame.tile_sizes.as_ptr(),
                    };
                    let decode_info = VkVideoDecodeInfoKHR {
                        s_type: VK_STRUCTURE_TYPE_VIDEO_DECODE_INFO_KHR,
                        p_next: (&av1_pic_info as *const VkVideoDecodeAV1PictureInfoKHR).cast(),
                        flags: 0,
                        src_buffer: self.src_buf,
                        src_buffer_offset: 0,
                        src_buffer_range: aligned_range,
                        dst_picture_resource: dst_resource,
                        p_setup_reference_slot: &setup_slot,
                        reference_slot_count: ref_slots.len() as u32,
                        p_reference_slots: if ref_slots.is_empty() {
                            null()
                        } else {
                            ref_slots.as_ptr()
                        },
                    };

                    // In DISTINCT mode we also read back non-shown refreshed frames so a later
                    // `show_existing_frame` can emit the GPU-decoded pixels without requiring
                    // `TRANSFER_SRC_BIT` on DPB-only images.
                    let need_readback =
                        frame.show_frame || (!self.coincide && frame.refresh_frame_flags != 0);
                    let readback_spec = if need_readback {
                        let (out_img, out_layout, out_layer) = if use_distinct_dst {
                            (self.dst_img, VK_IMAGE_LAYOUT_VIDEO_DECODE_DST_KHR, 0)
                        } else {
                            (
                                setup_img,
                                VK_IMAGE_LAYOUT_VIDEO_DECODE_DPB_KHR,
                                setup_layer,
                            )
                        };
                        Some((
                            out_img,
                            out_layout,
                            out_layer,
                            frame.frame_width,
                            frame.frame_height,
                        ))
                    } else {
                        None
                    };

                    let decoded_pic = self.execute_decode_and_readback(
                        need_reset,
                        aligned_range,
                        Some((&begin_slots, &decode_info)),
                        readback_spec,
                    )?;

                    // Update DPB slot state and AV1 logical reference map per AV1 §7.20.
                    self.dpb_slot_active[setup_slot_idx] = true;
                    if frame.refresh_frame_flags != 0 {
                        let av1 = self.av1.as_mut().unwrap();
                        av1.slot_ref_info[setup_slot_idx] = Some(stored_ref_info);
                        av1.slot_extent[setup_slot_idx] = (frame.frame_width, frame.frame_height);
                        av1.slot_cached_pic[setup_slot_idx] = if !self.coincide {
                            decoded_pic.clone()
                        } else {
                            None
                        };
                        for r in 0..STD_VIDEO_AV1_NUM_REF_FRAMES {
                            if (frame.refresh_frame_flags & (1u8 << r)) != 0 {
                                av1.ref_dpb_map[r] = Some(setup_slot_idx);
                            }
                        }
                    }

                    if frame.show_frame {
                        let pic = decoded_pic.ok_or_else(|| {
                            "Vulkan Video AV1 decode produced no output for show_frame=1".to_string()
                        })?;
                        outputs.push(pic);
                    }
                }
            }
        }
        Ok(outputs)
    }
}

impl Drop for VulkanVideoDecoder {
    fn drop(&mut self) {
        unsafe {
            if self.staging_buf != 0 {
                (self.destroy.destroy_buffer)(self.device, self.staging_buf, null_mut());
            }
            if self.staging_mem != 0 {
                (self.destroy.free_mem)(self.device, self.staging_mem, null_mut());
            }
            if self.src_buf != 0 {
                (self.destroy.destroy_buffer)(self.device, self.src_buf, null_mut());
            }
            if self.src_mem != 0 {
                (self.destroy.free_mem)(self.device, self.src_mem, null_mut());
            }
            if self.dst_view != 0 {
                (self.destroy.destroy_image_view)(self.device, self.dst_view, null_mut());
            }
            if self.dst_img != 0 {
                (self.destroy.destroy_image)(self.device, self.dst_img, null_mut());
            }
            if self.dst_mem != 0 {
                (self.destroy.free_mem)(self.device, self.dst_mem, null_mut());
            }
            for &view in &self.dpb_views {
                if view != 0 {
                    (self.destroy.destroy_image_view)(self.device, view, null_mut());
                }
            }
            for &img in &self.dpb_imgs {
                if img != 0 {
                    (self.destroy.destroy_image)(self.device, img, null_mut());
                }
            }
            for &mem in &self.dpb_mems {
                if mem != 0 {
                    (self.destroy.free_mem)(self.device, mem, null_mut());
                }
            }
            if self.session_params != 0 {
                (self.destroy.destroy_video_params)(self.device, self.session_params, null_mut());
            }
            if self.session != 0 {
                (self.destroy.destroy_video_session)(self.device, self.session, null_mut());
            }
            for &mem in &self.session_mems {
                if mem != 0 {
                    (self.destroy.free_mem)(self.device, mem, null_mut());
                }
            }
            if self.decode_done_sem != 0 {
                (self.destroy.destroy_semaphore)(self.device, self.decode_done_sem, null_mut());
            }
            if self.transfer_done_sem != 0 {
                (self.destroy.destroy_semaphore)(self.device, self.transfer_done_sem, null_mut());
            }
            if self.reacquire_fence != 0 {
                (self.destroy.destroy_fence)(self.device, self.reacquire_fence, null_mut());
            }
            if self.transfer_fence != 0 {
                (self.destroy.destroy_fence)(self.device, self.transfer_fence, null_mut());
            }
            if self.fence != 0 {
                (self.destroy.destroy_fence)(self.device, self.fence, null_mut());
            }
            if self.transfer_cmd_pool != 0 {
                (self.destroy.destroy_cmd_pool)(self.device, self.transfer_cmd_pool, null_mut());
            }
            if self.cmd_pool != 0 {
                (self.destroy.destroy_cmd_pool)(self.device, self.cmd_pool, null_mut());
            }
            if !self.device.is_null() {
                (self.destroy.destroy_device)(self.device, null_mut());
            }
            if !self.instance.is_null() {
                (self.destroy.destroy_instance)(self.instance, null_mut());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn the_decode_structures_keep_the_layout_of_the_specification() {
        assert_eq!(size_of::<VkVideoDecodeH264ProfileInfoKHR>(), 24);
        assert_eq!(size_of::<VkVideoDecodeH264PictureInfoKHR>(), 40);
        assert_eq!(size_of::<VkVideoDecodeH264DpbSlotInfoKHR>(), 24);
        assert_eq!(size_of::<VkVideoDecodeH264SessionParametersAddInfoKHR>(), 48);
        assert_eq!(size_of::<VkVideoDecodeH264SessionParametersCreateInfoKHR>(), 32);
        assert_eq!(size_of::<VkVideoDecodeInfoKHR>(), 120);
        assert_eq!(size_of::<VkVideoDecodeUsageInfoKHR>(), 24);
        assert_eq!(size_of::<VkPhysicalDevicePropertiesRaw>(), 824);
        #[cfg(target_pointer_width = "64")]
        assert_eq!(size_of::<VkPhysicalDeviceProperties2Raw>(), 840);
    }

    #[test]
    fn extract_slice_only_bitstream_strips_sps_pps_sei_and_tracks_slice_offsets() {
        let mut au = Vec::new();
        for nalu in [
            &[0x67u8, 0x4D, 0x40][..],
            &[0x68u8, 0xEE][..],
            &[0x06u8, 0x05, 0x00][..],
            &[0x65u8, 0x88, 0x84][..],
            &[0x65u8, 0x99, 0xAA, 0xBB][..],
        ] {
            au.extend_from_slice(&(nalu.len() as u32).to_be_bytes());
            au.extend_from_slice(nalu);
        }
        let (stream, offsets, first) =
            extract_slice_only_bitstream(&au).expect("slices extract cleanly");
        assert_eq!(offsets, vec![0, 7]);
        assert_eq!(first, vec![0x65, 0x88, 0x84]);
        assert_eq!(
            stream,
            vec![0, 0, 0, 1, 0x65, 0x88, 0x84, 0, 0, 0, 1, 0x65, 0x99, 0xAA, 0xBB]
        );
    }

    #[test]
    fn unpack_nv12_to_yuv420p_handles_chroma_pitch_and_rejects_short_buffers() {
        let mut buf = Vec::new();
        for i in 0..16u8 {
            buf.push(10 + i);
        }
        buf.extend_from_slice(&[100, 200, 101, 201, 0xEE, 0xEE]);
        buf.extend_from_slice(&[102, 202, 103, 203, 0xEE, 0xEE]);

        let pic = unpack_nv12_to_yuv420p(&buf, 4, 4, 0, 4, 16, 6).expect("valid NV12 unpacks");
        assert_eq!(pic.y, (10u8..26).collect::<Vec<_>>());
        assert_eq!(pic.u, vec![100, 101, 102, 103]);
        assert_eq!(pic.v, vec![200, 201, 202, 203]);

        assert!(unpack_nv12_to_yuv420p(&buf[..20], 4, 4, 0, 4, 16, 6).is_err());
        assert!(unpack_nv12_to_yuv420p(&buf, 4, 4, 0, 4, 16, 2).is_err());
    }

    #[test]
    fn unpack_p010_to_yuv420p_converts_10bit_samples_with_rounding() {
        let mut buf = Vec::new();
        for i in 0..16u16 {
            let s10 = (16 + i * 4) << 6;
            buf.extend_from_slice(&s10.to_le_bytes());
        }
        // 2x2 chroma: U = 512 (>>2 = 128), V = 768 (>>2 = 192)
        for _ in 0..4 {
            buf.extend_from_slice(&(512u16 << 6).to_le_bytes());
            buf.extend_from_slice(&(768u16 << 6).to_le_bytes());
        }
        let pic = unpack_p010_to_yuv420p(&buf, 4, 4, 0, 8, 32, 8).expect("valid P010 unpacks");
        assert_eq!(pic.y[0], 4);
        assert_eq!(pic.y[1], 5);
        assert_eq!(pic.u, vec![128; 4]);
        assert_eq!(pic.v, vec![192; 4]);
    }

    #[test]
    fn av1_vulkan_dpb_show_existing_keyframe_refreshes_all_eight_logical_slots() {
        let seq_hdr = crate::vulkan_video::av1::av1_sequence_header(128, 64, 30, false);
        let seq = crate::vulkan_video::av1::parse_av1_sequence_header_for_decode(&seq_hdr.obu)
            .expect("seq parses");

        let make_pic = |fill: u8| DecodedPicture {
            width: 128,
            height: 64,
            bit_depth: 8,
            subsampling_x: true,
            subsampling_y: true,
            mono_chrome: false,
            y: vec![fill; 128 * 64],
            u: vec![128; 64 * 32],
            v: vec![128; 64 * 32],
            y16: Vec::new(),
            u16_plane: Vec::new(),
            v16_plane: Vec::new(),
        };
        let mut key0_info = StdVideoDecodeAV1ReferenceInfo::default();
        key0_info.frame_type = STD_VIDEO_AV1_FRAME_TYPE_KEY as u8;
        key0_info.order_hint = 0;

        let mut key1_info = StdVideoDecodeAV1ReferenceInfo::default();
        key1_info.frame_type = STD_VIDEO_AV1_FRAME_TYPE_KEY as u8;
        key1_info.order_hint = 12;

        let mut inter_info = StdVideoDecodeAV1ReferenceInfo::default();
        inter_info.frame_type = 1; // INTER
        inter_info.order_hint = 5;

        let mut state = Av1DecodeState {
            parser: Av1DecodeParser::new(seq),
            active_seq_obu: seq_hdr.obu,
            session_profile: 0,
            film_grain_enabled: false,
            // Logical slot 0 -> DPB 2 (inter), slot 3 -> DPB 1 (hidden key), others -> DPB 0 (key0).
            ref_dpb_map: [
                Some(2),
                Some(0),
                Some(0),
                Some(1),
                Some(0),
                Some(0),
                Some(0),
                Some(0),
            ],
            slot_ref_info: vec![Some(key0_info), Some(key1_info), Some(inter_info), None],
            slot_cached_pic: vec![
                Some(make_pic(32)),
                Some(make_pic(200)),
                Some(make_pic(96)),
                None,
            ],
            slot_extent: vec![(128, 64); 4],
        };

        // Non-key show_existing_frame (slot 0 -> DPB 2) must NOT alter ref_dpb_map.
        let (slot_inter, w, h, cached_inter) = state
            .resolve_show_existing(0)
            .expect("resolve inter show_existing");
        assert_eq!((slot_inter, w, h), (2, 128, 64));
        assert_eq!(cached_inter.unwrap().y[0], 96);
        state.commit_show_existing(slot_inter, false);
        assert_eq!(state.ref_dpb_map[0], Some(2));
        assert_eq!(state.ref_dpb_map[3], Some(1));
        assert_eq!(state.ref_dpb_map[5], Some(0));

        // Keyframe show_existing_frame (slot 3 -> DPB 1) must refresh all 8 logical slots to DPB 1,
        // keep DPB 1's ref_info and cached picture, and drop stale metadata on unreferenced slots.
        let (slot_key, kw, kh, cached_key) = state
            .resolve_show_existing(3)
            .expect("resolve key show_existing");
        assert_eq!((slot_key, kw, kh), (1, 128, 64));
        assert_eq!(cached_key.unwrap().y[0], 200);
        state.commit_show_existing(slot_key, true);

        assert_eq!(state.ref_dpb_map, [Some(1); STD_VIDEO_AV1_NUM_REF_FRAMES]);
        assert!(state.slot_ref_info[0].is_none());
        assert_eq!(state.slot_ref_info[1].unwrap().order_hint, 12);
        assert!(state.slot_ref_info[2].is_none());
        assert!(state.slot_cached_pic[0].is_none());
        assert_eq!(state.slot_cached_pic[1].as_ref().unwrap().y[0], 200);
        assert!(state.slot_cached_pic[2].is_none());

        // Subsequent show_existing_frame on slot 5 resolves to DPB 1 (the refreshed keyframe).
        let (slot_5, _, _, cached_5) = state
            .resolve_show_existing(5)
            .expect("resolve slot 5 after refresh");
        assert_eq!(slot_5, 1);
        assert_eq!(cached_5.unwrap().y[0], 200);
    }
}
