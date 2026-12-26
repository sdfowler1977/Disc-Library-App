//! The Vulkan Video hardware H.264 decoder.
//!
//! Drives the dedicated `VK_QUEUE_VIDEO_DECODE_BIT_KHR` queue family using
//! Khronos Vulkan 1.3 + `VK_KHR_video_queue` + `VK_KHR_video_decode_queue` +
//! `VK_KHR_video_decode_h264`:
//! - Chains `VkVideoDecodeCapabilitiesKHR` and `VkVideoDecodeH264CapabilitiesKHR`
//!   when querying capabilities per `VUID-vkGetPhysicalDeviceVideoCapabilitiesKHR-pVideoProfile-07183`.
//! - Feeds slice-only Annex-B access units with explicit `slice_count` and
//!   `p_slice_offsets` aligned to `minBitstreamBufferSizeAlignment`.
//! - Supports both `DPB_AND_OUTPUT_COINCIDE` and `DPB_AND_OUTPUT_DISTINCT`
//!   with `VK_IMAGE_TILING_OPTIMAL` images copied out via `vkCmdCopyImageToBuffer`
//!   into a host-visible staging buffer (explicitly handling 2-plane NV12
//!   `G8_B8R8_2PLANE_420_UNORM` plane 0 luma and plane 1 interleaved chroma).
//! - Resets DPB state cleanly on every IDR picture and tracks multi-reference
//!   DPB slots and ITU-T H.264 §8.2.1 Picture Order Counts accurately.

use super::*;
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

/// A picture a hardware decoder returns, in the planar YUV 4:2:0 shape the
/// product's own decoder produces.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedPicture {
    /// The width of the picture in pixels.
    pub width: u32,
    /// The height of the picture in pixels.
    pub height: u32,
    /// The luma plane, one row after another (`width * height` bytes).
    pub y: Vec<u8>,
    /// The blue difference chroma plane (`(width / 2) * (height / 2)` bytes).
    pub u: Vec<u8>,
    /// The red difference chroma plane (`(width / 2) * (height / 2)` bytes).
    pub v: Vec<u8>,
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

/// De-interleave an NV12 (`VK_FORMAT_G8_B8R8_2PLANE_420_UNORM`) staging buffer
/// into planar YUV 4:2:0 (`Y`, `U`, `V`).
///
/// Plane 0 holds `height` rows of `width` luma bytes (`y_pitch >= width`).
/// Plane 1 holds `height / 2` rows of `width / 2` interleaved `(U, V)` pairs
/// (2 bytes per chroma sample, so `uv_pitch >= (width / 2) * 2`).
/// Bounds are verified before any slice indexing so out-of-bounds reads cannot occur.
pub fn unpack_nv12_to_yuv420p(
    buf: &[u8],
    width: usize,
    height: usize,
    y_offset: usize,
    y_pitch: usize,
    uv_offset: usize,
    uv_pitch: usize,
) -> Result<DecodedPicture, String> {
    let chroma_w = width / 2;
    let chroma_h = height / 2;
    let uv_row_bytes = chroma_w * 2;
    if y_pitch < width || uv_pitch < uv_row_bytes {
        return Err(format!(
            "Invalid NV12 plane pitch: y_pitch={y_pitch} (min {width}), uv_pitch={uv_pitch} (min {uv_row_bytes})"
        ));
    }
    let y_end = y_offset
        .checked_add(height.saturating_sub(1).saturating_mul(y_pitch))
        .and_then(|v| v.checked_add(if height > 0 { width } else { 0 }))
        .ok_or_else(|| "NV12 luma plane bounds overflow".to_string())?;
    let uv_end = uv_offset
        .checked_add(chroma_h.saturating_sub(1).saturating_mul(uv_pitch))
        .and_then(|v| v.checked_add(if chroma_h > 0 { uv_row_bytes } else { 0 }))
        .ok_or_else(|| "NV12 chroma plane bounds overflow".to_string())?;
    if y_end > buf.len() || uv_end > buf.len() {
        return Err(format!(
            "NV12 buffer too small: len={}, y_end={y_end}, uv_end={uv_end}",
            buf.len()
        ));
    }

    let mut y = vec![0u8; width * height];
    let mut u = vec![0u8; chroma_w * chroma_h];
    let mut v = vec![0u8; chroma_w * chroma_h];

    for row in 0..height {
        let src_start = y_offset + row * y_pitch;
        y[row * width..(row + 1) * width].copy_from_slice(&buf[src_start..src_start + width]);
    }
    for row in 0..chroma_h {
        let src_start = uv_offset + row * uv_pitch;
        let chroma_row = &buf[src_start..src_start + uv_row_bytes];
        let dst_row = row * chroma_w;
        for col in 0..chroma_w {
            u[dst_row + col] = chroma_row[col * 2];
            v[dst_row + col] = chroma_row[col * 2 + 1];
        }
    }

    Ok(DecodedPicture {
        width: width as u32,
        height: height as u32,
        y,
        u,
        v,
    })
}

/// Active decoded picture reference held in a Vulkan DPB slot.
#[derive(Clone, Copy, Debug)]
struct ActiveDpbRef {
    slot: usize,
    frame_num: u16,
    pic_order_cnt: [i32; 2],
    field_pic_flag: bool,
    bottom_field_flag: bool,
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
    transfer_cmd_pool: u64,
    transfer_cmd_buf: P,
    fence: u64,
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
    dst_img: u64,
    dst_mem: u64,
    dst_view: u64,
    dst_layout_ready: bool,
    coincide: bool,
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
    fns: DecodeFns,
    destroy: DestroyFns,
}

// SAFETY: Vulkan Video session, command buffer, and mapped resources are exclusively owned by one decoder instance.
unsafe impl Send for VulkanVideoDecoder {}

/// The entry points the decoder calls for every picture.
struct DecodeFns {
    cmd_begin_video: FnCmdBeginVideo,
    cmd_control_video: FnCmdControlVideo,
    cmd_decode_video: FnCmdDecodeVideo,
    cmd_end_video: FnCmdEndVideo,
    cmd_pipeline_barrier: FnCmdPipelineBarrier,
    cmd_copy_image_to_buffer: FnCmdCopyImageToBuffer,
    reset_fences: FnResetFences,
    reset_cmd_buf: FnResetCmdBuf,
    begin_cmd_buf: FnBeginCmdBuf,
    end_cmd_buf: FnEndCmdBuf,
    queue_submit: FnQueueSubmit,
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

impl VulkanVideoDecoder {
    /// Open a hardware decoder for H.264 on a Vulkan Video physical device.
    pub fn open(
        codec: VideoCodec,
        width: u32,
        height: u32,
        sets: &H264ParameterSets,
    ) -> Result<Self, String> {
        if codec != VideoCodec::H264 {
            return Err(format!(
                "Vulkan Video hardware decoder does not implement {:?} (H.264 only)",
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

        let std_profile_idc = match first_sps.profile_idc {
            66 => 66,  // STD_VIDEO_H264_PROFILE_IDC_BASELINE
            77 => 77,  // STD_VIDEO_H264_PROFILE_IDC_MAIN
            100 => 100, // STD_VIDEO_H264_PROFILE_IDC_HIGH
            _ => 77,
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

        let mut chosen: Option<(
            P,
            String,
            u32,
            u32,
            VkVideoCapabilitiesKHR,
            VkVideoDecodeCapabilitiesKHR,
            u32,
        )> = None;
        let mut reasons: Vec<String> = Vec::new();

        for &pd in &phys_devs {
            let mut raw_props = VkPhysicalDevicePropertiesRaw { bytes: [0u8; 824] };
            unsafe { get_phys_props(pd, (&mut raw_props as *mut VkPhysicalDevicePropertiesRaw).cast()) };
            let dev_name = raw_props.device_name();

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
                || !has_ext("VK_KHR_video_decode_h264")
            {
                reasons.push(format!(
                    "{dev_name}: missing VK_KHR_video_decode_h264 extensions"
                ));
                continue;
            }

            // Query queue families using the exact Khronos sType VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2.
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
                    && (v.video_codec_operations & VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR)
                        != 0
                    && f.queue_family_properties.queue_count > 0
            }) else {
                reasons.push(format!(
                    "{dev_name}: no queue family exposes H.264 decode operation"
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

            // Query capabilities with VkVideoDecodeCapabilitiesKHR + VkVideoDecodeH264CapabilitiesKHR
            // chained onto caps.p_next (VUID-vkGetPhysicalDeviceVideoCapabilitiesKHR-pVideoProfile-07183).
            let mut try_profiles = vec![std_profile_idc];
            if std_profile_idc == 66 {
                // Constrained Baseline is a strict subset of Main (77) for drivers
                // that expose Main/High decode profiles.
                try_profiles.push(77);
            }
            let mut cap_result: Option<(
                VkVideoCapabilitiesKHR,
                VkVideoDecodeCapabilitiesKHR,
                u32,
            )> = None;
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
                    chroma_subsampling: VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR,
                    luma_bit_depth: VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR,
                    chroma_bit_depth: VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR,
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
                    cap_result = Some((caps, dec_caps, prof_idc));
                    break;
                }
                last_vk_err = res;
            }
            let Some((caps, dec_caps, accepted_prof)) = cap_result else {
                reasons.push(format!(
                    "{dev_name}: vkGetPhysicalDeviceVideoCapabilitiesKHR(H.264 profile {std_profile_idc}) failed (VkResult={last_vk_err})"
                ));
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

            chosen = Some((
                pd,
                dev_name,
                decode_qf as u32,
                transfer_qf as u32,
                caps,
                dec_caps,
                accepted_prof,
            ));
            break;
        }

        let Some((phys_dev, device_name, decode_q_family, transfer_q_family, caps, dec_caps, accepted_prof)) =
            chosen
        else {
            unsafe { destroy_instance(instance, null_mut()) };
            let detail = if reasons.is_empty() {
                "No Vulkan physical device supports H.264 video decode".to_string()
            } else {
                reasons.join("; ")
            };
            return Err(detail);
        };
        let h264_prof = VkVideoDecodeH264ProfileInfoKHR {
            s_type: VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_PROFILE_INFO_KHR,
            p_next: (&usage_info as *const VkVideoDecodeUsageInfoKHR).cast(),
            std_profile_idc: accepted_prof,
            picture_layout: 0,
        };
        let profile = VkVideoProfileInfoKHR {
            s_type: VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR,
            p_next: (&h264_prof as *const VkVideoDecodeH264ProfileInfoKHR).cast(),
            video_codec_operation: VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR,
            chroma_subsampling: VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR,
            luma_bit_depth: VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR,
            chroma_bit_depth: VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR,
        };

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
        // Enable ONLY the exact video decode extensions required, keeping their
        // CStrings alive across vkCreateDevice.
        let ext_video_queue = CString::new("VK_KHR_video_queue").unwrap();
        let ext_decode_queue = CString::new("VK_KHR_video_decode_queue").unwrap();
        let ext_decode_h264 = CString::new("VK_KHR_video_decode_h264").unwrap();
        let dev_exts = [
            ext_video_queue.as_ptr(),
            ext_decode_queue.as_ptr(),
            ext_decode_h264.as_ptr(),
        ];
        let dev_ci = VkDeviceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            p_next: null(),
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
                "vkCreateDevice for Vulkan Video H.264 decode on {device_name} failed (VkResult={dev_res})"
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
        let cmd_pipeline_barrier: FnCmdPipelineBarrier =
            dev_fn!("vkCmdPipelineBarrier", FnCmdPipelineBarrier);
        let cmd_copy_image_to_buffer: FnCmdCopyImageToBuffer =
            dev_fn!("vkCmdCopyImageToBuffer", FnCmdCopyImageToBuffer);
        let reset_fences: FnResetFences = dev_fn!("vkResetFences", FnResetFences);
        let reset_cmd_buf: FnResetCmdBuf = dev_fn!("vkResetCommandBuffer", FnResetCmdBuf);
        let begin_cmd_buf: FnBeginCmdBuf = dev_fn!("vkBeginCommandBuffer", FnBeginCmdBuf);
        let end_cmd_buf: FnEndCmdBuf = dev_fn!("vkEndCommandBuffer", FnEndCmdBuf);
        let queue_submit: FnQueueSubmit = dev_fn!("vkQueueSubmit", FnQueueSubmit);
        let wait_for_fences: FnWaitForFences = dev_fn!("vkWaitForFences", FnWaitForFences);
        let destroy_cmd_pool: FnDestroyCmdPool = dev_fn!("vkDestroyCommandPool", FnDestroyCmdPool);
        let destroy_fence: FnDestroyFence = dev_fn!("vkDestroyFence", FnDestroyFence);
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

        let coincide = (dec_caps.flags & VK_VIDEO_DECODE_CAPABILITY_DPB_AND_OUTPUT_COINCIDE_BIT_KHR)
            != 0;
        let requested_refs = usize::from(first_sps.max_num_ref_frames).max(1);
        let max_active_refs = requested_refs
            .min(caps.max_active_reference_pictures.max(1) as usize)
            .min(16);
        let max_dpb_slots = (max_active_refs + 1)
            .max(2)
            .min(caps.max_dpb_slots.max(1) as usize)
            .min(17);

        let mut decoder = VulkanVideoDecoder {
            device,
            instance,
            queue,
            transfer_queue,
            decode_q_family,
            transfer_q_family,
            cmd_pool: 0,
            cmd_buf: null_mut(),
            transfer_cmd_pool: 0,
            transfer_cmd_buf: null_mut(),
            fence: 0,
            session: 0,
            session_params: 0,
            session_mems: Vec::new(),
            src_buf: 0,
            src_mem: 0,
            src_size: 0,
            staging_buf: 0,
            staging_mem: 0,
            staging_size: 0,
            dpb_imgs: Vec::with_capacity(max_dpb_slots),
            dpb_mems: Vec::with_capacity(max_dpb_slots),
            dpb_views: Vec::with_capacity(max_dpb_slots),
            dpb_layout_ready: vec![false; max_dpb_slots],
            dpb_slot_active: vec![false; max_dpb_slots],
            dst_img: 0,
            dst_mem: 0,
            dst_view: 0,
            dst_layout_ready: false,
            coincide,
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
            fns: DecodeFns {
                cmd_begin_video,
                cmd_control_video,
                cmd_decode_video,
                cmd_end_video,
                cmd_pipeline_barrier,
                cmd_copy_image_to_buffer,
                reset_fences,
                reset_cmd_buf,
                begin_cmd_buf,
                end_cmd_buf,
                queue_submit,
                wait_for_fences,
                map_mem,
                unmap_mem,
            },
            destroy: DestroyFns {
                destroy_instance,
                destroy_device,
                destroy_cmd_pool,
                destroy_fence,
                destroy_buffer,
                free_mem,
                destroy_image,
                destroy_image_view,
                destroy_video_session,
                destroy_video_params,
            },
        };

        // Command pool, command buffer, and fence on the decode queue.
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
        if transfer_q_family != decode_q_family {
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
        }
        let f_ci = VkFenceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            p_next: null(),
            flags: 0,
        };
        if unsafe { create_fence(device, &f_ci, null_mut(), &mut decoder.fence) } != VK_SUCCESS {
            return Err("vkCreateFence for Vulkan Video decode failed".into());
        }

        // Video session (VkVideoDecodeUsageInfoKHR is already chained inside `profile.p_next`).
        let vs_ci = VkVideoSessionCreateInfoKHR {
            s_type: VK_STRUCTURE_TYPE_VIDEO_SESSION_CREATE_INFO_KHR,
            p_next: null(),
            queue_family_index: decode_q_family,
            flags: 0,
            p_video_profile: &profile,
            picture_format: VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
            max_coded_extent: VkExtent2D { width, height },
            reference_picture_format: VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
            max_dpb_slots: max_dpb_slots as u32,
            max_active_reference_pictures: max_active_refs as u32,
            p_std_header_version: &caps.std_header_version,
        };
        let vs_res = unsafe { create_vs(device, &vs_ci, null_mut(), &mut decoder.session) };
        if vs_res != VK_SUCCESS {
            return Err(format!(
                "vkCreateVideoSessionKHR for H.264 decode failed (VkResult={vs_res})"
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
        let vsp_ci = VkVideoSessionParametersCreateInfoKHR {
            s_type: VK_STRUCTURE_TYPE_VIDEO_SESSION_PARAMETERS_CREATE_INFO_KHR,
            p_next: (&params_ci
                as *const VkVideoDecodeH264SessionParametersCreateInfoKHR)
                .cast(),
            flags: 0,
            video_session_parameters_template: 0,
            video_session: decoder.session,
        };
        let vsp_res = unsafe { create_vsp(device, &vsp_ci, null_mut(), &mut decoder.session_params) };
        if vsp_res != VK_SUCCESS {
            return Err(format!(
                "vkCreateVideoSessionParametersKHR for H.264 decode failed (VkResult={vsp_res})"
            ));
        }

        let prof_list = VkVideoProfileListInfoKHR {
            s_type: VK_STRUCTURE_TYPE_VIDEO_PROFILE_LIST_INFO_KHR,
            p_next: null(),
            profile_count: 1,
            p_profiles: &profile,
        };

        // Compressed bitstream source buffer (must chain VkVideoProfileListInfoKHR).
        let raw_src_size = (u64::from(width) * u64::from(height) * 4).max(1 << 20);
        decoder.src_size = align_up_u64(raw_src_size, decoder.min_bitstream_size_align.max(4096));
        let buf_ci = VkBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            p_next: (&prof_list as *const VkVideoProfileListInfoKHR).cast(),
            flags: 0,
            size: decoder.src_size,
            usage: VK_BUFFER_USAGE_VIDEO_DECODE_SRC_BIT_KHR,
            sharing_mode: 0,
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

        // Host-visible staging buffer for NV12 readback via vkCmdCopyImageToBuffer.
        let y_bytes = u64::from(width) * u64::from(height);
        let uv_bytes = u64::from((width / 2) * 2) * u64::from(height / 2);
        decoder.staging_size = align_up_u64(y_bytes + uv_bytes, 256);
        let stg_ci = VkBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            p_next: null(),
            flags: 0,
            size: decoder.staging_size,
            usage: VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            sharing_mode: 0,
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

        // Helper to allocate an OPTIMAL YUV 4:2:0 image + view bound to `profile`.
        let create_optimal_img = |usage: u32| -> Result<(u64, u64, u64), String> {
            let img_ci = VkImageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                p_next: (&prof_list as *const VkVideoProfileListInfoKHR).cast(),
                flags: 0,
                image_type: 1, // VK_IMAGE_TYPE_2D
                format: VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
                extent: VkExtent3D {
                    width,
                    height,
                    depth: 1,
                },
                mip_levels: 1,
                array_layers: 1,
                samples: 1,
                tiling: 0, // VK_IMAGE_TILING_OPTIMAL
                usage,
                sharing_mode: 0,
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
                view_type: 1, // VK_IMAGE_VIEW_TYPE_2D
                format: VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
                components: [0; 4],
                subresource_range: VkImageSubresourceRange {
                    aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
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
        for _ in 0..max_dpb_slots {
            let (img, mem, view) = create_optimal_img(dpb_usage)?;
            decoder.dpb_imgs.push(img);
            decoder.dpb_mems.push(mem);
            decoder.dpb_views.push(view);
        }
        if !coincide {
            let (img, mem, view) = create_optimal_img(
                VK_IMAGE_USAGE_VIDEO_DECODE_DST_BIT_KHR | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            )?;
            decoder.dst_img = img;
            decoder.dst_mem = mem;
            decoder.dst_view = view;
        }

        Ok(decoder)
    }

    /// The codec the decoder carries.
    pub fn codec(&self) -> VideoCodec {
        self.codec
    }

    /// The physical Vulkan device name backing this decoder session.
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Allocate a DPB slot that is not currently held by an active reference.
    fn pick_dpb_slot(&mut self) -> usize {
        let count = self.dpb_imgs.len();
        for offset in 0..count {
            let candidate = (self.next_dpb_cursor + offset) % count;
            if !self.active_refs.iter().any(|r| r.slot == candidate) {
                self.next_dpb_cursor = (candidate + 1) % count;
                return candidate;
            }
        }
        // All slots occupied: evict the oldest reference picture.
        let evicted = self.active_refs.remove(0).slot;
        self.next_dpb_cursor = (evicted + 1) % count;
        evicted
    }

    /// Decode one H.264 access unit into a planar YUV 4:2:0 picture.
    pub fn decode(
        &mut self,
        sample: &[u8],
        sets: &H264ParameterSets,
    ) -> Result<DecodedPicture, String> {
        // Extract VCL slice NALUs only (no SPS/PPS/SEI) and record per-slice offsets.
        let (slice_stream, slice_offsets, first_slice_nal) = extract_slice_only_bitstream(sample)?;
        let header = parse_slice_header_with_state(&first_slice_nal, sets, &mut self.poc_state)?;

        let aligned_range = align_up_u64(slice_stream.len() as u64, self.min_bitstream_size_align);
        if aligned_range > self.src_size {
            return Err(format!(
                "H.264 slice bitstream ({aligned_range} bytes) exceeds decode buffer ({})",
                self.src_size
            ));
        }

        // IDR resets the DPB cleanly so prior pictures are never referenced across IDR.
        let need_reset = !self.session_initialized || header.idr_pic_flag;
        if header.idr_pic_flag {
            self.active_refs.clear();
            self.dpb_slot_active.fill(false);
        }

        let setup_slot_idx = self.pick_dpb_slot();

        // Build picture info and DPB reference descriptors with all backing values
        // alive for the full duration of the command buffer recording.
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

        // Per Vulkan Video H.264 spec: both top_field_flag and bottom_field_flag
        // MUST be 0 for a progressive full-frame reference; setting either bit
        // signals field-picture reference semantics.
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

        // Keep all reference structs in owned Vecs so pointers remain valid through submit.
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
            ref_resources.push(VkVideoPictureResourceInfoKHR {
                s_type: VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
                p_next: null(),
                coded_offset: VkOffset2D { x: 0, y: 0 },
                coded_extent: VkExtent2D {
                    width: self.width,
                    height: self.height,
                },
                base_array_layer: 0,
                image_view_binding: self.dpb_views[r.slot],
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

        let setup_resource = VkVideoPictureResourceInfoKHR {
            s_type: VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
            p_next: null(),
            coded_offset: VkOffset2D { x: 0, y: 0 },
            coded_extent: VkExtent2D {
                width: self.width,
                height: self.height,
            },
            base_array_layer: 0,
            image_view_binding: self.dpb_views[setup_slot_idx],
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

        // VkVideoBeginCodingInfoKHR must bind every active reference slot AND the
        // setup slot resource (slot_index = -1 when activating a currently inactive slot).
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
            slot_index: if self.dpb_slot_active[setup_slot_idx] && !need_reset {
                setup_slot_idx as i32
            } else {
                -1
            },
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

        // Upload aligned slice-only bitstream into host-visible source buffer.
        let mut ptr = null_mut();
        if unsafe { (self.fns.map_mem)(self.device, self.src_mem, 0, aligned_range, 0, &mut ptr) }
            != VK_SUCCESS
            || ptr.is_null()
        {
            return Err("vkMapMemory(bitstream) failed".into());
        }
        unsafe {
            let dst = ptr as *mut u8;
            std::ptr::copy_nonoverlapping(slice_stream.as_ptr(), dst, slice_stream.len());
            let pad = aligned_range as usize - slice_stream.len();
            if pad > 0 {
                std::ptr::write_bytes(dst.add(slice_stream.len()), 0, pad);
            }
            (self.fns.unmap_mem)(self.device, self.src_mem);
        }

        let output_img = if self.coincide {
            self.dpb_imgs[setup_slot_idx]
        } else {
            self.dst_img
        };
        let output_video_layout = if self.coincide {
            VK_IMAGE_LAYOUT_VIDEO_DECODE_DPB_KHR
        } else {
            VK_IMAGE_LAYOUT_VIDEO_DECODE_DST_KHR
        };
        let y_bytes = u64::from(self.width) * u64::from(self.height);
        let copy_regions = [
            VkBufferImageCopy {
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: VkImageSubresourceLayers {
                    aspect_mask: VK_IMAGE_ASPECT_PLANE_0_BIT,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                image_offset: VkOffset3D { x: 0, y: 0, z: 0 },
                image_extent: VkExtent3D {
                    width: self.width,
                    height: self.height,
                    depth: 1,
                },
            },
            VkBufferImageCopy {
                buffer_offset: y_bytes,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: VkImageSubresourceLayers {
                    aspect_mask: VK_IMAGE_ASPECT_PLANE_1_BIT,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                image_offset: VkOffset3D { x: 0, y: 0, z: 0 },
                image_extent: VkExtent3D {
                    width: self.width / 2,
                    height: self.height / 2,
                    depth: 1,
                },
            },
        ];

        unsafe {
            let _ = (self.fns.reset_fences)(self.device, 1, &self.fence);
            let _ = (self.fns.reset_cmd_buf)(self.cmd_buf, 0);
            let beg = VkCommandBufferBeginInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                p_next: null(),
                flags: 0x01, // ONE_TIME_SUBMIT
                p_inheritance_info: null(),
            };
            if (self.fns.begin_cmd_buf)(self.cmd_buf, &beg) != VK_SUCCESS {
                return Err("vkBeginCommandBuffer failed".into());
            }

            // Transition uninitialized DPB/DST images into video decode layouts.
            let mut init_barriers = Vec::new();
            for idx in 0..self.dpb_imgs.len() {
                if !self.dpb_layout_ready[idx] {
                    init_barriers.push(VkImageMemoryBarrier {
                        s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                        p_next: null(),
                        src_access_mask: 0,
                        dst_access_mask: 0,
                        old_layout: VK_IMAGE_LAYOUT_UNDEFINED,
                        new_layout: VK_IMAGE_LAYOUT_VIDEO_DECODE_DPB_KHR,
                        src_queue_family_index: u32::MAX,
                        dst_queue_family_index: u32::MAX,
                        image: self.dpb_imgs[idx],
                        subresource_range: VkImageSubresourceRange {
                            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        },
                    });
                    self.dpb_layout_ready[idx] = true;
                }
            }
            if !self.coincide && !self.dst_layout_ready {
                init_barriers.push(VkImageMemoryBarrier {
                    s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                    p_next: null(),
                    src_access_mask: 0,
                    dst_access_mask: 0,
                    old_layout: VK_IMAGE_LAYOUT_UNDEFINED,
                    new_layout: VK_IMAGE_LAYOUT_VIDEO_DECODE_DST_KHR,
                    src_queue_family_index: u32::MAX,
                    dst_queue_family_index: u32::MAX,
                    image: self.dst_img,
                    subresource_range: VkImageSubresourceRange {
                        aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                });
                self.dst_layout_ready = true;
            }
            if !init_barriers.is_empty() {
                (self.fns.cmd_pipeline_barrier)(
                    self.cmd_buf,
                    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                    0,
                    0,
                    null(),
                    0,
                    null(),
                    init_barriers.len() as u32,
                    init_barriers.as_ptr(),
                );
            }

            // Reset video session cleanly on first frame and on every IDR.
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

            // Decode the picture.
            let begin_coding = VkVideoBeginCodingInfoKHR {
                s_type: VK_STRUCTURE_TYPE_VIDEO_BEGIN_CODING_INFO_KHR,
                p_next: null(),
                flags: 0,
                video_session: self.session,
                video_session_parameters: self.session_params,
                reference_slot_count: begin_slots.len() as u32,
                p_reference_slots: begin_slots.as_ptr(),
            };
            let end_coding = VkVideoEndCodingInfoKHR {
                s_type: VK_STRUCTURE_TYPE_VIDEO_END_CODING_INFO_KHR,
                p_next: null(),
                flags: 0,
            };
            (self.fns.cmd_begin_video)(self.cmd_buf, &begin_coding);
            (self.fns.cmd_decode_video)(self.cmd_buf, &decode_info);
            (self.fns.cmd_end_video)(self.cmd_buf, &end_coding);

            if self.decode_q_family == self.transfer_q_family {
                // Single-queue path (NVIDIA RTX & transfer-capable decode queues):
                // transition -> copy NV12 planes to staging -> restore video layout.
                let to_src = VkImageMemoryBarrier {
                    s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                    p_next: null(),
                    src_access_mask: 0,
                    dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
                    old_layout: output_video_layout,
                    new_layout: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    src_queue_family_index: u32::MAX,
                    dst_queue_family_index: u32::MAX,
                    image: output_img,
                    subresource_range: VkImageSubresourceRange {
                        aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                };
                (self.fns.cmd_pipeline_barrier)(
                    self.cmd_buf,
                    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0,
                    0,
                    null(),
                    0,
                    null(),
                    1,
                    &to_src,
                );
                (self.fns.cmd_copy_image_to_buffer)(
                    self.cmd_buf,
                    output_img,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    self.staging_buf,
                    copy_regions.len() as u32,
                    copy_regions.as_ptr(),
                );
                let back_to_video = VkImageMemoryBarrier {
                    s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                    p_next: null(),
                    src_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
                    dst_access_mask: 0,
                    old_layout: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    new_layout: output_video_layout,
                    src_queue_family_index: u32::MAX,
                    dst_queue_family_index: u32::MAX,
                    image: output_img,
                    subresource_range: VkImageSubresourceRange {
                        aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                };
                (self.fns.cmd_pipeline_barrier)(
                    self.cmd_buf,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                    0,
                    0,
                    null(),
                    0,
                    null(),
                    1,
                    &back_to_video,
                );
            }

            if (self.fns.end_cmd_buf)(self.cmd_buf) != VK_SUCCESS {
                return Err("vkEndCommandBuffer failed".into());
            }
            let submit = VkSubmitInfo {
                s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                p_next: null(),
                wait_semaphore_count: 0,
                p_wait_semaphores: null(),
                p_wait_dst_stage_mask: null(),
                command_buffer_count: 1,
                p_command_buffers: &self.cmd_buf,
                signal_semaphore_count: 0,
                p_signal_semaphores: null(),
            };
            let sub_res = (self.fns.queue_submit)(self.queue, 1, &submit, self.fence);
            if sub_res != VK_SUCCESS {
                return Err(format!(
                    "vkQueueSubmit(Vulkan Video decode) failed (VkResult={sub_res})"
                ));
            }
            let wait_res =
                (self.fns.wait_for_fences)(self.device, 1, &self.fence, 1, 2_000_000_000);
            if wait_res != VK_SUCCESS {
                return Err(format!(
                    "vkWaitForFences(Vulkan Video decode) failed (VkResult={wait_res})"
                ));
            }

            // Two-queue fallback for drivers whose decode queue lacks TRANSFER_BIT.
            if self.decode_q_family != self.transfer_q_family {
                let _ = (self.fns.reset_fences)(self.device, 1, &self.fence);
                let _ = (self.fns.reset_cmd_buf)(self.transfer_cmd_buf, 0);
                if (self.fns.begin_cmd_buf)(self.transfer_cmd_buf, &beg) != VK_SUCCESS {
                    return Err("vkBeginCommandBuffer(transfer) failed".into());
                }
                let to_src = VkImageMemoryBarrier {
                    s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                    p_next: null(),
                    src_access_mask: 0,
                    dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
                    old_layout: output_video_layout,
                    new_layout: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    src_queue_family_index: u32::MAX,
                    dst_queue_family_index: u32::MAX,
                    image: output_img,
                    subresource_range: VkImageSubresourceRange {
                        aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                };
                (self.fns.cmd_pipeline_barrier)(
                    self.transfer_cmd_buf,
                    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0,
                    0,
                    null(),
                    0,
                    null(),
                    1,
                    &to_src,
                );
                (self.fns.cmd_copy_image_to_buffer)(
                    self.transfer_cmd_buf,
                    output_img,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    self.staging_buf,
                    copy_regions.len() as u32,
                    copy_regions.as_ptr(),
                );
                let back_to_video = VkImageMemoryBarrier {
                    s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                    p_next: null(),
                    src_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
                    dst_access_mask: 0,
                    old_layout: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    new_layout: output_video_layout,
                    src_queue_family_index: u32::MAX,
                    dst_queue_family_index: u32::MAX,
                    image: output_img,
                    subresource_range: VkImageSubresourceRange {
                        aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                };
                (self.fns.cmd_pipeline_barrier)(
                    self.transfer_cmd_buf,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                    0,
                    0,
                    null(),
                    0,
                    null(),
                    1,
                    &back_to_video,
                );
                if (self.fns.end_cmd_buf)(self.transfer_cmd_buf) != VK_SUCCESS {
                    return Err("vkEndCommandBuffer(transfer) failed".into());
                }
                let t_submit = VkSubmitInfo {
                    s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                    p_next: null(),
                    wait_semaphore_count: 0,
                    p_wait_semaphores: null(),
                    p_wait_dst_stage_mask: null(),
                    command_buffer_count: 1,
                    p_command_buffers: &self.transfer_cmd_buf,
                    signal_semaphore_count: 0,
                    p_signal_semaphores: null(),
                };
                if (self.fns.queue_submit)(self.transfer_queue, 1, &t_submit, self.fence)
                    != VK_SUCCESS
                    || (self.fns.wait_for_fences)(self.device, 1, &self.fence, 1, 2_000_000_000)
                        != VK_SUCCESS
                {
                    return Err("Vulkan Video staging transfer queue submit/wait failed".into());
                }
            }
        }

        // Map staging buffer and unpack tightly packed NV12 into planar YUV 4:2:0.
        let width = self.width as usize;
        let height = self.height as usize;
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
            let y_pitch = width;
            let uv_pitch = (width / 2) * 2;
            unpack_nv12_to_yuv420p(buf, width, height, 0, y_pitch, width * height, uv_pitch)
        };
        unsafe {
            (self.fns.unmap_mem)(self.device, self.staging_mem);
        }
        let picture = picture?;

        // Update DPB slot state and active reference list.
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
    }

    #[test]
    fn extract_slice_only_bitstream_strips_sps_pps_sei_and_tracks_slice_offsets() {
        // AVCC access unit containing SPS (7), PPS (8), SEI (6), IDR slice 1 (5), IDR slice 2 (5)
        let mut au = Vec::new();
        for nalu in [
            &[0x67u8, 0x4D, 0x40][..], // SPS - must be stripped
            &[0x68u8, 0xEE][..],       // PPS - must be stripped
            &[0x06u8, 0x05, 0x00][..], // SEI - must be stripped
            &[0x65u8, 0x88, 0x84][..], // Slice 0 (offset 0)
            &[0x65u8, 0x99, 0xAA, 0xBB][..], // Slice 1 (offset 7)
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
        // 4x4 picture: Y is 4x4 (16 bytes), NV12 UV plane is 2 rows x (2 chroma cols * 2 bytes = 4 bytes/row)
        let mut buf = Vec::new();
        for i in 0..16u8 {
            buf.push(10 + i);
        }
        // Row 0 UV: (u=100,v=200), (u=101,v=201) + 2 bytes row padding
        buf.extend_from_slice(&[100, 200, 101, 201, 0xEE, 0xEE]);
        // Row 1 UV: (u=102,v=202), (u=103,v=203) + 2 bytes row padding
        buf.extend_from_slice(&[102, 202, 103, 203, 0xEE, 0xEE]);

        let pic = unpack_nv12_to_yuv420p(&buf, 4, 4, 0, 4, 16, 6).expect("valid NV12 unpacks");
        assert_eq!(pic.y, (10u8..26).collect::<Vec<_>>());
        assert_eq!(pic.u, vec![100, 101, 102, 103]);
        assert_eq!(pic.v, vec![200, 201, 202, 203]);

        // Truncated buffer must return Err instead of reading out of bounds.
        assert!(unpack_nv12_to_yuv420p(&buf[..20], 4, 4, 0, 4, 16, 6).is_err());
        // Pitch smaller than chroma row bytes must return Err.
        assert!(unpack_nv12_to_yuv420p(&buf, 4, 4, 0, 4, 16, 2).is_err());
    }
}
