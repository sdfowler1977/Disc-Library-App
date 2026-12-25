//! The Vulkan Video hardware decoder.
//!
//! The decoder drives the dedicated video decode queue of the Vulkan driver:
//! it hands the compressed access unit to the driver as a bitstream buffer,
//! lets the driver reconstruct the picture into a decoded picture resource,
//! and reads the picture back into the planar shape the product uses.

use super::*;
use crate::vulkan_video::h264::{
    parse_slice_header, H264ParameterSets, StdVideoDecodeH264PictureInfo,
    StdVideoDecodeH264PictureInfoFlags, StdVideoDecodeH264ReferenceInfo,
    StdVideoDecodeH264ReferenceInfoFlags, StdVideoH264PictureParameterSet,
    StdVideoH264SequenceParameterSet,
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
    /// The profile of the stream.
    pub std_profile_idc: u32,
    /// Whether the driver keeps the picture order count of the fields.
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
    /// The offset of every slice in the access unit.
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

/// A picture a hardware decoder returns, in the planar shape the product's own
/// decoder produces.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedPicture {
    /// The width of the picture in pixels.
    pub width: u32,
    /// The height of the picture in pixels.
    pub height: u32,
    /// The luma plane, one row after another.
    pub y: Vec<u8>,
    /// The blue difference chroma plane.
    pub u: Vec<u8>,
    /// The red difference chroma plane.
    pub v: Vec<u8>,
}

/// Turn a length prefixed access unit into the start code prefixed form the
/// driver reads.
///
/// The parameter sets lead the stream, because the driver needs them before it
/// reads the first slice.
pub fn access_unit_to_annex_b(sample: &[u8], parameter_sets: &[&[u8]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(sample.len() + 64);
    for unit in parameter_sets {
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(unit);
    }
    let mut at = 0usize;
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
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(&sample[at + 4..at + 4 + length]);
        at += 4 + length;
    }
    if at == 0 {
        // The sample already carries start codes.
        return sample.to_vec();
    }
    out
}

/// The handles the decoder owns.
pub struct VulkanVideoDecoder {
    device: P,
    instance: P,
    queue: P,
    cmd_pool: u64,
    cmd_buf: P,
    fence: u64,
    session: u64,
    session_params: u64,
    session_mems: Vec<u64>,
    src_buf: u64,
    src_mem: u64,
    src_size: u64,
    dpb_imgs: [u64; 2],
    dpb_mems: [u64; 2],
    dpb_views: [u64; 2],
    dpb_y_offset: [usize; 2],
    dpb_y_pitch: [usize; 2],
    dpb_uv_offset: [usize; 2],
    dpb_uv_pitch: [usize; 2],
    width: u32,
    height: u32,
    codec: VideoCodec,
    slot: usize,
    layout_ready: [bool; 2],
    previous: Option<(u16, [i32; 2])>,
    fns: DecodeFns,
    destroy: DestroyFns,
}

/// The entry points the decoder calls for every picture.
struct DecodeFns {
    cmd_begin_video: FnCmdBeginVideo,
    cmd_decode_video: FnCmdDecodeVideo,
    cmd_end_video: FnCmdEndVideo,
    cmd_pipeline_barrier: FnCmdPipelineBarrier,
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

impl VulkanVideoDecoder {
    /// Open a hardware decoder for a codec the driver carries.
    ///
    /// The parameter sets of the stream are read from the access unit itself,
    /// so the decoder stays in step with the stream it decodes.
    pub fn open(
        codec: VideoCodec,
        width: u32,
        height: u32,
        sets: &H264ParameterSets,
    ) -> Result<Self, String> {
        if width < 16 || height < 16 {
            return Err(format!("Invalid Vulkan Video decode dimensions: {width}x{height}"));
        }
        if sets.sequence.is_empty() || sets.picture.is_empty() {
            return Err("The stream carries no H.264 parameter sets".into());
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
        if unsafe { create_inst(&inst_ci, null_mut(), &mut instance) } != VK_SUCCESS
            || instance.is_null()
        {
            return Err("vkCreateInstance(1.3) failed".into());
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
        let enum_dev_exts: FnEnumDevExts =
            inst_fn!("vkEnumerateDeviceExtensionProperties", FnEnumDevExts);
        let get_mem_props: FnGetMemProps =
            inst_fn!("vkGetPhysicalDeviceMemoryProperties", FnGetMemProps);
        let create_device: FnCreateDevice = inst_fn!("vkCreateDevice", FnCreateDevice);
        let get_dev_proc: FnGetDevProc = inst_fn!("vkGetDeviceProcAddr", FnGetDevProc);
        let get_video_caps_p =
            unsafe { get_inst(instance, c"vkGetPhysicalDeviceVideoCapabilitiesKHR".as_ptr()) };
        if get_video_caps_p.is_null() {
            unsafe { destroy_instance(instance, null_mut()) };
            return Err("Vulkan driver does not expose VK_KHR_video_queue".into());
        }
        let get_video_caps: FnGetVideoCaps = unsafe { std::mem::transmute(get_video_caps_p) };

        let h264_prof = VkVideoDecodeH264ProfileInfoKHR {
            s_type: VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_PROFILE_INFO_KHR,
            p_next: null(),
            std_profile_idc: 77,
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

        let mut dev_count = 0u32;
        let _ = unsafe { enum_phys(instance, &mut dev_count, null_mut()) };
        if dev_count == 0 {
            unsafe { destroy_instance(instance, null_mut()) };
            return Err("No Vulkan physical devices available".into());
        }
        let mut phys_devs = vec![null_mut(); dev_count as usize];
        if unsafe { enum_phys(instance, &mut dev_count, phys_devs.as_mut_ptr()) } != VK_SUCCESS {
            unsafe { destroy_instance(instance, null_mut()) };
            return Err("vkEnumeratePhysicalDevices failed".into());
        }

        let mut chosen: Option<(P, Vec<*const c_char>, VkVideoCapabilitiesKHR)> = None;
        for &pd in &phys_devs {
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
            let mut ext_names: Vec<CString> = Vec::new();
            for e in &exts {
                let end = e.extension_name.iter().position(|&b| b == 0).unwrap_or(256);
                if let Ok(name) = std::str::from_utf8(&e.extension_name[..end]) {
                    ext_names.push(CString::new(name).unwrap_or_default());
                }
            }
            let has = |want: &str| ext_names.iter().any(|n| n.to_str() == Ok(want));
            if !has("VK_KHR_video_queue")
                || !has("VK_KHR_video_decode_queue")
                || !has("VK_KHR_video_decode_h264")
            {
                continue;
            }
            let ext_ptrs: Vec<*const c_char> = ext_names.iter().map(|n| n.as_ptr()).collect();
            let mut caps: VkVideoCapabilitiesKHR = unsafe { std::mem::zeroed() };
            caps.s_type = VK_STRUCTURE_TYPE_VIDEO_CAPABILITIES_KHR;
            if unsafe { get_video_caps(pd, &profile, &mut caps) } != VK_SUCCESS {
                continue;
            }
            chosen = Some((pd, ext_ptrs, caps));
            break;
        }
        let Some((phys_dev, dev_exts, caps)) = chosen else {
            unsafe { destroy_instance(instance, null_mut()) };
            return Err("Vulkan driver does not carry the H.264 decode operation".into());
        };

        // The queue that carries the decode operation.
        let get_qf2 = unsafe { get_inst(instance, c"vkGetPhysicalDeviceQueueFamilyProperties2".as_ptr()) };
        if get_qf2.is_null() {
            unsafe { destroy_instance(instance, null_mut()) };
            return Err("Vulkan driver does not expose the queue family properties".into());
        }
        let get_qf2: FnGetQueueFamilies2 = unsafe { std::mem::transmute(get_qf2) };
        let mut qf_count = 0u32;
        unsafe { get_qf2(phys_dev, &mut qf_count, null_mut()) };
        let mut families = vec![
            VkQueueFamilyProperties2KHR {
                s_type: 1_000_023_013,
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
        let video = vec![
            VkQueueFamilyVideoPropertiesKHR {
                s_type: 1_000_023_012,
                p_next: null_mut(),
                video_codec_operations: 0,
            };
            qf_count as usize
        ];
        for index in 0..qf_count as usize {
            families[index].p_next = (&video[index] as *const VkQueueFamilyVideoPropertiesKHR)
                .cast::<c_void>()
                .cast_mut();
        }
        unsafe { get_qf2(phys_dev, &mut qf_count, families.as_mut_ptr()) };
        let Some(q_family) = families
            .iter()
            .zip(video.iter())
            .position(|(family, props)| {
                (family.queue_family_properties.queue_flags & VK_QUEUE_VIDEO_DECODE_BIT_KHR) != 0
                    && (props.video_codec_operations & VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR)
                        != 0
                    && family.queue_family_properties.queue_count > 0
            })
        else {
            unsafe { destroy_instance(instance, null_mut()) };
            return Err("No Vulkan queue family carries the H.264 decode operation".into());
        };

        let priority = 1.0f32;
        let q_ci = VkDeviceQueueCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            p_next: null(),
            flags: 0,
            queue_family_index: q_family as u32,
            queue_count: 1,
            p_queue_priorities: &priority,
        };
        let dev_ci = VkDeviceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            p_next: null(),
            flags: 0,
            queue_create_info_count: 1,
            p_queue_create_infos: &q_ci,
            enabled_layer_count: 0,
            pp_enabled_layer_names: null(),
            enabled_extension_count: dev_exts.len() as u32,
            pp_enabled_extension_names: dev_exts.as_ptr(),
            p_enabled_features: null(),
        };
        let mut device = null_mut();
        if unsafe { create_device(phys_dev, &dev_ci, null_mut(), &mut device) } != VK_SUCCESS
            || device.is_null()
        {
            unsafe { destroy_instance(instance, null_mut()) };
            return Err("vkCreateDevice for Vulkan Video decode failed".into());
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
                        unsafe { destroy_instance(instance, null_mut()) };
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
        let get_subres: FnGetImgSubresLayout =
            dev_fn!("vkGetImageSubresourceLayout", FnGetImgSubresLayout);
        let alloc_mem: FnAllocMem = dev_fn!("vkAllocateMemory", FnAllocMem);
        let free_mem: FnFreeMem = dev_fn!("vkFreeMemory", FnFreeMem);
        let map_mem: FnMapMem = dev_fn!("vkMapMemory", FnMapMem);
        let unmap_mem: FnUnmapMem = dev_fn!("vkUnmapMemory", FnUnmapMem);
        let create_vs: FnCreateVideoSession = dev_fn!("vkCreateVideoSessionKHR", FnCreateVideoSession);
        let get_vs_reqs: FnGetVideoMemReqs =
            dev_fn!("vkGetVideoSessionMemoryRequirementsKHR", FnGetVideoMemReqs);
        let bind_vs_mem: FnBindVideoMem =
            dev_fn!("vkBindVideoSessionMemoryKHR", FnBindVideoMem);
        let create_vsp: FnCreateVideoParams =
            dev_fn!("vkCreateVideoSessionParametersKHR", FnCreateVideoParams);
        let cmd_begin_video: FnCmdBeginVideo =
            dev_fn!("vkCmdBeginVideoCodingKHR", FnCmdBeginVideo);
        let cmd_decode_video: FnCmdDecodeVideo =
            dev_fn!("vkCmdDecodeVideoKHR", FnCmdDecodeVideo);
        let cmd_end_video: FnCmdEndVideo = dev_fn!("vkCmdEndVideoCodingKHR", FnCmdEndVideo);
        let cmd_pipeline_barrier: FnCmdPipelineBarrier =
            dev_fn!("vkCmdPipelineBarrier", FnCmdPipelineBarrier);
        let reset_fences: FnResetFences = dev_fn!("vkResetFences", FnResetFences);
        let reset_cmd_buf: FnResetCmdBuf = dev_fn!("vkResetCommandBuffer", FnResetCmdBuf);
        let begin_cmd_buf: FnBeginCmdBuf = dev_fn!("vkBeginCommandBuffer", FnBeginCmdBuf);
        let end_cmd_buf: FnEndCmdBuf = dev_fn!("vkEndCommandBuffer", FnEndCmdBuf);
        let queue_submit: FnQueueSubmit = dev_fn!("vkQueueSubmit", FnQueueSubmit);
        let wait_for_fences: FnWaitForFences = dev_fn!("vkWaitForFences", FnWaitForFences);
        let destroy_instance = destroy_instance;
        let destroy_device: FnDestroyDevice = dev_fn!("vkDestroyDevice", FnDestroyDevice);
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
        unsafe { get_queue(device, q_family as u32, 0, &mut queue) };

        // The video session carries the decode profile.
        let mut decoder = VulkanVideoDecoder {
            device,
            instance,
            queue,
            cmd_pool: 0,
            cmd_buf: null_mut(),
            fence: 0,
            session: 0,
            session_params: 0,
            session_mems: Vec::new(),
            src_buf: 0,
            src_mem: 0,
            src_size: 0,
            dpb_imgs: [0; 2],
            dpb_mems: [0; 2],
            dpb_views: [0; 2],
            dpb_y_offset: [0; 2],
            dpb_y_pitch: [0; 2],
            dpb_uv_offset: [0; 2],
            dpb_uv_pitch: [0; 2],
            width,
            height,
            codec,
            slot: 0,
            layout_ready: [false; 2],
            previous: None,
            fns: DecodeFns {
                cmd_begin_video,
                cmd_decode_video,
                cmd_end_video,
                cmd_pipeline_barrier,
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

        // The command pool, the command buffer and the fence.
        let cp_ci = VkCommandPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            p_next: null(),
            flags: 0x02,
            queue_family_index: q_family as u32,
        };
        if unsafe { create_cmd_pool(device, &cp_ci, null_mut(), &mut decoder.cmd_pool) } != VK_SUCCESS {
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

        // The video session and its parameter sets.
        let usage = VkVideoDecodeUsageInfoKHR {
            s_type: VK_STRUCTURE_TYPE_VIDEO_DECODE_USAGE_INFO_KHR,
            p_next: (&h264_prof as *const VkVideoDecodeH264ProfileInfoKHR).cast(),
            video_usage_hints: VK_VIDEO_DECODE_USAGE_TRANSCODING_BIT_KHR,
        };
        let vs_ci = VkVideoSessionCreateInfoKHR {
            s_type: VK_STRUCTURE_TYPE_VIDEO_SESSION_CREATE_INFO_KHR,
            p_next: (&usage as *const VkVideoDecodeUsageInfoKHR).cast(),
            queue_family_index: q_family as u32,
            flags: 0,
            p_video_profile: &profile,
            picture_format: VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
            max_coded_extent: VkExtent2D { width, height },
            reference_picture_format: VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
            max_dpb_slots: 2.min(caps.max_dpb_slots.max(1)),
            max_active_reference_pictures: 1.min(caps.max_active_reference_pictures.max(1)),
            p_std_header_version: &caps.std_header_version,
        };
        if unsafe { create_vs(device, &vs_ci, null_mut(), &mut decoder.session) } != VK_SUCCESS {
            return Err("vkCreateVideoSessionKHR for decode failed".into());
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
            max_std_sps_count: sets.sequence.len() as u32,
            max_std_pps_count: sets.picture.len() as u32,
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
        if unsafe { create_vsp(device, &vsp_ci, null_mut(), &mut decoder.session_params) }
            != VK_SUCCESS
        {
            return Err("vkCreateVideoSessionParametersKHR for decode failed".into());
        }

        // The buffer the compressed bitstream is read from.
        decoder.src_size = (width as u64 * height as u64 * 4).max(1 << 20);
        let buf_ci = VkBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            p_next: null(),
            flags: 0,
            size: decoder.src_size,
            usage: VK_BUFFER_USAGE_VIDEO_DECODE_SRC_BIT_KHR,
            sharing_mode: 0,
            queue_family_index_count: 0,
            p_queue_family_indices: null(),
        };
        if unsafe { create_buffer(device, &buf_ci, null_mut(), &mut decoder.src_buf) } != VK_SUCCESS {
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

        // The pictures the driver decodes into.
        for slot in 0..2 {
            let img_ci = VkImageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                p_next: null(),
                flags: 0,
                image_type: 1,
                format: VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
                extent: VkExtent3D {
                    width,
                    height,
                    depth: 1,
                },
                mip_levels: 1,
                array_layers: 1,
                samples: 1,
                tiling: 1, // LINEAR
                usage: VK_IMAGE_USAGE_VIDEO_DECODE_DPB_BIT_KHR
                    | VK_IMAGE_USAGE_VIDEO_DECODE_DST_BIT_KHR,
                sharing_mode: 0,
                queue_family_index_count: 0,
                p_queue_family_indices: null(),
                initial_layout: VK_IMAGE_LAYOUT_UNDEFINED,
            };
            let mut img = 0u64;
            if unsafe { create_image(device, &img_ci, null_mut(), &mut img) } != VK_SUCCESS {
                return Err("vkCreateImage(Vulkan Video decode) failed".into());
            }
            let mut ireqs = VkMemoryRequirements {
                size: 0,
                alignment: 0,
                memory_type_bits: 0,
            };
            unsafe { get_img_reqs(device, img, &mut ireqs) };
            let mt = find_memory_type(
                &mem_props,
                ireqs.memory_type_bits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            )
            .ok_or("No host-visible Vulkan memory for the decoded picture")?;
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
                return Err("Allocate/bind Vulkan decoded picture memory failed".into());
            }
            let view_ci = VkImageViewCreateInfo {
                s_type: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                p_next: null(),
                flags: 0,
                image: img,
                view_type: 1,
                format: VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
                components: [0; 4],
                subresource_range: VkImageSubresourceRange {
                    aspect_mask: 0x01,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                },
            };
            let mut view = 0u64;
            if unsafe { create_view(device, &view_ci, null_mut(), &mut view) } != VK_SUCCESS {
                return Err("vkCreateImageView(Vulkan Video decode) failed".into());
            }
            let mut y_lay = VkSubresourceLayout {
                offset: 0,
                size: 0,
                row_pitch: 0,
                array_pitch: 0,
                depth_pitch: 0,
            };
            let mut uv_lay = y_lay;
            unsafe {
                get_subres(
                    device,
                    img,
                    &VkImageSubresource {
                        aspect_mask: 0x0000_0001, // COLOR
                        mip_level: 0,
                        array_layer: 0,
                    },
                    &mut y_lay,
                );
                get_subres(
                    device,
                    img,
                    &VkImageSubresource {
                        aspect_mask: 0x0000_0020, // PLANE_1
                        mip_level: 0,
                        array_layer: 0,
                    },
                    &mut uv_lay,
                );
            }
            decoder.dpb_imgs[slot] = img;
            decoder.dpb_mems[slot] = mem;
            decoder.dpb_views[slot] = view;
            decoder.dpb_y_offset[slot] = y_lay.offset as usize;
            decoder.dpb_y_pitch[slot] = (y_lay.row_pitch as usize).max(width as usize);
            decoder.dpb_uv_offset[slot] = uv_lay.offset as usize;
            decoder.dpb_uv_pitch[slot] = (uv_lay.row_pitch as usize).max(width as usize);
        }

        Ok(decoder)
    }

    /// The codec the decoder carries.
    pub fn codec(&self) -> VideoCodec {
        self.codec
    }

    /// Decode one access unit into a picture.
    pub fn decode(
        &mut self,
        sample: &[u8],
        sets: &H264ParameterSets,
    ) -> Result<DecodedPicture, String> {
        let stream = access_unit_to_annex_b(sample, &[]);
        let units = crate::h264_annexb::split_annex_b_nalus(&stream);
        let mut header = None;
        for unit in &units {
            if unit.is_empty() {
                continue;
            }
            let unit_type = unit[0] & 0x1F;
            if unit_type != 1 && unit_type != 5 {
                continue;
            }
            let Some(sequence) = sets.sequence(0) else {
                return Err("The stream carries no sequence parameter set".into());
            };
            let Some(picture) = sets.picture(0) else {
                return Err("The stream carries no picture parameter set".into());
            };
            header = Some(parse_slice_header(unit, sequence, picture)?);
            break;
        }
        let Some(header) = header else {
            return Err("The access unit carries no H.264 slice".into());
        };

        let slot = self.slot;
        let previous_slot = 1 - slot;
        let is_key = header.idr_pic_flag;

        // The picture information the driver reads.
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
            seq_parameter_set_id: 0,
            pic_parameter_set_id: 0,
            reserved1: 0,
            reserved2: 0,
            frame_num: header.frame_num,
            idr_pic_id: header.idr_pic_id,
            pic_order_cnt: header.pic_order_cnt,
        };
        let mut setup_flags = StdVideoDecodeH264ReferenceInfoFlags::default();
        setup_flags.set(StdVideoDecodeH264ReferenceInfoFlags::TOP_FIELD_FLAG, true);
        setup_flags.set(
            StdVideoDecodeH264ReferenceInfoFlags::BOTTOM_FIELD_FLAG,
            header.bottom_field_flag,
        );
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
        let previous_slot_info = match self.previous {
            Some((frame_num, pic_order_cnt)) => {
                let mut flags = StdVideoDecodeH264ReferenceInfoFlags::default();
                flags.set(StdVideoDecodeH264ReferenceInfoFlags::TOP_FIELD_FLAG, true);
                let reference = StdVideoDecodeH264ReferenceInfo {
                    flags,
                    frame_num,
                    reserved: 0,
                    pic_order_cnt,
                };
                Some(VkVideoDecodeH264DpbSlotInfoKHR {
                    s_type: VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_DPB_SLOT_INFO_KHR,
                    p_next: null(),
                    p_std_reference_info: &reference,
                })
            }
            None => None,
        };

        let dst_resource = VkVideoPictureResourceInfoKHR {
            s_type: VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
            p_next: null(),
            coded_offset: VkOffset2D { x: 0, y: 0 },
            coded_extent: VkExtent2D {
                width: self.width,
                height: self.height,
            },
            base_array_layer: 0,
            image_view_binding: self.dpb_views[slot],
        };
        let previous_resource = VkVideoPictureResourceInfoKHR {
            s_type: VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
            p_next: null(),
            coded_offset: VkOffset2D { x: 0, y: 0 },
            coded_extent: VkExtent2D {
                width: self.width,
                height: self.height,
            },
            base_array_layer: 0,
            image_view_binding: self.dpb_views[previous_slot],
        };
        let setup_slot = VkVideoReferenceSlotInfoKHR {
            s_type: VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR,
            p_next: (&setup_slot_info as *const VkVideoDecodeH264DpbSlotInfoKHR).cast(),
            slot_index: slot as i32,
            p_picture_resource: &dst_resource,
        };
        let previous_reference_slot = VkVideoReferenceSlotInfoKHR {
            s_type: VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR,
            p_next: previous_slot_info
                .as_ref()
                .map(|info| (info as *const VkVideoDecodeH264DpbSlotInfoKHR).cast())
                .unwrap_or(null()),
            slot_index: previous_slot as i32,
            p_picture_resource: &previous_resource,
        };
        let picture_info = VkVideoDecodeH264PictureInfoKHR {
            s_type: VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_PICTURE_INFO_KHR,
            p_next: null(),
            p_std_picture_info: &std_picture,
            slice_count: 0,
            p_slice_offsets: null(),
        };
        let decode_info = VkVideoDecodeInfoKHR {
            s_type: VK_STRUCTURE_TYPE_VIDEO_DECODE_INFO_KHR,
            p_next: (&picture_info as *const VkVideoDecodeH264PictureInfoKHR).cast(),
            flags: 0,
            src_buffer: self.src_buf,
            src_buffer_offset: 0,
            src_buffer_range: (stream.len() as u64).min(self.src_size),
            dst_picture_resource: dst_resource,
            p_setup_reference_slot: &setup_slot,
            reference_slot_count: if previous_slot_info.is_some() { 1 } else { 0 },
            p_reference_slots: if previous_slot_info.is_some() {
                &previous_reference_slot
            } else {
                null()
            },
        };
        // The compressed bitstream travels to the driver in its own buffer.
        let mut ptr = null_mut();
        if unsafe { (self.fns.map_mem)(self.device, self.src_mem, 0, self.src_size, 0, &mut ptr) }
            != VK_SUCCESS
            || ptr.is_null()
        {
            return Err("vkMapMemory(bitstream) failed".into());
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                stream.as_ptr(),
                ptr as *mut u8,
                stream.len().min(self.src_size as usize),
            );
            (self.fns.unmap_mem)(self.device, self.src_mem);
        }

        unsafe {
            let _ = (self.fns.reset_fences)(self.device, 1, &self.fence);
            let _ = (self.fns.reset_cmd_buf)(self.cmd_buf, 0);
            let beg = VkCommandBufferBeginInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                p_next: null(),
                flags: 0x01,
                p_inheritance_info: null(),
            };
            if (self.fns.begin_cmd_buf)(self.cmd_buf, &beg) != VK_SUCCESS {
                return Err("vkBeginCommandBuffer failed".into());
            }

            // The pictures move into the decoded picture layout.
            let mut barriers = Vec::new();
            for index in 0..2 {
                if !self.layout_ready[index] {
                    barriers.push(VkImageMemoryBarrier {
                        s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                        p_next: null(),
                        src_access_mask: 0,
                        dst_access_mask: 0,
                        old_layout: VK_IMAGE_LAYOUT_UNDEFINED,
                        new_layout: VK_IMAGE_LAYOUT_VIDEO_DECODE_DPB_KHR,
                        src_queue_family_index: u32::MAX,
                        dst_queue_family_index: u32::MAX,
                        image: self.dpb_imgs[index],
                        subresource_range: VkImageSubresourceRange {
                            aspect_mask: 0x01,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        },
                    });
                    self.layout_ready[index] = true;
                }
            }
            if !barriers.is_empty() {
                (self.fns.cmd_pipeline_barrier)(
                    self.cmd_buf,
                    0x0001_0000,
                    0x0001_0000,
                    0,
                    0,
                    null(),
                    0,
                    null(),
                    barriers.len() as u32,
                    barriers.as_ptr(),
                );
            }

            let begin_coding = VkVideoBeginCodingInfoKHR {
                s_type: VK_STRUCTURE_TYPE_VIDEO_BEGIN_CODING_INFO_KHR,
                p_next: null(),
                flags: 0,
                video_session: self.session,
                video_session_parameters: self.session_params,
                reference_slot_count: 0,
                p_reference_slots: null(),
            };
            (self.fns.cmd_begin_video)(self.cmd_buf, &begin_coding);
            (self.fns.cmd_decode_video)(self.cmd_buf, &decode_info);
            let end_coding = VkVideoEndCodingInfoKHR {
                s_type: VK_STRUCTURE_TYPE_VIDEO_END_CODING_INFO_KHR,
                p_next: null(),
                flags: 0,
            };
            (self.fns.cmd_end_video)(self.cmd_buf, &end_coding);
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
            if (self.fns.queue_submit)(self.queue, 1, &submit, self.fence) != VK_SUCCESS {
                return Err("vkQueueSubmit(Vulkan Video decode) failed".into());
            }
            if (self.fns.wait_for_fences)(self.device, 1, &self.fence, 1, 2_000_000_000) != VK_SUCCESS
            {
                return Err("vkWaitForFences(Vulkan Video decode) timed out".into());
            }
        }

        // The picture comes back from the driver's own memory.
        let width = self.width as usize;
        let height = self.height as usize;
        let mut picture_ptr = null_mut();
        let mem = self.dpb_mems[slot];
        if unsafe { (self.fns.map_mem)(self.device, mem, 0, u64::MAX, 0, &mut picture_ptr) }
            != VK_SUCCESS
            || picture_ptr.is_null()
        {
            return Err("vkMapMemory(decoded picture) failed".into());
        }
        let mut picture = DecodedPicture {
            width: self.width,
            height: self.height,
            y: vec![0; width * height],
            u: vec![0; width * height / 4],
            v: vec![0; width * height / 4],
        };
        unsafe {
            let base = picture_ptr as *mut u8;
            let y_offset = self.dpb_y_offset[slot];
            let y_pitch = self.dpb_y_pitch[slot];
            let uv_offset = self.dpb_uv_offset[slot];
            let uv_pitch = self.dpb_uv_pitch[slot];
            for row in 0..height {
                std::ptr::copy_nonoverlapping(
                    base.add(y_offset + row * y_pitch),
                    picture.y.as_mut_ptr().add(row * width),
                    width,
                );
            }
            for row in 0..(height / 2) {
                let chroma = base.add(uv_offset + row * uv_pitch);
                for column in 0..width / 2 {
                    picture.u[row * (width / 2) + column] = *chroma.add(column * 2);
                    picture.v[row * (width / 2) + column] = *chroma.add(column * 2 + 1);
                }
            }
            (self.fns.unmap_mem)(self.device, mem);
        }

        self.slot = previous_slot;
        self.previous = Some((header.frame_num, header.pic_order_cnt));
        let _ = is_key;
        Ok(picture)
    }
}

impl Drop for VulkanVideoDecoder {
    fn drop(&mut self) {
        unsafe {
            if self.src_buf != 0 {
                (self.destroy.destroy_buffer)(self.device, self.src_buf, null_mut());
            }
            if self.src_mem != 0 {
                (self.destroy.free_mem)(self.device, self.src_mem, null_mut());
            }
            for slot in 0..2 {
                if self.dpb_views[slot] != 0 {
                    (self.destroy.destroy_image_view)(self.device, self.dpb_views[slot], null_mut());
                }
                if self.dpb_imgs[slot] != 0 {
                    (self.destroy.destroy_image)(self.device, self.dpb_imgs[slot], null_mut());
                }
                if self.dpb_mems[slot] != 0 {
                    (self.destroy.free_mem)(self.device, self.dpb_mems[slot], null_mut());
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
        // The driver reads these records straight out of the bytes, so their
        // sizes are the ones the Khronos headers name.
        assert_eq!(size_of::<VkVideoDecodeH264ProfileInfoKHR>(), 24);
        assert_eq!(size_of::<VkVideoDecodeH264PictureInfoKHR>(), 40);
        assert_eq!(size_of::<VkVideoDecodeH264DpbSlotInfoKHR>(), 24);
        assert_eq!(size_of::<VkVideoDecodeH264SessionParametersAddInfoKHR>(), 48);
        assert_eq!(size_of::<VkVideoDecodeH264SessionParametersCreateInfoKHR>(), 32);
        assert_eq!(size_of::<VkVideoDecodeInfoKHR>(), 120);
        assert_eq!(size_of::<VkVideoDecodeUsageInfoKHR>(), 24);
    }

    #[test]
    fn the_access_unit_keeps_its_length_prefixed_shape() {
        let sample = [0u8, 0, 0, 2, 0x65, 0x88];
        let stream = access_unit_to_annex_b(&sample, &[]);
        assert_eq!(stream, vec![0, 0, 0, 1, 0x65, 0x88]);
    }
}
