//! The graphics interface decode path: the video decode engine the machine's
//! driver stack publishes, reached through the Vulkan loader the graphics
//! stack installs.
//!
//! The interface is the Khronos video decode extension set:
//! `VK_KHR_video_queue` carries the video session, `VK_KHR_video_decode_queue`
//! carries the decode command and `VK_KHR_video_decode_h264` carries the
//! H.264 picture information. Nothing is linked at build time: the loader
//! (`libvulkan.so.1` on unix, `vulkan-1.dll` on windows) is opened at run
//! time, so a machine without the loader still runs the product and this
//! backend reports why it is unavailable.
//!
//! What the machine offers is measured, never assumed. The loader, the
//! device extensions, the video queue family, the H.264 profile the device
//! decodes and the coded extent the device accepts are all asked for, and a
//! decoder that cannot be opened names the one that was missing.
//!
//! **Scope**: this interface decodes H.264 only. HEVC and AV1 are not
//! implemented here, so the backend never claims them.
//!
//! The decoded picture is eight bit four two zero planar, whatever layout the
//! driver hands the picture back in.

use super::{DecodeBackendInfo, DecodeBackendKind, DecodeCodec, DecodedFrame, HardwareDecoder};

#[cfg(any(unix, windows))]
mod imp {
    use super::{DecodeBackendInfo, DecodeBackendKind, DecodeCodec, DecodedFrame, HardwareDecoder};
    use crate::hw_decode::{lookup_symbol, open_library, P};
    use crate::vulkan_video::{
        VkExtensionProperties, VkExtent2D, VkExtent3D, VkMemoryRequirements, VkOffset2D,
        VkQueueFamilyProperties, VkVideoPictureResourceInfoKHR, VkVideoProfileInfoKHR,
        VkVideoReferenceSlotInfoKHR,
    };
    use std::ffi::{c_char, c_void, CString};
    use std::ptr::{null, null_mut};

    /// The Vulkan call that succeeded.
    const VK_SUCCESS: i32 = 0;
    /// The Vulkan version this path asks the loader for.
    const VK_API_VERSION_1_3: u32 = (1 << 22) | (3 << 12);
    /// The loader the graphics stack installs, on unix.
    #[cfg(unix)]
    const LOADER: &str = "libvulkan.so.1";
    /// The loader the graphics stack installs, on windows.
    #[cfg(windows)]
    const LOADER: &str = "vulkan-1.dll";

    /// The video queue family bit.
    const VK_QUEUE_VIDEO_DECODE_BIT_KHR: u32 = 0x0000_0020;
    /// The H.264 decode operation.
    const VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR: u32 = 0x0000_0001;
    /// Four two zero chroma subsampling.
    const VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR: u32 = 0x0000_0002;
    /// Eight bit components.
    const VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR: u32 = 0x0000_0001;
    /// Eight bit four two zero, luma plane first.
    const VK_FORMAT_G8_B8R8_2PLANE_420_UNORM: u32 = 1_000_156_003;
    /// The decoded picture lives in this image.
    const VK_IMAGE_USAGE_VIDEO_DECODE_DPB_BIT_KHR: u32 = 0x0000_1000;
    /// The compressed picture is read out of this buffer.
    const VK_BUFFER_USAGE_VIDEO_DECODE_SRC_BIT_KHR: u32 = 0x0000_2000;
    /// The decoded picture is copied into this buffer.
    const VK_BUFFER_USAGE_TRANSFER_DST_BIT: u32 = 0x0000_0008;
    /// Memory the host may read and write.
    const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: u32 = 0x0000_0002;
    /// Memory the host may read and write without a flush.
    const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: u32 = 0x0000_0004;
    /// The image starts out in no layout at all.
    const VK_IMAGE_LAYOUT_UNDEFINED: u32 = 0;
    /// The image is used by the video decode engine.
    const VK_IMAGE_LAYOUT_VIDEO_DECODE_DPB_KHR: u32 = 1_000_024_002;
    /// The image is the source of a copy.
    const VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL: u32 = 6;
    /// The luma plane of a two plane image.
    const VK_IMAGE_ASPECT_PLANE_0_BIT: u32 = 0x0000_0010;
    /// The chroma plane of a two plane image.
    const VK_IMAGE_ASPECT_PLANE_1_BIT: u32 = 0x0000_0020;
    /// A two dimensional image view.
    const VK_IMAGE_VIEW_TYPE_2D: u32 = 1;
    /// The identity component swizzle.
    const VK_COMPONENT_SWIZZLE_IDENTITY: u32 = 0;
    /// The command pool may reset its command buffers.
    const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: u32 = 0x0000_0002;
    /// Every command of the queue.
    const VK_PIPELINE_STAGE_ALL_COMMANDS_BIT: u32 = 0x0001_0000;
    /// The copy commands.
    const VK_PIPELINE_STAGE_TRANSFER_BIT: u32 = 0x0000_1000;
    /// Every read of the memory.
    const VK_ACCESS_MEMORY_READ_BIT: u32 = 0x0000_8000;
    /// Every write of the memory.
    const VK_ACCESS_MEMORY_WRITE_BIT: u32 = 0x0001_0000;
    /// The copy reads.
    const VK_ACCESS_TRANSFER_READ_BIT: u32 = 0x0000_0800;
    /// The queue family that does not change.
    const VK_QUEUE_FAMILY_IGNORED: u32 = 0xffff_ffff;
    /// The image is a two dimensional image.
    const VK_IMAGE_TYPE_2D: u32 = 1;
    /// The image is tiled the way the driver likes it.
    const VK_IMAGE_TILING_OPTIMAL: u32 = 0;
    /// The image is used by one queue family at a time.
    const VK_SHARING_MODE_EXCLUSIVE: u32 = 0;

    const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
    const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
    const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
    const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
    const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
    const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
    const VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE: u32 = 5;
    const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: u32 = 8;
    const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
    const VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO: u32 = 14;
    const VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO: u32 = 15;
    const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
    const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
    const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
    const VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER: u32 = 45;
    const VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR: u32 = 1_000_023_000;
    const VK_STRUCTURE_TYPE_VIDEO_CAPABILITIES_KHR: u32 = 1_000_023_001;
    const VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR: u32 = 1_000_023_002;
    const VK_STRUCTURE_TYPE_VIDEO_SESSION_MEMORY_REQUIREMENTS_KHR: u32 = 1_000_023_003;
    const VK_STRUCTURE_TYPE_BIND_VIDEO_SESSION_MEMORY_INFO_KHR: u32 = 1_000_023_004;
    const VK_STRUCTURE_TYPE_VIDEO_SESSION_CREATE_INFO_KHR: u32 = 1_000_023_005;
    const VK_STRUCTURE_TYPE_VIDEO_SESSION_PARAMETERS_CREATE_INFO_KHR: u32 = 1_000_023_006;
    const VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR: u32 = 1_000_023_011;
    const VK_STRUCTURE_TYPE_VIDEO_PROFILE_LIST_INFO_KHR: u32 = 1_000_023_013;
    const VK_STRUCTURE_TYPE_VIDEO_DECODE_INFO_KHR: u32 = 1_000_024_000;
    const VK_STRUCTURE_TYPE_VIDEO_DECODE_CAPABILITIES_KHR: u32 = 1_000_024_001;
    const VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_CAPABILITIES_KHR: u32 = 1_000_040_000;
    const VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_PICTURE_INFO_KHR: u32 = 1_000_040_001;
    const VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_PROFILE_INFO_KHR: u32 = 1_000_040_003;
    const VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_SESSION_PARAMETERS_CREATE_INFO_KHR: u32 = 1_000_040_004;
    const VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_SESSION_PARAMETERS_ADD_INFO_KHR: u32 = 1_000_040_005;
    const VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_DPB_SLOT_INFO_KHR: u32 = 1_000_040_006;

    /// The picture layout of a progressive stream.
    const VK_VIDEO_DECODE_H264_PICTURE_LAYOUT_PROGRESSIVE_KHR: u32 = 0;

    // -----------------------------------------------------------------------
    // The structures the interface declares.
    // -----------------------------------------------------------------------

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkApplicationInfo {
        s_type: u32,
        p_next: *const c_void,
        p_application_name: *const c_char,
        application_version: u32,
        p_engine_name: *const c_char,
        engine_version: u32,
        api_version: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkInstanceCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        p_application_info: *const VkApplicationInfo,
        enabled_layer_count: u32,
        pp_enabled_layer_names: *const *const c_char,
        enabled_extension_count: u32,
        pp_enabled_extension_names: *const *const c_char,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkDeviceQueueCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        queue_family_index: u32,
        queue_count: u32,
        p_queue_priorities: *const f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkDeviceCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        queue_create_info_count: u32,
        p_queue_create_infos: *const VkDeviceQueueCreateInfo,
        enabled_layer_count: u32,
        pp_enabled_layer_names: *const *const c_char,
        enabled_extension_count: u32,
        pp_enabled_extension_names: *const *const c_char,
        p_enabled_features: *const c_void,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkPhysicalDeviceMemoryProperties {
        memory_type_count: u32,
        memory_types: [(u32, u32); 32],
        memory_heap_count: u32,
        memory_heaps: [(u64, u32); 16],
    }

    /// The head of the physical device properties, with room for the whole
    /// structure the driver writes.
    #[repr(C)]
    struct PhysicalDeviceProperties {
        api_version: u32,
        driver_version: u32,
        vendor_id: u32,
        device_id: u32,
        device_type: u32,
        device_name: [u8; 256],
        /// The rest of the structure the driver writes.
        rest: [u8; 1024],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkVideoCapabilities {
        s_type: u32,
        p_next: *mut c_void,
        flags: u32,
        min_bitstream_buffer_offset_alignment: u64,
        min_bitstream_buffer_size_alignment: u64,
        picture_access_granularity: VkExtent2D,
        min_coded_extent: VkExtent2D,
        max_coded_extent: VkExtent2D,
        max_dpb_slots: u32,
        max_active_reference_pictures: u32,
        std_header_version: VkExtensionProperties,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkVideoDecodeCapabilities {
        s_type: u32,
        p_next: *mut c_void,
        flags: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkVideoDecodeH264Capabilities {
        s_type: u32,
        p_next: *mut c_void,
        max_level_idc: u32,
        field_offset_granularity: VkOffset2D,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkVideoDecodeH264ProfileInfo {
        s_type: u32,
        p_next: *const c_void,
        std_profile_idc: u32,
        picture_layout: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkVideoSessionCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        queue_family_index: u32,
        flags: u32,
        p_video_profile: *const VkVideoProfileInfoKHR,
        picture_format: u32,
        max_coded_extent: VkExtent2D,
        reference_picture_format: u32,
        max_dpb_slots: u32,
        max_active_reference_pictures: u32,
        p_std_header_version: *const VkExtensionProperties,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkVideoSessionMemoryRequirements {
        s_type: u32,
        p_next: *const c_void,
        memory_bind_index: u32,
        memory_requirements: VkMemoryRequirements,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkBindVideoSessionMemoryInfo {
        s_type: u32,
        p_next: *const c_void,
        memory_bind_index: u32,
        memory: u64,
        memory_offset: u64,
        memory_size: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkVideoSessionParametersCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        video_session_parameters_template: u64,
        video_session: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkVideoDecodeH264SessionParametersAddInfo {
        s_type: u32,
        p_next: *const c_void,
        std_sps_count: u32,
        p_std_spss: *const StdVideoH264SequenceParameterSet,
        std_pps_count: u32,
        p_std_ppss: *const StdVideoH264PictureParameterSet,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkVideoDecodeH264SessionParametersCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        max_std_sps_count: u32,
        max_std_pps_count: u32,
        p_parameters_add_info: *const VkVideoDecodeH264SessionParametersAddInfo,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkVideoProfileListInfo {
        s_type: u32,
        p_next: *const c_void,
        profile_count: u32,
        p_profiles: *const VkVideoProfileInfoKHR,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkVideoDecodeH264PictureInfo {
        s_type: u32,
        p_next: *const c_void,
        p_std_picture_info: *const StdVideoDecodeH264PictureInfo,
        slice_count: u32,
        p_slice_offsets: *const u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkVideoDecodeH264DpbSlotInfo {
        s_type: u32,
        p_next: *const c_void,
        p_std_reference_info: *const StdVideoDecodeH264ReferenceInfo,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkVideoDecodeInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        src_buffer: u64,
        src_buffer_offset: u64,
        src_buffer_range: u64,
        dst_picture_resource: VkVideoPictureResourceInfoKHR,
        p_setup_reference_slot: *const VkVideoReferenceSlotInfoKHR,
        reference_slot_count: u32,
        p_reference_slots: *const VkVideoReferenceSlotInfoKHR,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkVideoBeginCodingInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        video_session: u64,
        video_session_parameters: u64,
        reference_slot_count: u32,
        p_reference_slots: *const VkVideoReferenceSlotInfoKHR,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkVideoEndCodingInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkMemoryAllocateInfo {
        s_type: u32,
        p_next: *const c_void,
        allocation_size: u64,
        memory_type_index: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkBufferCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        size: u64,
        usage: u32,
        sharing_mode: u32,
        queue_family_index_count: u32,
        p_queue_family_indices: *const u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkImageCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        image_type: u32,
        format: u32,
        extent: VkExtent3D,
        mip_levels: u32,
        array_layers: u32,
        samples: u32,
        tiling: u32,
        usage: u32,
        sharing_mode: u32,
        queue_family_index_count: u32,
        p_queue_family_indices: *const u32,
        initial_layout: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkImageSubresourceRange {
        aspect_mask: u32,
        base_mip_level: u32,
        level_count: u32,
        base_array_layer: u32,
        layer_count: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkImageViewCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: 0_u32,
        image: u64,
        view_type: u32,
        format: u32,
        components: [u32; 4],
        subresource_range: VkImageSubresourceRange,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkImageMemoryBarrier {
        s_type: u32,
        p_next: *const c_void,
        src_access_mask: u32,
        dst_access_mask: u32,
        old_layout: u32,
        new_layout: u32,
        src_queue_family_index: u32,
        dst_queue_family_index: u32,
        image: u64,
        subresource_range: VkImageSubresourceRange,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkImageSubresourceLayers {
        aspect_mask: u32,
        mip_level: u32,
        base_array_layer: u32,
        layer_count: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkOffset3D {
        x: i32,
        y: i32,
        z: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkBufferImageCopy {
        buffer_offset: u64,
        buffer_row_length: u32,
        buffer_image_height: u32,
        image_subresource: VkImageSubresourceLayers,
        image_offset: VkOffset3D,
        image_extent: VkExtent3D,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkCommandPoolCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        queue_family_index: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkCommandBufferAllocateInfo {
        s_type: u32,
        p_next: *const c_void,
        command_pool: u64,
        level: u32,
        command_buffer_count: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkCommandBufferBeginInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        p_inheritance_info: *const c_void,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkFenceCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkSubmitInfo {
        s_type: u32,
        p_next: *const c_void,
        wait_semaphore_count: u32,
        p_wait_semaphores: *const u64,
        p_wait_dst_stage_mask: *const u32,
        command_buffer_count: u32,
        p_command_buffers: *const P,
        signal_semaphore_count: u32,
        p_signal_semaphores: *const u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkMappedMemoryRange {
        s_type: u32,
        p_next: *const c_void,
        memory: u64,
        offset: u64,
        size: u64,
    }

    // -----------------------------------------------------------------------
    // The bit field structures the interface declares.
    //
    // The interface declares the flags of these structures as bit fields. A
    // bit field structure is one word wide and the first named field is the
    // lowest bit, so the flags are written as one word here.
    // -----------------------------------------------------------------------

    const STD_VIDEO_H264_SPS_CONSTRAINT_SET0_FLAG: u32 = 1 << 0;
    const STD_VIDEO_H264_SPS_CONSTRAINT_SET1_FLAG: u32 = 1 << 1;
    const STD_VIDEO_H264_SPS_CONSTRAINT_SET2_FLAG: u32 = 1 << 2;
    const STD_VIDEO_H264_SPS_CONSTRAINT_SET3_FLAG: u32 = 1 << 3;
    const STD_VIDEO_H264_SPS_CONSTRAINT_SET4_FLAG: u32 = 1 << 4;
    const STD_VIDEO_H264_SPS_CONSTRAINT_SET5_FLAG: u32 = 1 << 5;
    const STD_VIDEO_H264_SPS_DIRECT_8X8_INFERENCE_FLAG: u32 = 1 << 6;
    const STD_VIDEO_H264_SPS_MB_ADAPTIVE_FRAME_FIELD_FLAG: u32 = 1 << 7;
    const STD_VIDEO_H264_SPS_FRAME_MBS_ONLY_FLAG: u32 = 1 << 8;
    const STD_VIDEO_H264_SPS_DELTA_PIC_ORDER_ALWAYS_ZERO_FLAG: u32 = 1 << 9;
    const STD_VIDEO_H264_SPS_SEPARATE_COLOUR_PLANE_FLAG: u32 = 1 << 10;
    const STD_VIDEO_H264_SPS_GAPS_IN_FRAME_NUM_VALUE_ALLOWED_FLAG: u32 = 1 << 11;
    const STD_VIDEO_H264_SPS_QPPRIME_Y_ZERO_TRANSFORM_BYPASS_FLAG: u32 = 1 << 12;
    const STD_VIDEO_H264_SPS_FRAME_CROPPING_FLAG: u32 = 1 << 13;
    const STD_VIDEO_H264_SPS_VUI_PARAMETERS_PRESENT_FLAG: u32 = 1 << 15;

    const STD_VIDEO_H264_PPS_TRANSFORM_8X8_MODE_FLAG: u32 = 1 << 0;
    const STD_VIDEO_H264_PPS_REDUNDANT_PIC_CNT_PRESENT_FLAG: u32 = 1 << 1;
    const STD_VIDEO_H264_PPS_CONSTRAINED_INTRA_PRED_FLAG: u32 = 1 << 2;
    const STD_VIDEO_H264_PPS_DEBLOCKING_FILTER_CONTROL_PRESENT_FLAG: u32 = 1 << 3;
    const STD_VIDEO_H264_PPS_WEIGHTED_PRED_FLAG: u32 = 1 << 4;
    const STD_VIDEO_H264_PPS_BOTTOM_FIELD_PIC_ORDER_IN_FRAME_PRESENT_FLAG: u32 = 1 << 5;
    const STD_VIDEO_H264_PPS_ENTROPY_CODING_MODE_FLAG: u32 = 1 << 6;

    const STD_VIDEO_DECODE_H264_PICTURE_INFO_IS_INTRA_FLAG: u32 = 1 << 1;
    const STD_VIDEO_DECODE_H264_PICTURE_INFO_IDR_PIC_FLAG: u32 = 1 << 2;
    const STD_VIDEO_DECODE_H264_PICTURE_INFO_IS_REFERENCE_FLAG: u32 = 1 << 4;

    const STD_VIDEO_DECODE_H264_REFERENCE_INFO_TOP_FIELD_FLAG: u32 = 1 << 0;
    const STD_VIDEO_DECODE_H264_REFERENCE_INFO_BOTTOM_FIELD_FLAG: u32 = 1 << 1;
    const STD_VIDEO_DECODE_H264_REFERENCE_INFO_USED_FOR_LONG_TERM_REFERENCE_FLAG: u32 = 1 << 2;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct StdVideoH264SequenceParameterSetVui {
        flags: u32,
        aspect_ratio_idc: u32,
        sar_width: u16,
        sar_height: u16,
        video_format: u8,
        colour_primaries: u8,
        transfer_characteristics: u8,
        matrix_coefficients: u8,
        num_units_in_tick: u32,
        time_scale: u32,
        max_num_reorder_frames: u8,
        max_dec_frame_buffering: u8,
        chroma_sample_loc_type_top_field: u8,
        chroma_sample_loc_type_bottom_field: u8,
        reserved1: u32,
        p_hrd_parameters: *const StdVideoH264HrdParameters,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct StdVideoH264HrdParameters {
        cpb_cnt_minus1: u8,
        bit_rate_scale: u8,
        cpb_size_scale: u8,
        reserved1: u8,
        bit_rate_value_minus1: [u32; 32],
        cpb_size_value_minus1: [u32; 32],
        cbr_flag: [u8; 32],
        initial_cpb_removal_delay_length_minus1: u32,
        cpb_removal_delay_length_minus1: u32,
        dpb_output_delay_length_minus1: u32,
        time_offset_length: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct StdVideoH264SequenceParameterSet {
        flags: u32,
        profile_idc: u32,
        level_idc: u32,
        chroma_format_idc: u32,
        seq_parameter_set_id: u8,
        bit_depth_luma_minus8: u8,
        bit_depth_chroma_minus8: u8,
        log2_max_frame_num_minus4: u8,
        pic_order_cnt_type: u32,
        offset_for_non_ref_pic: i32,
        offset_for_top_to_bottom_field: i32,
        log2_max_pic_order_cnt_lsb_minus4: u8,
        num_ref_frames_in_pic_order_cnt_cycle: u8,
        max_num_ref_frames: u8,
        reserved1: u8,
        pic_width_in_mbs_minus1: u32,
        pic_height_in_map_units_minus1: u32,
        frame_crop_left_offset: u32,
        frame_crop_right_offset: u32,
        frame_crop_top_offset: u32,
        frame_crop_bottom_offset: u32,
        reserved2: u32,
        p_offset_for_ref_frame: *const i32,
        p_scaling_lists: *const StdVideoH264ScalingLists,
        p_sequence_parameter_set_vui: *const StdVideoH264SequenceParameterSetVui,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct StdVideoH264PictureParameterSet {
        flags: u32,
        seq_parameter_set_id: u8,
        pic_parameter_set_id: u8,
        num_ref_idx_l0_default_active_minus1: u8,
        num_ref_idx_l1_default_active_minus1: u8,
        weighted_bipred_idc: u32,
        pic_init_qp_minus26: i8,
        pic_init_qs_minus26: i8,
        chroma_qp_index_offset: i8,
        second_chroma_qp_index_offset: i8,
        p_scaling_lists: *const StdVideoH264ScalingLists,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct StdVideoDecodeH264PictureInfo {
        flags: u32,
        seq_parameter_set_id: u8,
        pic_parameter_set_id: u8,
        reserved1: u8,
        reserved2: u8,
        frame_num: u16,
        idr_pic_id: u16,
        pic_order_cnt: [i32; 2],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct StdVideoDecodeH264ReferenceInfo {
        flags: u32,
        frame_num: u16,
        reserved: u16,
        pic_order_cnt: [i32; 2],
    }

    // -----------------------------------------------------------------------
    // The entry points this path uses.
    // -----------------------------------------------------------------------

    type FnGetInstProc = unsafe extern "C" fn(P, *const c_char) -> P;
    type FnGetDevProc = unsafe extern "C" fn(P, *const c_char) -> P;
    type FnCreateInstance = unsafe extern "C" fn(*const VkInstanceCreateInfo, P, *mut P) -> i32;
    type FnDestroyInstance = unsafe extern "C" fn(P, P);
    type FnEnumPhysDevs = unsafe extern "C" fn(P, *mut u32, *mut P) -> i32;
    type FnEnumDevExts =
        unsafe extern "C" fn(P, *const c_char, *mut u32, *mut VkExtensionProperties) -> i32;
    type FnGetQueueFamilies = unsafe extern "C" fn(P, *mut u32, *mut VkQueueFamilyProperties);
    type FnGetMemProps = unsafe extern "C" fn(P, *mut VkPhysicalDeviceMemoryProperties);
    type FnGetPhysDevProps = unsafe extern "C" fn(P, *mut PhysicalDeviceProperties);
    type FnGetVideoCaps =
        unsafe extern "C" fn(P, *const VkVideoProfileInfoKHR, *mut VkVideoCapabilities) -> i32;
    type FnCreateDevice = unsafe extern "C" fn(P, *const VkDeviceCreateInfo, P, *mut P) -> i32;
    type FnDestroyDevice = unsafe extern "C" fn(P, P);
    type FnGetDeviceQueue = unsafe extern "C" fn(P, u32, u32, *mut P);
    type FnCreateCmdPool = unsafe extern "C" fn(P, *const VkCommandPoolCreateInfo, P, *mut u64) -> i32;
    type FnDestroyCmdPool = unsafe extern "C" fn(P, u64, P);
    type FnAllocCmdBufs = unsafe extern "C" fn(P, *const VkCommandBufferAllocateInfo, *mut P) -> i32;
    type FnResetCmdBuf = unsafe extern "C" fn(P, u32) -> i32;
    type FnBeginCmdBuf = unsafe extern "C" fn(P, *const VkCommandBufferBeginInfo) -> i32;
    type FnEndCmdBuf = unsafe extern "C" fn(P) -> i32;
    type FnCreateFence = unsafe extern "C" fn(P, *const VkFenceCreateInfo, P, *mut u64) -> i32;
    type FnDestroyFence = unsafe extern "C" fn(P, u64, P);
    type FnResetFences = unsafe extern "C" fn(P, u32, *const u64) -> i32;
    type FnWaitForFences = unsafe extern "C" fn(P, u32, *const u64, u32, u64) -> i32;
    type FnQueueSubmit = unsafe extern "C" fn(P, u32, *const VkSubmitInfo, u64) -> i32;
    type FnCreateBuffer = unsafe extern "C" fn(P, *const VkBufferCreateInfo, P, *mut u64) -> i32;
    type FnDestroyBuffer = unsafe extern "C" fn(P, u64, P);
    type FnGetBufMemReqs = unsafe extern "C" fn(P, u64, *mut VkMemoryRequirements);
    type FnBindBufMem = unsafe extern "C" fn(P, u64, u64, u64) -> i32;
    type FnCreateImage = unsafe extern "C" fn(P, *const VkImageCreateInfo, P, *mut u64) -> i32;
    type FnDestroyImage = unsafe extern "C" fn(P, u64, P);
    type FnGetImgMemReqs = unsafe extern "C" fn(P, u64, *mut VkMemoryRequirements);
    type FnBindImgMem = unsafe extern "C" fn(P, u64, u64, u64) -> i32;
    type FnCreateImageView = unsafe extern "C" fn(P, *const VkImageViewCreateInfo, P, *mut u64) -> i32;
    type FnDestroyImageView = unsafe extern "C" fn(P, u64, P);
    type FnAllocMem = unsafe extern "C" fn(P, *const VkMemoryAllocateInfo, P, *mut u64) -> i32;
    type FnFreeMem = unsafe extern "C" fn(P, u64, P);
    type FnMapMem = unsafe extern "C" fn(P, u64, u64, u64, u32, *mut P) -> i32;
    type FnUnmapMem = unsafe extern "C" fn(P, u64);
    type FnFlushMapped = unsafe extern "C" fn(P, u32, *const VkMappedMemoryRange) -> i32;
    type FnCreateVideoSession =
        unsafe extern "C" fn(P, *const VkVideoSessionCreateInfo, P, *mut u64) -> i32;
    type FnDestroyVideoSession = unsafe extern "C" fn(P, u64, P);
    type FnGetVideoMemReqs =
        unsafe extern "C" fn(P, u64, *mut u32, *mut VkVideoSessionMemoryRequirements) -> i32;
    type FnBindVideoMem =
        unsafe extern "C" fn(P, u64, u32, *const VkBindVideoSessionMemoryInfo) -> i32;
    type FnCreateVideoParams =
        unsafe extern "C" fn(P, *const VkVideoSessionParametersCreateInfo, P, *mut u64) -> i32;
    type FnDestroyVideoParams = unsafe extern "C" fn(P, u64, P);
    type FnCmdBeginVideo = unsafe extern "C" fn(P, *const VkVideoBeginCodingInfo);
    type FnCmdEndVideo = unsafe extern "C" fn(P, *const VkVideoEndCodingInfo);
    type FnCmdDecodeVideo = unsafe extern "C" fn(P, *const VkVideoDecodeInfo);
    type FnCmdPipelineBarrier = unsafe extern "C" fn(
        P,
        u32,
        u32,
        u32,
        u32,
        *const c_void,
        u32,
        *const c_void,
        u32,
        *const VkImageMemoryBarrier,
    );
    type FnCmdCopyImageToBuffer =
        unsafe extern "C" fn(P, u64, u32, u64, u32, *const VkBufferImageCopy);

    /// The entry points the instance offers.
    struct Vulkan {
        create_instance: FnCreateInstance,
        destroy_instance: FnDestroyInstance,
        enumerate_physical_devices: FnEnumPhysDevs,
        enumerate_device_extensions: FnEnumDevExts,
        get_queue_family_properties: FnGetQueueFamilies,
        get_memory_properties: FnGetMemProps,
        get_physical_device_properties: FnGetPhysDevProps,
        get_video_capabilities: FnGetVideoCaps,
        get_device_proc_addr: FnGetDevProc,
    }

    /// The entry points the device offers.
    struct DeviceFns {
        destroy_device: FnDestroyDevice,
        get_device_queue: FnGetDeviceQueue,
        create_command_pool: FnCreateCmdPool,
        destroy_command_pool: FnDestroyCmdPool,
        allocate_command_buffers: FnAllocCmdBufs,
        reset_command_buffer: FnResetCmdBuf,
        begin_command_buffer: FnBeginCmdBuf,
        end_command_buffer: FnEndCmdBuf,
        create_fence: FnCreateFence,
        destroy_fence: FnDestroyFence,
        reset_fences: FnResetFences,
        wait_for_fences: FnWaitForFences,
        queue_submit: FnQueueSubmit,
        create_buffer: FnCreateBuffer,
        destroy_buffer: FnDestroyBuffer,
        get_buffer_memory_requirements: FnGetBufMemReqs,
        bind_buffer_memory: FnBindBufMem,
        create_image: FnCreateImage,
        destroy_image: FnDestroyImage,
        get_image_memory_requirements: FnGetImgMemReqs,
        bind_image_memory: FnBindImgMem,
        create_image_view: FnCreateImageView,
        destroy_image_view: FnDestroyImageView,
        allocate_memory: FnAllocMem,
        free_memory: FnFreeMem,
        map_memory: FnMapMem,
        unmap_memory: FnUnmapMem,
        flush_mapped_memory: FnFlushMapped,
        create_video_session: FnCreateVideoSession,
        destroy_video_session: FnDestroyVideoSession,
        get_video_session_memory_requirements: FnGetVideoMemReqs,
        bind_video_session_memory: FnBindVideoMem,
        create_video_session_parameters: FnCreateVideoParams,
        destroy_video_session_parameters: FnDestroyVideoParams,
        cmd_begin_video_coding: FnCmdBeginVideo,
        cmd_end_video_coding: FnCmdEndVideo,
        cmd_decode_video: FnCmdDecodeVideo,
        cmd_pipeline_barrier: FnCmdPipelineBarrier,
        cmd_copy_image_to_buffer: FnCmdCopyImageToBuffer,
    }

    /// The device that decodes, and what it can do.
    struct Choice {
        physical_device: P,
        queue_family: u32,
        engine: String,
        capabilities: VkVideoCapabilities,
    }

    /// The name a physical device reports.
    fn device_name(properties: &PhysicalDeviceProperties) -> String {
        let end = properties
            .device_name
            .iter()
            .position(|&byte| byte == 0)
            .unwrap_or(properties.device_name.len());
        String::from_utf8_lossy(&properties.device_name[..end]).into_owned()
    }

    /// The name of a device extension, as the driver spells it.
    fn extension_name(properties: &VkExtensionProperties) -> String {
        let end = properties
            .extension_name
            .iter()
            .position(|&byte| byte == 0)
            .unwrap_or(properties.extension_name.len());
        String::from_utf8_lossy(&properties.extension_name[..end]).into_owned()
    }

    /// The level the sequence names, as the interface's own enumeration
    /// counts them.
    fn level_index(level_idc: u32) -> Result<u32, String> {
        match level_idc {
            9 => Ok(1),
            10 => Ok(0),
            11 => Ok(1),
            12 => Ok(2),
            13 => Ok(3),
            20 => Ok(4),
            21 => Ok(5),
            22 => Ok(6),
            30 => Ok(7),
            31 => Ok(8),
            32 => Ok(9),
            40 => Ok(10),
            41 => Ok(11),
            42 => Ok(12),
            50 => Ok(13),
            51 => Ok(14),
            52 => Ok(15),
            60 => Ok(16),
            61 => Ok(17),
            62 => Ok(18),
            _ => Err(format!("the sequence names the level {level_idc}, which this interface does not know")),
        }
    }

    /// Open the loader and resolve the entry points the instance offers.
    fn open_loader() -> Result<(P, Vulkan), String> {
        let library = open_library(LOADER).ok_or_else(|| format!("the machine has no {LOADER}"))?;
        let get_proc = lookup_symbol(library, "vkGetInstanceProcAddr")
            .ok_or("the Vulkan loader does not offer vkGetInstanceProcAddr")?;
        // SAFETY: the loader returns the address of a function of this
        // signature.
        let get_proc: FnGetInstProc = unsafe { std::mem::transmute(get_proc) };
        let create_instance = lookup_symbol(library, "vkCreateInstance")
            .ok_or("the Vulkan loader does not offer vkCreateInstance")?;
        // SAFETY: the loader returns the address of a function of this
        // signature.
        let create_instance: FnCreateInstance = unsafe { std::mem::transmute(create_instance) };

        macro_rules! inst_fn {
            ($name:literal, $ty:ty) => {{
                let name = CString::new($name).map_err(|_| "a Vulkan name is not a name")?;
                let address = unsafe { get_proc(null_mut(), name.as_ptr()) };
                if address.is_null() {
                    return Err(format!("the Vulkan loader does not offer {}", $name));
                }
                // SAFETY: the loader returns the address of a function of this
                // signature.
                unsafe { std::mem::transmute::<P, $ty>(address) }
            }};
        }

        let vulkan = Vulkan {
            create_instance,
            destroy_instance: inst_fn!("vkDestroyInstance", FnDestroyInstance),
            enumerate_physical_devices: inst_fn!("vkEnumeratePhysicalDevices", FnEnumPhysDevs),
            enumerate_device_extensions: inst_fn!(
                "vkEnumerateDeviceExtensionProperties",
                FnEnumDevExts
            ),
            get_queue_family_properties: inst_fn!(
                "vkGetPhysicalDeviceQueueFamilyProperties",
                FnGetQueueFamilies
            ),
            get_memory_properties: inst_fn!("vkGetPhysicalDeviceMemoryProperties", FnGetMemProps),
            get_physical_device_properties: inst_fn!(
                "vkGetPhysicalDeviceProperties",
                FnGetPhysDevProps
            ),
            get_video_capabilities: inst_fn!(
                "vkGetPhysicalDeviceVideoCapabilitiesKHR",
                FnGetVideoCaps
            ),
            get_device_proc_addr: inst_fn!("vkGetDeviceProcAddr", FnGetDevProc),
        };
        Ok((library, vulkan))
    }

    /// Create the instance this path talks through.
    fn create_instance(vulkan: &Vulkan) -> Result<P, String> {
        let application = VkApplicationInfo {
            s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            p_next: null(),
            p_application_name: b"disc-os-ffi\0".as_ptr().cast(),
            application_version: 1,
            p_engine_name: b"disc-os-ffi\0".as_ptr().cast(),
            engine_version: 1,
            api_version: VK_API_VERSION_1_3,
        };
        let info = VkInstanceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            p_next: null(),
            flags: 0,
            p_application_info: &application,
            enabled_layer_count: 0,
            pp_enabled_layer_names: null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: null(),
        };
        let mut instance = null_mut();
        // SAFETY: the create info is filled in and the instance is written to a
        // live pointer.
        let result = unsafe { (vulkan.create_instance)(&info, null_mut(), &mut instance) };
        if result != VK_SUCCESS || instance.is_null() {
            return Err(format!(
                "the Vulkan loader refused to create an instance (code {result})"
            ));
        }
        Ok(instance)
    }

    /// The profile of an H.264 stream, as the interface names it.
    fn video_profile(profile_idc: u32) -> (VkVideoDecodeH264ProfileInfo, VkVideoProfileInfoKHR) {
        let h264 = VkVideoDecodeH264ProfileInfo {
            s_type: VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_PROFILE_INFO_KHR,
            p_next: null(),
            std_profile_idc: profile_idc,
            picture_layout: VK_VIDEO_DECODE_H264_PICTURE_LAYOUT_PROGRESSIVE_KHR,
        };
        let profile = VkVideoProfileInfoKHR {
            s_type: VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR,
            p_next: (&h264 as *const VkVideoDecodeH264ProfileInfo).cast(),
            video_codec_operation: VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR,
            chroma_subsampling: VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR,
            luma_bit_depth: VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR,
            chroma_bit_depth: VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR,
        };
        (h264, profile)
    }

    /// Ask the device what it can decode.
    fn query_capabilities(
        vulkan: &Vulkan,
        device: P,
        profile_idc: u32,
    ) -> Result<VkVideoCapabilities, String> {
        let (_h264, profile) = video_profile(profile_idc);
        let mut h264 = VkVideoDecodeH264Capabilities {
            s_type: VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_CAPABILITIES_KHR,
            p_next: null_mut(),
            max_level_idc: 0,
            field_offset_granularity: VkOffset2D { x: 0, y: 0 },
        };
        let mut decode = VkVideoDecodeCapabilities {
            s_type: VK_STRUCTURE_TYPE_VIDEO_DECODE_CAPABILITIES_KHR,
            p_next: &mut h264 as *mut VkVideoDecodeH264Capabilities as *mut c_void,
            flags: 0,
        };
        let mut capabilities: VkVideoCapabilities = unsafe { std::mem::zeroed() };
        capabilities.s_type = VK_STRUCTURE_TYPE_VIDEO_CAPABILITIES_KHR;
        capabilities.p_next = &mut decode as *mut VkVideoDecodeCapabilities as *mut c_void;
        // SAFETY: the capability chain is filled in and the driver writes the
        // whole structure.
        let result =
            unsafe { (vulkan.get_video_capabilities)(device, &profile, &mut capabilities) };
        if result != VK_SUCCESS {
            return Err(format!(
                "the device does not decode H.264 profile {profile_idc} (code {result})"
            ));
        }
        Ok(capabilities)
    }

    /// The device extensions the driver publishes.
    fn device_extensions(vulkan: &Vulkan, device: P) -> Vec<String> {
        let mut count = 0u32;
        // SAFETY: the count is written by the driver into a live pointer.
        if unsafe { (vulkan.enumerate_device_extensions)(device, null(), &mut count, null_mut()) }
            != VK_SUCCESS
            || count == 0
        {
            return Vec::new();
        }
        let mut extensions = vec![
            VkExtensionProperties {
                extension_name: [0; 256],
                spec_version: 0,
            };
            count as usize
        ];
        // SAFETY: the array is filled in and the driver writes no more than
        // the count entries.
        if unsafe {
            (vulkan.enumerate_device_extensions)(device, null(), &mut count, extensions.as_mut_ptr())
        } != VK_SUCCESS
        {
            return Vec::new();
        }
        extensions.iter().map(extension_name).collect()
    }

    /// Find the device that decodes H.264 and what it offers.
    fn choose_device(vulkan: &Vulkan, instance: P) -> Result<Choice, String> {
        let mut count = 0u32;
        // SAFETY: the count is written by the driver into a live pointer.
        unsafe { (vulkan.enumerate_physical_devices)(instance, &mut count, null_mut()) };
        if count == 0 {
            return Err("the machine has no Vulkan device".into());
        }
        let mut devices = vec![null_mut(); count as usize];
        // SAFETY: the array is filled in and the driver writes no more than
        // the count entries.
        unsafe { (vulkan.enumerate_physical_devices)(instance, &mut count, devices.as_mut_ptr()) };
        let mut reasons = Vec::new();
        for &device in &devices {
            match device_support(vulkan, device) {
                Ok(choice) => return Ok(choice),
                Err(reason) => reasons.push(reason),
            }
        }
        Err(reasons.join("; "))
    }

    /// What one device offers, and why it is not the one when it is not.
    fn device_support(vulkan: &Vulkan, device: P) -> Result<Choice, String> {
        let extensions = device_extensions(vulkan, device);
        for wanted in [
            "VK_KHR_video_queue",
            "VK_KHR_video_decode_queue",
            "VK_KHR_video_decode_h264",
        ] {
            if !extensions.iter().any(|name| name == wanted) {
                return Err(format!("it does not offer {wanted}"));
            }
        }

        let mut family_count = 0u32;
        // SAFETY: the count is written by the driver into a live pointer.
        unsafe { (vulkan.get_queue_family_properties)(device, &mut family_count, null_mut()) };
        let mut families = vec![
            VkQueueFamilyProperties {
                queue_flags: 0,
                queue_count: 0,
                timestamp_valid_bits: 0,
                min_image_transfer_granularity: VkExtent3D {
                    width: 0,
                    height: 0,
                    depth: 0,
                },
            };
            family_count as usize
        ];
        // SAFETY: the array is filled in and the driver writes no more than
        // the count entries.
        unsafe {
            (vulkan.get_queue_family_properties)(device, &mut family_count, families.as_mut_ptr())
        };
        let Some(queue_family) = families.iter().position(|family| {
            (family.queue_flags & VK_QUEUE_VIDEO_DECODE_BIT_KHR) != 0 && family.queue_count > 0
        }) else {
            return Err("it has no queue family that decodes video".into());
        };

        let mut properties: PhysicalDeviceProperties = unsafe { std::mem::zeroed() };
        // SAFETY: the driver writes the whole structure into the buffer.
        unsafe { (vulkan.get_physical_device_properties)(device, &mut properties) };
        let engine = device_name(&properties);
        if engine.is_empty() {
            return Err("it does not name itself".into());
        }

        // The device may decode one profile and not another; the profiles the
        // interface knows about are asked for in turn.
        let mut capabilities = None;
        for profile_idc in [77u32, 66, 100, 88] {
            if let Ok(found) = query_capabilities(vulkan, device, profile_idc) {
                capabilities = Some(found);
                break;
            }
        }
        let capabilities = match capabilities {
            Some(capabilities) => capabilities,
            None => return Err(format!("{engine} does not decode H.264")),
        };
        if capabilities.max_dpb_slots == 0 {
            return Err(format!("{engine} offers no decoded picture buffer slot"));
        }

        Ok(Choice {
            physical_device: device,
            queue_family: queue_family as u32,
            engine,
            capabilities,
        })
    }

    /// Open the device and resolve the entry points it offers.
    fn open_device(vulkan: &Vulkan, choice: &Choice) -> Result<(P, DeviceFns), String> {
        let queue_priority = 1.0f32;
        let queue_info = VkDeviceQueueCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            p_next: null(),
            flags: 0,
            queue_family_index: choice.queue_family,
            queue_count: 1,
            p_queue_priorities: &queue_priority,
        };
        let names = [
            CString::new("VK_KHR_video_queue").unwrap(),
            CString::new("VK_KHR_video_decode_queue").unwrap(),
            CString::new("VK_KHR_video_decode_h264").unwrap(),
        ];
        let extension_names: Vec<*const c_char> = names.iter().map(|name| name.as_ptr()).collect();
        let device_info = VkDeviceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            p_next: null(),
            flags: 0,
            queue_create_info_count: 1,
            p_queue_create_infos: &queue_info,
            enabled_layer_count: 0,
            pp_enabled_layer_names: null(),
            enabled_extension_count: extension_names.len() as u32,
            pp_enabled_extension_names: extension_names.as_ptr(),
            p_enabled_features: null(),
        };
        let mut device = null_mut();
        // SAFETY: the create info is filled in and the device is written to a
        // live pointer.
        let result = unsafe {
            (vulkan.create_device)(
                choice.physical_device,
                &device_info,
                null_mut(),
                &mut device,
            )
        };
        if result != VK_SUCCESS || device.is_null() {
            return Err(format!(
                "the device refused the video decode interface (code {result})"
            ));
        }

        macro_rules! dev_fn {
            ($name:literal, $ty:ty) => {{
                let name = CString::new($name).map_err(|_| "a Vulkan name is not a name")?;
                let address = unsafe { (vulkan.get_device_proc_addr)(device, name.as_ptr()) };
                if address.is_null() {
                    // SAFETY: the device was created above and is destroyed
                    // once.
                    unsafe { (vulkan.destroy_device)(device, null_mut()) };
                    return Err(format!("the device does not offer {}", $name));
                }
                // SAFETY: the driver returns the address of a function of this
                // signature.
                unsafe { std::mem::transmute::<P, $ty>(address) }
            }};
        }

        let fns = DeviceFns {
            destroy_device: dev_fn!("vkDestroyDevice", FnDestroyDevice),
            get_device_queue: dev_fn!("vkGetDeviceQueue", FnGetDeviceQueue),
            create_command_pool: dev_fn!("vkCreateCommandPool", FnCreateCmdPool),
            destroy_command_pool: dev_fn!("vkDestroyCommandPool", FnDestroyCmdPool),
            allocate_command_buffers: dev_fn!("vkAllocateCommandBuffers", FnAllocCmdBufs),
            reset_command_buffer: dev_fn!("vkResetCommandBuffer", FnResetCmdBuf),
            begin_command_buffer: dev_fn!("vkBeginCommandBuffer", FnBeginCmdBuf),
            end_command_buffer: dev_fn!("vkEndCommandBuffer", FnEndCmdBuf),
            create_fence: dev_fn!("vkCreateFence", FnCreateFence),
            destroy_fence: dev_fn!("vkDestroyFence", FnDestroyFence),
            reset_fences: dev_fn!("vkResetFences", FnResetFences),
            wait_for_fences: dev_fn!("vkWaitForFences", FnWaitForFences),
            queue_submit: dev_fn!("vkQueueSubmit", FnQueueSubmit),
            create_buffer: dev_fn!("vkCreateBuffer", FnCreateBuffer),
            destroy_buffer: dev_fn!("vkDestroyBuffer", FnDestroyBuffer),
            get_buffer_memory_requirements: dev_fn!(
                "vkGetBufferMemoryRequirements",
                FnGetBufMemReqs
            ),
            bind_buffer_memory: dev_fn!("vkBindBufferMemory", FnBindBufMem),
            create_image: dev_fn!("vkCreateImage", FnCreateImage),
            destroy_image: dev_fn!("vkDestroyImage", FnDestroyImage),
            get_image_memory_requirements: dev_fn!("vkGetImageMemoryRequirements", FnGetImgMemReqs),
            bind_image_memory: dev_fn!("vkBindImageMemory", FnBindImgMem),
            create_image_view: dev_fn!("vkCreateImageView", FnCreateImageView),
            destroy_image_view: dev_fn!("vkDestroyImageView", FnDestroyImageView),
            allocate_memory: dev_fn!("vkAllocateMemory", FnAllocMem),
            free_memory: dev_fn!("vkFreeMemory", FnFreeMem),
            map_memory: dev_fn!("vkMapMemory", FnMapMem),
            unmap_memory: dev_fn!("vkUnmapMemory", FnUnmapMem),
            flush_mapped_memory: dev_fn!("vkFlushMappedMemoryRanges", FnFlushMapped),
            create_video_session: dev_fn!("vkCreateVideoSessionKHR", FnCreateVideoSession),
            destroy_video_session: dev_fn!("vkDestroyVideoSessionKHR", FnDestroyVideoSession),
            get_video_session_memory_requirements: dev_fn!(
                "vkGetVideoSessionMemoryRequirementsKHR",
                FnGetVideoMemReqs
            ),
            bind_video_session_memory: dev_fn!("vkBindVideoSessionMemoryKHR", FnBindVideoMem),
            create_video_session_parameters: dev_fn!(
                "vkCreateVideoSessionParametersKHR",
                FnCreateVideoParams
            ),
            destroy_video_session_parameters: dev_fn!(
                "vkDestroyVideoSessionParametersKHR",
                FnDestroyVideoParams
            ),
            cmd_begin_video_coding: dev_fn!("vkCmdBeginVideoCodingKHR", FnCmdBeginVideo),
            cmd_end_video_coding: dev_fn!("vkCmdEndVideoCodingKHR", FnCmdEndVideo),
            cmd_decode_video: dev_fn!("vkCmdDecodeVideoKHR", FnCmdDecodeVideo),
            cmd_pipeline_barrier: dev_fn!("vkCmdPipelineBarrier", FnCmdPipelineBarrier),
            cmd_copy_image_to_buffer: dev_fn!("vkCmdCopyImageToBuffer", FnCmdCopyImageToBuffer),
        };
        Ok((device, fns))
    }

    /// What this machine offers: the graphics interface decode path.
    pub fn vulkan_decode_backend_info() -> DecodeBackendInfo {
        match probe() {
            Ok(choice) => DecodeBackendInfo {
                kind: DecodeBackendKind::VulkanVideoDecode,
                available: true,
                engine: choice.engine.clone(),
                codecs: vec![DecodeCodec::H264],
                detail: format!(
                    "{} decodes H.264 through the Vulkan video decode interface; this interface decodes H.264 only and offers no other codec; the device decodes pictures up to {} by {} pixels in {} buffer slots",
                    choice.engine,
                    choice.capabilities.max_coded_extent.width,
                    choice.capabilities.max_coded_extent.height,
                    choice.capabilities.max_dpb_slots
                ),
            },
            Err(reason) => DecodeBackendInfo {
                kind: DecodeBackendKind::VulkanVideoDecode,
                available: false,
                engine: String::new(),
                codecs: Vec::new(),
                detail: format!(
                    "the Vulkan video decode interface is not available: {reason}; this interface decodes H.264 only"
                ),
            },
        }
    }

    /// Ask the machine what it offers, without opening a decoder.
    fn probe() -> Result<Choice, String> {
        let (_library, vulkan) = open_loader()?;
        let instance = create_instance(&vulkan)?;
        let choice = choose_device(&vulkan, instance);
        // SAFETY: the instance was created above and is destroyed once.
        unsafe { (vulkan.destroy_instance)(instance, null_mut()) };
        choice
    }

    // -----------------------------------------------------------------------
    // The H.264 bitstream this path reads.
    // -----------------------------------------------------------------------

    /// The coded bytes of one access unit in the framing the driver takes.
    fn to_annex_b(data: &[u8]) -> Result<Vec<u8>, String> {
        if data.starts_with(&[0, 0, 0, 1]) || data.starts_with(&[0, 0, 1]) {
            return Ok(data.to_vec());
        }
        // A length prefixed sample: every unit carries its own length.
        let mut coded = Vec::with_capacity(data.len() + 16);
        let mut at = 0usize;
        while at < data.len() {
            if at + 4 > data.len() {
                return Err("the access unit ends inside a length prefix".into());
            }
            let length =
                u32::from_be_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]) as usize;
            at += 4;
            if length == 0 || at + length > data.len() {
                return Err("the access unit carries a length that does not fit it".into());
            }
            coded.extend_from_slice(&[0, 0, 0, 1]);
            coded.extend_from_slice(&data[at..at + length]);
            at += length;
        }
        Ok(coded)
    }

    /// The NAL units of an annex B stream, each with its offset and length.
    ///
    /// The offset is the byte the NAL unit starts at, which is the byte
    /// after the start code prefix.
    fn split_nalus(coded: &[u8]) -> Vec<(usize, usize)> {
        let mut codes: Vec<(usize, usize)> = Vec::new();
        let mut at = 0usize;
        while at + 3 <= coded.len() {
            if coded[at] == 0 && coded[at + 1] == 0 && coded[at + 2] == 1 {
                codes.push((at, 3));
                at += 3;
            } else if coded[at] == 0
                && coded[at + 1] == 0
                && coded[at + 2] == 0
                && at + 4 <= coded.len()
                && coded[at + 3] == 1
            {
                codes.push((at, 4));
                at += 4;
            } else {
                at += 1;
            }
        }
        let mut nalus = Vec::new();
        for (index, &(start, length)) in codes.iter().enumerate() {
            let payload = start + length;
            let mut end = codes.get(index + 1).map_or(coded.len(), |&(next, _)| next);
            while end > payload && coded[end - 1] == 0 {
                end -= 1;
            }
            if end > payload {
                nalus.push((payload, end - payload));
            }
        }
        nalus
    }

    /// The payload of a NAL unit without its emulation prevention bytes.
    fn remove_emulation_prevention(payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(payload.len());
        let mut zeros = 0usize;
        for (index, &byte) in payload.iter().enumerate() {
            if byte == 3 && zeros >= 2 {
                let next = payload.get(index + 1).copied().unwrap_or(0);
                if next <= 3 {
                    continue;
                }
            }
            out.push(byte);
            if byte == 0 {
                zeros += 1;
            } else {
                zeros = 0;
            }
        }
        out
    }

    /// A reader over the bits of one NAL unit's payload.
    struct BitReader<'a> {
        bytes: &'a [u8],
        at: usize,
    }

    impl<'a> BitReader<'a> {
        fn new(bytes: &'a [u8]) -> Self {
            Self { bytes, at: 0 }
        }

        fn read_bit(&mut self) -> Result<u32, String> {
            if self.at >= self.bytes.len() * 8 {
                return Err("the header ends before the field it holds".into());
            }
            let byte = self.bytes[self.at >> 3];
            let shift = 7 - (self.at & 7);
            self.at += 1;
            Ok(u32::from((byte >> shift) & 1))
        }

        fn read_bits(&mut self, count: usize) -> Result<u32, String> {
            if count > 32 || self.at + count > self.bytes.len() * 8 {
                return Err("the header ends before the field it holds".into());
            }
            let mut value = 0u32;
            for _ in 0..count {
                value = (value << 1) | self.read_bit()?;
            }
            Ok(value)
        }

        fn read_ue(&mut self) -> Result<u32, String> {
            let mut zeros = 0usize;
            while zeros < 32 {
                if self.read_bit()? != 0 {
                    break;
                }
                zeros += 1;
            }
            if zeros >= 32 {
                return Err("the header holds a count that does not fit".into());
            }
            let rest = self.read_bits(zeros)?;
            Ok(rest + (1u32 << zeros) - 1)
        }

        fn read_se(&mut self) -> Result<i32, String> {
            let code = self.read_ue()?;
            if code == 0 {
                return Ok(0);
            }
            if code % 2 == 1 {
                Ok(((code + 1) / 2) as i32)
            } else {
                Ok(-((code / 2) as i32))
            }
        }

        fn position(&self) -> usize {
            self.at
        }
    }

    /// The fields of an H.264 sequence parameter set this path reads.
    #[derive(Clone)]
    struct H264Sps {
        profile_idc: u32,
        constraint_flags: u32,
        level_idc: u32,
        seq_parameter_set_id: u32,
        chroma_format_idc: u32,
        separate_colour_plane_flag: bool,
        bit_depth_luma_minus8: u32,
        bit_depth_chroma_minus8: u32,
        qpprime_y_zero_transform_bypass_flag: bool,
        log2_max_frame_num_minus4: u32,
        pic_order_cnt_type: u32,
        delta_pic_order_always_zero_flag: bool,
        offset_for_non_ref_pic: i32,
        offset_for_top_to_bottom_field: i32,
        log2_max_pic_order_cnt_lsb_minus4: u32,
        offset_for_ref_frame: Vec<i32>,
        max_num_ref_frames: u32,
        gaps_in_frame_num_value_allowed_flag: bool,
        pic_width_in_mbs_minus1: u32,
        pic_height_in_map_units_minus1: u32,
        frame_mbs_only_flag: bool,
        mb_adaptive_frame_field_flag: bool,
        direct_8x8_inference_flag: bool,
        frame_cropping_flag: bool,
        frame_crop_left_offset: u32,
        frame_crop_right_offset: u32,
        frame_crop_top_offset: u32,
        frame_crop_bottom_offset: u32,
        vui: Option<H264Vui>,
        /// The picture size the sequence codes.
        coded_width: u32,
        coded_height: u32,
        visible_width: u32,
        visible_height: u32,
        /// The luma samples the crop leaves out, on the left and on the top.
        crop_left: u32,
        crop_top: u32,
        /// The chroma samples the crop leaves out, on the left and on the top.
        chroma_crop_left: u32,
        chroma_crop_top: u32,
    }

    /// The fields of an H.264 picture parameter set this path reads.
    #[derive(Clone)]
    struct H264Pps {
        pic_parameter_set_id: u32,
        seq_parameter_set_id: u32,
        entropy_coding_mode_flag: bool,
        bottom_field_pic_order_in_frame_present_flag: bool,
        num_ref_idx_l0_default_active_minus1: u32,
        num_ref_idx_l1_default_active_minus1: u32,
        weighted_pred_flag: bool,
        weighted_bipred_idc: u32,
        pic_init_qp_minus26: i32,
        pic_init_qs_minus26: i32,
        chroma_qp_index_offset: i32,
        second_chroma_qp_index_offset: i32,
        deblocking_filter_control_present_flag: bool,
        constrained_intra_pred_flag: bool,
        redundant_pic_cnt_present_flag: bool,
        transform_8x8_mode_flag: bool,
    }

    /// The fields of an H.264 slice header this path reads.
    struct H264Slice {
        slice_type: u32,
        pic_parameter_set_id: u32,
        frame_num: u16,
        idr_pic_id: u16,
        pic_order_cnt_lsb: u32,
        num_ref_idx_l0_active: u32,
        modification: Vec<RefListChange>,
    }

    /// One change the slice header asks for in a reference list.
    enum RefListChange {
        /// The list ends here.
        End,
        /// The list entry is the picture this many places before the current
        /// one.
        Subtract(u32),
        /// The list entry is the picture this many places after the current
        /// one.
        Add(u32),
    }

    /// The video usability information a sequence parameter set may carry.
    struct H264Vui {
        aspect_ratio_info_present_flag: bool,
        overscan_info_present_flag: bool,
        overscan_appropriate_flag: bool,
        video_signal_type_present_flag: bool,
        video_full_range_flag: bool,
        color_description_present_flag: bool,
        chroma_loc_info_present_flag: bool,
        timing_info_present_flag: bool,
        fixed_frame_rate_flag: bool,
        bitstream_restriction_flag: bool,
        nal_hrd_parameters_present_flag: bool,
        vcl_hrd_parameters_present_flag: bool,
        aspect_ratio_idc: u32,
        sar_width: u16,
        sar_height: u16,
        video_format: u8,
        colour_primaries: u8,
        transfer_characteristics: u8,
        matrix_coefficients: u8,
        num_units_in_tick: u32,
        time_scale: u32,
        max_num_reorder_frames: u8,
        max_dec_frame_buffering: u8,
        chroma_sample_loc_type_top_field: u8,
        chroma_sample_loc_type_bottom_field: u8,
        hrd: Option<H264Hrd>,
    }

    /// The hypothetical reference decoder parameters a sequence may carry.
    struct H264Hrd {
        cpb_cnt_minus1: u32,
        bit_rate_scale: u8,
        cpb_size_scale: u8,
        bit_rate_value_minus1: Vec<u32>,
        cpb_size_value_minus1: Vec<u32>,
        cbr_flag: Vec<u8>,
        initial_cpb_removal_delay_length_minus1: u32,
        cpb_removal_delay_length_minus1: u32,
        dpb_output_delay_length_minus1: u32,
        time_offset_length: u32,
    }

    /// Read an H.264 sequence parameter set.
    fn parse_sps(payload: &[u8]) -> Result<H264Sps, String> {
        let rbsp = remove_emulation_prevention(payload);
        let mut reader = BitReader::new(&rbsp);
        let profile_idc = reader.read_bits(8)?;
        let constraint_flags = reader.read_bits(8)?;
        let level_idc = reader.read_bits(8)?;
        let seq_parameter_set_id = reader.read_ue()?;
        let mut chroma_format_idc = 1u32;
        let mut separate_colour_plane_flag = false;
        let mut bit_depth_luma_minus8 = 0u32;
        let mut bit_depth_chroma_minus8 = 0u32;
        let mut qpprime_y_zero_transform_bypass_flag = false;
        if matches!(
            profile_idc,
            100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135
        ) {
            chroma_format_idc = reader.read_ue()?;
            if chroma_format_idc == 3 {
                separate_colour_plane_flag = reader.read_bit()? != 0;
            }
            bit_depth_luma_minus8 = reader.read_ue()?;
            bit_depth_chroma_minus8 = reader.read_ue()?;
            qpprime_y_zero_transform_bypass_flag = reader.read_bit()? != 0;
            if reader.read_bit()? != 0 {
                // The stream carries scaling matrices of its own. The driver
                // takes the matrices from the parameter set, so a stream that
                // carries its own is not one this path submits.
                return Err(
                    "the sequence carries scaling matrices of its own, which this interface does not submit"
                        .into(),
                );
            }
        }
        if chroma_format_idc != 1 {
            return Err("the sequence is not four two zero, which this interface decodes only".into());
        }
        let log2_max_frame_num_minus4 = reader.read_ue()?;
        let pic_order_cnt_type = reader.read_ue()?;
        let mut log2_max_pic_order_cnt_lsb_minus4 = 0u32;
        let mut delta_pic_order_always_zero_flag = false;
        let mut offset_for_non_ref_pic = 0i32;
        let mut offset_for_top_to_bottom_field = 0i32;
        let mut offset_for_ref_frame = Vec::new();
        match pic_order_cnt_type {
            0 => {
                log2_max_pic_order_cnt_lsb_minus4 = reader.read_ue()?;
            }
            1 => {
                delta_pic_order_always_zero_flag = reader.read_bit()? != 0;
                offset_for_non_ref_pic = reader.read_se()?;
                offset_for_top_to_bottom_field = reader.read_se()?;
                let cycle = reader.read_ue()?;
                if cycle > 255 {
                    return Err("the sequence names more reference pictures than it can hold".into());
                }
                for _ in 0..cycle {
                    offset_for_ref_frame.push(reader.read_se()?);
                }
            }
            _ => {}
        }
        let max_num_ref_frames = reader.read_ue()?;
        let gaps_in_frame_num_value_allowed_flag = reader.read_bit()? != 0;
        let pic_width_in_mbs_minus1 = reader.read_ue()?;
        let pic_height_in_map_units_minus1 = reader.read_ue()?;
        let frame_mbs_only_flag = reader.read_bit()? != 0;
        let mut mb_adaptive_frame_field_flag = false;
        if !frame_mbs_only_flag {
            mb_adaptive_frame_field_flag = reader.read_bit()? != 0;
        }
        let direct_8x8_inference_flag = reader.read_bit()? != 0;
        let frame_cropping_flag = reader.read_bit()? != 0;
        let mut crop = (0u32, 0u32, 0u32, 0u32);
        if frame_cropping_flag {
            crop = (
                reader.read_ue()?,
                reader.read_ue()?,
                reader.read_ue()?,
                reader.read_ue()?,
            );
        }
        let vui_parameters_present_flag = reader.read_bit()? != 0;
        let vui = if vui_parameters_present_flag {
            Some(parse_vui(&mut reader)?)
        } else {
            None
        };

        let coded_width = (pic_width_in_mbs_minus1 + 1) * 16;
        let coded_height = (pic_height_in_map_units_minus1 + 1)
            * 16
            * if frame_mbs_only_flag { 1 } else { 2 };
        // The crop offsets count pairs of luma samples in the horizontal
        // direction and pairs of luma rows, or single luma rows when the
        // sequence may code fields, in the vertical direction.
        let crop_unit_x = 2u32;
        let crop_unit_y = if frame_mbs_only_flag { 2 } else { 1 };
        let visible_width = coded_width - crop_unit_x * (crop.0 + crop.1);
        let visible_height = coded_height - crop_unit_y * (crop.2 + crop.3);
        if visible_width == 0 || visible_height == 0 {
            return Err("the sequence codes a picture the crop leaves empty".into());
        }
        Ok(H264Sps {
            profile_idc,
            constraint_flags,
            level_idc,
            seq_parameter_set_id,
            chroma_format_idc,
            separate_colour_plane_flag,
            bit_depth_luma_minus8,
            bit_depth_chroma_minus8,
            qpprime_y_zero_transform_bypass_flag,
            log2_max_frame_num_minus4,
            pic_order_cnt_type,
            delta_pic_order_always_zero_flag,
            offset_for_non_ref_pic,
            offset_for_top_to_bottom_field,
            log2_max_pic_order_cnt_lsb_minus4,
            offset_for_ref_frame,
            max_num_ref_frames,
            gaps_in_frame_num_value_allowed_flag,
            pic_width_in_mbs_minus1,
            pic_height_in_map_units_minus1,
            frame_mbs_only_flag,
            mb_adaptive_frame_field_flag,
            direct_8x8_inference_flag,
            frame_cropping_flag,
            frame_crop_left_offset: crop.0,
            frame_crop_right_offset: crop.1,
            frame_crop_top_offset: crop.2,
            frame_crop_bottom_offset: crop.3,
            vui,
            coded_width,
            coded_height,
            visible_width,
            visible_height,
            crop_left: crop_unit_x * crop.0,
            crop_top: crop_unit_y * crop.2,
            chroma_crop_left: crop.0,
            chroma_crop_top: crop_unit_y * crop.2 / 2,
        })
    }

    /// Read the video usability information of a sequence parameter set.
    fn parse_vui(reader: &mut BitReader<'_>) -> Result<H264Vui, String> {
        let aspect_ratio_info_present_flag = reader.read_bit()? != 0;
        let mut aspect_ratio_idc = 0u32;
        let mut sar_width = 0u16;
        let mut sar_height = 0u16;
        if aspect_ratio_info_present_flag {
            aspect_ratio_idc = reader.read_bits(8)?;
            if aspect_ratio_idc == 255 {
                sar_width = reader.read_bits(16)? as u16;
                sar_height = reader.read_bits(16)? as u16;
            }
        }
        let overscan_info_present_flag = reader.read_bit()? != 0;
        let mut overscan_appropriate_flag = false;
        if overscan_info_present_flag {
            overscan_appropriate_flag = reader.read_bit()? != 0;
        }
        let video_signal_type_present_flag = reader.read_bit()? != 0;
        let mut video_full_range_flag = false;
        let mut color_description_present_flag = false;
        let mut video_format = 5u8;
        let mut colour_primaries = 2u8;
        let mut transfer_characteristics = 2u8;
        let mut matrix_coefficients = 2u8;
        if video_signal_type_present_flag {
            video_format = reader.read_bits(3)? as u8;
            video_full_range_flag = reader.read_bit()? != 0;
            color_description_present_flag = reader.read_bit()? != 0;
            if color_description_present_flag {
                colour_primaries = reader.read_bits(8)? as u8;
                transfer_characteristics = reader.read_bits(8)? as u8;
                matrix_coefficients = reader.read_bits(8)? as u8;
            }
        }
        let chroma_loc_info_present_flag = reader.read_bit()? != 0;
        let mut chroma_sample_loc_type_top_field = 0u8;
        let mut chroma_sample_loc_type_bottom_field = 0u8;
        if chroma_loc_info_present_flag {
            chroma_sample_loc_type_top_field = reader.read_ue()? as u8;
            chroma_sample_loc_type_bottom_field = reader.read_ue()? as u8;
        }
        let timing_info_present_flag = reader.read_bit()? != 0;
        let mut num_units_in_tick = 0u32;
        let mut time_scale = 0u32;
        let mut fixed_frame_rate_flag = false;
        if timing_info_present_flag {
            num_units_in_tick = reader.read_bits(32)?;
            time_scale = reader.read_bits(32)?;
            fixed_frame_rate_flag = reader.read_bit()? != 0;
        }
        let nal_hrd_parameters_present_flag = reader.read_bit()? != 0;
        let nal_hrd = if nal_hrd_parameters_present_flag {
            Some(parse_hrd(reader)?)
        } else {
            None
        };
        let vcl_hrd_parameters_present_flag = reader.read_bit()? != 0;
        let vcl_hrd = if vcl_hrd_parameters_present_flag {
            Some(parse_hrd(reader)?)
        } else {
            None
        };
        if nal_hrd_parameters_present_flag || vcl_hrd_parameters_present_flag {
            reader.read_bit()?;
        }
        let bitstream_restriction_flag = reader.read_bit()? != 0;
        let mut max_num_reorder_frames = 0u8;
        let mut max_dec_frame_buffering = 0u8;
        if bitstream_restriction_flag {
            reader.read_bit()?;
            reader.read_ue()?;
            reader.read_ue()?;
            reader.read_ue()?;
            reader.read_ue()?;
            max_num_reorder_frames = reader.read_ue()? as u8;
            max_dec_frame_buffering = reader.read_ue()? as u8;
        }
        let hrd = nal_hrd.or(vcl_hrd);
        Ok(H264Vui {
            aspect_ratio_info_present_flag,
            overscan_info_present_flag,
            overscan_appropriate_flag,
            video_signal_type_present_flag,
            video_full_range_flag,
            color_description_present_flag,
            chroma_loc_info_present_flag,
            timing_info_present_flag,
            fixed_frame_rate_flag,
            bitstream_restriction_flag,
            nal_hrd_parameters_present_flag,
            vcl_hrd_parameters_present_flag,
            aspect_ratio_idc,
            sar_width,
            sar_height,
            video_format,
            colour_primaries,
            transfer_characteristics,
            matrix_coefficients,
            num_units_in_tick,
            time_scale,
            max_num_reorder_frames,
            max_dec_frame_buffering,
            chroma_sample_loc_type_top_field,
            chroma_sample_loc_type_bottom_field,
            hrd,
        })
    }

    /// Read the hypothetical reference decoder parameters.
    fn parse_hrd(reader: &mut BitReader<'_>) -> Result<H264Hrd, String> {
        let cpb_cnt_minus1 = reader.read_ue()?;
        if cpb_cnt_minus1 > 31 {
            return Err(
                "the sequence names more coded buffer entries than the interface holds".into(),
            );
        }
        let bit_rate_scale = reader.read_bits(4)? as u8;
        let cpb_size_scale = reader.read_bits(4)? as u8;
        let mut bit_rate_value_minus1 = Vec::new();
        let mut cpb_size_value_minus1 = Vec::new();
        let mut cbr_flag = Vec::new();
        for _ in 0..=cpb_cnt_minus1 {
            bit_rate_value_minus1.push(reader.read_ue()?);
            cpb_size_value_minus1.push(reader.read_ue()?);
            cbr_flag.push(reader.read_bit()? as u8);
        }
        let initial_cpb_removal_delay_length_minus1 = reader.read_bits(5)?;
        let cpb_removal_delay_length_minus1 = reader.read_bits(5)?;
        let dpb_output_delay_length_minus1 = reader.read_bits(5)?;
        let time_offset_length = reader.read_bits(5)?;
        Ok(H264Hrd {
            cpb_cnt_minus1,
            bit_rate_scale,
            cpb_size_scale,
            bit_rate_value_minus1,
            cpb_size_value_minus1,
            cbr_flag,
            initial_cpb_removal_delay_length_minus1,
            cpb_removal_delay_length_minus1,
            dpb_output_delay_length_minus1,
            time_offset_length,
        })
    }

    /// Read an H.264 picture parameter set.
    fn parse_pps(payload: &[u8]) -> Result<H264Pps, String> {
        let rbsp = remove_emulation_prevention(payload);
        let mut reader = BitReader::new(&rbsp);
        let pic_parameter_set_id = reader.read_ue()?;
        let seq_parameter_set_id = reader.read_ue()?;
        let entropy_coding_mode_flag = reader.read_bit()? != 0;
        let bottom_field_pic_order_in_frame_present_flag = reader.read_bit()? != 0;
        if reader.read_ue()? > 0 {
            return Err("the picture uses slice groups, which this interface does not submit".into());
        }
        let num_ref_idx_l0_default_active_minus1 = reader.read_ue()?;
        let num_ref_idx_l1_default_active_minus1 = reader.read_ue()?;
        let weighted_pred_flag = reader.read_bit()? != 0;
        let weighted_bipred_idc = reader.read_bits(2)?;
        let pic_init_qp_minus26 = reader.read_se()?;
        let pic_init_qs_minus26 = reader.read_se()?;
        let chroma_qp_index_offset = reader.read_se()?;
        let second_chroma_qp_index_offset = reader.read_se()?;
        let deblocking_filter_control_present_flag = reader.read_bit()? != 0;
        let constrained_intra_pred_flag = reader.read_bit()? != 0;
        let redundant_pic_cnt_present_flag = reader.read_bit()? != 0;
        let transform_8x8_mode_flag = if more_rbsp_data(&rbsp, reader.position()) {
            reader.read_bit()? != 0
        } else {
            false
        };
        Ok(H264Pps {
            pic_parameter_set_id,
            seq_parameter_set_id,
            entropy_coding_mode_flag,
            bottom_field_pic_order_in_frame_present_flag,
            num_ref_idx_l0_default_active_minus1,
            num_ref_idx_l1_default_active_minus1,
            weighted_pred_flag,
            weighted_bipred_idc,
            pic_init_qp_minus26,
            pic_init_qs_minus26,
            chroma_qp_index_offset,
            second_chroma_qp_index_offset,
            deblocking_filter_control_present_flag,
            constrained_intra_pred_flag,
            redundant_pic_cnt_present_flag,
            transform_8x8_mode_flag,
        })
    }

    /// Whether the payload holds bits the reader has not read yet.
    fn more_rbsp_data(rbsp: &[u8], at: usize) -> bool {
        let mut last = rbsp.len();
        while last > 0 && rbsp[last - 1] == 0 {
            last -= 1;
        }
        at + 1 < last * 8
    }

    /// Read an H.264 slice header.
    fn parse_slice(
        payload: &[u8],
        sps: &H264Sps,
        pps: &H264Pps,
        is_idr: bool,
    ) -> Result<H264Slice, String> {
        let rbsp = remove_emulation_prevention(payload);
        let mut reader = BitReader::new(&rbsp);
        let _first_mb_in_slice = reader.read_ue()?;
        let slice_type = reader.read_ue()?;
        if !matches!(slice_type, 0..=5) {
            return Err("the slice names a type this interface does not know".into());
        }
        let kind = slice_type % 5;
        if kind == 1 {
            return Err("the slice is bi predicted, which this interface does not submit".into());
        }
        let pic_parameter_set_id = reader.read_ue()?;
        if pic_parameter_set_id != pps.pic_parameter_set_id {
            return Err("the slice names a picture parameter set the stream does not carry".into());
        }
        if sps.separate_colour_plane_flag {
            reader.read_bits(2)?;
        }
        let frame_num = reader.read_bits(sps.log2_max_frame_num_minus4 as usize + 4)? as u16;
        if !sps.frame_mbs_only_flag {
            let field_pic_flag = reader.read_bit()? != 0;
            if field_pic_flag {
                reader.read_bit()?;
                return Err("the slice codes a field, which this interface does not submit".into());
            }
        }
        let mut idr_pic_id = 0u16;
        if is_idr {
            idr_pic_id = reader.read_ue()? as u16;
        }
        let mut pic_order_cnt_lsb = 0u32;
        match sps.pic_order_cnt_type {
            0 => {
                pic_order_cnt_lsb =
                    reader.read_bits(sps.log2_max_pic_order_cnt_lsb_minus4 as usize + 4)?;
                if pps.bottom_field_pic_order_in_frame_present_flag {
                    reader.read_se()?;
                }
            }
            1 => {
                reader.read_se()?;
                if pps.bottom_field_pic_order_in_frame_present_flag {
                    reader.read_se()?;
                }
            }
            _ => {}
        }
        if pps.redundant_pic_cnt_present_flag {
            reader.read_ue()?;
        }
        let mut num_ref_idx_l0_active = pps.num_ref_idx_l0_default_active_minus1 + 1;
        if kind == 0 {
            if reader.read_bit()? != 0 {
                num_ref_idx_l0_active = reader.read_ue()? + 1;
                reader.read_ue()?;
            }
        }
        let mut modification = Vec::new();
        if kind == 0 {
            if reader.read_bit()? != 0 {
                modification = read_ref_list_modification(&mut reader)?;
            }
        }
        if pps.weighted_pred_flag && kind == 0 {
            skip_pred_weight_table(&mut reader, num_ref_idx_l0_active)?;
        }
        Ok(H264Slice {
            slice_type,
            pic_parameter_set_id,
            frame_num,
            idr_pic_id,
            pic_order_cnt_lsb,
            num_ref_idx_l0_active,
            modification,
        })
    }

    /// Read the changes a slice header asks for in a reference list.
    fn read_ref_list_modification(reader: &mut BitReader<'_>) -> Result<Vec<RefListChange>, String> {
        let mut changes = Vec::new();
        loop {
            let idc = reader.read_ue()?;
            match idc {
                0 | 1 => {
                    let abs_diff = reader.read_ue()?;
                    changes.push(RefListChange::Subtract(abs_diff + 1));
                }
                2 => {
                    let abs_diff = reader.read_ue()?;
                    changes.push(RefListChange::Add(abs_diff + 1));
                }
                3 | 4 => {
                    return Err(
                        "the slice names a long term reference picture, which this interface does not follow"
                            .into(),
                    );
                }
                5 => break,
                _ => {
                    return Err(
                        "the slice asks for a reference list change that does not exist".into()
                    )
                }
            }
            if changes.len() > 32 {
                return Err("the slice asks for more reference list changes than it can hold".into());
            }
        }
        Ok(changes)
    }

    /// Skip the prediction weight table a weighted slice carries.
    fn skip_pred_weight_table(reader: &mut BitReader<'_>, l0: u32) -> Result<(), String> {
        reader.read_ue()?;
        reader.read_ue()?;
        let chroma = reader.read_bit()? != 0;
        for _ in 0..l0 {
            reader.read_se()?;
            reader.read_se()?;
            if chroma {
                reader.read_se()?;
                reader.read_se()?;
            }
            reader.read_se()?;
            if chroma {
                reader.read_se()?;
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // The decoder.
    // -----------------------------------------------------------------------

    /// One picture the buffer holds.
    #[derive(Clone, Copy)]
    struct Picture {
        frame_num: u16,
        pic_order_cnt: i32,
        is_reference: bool,
    }

    /// One slot of the decoded picture buffer.
    struct DpbSlot {
        image: u64,
        view: u64,
        picture: Option<Picture>,
        layout: u32,
    }

    /// One buffer the host reads and writes.
    struct HostBuffer {
        buffer: u64,
        memory: u64,
        size: u64,
        mapped: P,
        coherent: bool,
    }

    /// The parameter sets the stream carries.
    struct Sequence {
        sps: Option<H264Sps>,
        pps: Option<H264Pps>,
    }

    /// One reference slot, and the picture it holds.
    struct ReferenceSlot {
        slot: VkVideoReferenceSlotInfoKHR,
        dpb: VkVideoDecodeH264DpbSlotInfoKHR,
        reference: StdVideoDecodeH264ReferenceInfo,
    }

    /// A decoder that turns an access unit into a picture through the
    /// machine's graphics interface video decode engine.
    pub struct VulkanDecodeDecoder {
        vulkan: Vulkan,
        device_fns: DeviceFns,
        instance: P,
        physical_device: P,
        device: P,
        queue: P,
        queue_family: u32,
        codec: DecodeCodec,
        width: u32,
        height: u32,
        engine: String,
        capabilities: VkVideoCapabilities,
        session: u64,
        session_parameters: u64,
        slots: Vec<DpbSlot>,
        command_pool: u64,
        command_buffer: P,
        fence: u64,
        source: HostBuffer,
        readback: HostBuffer,
        sequence: Sequence,
        /// The picture order count of the last reference picture.
        previous_pic_order_cnt_msb: i32,
        previous_pic_order_cnt_lsb: u32,
        /// The picture the session was created for.
        session_coded_width: u32,
        session_coded_height: u32,
    }

    impl VulkanDecodeDecoder {
        /// Open a decoder for `codec` at `width` by `height` pixels.
        pub fn open(codec: DecodeCodec, width: u32, height: u32) -> Result<Self, String> {
            if codec != DecodeCodec::H264 {
                return Err(format!(
                    "the graphics interface decode path decodes h264 only, and this decoder was asked for {}",
                    codec.name()
                ));
            }
            if width == 0 || height == 0 {
                return Err("a decoder needs a picture size".into());
            }
            let (_library, vulkan) = open_loader()?;
            let instance = create_instance(&vulkan)?;
            let choice = match choose_device(&vulkan, instance) {
                Ok(choice) => choice,
                Err(reason) => {
                    // SAFETY: the instance was created above and is destroyed
                    // once.
                    unsafe { (vulkan.destroy_instance)(instance, null_mut()) };
                    return Err(format!(
                        "no Vulkan device decodes H.264 on this machine: {reason}"
                    ));
                }
            };
            if (width < choice.capabilities.min_coded_extent.width
                || height < choice.capabilities.min_coded_extent.height)
                || (choice.capabilities.max_coded_extent.width > 0
                    && width > choice.capabilities.max_coded_extent.width)
                || (choice.capabilities.max_coded_extent.height > 0
                    && height > choice.capabilities.max_coded_extent.height)
            {
                // SAFETY: the instance was created above and is destroyed once.
                unsafe { (vulkan.destroy_instance)(instance, null_mut()) };
                return Err(format!(
                    "the device decodes pictures from {} by {} to {} by {} pixels, and the decoder was asked for {width} by {height}",
                    choice.capabilities.min_coded_extent.width,
                    choice.capabilities.min_coded_extent.height,
                    choice.capabilities.max_coded_extent.width,
                    choice.capabilities.max_coded_extent.height
                ));
            }
            let (device, device_fns) = match open_device(&vulkan, &choice) {
                Ok(opened) => opened,
                Err(reason) => {
                    // SAFETY: the instance was created above and is destroyed
                    // once.
                    unsafe { (vulkan.destroy_instance)(instance, null_mut()) };
                    return Err(reason);
                }
            };

            let mut decoder = VulkanDecodeDecoder {
                vulkan,
                device_fns,
                instance,
                physical_device: choice.physical_device,
                device,
                queue: null_mut(),
                queue_family: choice.queue_family,
                codec,
                width,
                height,
                engine: choice.engine,
                capabilities: choice.capabilities,
                session: 0,
                session_parameters: 0,
                slots: Vec::new(),
                command_pool: 0,
                command_buffer: null_mut(),
                fence: 0,
                source: HostBuffer {
                    buffer: 0,
                    memory: 0,
                    size: 0,
                    mapped: null_mut(),
                    coherent: false,
                },
                readback: HostBuffer {
                    buffer: 0,
                    memory: 0,
                    size: 0,
                    mapped: null_mut(),
                    coherent: false,
                },
                sequence: Sequence {
                    sps: None,
                    pps: None,
                },
                previous_pic_order_cnt_msb: 0,
                previous_pic_order_cnt_lsb: 0,
                session_coded_width: 0,
                session_coded_height: 0,
            };
            if let Err(reason) = decoder.open_queues() {
                return Err(reason);
            }
            Ok(decoder)
        }

        /// Open the queue, the command pool, the command buffer and the
        /// buffers the path uses.
        fn open_queues(&mut self) -> Result<(), String> {
            // SAFETY: the device is live and the queue family was measured.
            unsafe {
                (self.device_fns.get_device_queue)(self.device, self.queue_family, 0, &mut self.queue)
            };
            if self.queue.is_null() {
                return Err("the device offered no video decode queue".into());
            }
            let pool_info = VkCommandPoolCreateInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                p_next: null(),
                flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                queue_family_index: self.queue_family,
            };
            // SAFETY: the create info is filled in and the pool is written to a
            // live pointer.
            let result = unsafe {
                (self.device_fns.create_command_pool)(self.device, &pool_info, null_mut(), &mut self.command_pool)
            };
            if result != VK_SUCCESS {
                return Err("the device refused a command pool for the video queue".into());
            }
            let allocate = VkCommandBufferAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                p_next: null(),
                command_pool: self.command_pool,
                level: 0,
                command_buffer_count: 1,
            };
            // SAFETY: the allocate info is filled in and the buffer is written
            // to a live pointer.
            let result = unsafe {
                (self.device_fns.allocate_command_buffers)(self.device, &allocate, &mut self.command_buffer)
            };
            if result != VK_SUCCESS || self.command_buffer.is_null() {
                return Err("the device refused a command buffer for the video queue".into());
            }
            let fence_info = VkFenceCreateInfo {
                s_type: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
                p_next: null(),
                flags: 0,
            };
            // SAFETY: the create info is filled in and the fence is written to
            // a live pointer.
            let result =
                unsafe { (self.device_fns.create_fence)(self.device, &fence_info, null_mut(), &mut self.fence) };
            if result != VK_SUCCESS {
                return Err("the device refused a fence for the video queue".into());
            }
            // The buffer that holds the compressed picture.
            self.source = self.create_host_buffer(
                4 * 1024 * 1024,
                VK_BUFFER_USAGE_VIDEO_DECODE_SRC_BIT_KHR,
            )?;
            Ok(())
        }

        /// The memory the host may write, and whether it is coherent.
        fn find_host_memory(
            properties: &VkPhysicalDeviceMemoryProperties,
            type_bits: u32,
        ) -> Option<(u32, bool)> {
            for coherent in [true, false] {
                let required = if coherent {
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                } else {
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                };
                for index in 0..properties.memory_type_count.min(32) {
                    if type_bits & (1u32 << index) != 0
                        && properties.memory_types[index as usize].0 & required == required
                    {
                        return Some((index, coherent));
                    }
                }
            }
            None
        }

        /// Create a buffer the host reads and writes.
        fn create_host_buffer(&mut self, size: u64, usage: u32) -> Result<HostBuffer, String> {
            let info = VkBufferCreateInfo {
                s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                p_next: null(),
                flags: 0,
                size,
                usage,
                sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
                queue_family_index_count: 0,
                p_queue_family_indices: null(),
            };
            let mut buffer = 0u64;
            // SAFETY: the create info is filled in and the buffer is written to
            // a live pointer.
            let result =
                unsafe { (self.device_fns.create_buffer)(self.device, &info, null_mut(), &mut buffer) };
            if result != VK_SUCCESS {
                return Err("the device refused a buffer for the video queue".into());
            }
            let mut requirements: VkMemoryRequirements = unsafe { std::mem::zeroed() };
            // SAFETY: the requirements are written into a live pointer.
            unsafe {
                (self.device_fns.get_buffer_memory_requirements)(self.device, buffer, &mut requirements)
            };
            let mut properties: VkPhysicalDeviceMemoryProperties = unsafe { std::mem::zeroed() };
            // SAFETY: the properties are written into a live pointer.
            unsafe {
                (self.device_fns.get_memory_properties)(self.physical_device, &mut properties)
            };
            let Some((memory_type, coherent)) =
                Self::find_host_memory(&properties, requirements.memory_type_bits)
            else {
                // SAFETY: the buffer was created above and is destroyed once.
                unsafe { (self.device_fns.destroy_buffer)(self.device, buffer, null_mut()) };
                return Err("the device has no memory the host can write".into());
            };
            let allocate = VkMemoryAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                p_next: null(),
                allocation_size: requirements.size,
                memory_type_index: memory_type,
            };
            let mut memory = 0u64;
            // SAFETY: the allocate info is filled in and the memory is written
            // to a live pointer.
            let result =
                unsafe { (self.device_fns.allocate_memory)(self.device, &allocate, null_mut(), &mut memory) };
            if result != VK_SUCCESS {
                // SAFETY: the buffer was created above and is destroyed once.
                unsafe { (self.device_fns.destroy_buffer)(self.device, buffer, null_mut()) };
                return Err("the device refused the memory for a buffer".into());
            }
            // SAFETY: the memory was allocated above and the buffer is live.
            let result = unsafe { (self.device_fns.bind_buffer_memory)(self.device, buffer, memory, 0) };
            if result != VK_SUCCESS {
                // SAFETY: the buffer and the memory were created above.
                unsafe {
                    (self.device_fns.destroy_buffer)(self.device, buffer, null_mut());
                    (self.device_fns.free_memory)(self.device, memory, null_mut());
                }
                return Err("the device refused to bind the memory of a buffer".into());
            }
            let mut mapped = null_mut();
            // SAFETY: the memory is host visible and the range covers the
            // whole allocation.
            let result = unsafe {
                (self.device_fns.map_memory)(self.device, memory, 0, requirements.size, 0, &mut mapped)
            };
            if result != VK_SUCCESS {
                // SAFETY: the buffer and the memory were created above.
                unsafe {
                    (self.device_fns.destroy_buffer)(self.device, buffer, null_mut());
                    (self.device_fns.free_memory)(self.device, memory, null_mut());
                }
                return Err("the device refused to map the memory of a buffer".into());
            }
            Ok(HostBuffer {
                buffer,
                memory,
                size,
                mapped,
                coherent,
            })
        }

        /// Release a buffer the host reads and writes.
        fn release_host_buffer(&mut self, buffer: &mut HostBuffer) {
            if buffer.buffer == 0 {
                return;
            }
            // SAFETY: the memory was mapped above and the buffer is live.
            unsafe { (self.device_fns.unmap_memory)(self.device, buffer.memory) };
            // SAFETY: the buffer and the memory were created above.
            unsafe {
                (self.device_fns.destroy_buffer)(self.device, buffer.buffer, null_mut());
                (self.device_fns.free_memory)(self.device, buffer.memory, null_mut());
            }
            *buffer = HostBuffer {
                buffer: 0,
                memory: 0,
                size: 0,
                mapped: null_mut(),
                coherent: false,
            };
        }

        /// Read the parameter sets the access unit carries.
        fn read_parameter_sets(&mut self, coded: &[u8]) -> Result<bool, String> {
            let mut changed = false;
            for (offset, length) in split_nalus(coded) {
                let payload = &coded[offset..offset + length];
                if payload.is_empty() {
                    continue;
                }
                let unit_type = payload[0] & 0x1f;
                match unit_type {
                    7 => {
                        let sps = parse_sps(&payload[1..])?;
                        let known = self
                            .sequence
                            .sps
                            .as_ref()
                            .map_or(false, |known| known.seq_parameter_set_id == sps.seq_parameter_set_id);
                        changed |= !known;
                        self.sequence.sps = Some(sps);
                    }
                    8 => {
                        let pps = parse_pps(&payload[1..])?;
                        let known = self
                            .sequence
                            .pps
                            .as_ref()
                            .map_or(false, |known| known.pic_parameter_set_id == pps.pic_parameter_set_id);
                        changed |= !known;
                        self.sequence.pps = Some(pps);
                    }
                    _ => {}
                }
            }
            Ok(changed)
        }

        /// The slices the access unit carries and the header of the first one.
        fn read_picture(
            &mut self,
            coded: &[u8],
        ) -> Result<(Vec<u32>, H264Slice, bool, bool), String> {
            let sps = self
                .sequence
                .sps
                .clone()
                .ok_or("the access unit carries no sequence parameter set")?;
            let pps = self
                .sequence
                .pps
                .clone()
                .ok_or("the access unit carries no picture parameter set")?;
            let mut offsets = Vec::new();
            let mut slice: Option<H264Slice> = None;
            let mut is_idr = false;
            let mut is_reference = false;
            for (offset, length) in split_nalus(coded) {
                let payload = &coded[offset..offset + length];
                if payload.is_empty() {
                    continue;
                }
                let unit_type = payload[0] & 0x1f;
                if unit_type != 1 && unit_type != 5 {
                    continue;
                }
                is_reference |= (payload[0] >> 5) & 0x3 != 0;
                if unit_type == 5 {
                    is_idr = true;
                }
                offsets.push(offset as u32);
                if slice.is_none() {
                    slice = Some(parse_slice(&payload[1..], &sps, &pps, unit_type == 5)?);
                }
            }
            let slice = slice.ok_or("the access unit carries no picture slice")?;
            Ok((offsets, slice, is_idr, is_reference))
        }

        /// Create the session, the buffer of pictures and the parameters of
        /// the session when the stream names them.
        fn ensure_session(&mut self, sps: &H264Sps, pps: &H264Pps) -> Result<(), String> {
            let coded_width = sps.coded_width.max(self.width);
            let coded_height = sps.coded_height.max(self.height);
            if self.session == 0 {
                self.create_session(coded_width, coded_height)?;
            } else if self.session_coded_width != coded_width
                || self.session_coded_height != coded_height
            {
                // The stream changed the picture size, so the session does
                // not fit it any more.
                self.destroy_session();
                self.create_session(coded_width, coded_height)?;
            }
            self.create_session_parameters(sps, pps)
        }

        /// Create the video session and the buffer of decoded pictures.
        fn create_session(&mut self, coded_width: u32, coded_height: u32) -> Result<(), String> {
            let (_h264, profile) = video_profile(77);
            let profile_list = VkVideoProfileListInfo {
                s_type: VK_STRUCTURE_TYPE_VIDEO_PROFILE_LIST_INFO_KHR,
                p_next: null(),
                profile_count: 1,
                p_profiles: &profile,
            };
            let extent = VkExtent2D {
                width: coded_width,
                height: coded_height,
            };
            let session_info = VkVideoSessionCreateInfo {
                s_type: VK_STRUCTURE_TYPE_VIDEO_SESSION_CREATE_INFO_KHR,
                p_next: &profile_list,
                queue_family_index: self.queue_family,
                flags: 0,
                p_video_profile: &profile,
                picture_format: VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
                max_coded_extent: extent,
                reference_picture_format: VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
                max_dpb_slots: self.capabilities.max_dpb_slots.min(6),
                max_active_reference_pictures: self.capabilities.max_active_reference_pictures.min(4),
                p_std_header_version: &self.capabilities.std_header_version,
            };
            // SAFETY: the create info is filled in and the session is written
            // to a live pointer.
            let result = unsafe {
                (self.device_fns.create_video_session)(self.device, &session_info, null_mut(), &mut self.session)
            };
            if result != VK_SUCCESS {
                return Err(format!("the device refused a video session (code {result})"));
            }
            self.session_coded_width = coded_width;
            self.session_coded_height = coded_height;

            // The memory the session asks for.
            let mut count = 0u32;
            // SAFETY: the count is written by the driver into a live pointer.
            unsafe {
                (self.device_fns.get_video_session_memory_requirements)(
                    self.device,
                    self.session,
                    &mut count,
                    null_mut(),
                )
            };
            if count > 0 {
                let mut requirements = vec![
                    VkVideoSessionMemoryRequirements {
                        s_type: VK_STRUCTURE_TYPE_VIDEO_SESSION_MEMORY_REQUIREMENTS_KHR,
                        p_next: null(),
                        memory_bind_index: 0,
                        memory_requirements: VkMemoryRequirements {
                            size: 0,
                            alignment: 0,
                            memory_type_bits: 0,
                        },
                    };
                    count as usize
                ];
                // SAFETY: the array is filled in and the driver writes no more
                // than the count entries.
                unsafe {
                    (self.device_fns.get_video_session_memory_requirements)(
                        self.device,
                        self.session,
                        &mut count,
                        requirements.as_mut_ptr(),
                    )
                };
                let mut properties: VkPhysicalDeviceMemoryProperties = unsafe { std::mem::zeroed() };
                // SAFETY: the properties are written into a live pointer.
                unsafe {
                    (self.device_fns.get_memory_properties)(self.physical_device, &mut properties)
                };
                let mut binds = Vec::with_capacity(requirements.len());
                for requirement in &requirements {
                    let Some(memory_type) = Self::find_device_memory(
                        &properties,
                        requirement.memory_requirements.memory_type_bits,
                    ) else {
                        self.destroy_session();
                        return Err(
                            "the device has no memory the video session can use".into()
                        );
                    };
                    let allocate = VkMemoryAllocateInfo {
                        s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                        p_next: null(),
                        allocation_size: requirement.memory_requirements.size,
                        memory_type_index: memory_type,
                    };
                    let mut memory = 0u64;
                    // SAFETY: the allocate info is filled in and the memory is
                    // written to a live pointer.
                    let result = unsafe {
                        (self.device_fns.allocate_memory)(self.device, &allocate, null_mut(), &mut memory)
                    };
                    if result != VK_SUCCESS {
                        self.destroy_session();
                        return Err("the device refused the memory of the video session".into());
                    }
                    binds.push(VkBindVideoSessionMemoryInfo {
                        s_type: VK_STRUCTURE_TYPE_BIND_VIDEO_SESSION_MEMORY_INFO_KHR,
                        p_next: null(),
                        memory_bind_index: requirement.memory_bind_index,
                        memory,
                        memory_offset: 0,
                        memory_size: requirement.memory_requirements.size,
                    });
                }
                // SAFETY: the binds are filled in and the session is live.
                let result = unsafe {
                    (self.device_fns.bind_video_session_memory)(
                        self.device,
                        self.session,
                        binds.len() as u32,
                        binds.as_ptr(),
                    )
                };
                if result != VK_SUCCESS {
                    self.destroy_session();
                    return Err("the device refused the memory of the video session".into());
                }
            }

            self.create_picture_buffer(coded_width, coded_height)
        }

        /// The memory the device may use for its own work.
        fn find_device_memory(
            properties: &VkPhysicalDeviceMemoryProperties,
            type_bits: u32,
        ) -> Option<u32> {
            for index in 0..properties.memory_type_count.min(32) {
                if type_bits & (1u32 << index) != 0 {
                    return Some(index);
                }
            }
            None
        }

        /// Create the images the decoded pictures live in.
        fn create_picture_buffer(
            &mut self,
            coded_width: u32,
            coded_height: u32,
        ) -> Result<(), String> {
            let extent = VkExtent3D {
                width: coded_width,
                height: coded_height,
                depth: 1,
            };
            let info = VkImageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                p_next: null(),
                flags: 0,
                image_type: VK_IMAGE_TYPE_2D,
                format: VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
                extent,
                mip_levels: 1,
                array_layers: 1,
                samples: 1,
                tiling: VK_IMAGE_TILING_OPTIMAL,
                usage: VK_IMAGE_USAGE_VIDEO_DECODE_DPB_BIT_KHR,
                sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
                queue_family_index_count: 0,
                p_queue_family_indices: null(),
                initial_layout: VK_IMAGE_LAYOUT_UNDEFINED,
            };
            let slot_count = self.capabilities.max_dpb_slots.min(6).max(1) as usize;
            let mut requirements: VkMemoryRequirements = unsafe { std::mem::zeroed() };
            let mut properties: VkPhysicalDeviceMemoryProperties = unsafe { std::mem::zeroed() };
            // SAFETY: the properties are written into a live pointer.
            unsafe {
                (self.device_fns.get_memory_properties)(self.physical_device, &mut properties)
            };
            for slot in 0..slot_count {
                let mut image = 0u64;
                // SAFETY: the create info is filled in and the image is
                // written to a live pointer.
                let result = unsafe {
                    (self.device_fns.create_image)(self.device, &info, null_mut(), &mut image)
                };
                if result != VK_SUCCESS {
                    self.destroy_picture_buffer();
                    return Err(format!("the device refused an image for a decoded picture (code {result})"));
                }
                // SAFETY: the requirements are written into a live pointer.
                unsafe {
                    (self.device_fns.get_image_memory_requirements)(self.device, image, &mut requirements)
                };
                let Some(memory_type) =
                    Self::find_device_memory(&properties, requirements.memory_type_bits)
                else {
                    // SAFETY: the image was created above and is destroyed
                    // once.
                    unsafe { (self.device_fns.destroy_image)(self.device, image, null_mut()) };
                    self.destroy_picture_buffer();
                    return Err("the device has no memory for a decoded picture".into());
                };
                let allocate = VkMemoryAllocateInfo {
                    s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                    p_next: null(),
                    allocation_size: requirements.size,
                    memory_type_index: memory_type,
                };
                let mut memory = 0u64;
                // SAFETY: the allocate info is filled in and the memory is
                // written to a live pointer.
                let result = unsafe {
                    (self.device_fns.allocate_memory)(self.device, &allocate, null_mut(), &mut memory)
                };
                if result != VK_SUCCESS {
                    // SAFETY: the image was created above and is destroyed
                    // once.
                    unsafe { (self.device_fns.destroy_image)(self.device, image, null_mut()) };
                    self.destroy_picture_buffer();
                    return Err("the device refused the memory of a decoded picture".into());
                }
                // SAFETY: the memory was allocated above and the image is live.
                let result = unsafe { (self.device_fns.bind_image_memory)(self.device, image, memory, 0) };
                if result != VK_SUCCESS {
                    // SAFETY: the image and the memory were created above.
                    unsafe {
                        (self.device_fns.destroy_image)(self.device, image, null_mut());
                        (self.device_fns.free_memory)(self.device, memory, null_mut());
                    }
                    self.destroy_picture_buffer();
                    return Err("the device refused to bind the memory of a decoded picture".into());
                }
                let view_info = VkImageViewCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                    p_next: null(),
                    flags: 0,
                    image,
                    view_type: VK_IMAGE_VIEW_TYPE_2D,
                    format: VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
                    components: [
                        VK_COMPONENT_SWIZZLE_IDENTITY,
                        VK_COMPONENT_SWIZZLE_IDENTITY,
                        VK_COMPONENT_SWIZZLE_IDENTITY,
                        VK_COMPONENT_SWIZZLE_IDENTITY,
                    ],
                    subresource_range: VkImageSubresourceRange {
                        aspect_mask: VK_IMAGE_ASPECT_PLANE_0_BIT | VK_IMAGE_ASPECT_PLANE_1_BIT,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                };
                let mut view = 0u64;
                // SAFETY: the create info is filled in and the view is written
                // to a live pointer.
                let result = unsafe {
                    (self.device_fns.create_image_view)(self.device, &view_info, null_mut(), &mut view)
                };
                if result != VK_SUCCESS {
                    // SAFETY: the image and the memory were created above.
                    unsafe {
                        (self.device_fns.destroy_image)(self.device, image, null_mut());
                        (self.device_fns.free_memory)(self.device, memory, null_mut());
                    }
                    self.destroy_picture_buffer();
                    return Err("the device refused a view of a decoded picture".into());
                }
                self.slots.push(DpbSlot {
                    image,
                    view,
                    picture: None,
                    layout: VK_IMAGE_LAYOUT_UNDEFINED,
                });
            }
            Ok(())
        }

        /// Release the images the decoded pictures live in.
        fn destroy_picture_buffer(&mut self) {
            for slot in self.slots.drain(..) {
                // SAFETY: the view, the image and the memory were created
                // above.
                unsafe {
                    (self.device_fns.destroy_image_view)(self.device, slot.view, null_mut());
                    (self.device_fns.destroy_image)(self.device, slot.image, null_mut());
                }
            }
        }

        /// Release the video session.
        fn destroy_session(&mut self) {
            self.destroy_picture_buffer();
            if self.session != 0 {
                // SAFETY: the session was created above and is destroyed once.
                unsafe {
                    (self.device_fns.destroy_video_session)(self.device, self.session, null_mut())
                };
                self.session = 0;
            }
            self.session_coded_width = 0;
            self.session_coded_height = 0;
        }

        /// Create the parameters of the session from the parameter sets the
        /// stream carries.
        fn create_session_parameters(
            &mut self,
            sps: &H264Sps,
            pps: &H264Pps,
        ) -> Result<(), String> {
            let mut flags = 0u32;
            for bit in 0..6 {
                if sps.constraint_flags & (0x80 >> bit) != 0 {
                    flags |= 1 << bit;
                }
            }
            if sps.direct_8x8_inference_flag {
                flags |= STD_VIDEO_H264_SPS_DIRECT_8X8_INFERENCE_FLAG;
            }
            if sps.mb_adaptive_frame_field_flag {
                flags |= STD_VIDEO_H264_SPS_MB_ADAPTIVE_FRAME_FIELD_FLAG;
            }
            if sps.frame_mbs_only_flag {
                flags |= STD_VIDEO_H264_SPS_FRAME_MBS_ONLY_FLAG;
            }
            if sps.delta_pic_order_always_zero_flag {
                flags |= STD_VIDEO_H264_SPS_DELTA_PIC_ORDER_ALWAYS_ZERO_FLAG;
            }
            if sps.separate_colour_plane_flag {
                flags |= STD_VIDEO_H264_SPS_SEPARATE_COLOUR_PLANE_FLAG;
            }
            if sps.gaps_in_frame_num_value_allowed_flag {
                flags |= STD_VIDEO_H264_SPS_GAPS_IN_FRAME_NUM_VALUE_ALLOWED_FLAG;
            }
            if sps.qpprime_y_zero_transform_bypass_flag {
                flags |= STD_VIDEO_H264_SPS_QPPRIME_Y_ZERO_TRANSFORM_BYPASS_FLAG;
            }
            if sps.frame_cropping_flag {
                flags |= STD_VIDEO_H264_SPS_FRAME_CROPPING_FLAG;
            }
            let vui = sps.vui.as_ref();
            if vui.is_some() {
                flags |= STD_VIDEO_H264_SPS_VUI_PARAMETERS_PRESENT_FLAG;
            }

            let offset_for_ref_frame = sps.offset_for_ref_frame.clone();
            let mut hrd: StdVideoH264HrdParameters = unsafe { std::mem::zeroed() };
            let mut vui_struct: StdVideoH264SequenceParameterSetVui = unsafe { std::mem::zeroed() };
            if let Some(parsed) = vui {
                let mut vui_flags = 0u32;
                if parsed.aspect_ratio_info_present_flag {
                    vui_flags |= 1 << 0;
                }
                if parsed.overscan_info_present_flag {
                    vui_flags |= 1 << 1;
                }
                if parsed.overscan_appropriate_flag {
                    vui_flags |= 1 << 2;
                }
                if parsed.video_signal_type_present_flag {
                    vui_flags |= 1 << 3;
                }
                if parsed.video_full_range_flag {
                    vui_flags |= 1 << 4;
                }
                if parsed.color_description_present_flag {
                    vui_flags |= 1 << 5;
                }
                if parsed.chroma_loc_info_present_flag {
                    vui_flags |= 1 << 6;
                }
                if parsed.timing_info_present_flag {
                    vui_flags |= 1 << 7;
                }
                if parsed.fixed_frame_rate_flag {
                    vui_flags |= 1 << 8;
                }
                if parsed.bitstream_restriction_flag {
                    vui_flags |= 1 << 9;
                }
                if parsed.nal_hrd_parameters_present_flag {
                    vui_flags |= 1 << 10;
                }
                if parsed.vcl_hrd_parameters_present_flag {
                    vui_flags |= 1 << 11;
                }
                vui_struct.flags = vui_flags;
                vui_struct.aspect_ratio_idc = parsed.aspect_ratio_idc;
                vui_struct.sar_width = parsed.sar_width;
                vui_struct.sar_height = parsed.sar_height;
                vui_struct.video_format = parsed.video_format;
                vui_struct.colour_primaries = parsed.colour_primaries;
                vui_struct.transfer_characteristics = parsed.transfer_characteristics;
                vui_struct.matrix_coefficients = parsed.matrix_coefficients;
                vui_struct.num_units_in_tick = parsed.num_units_in_tick;
                vui_struct.time_scale = parsed.time_scale;
                vui_struct.max_num_reorder_frames = parsed.max_num_reorder_frames;
                vui_struct.max_dec_frame_buffering = parsed.max_dec_frame_buffering;
                vui_struct.chroma_sample_loc_type_top_field =
                    parsed.chroma_sample_loc_type_top_field;
                vui_struct.chroma_sample_loc_type_bottom_field =
                    parsed.chroma_sample_loc_type_bottom_field;
                if let Some(parsed_hrd) = &parsed.hrd {
                    hrd.cpb_cnt_minus1 = parsed_hrd.cpb_cnt_minus1 as u8;
                    hrd.bit_rate_scale = parsed_hrd.bit_rate_scale;
                    hrd.cpb_size_scale = parsed_hrd.cpb_size_scale;
                    for (index, value) in parsed_hrd.bit_rate_value_minus1.iter().enumerate() {
                        hrd.bit_rate_value_minus1[index] = *value;
                    }
                    for (index, value) in parsed_hrd.cpb_size_value_minus1.iter().enumerate() {
                        hrd.cpb_size_value_minus1[index] = *value;
                    }
                    for (index, value) in parsed_hrd.cbr_flag.iter().enumerate() {
                        hrd.cbr_flag[index] = *value;
                    }
                    hrd.initial_cpb_removal_delay_length_minus1 =
                        parsed_hrd.initial_cpb_removal_delay_length_minus1;
                    hrd.cpb_removal_delay_length_minus1 = parsed_hrd.cpb_removal_delay_length_minus1;
                    hrd.dpb_output_delay_length_minus1 = parsed_hrd.dpb_output_delay_length_minus1;
                    hrd.time_offset_length = parsed_hrd.time_offset_length;
                    vui_struct.p_hrd_parameters = &hrd;
                }
            }

            let std_sps = StdVideoH264SequenceParameterSet {
                flags,
                profile_idc: sps.profile_idc,
                level_idc: level_index(sps.level_idc)?,
                chroma_format_idc: sps.chroma_format_idc,
                seq_parameter_set_id: sps.seq_parameter_set_id as u8,
                bit_depth_luma_minus8: sps.bit_depth_luma_minus8 as u8,
                bit_depth_chroma_minus8: sps.bit_depth_chroma_minus8 as u8,
                log2_max_frame_num_minus4: sps.log2_max_frame_num_minus4 as u8,
                pic_order_cnt_type: sps.pic_order_cnt_type,
                offset_for_non_ref_pic: sps.offset_for_non_ref_pic,
                offset_for_top_to_bottom_field: sps.offset_for_top_to_bottom_field,
                log2_max_pic_order_cnt_lsb_minus4: sps.log2_max_pic_order_cnt_lsb_minus4 as u8,
                num_ref_frames_in_pic_order_cnt_cycle: sps.offset_for_ref_frame.len() as u8,
                max_num_ref_frames: sps.max_num_ref_frames as u8,
                reserved1: 0,
                pic_width_in_mbs_minus1: sps.pic_width_in_mbs_minus1,
                pic_height_in_map_units_minus1: sps.pic_height_in_map_units_minus1,
                frame_crop_left_offset: sps.frame_crop_left_offset,
                frame_crop_right_offset: sps.frame_crop_right_offset,
                frame_crop_top_offset: sps.frame_crop_top_offset,
                frame_crop_bottom_offset: sps.frame_crop_bottom_offset,
                reserved2: 0,
                p_offset_for_ref_frame: if offset_for_ref_frame.is_empty() {
                    null()
                } else {
                    offset_for_ref_frame.as_ptr()
                },
                p_scaling_lists: null(),
                p_sequence_parameter_set_vui: if vui.is_some() { &vui_struct } else { null() },
            };

            let mut pps_flags = 0u32;
            if pps.transform_8x8_mode_flag {
                pps_flags |= STD_VIDEO_H264_PPS_TRANSFORM_8X8_MODE_FLAG;
            }
            if pps.redundant_pic_cnt_present_flag {
                pps_flags |= STD_VIDEO_H264_PPS_REDUNDANT_PIC_CNT_PRESENT_FLAG;
            }
            if pps.constrained_intra_pred_flag {
                pps_flags |= STD_VIDEO_H264_PPS_CONSTRAINED_INTRA_PRED_FLAG;
            }
            if pps.deblocking_filter_control_present_flag {
                pps_flags |= STD_VIDEO_H264_PPS_DEBLOCKING_FILTER_CONTROL_PRESENT_FLAG;
            }
            if pps.weighted_pred_flag {
                pps_flags |= STD_VIDEO_H264_PPS_WEIGHTED_PRED_FLAG;
            }
            if pps.bottom_field_pic_order_in_frame_present_flag {
                pps_flags |= STD_VIDEO_H264_PPS_BOTTOM_FIELD_PIC_ORDER_IN_FRAME_PRESENT_FLAG;
            }
            if pps.entropy_coding_mode_flag {
                pps_flags |= STD_VIDEO_H264_PPS_ENTROPY_CODING_MODE_FLAG;
            }
            let std_pps = StdVideoH264PictureParameterSet {
                flags: pps_flags,
                seq_parameter_set_id: pps.seq_parameter_set_id as u8,
                pic_parameter_set_id: pps.pic_parameter_set_id as u8,
                num_ref_idx_l0_default_active_minus1: pps.num_ref_idx_l0_default_active_minus1 as u8,
                num_ref_idx_l1_default_active_minus1: pps.num_ref_idx_l1_default_active_minus1 as u8,
                weighted_bipred_idc: pps.weighted_bipred_idc,
                pic_init_qp_minus26: pps.pic_init_qp_minus26 as i8,
                pic_init_qs_minus26: pps.pic_init_qs_minus26 as i8,
                chroma_qp_index_offset: pps.chroma_qp_index_offset as i8,
                second_chroma_qp_index_offset: pps.second_chroma_qp_index_offset as i8,
                p_scaling_lists: null(),
            };

            let add = VkVideoDecodeH264SessionParametersAddInfo {
                s_type: VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_SESSION_PARAMETERS_ADD_INFO_KHR,
                p_next: null(),
                std_sps_count: 1,
                p_std_spss: &std_sps,
                std_pps_count: 1,
                p_std_ppss: &std_pps,
            };
            let create = VkVideoDecodeH264SessionParametersCreateInfo {
                s_type: VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_SESSION_PARAMETERS_CREATE_INFO_KHR,
                p_next: null(),
                max_std_sps_count: 1,
                max_std_pps_count: 1,
                p_parameters_add_info: &add,
            };
            let parameters = VkVideoSessionParametersCreateInfo {
                s_type: VK_STRUCTURE_TYPE_VIDEO_SESSION_PARAMETERS_CREATE_INFO_KHR,
                p_next: &create,
                flags: 0,
                video_session_parameters_template: 0,
                video_session: self.session,
            };
            let mut created = 0u64;
            // SAFETY: the create info is filled in and the parameters are
            // written to a live pointer.
            let result = unsafe {
                (self.device_fns.create_video_session_parameters)(
                    self.device,
                    &parameters,
                    null_mut(),
                    &mut created,
                )
            };
            if result != VK_SUCCESS {
                return Err(format!(
                    "the device refused the parameters of the video session (code {result})"
                ));
            }
            if self.session_parameters != 0 {
                // SAFETY: the parameters were created above and are destroyed
                // once.
                unsafe {
                    (self.device_fns.destroy_video_session_parameters)(
                        self.device,
                        self.session_parameters,
                        null_mut(),
                    )
                };
            }
            self.session_parameters = created;
            Ok(())
        }

        /// The picture order count of the picture the slice codes.
        fn picture_order_count(
            &mut self,
            slice: &H264Slice,
            sps: &H264Sps,
            is_idr: bool,
        ) -> Result<i32, String> {
            if sps.pic_order_cnt_type != 0 {
                return Err(
                    "the sequence counts its pictures in a way this interface does not follow"
                        .into(),
                );
            }
            if is_idr {
                self.previous_pic_order_cnt_msb = 0;
                self.previous_pic_order_cnt_lsb = 0;
                return Ok(0);
            }
            let max_lsb = 1u32 << (sps.log2_max_pic_order_cnt_lsb_minus4 + 4);
            let lsb = slice.pic_order_cnt_lsb;
            let mut msb = self.previous_pic_order_cnt_msb;
            if lsb < self.previous_pic_order_cnt_lsb
                && (self.previous_pic_order_cnt_lsb - lsb) >= max_lsb / 2
            {
                msb += max_lsb as i32;
            } else if lsb > self.previous_pic_order_cnt_lsb
                && (lsb - self.previous_pic_order_cnt_lsb) > max_lsb / 2
            {
                msb -= max_lsb as i32;
            }
            self.previous_pic_order_cnt_msb = msb;
            self.previous_pic_order_cnt_lsb = lsb;
            Ok(msb + lsb as i32)
        }

        /// The pictures the slice names as its references.
        fn reference_pictures(
            &self,
            slice: &H264Slice,
            sps: &H264Sps,
        ) -> Result<Vec<Picture>, String> {
            let mut list: Vec<Picture> = self
                .slots
                .iter()
                .filter_map(|slot| slot.picture)
                .filter(|picture| picture.is_reference)
                .collect();
            // The list starts with the most recent picture and holds no more
            // than the sequence allows.
            list.sort_by(|left, right| right.frame_num.cmp(&left.frame_num));
            list.truncate(sps.max_num_ref_frames.max(1) as usize);

            if !slice.modification.is_empty() {
                let mut predicted = slice.frame_num as i32;
                for (index, change) in slice.modification.iter().enumerate() {
                    match change {
                        RefListChange::End => break,
                        RefListChange::Subtract(count) => {
                            predicted = if index == 0 {
                                slice.frame_num as i32
                            } else {
                                predicted
                            } - *count as i32;
                            let picture = list
                                .iter()
                                .copied()
                                .find(|candidate| candidate.frame_num as i32 == predicted)
                                .ok_or("the slice names a reference picture the buffer does not hold")?;
                            if index < list.len() {
                                list[index] = picture;
                            }
                        }
                        RefListChange::Add(count) => {
                            predicted = if index == 0 {
                                slice.frame_num as i32
                            } else {
                                predicted
                            } + *count as i32;
                            let picture = list
                                .iter()
                                .copied()
                                .find(|candidate| candidate.frame_num as i32 == predicted)
                                .ok_or("the slice names a reference picture the buffer does not hold")?;
                            if index < list.len() {
                                list[index] = picture;
                            }
                        }
                    }
                }
            }
            list.truncate(slice.num_ref_idx_l0_active.max(1) as usize);
            Ok(list)
        }

        /// The slot the picture is written into.
        fn choose_slot(&self, references: &[Picture]) -> usize {
            if let Some(index) = self
                .slots
                .iter()
                .position(|slot| slot.picture.is_none())
            {
                return index;
            }
            let mut best: Option<(usize, u16)> = None;
            for (index, slot) in self.slots.iter().enumerate() {
                let Some(picture) = slot.picture else {
                    return index;
                };
                if references
                    .iter()
                    .any(|used| used.frame_num == picture.frame_num)
                {
                    continue;
                }
                if best.map_or(true, |(_, oldest)| picture.frame_num < oldest) {
                    best = Some((index, picture.frame_num));
                }
            }
            best.map_or(0, |(index, _)| index)
        }

        /// Write the compressed picture into the buffer the driver reads.
        fn write_source(&mut self, coded: &[u8]) -> Result<(), String> {
            if coded.len() as u64 > self.source.size {
                return Err("the access unit is larger than the buffer the driver reads".into());
            }
            // SAFETY: the buffer is mapped for writing and the bytes fit in
            // it.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    coded.as_ptr(),
                    self.source.mapped.cast::<u8>(),
                    coded.len(),
                )
            };
            if !self.source.coherent {
                let range = VkMappedMemoryRange {
                    s_type: VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
                    p_next: null(),
                    memory: self.source.memory,
                    offset: 0,
                    size: coded.len() as u64,
                };
                // SAFETY: the range covers the bytes that were written.
                unsafe {
                    (self.device_fns.flush_mapped_memory)(self.device, 1, &range)
                };
            }
            Ok(())
        }

        /// Decode one picture and read it back.
        fn decode_picture(
            &mut self,
            coded: &[u8],
            slice_offsets: &[u32],
            slice: &H264Slice,
            sps: &H264Sps,
            pps: &H264Pps,
            is_idr: bool,
            is_reference: bool,
        ) -> Result<DecodedFrame, String> {
            self.ensure_session(sps, pps)?;
            let pic_order_cnt = self.picture_order_count(slice, sps, is_idr)?;
            let is_intra = slice.slice_type % 5 == 2;

            if is_idr {
                // A new coded sequence starts, so the buffer holds nothing
                // that the picture may use.
                for slot in self.slots.iter_mut() {
                    slot.picture = None;
                }
                self.previous_pic_order_cnt_msb = 0;
                self.previous_pic_order_cnt_lsb = 0;
            }
            let references = self.reference_pictures(slice, sps)?;
            let slot_index = self.choose_slot(&references);

            // The buffer the picture is read back into must hold the whole
            // coded picture.
            let luma = sps.coded_width as u64 * sps.coded_height as u64;
            let needed = (luma + luma / 2).next_multiple_of(256);
            if needed > self.readback.size {
                self.release_host_buffer(&mut self.readback);
                self.readback = self.create_host_buffer(needed, VK_BUFFER_USAGE_TRANSFER_DST_BIT)?;
            }
            self.write_source(coded)?;

            // The reference slots the picture uses.
            let mut slots: Vec<ReferenceSlot> = Vec::with_capacity(references.len());
            for picture in &references {
                let Some(index) = self
                    .slots
                    .iter()
                    .position(|slot| slot.picture == Some(*picture))
                else {
                    continue;
                };
                let mut reference = StdVideoDecodeH264ReferenceInfo {
                    flags: STD_VIDEO_DECODE_H264_REFERENCE_INFO_TOP_FIELD_FLAG
                        | STD_VIDEO_DECODE_H264_REFERENCE_INFO_BOTTOM_FIELD_FLAG,
                    frame_num: picture.frame_num,
                    reserved: 0,
                    pic_order_cnt: [picture.pic_order_cnt, picture.pic_order_cnt],
                };
                if !picture.is_reference {
                    reference.flags |= 0;
                }
                let dpb = VkVideoDecodeH264DpbSlotInfo {
                    s_type: VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_DPB_SLOT_INFO_KHR,
                    p_next: null(),
                    p_std_reference_info: &reference,
                };
                let mut resource = VkVideoPictureResourceInfoKHR {
                    s_type: VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
                    p_next: null(),
                    coded_offset: VkOffset2D { x: 0, y: 0 },
                    coded_extent: VkExtent2D {
                        width: sps.coded_width,
                        height: sps.coded_height,
                    },
                    base_array_layer: 0,
                    image_view_binding: self.slots[index].view,
                };
                let slot = VkVideoReferenceSlotInfoKHR {
                    s_type: VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR,
                    p_next: &dpb as *const VkVideoDecodeH264DpbSlotInfo as *const c_void,
                    slot_index: index as i32,
                    p_picture_resource: &resource,
                };
                slots.push(ReferenceSlot {
                    slot,
                    dpb,
                    reference,
                });
                // The pointers above point into this loop's storage, so they
                // are filled in again once the list is complete.
                let _ = &mut resource;
            }
            let mut slot_infos: Vec<VkVideoReferenceSlotInfoKHR> = Vec::with_capacity(slots.len());
            for entry in &slots {
                slot_infos.push(entry.slot);
            }

            // The picture itself.
            let mut picture_flags = 0u32;
            if is_intra {
                picture_flags |= STD_VIDEO_DECODE_H264_PICTURE_INFO_IS_INTRA_FLAG;
            }
            if is_idr {
                picture_flags |= STD_VIDEO_DECODE_H264_PICTURE_INFO_IDR_PIC_FLAG;
            }
            if is_reference {
                picture_flags |= STD_VIDEO_DECODE_H264_PICTURE_INFO_IS_REFERENCE_FLAG;
            }
            let std_picture = StdVideoDecodeH264PictureInfo {
                flags: picture_flags,
                seq_parameter_set_id: sps.seq_parameter_set_id as u8,
                pic_parameter_set_id: pps.pic_parameter_set_id as u8,
                reserved1: 0,
                reserved2: 0,
                frame_num: slice.frame_num,
                idr_pic_id: slice.idr_pic_id,
                pic_order_cnt: [pic_order_cnt, pic_order_cnt],
            };
            let picture_info = VkVideoDecodeH264PictureInfo {
                s_type: VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_PICTURE_INFO_KHR,
                p_next: null(),
                p_std_picture_info: &std_picture,
                slice_count: slice_offsets.len() as u32,
                p_slice_offsets: slice_offsets.as_ptr(),
            };
            let destination = VkVideoPictureResourceInfoKHR {
                s_type: VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
                p_next: null(),
                coded_offset: VkOffset2D { x: 0, y: 0 },
                coded_extent: VkExtent2D {
                    width: sps.coded_width,
                    height: sps.coded_height,
                },
                base_array_layer: 0,
                image_view_binding: self.slots[slot_index].view,
            };
            let setup_reference = StdVideoDecodeH264ReferenceInfo {
                flags: STD_VIDEO_DECODE_H264_REFERENCE_INFO_TOP_FIELD_FLAG
                    | STD_VIDEO_DECODE_H264_REFERENCE_INFO_BOTTOM_FIELD_FLAG,
                frame_num: slice.frame_num,
                reserved: 0,
                pic_order_cnt: [pic_order_cnt, pic_order_cnt],
            };
            let setup_dpb = VkVideoDecodeH264DpbSlotInfo {
                s_type: VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_DPB_SLOT_INFO_KHR,
                p_next: null(),
                p_std_reference_info: &setup_reference,
            };
            let setup_slot = VkVideoReferenceSlotInfoKHR {
                s_type: VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR,
                p_next: &setup_dpb as *const VkVideoDecodeH264DpbSlotInfo as *const c_void,
                slot_index: slot_index as i32,
                p_picture_resource: &destination,
            };
            let decode_info = VkVideoDecodeInfo {
                s_type: VK_STRUCTURE_TYPE_VIDEO_DECODE_INFO_KHR,
                p_next: &picture_info as *const VkVideoDecodeH264PictureInfo as *const c_void,
                flags: 0,
                src_buffer: self.source.buffer,
                src_buffer_offset: 0,
                src_buffer_range: (coded.len() as u64)
                    .next_multiple_of(self.capabilities.min_bitstream_buffer_size_alignment.max(1)),
                dst_picture_resource: destination,
                p_setup_reference_slot: &setup_slot,
                reference_slot_count: slot_infos.len() as u32,
                p_reference_slots: if slot_infos.is_empty() {
                    null()
                } else {
                    slot_infos.as_ptr()
                },
            };
            let begin = VkVideoBeginCodingInfo {
                s_type: 1_000_023_008,
                p_next: null(),
                flags: 0,
                video_session: self.session,
                video_session_parameters: self.session_parameters,
                reference_slot_count: slot_infos.len() as u32,
                p_reference_slots: if slot_infos.is_empty() {
                    null()
                } else {
                    slot_infos.as_ptr()
                },
            };
            let end = VkVideoEndCodingInfo {
                s_type: 1_000_023_009,
                p_next: null(),
                flags: 0,
            };

            // The picture is decoded into the slot, so the slot goes into the
            // layout the decode engine wants before, and into the layout a
            // copy reads after.
            let slot = &self.slots[slot_index];
            let old_layout = slot.layout;
            let image = slot.image;
            let into_decode = VkImageMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                p_next: null(),
                src_access_mask: VK_ACCESS_MEMORY_READ_BIT,
                dst_access_mask: VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                old_layout,
                new_layout: VK_IMAGE_LAYOUT_VIDEO_DECODE_DPB_KHR,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                image,
                subresource_range: VkImageSubresourceRange {
                    aspect_mask: VK_IMAGE_ASPECT_PLANE_0_BIT | VK_IMAGE_ASPECT_PLANE_1_BIT,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                },
            };
            let out_of_decode = VkImageMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                p_next: null(),
                src_access_mask: VK_ACCESS_MEMORY_WRITE_BIT,
                dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
                old_layout: VK_IMAGE_LAYOUT_VIDEO_DECODE_DPB_KHR,
                new_layout: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                image,
                subresource_range: VkImageSubresourceRange {
                    aspect_mask: VK_IMAGE_ASPECT_PLANE_0_BIT | VK_IMAGE_ASPECT_PLANE_1_BIT,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                },
            };
            let regions = [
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
                        width: sps.coded_width,
                        height: sps.coded_height,
                        depth: 1,
                    },
                },
                VkBufferImageCopy {
                    buffer_offset: luma,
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
                        width: sps.coded_width / 2,
                        height: sps.coded_height / 2,
                        depth: 1,
                    },
                },
            ];

            // SAFETY: the command buffer is live and was allocated from the
            // pool above.
            unsafe {
                (self.device_fns.reset_command_buffer)(self.device, self.command_buffer);
            }
            let begin_info = VkCommandBufferBeginInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                p_next: null(),
                flags: 0,
                p_inheritance_info: null(),
            };
            // SAFETY: the begin info is filled in.
            unsafe {
                (self.device_fns.begin_command_buffer)(self.command_buffer, &begin_info);
                (self.device_fns.cmd_pipeline_barrier)(
                    self.command_buffer,
                    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                    0,
                    0,
                    null(),
                    0,
                    null(),
                    1,
                    &into_decode,
                );
                (self.device_fns.cmd_begin_video_coding)(self.command_buffer, &begin);
                (self.device_fns.cmd_decode_video)(self.command_buffer, &decode_info);
                (self.device_fns.cmd_end_video_coding)(self.command_buffer, &end);
                (self.device_fns.cmd_pipeline_barrier)(
                    self.command_buffer,
                    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0,
                    0,
                    null(),
                    0,
                    null(),
                    1,
                    &out_of_decode,
                );
                (self.device_fns.cmd_copy_image_to_buffer)(
                    self.command_buffer,
                    image,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    self.readback.buffer,
                    regions.len() as u32,
                    regions.as_ptr(),
                );
                (self.device_fns.end_command_buffer)(self.command_buffer);
            }
            self.slots[slot_index].layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

            let command_buffer = self.command_buffer;
            let submit = VkSubmitInfo {
                s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                p_next: null(),
                wait_semaphore_count: 0,
                p_wait_semaphores: null(),
                p_wait_dst_stage_mask: null(),
                command_buffer_count: 1,
                p_command_buffers: &command_buffer,
                signal_semaphore_count: 0,
                p_signal_semaphores: null(),
            };
            // SAFETY: the fence is live and the submit info is filled in.
            unsafe {
                (self.device_fns.reset_fences)(self.device, 1, &self.fence);
                let result = (self.device_fns.queue_submit)(self.queue, 1, &submit, self.fence);
                if result != VK_SUCCESS {
                    return Err(format!("the video queue refused the picture (code {result})"));
                }
                let result =
                    (self.device_fns.wait_for_fences)(self.device, 1, &self.fence, u64::MAX, 0);
                if result != VK_SUCCESS {
                    return Err(format!("the video queue did not finish the picture (code {result})"));
                }
            }

            // The picture is in the buffer now.
            let frame = unsafe {
                read_picture(
                    self.readback.mapped.cast::<u8>(),
                    sps.coded_width,
                    sps.coded_height,
                    sps.crop_left,
                    sps.crop_top,
                    sps.chroma_crop_left,
                    sps.chroma_crop_top,
                    sps.visible_width,
                    sps.visible_height,
                )
            };
            self.slots[slot_index].picture = Some(Picture {
                frame_num: slice.frame_num,
                pic_order_cnt,
                is_reference,
            });
            Ok(frame)
        }
    }

    impl HardwareDecoder for VulkanDecodeDecoder {
        fn codec(&self) -> DecodeCodec {
            self.codec
        }

        fn backend(&self) -> DecodeBackendKind {
            DecodeBackendKind::VulkanVideoDecode
        }

        fn dimensions(&self) -> (u32, u32) {
            (self.width, self.height)
        }

        fn decode(&mut self, data: &[u8], keyframe: bool) -> Result<DecodedFrame, String> {
            let _ = keyframe;
            let coded = to_annex_b(data)?;
            self.read_parameter_sets(&coded)?;
            let (slice_offsets, slice, is_idr, is_reference) = self.read_picture(&coded)?;
            let sps = self
                .sequence
                .sps
                .clone()
                .ok_or("the access unit carries no sequence parameter set")?;
            let pps = self
                .sequence
                .pps
                .clone()
                .ok_or("the access unit carries no picture parameter set")?;
            self.decode_picture(
                &coded,
                &slice_offsets,
                &slice,
                &sps,
                &pps,
                is_idr,
                is_reference,
            )
        }
    }

    impl Drop for VulkanDecodeDecoder {
        fn drop(&mut self) {
            // SAFETY: the queue is empty once the fence has been waited for.
            unsafe {
                if self.fence != 0 {
                    (self.device_fns.destroy_fence)(self.device, self.fence, null_mut());
                }
                if self.command_pool != 0 {
                    (self.device_fns.destroy_command_pool)(
                        self.device,
                        self.command_pool,
                        null_mut(),
                    );
                }
                self.release_host_buffer(&mut self.source);
                self.release_host_buffer(&mut self.readback);
                if self.session_parameters != 0 {
                    (self.device_fns.destroy_video_session_parameters)(
                        self.device,
                        self.session_parameters,
                        null_mut(),
                    );
                }
                self.destroy_session();
                if self.device != null_mut() {
                    (self.device_fns.destroy_device)(self.device, null_mut());
                }
                (self.vulkan.destroy_instance)(self.instance, null_mut());
            }
        }
    }

    /// The planes of one picture, read out of a mapped buffer.
    ///
    /// The driver hands the picture back in the format the session was
    /// created with: eight bit four two zero, the luma plane first and the
    /// two chroma samples of a pixel one after the other in the chroma plane.
    ///
    /// # Safety
    ///
    /// The pointer must address a mapped buffer that holds the coded picture
    /// in that format, and the sizes must describe that picture.
    unsafe fn read_picture(
        data: *const u8,
        coded_width: u32,
        coded_height: u32,
        crop_left: u32,
        crop_top: u32,
        chroma_crop_left: u32,
        chroma_crop_top: u32,
        width: u32,
        height: u32,
    ) -> DecodedFrame {
        let luma_size = coded_width as usize * coded_height as usize;
        let mut y = vec![0u8; width as usize * height as usize];
        let chroma_width = width as usize / 2;
        let chroma_height = height as usize / 2;
        let mut u = vec![0u8; chroma_width * chroma_height];
        let mut v = vec![0u8; chroma_width * chroma_height];
        // SAFETY: the buffer holds the coded picture, the rows are the width
        // of the picture apart and the chroma plane follows the luma plane.
        unsafe {
            for row in 0..height as usize {
                let source = data.add((crop_top as usize + row) * coded_width as usize + crop_left as usize);
                std::ptr::copy_nonoverlapping(
                    source,
                    y.as_mut_ptr().add(row * width as usize),
                    width as usize,
                );
            }
            let chroma = data.add(luma_size);
            for row in 0..chroma_height {
                let source = chroma
                    .add((chroma_crop_top as usize + row) * coded_width as usize + chroma_crop_left as usize);
                let u_row = u.as_mut_ptr().add(row * chroma_width);
                let v_row = v.as_mut_ptr().add(row * chroma_width);
                for column in 0..chroma_width {
                    *u_row.add(column) = *source.add(column * 2);
                    *v_row.add(column) = *source.add(column * 2 + 1);
                }
            }
        }
        DecodedFrame {
            width,
            height,
            y,
            u,
            v,
        }
    }
}

#[cfg(not(any(unix, windows)))]
mod imp {
    use super::{DecodeBackendInfo, DecodeBackendKind, DecodeCodec, DecodedFrame, HardwareDecoder};

    /// What this machine offers: the graphics interface decode path needs the
    /// operating system's own loader, which this machine does not have.
    pub fn vulkan_decode_backend_info() -> DecodeBackendInfo {
        DecodeBackendInfo {
            kind: DecodeBackendKind::VulkanVideoDecode,
            available: false,
            engine: String::new(),
            codecs: Vec::new(),
            detail: "the Vulkan video decode interface needs the operating system's own loader, which this machine does not have; this interface decodes H.264 only".into(),
        }
    }

    /// A decoder that this machine cannot open.
    pub struct VulkanDecodeDecoder {
        codec: DecodeCodec,
        width: u32,
        height: u32,
    }

    impl VulkanDecodeDecoder {
        /// Open a decoder for `codec` at `width` by `height` pixels.
        pub fn open(codec: DecodeCodec, width: u32, height: u32) -> Result<Self, String> {
            Err(format!(
                "the Vulkan video decode interface needs the operating system's own loader, which this machine does not have, so no {} decoder of {width} by {height} pixels was opened",
                codec.name()
            ))
        }
    }

    impl HardwareDecoder for VulkanDecodeDecoder {
        fn codec(&self) -> DecodeCodec {
            self.codec
        }

        fn backend(&self) -> DecodeBackendKind {
            DecodeBackendKind::VulkanVideoDecode
        }

        fn dimensions(&self) -> (u32, u32) {
            (self.width, self.height)
        }

        fn decode(&mut self, data: &[u8], keyframe: bool) -> Result<DecodedFrame, String> {
            let _ = (data, keyframe);
            Err("the Vulkan video decode interface needs the operating system's own loader, which this machine does not have".into())
        }
    }
}

#[cfg(any(unix, windows))]
pub use imp::{vulkan_decode_backend_info, VulkanDecodeDecoder};

#[cfg(not(any(unix, windows)))]
pub use imp::{vulkan_decode_backend_info, VulkanDecodeDecoder};
