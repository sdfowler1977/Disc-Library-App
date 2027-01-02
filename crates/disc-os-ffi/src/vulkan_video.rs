//! Pure-Rust dynamic Vulkan Video (`VK_KHR_video_encode_h264` &
//! `VK_KHR_video_encode_h265` & `VK_KHR_video_encode_av1`) live hardware
//! encoder for Linux NVIDIA, AMD Mesa RADV, and Intel Mesa ANV GPUs.
//!
//! Zero external binaries, zero third-party Vulkan SDK crates: loads
//! `libvulkan.so.1` dynamically at runtime via `dlopen` / `vkGetInstanceProcAddr`
//! / `vkGetDeviceProcAddr`, drives the dedicated `VK_QUEUE_VIDEO_ENCODE_BIT_KHR`
//! queue family with exact Khronos Vulkan 1.3 + `VK_KHR_video_encode_queue`
//! binary ABI structures, queries the exact encoded bitstream length via
//! `VK_QUERY_TYPE_VIDEO_ENCODE_FEEDBACK_KHR`, and packs driver-emitted Annex-B
//! VPS/SPS/PPS + slices through `LiveBitstreamPacker`. The AV1 path carries the
//! `VK_KHR_video_encode_av1` picture, reference and rate control structures and
//! writes the sequence header the driver codes against in front of the frames.

/// The AV1 binary interface the Vulkan Video codec operation carries.
pub mod av1;
/// The H.264 binary interface the Vulkan Video decode operation carries.
pub mod h264;

// Exact Khronos Vulkan 1.3 + VK_KHR_video_encode_queue ABI constants (tested on all OSes).
pub const VK_API_VERSION_1_3: u32 = (1 << 22) | (3 << 12);
pub const VK_SUCCESS: i32 = 0;
pub const VK_QUEUE_GRAPHICS_BIT: u32 = 0x0000_0001;
pub const VK_QUEUE_COMPUTE_BIT: u32 = 0x0000_0002;
pub const VK_QUEUE_TRANSFER_BIT: u32 = 0x0000_0004;
pub const VK_QUEUE_VIDEO_ENCODE_BIT_KHR: u32 = 0x0000_0040;
pub const VK_QUEUE_VIDEO_DECODE_BIT_KHR: u32 = 0x0000_0020;

pub const VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2: u32 = 1_000_059_005;

pub const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
pub const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
pub const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
pub const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
pub const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
pub const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
pub const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: u32 = 8;
pub const VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO: u32 = 9;
pub const VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO: u32 = 11;
pub const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
pub const VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO: u32 = 14;
pub const VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO: u32 = 15;
pub const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
pub const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
pub const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
pub const VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER: u32 = 45;

// Vulkan 1.3 core synchronization2 (VK_KHR_synchronization2)
pub const VK_STRUCTURE_TYPE_MEMORY_BARRIER_2: u32 = 1_000_314_000;
pub const VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2: u32 = 1_000_314_001;
pub const VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2: u32 = 1_000_314_002;
pub const VK_STRUCTURE_TYPE_DEPENDENCY_INFO: u32 = 1_000_314_003;
pub const VK_STRUCTURE_TYPE_SUBMIT_INFO_2: u32 = 1_000_314_004;
pub const VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO: u32 = 1_000_314_005;
pub const VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO: u32 = 1_000_314_006;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES: u32 = 1_000_314_007;

pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2: u32 = 1_000_059_001;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES: u32 = 1_000_196_000;
pub const VK_DRIVER_ID_NVIDIA_PROPRIETARY: u32 = 4;

pub const VK_PIPELINE_STAGE_2_NONE: u64 = 0;
pub const VK_PIPELINE_STAGE_2_TRANSFER_BIT: u64 = 0x0000_1000;
pub const VK_PIPELINE_STAGE_2_HOST_BIT: u64 = 0x0000_4000;
pub const VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT: u64 = 0x0001_0000;
pub const VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR: u64 = 0x0400_0000;
pub const VK_PIPELINE_STAGE_2_COPY_BIT: u64 = 0x0000_0001_0000_0000;

pub const VK_ACCESS_2_NONE: u64 = 0;
pub const VK_ACCESS_2_TRANSFER_READ_BIT: u64 = 0x0000_0800;
pub const VK_ACCESS_2_TRANSFER_WRITE_BIT: u64 = 0x0000_1000;
pub const VK_ACCESS_2_HOST_READ_BIT: u64 = 0x0000_2000;
pub const VK_ACCESS_2_HOST_WRITE_BIT: u64 = 0x0000_4000;
pub const VK_ACCESS_2_VIDEO_DECODE_READ_BIT_KHR: u64 = 0x0000_0008_0000_0000;
pub const VK_ACCESS_2_VIDEO_DECODE_WRITE_BIT_KHR: u64 = 0x0000_0010_0000_0000;

pub const VK_VIDEO_CAPABILITY_SEPARATE_REFERENCE_IMAGES_BIT_KHR: u32 = 0x0000_0002;
pub const VK_IMAGE_VIEW_TYPE_2D_ARRAY: u32 = 5;

pub const VK_QUEUE_FAMILY_IGNORED: u32 = u32::MAX;
pub const VK_SHARING_MODE_EXCLUSIVE: u32 = 0;
pub const VK_SHARING_MODE_CONCURRENT: u32 = 1;

// VK_KHR_video_queue (extension 24)
pub const VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR: u32 = 1_000_023_000;
pub const VK_STRUCTURE_TYPE_VIDEO_CAPABILITIES_KHR: u32 = 1_000_023_001;
pub const VK_STRUCTURE_TYPE_VIDEO_SESSION_CREATE_INFO_KHR: u32 = 1_000_023_005;
pub const VK_STRUCTURE_TYPE_VIDEO_SESSION_PARAMETERS_CREATE_INFO_KHR: u32 = 1_000_023_006;
pub const VK_STRUCTURE_TYPE_VIDEO_BEGIN_CODING_INFO_KHR: u32 = 1_000_023_008;
pub const VK_STRUCTURE_TYPE_VIDEO_END_CODING_INFO_KHR: u32 = 1_000_023_009;
pub const VK_STRUCTURE_TYPE_VIDEO_CODING_CONTROL_INFO_KHR: u32 = 1_000_023_010;
pub const VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR: u32 = 1_000_023_011;
pub const VK_STRUCTURE_TYPE_QUEUE_FAMILY_VIDEO_PROPERTIES_KHR: u32 = 1_000_023_012;
pub const VK_STRUCTURE_TYPE_VIDEO_PROFILE_LIST_INFO_KHR: u32 = 1_000_023_013;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_FORMAT_INFO_KHR: u32 = 1_000_023_014;
pub const VK_STRUCTURE_TYPE_VIDEO_FORMAT_PROPERTIES_KHR: u32 = 1_000_023_015;
pub const VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR: u32 = 1_000_023_002;
pub const VK_STRUCTURE_TYPE_VIDEO_SESSION_MEMORY_REQUIREMENTS_KHR: u32 = 1_000_023_003;
pub const VK_STRUCTURE_TYPE_BIND_VIDEO_SESSION_MEMORY_INFO_KHR: u32 = 1_000_023_004;

// VK_KHR_video_decode_queue (extension 25)
pub const VK_STRUCTURE_TYPE_VIDEO_DECODE_CAPABILITIES_KHR: u32 = 1_000_024_001;
pub const VK_VIDEO_DECODE_CAPABILITY_DPB_AND_OUTPUT_COINCIDE_BIT_KHR: u32 = 0x0000_0001;
pub const VK_VIDEO_DECODE_CAPABILITY_DPB_AND_OUTPUT_DISTINCT_BIT_KHR: u32 = 0x0000_0002;

// VK_KHR_video_decode_h264 (extension 41)
pub const VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_CAPABILITIES_KHR: u32 = 1_000_040_000;

// VK_KHR_video_decode_av1 (extension 513)
pub const VK_STRUCTURE_TYPE_VIDEO_DECODE_AV1_CAPABILITIES_KHR: u32 = 1_000_512_000;
pub const VK_STRUCTURE_TYPE_VIDEO_DECODE_AV1_PICTURE_INFO_KHR: u32 = 1_000_512_001;
pub const VK_STRUCTURE_TYPE_VIDEO_DECODE_AV1_PROFILE_INFO_KHR: u32 = 1_000_512_003;
pub const VK_STRUCTURE_TYPE_VIDEO_DECODE_AV1_SESSION_PARAMETERS_CREATE_INFO_KHR: u32 =
    1_000_512_004;
pub const VK_STRUCTURE_TYPE_VIDEO_DECODE_AV1_DPB_SLOT_INFO_KHR: u32 = 1_000_512_005;

// VK_KHR_video_encode_queue (extension 300)
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_INFO_KHR: u32 = 1_000_299_000;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_RATE_CONTROL_INFO_KHR: u32 = 1_000_299_001;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_RATE_CONTROL_LAYER_INFO_KHR: u32 = 1_000_299_002;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_CAPABILITIES_KHR: u32 = 1_000_299_003;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_USAGE_INFO_KHR: u32 = 1_000_299_004;
pub const VK_STRUCTURE_TYPE_QUERY_POOL_VIDEO_ENCODE_FEEDBACK_CREATE_INFO_KHR: u32 = 1_000_299_005;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_SESSION_PARAMETERS_GET_INFO_KHR: u32 = 1_000_299_009;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_SESSION_PARAMETERS_FEEDBACK_INFO_KHR: u32 = 1_000_299_010;

// VK_KHR_video_encode_h264 (extension 39)
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_CAPABILITIES_KHR: u32 = 1_000_038_000;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_SESSION_PARAMETERS_CREATE_INFO_KHR: u32 =
    1_000_038_001;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_SESSION_PARAMETERS_ADD_INFO_KHR: u32 = 1_000_038_002;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_PICTURE_INFO_KHR: u32 = 1_000_038_003;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_DPB_SLOT_INFO_KHR: u32 = 1_000_038_004;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_NALU_SLICE_INFO_KHR: u32 = 1_000_038_005;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_GOP_REMAINING_FRAME_INFO_KHR: u32 = 1_000_038_006;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_PROFILE_INFO_KHR: u32 = 1_000_038_007;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_RATE_CONTROL_INFO_KHR: u32 = 1_000_038_008;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_RATE_CONTROL_LAYER_INFO_KHR: u32 = 1_000_038_009;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_SESSION_CREATE_INFO_KHR: u32 = 1_000_038_010;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_SESSION_PARAMETERS_GET_INFO_KHR: u32 = 1_000_038_012;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_SESSION_PARAMETERS_FEEDBACK_INFO_KHR: u32 =
    1_000_038_013;

// VK_KHR_video_encode_h265 (extension 40)
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_CAPABILITIES_KHR: u32 = 1_000_039_000;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_SESSION_PARAMETERS_CREATE_INFO_KHR: u32 =
    1_000_039_001;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_SESSION_PARAMETERS_ADD_INFO_KHR: u32 = 1_000_039_002;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_PICTURE_INFO_KHR: u32 = 1_000_039_003;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_DPB_SLOT_INFO_KHR: u32 = 1_000_039_004;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_NALU_SLICE_SEGMENT_INFO_KHR: u32 = 1_000_039_005;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_GOP_REMAINING_FRAME_INFO_KHR: u32 = 1_000_039_006;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_PROFILE_INFO_KHR: u32 = 1_000_039_007;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_RATE_CONTROL_INFO_KHR: u32 = 1_000_039_009;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_RATE_CONTROL_LAYER_INFO_KHR: u32 = 1_000_039_010;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_SESSION_CREATE_INFO_KHR: u32 = 1_000_039_011;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_SESSION_PARAMETERS_GET_INFO_KHR: u32 = 1_000_039_013;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_SESSION_PARAMETERS_FEEDBACK_INFO_KHR: u32 =
    1_000_039_014;

// VK_KHR_video_encode_av1 (extension 514)
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_CAPABILITIES_KHR: u32 = 1_000_513_000;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_SESSION_PARAMETERS_CREATE_INFO_KHR: u32 =
    1_000_513_001;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_PICTURE_INFO_KHR: u32 = 1_000_513_002;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_DPB_SLOT_INFO_KHR: u32 = 1_000_513_003;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_ENCODE_AV1_FEATURES_KHR: u32 = 1_000_513_004;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_PROFILE_INFO_KHR: u32 = 1_000_513_005;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_RATE_CONTROL_INFO_KHR: u32 = 1_000_513_006;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_RATE_CONTROL_LAYER_INFO_KHR: u32 = 1_000_513_007;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_QUALITY_LEVEL_PROPERTIES_KHR: u32 = 1_000_513_008;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_SESSION_CREATE_INFO_KHR: u32 = 1_000_513_009;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_GOP_REMAINING_FRAME_INFO_KHR: u32 = 1_000_513_010;

pub const VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR: u32 = 0x0000_0001;
pub const VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR: u32 = 0x0000_0002;
pub const VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR: u32 = 0x0000_0004;
pub const VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR: u32 = 0x0001_0000;
pub const VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR: u32 = 0x0002_0000;
pub const VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR: u32 = 0x0004_0000;
pub const VK_VIDEO_CHROMA_SUBSAMPLING_MONOCHROME_BIT_KHR: u32 = 0x0000_0001;
pub const VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR: u32 = 0x0000_0002;
pub const VK_VIDEO_CHROMA_SUBSAMPLING_422_BIT_KHR: u32 = 0x0000_0004;
pub const VK_VIDEO_CHROMA_SUBSAMPLING_444_BIT_KHR: u32 = 0x0000_0008;
pub const VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR: u32 = 0x0000_0001;
pub const VK_VIDEO_COMPONENT_BIT_DEPTH_10_BIT_KHR: u32 = 0x0000_0004;
pub const VK_VIDEO_COMPONENT_BIT_DEPTH_12_BIT_KHR: u32 = 0x0000_0010;

pub const VK_VIDEO_ENCODE_RATE_CONTROL_MODE_CBR_BIT_KHR: u32 = 0x0000_0002;
pub const VK_VIDEO_CODING_CONTROL_RESET_BIT_KHR: u32 = 0x0000_0001;
pub const VK_VIDEO_CODING_CONTROL_ENCODE_RATE_CONTROL_BIT_KHR: u32 = 0x0000_0002;
pub const VK_QUERY_TYPE_VIDEO_ENCODE_FEEDBACK_KHR: u32 = 1_000_299_000;
pub const VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BUFFER_OFFSET_BIT_KHR: u32 = 0x0000_0001;
pub const VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BYTES_WRITTEN_BIT_KHR: u32 = 0x0000_0002;

pub const VK_FORMAT_R8_UNORM: u32 = 9;
pub const VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM: u32 = 1_000_156_002;
pub const VK_FORMAT_G8_B8R8_2PLANE_420_UNORM: u32 = 1_000_156_003;
pub const VK_FORMAT_G8_B8_R8_3PLANE_422_UNORM: u32 = 1_000_156_004;
pub const VK_FORMAT_G8_B8R8_2PLANE_422_UNORM: u32 = 1_000_156_005;
pub const VK_FORMAT_G8_B8_R8_3PLANE_444_UNORM: u32 = 1_000_156_006;
pub const VK_FORMAT_R10X6_UNORM_PACK16: u32 = 1_000_156_007;
pub const VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_420_UNORM_3PACK16: u32 = 1_000_156_012;
pub const VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16: u32 = 1_000_156_013;
pub const VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_422_UNORM_3PACK16: u32 = 1_000_156_014;
pub const VK_FORMAT_G10X6_B10X6R10X6_2PLANE_422_UNORM_3PACK16: u32 = 1_000_156_015;
pub const VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_444_UNORM_3PACK16: u32 = 1_000_156_016;
pub const VK_FORMAT_R12X4_UNORM_PACK16: u32 = 1_000_156_017;
pub const VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_420_UNORM_3PACK16: u32 = 1_000_156_022;
pub const VK_FORMAT_G12X4_B12X4R12X4_2PLANE_420_UNORM_3PACK16: u32 = 1_000_156_023;
pub const VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_422_UNORM_3PACK16: u32 = 1_000_156_024;
pub const VK_FORMAT_G12X4_B12X4R12X4_2PLANE_422_UNORM_3PACK16: u32 = 1_000_156_025;
pub const VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_444_UNORM_3PACK16: u32 = 1_000_156_026;
pub const VK_FORMAT_G8_B8R8_2PLANE_444_UNORM: u32 = 1_000_330_000;
pub const VK_FORMAT_G10X6_B10X6R10X6_2PLANE_444_UNORM_3PACK16: u32 = 1_000_330_001;
pub const VK_FORMAT_G12X4_B12X4R12X4_2PLANE_444_UNORM_3PACK16: u32 = 1_000_330_002;

pub const VK_IMAGE_LAYOUT_UNDEFINED: u32 = 0;
pub const VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL: u32 = 6;
pub const VK_IMAGE_LAYOUT_PREINITIALIZED: u32 = 8;
pub const VK_IMAGE_LAYOUT_VIDEO_ENCODE_SRC_KHR: u32 = 1_000_299_001;
pub const VK_IMAGE_LAYOUT_VIDEO_ENCODE_DPB_KHR: u32 = 1_000_299_002;
pub const VK_IMAGE_LAYOUT_VIDEO_DECODE_DST_KHR: u32 = 1_000_024_000;
pub const VK_IMAGE_LAYOUT_VIDEO_DECODE_SRC_KHR: u32 = 1_000_024_001;
pub const VK_IMAGE_LAYOUT_VIDEO_DECODE_DPB_KHR: u32 = 1_000_024_002;

pub const VK_IMAGE_USAGE_TRANSFER_SRC_BIT: u32 = 0x0000_0001;
pub const VK_IMAGE_USAGE_VIDEO_ENCODE_SRC_BIT_KHR: u32 = 0x0000_4000;
pub const VK_IMAGE_USAGE_VIDEO_ENCODE_DPB_BIT_KHR: u32 = 0x0000_8000;
pub const VK_BUFFER_USAGE_TRANSFER_DST_BIT: u32 = 0x0000_0002;
pub const VK_BUFFER_USAGE_VIDEO_ENCODE_DST_BIT_KHR: u32 = 0x0000_8000;
pub const VK_IMAGE_ASPECT_COLOR_BIT: u32 = 0x0000_0001;
pub const VK_IMAGE_ASPECT_PLANE_0_BIT: u32 = 0x0000_0010;
pub const VK_IMAGE_ASPECT_PLANE_1_BIT: u32 = 0x0000_0020;
pub const VK_IMAGE_ASPECT_PLANE_2_BIT: u32 = 0x0000_0040;
pub const VK_ACCESS_TRANSFER_READ_BIT: u32 = 0x0000_0800;
pub const VK_PIPELINE_STAGE_TRANSFER_BIT: u32 = 0x0000_1000;
pub const VK_PIPELINE_STAGE_ALL_COMMANDS_BIT: u32 = 0x0001_0000;
pub const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: u32 = 0x0000_0002;
pub const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: u32 = 0x0000_0004;

// Minimal exact C ABI structs verified across all platforms.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkExtent2D {
    pub width: u32,
    pub height: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkExtent3D {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkOffset2D {
    pub x: i32,
    pub y: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkOffset3D {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkImageSubresourceLayers {
    pub aspect_mask: u32,
    pub mip_level: u32,
    pub base_array_layer: u32,
    pub layer_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VkImageSubresourceRange {
    pub aspect_mask: u32,
    pub base_mip_level: u32,
    pub level_count: u32,
    pub base_array_layer: u32,
    pub layer_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkPhysicalDeviceSynchronization2Features {
    pub s_type: u32,
    pub p_next: *mut std::ffi::c_void,
    pub synchronization2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkSemaphoreCreateInfo {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkMemoryBarrier2 {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub src_stage_mask: u64,
    pub src_access_mask: u64,
    pub dst_stage_mask: u64,
    pub dst_access_mask: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkBufferMemoryBarrier2 {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub src_stage_mask: u64,
    pub src_access_mask: u64,
    pub dst_stage_mask: u64,
    pub dst_access_mask: u64,
    pub src_queue_family_index: u32,
    pub dst_queue_family_index: u32,
    pub buffer: u64,
    pub offset: u64,
    pub size: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkConformanceVersion {
    pub major: u8,
    pub minor: u8,
    pub subminor: u8,
    pub patch: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkPhysicalDeviceDriverProperties {
    pub s_type: u32,
    pub p_next: *mut std::ffi::c_void,
    pub driver_id: u32,
    pub driver_name: [u8; 256],
    pub driver_info: [u8; 256],
    pub conformance_version: VkConformanceVersion,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkPhysicalDeviceVideoFormatInfoKHR {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub image_usage: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoFormatPropertiesKHR {
    pub s_type: u32,
    pub p_next: *mut std::ffi::c_void,
    pub format: u32,
    pub component_mapping: [u32; 4],
    pub image_create_flags: u32,
    pub image_type: u32,
    pub image_tiling: u32,
    pub image_usage_flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkImageMemoryBarrier2 {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub src_stage_mask: u64,
    pub src_access_mask: u64,
    pub dst_stage_mask: u64,
    pub dst_access_mask: u64,
    pub old_layout: u32,
    pub new_layout: u32,
    pub src_queue_family_index: u32,
    pub dst_queue_family_index: u32,
    pub image: u64,
    pub subresource_range: VkImageSubresourceRange,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkDependencyInfo {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub dependency_flags: u32,
    pub memory_barrier_count: u32,
    pub p_memory_barriers: *const VkMemoryBarrier2,
    pub buffer_memory_barrier_count: u32,
    pub p_buffer_memory_barriers: *const VkBufferMemoryBarrier2,
    pub image_memory_barrier_count: u32,
    pub p_image_memory_barriers: *const VkImageMemoryBarrier2,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkSemaphoreSubmitInfo {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub semaphore: u64,
    pub value: u64,
    pub stage_mask: u64,
    pub device_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkCommandBufferSubmitInfo {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub command_buffer: *mut std::ffi::c_void,
    pub device_mask: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkSubmitInfo2 {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub flags: u32,
    pub wait_semaphore_info_count: u32,
    pub p_wait_semaphore_infos: *const VkSemaphoreSubmitInfo,
    pub command_buffer_info_count: u32,
    pub p_command_buffer_infos: *const VkCommandBufferSubmitInfo,
    pub signal_semaphore_info_count: u32,
    pub p_signal_semaphore_infos: *const VkSemaphoreSubmitInfo,
}

const fn full_color_subresource_range() -> VkImageSubresourceRange {
    VkImageSubresourceRange {
        aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    }
}

/// Build the initial `UNDEFINED -> video_layout` Synchronization2 barrier for
/// a decode DPB or output image on the decode queue family.
pub fn decode_init_image_barrier(image: u64, new_layout: u32) -> VkImageMemoryBarrier2 {
    decode_init_image_barrier_layers(image, new_layout, 1)
}

/// Build the initial `UNDEFINED -> video_layout` Synchronization2 barrier for
/// an image with `layer_count` array layers (used for layered DPB arrays).
pub fn decode_init_image_barrier_layers(
    image: u64,
    new_layout: u32,
    layer_count: u32,
) -> VkImageMemoryBarrier2 {
    VkImageMemoryBarrier2 {
        s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        p_next: std::ptr::null(),
        src_stage_mask: VK_PIPELINE_STAGE_2_NONE,
        src_access_mask: VK_ACCESS_2_NONE,
        dst_stage_mask: VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR,
        dst_access_mask: VK_ACCESS_2_VIDEO_DECODE_READ_BIT_KHR
            | VK_ACCESS_2_VIDEO_DECODE_WRITE_BIT_KHR,
        old_layout: VK_IMAGE_LAYOUT_UNDEFINED,
        new_layout,
        src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
        dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
        image,
        subresource_range: VkImageSubresourceRange {
            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: layer_count.max(1),
        },
    }
}

/// Build the single-queue post-decode barrier from video decode writes to
/// transfer-read (`vkCmdCopyImageToBuffer`).
pub fn decode_single_queue_to_transfer_barrier(
    image: u64,
    video_layout: u32,
) -> VkImageMemoryBarrier2 {
    VkImageMemoryBarrier2 {
        s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        p_next: std::ptr::null(),
        src_stage_mask: VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR,
        src_access_mask: VK_ACCESS_2_VIDEO_DECODE_WRITE_BIT_KHR,
        dst_stage_mask: VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        dst_access_mask: VK_ACCESS_2_TRANSFER_READ_BIT,
        old_layout: video_layout,
        new_layout: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
        dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
        image,
        subresource_range: full_color_subresource_range(),
    }
}

/// Build the single-queue barrier restoring the output image from
/// `TRANSFER_SRC_OPTIMAL` back to its video decode layout for subsequent frames.
pub fn decode_single_queue_restore_barrier(
    image: u64,
    video_layout: u32,
) -> VkImageMemoryBarrier2 {
    VkImageMemoryBarrier2 {
        s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        p_next: std::ptr::null(),
        src_stage_mask: VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        src_access_mask: VK_ACCESS_2_TRANSFER_READ_BIT,
        dst_stage_mask: VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR,
        dst_access_mask: VK_ACCESS_2_VIDEO_DECODE_READ_BIT_KHR
            | VK_ACCESS_2_VIDEO_DECODE_WRITE_BIT_KHR,
        old_layout: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        new_layout: video_layout,
        src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
        dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
        image,
        subresource_range: full_color_subresource_range(),
    }
}

/// Build the split-queue release barrier executed on `decode_q_family` after
/// `vkCmdDecodeVideoKHR` to hand ownership of an exclusive image to
/// `transfer_q_family` with a video-decode write dependency.
pub fn decode_split_queue_release_to_transfer(
    image: u64,
    video_layout: u32,
    decode_q_family: u32,
    transfer_q_family: u32,
) -> VkImageMemoryBarrier2 {
    VkImageMemoryBarrier2 {
        s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        p_next: std::ptr::null(),
        src_stage_mask: VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR,
        src_access_mask: VK_ACCESS_2_VIDEO_DECODE_WRITE_BIT_KHR,
        dst_stage_mask: VK_PIPELINE_STAGE_2_NONE,
        dst_access_mask: VK_ACCESS_2_NONE,
        old_layout: video_layout,
        new_layout: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        src_queue_family_index: decode_q_family,
        dst_queue_family_index: transfer_q_family,
        image,
        subresource_range: full_color_subresource_range(),
    }
}

/// Build the matching split-queue acquire barrier executed on `transfer_q_family`
/// before `vkCmdCopyImageToBuffer` (paired with a semaphore from the decode
/// submission).
pub fn decode_split_queue_acquire_for_transfer(
    image: u64,
    video_layout: u32,
    decode_q_family: u32,
    transfer_q_family: u32,
) -> VkImageMemoryBarrier2 {
    VkImageMemoryBarrier2 {
        s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        p_next: std::ptr::null(),
        src_stage_mask: VK_PIPELINE_STAGE_2_NONE,
        src_access_mask: VK_ACCESS_2_NONE,
        dst_stage_mask: VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        dst_access_mask: VK_ACCESS_2_TRANSFER_READ_BIT,
        old_layout: video_layout,
        new_layout: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        src_queue_family_index: decode_q_family,
        dst_queue_family_index: transfer_q_family,
        image,
        subresource_range: full_color_subresource_range(),
    }
}

/// Build the split-queue release barrier executed on `transfer_q_family` after
/// `vkCmdCopyImageToBuffer` to return ownership of an exclusive image back to
/// `decode_q_family`.
pub fn decode_split_queue_release_to_decode(
    image: u64,
    video_layout: u32,
    transfer_q_family: u32,
    decode_q_family: u32,
) -> VkImageMemoryBarrier2 {
    VkImageMemoryBarrier2 {
        s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        p_next: std::ptr::null(),
        src_stage_mask: VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        src_access_mask: VK_ACCESS_2_TRANSFER_READ_BIT,
        dst_stage_mask: VK_PIPELINE_STAGE_2_NONE,
        dst_access_mask: VK_ACCESS_2_NONE,
        old_layout: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        new_layout: video_layout,
        src_queue_family_index: transfer_q_family,
        dst_queue_family_index: decode_q_family,
        image,
        subresource_range: full_color_subresource_range(),
    }
}

/// Build the matching split-queue acquire barrier executed on `decode_q_family`
/// after the transfer submission signals its completion semaphore.
pub fn decode_split_queue_acquire_for_decode(
    image: u64,
    video_layout: u32,
    transfer_q_family: u32,
    decode_q_family: u32,
) -> VkImageMemoryBarrier2 {
    VkImageMemoryBarrier2 {
        s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        p_next: std::ptr::null(),
        src_stage_mask: VK_PIPELINE_STAGE_2_NONE,
        src_access_mask: VK_ACCESS_2_NONE,
        dst_stage_mask: VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR,
        dst_access_mask: VK_ACCESS_2_VIDEO_DECODE_READ_BIT_KHR
            | VK_ACCESS_2_VIDEO_DECODE_WRITE_BIT_KHR,
        old_layout: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        new_layout: video_layout,
        src_queue_family_index: transfer_q_family,
        dst_queue_family_index: decode_q_family,
        image,
        subresource_range: full_color_subresource_range(),
    }
}

/// Build a `VkSemaphoreSubmitInfo` for a binary semaphore wait or signal at
/// the specified Synchronization2 pipeline stage.
pub fn decode_semaphore_submit_info(semaphore: u64, stage_mask: u64) -> VkSemaphoreSubmitInfo {
    VkSemaphoreSubmitInfo {
        s_type: VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
        p_next: std::ptr::null(),
        semaphore,
        value: 0,
        stage_mask,
        device_index: 0,
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkBufferImageCopy {
    pub buffer_offset: u64,
    pub buffer_row_length: u32,
    pub buffer_image_height: u32,
    pub image_subresource: VkImageSubresourceLayers,
    pub image_offset: VkOffset3D,
    pub image_extent: VkExtent3D,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoDecodeCapabilitiesKHR {
    pub s_type: u32,
    pub p_next: *mut std::ffi::c_void,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoDecodeH264CapabilitiesKHR {
    pub s_type: u32,
    pub p_next: *mut std::ffi::c_void,
    pub max_level_idc: u32,
    pub field_offset_granularity: VkOffset2D,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoEncodeCapabilitiesKHR {
    pub s_type: u32,
    pub p_next: *mut std::ffi::c_void,
    pub flags: u32,
    pub rate_control_modes: u32,
    pub max_rate_control_layers: u32,
    pub max_bitrate: u64,
    pub max_quality_levels: u32,
    pub encode_input_picture_granularity: VkExtent2D,
    pub supported_encode_feedback_flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoEncodeH264CapabilitiesKHR {
    pub s_type: u32,
    pub p_next: *mut std::ffi::c_void,
    pub flags: u32,
    pub max_level_idc: u32,
    pub max_slice_count: u32,
    pub max_p_picture_l0_reference_count: u32,
    pub max_b_picture_l0_reference_count: u32,
    pub max_l1_reference_count: u32,
    pub max_temporal_layer_count: u32,
    pub expect_dyadic_temporal_layer_pattern: u32,
    pub min_qp: i32,
    pub max_qp: i32,
    pub prefers_gop_remaining_frames: u32,
    pub requires_gop_remaining_frames: u32,
    pub std_syntax_flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoEncodeH265CapabilitiesKHR {
    pub s_type: u32,
    pub p_next: *mut std::ffi::c_void,
    pub flags: u32,
    pub max_level_idc: u32,
    pub max_slice_segment_count: u32,
    pub max_tiles: VkExtent2D,
    pub ctb_sizes: u32,
    pub transform_block_sizes: u32,
    pub max_p_picture_l0_reference_count: u32,
    pub max_b_picture_l0_reference_count: u32,
    pub max_l1_reference_count: u32,
    pub max_sub_layer_count: u32,
    pub expect_dyadic_temporal_sub_layer_pattern: u32,
    pub min_qp: i32,
    pub max_qp: i32,
    pub prefers_gop_remaining_frames: u32,
    pub requires_gop_remaining_frames: u32,
    pub std_syntax_flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkExtensionProperties {
    pub extension_name: [u8; 256],
    pub spec_version: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkQueueFamilyProperties {
    pub queue_flags: u32,
    pub queue_count: u32,
    pub timestamp_valid_bits: u32,
    pub min_image_transfer_granularity: VkExtent3D,
}

/// The video codec operations a queue family carries.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkQueueFamilyVideoPropertiesKHR {
    pub s_type: u32,
    pub p_next: *mut std::ffi::c_void,
    pub video_codec_operations: u32,
}

/// A queue family together with the video codec operations it carries.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkQueueFamilyProperties2KHR {
    pub s_type: u32,
    pub p_next: *mut std::ffi::c_void,
    pub queue_family_properties: VkQueueFamilyProperties,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkMemoryRequirements {
    pub size: u64,
    pub alignment: u64,
    pub memory_type_bits: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoProfileInfoKHR {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub video_codec_operation: u32,
    pub chroma_subsampling: u32,
    pub luma_bit_depth: u32,
    pub chroma_bit_depth: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoEncodeH264ProfileInfoKHR {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub std_profile_idc: u32, // 77 = Main
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoEncodeH265ProfileInfoKHR {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub std_profile_idc: u32, // 1 = Main, 2 = Main 10
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoPictureResourceInfoKHR {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub coded_offset: VkOffset2D,
    pub coded_extent: VkExtent2D,
    pub base_array_layer: u32,
    pub image_view_binding: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoReferenceSlotInfoKHR {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub slot_index: i32,
    pub p_picture_resource: *const VkVideoPictureResourceInfoKHR,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoEncodeRateControlLayerInfoKHR {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub average_bitrate: u64,
    pub max_bitrate: u64,
    pub frame_rate_numerator: u32,
    pub frame_rate_denominator: u32,
}

#[cfg(any(target_os = "linux", test))]
pub(crate) fn build_vulkan_cbr_rate_control_layer(
    bitrate_bps: u64,
    fps: u32,
) -> VkVideoEncodeRateControlLayerInfoKHR {
    VkVideoEncodeRateControlLayerInfoKHR {
        s_type: VK_STRUCTURE_TYPE_VIDEO_ENCODE_RATE_CONTROL_LAYER_INFO_KHR,
        p_next: std::ptr::null(),
        average_bitrate: bitrate_bps,
        max_bitrate: bitrate_bps,
        frame_rate_numerator: fps.max(1),
        frame_rate_denominator: 1,
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoEncodeRateControlInfoKHR {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub flags: u32,
    pub rate_control_mode: u32,
    pub layer_count: u32,
    pub p_layers: *const VkVideoEncodeRateControlLayerInfoKHR,
    pub virtual_buffer_size_in_ms: u32,
    pub initial_virtual_buffer_size_in_ms: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoEncodeInfoKHR {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub flags: u32,
    pub dst_buffer: u64,
    pub dst_buffer_offset: u64,
    pub dst_buffer_range: u64,
    pub src_picture_resource: VkVideoPictureResourceInfoKHR,
    pub p_setup_reference_slot: *const VkVideoReferenceSlotInfoKHR,
    pub reference_slot_count: u32,
    pub p_reference_slots: *const VkVideoReferenceSlotInfoKHR,
    pub preceding_externally_encoded_bytes: u32,
}

/// The parameter set an encoded session parameter query names.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoEncodeSessionParametersGetInfoKHR {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub video_session_parameters: u64,
}

/// The answer to whether an implementation changed the session parameters.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoEncodeSessionParametersFeedbackInfoKHR {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub has_overrides: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoBeginCodingInfoKHR {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub flags: u32,
    pub video_session: u64,
    pub video_session_parameters: u64,
    pub reference_slot_count: u32,
    pub p_reference_slots: *const VkVideoReferenceSlotInfoKHR,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoEndCodingInfoKHR {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoCodingControlInfoKHR {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub flags: u32,
}

/// Compute the Vulkan `VkFormat` and bytes-per-sample for a Vulkan Video live encoder.
pub fn vulkan_pixel_format_spec(ten_bit: bool) -> (u32, u32, usize) {
    if ten_bit {
        (
            VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16,
            VK_VIDEO_COMPONENT_BIT_DEPTH_10_BIT_KHR,
            2,
        )
    } else {
        (
            VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
            VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR,
            1,
        )
    }
}

/// Returns true when a Vulkan driver is affected by the NVIDIA CTS 1.3.8.<3
/// AV1 `OrderHints` / `SavedOrderHints` off-by-one quirk.
pub fn nvidia_av1_order_hint_offset_quirk(
    driver_id: u32,
    conformance: VkConformanceVersion,
) -> bool {
    driver_id == VK_DRIVER_ID_NVIDIA_PROPRIETARY
        && conformance.major == 1
        && conformance.minor == 3
        && conformance.subminor == 8
        && conformance.patch < 3
}

/// Shift AV1 `OrderHints` / `SavedOrderHints` from `[1..8]` into `[0..7]` for
/// NVIDIA proprietary drivers affected by the CTS 1.3.8.<3 offset quirk.
pub fn shift_av1_order_hints_for_quirk(
    hints: [u8; av1::STD_VIDEO_AV1_NUM_REF_FRAMES],
) -> [u8; av1::STD_VIDEO_AV1_NUM_REF_FRAMES] {
    let mut shifted = [0u8; av1::STD_VIDEO_AV1_NUM_REF_FRAMES];
    for i in 1..av1::STD_VIDEO_AV1_NUM_REF_FRAMES {
        shifted[i - 1] = hints[i];
    }
    shifted
}

/// Plane packing layout of a Vulkan Video YCbCr / monochrome decode image format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VulkanDecodePlaneLayout {
    /// Single-plane monochrome (`R8`, `R10X6`, `R12X4`).
    Monochrome,
    /// Semi-planar 2-plane (`Y` on plane 0, interleaved `CbCr` on plane 1).
    SemiPlanar2,
    /// Fully planar 3-plane (`Y` on plane 0, `Cb` on plane 1, `Cr` on plane 2).
    Planar3,
}

/// Resolved Vulkan Video decode pixel format metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VulkanDecodeFormatSpec {
    pub vk_format: u32,
    pub chroma_subsampling_bit: u32,
    pub bit_depth_bit: u32,
    pub bit_depth: u8,
    pub subsampling_x: bool,
    pub subsampling_y: bool,
    pub mono_chrome: bool,
    pub bytes_per_sample: usize,
    /// Right-shift applied to MSB-aligned 16-bit packed samples (`0` for 8-bit,
    /// `6` for 10-bit `10X6`, `4` for 12-bit `12X4`).
    pub msb_shift: u32,
    pub layout: VulkanDecodePlaneLayout,
}

/// Return the ordered list of candidate Vulkan `VkFormat` specs for the given
/// AV1 bit depth (`8`, `10`, `12`) and chroma subsampling.
pub fn vulkan_decode_candidate_formats(
    bit_depth: u8,
    subsampling_x: bool,
    subsampling_y: bool,
    mono_chrome: bool,
) -> Result<Vec<VulkanDecodeFormatSpec>, String> {
    let (bit_depth_bit, bytes_per_sample, msb_shift) = match bit_depth {
        8 => (VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR, 1usize, 0u32),
        10 => (VK_VIDEO_COMPONENT_BIT_DEPTH_10_BIT_KHR, 2usize, 6u32),
        12 => (VK_VIDEO_COMPONENT_BIT_DEPTH_12_BIT_KHR, 2usize, 4u32),
        _ => return Err(format!("Unsupported Vulkan Video bit depth {bit_depth}")),
    };
    let make = |vk_format: u32, chroma_subsampling_bit: u32, layout: VulkanDecodePlaneLayout| {
        VulkanDecodeFormatSpec {
            vk_format,
            chroma_subsampling_bit,
            bit_depth_bit,
            bit_depth,
            subsampling_x,
            subsampling_y,
            mono_chrome,
            bytes_per_sample,
            msb_shift,
            layout,
        }
    };
    if mono_chrome {
        let fmt = match bit_depth {
            8 => VK_FORMAT_R8_UNORM,
            10 => VK_FORMAT_R10X6_UNORM_PACK16,
            _ => VK_FORMAT_R12X4_UNORM_PACK16,
        };
        return Ok(vec![make(
            fmt,
            VK_VIDEO_CHROMA_SUBSAMPLING_MONOCHROME_BIT_KHR,
            VulkanDecodePlaneLayout::Monochrome,
        )]);
    }
    match (subsampling_x, subsampling_y) {
        (true, true) => {
            let (f2, f3) = match bit_depth {
                8 => (
                    VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
                    VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM,
                ),
                10 => (
                    VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16,
                    VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_420_UNORM_3PACK16,
                ),
                _ => (
                    VK_FORMAT_G12X4_B12X4R12X4_2PLANE_420_UNORM_3PACK16,
                    VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_420_UNORM_3PACK16,
                ),
            };
            Ok(vec![
                make(
                    f2,
                    VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR,
                    VulkanDecodePlaneLayout::SemiPlanar2,
                ),
                make(
                    f3,
                    VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR,
                    VulkanDecodePlaneLayout::Planar3,
                ),
            ])
        }
        (true, false) => {
            let (f2, f3) = match bit_depth {
                8 => (
                    VK_FORMAT_G8_B8R8_2PLANE_422_UNORM,
                    VK_FORMAT_G8_B8_R8_3PLANE_422_UNORM,
                ),
                10 => (
                    VK_FORMAT_G10X6_B10X6R10X6_2PLANE_422_UNORM_3PACK16,
                    VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_422_UNORM_3PACK16,
                ),
                _ => (
                    VK_FORMAT_G12X4_B12X4R12X4_2PLANE_422_UNORM_3PACK16,
                    VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_422_UNORM_3PACK16,
                ),
            };
            Ok(vec![
                make(
                    f2,
                    VK_VIDEO_CHROMA_SUBSAMPLING_422_BIT_KHR,
                    VulkanDecodePlaneLayout::SemiPlanar2,
                ),
                make(
                    f3,
                    VK_VIDEO_CHROMA_SUBSAMPLING_422_BIT_KHR,
                    VulkanDecodePlaneLayout::Planar3,
                ),
            ])
        }
        (false, false) => {
            let (f3, f2) = match bit_depth {
                8 => (
                    VK_FORMAT_G8_B8_R8_3PLANE_444_UNORM,
                    VK_FORMAT_G8_B8R8_2PLANE_444_UNORM,
                ),
                10 => (
                    VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_444_UNORM_3PACK16,
                    VK_FORMAT_G10X6_B10X6R10X6_2PLANE_444_UNORM_3PACK16,
                ),
                _ => (
                    VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_444_UNORM_3PACK16,
                    VK_FORMAT_G12X4_B12X4R12X4_2PLANE_444_UNORM_3PACK16,
                ),
            };
            Ok(vec![
                make(
                    f3,
                    VK_VIDEO_CHROMA_SUBSAMPLING_444_BIT_KHR,
                    VulkanDecodePlaneLayout::Planar3,
                ),
                make(
                    f2,
                    VK_VIDEO_CHROMA_SUBSAMPLING_444_BIT_KHR,
                    VulkanDecodePlaneLayout::SemiPlanar2,
                ),
            ])
        }
        (false, true) => Err("Unsupported 4:4:0 chroma subsampling for Vulkan Video".into()),
    }
}

/// Build the Synchronization2 decode-to-decode memory barrier ordering prior
/// DPB writes before subsequent decode reads/writes.
pub fn decode_to_decode_memory_barrier() -> VkMemoryBarrier2 {
    VkMemoryBarrier2 {
        s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        p_next: std::ptr::null(),
        src_stage_mask: VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR,
        src_access_mask: VK_ACCESS_2_VIDEO_DECODE_WRITE_BIT_KHR,
        dst_stage_mask: VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR,
        dst_access_mask: VK_ACCESS_2_VIDEO_DECODE_READ_BIT_KHR
            | VK_ACCESS_2_VIDEO_DECODE_WRITE_BIT_KHR,
    }
}

/// Build the Synchronization2 buffer barrier making host bitstream uploads
/// visible to `VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR`.
pub fn decode_bitstream_upload_barrier(buffer: u64, size: u64) -> VkBufferMemoryBarrier2 {
    VkBufferMemoryBarrier2 {
        s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
        p_next: std::ptr::null(),
        src_stage_mask: VK_PIPELINE_STAGE_2_HOST_BIT,
        src_access_mask: VK_ACCESS_2_HOST_WRITE_BIT,
        dst_stage_mask: VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR,
        dst_access_mask: VK_ACCESS_2_VIDEO_DECODE_READ_BIT_KHR,
        src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
        dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
        buffer,
        offset: 0,
        size,
    }
}

/// Build the Synchronization2 buffer barrier making staging readback writes
/// visible to host reads.
pub fn decode_staging_readback_barrier(buffer: u64, size: u64) -> VkBufferMemoryBarrier2 {
    VkBufferMemoryBarrier2 {
        s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
        p_next: std::ptr::null(),
        src_stage_mask: VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        src_access_mask: VK_ACCESS_2_TRANSFER_WRITE_BIT,
        dst_stage_mask: VK_PIPELINE_STAGE_2_HOST_BIT,
        dst_access_mask: VK_ACCESS_2_HOST_READ_BIT,
        src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
        dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
        buffer,
        offset: 0,
        size,
    }
}

/// A picture a hardware decoder returns, preserving native bit depth (`8`,
/// `10`, or `12`) and chroma subsampling (`4:0:0`, `4:2:0`, `4:2:2`, `4:4:4`)
/// alongside an 8-bit preview view (`y`, `u`, `v`) for legacy 8-bit consumers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedPicture {
    /// The width of the picture in pixels.
    pub width: u32,
    /// The height of the picture in pixels.
    pub height: u32,
    /// Native sample bit depth (`8`, `10`, or `12`).
    pub bit_depth: u8,
    /// Whether chroma is horizontally subsampled (`true` for 4:2:0 and 4:2:2).
    pub subsampling_x: bool,
    /// Whether chroma is vertically subsampled (`true` for 4:2:0).
    pub subsampling_y: bool,
    /// Whether the picture is monochrome (no coded chroma planes).
    pub mono_chrome: bool,
    /// The 8-bit luma plane (`width * height` bytes; native for 8-bit or rounded
    /// preview for >8-bit).
    pub y: Vec<u8>,
    /// The 8-bit blue-difference chroma plane (empty when `mono_chrome`).
    pub u: Vec<u8>,
    /// The 8-bit red-difference chroma plane (empty when `mono_chrome`).
    pub v: Vec<u8>,
    /// Native high-bit-depth luma samples (`0..=(1<<bit_depth)-1`) when
    /// `bit_depth > 8`; empty for 8-bit pictures.
    pub y16: Vec<u16>,
    /// Native high-bit-depth Cb chroma samples when `bit_depth > 8` and not
    /// monochrome; empty otherwise.
    pub u16_plane: Vec<u16>,
    /// Native high-bit-depth Cr chroma samples when `bit_depth > 8` and not
    /// monochrome; empty otherwise.
    pub v16_plane: Vec<u16>,
}

impl DecodedPicture {
    /// Chroma plane width and height (`(0, 0)` for monochrome).
    pub fn chroma_dimensions(&self) -> (usize, usize) {
        if self.mono_chrome {
            return (0, 0);
        }
        let cw = if self.subsampling_x {
            (self.width as usize).div_ceil(2)
        } else {
            self.width as usize
        };
        let ch = if self.subsampling_y {
            (self.height as usize).div_ceil(2)
        } else {
            self.height as usize
        };
        (cw, ch)
    }
}

#[inline]
fn downshift_native_to_8(sample: u16, bit_depth: u8) -> u8 {
    let shift = u32::from(bit_depth.saturating_sub(8));
    if shift == 0 {
        sample.min(255) as u8
    } else {
        ((u32::from(sample) + (1u32 << (shift - 1))) >> shift).min(255) as u8
    }
}

fn try_alloc_vec<T: Clone>(len: usize, fill: T, label: &str) -> Result<Vec<T>, String> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| format!("Memory allocation failed for {label} ({len} elements)"))?;
    v.resize(len, fill);
    Ok(v)
}

/// De-interleave an NV12 (`VK_FORMAT_G8_B8R8_2PLANE_420_UNORM`) staging buffer
/// into planar YUV 4:2:0 (`Y`, `U`, `V`).
pub fn unpack_nv12_to_yuv420p(
    buf: &[u8],
    width: usize,
    height: usize,
    y_offset: usize,
    y_pitch: usize,
    uv_offset: usize,
    uv_pitch: usize,
) -> Result<DecodedPicture, String> {
    unpack_2plane_8_to_yuv(
        buf, width, height, true, true, y_offset, y_pitch, uv_offset, uv_pitch,
    )
}

/// De-interleave an 8-bit 2-plane YCbCr staging buffer (4:2:0, 4:2:2, or 4:4:4)
/// into a [`DecodedPicture`].
#[allow(clippy::too_many_arguments)]
pub fn unpack_2plane_8_to_yuv(
    buf: &[u8],
    width: usize,
    height: usize,
    subsampling_x: bool,
    subsampling_y: bool,
    y_offset: usize,
    y_pitch: usize,
    uv_offset: usize,
    uv_pitch: usize,
) -> Result<DecodedPicture, String> {
    let chroma_w = if subsampling_x { width.div_ceil(2) } else { width };
    let chroma_h = if subsampling_y { height.div_ceil(2) } else { height };
    let uv_row_bytes = chroma_w
        .checked_mul(2)
        .ok_or_else(|| "2-plane 8-bit chroma row overflow".to_string())?;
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

    let luma_len = width
        .checked_mul(height)
        .ok_or_else(|| "NV12 luma output size overflow".to_string())?;
    let chroma_len = chroma_w
        .checked_mul(chroma_h)
        .ok_or_else(|| "NV12 chroma output size overflow".to_string())?;
    let mut y = try_alloc_vec(luma_len, 0u8, "NV12 luma plane")?;
    let mut u = try_alloc_vec(chroma_len, 0u8, "NV12 U plane")?;
    let mut v = try_alloc_vec(chroma_len, 0u8, "NV12 V plane")?;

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
        bit_depth: 8,
        subsampling_x,
        subsampling_y,
        mono_chrome: false,
        y,
        u,
        v,
        y16: Vec::new(),
        u16_plane: Vec::new(),
        v16_plane: Vec::new(),
    })
}

/// De-interleave a 10-bit P010 (`VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16`)
/// staging buffer into a [`DecodedPicture`] preserving the exact 10-bit native
/// samples (`0..=1023`) in `y16` / `u16_plane` / `v16_plane` alongside a
/// rounded 8-bit preview in `y` / `u` / `v`.
pub fn unpack_p010_to_yuv420p(
    buf: &[u8],
    width: usize,
    height: usize,
    y_offset: usize,
    y_pitch: usize,
    uv_offset: usize,
    uv_pitch: usize,
) -> Result<DecodedPicture, String> {
    unpack_2plane_16_to_yuv(
        buf, width, height, 10, 6, true, true, y_offset, y_pitch, uv_offset, uv_pitch,
    )
}

/// De-interleave a 12-bit P012 (`VK_FORMAT_G12X4_B12X4R12X4_2PLANE_420_UNORM_3PACK16`)
/// staging buffer into a [`DecodedPicture`] preserving the exact 12-bit native
/// samples (`0..=4095`).
pub fn unpack_p012_to_yuv420p(
    buf: &[u8],
    width: usize,
    height: usize,
    y_offset: usize,
    y_pitch: usize,
    uv_offset: usize,
    uv_pitch: usize,
) -> Result<DecodedPicture, String> {
    unpack_2plane_16_to_yuv(
        buf, width, height, 12, 4, true, true, y_offset, y_pitch, uv_offset, uv_pitch,
    )
}

/// De-interleave a 10-bit or 12-bit 2-plane MSB-packed (`10X6` / `12X4`)
/// staging buffer (4:2:0, 4:2:2, or 4:4:4) into a [`DecodedPicture`] preserving
/// full native precision in `y16`/`u16_plane`/`v16_plane` plus rounded 8-bit
/// preview planes in `y`/`u`/`v`.
#[allow(clippy::too_many_arguments)]
pub fn unpack_2plane_16_to_yuv(
    buf: &[u8],
    width: usize,
    height: usize,
    bit_depth: u8,
    msb_shift: u32,
    subsampling_x: bool,
    subsampling_y: bool,
    y_offset: usize,
    y_pitch: usize,
    uv_offset: usize,
    uv_pitch: usize,
) -> Result<DecodedPicture, String> {
    if bit_depth != 10 && bit_depth != 12 {
        return Err(format!("Unsupported 2-plane 16-bit bit depth {bit_depth}"));
    }
    let max_val = (1u16 << bit_depth) - 1;
    let chroma_w = if subsampling_x { width.div_ceil(2) } else { width };
    let chroma_h = if subsampling_y { height.div_ceil(2) } else { height };
    let y_row_bytes = width
        .checked_mul(2)
        .ok_or_else(|| "P010/P012 luma row overflow".to_string())?;
    let uv_row_bytes = chroma_w
        .checked_mul(4)
        .ok_or_else(|| "P010/P012 chroma row overflow".to_string())?;
    if y_pitch < y_row_bytes || uv_pitch < uv_row_bytes {
        return Err(format!(
            "Invalid P010/P012 plane pitch: y_pitch={y_pitch} (min {y_row_bytes}), uv_pitch={uv_pitch} (min {uv_row_bytes})"
        ));
    }
    let y_end = y_offset
        .checked_add(height.saturating_sub(1).saturating_mul(y_pitch))
        .and_then(|v| v.checked_add(if height > 0 { y_row_bytes } else { 0 }))
        .ok_or_else(|| "P010/P012 luma plane bounds overflow".to_string())?;
    let uv_end = uv_offset
        .checked_add(chroma_h.saturating_sub(1).saturating_mul(uv_pitch))
        .and_then(|v| v.checked_add(if chroma_h > 0 { uv_row_bytes } else { 0 }))
        .ok_or_else(|| "P010/P012 chroma plane bounds overflow".to_string())?;
    if y_end > buf.len() || uv_end > buf.len() {
        return Err(format!(
            "P010/P012 buffer too small: len={}, y_end={y_end}, uv_end={uv_end}",
            buf.len()
        ));
    }

    let luma_len = width
        .checked_mul(height)
        .ok_or_else(|| "P010/P012 luma output size overflow".to_string())?;
    let chroma_len = chroma_w
        .checked_mul(chroma_h)
        .ok_or_else(|| "P010/P012 chroma output size overflow".to_string())?;
    let mut y16 = try_alloc_vec(luma_len, 0u16, "P010/P012 native luma plane")?;
    let mut u16_plane = try_alloc_vec(chroma_len, 0u16, "P010/P012 native U plane")?;
    let mut v16_plane = try_alloc_vec(chroma_len, 0u16, "P010/P012 native V plane")?;
    let mut y = try_alloc_vec(luma_len, 0u8, "P010/P012 8-bit preview luma plane")?;
    let mut u = try_alloc_vec(chroma_len, 0u8, "P010/P012 8-bit preview U plane")?;
    let mut v = try_alloc_vec(chroma_len, 0u8, "P010/P012 8-bit preview V plane")?;

    for row in 0..height {
        let src_start = y_offset + row * y_pitch;
        let dst_row = row * width;
        for col in 0..width {
            let p = src_start + col * 2;
            let s = (u16::from_le_bytes([buf[p], buf[p + 1]]) >> msb_shift).min(max_val);
            y16[dst_row + col] = s;
            y[dst_row + col] = downshift_native_to_8(s, bit_depth);
        }
    }
    for row in 0..chroma_h {
        let src_start = uv_offset + row * uv_pitch;
        let dst_row = row * chroma_w;
        for col in 0..chroma_w {
            let p = src_start + col * 4;
            let su = (u16::from_le_bytes([buf[p], buf[p + 1]]) >> msb_shift).min(max_val);
            let sv = (u16::from_le_bytes([buf[p + 2], buf[p + 3]]) >> msb_shift).min(max_val);
            u16_plane[dst_row + col] = su;
            v16_plane[dst_row + col] = sv;
            u[dst_row + col] = downshift_native_to_8(su, bit_depth);
            v[dst_row + col] = downshift_native_to_8(sv, bit_depth);
        }
    }

    Ok(DecodedPicture {
        width: width as u32,
        height: height as u32,
        bit_depth,
        subsampling_x,
        subsampling_y,
        mono_chrome: false,
        y,
        u,
        v,
        y16,
        u16_plane,
        v16_plane,
    })
}

/// Unpack a 3-plane (`Y`, `Cb`, `Cr`) 8/10/12-bit Vulkan staging buffer
/// (4:2:0, 4:2:2, or 4:4:4) into a [`DecodedPicture`] preserving native bit
/// depth.
#[allow(clippy::too_many_arguments)]
pub fn unpack_3plane_to_yuv(
    buf: &[u8],
    width: usize,
    height: usize,
    spec: VulkanDecodeFormatSpec,
    y_offset: usize,
    y_pitch: usize,
    u_offset: usize,
    u_pitch: usize,
    v_offset: usize,
    v_pitch: usize,
) -> Result<DecodedPicture, String> {
    let chroma_w = if spec.subsampling_x {
        width.div_ceil(2)
    } else {
        width
    };
    let chroma_h = if spec.subsampling_y {
        height.div_ceil(2)
    } else {
        height
    };
    let bps = spec.bytes_per_sample;
    let y_row_bytes = width
        .checked_mul(bps)
        .ok_or_else(|| "3-plane luma row overflow".to_string())?;
    let c_row_bytes = chroma_w
        .checked_mul(bps)
        .ok_or_else(|| "3-plane chroma row overflow".to_string())?;
    if y_pitch < y_row_bytes || u_pitch < c_row_bytes || v_pitch < c_row_bytes {
        return Err(format!(
            "Invalid 3-plane pitch: y={y_pitch}, u={u_pitch}, v={v_pitch}"
        ));
    }
    let check_end = |off: usize, rows: usize, pitch: usize, row_b: usize| -> Result<usize, String> {
        let end = off
            .checked_add(rows.saturating_sub(1).saturating_mul(pitch))
            .and_then(|v| v.checked_add(if rows > 0 { row_b } else { 0 }))
            .ok_or_else(|| "3-plane bounds overflow".to_string())?;
        if end > buf.len() {
            return Err(format!("3-plane buffer too small: len={}, end={end}", buf.len()));
        }
        Ok(end)
    };
    let _ = check_end(y_offset, height, y_pitch, y_row_bytes)?;
    let _ = check_end(u_offset, chroma_h, u_pitch, c_row_bytes)?;
    let _ = check_end(v_offset, chroma_h, v_pitch, c_row_bytes)?;

    let luma_len = width
        .checked_mul(height)
        .ok_or_else(|| "3-plane luma output overflow".to_string())?;
    let chroma_len = chroma_w
        .checked_mul(chroma_h)
        .ok_or_else(|| "3-plane chroma output overflow".to_string())?;
    let mut y = try_alloc_vec(luma_len, 0u8, "3-plane Y")?;
    let mut u = try_alloc_vec(chroma_len, 0u8, "3-plane U")?;
    let mut v = try_alloc_vec(chroma_len, 0u8, "3-plane V")?;
    let (mut y16, mut u16_plane, mut v16_plane) = if spec.bit_depth > 8 {
        (
            try_alloc_vec(luma_len, 0u16, "3-plane native Y16")?,
            try_alloc_vec(chroma_len, 0u16, "3-plane native U16")?,
            try_alloc_vec(chroma_len, 0u16, "3-plane native V16")?,
        )
    } else {
        (Vec::new(), Vec::new(), Vec::new())
    };
    let max_val = if spec.bit_depth >= 16 {
        u16::MAX
    } else {
        (1u16 << spec.bit_depth) - 1
    };

    if spec.bit_depth == 8 {
        for row in 0..height {
            let s = y_offset + row * y_pitch;
            y[row * width..(row + 1) * width].copy_from_slice(&buf[s..s + width]);
        }
        for row in 0..chroma_h {
            let su = u_offset + row * u_pitch;
            let sv = v_offset + row * v_pitch;
            u[row * chroma_w..(row + 1) * chroma_w].copy_from_slice(&buf[su..su + chroma_w]);
            v[row * chroma_w..(row + 1) * chroma_w].copy_from_slice(&buf[sv..sv + chroma_w]);
        }
    } else {
        for row in 0..height {
            let s = y_offset + row * y_pitch;
            let d = row * width;
            for col in 0..width {
                let p = s + col * 2;
                let val = (u16::from_le_bytes([buf[p], buf[p + 1]]) >> spec.msb_shift).min(max_val);
                y16[d + col] = val;
                y[d + col] = downshift_native_to_8(val, spec.bit_depth);
            }
        }
        for row in 0..chroma_h {
            let su = u_offset + row * u_pitch;
            let sv = v_offset + row * v_pitch;
            let d = row * chroma_w;
            for col in 0..chroma_w {
                let pu = su + col * 2;
                let pv = sv + col * 2;
                let vu = (u16::from_le_bytes([buf[pu], buf[pu + 1]]) >> spec.msb_shift).min(max_val);
                let vv = (u16::from_le_bytes([buf[pv], buf[pv + 1]]) >> spec.msb_shift).min(max_val);
                u16_plane[d + col] = vu;
                v16_plane[d + col] = vv;
                u[d + col] = downshift_native_to_8(vu, spec.bit_depth);
                v[d + col] = downshift_native_to_8(vv, spec.bit_depth);
            }
        }
    }

    Ok(DecodedPicture {
        width: width as u32,
        height: height as u32,
        bit_depth: spec.bit_depth,
        subsampling_x: spec.subsampling_x,
        subsampling_y: spec.subsampling_y,
        mono_chrome: false,
        y,
        u,
        v,
        y16,
        u16_plane,
        v16_plane,
    })
}

/// Unpack a monochrome (`R8` / `R10X6` / `R12X4`) Vulkan staging buffer into a
/// [`DecodedPicture`] preserving native bit depth.
pub fn unpack_mono_to_yuv(
    buf: &[u8],
    width: usize,
    height: usize,
    spec: VulkanDecodeFormatSpec,
    y_offset: usize,
    y_pitch: usize,
) -> Result<DecodedPicture, String> {
    let bps = spec.bytes_per_sample;
    let y_row_bytes = width
        .checked_mul(bps)
        .ok_or_else(|| "Monochrome luma row overflow".to_string())?;
    if y_pitch < y_row_bytes {
        return Err(format!("Invalid monochrome pitch: y_pitch={y_pitch} (min {y_row_bytes})"));
    }
    let y_end = y_offset
        .checked_add(height.saturating_sub(1).saturating_mul(y_pitch))
        .and_then(|v| v.checked_add(if height > 0 { y_row_bytes } else { 0 }))
        .ok_or_else(|| "Monochrome luma bounds overflow".to_string())?;
    if y_end > buf.len() {
        return Err(format!(
            "Monochrome buffer too small: len={}, y_end={y_end}",
            buf.len()
        ));
    }
    let luma_len = width
        .checked_mul(height)
        .ok_or_else(|| "Monochrome luma output overflow".to_string())?;
    let mut y = try_alloc_vec(luma_len, 0u8, "Monochrome Y")?;
    let mut y16 = if spec.bit_depth > 8 {
        try_alloc_vec(luma_len, 0u16, "Monochrome native Y16")?
    } else {
        Vec::new()
    };
    let max_val = if spec.bit_depth >= 16 {
        u16::MAX
    } else {
        (1u16 << spec.bit_depth) - 1
    };
    if spec.bit_depth == 8 {
        for row in 0..height {
            let s = y_offset + row * y_pitch;
            y[row * width..(row + 1) * width].copy_from_slice(&buf[s..s + width]);
        }
    } else {
        for row in 0..height {
            let s = y_offset + row * y_pitch;
            let d = row * width;
            for col in 0..width {
                let p = s + col * 2;
                let val = (u16::from_le_bytes([buf[p], buf[p + 1]]) >> spec.msb_shift).min(max_val);
                y16[d + col] = val;
                y[d + col] = downshift_native_to_8(val, spec.bit_depth);
            }
        }
    }
    Ok(DecodedPicture {
        width: width as u32,
        height: height as u32,
        bit_depth: spec.bit_depth,
        subsampling_x: false,
        subsampling_y: false,
        mono_chrome: true,
        y,
        u: Vec::new(),
        v: Vec::new(),
        y16,
        u16_plane: Vec::new(),
        v16_plane: Vec::new(),
    })
}

#[cfg(target_os = "linux")]
mod linux_impl {
    pub mod decode;
    use super::*;
    use crate::media_linux::{PixelFormat, VideoCodec};
    use std::ffi::{c_char, c_void, CString};
    use std::ptr::{null, null_mut};

    type P = *mut c_void;

    #[link(name = "dl")]
    extern "C" {
        fn dlopen(n: *const c_char, f: i32) -> P;
        fn dlsym(lib: P, n: *const u8) -> P;
    }

    fn vk_open() -> Option<P> {
        let name = CString::new("libvulkan.so.1").ok()?;
        let h = unsafe { dlopen(name.as_ptr(), 2) };
        (!h.is_null()).then_some(h)
    }

    fn vk_sym(lib: P, name: &str) -> Option<P> {
        let c = CString::new(name).ok()?;
        let p = unsafe { dlsym(lib, c.as_ptr().cast()) };
        (!p.is_null()).then_some(p)
    }

    /// Evaluate explicit environment overrides that disable Vulkan probing.
    pub(crate) fn vulkan_disabled_reason(
        vk_icd_filenames: Option<&str>,
        vk_driver_files: Option<&str>,
        cuda_visible_devices: Option<&str>,
        libva_drivers_path: Option<&str>,
    ) -> Option<String> {
        for (key, value) in [
            ("VK_ICD_FILENAMES", vk_icd_filenames),
            ("VK_DRIVER_FILES", vk_driver_files),
        ] {
            if let Some(raw) = value {
                let trimmed = raw.trim();
                if trimmed.is_empty()
                    || !trimmed
                        .split(':')
                        .filter(|part| !part.is_empty())
                        .any(|entry| std::path::Path::new(entry).exists())
                {
                    return Some(format!("Vulkan Video disabled by {key}"));
                }
            }
        }
        let cuda_disabled = cuda_visible_devices
            .is_some_and(|v| v.trim().is_empty() || v.trim() == "-1");
        let vaapi_disabled = libva_drivers_path.is_some_and(|raw| {
            let trimmed = raw.trim();
            !trimmed.is_empty()
                && !trimmed
                    .split(':')
                    .filter(|part| !part.is_empty())
                    .any(|dir| std::path::Path::new(dir).is_dir())
        });
        if cuda_disabled && vaapi_disabled {
            return Some("Vulkan Video disabled in CPU-only environment".into());
        }
        None
    }

    /// Whether the current process environment disables Vulkan hardware probing.
    pub(crate) fn vulkan_disabled_by_env() -> Option<String> {
        let vk_icd = std::env::var("VK_ICD_FILENAMES").ok();
        let vk_driver = std::env::var("VK_DRIVER_FILES").ok();
        let cuda_visible = std::env::var("CUDA_VISIBLE_DEVICES").ok();
        let libva_drivers = std::env::var("LIBVA_DRIVERS_PATH").ok();
        vulkan_disabled_reason(
            vk_icd.as_deref(),
            vk_driver.as_deref(),
            cuda_visible.as_deref(),
            libva_drivers.as_deref(),
        )
    }

    /// Process-wide shared Vulkan 1.3 `VkInstance`.
    ///
    /// Per the Vulkan 1.3 specification (Section 3.6 "Threading Behavior"), an
    /// initialized `VkInstance` is externally immutable and may be shared
    /// across threads for `vkGetInstanceProcAddr`, physical-device queries,
    /// and `vkCreateDevice`. Retaining one lazily created instance on a
    /// persistent loader thread avoids NVIDIA's `libGLX_nvidia.so.0` ICD
    /// teardown race where `vkDestroyInstance` frees driver state still
    /// referenced by exiting threads' pthread TSD destructors
    /// (`__nptl_deallocate_tsd`), which otherwise triggers SIGSEGV.
    #[derive(Clone, Copy)]
    pub(crate) struct SharedVulkanInstance {
        pub(crate) instance: P,
        pub(crate) get_inst: FnGetInstProc,
    }

    // SAFETY: `VkInstance` and `vkGetInstanceProcAddr` are valid for the
    // lifetime of the process once created and never destroyed mid-process.
    unsafe impl Send for SharedVulkanInstance {}
    unsafe impl Sync for SharedVulkanInstance {}

    type VulkanTask = Box<dyn FnOnce() + Send + 'static>;

    fn vulkan_worker_sender() -> &'static std::sync::mpsc::Sender<VulkanTask> {
        static SENDER: std::sync::OnceLock<std::sync::mpsc::Sender<VulkanTask>> =
            std::sync::OnceLock::new();
        SENDER.get_or_init(|| {
            let (tx, rx) = std::sync::mpsc::channel::<VulkanTask>();
            let _ = std::thread::Builder::new()
                .name("disc-vulkan-loader".into())
                .spawn(move || {
                    while let Ok(task) = rx.recv() {
                        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(task));
                    }
                });
            tx
        })
    }

    /// Run a Vulkan loader / physical-device probe on the persistent Vulkan
    /// thread so ephemeral caller threads never register `libGLX_nvidia.so.0`
    /// pthread TSD destructors and concurrent loader calls stay serialized.
    pub(crate) fn run_on_vulkan_thread<T: Send + 'static>(
        f: impl FnOnce() -> T + Send + 'static,
    ) -> Option<T> {
        let (reply_tx, reply_rx) = std::sync::mpsc::channel::<T>();
        let job: VulkanTask = Box::new(move || {
            let out = f();
            let _ = reply_tx.send(out);
        });
        vulkan_worker_sender().send(job).ok()?;
        reply_rx.recv().ok()
    }

    static SHARED_VK_INSTANCE: std::sync::Mutex<Option<SharedVulkanInstance>> =
        std::sync::Mutex::new(None);
    static VULKAN_PROBE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Serialize Vulkan physical-device enumeration and `vkCreateDevice`
    /// against concurrent Vulkan ICD initialization.
    pub(crate) fn vulkan_probe_lock() -> std::sync::MutexGuard<'static, ()> {
        VULKAN_PROBE_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Initialize or retrieve the shared `VkInstance` while already running on
    /// the persistent `disc-vulkan-loader` thread.
    pub(crate) fn shared_vk_instance_on_thread() -> Result<SharedVulkanInstance, String> {
        if let Some(shared) = *SHARED_VK_INSTANCE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
        {
            return Ok(shared);
        }
        let lib = vk_open().ok_or("libvulkan.so.1 not present")?;
        let get_inst_sym =
            vk_sym(lib, "vkGetInstanceProcAddr").ok_or("Missing vkGetInstanceProcAddr")?;
        let create_inst_sym =
            vk_sym(lib, "vkCreateInstance").ok_or("Missing vkCreateInstance")?;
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
        let shared = SharedVulkanInstance { instance, get_inst };
        *SHARED_VK_INSTANCE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(shared);
        Ok(shared)
    }

    /// Retrieve the shared `VkInstance`, creating it lazily on the persistent
    /// Vulkan loader thread if it has not been initialized yet.
    pub(crate) fn shared_vk_instance() -> Result<SharedVulkanInstance, String> {
        if let Some(shared) = *SHARED_VK_INSTANCE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
        {
            return Ok(shared);
        }
        run_on_vulkan_thread(shared_vk_instance_on_thread)
            .unwrap_or_else(|| Err("Vulkan loader worker unavailable".into()))
    }

    #[repr(C)]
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
    struct VkDeviceQueueCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        queue_family_index: u32,
        queue_count: u32,
        p_queue_priorities: *const f32,
    }

    #[repr(C)]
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
    struct VkPhysicalDeviceMemoryProperties {
        memory_type_count: u32,
        memory_types: [(u32, u32); 32],
        memory_heap_count: u32,
        memory_heaps: [(u64, u32); 16],
    }

    #[repr(C)]
    struct VkVideoCapabilitiesKHR {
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
    struct VkVideoSessionCreateInfoKHR {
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
    struct VkVideoSessionMemoryRequirementsKHR {
        s_type: u32,
        p_next: *mut c_void,
        memory_bind_index: u32,
        memory_requirements: VkMemoryRequirements,
    }

    #[repr(C)]
    struct VkBindVideoSessionMemoryInfoKHR {
        s_type: u32,
        p_next: *const c_void,
        memory_bind_index: u32,
        memory: u64,
        memory_offset: u64,
        memory_size: u64,
    }

    #[repr(C)]
    struct VkVideoSessionParametersCreateInfoKHR {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        video_session_parameters_template: u64,
        video_session: u64,
    }

    #[repr(C)]
    struct VkMemoryAllocateInfo {
        s_type: u32,
        p_next: *const c_void,
        allocation_size: u64,
        memory_type_index: u32,
    }

    #[repr(C)]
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
    struct VkImageSubresource {
        aspect_mask: u32,
        mip_level: u32,
        array_layer: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkSubresourceLayout {
        offset: u64,
        size: u64,
        row_pitch: u64,
        array_pitch: u64,
        depth_pitch: u64,
    }

    #[repr(C)]
    struct VkImageViewCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        image: u64,
        view_type: u32,
        format: u32,
        components: [u32; 4],
        subresource_range: VkImageSubresourceRange,
    }

    #[repr(C)]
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
    struct VkCommandPoolCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        queue_family_index: u32,
    }

    #[repr(C)]
    struct VkCommandBufferAllocateInfo {
        s_type: u32,
        p_next: *const c_void,
        command_pool: u64,
        level: u32,
        command_buffer_count: u32,
    }

    #[repr(C)]
    struct VkCommandBufferBeginInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        p_inheritance_info: *const c_void,
    }

    #[repr(C)]
    struct VkFenceCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
    }

    #[repr(C)]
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
    struct VkQueryPoolVideoEncodeFeedbackCreateInfoKHR {
        s_type: u32,
        p_next: *const c_void,
        encode_feedback_flags: u32,
    }

    #[repr(C)]
    struct VkQueryPoolCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        query_type: u32,
        query_count: u32,
        pipeline_statistics: u32,
    }

    #[repr(C)]
    struct VkVideoProfileListInfoKHR {
        s_type: u32,
        p_next: *const c_void,
        profile_count: u32,
        p_profiles: *const VkVideoProfileInfoKHR,
    }

    type FnGetInstProc = unsafe extern "C" fn(P, *const c_char) -> P;
    type FnGetDevProc = unsafe extern "C" fn(P, *const c_char) -> P;
    type FnCreateInstance = unsafe extern "C" fn(*const VkInstanceCreateInfo, P, *mut P) -> i32;
    type FnEnumPhysDevs = unsafe extern "C" fn(P, *mut u32, *mut P) -> i32;
    type FnEnumDevExts =
        unsafe extern "C" fn(P, *const c_char, *mut u32, *mut VkExtensionProperties) -> i32;
    type FnGetQueueFamilies =
        unsafe extern "C" fn(P, *mut u32, *mut VkQueueFamilyProperties);
    type FnGetQueueFamilies2 =
        unsafe extern "C" fn(P, *mut u32, *mut VkQueueFamilyProperties2KHR);
    type FnGetPhysDevProps = unsafe extern "C" fn(P, *mut c_void);
    type FnGetPhysDevProps2 = unsafe extern "C" fn(P, *mut c_void);
    type FnGetMemProps = unsafe extern "C" fn(P, *mut VkPhysicalDeviceMemoryProperties);
    type FnGetVideoCaps =
        unsafe extern "C" fn(P, *const VkVideoProfileInfoKHR, *mut VkVideoCapabilitiesKHR) -> i32;
    type FnGetVideoFormatProps = unsafe extern "C" fn(
        P,
        *const VkPhysicalDeviceVideoFormatInfoKHR,
        *mut u32,
        *mut VkVideoFormatPropertiesKHR,
    ) -> i32;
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
    type FnCreateSemaphore =
        unsafe extern "C" fn(P, *const VkSemaphoreCreateInfo, P, *mut u64) -> i32;
    type FnDestroySemaphore = unsafe extern "C" fn(P, u64, P);
    type FnQueueSubmit = unsafe extern "C" fn(P, u32, *const VkSubmitInfo, u64) -> i32;
    type FnQueueSubmit2 = unsafe extern "C" fn(P, u32, *const VkSubmitInfo2, u64) -> i32;
    type FnCreateBuffer = unsafe extern "C" fn(P, *const VkBufferCreateInfo, P, *mut u64) -> i32;
    type FnDestroyBuffer = unsafe extern "C" fn(P, u64, P);
    type FnGetBufMemReqs = unsafe extern "C" fn(P, u64, *mut VkMemoryRequirements);
    type FnBindBufMem = unsafe extern "C" fn(P, u64, u64, u64) -> i32;
    type FnCreateImage = unsafe extern "C" fn(P, *const VkImageCreateInfo, P, *mut u64) -> i32;
    type FnDestroyImage = unsafe extern "C" fn(P, u64, P);
    type FnGetImgMemReqs = unsafe extern "C" fn(P, u64, *mut VkMemoryRequirements);
    type FnBindImgMem = unsafe extern "C" fn(P, u64, u64, u64) -> i32;
    type FnGetImgSubresLayout =
        unsafe extern "C" fn(P, u64, *const VkImageSubresource, *mut VkSubresourceLayout);
    type FnCreateImageView =
        unsafe extern "C" fn(P, *const VkImageViewCreateInfo, P, *mut u64) -> i32;
    type FnDestroyImageView = unsafe extern "C" fn(P, u64, P);
    type FnAllocMem = unsafe extern "C" fn(P, *const VkMemoryAllocateInfo, P, *mut u64) -> i32;
    type FnFreeMem = unsafe extern "C" fn(P, u64, P);
    type FnMapMem = unsafe extern "C" fn(P, u64, u64, u64, u32, *mut P) -> i32;
    type FnUnmapMem = unsafe extern "C" fn(P, u64);
    type FnCreateQueryPool =
        unsafe extern "C" fn(P, *const VkQueryPoolCreateInfo, P, *mut u64) -> i32;
    type FnDestroyQueryPool = unsafe extern "C" fn(P, u64, P);
    type FnGetQueryResults =
        unsafe extern "C" fn(P, u64, u32, u32, usize, P, u64, u32) -> i32;
    type FnCmdResetQueryPool = unsafe extern "C" fn(P, u64, u32, u32);
    type FnCmdBeginQuery = unsafe extern "C" fn(P, u64, u32, u32);
    type FnCmdEndQuery = unsafe extern "C" fn(P, u64, u32);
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
    type FnCmdPipelineBarrier2 = unsafe extern "C" fn(P, *const VkDependencyInfo);
    type FnCmdCopyImageToBuffer =
        unsafe extern "C" fn(P, u64, u32, u64, u32, *const VkBufferImageCopy);
    type FnCreateVideoSession =
        unsafe extern "C" fn(P, *const VkVideoSessionCreateInfoKHR, P, *mut u64) -> i32;
    type FnDestroyVideoSession = unsafe extern "C" fn(P, u64, P);
    type FnGetVideoMemReqs =
        unsafe extern "C" fn(P, u64, *mut u32, *mut VkVideoSessionMemoryRequirementsKHR) -> i32;
    type FnBindVideoMem =
        unsafe extern "C" fn(P, u64, u32, *const VkBindVideoSessionMemoryInfoKHR) -> i32;
    type FnCreateVideoParams =
        unsafe extern "C" fn(P, *const VkVideoSessionParametersCreateInfoKHR, P, *mut u64) -> i32;
    type FnDestroyVideoParams = unsafe extern "C" fn(P, u64, P);
    type FnCmdBeginVideo = unsafe extern "C" fn(P, *const VkVideoBeginCodingInfoKHR);
    type FnCmdEndVideo = unsafe extern "C" fn(P, *const VkVideoEndCodingInfoKHR);
    type FnCmdControlVideo = unsafe extern "C" fn(P, *const VkVideoCodingControlInfoKHR);
    type FnCmdEncodeVideo = unsafe extern "C" fn(P, *const VkVideoEncodeInfoKHR);
    type FnCmdDecodeVideo = unsafe extern "C" fn(P, *const decode::VkVideoDecodeInfoKHR);
    type FnGetEncodedSessionParams = unsafe extern "C" fn(
        P,
        *const VkVideoEncodeSessionParametersGetInfoKHR,
        *const VkVideoEncodeSessionParametersFeedbackInfoKHR,
        *mut usize,
        *mut std::ffi::c_void,
    ) -> i32;
    struct VkFns {
        destroy_device: FnDestroyDevice,
        destroy_cmd_pool: FnDestroyCmdPool,
        reset_cmd_buf: FnResetCmdBuf,
        begin_cmd_buf: FnBeginCmdBuf,
        end_cmd_buf: FnEndCmdBuf,
        destroy_fence: FnDestroyFence,
        reset_fences: FnResetFences,
        wait_for_fences: FnWaitForFences,
        queue_submit: FnQueueSubmit,
        destroy_buffer: FnDestroyBuffer,
        destroy_image: FnDestroyImage,
        destroy_image_view: FnDestroyImageView,
        free_mem: FnFreeMem,
        map_mem: FnMapMem,
        unmap_mem: FnUnmapMem,
        destroy_query_pool: FnDestroyQueryPool,
        get_query_results: FnGetQueryResults,
        cmd_reset_query_pool: FnCmdResetQueryPool,
        cmd_begin_query: FnCmdBeginQuery,
        cmd_end_query: FnCmdEndQuery,
        cmd_pipeline_barrier: FnCmdPipelineBarrier,
        destroy_video_session: FnDestroyVideoSession,
        destroy_video_params: FnDestroyVideoParams,
        cmd_begin_video: FnCmdBeginVideo,
        cmd_end_video: FnCmdEndVideo,
        cmd_control_video: FnCmdControlVideo,
        cmd_encode_video: FnCmdEncodeVideo,
    }

    fn find_memory_type(
        props: &VkPhysicalDeviceMemoryProperties,
        type_bits: u32,
        required_flags: u32,
    ) -> Option<u32> {
        for i in 0..props.memory_type_count.min(32) {
            if (type_bits & (1u32 << i)) != 0
                && (props.memory_types[i as usize].0 & required_flags) == required_flags
            {
                return Some(i);
            }
        }
        None
    }

    /// Live cross-vendor Linux Vulkan Video (`VK_KHR_video_encode_h264` /
    /// `VK_KHR_video_encode_h265`) hardware encoder for NVIDIA, AMD Mesa RADV,
    /// and Intel Mesa ANV GPUs.
    pub struct VulkanVideoLiveEncoder {
        fns: VkFns,
        device: P,
        queue: P,
        cmd_pool: u64,
        cmd_buf: P,
        fence: u64,
        query_pool: u64,
        session: u64,
        session_params: u64,
        session_mems: Vec<u64>,
        src_img: u64,
        src_mem: u64,
        src_view: u64,
        src_y_offset: usize,
        src_y_pitch: usize,
        src_uv_offset: usize,
        src_uv_pitch: usize,
        dpb_imgs: [u64; 2],
        dpb_mems: [u64; 2],
        dpb_views: [u64; 2],
        dst_buf: u64,
        dst_mem: u64,
        dst_size: u64,
        codec: VideoCodec,
        pixel_format: PixelFormat,
        width: u32,
        height: u32,
        fps: u32,
        bitrate_bps: u64,
        gop_frames: u32,
        frame_idx: u32,
        dpb_slot: usize,
        session_initialized: bool,
        bitrate_dirty: bool,
        src_layout_ready: bool,
        dpb_layout_ready: [bool; 2],
        packer: crate::h264_annexb::LiveBitstreamPacker,
        /// The AV1 sequence header the driver codes against, written in front
        /// of the frames the driver emits.
        av1_sequence_obu: Option<Vec<u8>>,
        /// The order hint the next AV1 frame carries.
        av1_order_hint: u32,
    }

    // SAFETY: Vulkan Video session, command buffer, and mapped resources are exclusively owned by one encoder thread.
    unsafe impl Send for VulkanVideoLiveEncoder {}

    impl VulkanVideoLiveEncoder {
        pub fn open_codec(
            codec: VideoCodec,
            pixel_format: PixelFormat,
            width: u32,
            height: u32,
            fps: u32,
            bitrate_kbps: u32,
            gop_frames: u32,
        ) -> Result<Self, String> {
            if width < 16 || height < 16 || width % 2 != 0 || height % 2 != 0 {
                return Err(format!("Invalid Vulkan Video dimensions: {width}x{height}"));
            }
            if let Some(reason) = vulkan_disabled_by_env() {
                return Err(reason);
            }
            let shared = shared_vk_instance()?;
            let _probe_guard = vulkan_probe_lock();
            let instance = shared.instance;
            let get_inst = shared.get_inst;

            macro_rules! inst_fn {
                ($name:literal, $ty:ty) => {{
                    let cname = CString::new($name).unwrap();
                    let p = unsafe { get_inst(instance, cname.as_ptr()) };
                    if p.is_null() {
                        return Err(format!("Missing Vulkan instance symbol {}", $name));
                    }
                    unsafe { std::mem::transmute::<P, $ty>(p) }
                }};
            }
            let enum_phys: FnEnumPhysDevs = inst_fn!("vkEnumeratePhysicalDevices", FnEnumPhysDevs);
            let enum_dev_exts: FnEnumDevExts =
                inst_fn!("vkEnumerateDeviceExtensionProperties", FnEnumDevExts);
            let get_qf: FnGetQueueFamilies =
                inst_fn!("vkGetPhysicalDeviceQueueFamilyProperties", FnGetQueueFamilies);
            let get_mem_props: FnGetMemProps =
                inst_fn!("vkGetPhysicalDeviceMemoryProperties", FnGetMemProps);
            let create_device: FnCreateDevice = inst_fn!("vkCreateDevice", FnCreateDevice);
            let get_dev_proc: FnGetDevProc = inst_fn!("vkGetDeviceProcAddr", FnGetDevProc);
            let get_video_caps_p =
                unsafe { get_inst(instance, c"vkGetPhysicalDeviceVideoCapabilitiesKHR".as_ptr()) };
            if get_video_caps_p.is_null() {
                return Err("Vulkan driver does not expose VK_KHR_video_queue".into());
            }
            let get_video_caps: FnGetVideoCaps = unsafe { std::mem::transmute(get_video_caps_p) };

            let required_codec_ext = match codec {
                VideoCodec::H264 => "VK_KHR_video_encode_h264",
                VideoCodec::Hevc => "VK_KHR_video_encode_h265",
                VideoCodec::Av1 => "VK_KHR_video_encode_av1",
            };
            let (vk_fmt, bit_depth, _) =
                vulkan_pixel_format_spec(pixel_format == PixelFormat::P010);
            let codec_op = match codec {
                VideoCodec::H264 => VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR,
                VideoCodec::Hevc => VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR,
                VideoCodec::Av1 => VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR,
            };
            let h264_prof = VkVideoEncodeH264ProfileInfoKHR {
                s_type: VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_PROFILE_INFO_KHR,
                p_next: null(),
                std_profile_idc: 77, // Main
            };
            let h265_prof = VkVideoEncodeH265ProfileInfoKHR {
                s_type: VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_PROFILE_INFO_KHR,
                p_next: null(),
                std_profile_idc: if pixel_format == PixelFormat::P010 { 2 } else { 1 },
            };
            let av1_header = if codec == VideoCodec::Av1 {
                Some(av1::av1_sequence_header(
                    width,
                    height,
                    fps.max(1),
                    pixel_format == PixelFormat::P010,
                ))
            } else {
                None
            };
            let av1_prof = av1::VkVideoEncodeAV1ProfileInfoKHR {
                s_type: VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_PROFILE_INFO_KHR,
                p_next: null(),
                std_profile: av1::STD_VIDEO_AV1_PROFILE_MAIN,
            };
            let profile = VkVideoProfileInfoKHR {
                s_type: VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR,
                p_next: match codec {
                    VideoCodec::H264 => {
                        (&h264_prof as *const VkVideoEncodeH264ProfileInfoKHR).cast()
                    }
                    VideoCodec::Hevc => {
                        (&h265_prof as *const VkVideoEncodeH265ProfileInfoKHR).cast()
                    }
                    VideoCodec::Av1 => {
                        (&av1_prof as *const av1::VkVideoEncodeAV1ProfileInfoKHR).cast()
                    }
                },
                video_codec_operation: codec_op,
                chroma_subsampling: VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR,
                luma_bit_depth: bit_depth,
                chroma_bit_depth: bit_depth,
            };

            let mut dev_count = 0u32;
            let _ = unsafe { enum_phys(instance, &mut dev_count, null_mut()) };
            if dev_count == 0 {
                return Err("No Vulkan physical devices available".into());
            }
            let mut phys_devs = vec![null_mut(); dev_count as usize];
            if unsafe { enum_phys(instance, &mut dev_count, phys_devs.as_mut_ptr()) } != VK_SUCCESS {
                return Err("vkEnumeratePhysicalDevices failed".into());
            }

            let mut chosen: Option<(P, u32, VkVideoCapabilitiesKHR)> = None;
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
                if unsafe { enum_dev_exts(pd, null(), &mut ext_count, exts.as_mut_ptr()) }
                    != VK_SUCCESS
                {
                    continue;
                }
                let has_ext = |want: &str| {
                    exts.iter().any(|e| {
                        let end = e.extension_name.iter().position(|&b| b == 0).unwrap_or(256);
                        std::str::from_utf8(&e.extension_name[..end]).ok() == Some(want)
                    })
                };
                if !has_ext("VK_KHR_video_queue")
                    || !has_ext("VK_KHR_video_encode_queue")
                    || !has_ext(required_codec_ext)
                {
                    continue;
                }

                let mut qf_count = 0u32;
                unsafe { get_qf(pd, &mut qf_count, null_mut()) };
                let mut qfs = vec![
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
                    qf_count as usize
                ];
                unsafe { get_qf(pd, &mut qf_count, qfs.as_mut_ptr()) };
                let Some(q_idx) = qfs
                    .iter()
                    .position(|q| (q.queue_flags & VK_QUEUE_VIDEO_ENCODE_BIT_KHR) != 0 && q.queue_count > 0)
                else {
                    continue;
                };

                let mut h264_enc_caps: VkVideoEncodeH264CapabilitiesKHR = unsafe { std::mem::zeroed() };
                h264_enc_caps.s_type = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_CAPABILITIES_KHR;
                let mut h265_enc_caps: VkVideoEncodeH265CapabilitiesKHR = unsafe { std::mem::zeroed() };
                h265_enc_caps.s_type = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_CAPABILITIES_KHR;
                let mut av1_enc_caps: av1::VkVideoEncodeAV1CapabilitiesKHR = unsafe { std::mem::zeroed() };
                av1_enc_caps.s_type = VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_CAPABILITIES_KHR;
                let mut enc_caps: VkVideoEncodeCapabilitiesKHR = unsafe { std::mem::zeroed() };
                enc_caps.s_type = VK_STRUCTURE_TYPE_VIDEO_ENCODE_CAPABILITIES_KHR;
                enc_caps.p_next = match codec {
                    VideoCodec::H264 => (&mut h264_enc_caps as *mut VkVideoEncodeH264CapabilitiesKHR).cast(),
                    VideoCodec::Hevc => (&mut h265_enc_caps as *mut VkVideoEncodeH265CapabilitiesKHR).cast(),
                    VideoCodec::Av1 => (&mut av1_enc_caps as *mut av1::VkVideoEncodeAV1CapabilitiesKHR).cast(),
                };
                let mut caps: VkVideoCapabilitiesKHR = unsafe { std::mem::zeroed() };
                caps.s_type = VK_STRUCTURE_TYPE_VIDEO_CAPABILITIES_KHR;
                caps.p_next = (&mut enc_caps as *mut VkVideoEncodeCapabilitiesKHR).cast();
                if unsafe { get_video_caps(pd, &profile, &mut caps) } != VK_SUCCESS {
                    continue;
                }
                if width < caps.min_coded_extent.width
                    || height < caps.min_coded_extent.height
                    || (caps.max_coded_extent.width > 0 && width > caps.max_coded_extent.width)
                    || (caps.max_coded_extent.height > 0 && height > caps.max_coded_extent.height)
                {
                    continue;
                }
                chosen = Some((pd, q_idx as u32, caps));
                break;
            }

            let Some((phys_dev, q_family, caps)) = chosen else {
                return Err(format!(
                    "No Vulkan physical device supports {required_codec_ext} ({pixel_format:?})"
                ));
            };

            let mut mem_props: VkPhysicalDeviceMemoryProperties = unsafe { std::mem::zeroed() };
            unsafe { get_mem_props(phys_dev, &mut mem_props) };

            let q_prio = 1.0f32;
            let q_ci = VkDeviceQueueCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                p_next: null(),
                flags: 0,
                queue_family_index: q_family,
                queue_count: 1,
                p_queue_priorities: &q_prio,
            };
            let ext0 = CString::new("VK_KHR_video_queue").unwrap();
            let ext1 = CString::new("VK_KHR_video_encode_queue").unwrap();
            let ext2 = CString::new(required_codec_ext).unwrap();
            let dev_exts = [ext0.as_ptr(), ext1.as_ptr(), ext2.as_ptr()];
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
                return Err("vkCreateDevice for Vulkan Video failed".into());
            }
            drop(_probe_guard);

            macro_rules! dev_fn {
                ($name:literal, $ty:ty) => {{
                    let cname = CString::new($name).unwrap();
                    let p = unsafe { get_dev_proc(device, cname.as_ptr()) };
                    if p.is_null() {
                        unsafe {
                            let d: FnDestroyDevice =
                                std::mem::transmute(get_dev_proc(device, c"vkDestroyDevice".as_ptr()));
                            d(device, null_mut());
                        }
                        return Err(format!("Missing Vulkan device symbol {}", $name));
                    }
                    unsafe { std::mem::transmute::<P, $ty>(p) }
                }};
            }

            let get_queue: FnGetDeviceQueue = dev_fn!("vkGetDeviceQueue", FnGetDeviceQueue);
            let create_cmd_pool: FnCreateCmdPool = dev_fn!("vkCreateCommandPool", FnCreateCmdPool);
            let alloc_cmd_bufs: FnAllocCmdBufs =
                dev_fn!("vkAllocateCommandBuffers", FnAllocCmdBufs);
            let create_fence: FnCreateFence = dev_fn!("vkCreateFence", FnCreateFence);
            let create_buffer: FnCreateBuffer = dev_fn!("vkCreateBuffer", FnCreateBuffer);
            let get_buf_reqs: FnGetBufMemReqs =
                dev_fn!("vkGetBufferMemoryRequirements", FnGetBufMemReqs);
            let bind_buf_mem: FnBindBufMem = dev_fn!("vkBindBufferMemory", FnBindBufMem);
            let create_image: FnCreateImage = dev_fn!("vkCreateImage", FnCreateImage);
            let get_img_reqs: FnGetImgMemReqs =
                dev_fn!("vkGetImageMemoryRequirements", FnGetImgMemReqs);
            let bind_img_mem: FnBindImgMem = dev_fn!("vkBindImageMemory", FnBindImgMem);
            let get_subres: FnGetImgSubresLayout =
                dev_fn!("vkGetImageSubresourceLayout", FnGetImgSubresLayout);
            let create_view: FnCreateImageView = dev_fn!("vkCreateImageView", FnCreateImageView);
            let alloc_mem: FnAllocMem = dev_fn!("vkAllocateMemory", FnAllocMem);
            let create_qp: FnCreateQueryPool = dev_fn!("vkCreateQueryPool", FnCreateQueryPool);
            let create_vs: FnCreateVideoSession =
                dev_fn!("vkCreateVideoSessionKHR", FnCreateVideoSession);
            let get_vs_reqs: FnGetVideoMemReqs =
                dev_fn!("vkGetVideoSessionMemoryRequirementsKHR", FnGetVideoMemReqs);
            let bind_vs_mem: FnBindVideoMem =
                dev_fn!("vkBindVideoSessionMemoryKHR", FnBindVideoMem);
            let create_vsp: FnCreateVideoParams =
                dev_fn!("vkCreateVideoSessionParametersKHR", FnCreateVideoParams);

            let fns = VkFns {
                destroy_device: dev_fn!("vkDestroyDevice", FnDestroyDevice),
                destroy_cmd_pool: dev_fn!("vkDestroyCommandPool", FnDestroyCmdPool),
                reset_cmd_buf: dev_fn!("vkResetCommandBuffer", FnResetCmdBuf),
                begin_cmd_buf: dev_fn!("vkBeginCommandBuffer", FnBeginCmdBuf),
                end_cmd_buf: dev_fn!("vkEndCommandBuffer", FnEndCmdBuf),
                destroy_fence: dev_fn!("vkDestroyFence", FnDestroyFence),
                reset_fences: dev_fn!("vkResetFences", FnResetFences),
                wait_for_fences: dev_fn!("vkWaitForFences", FnWaitForFences),
                queue_submit: dev_fn!("vkQueueSubmit", FnQueueSubmit),
                destroy_buffer: dev_fn!("vkDestroyBuffer", FnDestroyBuffer),
                destroy_image: dev_fn!("vkDestroyImage", FnDestroyImage),
                destroy_image_view: dev_fn!("vkDestroyImageView", FnDestroyImageView),
                free_mem: dev_fn!("vkFreeMemory", FnFreeMem),
                map_mem: dev_fn!("vkMapMemory", FnMapMem),
                unmap_mem: dev_fn!("vkUnmapMemory", FnUnmapMem),
                destroy_query_pool: dev_fn!("vkDestroyQueryPool", FnDestroyQueryPool),
                get_query_results: dev_fn!("vkGetQueryPoolResults", FnGetQueryResults),
                cmd_reset_query_pool: dev_fn!("vkCmdResetQueryPool", FnCmdResetQueryPool),
                cmd_begin_query: dev_fn!("vkCmdBeginQuery", FnCmdBeginQuery),
                cmd_end_query: dev_fn!("vkCmdEndQuery", FnCmdEndQuery),
                cmd_pipeline_barrier: dev_fn!("vkCmdPipelineBarrier", FnCmdPipelineBarrier),
                destroy_video_session: dev_fn!("vkDestroyVideoSessionKHR", FnDestroyVideoSession),
                destroy_video_params: dev_fn!(
                    "vkDestroyVideoSessionParametersKHR",
                    FnDestroyVideoParams
                ),
                cmd_begin_video: dev_fn!("vkCmdBeginVideoCodingKHR", FnCmdBeginVideo),
                cmd_end_video: dev_fn!("vkCmdEndVideoCodingKHR", FnCmdEndVideo),
                cmd_control_video: dev_fn!("vkCmdControlVideoCodingKHR", FnCmdControlVideo),
                cmd_encode_video: dev_fn!("vkCmdEncodeVideoKHR", FnCmdEncodeVideo),
            };

            let mut queue = null_mut();
            unsafe { get_queue(device, q_family, 0, &mut queue) };

            let mut enc = Self {
                fns,
                device,
                queue,
                cmd_pool: 0,
                cmd_buf: null_mut(),
                fence: 0,
                query_pool: 0,
                session: 0,
                session_params: 0,
                session_mems: Vec::new(),
                src_img: 0,
                src_mem: 0,
                src_view: 0,
                src_y_offset: 0,
                src_y_pitch: width as usize,
                src_uv_offset: (width as usize) * (height as usize),
                src_uv_pitch: width as usize,
                dpb_imgs: [0; 2],
                dpb_mems: [0; 2],
                dpb_views: [0; 2],
                dst_buf: 0,
                dst_mem: 0,
                dst_size: (u64::from(width) * u64::from(height) * 2).max(524_288),
                codec,
                pixel_format,
                width,
                height,
                fps: fps.max(1),
                bitrate_bps: crate::encode_settings::live_bitrate_bps_u64(bitrate_kbps),
                gop_frames: gop_frames.max(1),
                frame_idx: 0,
                dpb_slot: 0,
                session_initialized: false,
                bitrate_dirty: true,
                src_layout_ready: false,
                dpb_layout_ready: [false; 2],
                packer: crate::h264_annexb::LiveBitstreamPacker::new(match codec {
                    VideoCodec::H264 => crate::h264_annexb::LiveVideoCodec::H264,
                    VideoCodec::Hevc => crate::h264_annexb::LiveVideoCodec::Hevc,
                    VideoCodec::Av1 => crate::h264_annexb::LiveVideoCodec::Av1,
                }),
                av1_sequence_obu: av1_header.as_ref().map(|h| h.obu.clone()),
                av1_order_hint: 0,
            };

            // Create command pool, command buffer, fence, feedback query pool.
            let cp_ci = VkCommandPoolCreateInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                p_next: null(),
                flags: 0x02, // VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT
                queue_family_index: q_family,
            };
            if unsafe { create_cmd_pool(device, &cp_ci, null_mut(), &mut enc.cmd_pool) } != VK_SUCCESS {
                return Err("vkCreateCommandPool failed".into());
            }
            let cb_ai = VkCommandBufferAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                p_next: null(),
                command_pool: enc.cmd_pool,
                level: 0,
                command_buffer_count: 1,
            };
            if unsafe { alloc_cmd_bufs(device, &cb_ai, &mut enc.cmd_buf) } != VK_SUCCESS {
                return Err("vkAllocateCommandBuffers failed".into());
            }
            let f_ci = VkFenceCreateInfo {
                s_type: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
                p_next: null(),
                flags: 0,
            };
            if unsafe { create_fence(device, &f_ci, null_mut(), &mut enc.fence) } != VK_SUCCESS {
                return Err("vkCreateFence failed".into());
            }
            let fb_ci = VkQueryPoolVideoEncodeFeedbackCreateInfoKHR {
                s_type: VK_STRUCTURE_TYPE_QUERY_POOL_VIDEO_ENCODE_FEEDBACK_CREATE_INFO_KHR,
                p_next: (&profile as *const VkVideoProfileInfoKHR).cast(),
                encode_feedback_flags: VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BUFFER_OFFSET_BIT_KHR
                    | VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BYTES_WRITTEN_BIT_KHR,
            };
            let qp_ci = VkQueryPoolCreateInfo {
                s_type: VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                p_next: (&fb_ci as *const VkQueryPoolVideoEncodeFeedbackCreateInfoKHR).cast(),
                flags: 0,
                query_type: VK_QUERY_TYPE_VIDEO_ENCODE_FEEDBACK_KHR,
                query_count: 1,
                pipeline_statistics: 0,
            };
            if unsafe { create_qp(device, &qp_ci, null_mut(), &mut enc.query_pool) } != VK_SUCCESS {
                return Err("vkCreateQueryPool(VIDEO_ENCODE_FEEDBACK) failed".into());
            }

            // Create and bind VkVideoSessionKHR.
            let av1_session_ci = av1::VkVideoEncodeAV1SessionCreateInfoKHR {
                s_type: VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_SESSION_CREATE_INFO_KHR,
                p_next: null(),
                use_max_level: 0,
                max_level: 0,
            };
            let vs_ci = VkVideoSessionCreateInfoKHR {
                s_type: VK_STRUCTURE_TYPE_VIDEO_SESSION_CREATE_INFO_KHR,
                p_next: if codec == VideoCodec::Av1 {
                    (&av1_session_ci as *const av1::VkVideoEncodeAV1SessionCreateInfoKHR).cast()
                } else {
                    null()
                },
                queue_family_index: q_family,
                flags: 0,
                p_video_profile: &profile,
                picture_format: vk_fmt,
                max_coded_extent: VkExtent2D { width, height },
                reference_picture_format: vk_fmt,
                max_dpb_slots: 2.min(caps.max_dpb_slots.max(1)),
                max_active_reference_pictures: 1.min(caps.max_active_reference_pictures.max(1)),
                p_std_header_version: &caps.std_header_version,
            };
            if unsafe { create_vs(device, &vs_ci, null_mut(), &mut enc.session) } != VK_SUCCESS {
                return Err("vkCreateVideoSessionKHR failed".into());
            }
            let mut req_count = 0u32;
            let _ = unsafe { get_vs_reqs(device, enc.session, &mut req_count, null_mut()) };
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
                if unsafe { get_vs_reqs(device, enc.session, &mut req_count, reqs.as_mut_ptr()) }
                    != VK_SUCCESS
                {
                    return Err("vkGetVideoSessionMemoryRequirementsKHR failed".into());
                }
                let mut binds = Vec::with_capacity(reqs.len());
                for r in &reqs {
                    let mt = find_memory_type(&mem_props, r.memory_requirements.memory_type_bits, 0)
                        .ok_or("No matching Vulkan memory type for video session")?;
                    let ai = VkMemoryAllocateInfo {
                        s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                        p_next: null(),
                        allocation_size: r.memory_requirements.size,
                        memory_type_index: mt,
                    };
                    let mut mem = 0u64;
                    if unsafe { alloc_mem(device, &ai, null_mut(), &mut mem) } != VK_SUCCESS {
                        return Err("vkAllocateMemory(video session) failed".into());
                    }
                    enc.session_mems.push(mem);
                    binds.push(VkBindVideoSessionMemoryInfoKHR {
                        s_type: VK_STRUCTURE_TYPE_BIND_VIDEO_SESSION_MEMORY_INFO_KHR,
                        p_next: null(),
                        memory_bind_index: r.memory_bind_index,
                        memory: mem,
                        memory_offset: 0,
                        memory_size: r.memory_requirements.size,
                    });
                }
                if unsafe { bind_vs_mem(device, enc.session, binds.len() as u32, binds.as_ptr()) }
                    != VK_SUCCESS
                {
                    return Err("vkBindVideoSessionMemoryKHR failed".into());
                }
            }

            let av1_std_seq = av1_header.as_ref().map(|h| h.std_sequence_header());
            let av1_params_ci = av1::VkVideoEncodeAV1SessionParametersCreateInfoKHR {
                s_type: VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_SESSION_PARAMETERS_CREATE_INFO_KHR,
                p_next: null(),
                p_std_sequence_header: av1_std_seq
                    .as_ref()
                    .map(|s| s as *const av1::StdVideoAV1SequenceHeader)
                    .unwrap_or(std::ptr::null()),
                p_std_decoder_model_info: std::ptr::null(),
                std_operating_point_count: if av1_header.is_some() { 1 } else { 0 },
                p_std_operating_points: av1_header
                    .as_ref()
                    .map(|h| &h.operating_point as *const av1::StdVideoEncodeAV1OperatingPointInfo)
                    .unwrap_or(std::ptr::null()),
            };
            let vsp_ci = VkVideoSessionParametersCreateInfoKHR {
                s_type: VK_STRUCTURE_TYPE_VIDEO_SESSION_PARAMETERS_CREATE_INFO_KHR,
                p_next: if codec == VideoCodec::Av1 {
                    (&av1_params_ci
                        as *const av1::VkVideoEncodeAV1SessionParametersCreateInfoKHR)
                        .cast()
                } else {
                    null()
                },
                flags: 0,
                video_session_parameters_template: 0,
                video_session: enc.session,
            };
            if unsafe { create_vsp(device, &vsp_ci, null_mut(), &mut enc.session_params) }
                != VK_SUCCESS
            {
                return Err("vkCreateVideoSessionParametersKHR failed".into());
            }

            // The AV1 codec operation writes the frames only. The sequence
            // header the driver settled on is read back so the stream that
            // leaves the machine carries exactly the header the frames were
            // coded against.
            if codec == VideoCodec::Av1 {
                let get_encoded_p =
                    unsafe { get_dev_proc(device, c"vkGetEncodedVideoSessionParametersKHR".as_ptr()) };
                if !get_encoded_p.is_null() {
                    let get_encoded: FnGetEncodedSessionParams =
                        unsafe { std::mem::transmute(get_encoded_p) };
                    let info = VkVideoEncodeSessionParametersGetInfoKHR {
                        s_type: VK_STRUCTURE_TYPE_VIDEO_ENCODE_SESSION_PARAMETERS_GET_INFO_KHR,
                        p_next: null(),
                        video_session_parameters: enc.session_params,
                    };
                    let feedback = VkVideoEncodeSessionParametersFeedbackInfoKHR {
                        s_type:
                            VK_STRUCTURE_TYPE_VIDEO_ENCODE_SESSION_PARAMETERS_FEEDBACK_INFO_KHR,
                        p_next: null(),
                        has_overrides: 0,
                    };
                    let mut size = 0usize;
                    if unsafe {
                        get_encoded(
                            device,
                            &info,
                            &feedback,
                            &mut size,
                            std::ptr::null_mut(),
                        )
                    } == VK_SUCCESS
                        && size > 0
                    {
                        let mut data = vec![0u8; size];
                        let mut written = size;
                        if unsafe {
                            get_encoded(
                                device,
                                &info,
                                &feedback,
                                &mut written,
                                data.as_mut_ptr().cast(),
                            )
                        } == VK_SUCCESS
                            && written > 0
                        {
                            data.truncate(written);
                            enc.av1_sequence_obu = Some(data);
                        }
                    }
                }
            }

            // Allocate host-visible output bitstream buffer.
            let prof_list = VkVideoProfileListInfoKHR {
                s_type: VK_STRUCTURE_TYPE_VIDEO_PROFILE_LIST_INFO_KHR,
                p_next: null(),
                profile_count: 1,
                p_profiles: &profile,
            };
            let align = caps.min_bitstream_buffer_size_alignment.max(4096);
            enc.dst_size = (enc.dst_size + align - 1) & !(align - 1);
            let buf_ci = VkBufferCreateInfo {
                s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                p_next: (&prof_list as *const VkVideoProfileListInfoKHR).cast(),
                flags: 0,
                size: enc.dst_size,
                usage: VK_BUFFER_USAGE_VIDEO_ENCODE_DST_BIT_KHR,
                sharing_mode: 0,
                queue_family_index_count: 0,
                p_queue_family_indices: null(),
            };
            if unsafe { create_buffer(device, &buf_ci, null_mut(), &mut enc.dst_buf) } != VK_SUCCESS {
                return Err("vkCreateBuffer(VIDEO_ENCODE_DST) failed".into());
            }
            let mut breqs = VkMemoryRequirements {
                size: 0,
                alignment: 0,
                memory_type_bits: 0,
            };
            unsafe { get_buf_reqs(device, enc.dst_buf, &mut breqs) };
            let b_mt = find_memory_type(
                &mem_props,
                breqs.memory_type_bits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            )
            .ok_or("No host-visible Vulkan memory for encoded bitstream")?;
            let bai = VkMemoryAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                p_next: null(),
                allocation_size: breqs.size,
                memory_type_index: b_mt,
            };
            if unsafe { alloc_mem(device, &bai, null_mut(), &mut enc.dst_mem) } != VK_SUCCESS
                || unsafe { bind_buf_mem(device, enc.dst_buf, enc.dst_mem, 0) } != VK_SUCCESS
            {
                return Err("Allocate/bind Vulkan bitstream buffer memory failed".into());
            }

            // Allocate host-visible linear input YUV image + 2 optimal DPB reference images.
            let create_yuv_img = |linear: bool, usage: u32| -> Result<(u64, u64, u64), String> {
                let img_ci = VkImageCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                    p_next: (&prof_list as *const VkVideoProfileListInfoKHR).cast(),
                    flags: 0,
                    image_type: 1, // 2D
                    format: vk_fmt,
                    extent: VkExtent3D {
                        width,
                        height,
                        depth: 1,
                    },
                    mip_levels: 1,
                    array_layers: 1,
                    samples: 1,
                    tiling: if linear { 1 } else { 0 }, // 1=LINEAR, 0=OPTIMAL
                    usage,
                    sharing_mode: 0,
                    queue_family_index_count: 0,
                    p_queue_family_indices: null(),
                    initial_layout: if linear {
                        VK_IMAGE_LAYOUT_PREINITIALIZED
                    } else {
                        VK_IMAGE_LAYOUT_UNDEFINED
                    },
                };
                let mut img = 0u64;
                if unsafe { create_image(device, &img_ci, null_mut(), &mut img) } != VK_SUCCESS {
                    return Err("vkCreateImage(Vulkan Video YUV) failed".into());
                }
                let mut ireqs = VkMemoryRequirements {
                    size: 0,
                    alignment: 0,
                    memory_type_bits: 0,
                };
                unsafe { get_img_reqs(device, img, &mut ireqs) };
                let want = if linear {
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                } else {
                    0
                };
                let mt = find_memory_type(&mem_props, ireqs.memory_type_bits, want)
                    .ok_or("No matching Vulkan memory for YUV image")?;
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
                    return Err("Allocate/bind Vulkan YUV image memory failed".into());
                }
                let view_ci = VkImageViewCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                    p_next: null(),
                    flags: 0,
                    image: img,
                    view_type: 1, // 2D
                    format: vk_fmt,
                    components: [0; 4],
                    subresource_range: VkImageSubresourceRange {
                        aspect_mask: 0x01, // COLOR
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                };
                let mut view = 0u64;
                if unsafe { create_view(device, &view_ci, null_mut(), &mut view) } != VK_SUCCESS {
                    return Err("vkCreateImageView(Vulkan Video) failed".into());
                }
                Ok((img, mem, view))
            };

            let (si, sm, sv) = create_yuv_img(true, VK_IMAGE_USAGE_VIDEO_ENCODE_SRC_BIT_KHR)?;
            enc.src_img = si;
            enc.src_mem = sm;
            enc.src_view = sv;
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
                    enc.src_img,
                    &VkImageSubresource {
                        aspect_mask: 0x0000_0010, // PLANE_0
                        mip_level: 0,
                        array_layer: 0,
                    },
                    &mut y_lay,
                );
                get_subres(
                    device,
                    enc.src_img,
                    &VkImageSubresource {
                        aspect_mask: 0x0000_0020, // PLANE_1
                        mip_level: 0,
                        array_layer: 0,
                    },
                    &mut uv_lay,
                );
            }
            enc.src_y_offset = y_lay.offset as usize;
            enc.src_y_pitch = (y_lay.row_pitch as usize).max(width as usize);
            enc.src_uv_offset = uv_lay.offset as usize;
            enc.src_uv_pitch = (uv_lay.row_pitch as usize).max(width as usize);

            for slot in 0..2 {
                let (di, dm, dv) = create_yuv_img(false, VK_IMAGE_USAGE_VIDEO_ENCODE_DPB_BIT_KHR)?;
                enc.dpb_imgs[slot] = di;
                enc.dpb_mems[slot] = dm;
                enc.dpb_views[slot] = dv;
            }

            Ok(enc)
        }

        pub fn friendly_name(&self) -> &'static str {
            match (self.codec, self.pixel_format) {
                (VideoCodec::H264, _) => "Linux Vulkan Video H.264",
                (VideoCodec::Hevc, PixelFormat::P010) => "Linux Vulkan Video HEVC 10-bit",
                (VideoCodec::Hevc, PixelFormat::Nv12) => "Linux Vulkan Video HEVC",
                (VideoCodec::Av1, _) => "Linux Vulkan Video AV1",
            }
        }

        pub fn codec(&self) -> VideoCodec {
            self.codec
        }

        pub fn pixel_format(&self) -> PixelFormat {
            self.pixel_format
        }

        pub fn applied_bitrate_kbps(&self) -> u32 {
            crate::encode_settings::applied_bitrate_kbps_from_bps(self.bitrate_bps)
        }

        pub fn set_bitrate_kbps(&mut self, bitrate_kbps: u32) -> bool {
            self.bitrate_bps = crate::encode_settings::live_bitrate_bps_u64(bitrate_kbps);
            self.bitrate_dirty = true;
            true
        }

        pub fn encode_frame(
            &mut self,
            pixels: &[u8],
            _pts_us: u64,
            _dur_us: u64,
            force_keyframe: bool,
        ) -> Result<Vec<crate::h264_annexb::EncodedVideoFrame>, String> {
            let bps = match self.pixel_format {
                PixelFormat::Nv12 => 1usize,
                PixelFormat::P010 => 2usize,
            };
            let w = self.width as usize;
            let h = self.height as usize;
            let row_bytes = w * bps;
            let y_bytes = row_bytes * h;
            let expected = y_bytes + y_bytes / 2;
            if pixels.len() != expected {
                return Err(format!(
                    "Vulkan Video {:?} size mismatch: got {}, expected {expected}",
                    self.pixel_format,
                    pixels.len()
                ));
            }

            // Copy Y & UV planes into host-visible linear VkImage.
            let mut ptr = null_mut();
            if unsafe { (self.fns.map_mem)(self.device, self.src_mem, 0, u64::MAX, 0, &mut ptr) }
                != VK_SUCCESS
                || ptr.is_null()
            {
                return Err("vkMapMemory(src_mem) failed".into());
            }
            unsafe {
                let dst = ptr as *mut u8;
                for r in 0..h {
                    std::ptr::copy_nonoverlapping(
                        pixels.as_ptr().add(r * row_bytes),
                        dst.add(self.src_y_offset + r * self.src_y_pitch),
                        row_bytes,
                    );
                }
                for r in 0..(h / 2) {
                    std::ptr::copy_nonoverlapping(
                        pixels.as_ptr().add(y_bytes + r * row_bytes),
                        dst.add(self.src_uv_offset + r * self.src_uv_pitch),
                        row_bytes,
                    );
                }
                (self.fns.unmap_mem)(self.device, self.src_mem);
            }

            let is_idr = force_keyframe || !self.session_initialized || (self.frame_idx % self.gop_frames == 0);
            let cur_slot = self.dpb_slot;
            let prev_slot = 1 - cur_slot;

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

                // Transition source & DPB images into VIDEO_ENCODE_SRC/DPB layouts on first use.
                let mut barriers = Vec::new();
                if !self.src_layout_ready {
                    barriers.push(VkImageMemoryBarrier {
                        s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                        p_next: null(),
                        src_access_mask: 0,
                        dst_access_mask: 0,
                        old_layout: VK_IMAGE_LAYOUT_PREINITIALIZED,
                        new_layout: VK_IMAGE_LAYOUT_VIDEO_ENCODE_SRC_KHR,
                        src_queue_family_index: u32::MAX,
                        dst_queue_family_index: u32::MAX,
                        image: self.src_img,
                        subresource_range: VkImageSubresourceRange {
                            aspect_mask: 0x01,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        },
                    });
                    self.src_layout_ready = true;
                }
                for slot in 0..2 {
                    if !self.dpb_layout_ready[slot] {
                        barriers.push(VkImageMemoryBarrier {
                            s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                            p_next: null(),
                            src_access_mask: 0,
                            dst_access_mask: 0,
                            old_layout: VK_IMAGE_LAYOUT_UNDEFINED,
                            new_layout: VK_IMAGE_LAYOUT_VIDEO_ENCODE_DPB_KHR,
                            src_queue_family_index: u32::MAX,
                            dst_queue_family_index: u32::MAX,
                            image: self.dpb_imgs[slot],
                            subresource_range: VkImageSubresourceRange {
                                aspect_mask: 0x01,
                                base_mip_level: 0,
                                level_count: 1,
                                base_array_layer: 0,
                                layer_count: 1,
                            },
                        });
                        self.dpb_layout_ready[slot] = true;
                    }
                }
                if !barriers.is_empty() {
                    (self.fns.cmd_pipeline_barrier)(
                        self.cmd_buf,
                        0x0001_0000, // TOP_OF_PIPE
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

                let src_res = VkVideoPictureResourceInfoKHR {
                    s_type: VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
                    p_next: null(),
                    coded_offset: VkOffset2D { x: 0, y: 0 },
                    coded_extent: VkExtent2D {
                        width: self.width,
                        height: self.height,
                    },
                    base_array_layer: 0,
                    image_view_binding: self.src_view,
                };
                let cur_dpb_res = VkVideoPictureResourceInfoKHR {
                    s_type: VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
                    p_next: null(),
                    coded_offset: VkOffset2D { x: 0, y: 0 },
                    coded_extent: VkExtent2D {
                        width: self.width,
                        height: self.height,
                    },
                    base_array_layer: 0,
                    image_view_binding: self.dpb_views[cur_slot],
                };
                let prev_dpb_res = VkVideoPictureResourceInfoKHR {
                    s_type: VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
                    p_next: null(),
                    coded_offset: VkOffset2D { x: 0, y: 0 },
                    coded_extent: VkExtent2D {
                        width: self.width,
                        height: self.height,
                    },
                    base_array_layer: 0,
                    image_view_binding: self.dpb_views[prev_slot],
                };
                let av1_setup_reference = av1::StdVideoEncodeAV1ReferenceInfo {
                    flags: av1::StdVideoEncodeAV1ReferenceInfoFlags::default(),
                    ref_frame_id: self.av1_order_hint,
                    frame_type: if is_idr {
                        av1::STD_VIDEO_AV1_FRAME_TYPE_KEY
                    } else {
                        av1::STD_VIDEO_AV1_FRAME_TYPE_INTER
                    },
                    order_hint: (self.av1_order_hint & 0x7F) as u8,
                    reserved1: [0; 3],
                    p_extension_header: std::ptr::null(),
                };
                let av1_setup_slot = av1::VkVideoEncodeAV1DpbSlotInfoKHR {
                    s_type: VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_DPB_SLOT_INFO_KHR,
                    p_next: null(),
                    p_std_reference_info: &av1_setup_reference,
                };
                let av1_prev_reference = av1::StdVideoEncodeAV1ReferenceInfo {
                    flags: av1::StdVideoEncodeAV1ReferenceInfoFlags::default(),
                    ref_frame_id: self.av1_order_hint.wrapping_sub(1),
                    frame_type: av1::STD_VIDEO_AV1_FRAME_TYPE_INTER,
                    order_hint: (self.av1_order_hint.wrapping_sub(1) & 0x7F) as u8,
                    reserved1: [0; 3],
                    p_extension_header: std::ptr::null(),
                };
                let av1_prev_slot = av1::VkVideoEncodeAV1DpbSlotInfoKHR {
                    s_type: VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_DPB_SLOT_INFO_KHR,
                    p_next: null(),
                    p_std_reference_info: &av1_prev_reference,
                };
                let setup_slot = VkVideoReferenceSlotInfoKHR {
                    s_type: VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR,
                    p_next: if self.codec == VideoCodec::Av1 {
                        (&av1_setup_slot as *const av1::VkVideoEncodeAV1DpbSlotInfoKHR).cast()
                    } else {
                        null()
                    },
                    slot_index: cur_slot as i32,
                    p_picture_resource: &cur_dpb_res,
                };
                let ref_slot = VkVideoReferenceSlotInfoKHR {
                    s_type: VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR,
                    p_next: if self.codec == VideoCodec::Av1 {
                        (&av1_prev_slot as *const av1::VkVideoEncodeAV1DpbSlotInfoKHR).cast()
                    } else {
                        null()
                    },
                    slot_index: prev_slot as i32,
                    p_picture_resource: &prev_dpb_res,
                };
                let mut bound_slots = Vec::with_capacity(2);
                bound_slots.push(VkVideoReferenceSlotInfoKHR {
                    slot_index: -1,
                    p_next: null(),
                    ..setup_slot
                });
                if !is_idr && self.session_initialized {
                    bound_slots.push(VkVideoReferenceSlotInfoKHR {
                        p_next: null(),
                        ..ref_slot
                    });
                }

                (self.fns.cmd_reset_query_pool)(self.cmd_buf, self.query_pool, 0, 1);
                let begin_coding = VkVideoBeginCodingInfoKHR {
                    s_type: VK_STRUCTURE_TYPE_VIDEO_BEGIN_CODING_INFO_KHR,
                    p_next: null(),
                    flags: 0,
                    video_session: self.session,
                    video_session_parameters: self.session_params,
                    reference_slot_count: bound_slots.len() as u32,
                    p_reference_slots: bound_slots.as_ptr(),
                };
                (self.fns.cmd_begin_video)(self.cmd_buf, &begin_coding);

                if !self.session_initialized || self.bitrate_dirty {
                    let av1_rc_layer = av1::VkVideoEncodeAV1RateControlLayerInfoKHR {
                        s_type: VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_RATE_CONTROL_LAYER_INFO_KHR,
                        p_next: null(),
                        use_min_q_index: 0,
                        min_q_index: av1::VkVideoEncodeAV1QIndexKHR::default(),
                        use_max_q_index: 0,
                        max_q_index: av1::VkVideoEncodeAV1QIndexKHR::default(),
                        use_max_frame_size: 0,
                        max_frame_size: av1::VkVideoEncodeAV1FrameSizeKHR::default(),
                    };
                    let av1_rc_info = av1::VkVideoEncodeAV1RateControlInfoKHR {
                        s_type: VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_RATE_CONTROL_INFO_KHR,
                        p_next: null(),
                        flags: 0,
                        gop_frame_count: self.gop_frames,
                        key_frame_period: self.gop_frames,
                        consecutive_bipredictive_frame_count: 0,
                        temporal_layer_count: 1,
                    };
                    let mut rc_layer = build_vulkan_cbr_rate_control_layer(self.bitrate_bps, self.fps);
                    if self.codec == VideoCodec::Av1 {
                        rc_layer.p_next = (&av1_rc_layer
                            as *const av1::VkVideoEncodeAV1RateControlLayerInfoKHR)
                            .cast();
                    }
                    let rc_info = VkVideoEncodeRateControlInfoKHR {
                        s_type: VK_STRUCTURE_TYPE_VIDEO_ENCODE_RATE_CONTROL_INFO_KHR,
                        p_next: if self.codec == VideoCodec::Av1 {
                            (&av1_rc_info as *const av1::VkVideoEncodeAV1RateControlInfoKHR).cast()
                        } else {
                            null()
                        },
                        flags: 0,
                        rate_control_mode: VK_VIDEO_ENCODE_RATE_CONTROL_MODE_CBR_BIT_KHR,
                        layer_count: 1,
                        p_layers: &rc_layer,
                        virtual_buffer_size_in_ms: 1_000,
                        initial_virtual_buffer_size_in_ms: 500,
                    };
                    let ctrl = VkVideoCodingControlInfoKHR {
                        s_type: VK_STRUCTURE_TYPE_VIDEO_CODING_CONTROL_INFO_KHR,
                        p_next: (&rc_info as *const VkVideoEncodeRateControlInfoKHR).cast(),
                        flags: (if !self.session_initialized {
                            VK_VIDEO_CODING_CONTROL_RESET_BIT_KHR
                        } else {
                            0
                        }) | VK_VIDEO_CODING_CONTROL_ENCODE_RATE_CONTROL_BIT_KHR,
                    };
                    (self.fns.cmd_control_video)(self.cmd_buf, &ctrl);
                    self.bitrate_dirty = false;
                }

                let av1_ref_order_hint = (self.av1_order_hint.wrapping_sub(1) & 0x7F) as u8;
                let mut av1_pic_flags = av1::StdVideoEncodeAV1PictureInfoFlags::default();
                av1_pic_flags.set(av1::StdVideoEncodeAV1PictureInfoFlags::SHOW_FRAME, true);
                av1_pic_flags.set(av1::StdVideoEncodeAV1PictureInfoFlags::SHOWABLE_FRAME, true);
                let mut av1_std_pic = av1::StdVideoEncodeAV1PictureInfo {
                    flags: av1_pic_flags,
                    frame_type: if is_idr {
                        av1::STD_VIDEO_AV1_FRAME_TYPE_KEY
                    } else {
                        av1::STD_VIDEO_AV1_FRAME_TYPE_INTER
                    },
                    frame_presentation_time: 0,
                    current_frame_id: 0,
                    order_hint: (self.av1_order_hint & 0x7F) as u8,
                    primary_ref_frame: if is_idr { av1::STD_VIDEO_AV1_PRIMARY_REF_NONE } else { 0 },
                    refresh_frame_flags: if is_idr {
                        0xFF
                    } else {
                        0x01u8 << cur_slot
                    },
                    coded_denom: 0,
                    render_width_minus_1: (self.width - 1) as u16,
                    render_height_minus_1: (self.height - 1) as u16,
                    interpolation_filter: 0,
                    tx_mode: 0,
                    delta_q_res: 0,
                    delta_lf_res: 0,
                    ref_order_hint: [0; av1::STD_VIDEO_AV1_NUM_REF_FRAMES],
                    ref_frame_idx: [-1; av1::STD_VIDEO_AV1_REFS_PER_FRAME],
                    reserved1: [0; 3],
                    delta_frame_id_minus_1: [0; av1::STD_VIDEO_AV1_REFS_PER_FRAME],
                    p_tile_info: std::ptr::null(),
                    p_quantization: std::ptr::null(),
                    p_segmentation: std::ptr::null(),
                    p_loop_filter: std::ptr::null(),
                    p_cdef: std::ptr::null(),
                    p_loop_restoration: std::ptr::null(),
                    p_global_motion: std::ptr::null(),
                    p_extension_header: std::ptr::null(),
                    p_buffer_removal_times: std::ptr::null(),
                };
                let mut av1_ref_slots = [-1i32; av1::VK_MAX_VIDEO_AV1_REFERENCES_PER_FRAME];
                if !is_idr && self.session_initialized {
                    // The previous frame stays the last reference of this one.
                    av1_std_pic.ref_order_hint[0] = av1_ref_order_hint;
                    av1_std_pic.ref_frame_idx[0] = 0;
                    av1_ref_slots[0] = prev_slot as i32;
                }
                let av1_pic = av1::VkVideoEncodeAV1PictureInfoKHR {
                    s_type: VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_PICTURE_INFO_KHR,
                    p_next: null(),
                    prediction_mode: if is_idr {
                        0 // intra only
                    } else {
                        1 // single reference
                    },
                    rate_control_group: if is_idr {
                        0 // intra
                    } else {
                        1 // predictive
                    },
                    constant_q_index: 0,
                    p_std_picture_info: &av1_std_pic,
                    reference_name_slot_indices: av1_ref_slots,
                    primary_reference_cdf_only: 0,
                    generate_obu_extension_header: 0,
                };

                let enc_info = VkVideoEncodeInfoKHR {
                    s_type: VK_STRUCTURE_TYPE_VIDEO_ENCODE_INFO_KHR,
                    p_next: if self.codec == VideoCodec::Av1 {
                        (&av1_pic as *const av1::VkVideoEncodeAV1PictureInfoKHR).cast()
                    } else {
                        null()
                    },
                    flags: 0,
                    dst_buffer: self.dst_buf,
                    dst_buffer_offset: 0,
                    dst_buffer_range: self.dst_size,
                    src_picture_resource: src_res,
                    p_setup_reference_slot: &setup_slot,
                    reference_slot_count: if !is_idr && self.session_initialized { 1 } else { 0 },
                    p_reference_slots: if !is_idr && self.session_initialized {
                        &ref_slot
                    } else {
                        null()
                    },
                    preceding_externally_encoded_bytes: 0,
                };
                (self.fns.cmd_begin_query)(self.cmd_buf, self.query_pool, 0, 0);
                (self.fns.cmd_encode_video)(self.cmd_buf, &enc_info);
                (self.fns.cmd_end_query)(self.cmd_buf, self.query_pool, 0);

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
                    return Err("vkQueueSubmit(Vulkan Video) failed".into());
                }
                if (self.fns.wait_for_fences)(self.device, 1, &self.fence, 1, 2_000_000_000)
                    != VK_SUCCESS
                {
                    return Err("vkWaitForFences(Vulkan Video) timed out".into());
                }
            }

            // Read bitstream offset + bytes written from VK_QUERY_TYPE_VIDEO_ENCODE_FEEDBACK_KHR.
            let mut query_out = [0u32; 3]; // [offset, bytes_written, status]
            if unsafe {
                (self.fns.get_query_results)(
                    self.device,
                    self.query_pool,
                    0,
                    1,
                    std::mem::size_of_val(&query_out),
                    query_out.as_mut_ptr().cast(),
                    std::mem::size_of_val(&query_out) as u64,
                    0x01 | 0x04, // WAIT | WITH_STATUS
                )
            } != VK_SUCCESS
            {
                return Err("vkGetQueryPoolResults(VIDEO_ENCODE_FEEDBACK) failed".into());
            }
            let bs_offset = query_out[0] as usize;
            let bs_len = query_out[1] as usize;
            if bs_len == 0 || (bs_offset + bs_len) as u64 > self.dst_size {
                return Err(format!(
                    "Vulkan Video returned empty/out-of-bounds bitstream (off={bs_offset}, len={bs_len})"
                ));
            }

            let mut bs_ptr = null_mut();
            if unsafe { (self.fns.map_mem)(self.device, self.dst_mem, 0, self.dst_size, 0, &mut bs_ptr) }
                != VK_SUCCESS
                || bs_ptr.is_null()
            {
                return Err("vkMapMemory(dst_mem) failed".into());
            }
            let mut annex_b = Vec::with_capacity(bs_len + 128);
            if is_idr {
                if self.codec == VideoCodec::H264 {
                    annex_b.extend_from_slice(&crate::h264_annexb::build_vaapi_h264_sps_annex_b(
                        self.width,
                        self.height,
                        self.fps,
                    ));
                    annex_b.extend_from_slice(&crate::h264_annexb::build_vaapi_h264_pps_annex_b(26));
                } else if self.codec == VideoCodec::Hevc {
                    let main10 = self.pixel_format == PixelFormat::P010;
                    annex_b.extend_from_slice(&crate::h264_annexb::build_vaapi_hevc_vps_annex_b(
                        main10,
                        self.width,
                        self.height,
                        self.fps,
                    ));
                    annex_b.extend_from_slice(&crate::h264_annexb::build_vaapi_hevc_sps_annex_b(
                        main10,
                        self.width,
                        self.height,
                        self.fps,
                    ));
                    annex_b.extend_from_slice(&crate::h264_annexb::build_vaapi_hevc_pps_annex_b(26));
                } else if let Some(header) = self.av1_sequence_obu.as_ref() {
                    // The AV1 codec operation writes the frames only, so the
                    // sequence header the driver codes against leads them.
                    annex_b.extend_from_slice(header);
                }
            }
            unsafe {
                let slice =
                    std::slice::from_raw_parts((bs_ptr as *const u8).add(bs_offset), bs_len);
                annex_b.extend_from_slice(slice);
                (self.fns.unmap_mem)(self.device, self.dst_mem);
            }

            self.session_initialized = true;
            self.dpb_slot = prev_slot;
            self.frame_idx = if is_idr { 1 } else { self.frame_idx.wrapping_add(1) };
            self.av1_order_hint = self.av1_order_hint.wrapping_add(1) & 0x7F;

            Ok(self.packer.pack(&annex_b).into_iter().collect())
        }

        pub fn flush_frames(&mut self) -> Result<Vec<crate::h264_annexb::EncodedVideoFrame>, String> {
            Ok(Vec::new())
        }
    }

    impl Drop for VulkanVideoLiveEncoder {
        fn drop(&mut self) {
            unsafe {
                if self.dst_buf != 0 {
                    (self.fns.destroy_buffer)(self.device, self.dst_buf, null_mut());
                }
                if self.dst_mem != 0 {
                    (self.fns.free_mem)(self.device, self.dst_mem, null_mut());
                }
                for slot in 0..2 {
                    if self.dpb_views[slot] != 0 {
                        (self.fns.destroy_image_view)(self.device, self.dpb_views[slot], null_mut());
                    }
                    if self.dpb_imgs[slot] != 0 {
                        (self.fns.destroy_image)(self.device, self.dpb_imgs[slot], null_mut());
                    }
                    if self.dpb_mems[slot] != 0 {
                        (self.fns.free_mem)(self.device, self.dpb_mems[slot], null_mut());
                    }
                }
                if self.src_view != 0 {
                    (self.fns.destroy_image_view)(self.device, self.src_view, null_mut());
                }
                if self.src_img != 0 {
                    (self.fns.destroy_image)(self.device, self.src_img, null_mut());
                }
                if self.src_mem != 0 {
                    (self.fns.free_mem)(self.device, self.src_mem, null_mut());
                }
                if self.session_params != 0 {
                    (self.fns.destroy_video_params)(self.device, self.session_params, null_mut());
                }
                if self.session != 0 {
                    (self.fns.destroy_video_session)(self.device, self.session, null_mut());
                }
                for &mem in &self.session_mems {
                    if mem != 0 {
                        (self.fns.free_mem)(self.device, mem, null_mut());
                    }
                }
                if self.query_pool != 0 {
                    (self.fns.destroy_query_pool)(self.device, self.query_pool, null_mut());
                }
                if self.fence != 0 {
                    (self.fns.destroy_fence)(self.device, self.fence, null_mut());
                }
                if self.cmd_pool != 0 {
                    (self.fns.destroy_cmd_pool)(self.device, self.cmd_pool, null_mut());
                }
                if !self.device.is_null() {
                    (self.fns.destroy_device)(self.device, null_mut());
                }
            }
        }
    }

    /// What the Vulkan Video driver on this machine carries.
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct VulkanVideoSupport {
        /// The codecs the driver can encode on its video encode queue.
        pub encode: Vec<VideoCodec>,
        /// The codecs the driver can decode on its video decode queue.
        pub decode: Vec<VideoCodec>,
    }

    /// The Vulkan Video extensions a codec operation needs.
    fn codec_extensions(codec: VideoCodec, encode: bool) -> (&'static str, &'static str) {
        match (codec, encode) {
            (VideoCodec::H264, true) => ("VK_KHR_video_encode_h264", "VK_KHR_video_encode_queue"),
            (VideoCodec::H264, false) => ("VK_KHR_video_decode_h264", "VK_KHR_video_decode_queue"),
            (VideoCodec::Hevc, true) => ("VK_KHR_video_encode_h265", "VK_KHR_video_encode_queue"),
            (VideoCodec::Hevc, false) => ("VK_KHR_video_decode_h265", "VK_KHR_video_decode_queue"),
            (VideoCodec::Av1, true) => ("VK_KHR_video_encode_av1", "VK_KHR_video_encode_queue"),
            (VideoCodec::Av1, false) => ("VK_KHR_video_decode_av1", "VK_KHR_video_decode_queue"),
        }
    }

    /// The Vulkan Video codec operation bit a codec uses.
    fn codec_operation(codec: VideoCodec, encode: bool) -> u32 {
        match (codec, encode) {
            (VideoCodec::H264, true) => VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR,
            (VideoCodec::H264, false) => VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR,
            (VideoCodec::Hevc, true) => VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR,
            (VideoCodec::Hevc, false) => VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR,
            (VideoCodec::Av1, true) => VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR,
            (VideoCodec::Av1, false) => VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR,
        }
    }

    /// The codecs the Vulkan Video driver on this machine carries.
    ///
    /// The answer comes from the driver itself: a codec is reported when a
    /// physical device exposes the extension that carries it and a queue
    /// family advertises the matching codec operation.
    pub fn vulkan_video_support() -> VulkanVideoSupport {
        if vulkan_disabled_by_env().is_some() {
            return VulkanVideoSupport::default();
        }
        run_on_vulkan_thread(vulkan_video_support_on_thread).unwrap_or_default()
    }

    fn vulkan_video_support_on_thread() -> VulkanVideoSupport {
        let mut support = VulkanVideoSupport::default();
        let Ok(shared) = shared_vk_instance_on_thread() else {
            return support;
        };
        let _probe_guard = vulkan_probe_lock();
        let instance = shared.instance;
        let get_inst = shared.get_inst;

        macro_rules! inst_fn {
            ($name:literal, $ty:ty) => {{
                let cname = CString::new($name).unwrap();
                let p = unsafe { get_inst(instance, cname.as_ptr()) };
                if p.is_null() {
                    return support;
                }
                unsafe { std::mem::transmute::<P, $ty>(p) }
            }};
        }
        let enum_phys: FnEnumPhysDevs = inst_fn!("vkEnumeratePhysicalDevices", FnEnumPhysDevs);
        let enum_dev_exts: FnEnumDevExts =
            inst_fn!("vkEnumerateDeviceExtensionProperties", FnEnumDevExts);
        let get_qf2: FnGetQueueFamilies2 =
            inst_fn!("vkGetPhysicalDeviceQueueFamilyProperties2", FnGetQueueFamilies2);

        let mut dev_count = 0u32;
        let _ = unsafe { enum_phys(instance, &mut dev_count, null_mut()) };
        if dev_count == 0 {
            return support;
        }
        let mut phys_devs = vec![null_mut(); dev_count as usize];
        if unsafe { enum_phys(instance, &mut dev_count, phys_devs.as_mut_ptr()) } != VK_SUCCESS {
            return support;
        }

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
            let has_ext = |want: &str| {
                exts.iter().any(|e| {
                    let end = e.extension_name.iter().position(|&b| b == 0).unwrap_or(256);
                    std::str::from_utf8(&e.extension_name[..end]).ok() == Some(want)
                })
            };
            if !has_ext("VK_KHR_video_queue") {
                continue;
            }

            // The codec operations each queue family carries.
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
            for index in 0..qf_count as usize {
                families[index].p_next = (&video[index] as *const VkQueueFamilyVideoPropertiesKHR)
                    .cast::<std::ffi::c_void>()
                    .cast_mut();
            }
            unsafe { get_qf2(pd, &mut qf_count, families.as_mut_ptr()) };
            let operations: Vec<(u32, u32)> = families
                .iter()
                .zip(video.iter())
                .map(|(family, props)| {
                    (
                        family.queue_family_properties.queue_flags,
                        props.video_codec_operations,
                    )
                })
                .collect();

            for codec in [VideoCodec::H264, VideoCodec::Hevc, VideoCodec::Av1] {
                for encode in [true, false] {
                    let (codec_ext, queue_ext) = codec_extensions(codec, encode);
                    if !has_ext(codec_ext) || !has_ext(queue_ext) {
                        continue;
                    }
                    let operation = codec_operation(codec, encode);
                    let queue_flag = if encode {
                        VK_QUEUE_VIDEO_ENCODE_BIT_KHR
                    } else {
                        VK_QUEUE_VIDEO_DECODE_BIT_KHR
                    };
                    let carried = operations.iter().any(|(flags, ops)| {
                        (flags & queue_flag) != 0 && (*ops & operation) != 0
                    });
                    if !carried {
                        continue;
                    }
                    let list = if encode {
                        &mut support.encode
                    } else {
                        &mut support.decode
                    };
                    if !list.contains(&codec) {
                        list.push(codec);
                    }
                }
            }
        }

        support
    }
}

#[cfg(target_os = "linux")]
pub use linux_impl::decode::VulkanVideoDecoder;
#[cfg(target_os = "linux")]
pub use linux_impl::{VulkanVideoLiveEncoder, VulkanVideoSupport, vulkan_video_support};
#[cfg(target_os = "linux")]
pub(crate) use linux_impl::{
    run_on_vulkan_thread, shared_vk_instance_on_thread, vulkan_disabled_by_env, vulkan_probe_lock,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, size_of};

    #[test]
    fn vulkan_video_khronos_abi_constants_and_struct_layouts_match_spec() {
        assert_eq!(VK_QUEUE_VIDEO_ENCODE_BIT_KHR, 0x40);
        assert_eq!(VK_QUEUE_VIDEO_DECODE_BIT_KHR, 0x20);
        assert_eq!(VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2, 1_000_059_005);
        assert_eq!(
            VK_STRUCTURE_TYPE_QUEUE_FAMILY_VIDEO_PROPERTIES_KHR,
            1_000_023_012
        );
        assert_eq!(VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR, 1_000_023_000);
        assert_eq!(VK_STRUCTURE_TYPE_VIDEO_CAPABILITIES_KHR, 1_000_023_001);
        assert_eq!(VK_STRUCTURE_TYPE_VIDEO_DECODE_CAPABILITIES_KHR, 1_000_024_001);
        assert_eq!(
            VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_CAPABILITIES_KHR,
            1_000_040_000
        );
        assert_eq!(VK_STRUCTURE_TYPE_VIDEO_ENCODE_INFO_KHR, 1_000_299_000);
        assert_eq!(VK_STRUCTURE_TYPE_VIDEO_ENCODE_CAPABILITIES_KHR, 1_000_299_003);
        assert_eq!(VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_PROFILE_INFO_KHR, 1_000_038_007);
        assert_eq!(VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_PROFILE_INFO_KHR, 1_000_039_007);
        assert_eq!(VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_CAPABILITIES_KHR, 1_000_513_000);
        assert_eq!(
            VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_SESSION_PARAMETERS_CREATE_INFO_KHR,
            1_000_513_001
        );
        assert_eq!(VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_PICTURE_INFO_KHR, 1_000_513_002);
        assert_eq!(VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_DPB_SLOT_INFO_KHR, 1_000_513_003);
        assert_eq!(VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_PROFILE_INFO_KHR, 1_000_513_005);
        assert_eq!(VK_STRUCTURE_TYPE_VIDEO_SESSION_CREATE_INFO_KHR, 1_000_023_005);
        assert_eq!(
            VK_STRUCTURE_TYPE_VIDEO_SESSION_MEMORY_REQUIREMENTS_KHR,
            1_000_023_003
        );
        assert_eq!(
            VK_STRUCTURE_TYPE_BIND_VIDEO_SESSION_MEMORY_INFO_KHR,
            1_000_023_004
        );
        assert_eq!(VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR, 1_000_023_002);
        assert_eq!(VK_QUERY_TYPE_VIDEO_ENCODE_FEEDBACK_KHR, 1_000_299_000);

        assert_eq!(VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR, 0x0004_0000);
        assert_eq!(VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR, 0x0000_0004);
        assert_eq!(VK_IMAGE_LAYOUT_VIDEO_DECODE_SRC_KHR, 1_000_024_001);
        assert_eq!(VK_IMAGE_LAYOUT_VIDEO_DECODE_DPB_KHR, 1_000_024_002);

        assert_eq!(size_of::<VkExtensionProperties>(), 260);
        assert_eq!(size_of::<VkMemoryRequirements>(), 24);
        assert_eq!(size_of::<VkBufferImageCopy>(), 56);
        assert_eq!(align_of::<VkVideoEncodeInfoKHR>(), 8);
        assert_eq!(align_of::<VkVideoEncodeRateControlInfoKHR>(), 8);
        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(size_of::<VkQueueFamilyProperties2KHR>(), 40);
            assert_eq!(size_of::<VkQueueFamilyVideoPropertiesKHR>(), 24);
            assert_eq!(size_of::<VkVideoDecodeCapabilitiesKHR>(), 24);
            assert_eq!(size_of::<VkVideoDecodeH264CapabilitiesKHR>(), 32);
            assert_eq!(size_of::<VkVideoEncodeCapabilitiesKHR>(), 56);
            assert_eq!(size_of::<VkVideoEncodeH264CapabilitiesKHR>(), 72);
            assert_eq!(size_of::<VkVideoEncodeH265CapabilitiesKHR>(), 88);
        }

        let (fmt8, bd8, bps8) = vulkan_pixel_format_spec(false);
        assert_eq!(fmt8, VK_FORMAT_G8_B8R8_2PLANE_420_UNORM);
        assert_eq!(bd8, VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR);
        assert_eq!(bps8, 1);

        let (fmt10, bd10, bps10) = vulkan_pixel_format_spec(true);
        assert_eq!(fmt10, VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16);
        assert_eq!(fmt10, 1_000_156_013);
        assert_eq!(bd10, VK_VIDEO_COMPONENT_BIT_DEPTH_10_BIT_KHR);
        assert_eq!(bps10, 2);
    }

    #[test]
    fn vulkan_decode_formats_nvidia_quirk_barriers_and_native_bit_depth_unpackers() {
        assert_eq!(VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16, 1_000_156_013);
        assert_eq!(VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_444_UNORM_3PACK16, 1_000_156_016);
        assert_eq!(VK_FORMAT_G12X4_B12X4R12X4_2PLANE_420_UNORM_3PACK16, 1_000_156_023);
        assert_eq!(VK_FORMAT_G12X4_B12X4R12X4_2PLANE_422_UNORM_3PACK16, 1_000_156_025);
        assert_eq!(VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_444_UNORM_3PACK16, 1_000_156_026);
        assert_eq!(VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, 1_000_314_000);
        assert_eq!(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2, 1_000_314_001);
        assert_eq!(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, 1_000_059_001);
        assert_eq!(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES, 1_000_196_000);
        assert_eq!(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_FORMAT_INFO_KHR, 1_000_023_014);
        assert_eq!(VK_STRUCTURE_TYPE_VIDEO_FORMAT_PROPERTIES_KHR, 1_000_023_015);

        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(size_of::<VkMemoryBarrier2>(), 48);
            assert_eq!(size_of::<VkBufferMemoryBarrier2>(), 80);
            assert_eq!(size_of::<VkPhysicalDeviceDriverProperties>(), 536);
            assert_eq!(size_of::<VkPhysicalDeviceVideoFormatInfoKHR>(), 24);
            assert_eq!(size_of::<VkVideoFormatPropertiesKHR>(), 56);
        }

        // NVIDIA proprietary CTS 1.3.8.<3 quirk detection & shifting.
        assert!(nvidia_av1_order_hint_offset_quirk(
            VK_DRIVER_ID_NVIDIA_PROPRIETARY,
            VkConformanceVersion { major: 1, minor: 3, subminor: 8, patch: 2 }
        ));
        assert!(!nvidia_av1_order_hint_offset_quirk(
            VK_DRIVER_ID_NVIDIA_PROPRIETARY,
            VkConformanceVersion { major: 1, minor: 3, subminor: 8, patch: 3 }
        ));
        assert!(!nvidia_av1_order_hint_offset_quirk(
            3,
            VkConformanceVersion { major: 1, minor: 3, subminor: 8, patch: 0 }
        ));
        assert_eq!(
            shift_av1_order_hints_for_quirk([0, 10, 20, 30, 40, 50, 60, 70]),
            [10, 20, 30, 40, 50, 60, 70, 0]
        );

        // Synchronization2 decode/upload/readback barriers.
        let mem_b = decode_to_decode_memory_barrier();
        assert_eq!(mem_b.src_stage_mask, VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR);
        assert_eq!(mem_b.src_access_mask, VK_ACCESS_2_VIDEO_DECODE_WRITE_BIT_KHR);
        assert_eq!(mem_b.dst_stage_mask, VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR);
        let up_b = decode_bitstream_upload_barrier(0xAA, 4096);
        assert_eq!(up_b.src_stage_mask, VK_PIPELINE_STAGE_2_HOST_BIT);
        assert_eq!(up_b.dst_stage_mask, VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR);
        let stg_b = decode_staging_readback_barrier(0xBB, 8192);
        assert_eq!(stg_b.src_stage_mask, VK_PIPELINE_STAGE_2_TRANSFER_BIT);
        assert_eq!(stg_b.dst_stage_mask, VK_PIPELINE_STAGE_2_HOST_BIT);
        assert_eq!(stg_b.dst_access_mask, VK_ACCESS_2_HOST_READ_BIT);

        // P010 unpack preserves exact 10-bit values (including LSBs that 8-bit loses).
        let mut p010 = Vec::new();
        let expected_y10: Vec<u16> = (0..16u16).map(|i| 500 + i).collect();
        for &v in &expected_y10 {
            p010.extend_from_slice(&(v << 6).to_le_bytes());
        }
        let expected_u10 = vec![513u16, 514, 515, 516];
        let expected_v10 = vec![771u16, 772, 773, 774];
        for i in 0..4 {
            p010.extend_from_slice(&(expected_u10[i] << 6).to_le_bytes());
            p010.extend_from_slice(&(expected_v10[i] << 6).to_le_bytes());
        }
        let pic10 = unpack_p010_to_yuv420p(&p010, 4, 4, 0, 8, 32, 8).expect("p010 unpacks");
        assert_eq!(pic10.bit_depth, 10);
        assert_eq!(pic10.y16, expected_y10);
        assert_eq!(pic10.u16_plane, expected_u10);
        assert_eq!(pic10.v16_plane, expected_v10);
        assert_eq!(pic10.y[0], 125); // 500 >> 2 = 125
        assert_eq!(pic10.y[1], 125); // 501 rounds to 125 in 8-bit, exact 501 in y16!
        assert_eq!(pic10.y[2], 126); // (502 + 2) >> 2 = 126

        // P012 unpack preserves exact 12-bit values (0..=4095).
        let mut p012 = Vec::new();
        let expected_y12: Vec<u16> = (0..16u16).map(|i| 2040 + i).collect();
        for &v in &expected_y12 {
            p012.extend_from_slice(&(v << 4).to_le_bytes());
        }
        for i in 0..4u16 {
            p012.extend_from_slice(&((1024 + i) << 4).to_le_bytes());
            p012.extend_from_slice(&((3072 + i) << 4).to_le_bytes());
        }
        let pic12 = unpack_p012_to_yuv420p(&p012, 4, 4, 0, 8, 32, 8).expect("p012 unpacks");
        assert_eq!(pic12.bit_depth, 12);
        assert_eq!(pic12.y16, expected_y12);
        assert_eq!(pic12.u16_plane, vec![1024, 1025, 1026, 1027]);
        assert_eq!(pic12.v16_plane, vec![3072, 3073, 3074, 3075]);

        // 3-plane 12-bit 4:4:4 & monochrome 10-bit unpack.
        let spec444 = vulkan_decode_candidate_formats(12, false, false, false).unwrap()[0];
        assert_eq!(spec444.layout, VulkanDecodePlaneLayout::Planar3);
        let mut buf444 = Vec::new();
        for v in 0..16u16 {
            buf444.extend_from_slice(&((1000 + v) << 4).to_le_bytes());
        }
        for v in 0..16u16 {
            buf444.extend_from_slice(&((2000 + v) << 4).to_le_bytes());
        }
        for v in 0..16u16 {
            buf444.extend_from_slice(&((3000 + v) << 4).to_le_bytes());
        }
        let pic444 = unpack_3plane_to_yuv(&buf444, 4, 4, spec444, 0, 8, 32, 8, 64, 8).unwrap();
        assert_eq!(pic444.chroma_dimensions(), (4, 4));
        assert_eq!(pic444.y16[15], 1015);
        assert_eq!(pic444.u16_plane[15], 2015);
        assert_eq!(pic444.v16_plane[15], 3015);

        let spec_mono = vulkan_decode_candidate_formats(10, false, false, true).unwrap()[0];
        assert_eq!(spec_mono.layout, VulkanDecodePlaneLayout::Monochrome);
        let mut buf_mono = Vec::new();
        for v in 0..16u16 {
            buf_mono.extend_from_slice(&((700 + v) << 6).to_le_bytes());
        }
        let pic_mono = unpack_mono_to_yuv(&buf_mono, 4, 4, spec_mono, 0, 8).unwrap();
        assert!(pic_mono.mono_chrome);
        assert_eq!(pic_mono.chroma_dimensions(), (0, 0));
        assert_eq!(pic_mono.y16[0], 700);
        assert_eq!(pic_mono.y16[15], 715);
        assert!(pic_mono.u.is_empty() && pic_mono.v.is_empty());
    }

    #[test]
    fn the_av1_encoder_reports_the_codecs_the_driver_can_carry() {
        // The AV1 codec operation is a distinct bit from the H.264 and HEVC
        // ones, so a driver that carries AV1 never collides with them.
        assert_ne!(
            VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR,
            VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR
        );
        assert_ne!(
            VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR,
            VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR
        );
        assert_eq!(
            VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR
                & VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR,
            0
        );
    }

    #[test]
    fn vulkan_sync2_and_av1_decode_constants_and_barrier_dependencies_match_spec() {
        assert_eq!(VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, 9);
        assert_eq!(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, 1_000_314_002);
        assert_eq!(VK_STRUCTURE_TYPE_DEPENDENCY_INFO, 1_000_314_003);
        assert_eq!(VK_STRUCTURE_TYPE_SUBMIT_INFO_2, 1_000_314_004);
        assert_eq!(VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, 1_000_314_005);
        assert_eq!(VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, 1_000_314_006);
        assert_eq!(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES,
            1_000_314_007
        );
        assert_eq!(VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR, 1u64 << 26);
        assert_eq!(VK_ACCESS_2_VIDEO_DECODE_READ_BIT_KHR, 1u64 << 35);
        assert_eq!(VK_ACCESS_2_VIDEO_DECODE_WRITE_BIT_KHR, 1u64 << 36);
        assert_eq!(VK_STRUCTURE_TYPE_VIDEO_DECODE_AV1_CAPABILITIES_KHR, 1_000_512_000);
        assert_eq!(VK_STRUCTURE_TYPE_VIDEO_DECODE_AV1_PICTURE_INFO_KHR, 1_000_512_001);
        assert_eq!(VK_STRUCTURE_TYPE_VIDEO_DECODE_AV1_PROFILE_INFO_KHR, 1_000_512_003);
        assert_eq!(
            VK_STRUCTURE_TYPE_VIDEO_DECODE_AV1_SESSION_PARAMETERS_CREATE_INFO_KHR,
            1_000_512_004
        );
        assert_eq!(VK_STRUCTURE_TYPE_VIDEO_DECODE_AV1_DPB_SLOT_INFO_KHR, 1_000_512_005);

        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(size_of::<VkPhysicalDeviceSynchronization2Features>(), 24);
            assert_eq!(size_of::<VkSemaphoreCreateInfo>(), 24);
            assert_eq!(size_of::<VkImageMemoryBarrier2>(), 96);
            assert_eq!(size_of::<VkDependencyInfo>(), 64);
            assert_eq!(size_of::<VkSemaphoreSubmitInfo>(), 48);
            assert_eq!(size_of::<VkCommandBufferSubmitInfo>(), 32);
            assert_eq!(size_of::<VkSubmitInfo2>(), 64);
        }

        // Single-queue barrier must carry VIDEO_DECODE_BIT_KHR -> TRANSFER_BIT
        // with VIDEO_DECODE_WRITE_BIT_KHR -> TRANSFER_READ_BIT.
        let sq = decode_single_queue_to_transfer_barrier(0x1234, VK_IMAGE_LAYOUT_VIDEO_DECODE_DST_KHR);
        assert_eq!(sq.src_stage_mask, VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR);
        assert_eq!(sq.src_access_mask, VK_ACCESS_2_VIDEO_DECODE_WRITE_BIT_KHR);
        assert_eq!(sq.dst_stage_mask, VK_PIPELINE_STAGE_2_TRANSFER_BIT);
        assert_eq!(sq.dst_access_mask, VK_ACCESS_2_TRANSFER_READ_BIT);
        assert_eq!(sq.src_queue_family_index, VK_QUEUE_FAMILY_IGNORED);
        assert_eq!(sq.dst_queue_family_index, VK_QUEUE_FAMILY_IGNORED);

        let restore = decode_single_queue_restore_barrier(0x1234, VK_IMAGE_LAYOUT_VIDEO_DECODE_DST_KHR);
        assert_eq!(restore.src_stage_mask, VK_PIPELINE_STAGE_2_TRANSFER_BIT);
        assert_eq!(restore.src_access_mask, VK_ACCESS_2_TRANSFER_READ_BIT);
        assert_eq!(restore.dst_stage_mask, VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR);
        assert_eq!(
            restore.dst_access_mask,
            VK_ACCESS_2_VIDEO_DECODE_READ_BIT_KHR | VK_ACCESS_2_VIDEO_DECODE_WRITE_BIT_KHR
        );

        // Split-queue release/acquire pair must match layouts and queue families
        // exactly, carry VIDEO_DECODE_WRITE on release, and zero invalid cross-queue stages.
        let rel = decode_split_queue_release_to_transfer(
            0x5678,
            VK_IMAGE_LAYOUT_VIDEO_DECODE_DPB_KHR,
            3,
            1,
        );
        let acq = decode_split_queue_acquire_for_transfer(
            0x5678,
            VK_IMAGE_LAYOUT_VIDEO_DECODE_DPB_KHR,
            3,
            1,
        );
        assert_eq!(rel.src_stage_mask, VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR);
        assert_eq!(rel.src_access_mask, VK_ACCESS_2_VIDEO_DECODE_WRITE_BIT_KHR);
        assert_eq!(rel.dst_stage_mask, VK_PIPELINE_STAGE_2_NONE);
        assert_eq!(rel.dst_access_mask, VK_ACCESS_2_NONE);
        assert_eq!(acq.src_stage_mask, VK_PIPELINE_STAGE_2_NONE);
        assert_eq!(acq.src_access_mask, VK_ACCESS_2_NONE);
        assert_eq!(acq.dst_stage_mask, VK_PIPELINE_STAGE_2_TRANSFER_BIT);
        assert_eq!(acq.dst_access_mask, VK_ACCESS_2_TRANSFER_READ_BIT);
        assert_eq!((rel.old_layout, rel.new_layout), (acq.old_layout, acq.new_layout));
        assert_eq!(
            (rel.src_queue_family_index, rel.dst_queue_family_index),
            (3, 1)
        );
        assert_eq!(
            (acq.src_queue_family_index, acq.dst_queue_family_index),
            (3, 1)
        );

        let ret_rel = decode_split_queue_release_to_decode(
            0x5678,
            VK_IMAGE_LAYOUT_VIDEO_DECODE_DPB_KHR,
            1,
            3,
        );
        let ret_acq = decode_split_queue_acquire_for_decode(
            0x5678,
            VK_IMAGE_LAYOUT_VIDEO_DECODE_DPB_KHR,
            1,
            3,
        );
        assert_eq!(ret_rel.src_stage_mask, VK_PIPELINE_STAGE_2_TRANSFER_BIT);
        assert_eq!(ret_rel.src_access_mask, VK_ACCESS_2_TRANSFER_READ_BIT);
        assert_eq!(ret_rel.dst_stage_mask, VK_PIPELINE_STAGE_2_NONE);
        assert_eq!(ret_acq.src_stage_mask, VK_PIPELINE_STAGE_2_NONE);
        assert_eq!(ret_acq.dst_stage_mask, VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR);
        assert_eq!(
            (ret_rel.src_queue_family_index, ret_rel.dst_queue_family_index),
            (1, 3)
        );
        assert_eq!(
            (ret_acq.src_queue_family_index, ret_acq.dst_queue_family_index),
            (1, 3)
        );
    }

    #[test]
    fn vulkan_video_cbr_honors_sub_128_kbps_requests() {
        for requested_kbps in [1u32, 32, 64, 96, 127, 128, 4_000] {
            let bps = crate::encode_settings::live_bitrate_bps_u64(requested_kbps);
            let layer = build_vulkan_cbr_rate_control_layer(bps, 30);
            assert_eq!(layer.average_bitrate, u64::from(requested_kbps) * 1_000);
            assert_eq!(layer.max_bitrate, u64::from(requested_kbps) * 1_000);
            assert_eq!(layer.frame_rate_numerator, 30);
            assert_eq!(layer.frame_rate_denominator, 1);
            assert_eq!(
                crate::encode_settings::applied_bitrate_kbps_from_bps(layer.average_bitrate),
                requested_kbps
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn vulkan_disabled_reason_honors_icd_and_cpu_only_masks() {
        assert!(linux_impl::vulkan_disabled_reason(Some(""), None, None, None).is_some());
        assert!(
            linux_impl::vulkan_disabled_reason(Some("/nonexistent/icd.json"), None, None, None)
                .is_some()
        );
        assert!(linux_impl::vulkan_disabled_reason(None, Some(""), None, None).is_some());
        assert!(
            linux_impl::vulkan_disabled_reason(None, None, Some(""), Some("/nonexistent"))
                .is_some()
        );
        assert!(
            linux_impl::vulkan_disabled_reason(None, None, Some("-1"), Some("/nonexistent"))
                .is_some()
        );
        assert!(
            linux_impl::vulkan_disabled_reason(None, None, Some(""), None).is_none(),
            "CUDA_VISIBLE_DEVICES alone must not disable non-NVIDIA Vulkan drivers"
        );
        assert!(linux_impl::vulkan_disabled_reason(None, None, None, None).is_none());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn vulkan_loader_thread_serializes_concurrent_ephemeral_callers() {
        // Fall back to 2 threads (the minimum required for concurrency) if the OS
        // cannot report CPU parallelism.
        let concurrency = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2);
        let handles: Vec<_> = (0..concurrency)
            .map(|_| {
                std::thread::spawn(|| {
                    let caller_tid = std::thread::current().id();
                    let worker_tid = linux_impl::run_on_vulkan_thread(|| std::thread::current().id())
                        .expect("persistent Vulkan loader thread must answer");
                    assert_ne!(
                        caller_tid, worker_tid,
                        "Vulkan loader work must run on the dedicated persistent thread"
                    );
                    let support = vulkan_video_support();
                    (worker_tid, support)
                })
            })
            .collect();
        let mut observed_worker = None;
        let mut observed_support = None;
        for handle in handles {
            let (worker_tid, support) = handle
                .join()
                .expect("ephemeral caller thread must exit cleanly without SIGSEGV");
            if let Some(prev) = observed_worker {
                assert_eq!(prev, worker_tid, "all callers must share one persistent Vulkan loader thread");
            } else {
                observed_worker = Some(worker_tid);
            }
            if let Some(prev) = &observed_support {
                assert_eq!(prev, &support, "concurrent support probes must agree");
            } else {
                observed_support = Some(support);
            }
        }
    }
}
