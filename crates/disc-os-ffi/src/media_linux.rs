//! The Linux video acceleration interfaces.
//!
//! Two interfaces are asked what the machine can encode: the driver library
//! the graphics stack publishes, and the graphics interface the machine's
//! driver stack publishes. Both are read only from here: the product asks
//! what the machine has and never drives either interface from this crate.

use std::{
    ffi::{c_void, CString},
    os::fd::AsRawFd,
    ptr::{null, null_mut},
};

type P = *mut c_void;

/// The codec a Linux encoder produces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoCodec {
    /// The baseline codec.
    H264,
    /// The high efficiency codec.
    Hevc,
    /// The newest codec.
    Av1,
}

/// The picture format a Linux encoder is fed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelFormat {
    /// Eight bit samples, four two zero.
    Nv12,
    /// Ten bit samples, four two zero, each sample in a sixteen bit word.
    P010,
}

/// The interface an encoder was found through.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncoderInterface {
    /// NVIDIA NVENC (`libnvidia-encode.so.1` + CUDA driver).
    Nvenc,
    /// The driver library the graphics stack publishes (VA-API).
    DriverLibrary,
    /// The graphics interface the machine's driver stack publishes (Vulkan Video).
    GraphicsInterface,
}

/// One encoder the machine's driver stack offers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncoderFamily {
    /// The codec the encoder produces.
    pub codec: VideoCodec,
    /// The picture format the encoder is fed.
    pub pixel_format: PixelFormat,
    /// The interface the encoder was found through.
    pub interface: EncoderInterface,
}

/// The encoders the machine's driver stack offers.
///
/// The driver library is asked first and the graphics interface second. A
/// codec both of them offer is reported once, at the deepest picture format
/// it is offered at, because that is the picture the machine's own encoder
/// can take. The interface that offers that picture is the one that is
/// named.
pub fn encoder_families() -> Vec<EncoderFamily> {
    let mut families: Vec<EncoderFamily> = Vec::new();
    for family in nvenc_families()
        .into_iter()
        .chain(driver_library_families())
        .chain(graphics_interface_families())
    {
        match families.iter_mut().find(|known| known.codec == family.codec) {
            Some(known) => {
                if family.pixel_format == PixelFormat::P010
                    && known.pixel_format != PixelFormat::P010
                {
                    known.pixel_format = family.pixel_format;
                    known.interface = family.interface;
                }
            }
            None => families.push(family),
        }
    }
    families
}

#[link(name = "dl")]
extern "C" {
    fn dlopen(n: *const std::ffi::c_char, f: i32) -> P;
    fn dlsym(lib: P, n: *const u8) -> P;
}

/// Open a shared library, or nothing when the machine does not have it.
fn open(name: &str) -> Option<P> {
    let name = CString::new(name).ok()?;
    // SAFETY: the name is a NUL-terminated C string and RTLD_NOW is a valid
    // flag.
    let handle = unsafe { dlopen(name.as_ptr(), 2) };
    if handle.is_null() {
        None
    } else {
        Some(handle)
    }
}

/// Look a name up in an open library.
fn lookup(handle: P, name: &str) -> Option<P> {
    let name = CString::new(name).ok()?;
    // SAFETY: the handle came from dlopen and the name is a NUL-terminated
    // C string.
    let symbol = unsafe { dlsym(handle, name.as_ptr() as *const u8) };
    if symbol.is_null() {
        None
    } else {
        Some(symbol)
    }
}

/// The render node the driver library is asked about.
///
/// The first render node the machine publishes is the one that is asked
/// about; a machine with no render node has no hardware encoder to find.
fn render_node() -> Option<std::fs::File> {
    for node in ["/dev/dri/renderD128", "/dev/dri/renderD129"] {
        if let Ok(file) = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(node)
        {
            return Some(file);
        }
    }
    None
}

// The driver library's profiles.
const PROFILE_H264_MAIN: i32 = 6;
const PROFILE_HEVC_MAIN: i32 = 17;
const PROFILE_HEVC_MAIN10: i32 = 18;
const PROFILE_AV1_PROFILE0: i32 = 32;
/// The entry point an encoder is driven through.
const ENTRY_POINT_ENCODE: i32 = 6;
/// The status that means the driver took the request.
const STATUS_SUCCESS: i32 = 0;
/// The attribute that names the picture format the encoder takes.
const CONFIG_ATTRIB_RT_FORMAT: i32 = 0;
/// The flag that asks the driver to fill the attribute's value in.
const CONFIG_ATTRIB_GETTABLE: u32 = 0x0000_0001;
/// The picture format an encoder takes, eight bits a sample.
const RT_FORMAT_YUV420: u32 = 0x0000_0001;
/// The picture format an encoder takes, ten bits a sample.
const RT_FORMAT_YUV420_10: u32 = 0x0000_0100;

/// One attribute the driver library is asked about.
///
/// The layout is the one the driver library publishes: the attribute's kind,
/// the flags that say how it may be used, the size of the value and the
/// value itself.
#[repr(C)]
struct VaConfigAttrib {
    kind: i32,
    flags: u32,
    size: u32,
    value: *mut c_void,
}

type VaGetDisplay = unsafe extern "C" fn(fd: i32) -> P;
type VaInitialize = unsafe extern "C" fn(dpy: P, major: *mut i32, minor: *mut i32) -> i32;
type VaCreateConfig = unsafe extern "C" fn(
    dpy: P,
    profile: i32,
    entrypoint: i32,
    attribs: *const VaConfigAttrib,
    count: i32,
    config: *mut u32,
) -> i32;
type VaDestroyConfig = unsafe extern "C" fn(dpy: P, config: u32) -> i32;
type VaTerminate = unsafe extern "C" fn(dpy: P) -> i32;

/// The encoders the driver library offers.
///
/// Every profile is asked for at every picture depth. The driver is asked
/// whether the entry point takes that picture format and answers for itself,
/// so the answer names the pairs the machine really has rather than the ones
/// it was asked about. A machine with no driver library or no render node
/// has no hardware encoder to find, and the answer is empty.
fn driver_library_families() -> Vec<EncoderFamily> {
    let Some(handle) = open("libva.so.2") else {
        return Vec::new();
    };
    let (Some(get_display), Some(initialize), Some(create), Some(destroy), Some(terminate)) = (
        lookup(handle, "vaGetDisplayDRM"),
        lookup(handle, "vaInitialize"),
        lookup(handle, "vaCreateConfig"),
        lookup(handle, "vaDestroyConfig"),
        lookup(handle, "vaTerminate"),
    ) else {
        return Vec::new();
    };
    let Some(node) = render_node() else {
        return Vec::new();
    };
    // SAFETY: every entry point was found in the library that was opened,
    // and each one is called with the arguments its interface takes.
    let (get_display, initialize, create, destroy, terminate) = unsafe {
        (
            std::mem::transmute::<P, VaGetDisplay>(get_display),
            std::mem::transmute::<P, VaInitialize>(initialize),
            std::mem::transmute::<P, VaCreateConfig>(create),
            std::mem::transmute::<P, VaDestroyConfig>(destroy),
            std::mem::transmute::<P, VaTerminate>(terminate),
        )
    };
    // SAFETY: the render node is open for as long as the file is held.
    let display = unsafe { get_display(node.as_raw_fd()) };
    if display.is_null() {
        return Vec::new();
    }
    let (mut major, mut minor) = (0, 0);
    // SAFETY: the display came from the driver library and the version
    // pointers are live for the call.
    if unsafe { initialize(display, &mut major, &mut minor) } != STATUS_SUCCESS {
        return Vec::new();
    }
    let mut families = Vec::new();
    for (profile, codec) in [
        (PROFILE_H264_MAIN, VideoCodec::H264),
        (PROFILE_HEVC_MAIN, VideoCodec::Hevc),
        (PROFILE_HEVC_MAIN10, VideoCodec::Hevc),
        (PROFILE_AV1_PROFILE0, VideoCodec::Av1),
    ] {
        for (render, format) in [
            (RT_FORMAT_YUV420, PixelFormat::Nv12),
            (RT_FORMAT_YUV420_10, PixelFormat::P010),
        ] {
            let mut config = 0u32;
            let attrib = VaConfigAttrib {
                kind: CONFIG_ATTRIB_RT_FORMAT,
                flags: CONFIG_ATTRIB_GETTABLE,
                size: 4,
                value: &render as *const u32 as *mut c_void,
            };
            // SAFETY: the display is live, the attribute list is live for the
            // call and the configuration is written into a live variable.
            let status = unsafe {
                create(
                    display,
                    profile,
                    ENTRY_POINT_ENCODE,
                    &attrib,
                    1,
                    &mut config,
                )
            };
            if status != STATUS_SUCCESS {
                continue;
            }
            families.push(EncoderFamily {
                codec,
                pixel_format: format,
                interface: EncoderInterface::DriverLibrary,
            });
            // SAFETY: the configuration was made by the driver and is
            // destroyed with the display it belongs to.
            unsafe { destroy(display, config) };
        }
    }
    // SAFETY: the display was initialized by the driver library.
    unsafe { terminate(display) };
    families
}

// The graphics interface's video constants.
const STRUCTURE_APPLICATION_INFO: u32 = 0;
const STRUCTURE_INSTANCE_CREATE_INFO: u32 = 1;
const STRUCTURE_VIDEO_PROFILE_INFO: u32 = 1000023000;
const STRUCTURE_VIDEO_CAPABILITIES: u32 = 1000023001;
const STRUCTURE_VIDEO_PROFILE_LIST_INFO: u32 = 1000023013;
/// The video operation that codes the baseline codec.
const OPERATION_ENCODE_H264: u32 = 0x0001_0000;
/// The video operation that codes the high efficiency codec.
const OPERATION_ENCODE_H265: u32 = 0x0002_0000;
/// The video operation that codes the newest codec.
const OPERATION_ENCODE_AV1: u32 = 0x0004_0000;
/// Four two zero.
const SUBSAMPLING_420: u32 = 0x0000_0002;
/// Eight bits a sample.
const BIT_DEPTH_8: u32 = 0x0000_0001;
/// Ten bits a sample.
const BIT_DEPTH_10: u32 = 0x0000_0004;
/// The result that means the interface took the request.
const RESULT_SUCCESS: i32 = 0;
/// The version one point one of the interface.
const API_VERSION_1_1: u32 = (1 << 22) | (1 << 12);
/// The extension that publishes the video interfaces.
const VIDEO_QUEUE_EXTENSION: &str = "VK_KHR_video_queue";

#[repr(C)]
struct VkApplicationInfo {
    kind: u32,
    next: *const c_void,
    application_name: *const i8,
    application_version: u32,
    engine_name: *const i8,
    engine_version: u32,
    api_version: u32,
}

#[repr(C)]
struct VkInstanceCreateInfo {
    kind: u32,
    next: *const c_void,
    flags: u32,
    application_info: *const VkApplicationInfo,
    enabled_layer_count: u32,
    enabled_layer_names: *const *const i8,
    enabled_extension_count: u32,
    enabled_extension_names: *const *const i8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkExtensionProperties {
    name: [u8; 256],
    spec_version: u32,
    extension_version: u32,
}

#[repr(C)]
struct VkVideoProfileInfo {
    kind: u32,
    next: *const c_void,
    codec_operation: u32,
    chroma_subsampling: u32,
    luma_bit_depth: u32,
    chroma_bit_depth: u32,
}

#[repr(C)]
struct VkVideoProfileListInfo {
    kind: u32,
    next: *const c_void,
    profile_count: u32,
    profiles: *const VkVideoProfileInfo,
}

#[repr(C)]
struct VkExtent2D {
    width: u32,
    height: u32,
}

#[repr(C)]
struct VkVideoCapabilities {
    kind: u32,
    next: *mut c_void,
    flags: u32,
    minimum_buffer_offset_alignment: u64,
    minimum_buffer_size_alignment: u64,
    access_granularity: VkExtent2D,
    minimum_coded_extent: VkExtent2D,
    maximum_coded_extent: VkExtent2D,
    maximum_dpb_slots: u32,
    maximum_active_reference_pictures: u32,
    header_version: VkExtensionProperties,
}

type VkGetInstanceProcAddr = unsafe extern "C" fn(instance: P, name: *const i8) -> P;
type VkCreateInstance = unsafe extern "C" fn(
    info: *const VkInstanceCreateInfo,
    allocator: P,
    instance: *mut P,
) -> i32;
type VkDestroyInstance = unsafe extern "C" fn(instance: P, allocator: P);
type VkEnumerateInstanceExtensionProperties = unsafe extern "C" fn(
    layer: *const i8,
    count: *mut u32,
    properties: *mut VkExtensionProperties,
) -> i32;
type VkEnumeratePhysicalDevices = unsafe extern "C" fn(
    instance: P,
    count: *mut u32,
    devices: *mut P,
) -> i32;
type VkGetPhysicalDeviceVideoCapabilities = unsafe extern "C" fn(
    device: P,
    profile: *const VkVideoProfileInfo,
    capabilities: *mut VkVideoCapabilities,
) -> i32;

/// The encoders the graphics interface offers.
///
/// Every physical device is asked about every codec at every depth, and the
/// interface decides which pairs it takes.
fn graphics_interface_families() -> Vec<EncoderFamily> {
    let Some(handle) = open("libvulkan.so.1") else {
        return Vec::new();
    };
    let Some(address) = lookup(handle, "vkGetInstanceProcAddr") else {
        return Vec::new();
    };
    // SAFETY: the address was found in the library that was opened, and it
    // is called with the arguments its interface takes.
    let (get_proc, create_instance, destroy_instance, enumerate_extensions) = unsafe {
        (
            std::mem::transmute::<P, VkGetInstanceProcAddr>(address),
            std::mem::transmute::<P, VkCreateInstance>(lookup(handle, "vkCreateInstance").unwrap_or(null_mut())),
            std::mem::transmute::<P, VkDestroyInstance>(lookup(handle, "vkDestroyInstance").unwrap_or(null_mut())),
            std::mem::transmute::<P, VkEnumerateInstanceExtensionProperties>(
                lookup(handle, "vkEnumerateInstanceExtensionProperties").unwrap_or(null_mut()),
            ),
        )
    };
    if create_instance as P == null_mut()
        || destroy_instance as P == null_mut()
        || enumerate_extensions as P == null_mut()
    {
        return Vec::new();
    }
    if !has_video_queue(enumerate_extensions) {
        return Vec::new();
    }
    let Some(instance) = open_instance(create_instance) else {
        return Vec::new();
    };
    let mut families = Vec::new();
    // SAFETY: the instance was created by the interface and every entry
    // point is looked up in it.
    unsafe {
        let enumerate = get_proc(instance, c"vkEnumeratePhysicalDevices".as_ptr().cast());
        let capabilities = get_proc(instance, c"vkGetPhysicalDeviceVideoCapabilitiesKHR".as_ptr().cast());
        if enumerate.is_null() || capabilities.is_null() {
            destroy_instance(instance, null_mut());
            return Vec::new();
        }
        let enumerate: VkEnumeratePhysicalDevices = std::mem::transmute(enumerate);
        let capabilities: VkGetPhysicalDeviceVideoCapabilities = std::mem::transmute(capabilities);
        let mut count = 0u32;
        if enumerate(instance, &mut count, null_mut()) == RESULT_SUCCESS && count > 0 {
            let mut devices = vec![null_mut(); count as usize];
            if enumerate(instance, &mut count, devices.as_mut_ptr()) == RESULT_SUCCESS {
                for device in devices.iter().take(count as usize) {
                    families.extend(device_families(*device, capabilities));
                }
            }
        }
        destroy_instance(instance, null_mut());
    }
    families
}

/// Whether the interface publishes the video interfaces at all.
fn has_video_queue(enumerate: VkEnumerateInstanceExtensionProperties) -> bool {
    let mut count = 0u32;
    // SAFETY: the count pointer is live and the properties pointer is null,
    // which is how the interface is asked how many there are.
    if unsafe { enumerate(null(), &mut count, null_mut()) } != RESULT_SUCCESS || count == 0 {
        return false;
    }
    let mut properties = vec![
        VkExtensionProperties {
            name: [0; 256],
            spec_version: 0,
            extension_version: 0,
        };
        count as usize
    ];
    // SAFETY: the properties array holds exactly the number of entries the
    // interface counted.
    if unsafe { enumerate(null(), &mut count, properties.as_mut_ptr()) } != RESULT_SUCCESS {
        return false;
    }
    properties.iter().any(|property| {
        let name = property
            .name
            .iter()
            .take_while(|byte| **byte != 0)
            .map(|byte| *byte as char)
            .collect::<String>();
        name == VIDEO_QUEUE_EXTENSION
    })
}

/// Open an interface instance with the video extension turned on.
fn open_instance(create_instance: VkCreateInstance) -> Option<P> {
    let name = CString::new(VIDEO_QUEUE_EXTENSION).ok()?;
    let names = [name.as_ptr()];
    let application = VkApplicationInfo {
        kind: STRUCTURE_APPLICATION_INFO,
        next: null(),
        application_name: null(),
        application_version: 0,
        engine_name: null(),
        engine_version: 0,
        api_version: API_VERSION_1_1,
    };
    let info = VkInstanceCreateInfo {
        kind: STRUCTURE_INSTANCE_CREATE_INFO,
        next: null(),
        flags: 0,
        application_info: &application,
        enabled_layer_count: 0,
        enabled_layer_names: null(),
        enabled_extension_count: 1,
        enabled_extension_names: names.as_ptr().cast(),
    };
    let mut instance = null_mut();
    // SAFETY: the description is live for the call and the instance is
    // written into a live variable.
    if unsafe { create_instance(&info, null_mut(), &mut instance) } != RESULT_SUCCESS {
        return None;
    }
    Some(instance)
}

/// The encoders one physical device offers.
fn device_families(device: P, capabilities: VkGetPhysicalDeviceVideoCapabilities) -> Vec<EncoderFamily> {
    let mut families = Vec::new();
    for (operation, codec) in [
        (OPERATION_ENCODE_H264, VideoCodec::H264),
        (OPERATION_ENCODE_H265, VideoCodec::Hevc),
        (OPERATION_ENCODE_AV1, VideoCodec::Av1),
    ] {
        for (depth, format) in [
            (BIT_DEPTH_8, PixelFormat::Nv12),
            (BIT_DEPTH_10, PixelFormat::P010),
        ] {
            let mut profile = VkVideoProfileInfo {
                kind: STRUCTURE_VIDEO_PROFILE_INFO,
                next: null(),
                codec_operation: operation,
                chroma_subsampling: SUBSAMPLING_420,
                luma_bit_depth: depth,
                chroma_bit_depth: depth,
            };
            let list = VkVideoProfileListInfo {
                kind: STRUCTURE_VIDEO_PROFILE_LIST_INFO,
                next: null(),
                profile_count: 1,
                profiles: &profile,
            };
            profile.next = &list as *const VkVideoProfileListInfo as *const c_void;
            let mut caps = VkVideoCapabilities {
                kind: STRUCTURE_VIDEO_CAPABILITIES,
                next: null_mut(),
                flags: 0,
                minimum_buffer_offset_alignment: 0,
                minimum_buffer_size_alignment: 0,
                access_granularity: VkExtent2D {
                    width: 0,
                    height: 0,
                },
                minimum_coded_extent: VkExtent2D {
                    width: 0,
                    height: 0,
                },
                maximum_coded_extent: VkExtent2D {
                    width: 0,
                    height: 0,
                },
                maximum_dpb_slots: 0,
                maximum_active_reference_pictures: 0,
                header_version: VkExtensionProperties {
                    name: [0; 256],
                    spec_version: 0,
                    extension_version: 0,
                },
            };
            // SAFETY: the profile chain is live for the call and the
            // capabilities are written into a live variable.
            if unsafe { capabilities(device, &profile, &mut caps) } == RESULT_SUCCESS {
                families.push(EncoderFamily {
                    codec,
                    pixel_format: format,
                    interface: EncoderInterface::GraphicsInterface,
                });
            }
        }
    }
    families
}

// ---------------------------------------------------------------------------
// Live NVIDIA NVENC H.264 Hardware Encoder (`libcuda.so.1` + `libnvidia-encode.so.1`)
// ---------------------------------------------------------------------------

const NVENC_MAJOR: u32 = 12;
const NVENC_MINOR: u32 = 0;
const NVENCAPI_VERSION: u32 = NVENC_MAJOR | (NVENC_MINOR << 24);
const fn nvenc_struct_ver(ver: u32) -> u32 {
    NVENCAPI_VERSION | (ver << 16) | (0x7 << 28)
}

const NV_ENC_SUCCESS: i32 = 0;
const NV_ENC_ERR_NEED_MORE_INPUT: i32 = 17;
const NV_ENC_DEVICE_TYPE_CUDA: u32 = 1;
const NV_ENC_BUFFER_FORMAT_NV12: u32 = 0x0000_0001;
const NV_ENC_BUFFER_FORMAT_YUV420_10BIT: u32 = 0x0000_0100;
const NV_ENC_PIC_STRUCT_FRAME: u32 = 0x01;
const NV_ENC_PIC_FLAG_FORCEIDR: u32 = 0x02;
const NV_ENC_PIC_FLAG_OUTPUT_SPSPPS: u32 = 0x04;
const NV_ENC_PIC_FLAG_EOS: u32 = 0x08;
const NV_ENC_PARAMS_FRAME_FIELD_MODE_FRAME: u32 = 0x01;
const NV_ENC_PARAMS_RC_CBR: u32 = 0x02;
const NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY: u32 = 3;

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
struct NvGuid {
    d1: u32,
    d2: u16,
    d3: u16,
    d4: [u8; 8],
}

const NV_ENC_CODEC_H264_GUID: NvGuid = NvGuid {
    d1: 0x6bc82762,
    d2: 0x4e63,
    d3: 0x4ca4,
    d4: [0xaa, 0x85, 0x1e, 0x50, 0xf3, 0x21, 0xf6, 0xbf],
};
const NV_ENC_CODEC_HEVC_GUID: NvGuid = NvGuid {
    d1: 0x790cdc88,
    d2: 0x4522,
    d3: 0x4d7b,
    d4: [0x94, 0x25, 0xbd, 0xa9, 0x97, 0x5f, 0x76, 0x03],
};
const NV_ENC_CODEC_AV1_GUID: NvGuid = NvGuid {
    d1: 0x0a352289,
    d2: 0x0aa7,
    d3: 0x4759,
    d4: [0x86, 0x2d, 0x5d, 0x15, 0xcd, 0x16, 0xd2, 0x54],
};
const NV_ENC_PRESET_P4_GUID: NvGuid = NvGuid {
    d1: 0x90a7b826,
    d2: 0xdf06,
    d3: 0x4862,
    d4: [0xb9, 0xd2, 0xcd, 0x6d, 0x73, 0xa0, 0x86, 0x81],
};
const NV_ENC_H264_PROFILE_MAIN_GUID: NvGuid = NvGuid {
    d1: 0x60b5c1d4,
    d2: 0x67fe,
    d3: 0x4790,
    d4: [0x94, 0xd5, 0xc4, 0x72, 0x6d, 0x7b, 0x6e, 0x6d],
};
const NV_ENC_HEVC_PROFILE_MAIN_GUID: NvGuid = NvGuid {
    d1: 0xb514c39a,
    d2: 0xb55b,
    d3: 0x40fa,
    d4: [0x87, 0x8f, 0xf1, 0x25, 0x3b, 0x4d, 0xfd, 0xec],
};
const NV_ENC_HEVC_PROFILE_MAIN10_GUID: NvGuid = NvGuid {
    d1: 0xfa4d2b6c,
    d2: 0x3a5b,
    d3: 0x411a,
    d4: [0x80, 0x18, 0x0a, 0x3f, 0x5e, 0x3c, 0x9b, 0x55],
};
const NV_ENC_AV1_PROFILE_MAIN_GUID: NvGuid = NvGuid {
    d1: 0x5f2a39f5,
    d2: 0xf14e,
    d3: 0x4f95,
    d4: [0x9a, 0x9e, 0xb7, 0x6d, 0x56, 0x8f, 0xcf, 0x97],
};

#[repr(C)]
struct NvEncOpenSessionExParams {
    version: u32,
    device_type: u32,
    device: P,
    reserved: P,
    api_version: u32,
    reserved1: [u32; 253],
    reserved2: [P; 64],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NvEncQp {
    inter_p: u32,
    inter_b: u32,
    intra: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NvEncRcParams {
    version: u32,
    rate_control_mode: u32,
    const_qp: NvEncQp,
    average_bitrate: u32,
    max_bitrate: u32,
    vbv_buffer_size: u32,
    vbv_initial_delay: u32,
    flags: u32,
    min_qp: NvEncQp,
    max_qp: NvEncQp,
    initial_rc_qp: NvEncQp,
    temporal_layer_idx_mask: u32,
    temporal_layer_qp: [u8; 8],
    target_quality: u8,
    target_quality_lsb: u8,
    lookahead_depth: u16,
    low_delay_keyframe_scale: u8,
    y_dc_qp_offset: i8,
    u_dc_qp_offset: i8,
    v_dc_qp_offset: i8,
    qp_map_mode: u32,
    multi_pass: u32,
    alpha_layer_bitrate_ratio: u32,
    cb_qp_offset: i8,
    cr_qp_offset: i8,
    reserved2: u16,
    reserved: [u32; 4],
}

/// Exact 1792-byte union storage matching `NV_ENC_CODEC_CONFIG` (v12.0 ABI).
/// Offset 0 is `NV_ENC_CONFIG_H264::flags` (bit 12 = `repeatSPSPPS`),
/// offset 4 is `level`, offset 8 is `idrPeriod`.
#[repr(C)]
#[derive(Clone, Copy)]
struct NvEncCodecConfig {
    h264_flags: u32,
    h264_level: u32,
    h264_idr_period: u32,
    tail_u32: [u32; 316],
    _pad: u32,
    reserved2: [P; 64],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NvEncConfig {
    version: u32,
    profile_guid: NvGuid,
    gop_length: u32,
    frame_interval_p: i32,
    monochrome_encoding: u32,
    frame_field_mode: u32,
    mv_precision: u32,
    rc_params: NvEncRcParams,
    encode_codec_config: NvEncCodecConfig,
    reserved: [u32; 278],
    reserved2: [P; 64],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NvEncPresetConfig {
    version: u32,
    preset_cfg: NvEncConfig,
    reserved1: [u32; 255],
    reserved2: [P; 64],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NvEncInitParams {
    version: u32,
    encode_guid: NvGuid,
    preset_guid: NvGuid,
    encode_width: u32,
    encode_height: u32,
    dar_width: u32,
    dar_height: u32,
    frame_rate_num: u32,
    frame_rate_den: u32,
    enable_encode_async: u32,
    enable_ptd: u32,
    flags: u32,
    priv_data_size: u32,
    priv_data: P,
    encode_config: *mut NvEncConfig,
    max_encode_width: u32,
    max_encode_height: u32,
    max_me_hint_counts: [u32; 8],
    tuning_info: u32,
    buffer_format: u32,
    reserved: [u32; 287],
    reserved2: [P; 64],
}

#[repr(C)]
struct NvEncReconfigureParams {
    version: u32,
    re_init: NvEncInitParams,
    flags: u32,
}

#[repr(C)]
struct NvEncCreateInputBuffer {
    version: u32,
    width: u32,
    height: u32,
    memory_heap: u32,
    buffer_fmt: u32,
    reserved: u32,
    input_buffer: P,
    sys_mem_buffer: P,
    reserved1: [u32; 57],
    reserved2: [P; 63],
}

#[repr(C)]
struct NvEncCreateBitstreamBuffer {
    version: u32,
    size: u32,
    memory_heap: u32,
    reserved: u32,
    bitstream_buffer: P,
    bitstream_buffer_ptr: P,
    reserved1: [u32; 58],
    reserved2: [P; 64],
}

#[repr(C)]
struct NvEncLockInputBuffer {
    version: u32,
    flags: u32,
    input_buffer: P,
    buffer_data_ptr: P,
    pitch: u32,
    reserved1: [u32; 251],
    reserved2: [P; 64],
}

#[repr(C)]
struct NvEncPicParams {
    version: u32,
    input_width: u32,
    input_height: u32,
    input_pitch: u32,
    encode_pic_flags: u32,
    frame_idx: u32,
    input_timestamp: u64,
    input_duration: u64,
    input_buffer: P,
    output_bitstream: P,
    completion_event: P,
    buffer_fmt: u32,
    picture_struct: u32,
    picture_type: u32,
    // Exact 1552-byte `NV_ENC_CODEC_PIC_PARAMS` union storage (8-byte aligned).
    codec_pic_params: [u64; 194],
    me_hint_counts: [u32; 8],
    me_external_hints: P,
    reserved1: [u32; 6],
    reserved2: [P; 2],
    qp_delta_map: P,
    qp_delta_map_size: u32,
    reserved_bit_fields: u32,
    me_hint_ref_pic_dist: [u16; 2],
    alpha_buffer: P,
    me_external_sb_hints: P,
    me_sb_hints_count: u32,
    reserved3: [u32; 285],
    reserved4: [P; 58],
}

#[repr(C)]
struct NvEncLockBitstream {
    version: u32,
    flags: u32,
    output_bitstream: P,
    slice_offsets: *mut u32,
    frame_idx: u32,
    hw_encode_status: u32,
    num_slices: u32,
    bitstream_size_in_bytes: u32,
    output_timestamp: u64,
    output_duration: u64,
    bitstream_buffer_ptr: P,
    picture_type: u32,
    picture_struct: u32,
    frame_avg_qp: u32,
    frame_satd: u32,
    ltr_frame_idx: u32,
    ltr_frame_bitmap: u32,
    temporal_id: u32,
    reserved: [u32; 12],
    intra_mb_count: u32,
    inter_mb_count: u32,
    average_mvx: i32,
    average_mvy: i32,
    alpha_layer_size_in_bytes: u32,
    reserved1: [u32; 218],
    reserved2: [P; 64],
}

#[repr(C)]
struct NvEncodeApiFunctionList {
    version: u32,
    reserved: u32,
    open_encode_session: P,
    get_encode_guid_count: Option<unsafe extern "C" fn(P, *mut u32) -> i32>,
    get_encode_profile_guid_count: P,
    get_encode_profile_guids: P,
    get_encode_guids: Option<unsafe extern "C" fn(P, *mut NvGuid, u32, *mut u32) -> i32>,
    get_input_format_count: P,
    get_input_formats: P,
    get_encode_caps: P,
    get_encode_preset_count: P,
    get_encode_preset_guids: P,
    get_encode_preset_config: P,
    initialize_encoder: Option<unsafe extern "C" fn(P, *mut NvEncInitParams) -> i32>,
    create_input_buffer: Option<unsafe extern "C" fn(P, *mut NvEncCreateInputBuffer) -> i32>,
    destroy_input_buffer: Option<unsafe extern "C" fn(P, P) -> i32>,
    create_bitstream_buffer: Option<unsafe extern "C" fn(P, *mut NvEncCreateBitstreamBuffer) -> i32>,
    destroy_bitstream_buffer: Option<unsafe extern "C" fn(P, P) -> i32>,
    encode_picture: Option<unsafe extern "C" fn(P, *mut NvEncPicParams) -> i32>,
    lock_bitstream: Option<unsafe extern "C" fn(P, *mut NvEncLockBitstream) -> i32>,
    unlock_bitstream: Option<unsafe extern "C" fn(P, P) -> i32>,
    lock_input_buffer: Option<unsafe extern "C" fn(P, *mut NvEncLockInputBuffer) -> i32>,
    unlock_input_buffer: Option<unsafe extern "C" fn(P, P) -> i32>,
    get_encode_stats: P,
    get_sequence_params: P,
    register_async_event: P,
    unregister_async_event: P,
    map_input_resource: P,
    unmap_input_resource: P,
    destroy_encoder: Option<unsafe extern "C" fn(P) -> i32>,
    invalidate_ref_frames: P,
    open_encode_session_ex: Option<unsafe extern "C" fn(*mut NvEncOpenSessionExParams, *mut P) -> i32>,
    register_resource: P,
    unregister_resource: P,
    reconfigure_encoder: Option<unsafe extern "C" fn(P, *mut NvEncReconfigureParams) -> i32>,
    reserved1: P,
    create_mv_buffer: P,
    destroy_mv_buffer: P,
    run_me_only: P,
    get_last_error_string: P,
    set_io_cuda_streams: P,
    get_encode_preset_config_ex: Option<
        unsafe extern "C" fn(P, NvGuid, NvGuid, u32, *mut NvEncPresetConfig) -> i32,
    >,
    get_sequence_param_ex: P,
    reserved2: [P; 277],
}

type CuInit = unsafe extern "C" fn(u32) -> i32;
type CuDeviceGetCount = unsafe extern "C" fn(*mut i32) -> i32;
type CuDeviceGet = unsafe extern "C" fn(*mut i32, i32) -> i32;
type CuCtxCreate = unsafe extern "C" fn(*mut P, u32, i32) -> i32;
type CuCtxDestroy = unsafe extern "C" fn(P) -> i32;
type NvEncGetMaxVer = unsafe extern "C" fn(*mut u32) -> i32;
type NvEncCreateInstance = unsafe extern "C" fn(*mut NvEncodeApiFunctionList) -> i32;

struct CudaCtxGuard {
    ctx: P,
    destroy: CuCtxDestroy,
}

impl Drop for CudaCtxGuard {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            // SAFETY: destroys the CUDA context created by `cuCtxCreate_v2`.
            unsafe { (self.destroy)(self.ctx) };
        }
    }
}

fn open_cuda_and_nvenc() -> Result<(CudaCtxGuard, NvEncodeApiFunctionList, P), String> {
    if std::env::var("CUDA_VISIBLE_DEVICES")
        .is_ok_and(|v| v.trim().is_empty() || v.trim() == "-1")
    {
        return Err("CUDA disabled by CUDA_VISIBLE_DEVICES".into());
    }
    let cuda_lib = open("libcuda.so.1").ok_or("libcuda.so.1 not present")?;
    let nvenc_lib = open("libnvidia-encode.so.1").ok_or("libnvidia-encode.so.1 not present")?;
    let (Some(cu_init), Some(cu_count), Some(cu_get), Some(cu_ctx_create), Some(cu_ctx_destroy)) = (
        lookup(cuda_lib, "cuInit"),
        lookup(cuda_lib, "cuDeviceGetCount"),
        lookup(cuda_lib, "cuDeviceGet"),
        lookup(cuda_lib, "cuCtxCreate_v2"),
        lookup(cuda_lib, "cuCtxDestroy_v2"),
    ) else {
        return Err("Missing CUDA driver symbols for NVENC".into());
    };
    let (Some(max_ver_sym), Some(create_inst_sym)) = (
        lookup(nvenc_lib, "NvEncodeAPIGetMaxSupportedVersion"),
        lookup(nvenc_lib, "NvEncodeAPICreateInstance"),
    ) else {
        return Err("Missing NVENC entry points".into());
    };
    // SAFETY: symbols were loaded from `libcuda.so.1` and `libnvidia-encode.so.1` with exact C ABI.
    let (cu_init, cu_count, cu_get, cu_ctx_create, cu_ctx_destroy, max_ver_fn, create_inst_fn) =
        unsafe {
            (
                std::mem::transmute::<P, CuInit>(cu_init),
                std::mem::transmute::<P, CuDeviceGetCount>(cu_count),
                std::mem::transmute::<P, CuDeviceGet>(cu_get),
                std::mem::transmute::<P, CuCtxCreate>(cu_ctx_create),
                std::mem::transmute::<P, CuCtxDestroy>(cu_ctx_destroy),
                std::mem::transmute::<P, NvEncGetMaxVer>(max_ver_sym),
                std::mem::transmute::<P, NvEncCreateInstance>(create_inst_sym),
            )
        };
    let mut drv_max_ver = 0u32;
    // SAFETY: `drv_max_ver` is a valid writable u32 slot.
    if unsafe { max_ver_fn(&mut drv_max_ver) } != NV_ENC_SUCCESS {
        return Err("NvEncodeAPIGetMaxSupportedVersion failed".into());
    }
    let drv_major = drv_max_ver >> 4;
    if drv_major < NVENC_MAJOR {
        return Err(format!(
            "NVIDIA driver supports NVENC v{drv_major}.{}, need >= v{NVENC_MAJOR}.0",
            drv_max_ver & 0xF
        ));
    }
    // SAFETY: CUDA initialization and primary device context creation.
    if unsafe { cu_init(0) } != 0 {
        return Err("cuInit failed".into());
    }
    let mut dev_count = 0i32;
    if unsafe { cu_count(&mut dev_count) } != 0 || dev_count <= 0 {
        return Err("No CUDA devices found for NVENC".into());
    }
    let mut dev = 0i32;
    if unsafe { cu_get(&mut dev, 0) } != 0 {
        return Err("cuDeviceGet(0) failed".into());
    }
    let mut ctx = null_mut();
    if unsafe { cu_ctx_create(&mut ctx, 0, dev) } != 0 || ctx.is_null() {
        return Err("cuCtxCreate_v2 failed".into());
    }
    let cuda_guard = CudaCtxGuard {
        ctx,
        destroy: cu_ctx_destroy,
    };

    // SAFETY: zero-initialized function list table filled by `NvEncodeAPICreateInstance`.
    let mut api: NvEncodeApiFunctionList = unsafe { std::mem::zeroed() };
    api.version = nvenc_struct_ver(2);
    let st = unsafe { create_inst_fn(&mut api) };
    if st != NV_ENC_SUCCESS {
        return Err(format!("NvEncodeAPICreateInstance failed ({st})"));
    }
    let open_ex = api
        .open_encode_session_ex
        .ok_or("NVENC missing nvEncOpenEncodeSessionEx")?;
    // SAFETY: zero-initialized session params with exact v12.0 version & CUDA context.
    let mut sess_params: NvEncOpenSessionExParams = unsafe { std::mem::zeroed() };
    sess_params.version = nvenc_struct_ver(1);
    sess_params.device_type = NV_ENC_DEVICE_TYPE_CUDA;
    sess_params.device = cuda_guard.ctx;
    sess_params.api_version = NVENCAPI_VERSION;
    let mut encoder = null_mut();
    let st = unsafe { open_ex(&mut sess_params, &mut encoder) };
    if st != NV_ENC_SUCCESS || encoder.is_null() {
        return Err(format!("nvEncOpenEncodeSessionEx failed ({st})"));
    }
    Ok((cuda_guard, api, encoder))
}

/// Probe NVIDIA NVENC codec support on Linux RTX 3090 / 4090 / 5090 / DGX Spark hosts.
fn nvenc_families() -> Vec<EncoderFamily> {
    let Ok((_cuda, api, encoder)) = open_cuda_and_nvenc() else {
        return Vec::new();
    };
    let mut families = Vec::new();
    if let (Some(get_count), Some(get_guids)) = (api.get_encode_guid_count, api.get_encode_guids) {
        let mut count = 0u32;
        // SAFETY: `encoder` is an open NVENC session.
        if unsafe { get_count(encoder, &mut count) } == NV_ENC_SUCCESS && count > 0 {
            let mut guids = vec![
                NvGuid {
                    d1: 0,
                    d2: 0,
                    d3: 0,
                    d4: [0; 8],
                };
                count as usize
            ];
            let mut actual = 0u32;
            if unsafe { get_guids(encoder, guids.as_mut_ptr(), count, &mut actual) }
                == NV_ENC_SUCCESS
            {
                for g in guids.iter().take(actual as usize) {
                    if *g == NV_ENC_CODEC_H264_GUID {
                        families.push(EncoderFamily {
                            codec: VideoCodec::H264,
                            pixel_format: PixelFormat::Nv12,
                            interface: EncoderInterface::Nvenc,
                        });
                    } else if *g == NV_ENC_CODEC_HEVC_GUID {
                        families.push(EncoderFamily {
                            codec: VideoCodec::Hevc,
                            pixel_format: PixelFormat::P010,
                            interface: EncoderInterface::Nvenc,
                        });
                    } else if *g == NV_ENC_CODEC_AV1_GUID {
                        families.push(EncoderFamily {
                            codec: VideoCodec::Av1,
                            pixel_format: PixelFormat::P010,
                            interface: EncoderInterface::Nvenc,
                        });
                    }
                }
            }
        }
    }
    if let Some(destroy) = api.destroy_encoder {
        // SAFETY: close the probed NVENC session before dropping CUDA context.
        unsafe { let _ = destroy(encoder); }
    }
    families
}

/// Live ultra-low-latency Linux NVIDIA NVENC hardware encoder supporting H.264
/// (NV12), HEVC (8-bit NV12 & 10-bit P010), and AV1 (8-bit NV12 & 10-bit P010)
/// on RTX 3090 / 4090 / 5090 / DGX Spark GB10 via runtime-loaded `libcuda.so.1`
/// and `libnvidia-encode.so.1`.
pub struct NvencH264LiveEncoder {
    api: NvEncodeApiFunctionList,
    encoder: P,
    input_buf: P,
    bitstream_buf: P,
    encode_cfg: Box<NvEncConfig>,
    init_params: Box<NvEncInitParams>,
    codec: VideoCodec,
    pixel_format: PixelFormat,
    width: u32,
    height: u32,
    frame_idx: u32,
    packer: crate::h264_annexb::LiveBitstreamPacker,
    // Keep CUDA context LAST so NVENC buffers & encoder destroy before `cuCtxDestroy_v2`.
    _cuda: CudaCtxGuard,
}

/// Multi-codec Linux NVIDIA NVENC live hardware encoder (`H264`, `Hevc`, `Av1`).
pub type NvencLiveVideoEncoder = NvencH264LiveEncoder;

fn map_linux_live_codec(codec: VideoCodec) -> crate::h264_annexb::LiveVideoCodec {
    match codec {
        VideoCodec::H264 => crate::h264_annexb::LiveVideoCodec::H264,
        VideoCodec::Hevc => crate::h264_annexb::LiveVideoCodec::Hevc,
        VideoCodec::Av1 => crate::h264_annexb::LiveVideoCodec::Av1,
    }
}

impl NvencH264LiveEncoder {
    pub fn open(
        width: u32,
        height: u32,
        fps: u32,
        bitrate_kbps: u32,
        gop_frames: u32,
    ) -> Result<Self, String> {
        Self::open_codec(
            VideoCodec::H264,
            PixelFormat::Nv12,
            width,
            height,
            fps,
            bitrate_kbps,
            gop_frames,
        )
    }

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
            return Err(format!("Invalid NVENC video dimensions: {width}x{height}"));
        }
        let (cuda, api, encoder) = open_cuda_and_nvenc()?;
        let cleanup_enc = |enc: P| {
            if let Some(destroy) = api.destroy_encoder {
                // SAFETY: clean up opened NVENC handle on early init error.
                unsafe { let _ = destroy(enc); }
            }
        };
        let Some(get_preset_ex) = api.get_encode_preset_config_ex else {
            cleanup_enc(encoder);
            return Err("NVENC missing nvEncGetEncodePresetConfigEx".into());
        };
        let Some(init_enc) = api.initialize_encoder else {
            cleanup_enc(encoder);
            return Err("NVENC missing nvEncInitializeEncoder".into());
        };
        let Some(create_in) = api.create_input_buffer else {
            cleanup_enc(encoder);
            return Err("NVENC missing nvEncCreateInputBuffer".into());
        };
        let Some(create_bs) = api.create_bitstream_buffer else {
            cleanup_enc(encoder);
            return Err("NVENC missing nvEncCreateBitstreamBuffer".into());
        };

        let codec_guid = match codec {
            VideoCodec::H264 => NV_ENC_CODEC_H264_GUID,
            VideoCodec::Hevc => NV_ENC_CODEC_HEVC_GUID,
            VideoCodec::Av1 => NV_ENC_CODEC_AV1_GUID,
        };
        let profile_guid = match (codec, pixel_format) {
            (VideoCodec::H264, _) => NV_ENC_H264_PROFILE_MAIN_GUID,
            (VideoCodec::Hevc, PixelFormat::P010) => NV_ENC_HEVC_PROFILE_MAIN10_GUID,
            (VideoCodec::Hevc, PixelFormat::Nv12) => NV_ENC_HEVC_PROFILE_MAIN_GUID,
            (VideoCodec::Av1, _) => NV_ENC_AV1_PROFILE_MAIN_GUID,
        };
        let buf_fmt = match pixel_format {
            PixelFormat::Nv12 => NV_ENC_BUFFER_FORMAT_NV12,
            PixelFormat::P010 => NV_ENC_BUFFER_FORMAT_YUV420_10BIT,
        };

        // SAFETY: zero-initialized preset struct populated by NVENC driver.
        let mut preset_cfg: NvEncPresetConfig = unsafe { std::mem::zeroed() };
        preset_cfg.version = nvenc_struct_ver(4) | (1u32 << 31);
        preset_cfg.preset_cfg.version = nvenc_struct_ver(8) | (1u32 << 31);
        let st = unsafe {
            get_preset_ex(
                encoder,
                codec_guid,
                NV_ENC_PRESET_P4_GUID,
                NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY,
                &mut preset_cfg,
            )
        };
        if st != NV_ENC_SUCCESS {
            cleanup_enc(encoder);
            return Err(format!("nvEncGetEncodePresetConfigEx({codec:?}) failed ({st})"));
        }

        let mut encode_cfg = Box::new(preset_cfg.preset_cfg);
        encode_cfg.version = nvenc_struct_ver(8) | (1u32 << 31);
        encode_cfg.profile_guid = profile_guid;
        encode_cfg.gop_length = gop_frames.max(1);
        encode_cfg.frame_interval_p = 1; // IPPP zero-B-frame ultra-low-latency streaming
        encode_cfg.frame_field_mode = NV_ENC_PARAMS_FRAME_FIELD_MODE_FRAME;
        encode_cfg.rc_params.version = nvenc_struct_ver(1);
        encode_cfg.rc_params.rate_control_mode = NV_ENC_PARAMS_RC_CBR;
        let bps = bitrate_kbps.max(128).saturating_mul(1_000);
        encode_cfg.rc_params.average_bitrate = bps;
        encode_cfg.rc_params.max_bitrate = bps;
        encode_cfg.rc_params.vbv_buffer_size = bps / fps.max(1).min(60);
        encode_cfg.rc_params.vbv_initial_delay = encode_cfg.rc_params.vbv_buffer_size;
        // Set zeroReorderDelay (bit 9) in rc_params.flags.
        encode_cfg.rc_params.flags |= 1 << 9;
        match codec {
            VideoCodec::H264 => {
                encode_cfg.encode_codec_config.h264_flags |= 1 << 12; // repeatSPSPPS = 1
                encode_cfg.encode_codec_config.h264_idr_period = gop_frames.max(1);
            }
            VideoCodec::Hevc => {
                // NV_ENC_CONFIG_HEVC: offset 16 (tail_u32[1]) flags bit 7 = repeatSPSPPS,
                // offset 20 (tail_u32[2]) = idrPeriod, offset 44 (tail_u32[8]) = pixelBitDepthMinus8.
                encode_cfg.encode_codec_config.tail_u32[1] |= 1 << 7;
                encode_cfg.encode_codec_config.tail_u32[2] = gop_frames.max(1);
                if pixel_format == PixelFormat::P010 {
                    encode_cfg.encode_codec_config.tail_u32[8] = 2; // 10-bit Main10
                }
            }
            VideoCodec::Av1 => {
                // NV_ENC_CONFIG_AV1: offset 20 (tail_u32[2]) = idrPeriod,
                // offset 16 (tail_u32[1]) bits 8..10 = inputPixelBitDepthMinus8, bits 11..13 = pixelBitDepthMinus8.
                encode_cfg.encode_codec_config.tail_u32[2] = gop_frames.max(1);
                if pixel_format == PixelFormat::P010 {
                    encode_cfg.encode_codec_config.tail_u32[1] |= (2 << 8) | (2 << 11);
                }
            }
        }

        // SAFETY: zero-initialized init params configured for live encoding.
        let mut init_params: Box<NvEncInitParams> = Box::new(unsafe { std::mem::zeroed() });
        init_params.version = nvenc_struct_ver(5) | (1u32 << 31);
        init_params.encode_guid = codec_guid;
        init_params.preset_guid = NV_ENC_PRESET_P4_GUID;
        init_params.encode_width = width;
        init_params.encode_height = height;
        init_params.dar_width = width;
        init_params.dar_height = height;
        init_params.frame_rate_num = fps.max(1);
        init_params.frame_rate_den = 1;
        init_params.enable_encode_async = 0;
        init_params.enable_ptd = 1;
        init_params.encode_config = &mut *encode_cfg as *mut NvEncConfig;
        init_params.max_encode_width = width;
        init_params.max_encode_height = height;
        init_params.tuning_info = NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY;

        let st = unsafe { init_enc(encoder, &mut *init_params) };
        if st != NV_ENC_SUCCESS {
            cleanup_enc(encoder);
            return Err(format!("nvEncInitializeEncoder({codec:?}) failed ({st})"));
        }

        // SAFETY: create NV12/P010 input buffer and compressed bitstream buffer.
        let mut in_req: NvEncCreateInputBuffer = unsafe { std::mem::zeroed() };
        in_req.version = nvenc_struct_ver(1);
        in_req.width = width;
        in_req.height = height;
        in_req.buffer_fmt = buf_fmt;
        let st = unsafe { create_in(encoder, &mut in_req) };
        if st != NV_ENC_SUCCESS || in_req.input_buffer.is_null() {
            cleanup_enc(encoder);
            return Err(format!("nvEncCreateInputBuffer({pixel_format:?}) failed ({st})"));
        }

        let mut bs_req: NvEncCreateBitstreamBuffer = unsafe { std::mem::zeroed() };
        bs_req.version = nvenc_struct_ver(1);
        let st = unsafe { create_bs(encoder, &mut bs_req) };
        if st != NV_ENC_SUCCESS || bs_req.bitstream_buffer.is_null() {
            if let Some(destroy_in) = api.destroy_input_buffer {
                unsafe { let _ = destroy_in(encoder, in_req.input_buffer); }
            }
            cleanup_enc(encoder);
            return Err(format!("nvEncCreateBitstreamBuffer failed ({st})"));
        }

        Ok(Self {
            api,
            encoder,
            input_buf: in_req.input_buffer,
            bitstream_buf: bs_req.bitstream_buffer,
            encode_cfg,
            init_params,
            codec,
            pixel_format,
            width,
            height,
            frame_idx: 0,
            packer: crate::h264_annexb::LiveBitstreamPacker::new(map_linux_live_codec(codec)),
            _cuda: cuda,
        })
    }

    pub fn friendly_name(&self) -> &'static str {
        match (self.codec, self.pixel_format) {
            (VideoCodec::H264, _) => "NVIDIA NVENC H.264",
            (VideoCodec::Hevc, PixelFormat::P010) => "NVIDIA NVENC HEVC 10-bit",
            (VideoCodec::Hevc, PixelFormat::Nv12) => "NVIDIA NVENC HEVC",
            (VideoCodec::Av1, PixelFormat::P010) => "NVIDIA NVENC AV1 10-bit",
            (VideoCodec::Av1, PixelFormat::Nv12) => "NVIDIA NVENC AV1",
        }
    }

    pub fn codec(&self) -> VideoCodec {
        self.codec
    }

    pub fn pixel_format(&self) -> PixelFormat {
        self.pixel_format
    }

    pub fn config_record(&self) -> Option<Vec<u8>> {
        self.packer.config_record()
    }

    pub fn avcc_record(&self) -> Option<Vec<u8>> {
        self.packer.config_record()
    }

    pub fn set_bitrate_kbps(&mut self, bitrate_kbps: u32) -> bool {
        let Some(reconf_fn) = self.api.reconfigure_encoder else {
            return false;
        };
        let bps = bitrate_kbps.max(128).saturating_mul(1_000);
        self.encode_cfg.rc_params.average_bitrate = bps;
        self.encode_cfg.rc_params.max_bitrate = bps;
        self.init_params.encode_config = &mut *self.encode_cfg as *mut NvEncConfig;
        let mut req = NvEncReconfigureParams {
            version: nvenc_struct_ver(1) | (1u32 << 31),
            re_init: *self.init_params,
            flags: 0x2, // forceIDR
        };
        // SAFETY: live encoder handle with valid `NvEncReconfigureParams` referencing `self.encode_cfg`.
        unsafe { reconf_fn(self.encoder, &mut req) == NV_ENC_SUCCESS }
    }

    pub fn encode_frame(
        &mut self,
        pixels: &[u8],
        pts_us: u64,
        dur_us: u64,
        force_keyframe: bool,
    ) -> Result<Vec<crate::h264_annexb::EncodedVideoFrame>, String> {
        let w = self.width as usize;
        let h = self.height as usize;
        let bytes_per_sample = match self.pixel_format {
            PixelFormat::Nv12 => 1usize,
            PixelFormat::P010 => 2usize,
        };
        let row_bytes = w * bytes_per_sample;
        let y_bytes = row_bytes * h;
        let expected = y_bytes + y_bytes / 2;
        if pixels.len() != expected {
            return Err(format!(
                "NVENC {:?} size mismatch: got {}, expected {expected}",
                self.pixel_format,
                pixels.len()
            ));
        }
        let lock_in = self
            .api
            .lock_input_buffer
            .ok_or("NVENC missing lock_input_buffer")?;
        let unlock_in = self
            .api
            .unlock_input_buffer
            .ok_or("NVENC missing unlock_input_buffer")?;
        let enc_pic = self
            .api
            .encode_picture
            .ok_or("NVENC missing encode_picture")?;
        let lock_bs = self
            .api
            .lock_bitstream
            .ok_or("NVENC missing lock_bitstream")?;
        let unlock_bs = self
            .api
            .unlock_bitstream
            .ok_or("NVENC missing unlock_bitstream")?;

        // SAFETY: lock NV12/P010 surface, copy Y + UV rows with driver pitch, then unlock.
        let mut lock_in_params: NvEncLockInputBuffer = unsafe { std::mem::zeroed() };
        lock_in_params.version = nvenc_struct_ver(1);
        lock_in_params.input_buffer = self.input_buf;
        let st = unsafe { lock_in(self.encoder, &mut lock_in_params) };
        if st != NV_ENC_SUCCESS || lock_in_params.buffer_data_ptr.is_null() {
            return Err(format!("nvEncLockInputBuffer failed ({st})"));
        }
        let pitch = (lock_in_params.pitch as usize).max(row_bytes);
        let dst_base = lock_in_params.buffer_data_ptr as *mut u8;
        let y_src = &pixels[..y_bytes];
        let uv_src = &pixels[y_bytes..];
        unsafe {
            for row in 0..h {
                std::ptr::copy_nonoverlapping(
                    y_src.as_ptr().add(row * row_bytes),
                    dst_base.add(row * pitch),
                    row_bytes,
                );
            }
            let uv_base = dst_base.add(h * pitch);
            for row in 0..(h / 2) {
                std::ptr::copy_nonoverlapping(
                    uv_src.as_ptr().add(row * row_bytes),
                    uv_base.add(row * pitch),
                    row_bytes,
                );
            }
            let _ = unlock_in(self.encoder, self.input_buf);
        }

        // SAFETY: submit picture for synchronous ultra-low-latency NVENC encoding.
        let mut pic: NvEncPicParams = unsafe { std::mem::zeroed() };
        pic.version = nvenc_struct_ver(6) | (1u32 << 31);
        pic.input_width = self.width;
        pic.input_height = self.height;
        pic.input_pitch = pitch as u32;
        pic.encode_pic_flags = if force_keyframe || self.frame_idx == 0 {
            NV_ENC_PIC_FLAG_FORCEIDR | NV_ENC_PIC_FLAG_OUTPUT_SPSPPS
        } else {
            0
        };
        pic.frame_idx = self.frame_idx;
        self.frame_idx = self.frame_idx.wrapping_add(1);
        pic.input_timestamp = pts_us;
        pic.input_duration = dur_us;
        pic.input_buffer = self.input_buf;
        pic.output_bitstream = self.bitstream_buf;
        pic.buffer_fmt = match self.pixel_format {
            PixelFormat::Nv12 => NV_ENC_BUFFER_FORMAT_NV12,
            PixelFormat::P010 => NV_ENC_BUFFER_FORMAT_YUV420_10BIT,
        };
        pic.picture_struct = NV_ENC_PIC_STRUCT_FRAME;

        let st = unsafe { enc_pic(self.encoder, &mut pic) };
        if st == NV_ENC_ERR_NEED_MORE_INPUT {
            return Ok(Vec::new());
        }
        if st != NV_ENC_SUCCESS {
            return Err(format!("nvEncEncodePicture failed ({st})"));
        }

        let mut lock_bs_params: NvEncLockBitstream = unsafe { std::mem::zeroed() };
        lock_bs_params.version = nvenc_struct_ver(2);
        lock_bs_params.output_bitstream = self.bitstream_buf;
        let st = unsafe { lock_bs(self.encoder, &mut lock_bs_params) };
        if st != NV_ENC_SUCCESS {
            return Err(format!("nvEncLockBitstream failed ({st})"));
        }
        let bytes = if !lock_bs_params.bitstream_buffer_ptr.is_null()
            && lock_bs_params.bitstream_size_in_bytes > 0
        {
            // SAFETY: driver returned a live bitstream slice valid until `nvEncUnlockBitstream`.
            unsafe {
                std::slice::from_raw_parts(
                    lock_bs_params.bitstream_buffer_ptr as *const u8,
                    lock_bs_params.bitstream_size_in_bytes as usize,
                )
                .to_vec()
            }
        } else {
            Vec::new()
        };
        // SAFETY: pair `nvEncLockBitstream` with `nvEncUnlockBitstream`.
        unsafe { let _ = unlock_bs(self.encoder, self.bitstream_buf); }

        Ok(self.packer.pack(&bytes).into_iter().collect())
    }

    pub fn encode_nv12(
        &mut self,
        nv12: &[u8],
        pts_us: u64,
        dur_us: u64,
        force_keyframe: bool,
    ) -> Result<Vec<crate::h264_annexb::EncodedH264Frame>, String> {
        self.encode_frame(nv12, pts_us, dur_us, force_keyframe)
            .map(|frames| {
                frames
                    .into_iter()
                    .map(|f| crate::h264_annexb::EncodedH264Frame {
                        avcc_sample: f.sample,
                        keyframe: f.keyframe,
                        avcc_record: f.config_record,
                    })
                    .collect()
            })
    }

    pub fn flush_frames(&mut self) -> Result<Vec<crate::h264_annexb::EncodedVideoFrame>, String> {
        if let Some(enc_pic) = self.api.encode_picture {
            // SAFETY: notify NVENC of end-of-stream before teardown.
            let mut eos: NvEncPicParams = unsafe { std::mem::zeroed() };
            eos.version = nvenc_struct_ver(6) | (1u32 << 31);
            eos.encode_pic_flags = NV_ENC_PIC_FLAG_EOS;
            unsafe { let _ = enc_pic(self.encoder, &mut eos); }
        }
        Ok(Vec::new())
    }

    pub fn flush(&mut self) -> Result<Vec<crate::h264_annexb::EncodedH264Frame>, String> {
        let _ = self.flush_frames()?;
        Ok(Vec::new())
    }
}

impl Drop for NvencH264LiveEncoder {
    fn drop(&mut self) {
        if !self.bitstream_buf.is_null() {
            if let Some(destroy_bs) = self.api.destroy_bitstream_buffer {
                // SAFETY: destroy output bitstream buffer owned by `self.encoder`.
                unsafe { let _ = destroy_bs(self.encoder, self.bitstream_buf); }
            }
        }
        if !self.input_buf.is_null() {
            if let Some(destroy_in) = self.api.destroy_input_buffer {
                // SAFETY: destroy input buffer owned by `self.encoder`.
                unsafe { let _ = destroy_in(self.encoder, self.input_buf); }
            }
        }
        if !self.encoder.is_null() {
            if let Some(destroy_enc) = self.api.destroy_encoder {
                // SAFETY: destroy encoder handle before `_cuda` drops `cuCtxDestroy_v2`.
                unsafe { let _ = destroy_enc(self.encoder); }
            }
        }
    }
}

#[cfg(test)]
mod nvenc_abi_tests {
    use super::*;
    use std::mem::{align_of, size_of};

    #[test]
    fn nvenc_v12_abi_struct_sizes_match_nvidia_spec() {
        assert_eq!(size_of::<NvGuid>(), 16);
        assert_eq!(size_of::<NvEncCodecConfig>(), 1792);
        assert_eq!(align_of::<NvEncCodecConfig>(), 8);
        assert_eq!(NVENCAPI_VERSION, 12);
    }
}
