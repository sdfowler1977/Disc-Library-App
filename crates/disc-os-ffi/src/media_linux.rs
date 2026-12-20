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
    /// The driver library the graphics stack publishes.
    DriverLibrary,
    /// The graphics interface the machine's driver stack publishes.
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
    for family in driver_library_families()
        .into_iter()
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
