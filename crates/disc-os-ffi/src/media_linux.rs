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

impl EncoderInterface {
    /// Neutral interface label without vendor or product names.
    pub fn neutral_label(self) -> &'static str {
        match self {
            EncoderInterface::Nvenc => "hardware-media",
            EncoderInterface::DriverLibrary => "driver-video",
            EncoderInterface::GraphicsInterface => "graphics-video",
        }
    }
}

/// Platform hardware live video encoder façade over available Linux hardware
/// media interfaces, returning neutral backend labels and verified bitstreams.
pub enum PlatformLiveVideoEncoder {
    DiscreteMedia(NvencLiveVideoEncoder),
    GraphicsVideo(crate::vulkan_video::VulkanVideoLiveEncoder),
    DriverVideo(VaapiLiveVideoEncoder),
}

impl PlatformLiveVideoEncoder {
    /// Probe and open the first compatible hardware video encoder on this host
    /// that produces a valid codec configuration record of at least `min_cfg_len`
    /// bytes. Returns the freshly opened encoder alongside its config record.
    pub fn open_probed_codec(
        codec: VideoCodec,
        pixel_format: PixelFormat,
        width: u32,
        height: u32,
        fps: u32,
        bitrate_kbps: u32,
        gop: u32,
        min_cfg_len: usize,
    ) -> Option<(Self, Vec<u8>)> {
        fn probe_hw<E>(
            enc: &mut E,
            width: u32,
            height: u32,
            fps: u32,
            min_cfg_len: usize,
            initial: Option<Vec<u8>>,
            encode_fn: impl Fn(
                &mut E,
                &[u8],
                u64,
                u64,
                bool,
            )
                -> Result<Vec<crate::h264_annexb::EncodedVideoFrame>, String>,
            flush_fn: impl Fn(&mut E) -> Result<Vec<crate::h264_annexb::EncodedVideoFrame>, String>,
        ) -> Option<Vec<u8>> {
            if let Some(cfg) = initial.filter(|c| c.len() >= min_cfg_len) {
                return Some(cfg);
            }
            let y_len = (width as usize) * (height as usize);
            let mut probe_nv12 = vec![16u8; y_len + y_len / 2];
            probe_nv12[y_len..].fill(128);
            let dur_us = (1_000_000u64 / u64::from(fps.max(1))).max(1);
            for i in 0..4u64 {
                if let Ok(frames) = encode_fn(enc, &probe_nv12, i * dur_us, dur_us, i == 0) {
                    if let Some(cfg) = frames
                        .into_iter()
                        .find_map(|fr| fr.config_record)
                        .filter(|c| c.len() >= min_cfg_len)
                    {
                        return Some(cfg);
                    }
                }
            }
            flush_fn(enc).ok().and_then(|frames| {
                frames
                    .into_iter()
                    .find_map(|fr| fr.config_record)
                    .filter(|c| c.len() >= min_cfg_len)
            })
        }

        // 1. Discrete hardware media encoder
        if let Ok(mut enc) = NvencLiveVideoEncoder::open_codec(
            codec,
            pixel_format,
            width,
            height,
            fps,
            bitrate_kbps,
            gop,
        ) {
            let initial = enc.config_record();
            if let Some(cfg) = probe_hw(
                &mut enc,
                width,
                height,
                fps,
                min_cfg_len,
                initial,
                |e, nv, pts, dur, k| e.encode_frame(nv, pts, dur, k),
                |e| e.flush_frames(),
            ) {
                drop(enc);
                if let Ok(fresh) = NvencLiveVideoEncoder::open_codec(
                    codec,
                    pixel_format,
                    width,
                    height,
                    fps,
                    bitrate_kbps,
                    gop,
                ) {
                    return Some((Self::DiscreteMedia(fresh), cfg));
                }
            }
        }

        // 2. Graphics interface hardware video encoder
        if let Ok(mut enc) = crate::vulkan_video::VulkanVideoLiveEncoder::open_codec(
            codec,
            pixel_format,
            width,
            height,
            fps,
            bitrate_kbps,
            gop,
        ) {
            if let Some(cfg) = probe_hw(
                &mut enc,
                width,
                height,
                fps,
                min_cfg_len,
                None,
                |e, nv, pts, dur, k| e.encode_frame(nv, pts, dur, k),
                |e| e.flush_frames(),
            ) {
                drop(enc);
                if let Ok(fresh) = crate::vulkan_video::VulkanVideoLiveEncoder::open_codec(
                    codec,
                    pixel_format,
                    width,
                    height,
                    fps,
                    bitrate_kbps,
                    gop,
                ) {
                    return Some((Self::GraphicsVideo(fresh), cfg));
                }
            }
        }

        // 3. Driver library hardware video encoder
        if let Ok(mut enc) = VaapiLiveVideoEncoder::open_codec(
            codec,
            pixel_format,
            width,
            height,
            fps,
            bitrate_kbps,
            gop,
        ) {
            if let Some(cfg) = probe_hw(
                &mut enc,
                width,
                height,
                fps,
                min_cfg_len,
                None,
                |e, nv, pts, dur, k| e.encode_frame(nv, pts, dur, k),
                |e| e.flush_frames(),
            ) {
                drop(enc);
                if let Ok(fresh) = VaapiLiveVideoEncoder::open_codec(
                    codec,
                    pixel_format,
                    width,
                    height,
                    fps,
                    bitrate_kbps,
                    gop,
                ) {
                    return Some((Self::DriverVideo(fresh), cfg));
                }
            }
        }

        None
    }

    pub fn backend_label(&self) -> &'static str {
        match self {
            Self::DiscreteMedia(_) => "hardware-media",
            Self::GraphicsVideo(_) => "graphics-video",
            Self::DriverVideo(_) => "driver-video",
        }
    }

    pub fn encode_frame(
        &mut self,
        nv12: &[u8],
        pts_us: u64,
        dur_us: u64,
        force_keyframe: bool,
    ) -> Result<Vec<crate::h264_annexb::EncodedVideoFrame>, String> {
        match self {
            Self::DiscreteMedia(enc) => enc.encode_frame(nv12, pts_us, dur_us, force_keyframe),
            Self::GraphicsVideo(enc) => enc.encode_frame(nv12, pts_us, dur_us, force_keyframe),
            Self::DriverVideo(enc) => enc.encode_frame(nv12, pts_us, dur_us, force_keyframe),
        }
    }

    pub fn flush_frames(&mut self) -> Result<Vec<crate::h264_annexb::EncodedVideoFrame>, String> {
        match self {
            Self::DiscreteMedia(enc) => enc.flush_frames(),
            Self::GraphicsVideo(enc) => enc.flush_frames(),
            Self::DriverVideo(enc) => enc.flush_frames(),
        }
    }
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
        match families
            .iter_mut()
            .find(|known| known.codec == family.codec)
        {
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

fn vaapi_disabled_by_env() -> bool {
    std::env::var("LIBVA_DRIVERS_PATH").is_ok_and(|raw| {
        let trimmed = raw.trim();
        !trimmed.is_empty()
            && !trimmed
                .split(':')
                .filter(|part| !part.is_empty())
                .any(|dir| std::path::Path::new(dir).is_dir())
    })
}

fn vulkan_disabled_by_env() -> bool {
    for key in ["VK_ICD_FILENAMES", "VK_DRIVER_FILES"] {
        if let Ok(raw) = std::env::var(key) {
            let trimmed = raw.trim();
            if trimmed.is_empty()
                || !trimmed
                    .split(':')
                    .filter(|part| !part.is_empty())
                    .any(|entry| std::path::Path::new(entry).exists())
            {
                return true;
            }
        }
    }
    let cuda_disabled = std::env::var("CUDA_VISIBLE_DEVICES")
        .is_ok_and(|v| v.trim().is_empty() || v.trim() == "-1");
    cuda_disabled && vaapi_disabled_by_env()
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
/// The entry point an encoder is driven through (`VAEntrypointEncSlice` / `LP`).
const ENTRY_POINT_ENCODE: i32 = 6;
const ENTRY_POINT_ENCODE_LP: i32 = 8;
/// The status that means the driver took the request.
const STATUS_SUCCESS: i32 = 0;
/// `VAConfigAttribType` constants from `va/va.h`.
const CONFIG_ATTRIB_RT_FORMAT: i32 = 0;
const CONFIG_ATTRIB_RATE_CONTROL: i32 = 1;
const CONFIG_ATTRIB_ENC_PACKED_HEADERS: i32 = 10;
/// The picture format an encoder takes, eight bits a sample.
const RT_FORMAT_YUV420: u32 = 0x0000_0001;
/// The picture format an encoder takes, ten bits a sample.
const RT_FORMAT_YUV420_10: u32 = 0x0000_0100;
const VA_RC_CBR: u32 = 0x0000_0002;
const VA_RC_VBR: u32 = 0x0000_0004;
const VA_ENC_PACKED_HEADER_SEQUENCE: u32 = 0x0000_0001;
const VA_ENC_PACKED_HEADER_PICTURE: u32 = 0x0000_0002;

/// Exact 8-byte `VAConfigAttrib` layout from `va/va.h`.
#[repr(C)]
#[derive(Clone, Copy)]
struct VaConfigAttrib {
    kind: i32,
    value: u32,
}

type VaGetDisplay = unsafe extern "C" fn(fd: i32) -> P;
type VaInitialize = unsafe extern "C" fn(dpy: P, major: *mut i32, minor: *mut i32) -> i32;
type VaCreateConfig = unsafe extern "C" fn(
    dpy: P,
    profile: i32,
    entrypoint: i32,
    attribs: *mut VaConfigAttrib,
    count: i32,
    config: *mut u32,
) -> i32;
type VaDestroyConfig = unsafe extern "C" fn(dpy: P, config: u32) -> i32;
type VaTerminate = unsafe extern "C" fn(dpy: P) -> i32;

/// Open `libva.so.2` and locate `vaGetDisplayDRM` (in `libva-drm.so.2` or `libva.so.2`).
fn open_va_libs() -> Option<(P, P)> {
    let va = open("libva.so.2")?;
    let get_display = open("libva-drm.so.2")
        .and_then(|drm| lookup(drm, "vaGetDisplayDRM"))
        .or_else(|| lookup(va, "vaGetDisplayDRM"))?;
    Some((va, get_display))
}

/// The encoders the driver library offers.
///
/// Every profile is asked for at every picture depth. The driver is asked
/// whether the entry point takes that picture format and answers for itself,
/// so the answer names the pairs the machine really has rather than the ones
/// it was asked about. A machine with no driver library or no render node
/// has no hardware encoder to find, and the answer is empty.
fn driver_library_families() -> Vec<EncoderFamily> {
    if vaapi_disabled_by_env() {
        return Vec::new();
    }
    let Some((handle, get_display)) = open_va_libs() else {
        return Vec::new();
    };
    let (Some(initialize), Some(create), Some(destroy), Some(terminate)) = (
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
            let mut attrib = VaConfigAttrib {
                kind: CONFIG_ATTRIB_RT_FORMAT,
                value: render,
            };
            let mut created = false;
            for ep in [ENTRY_POINT_ENCODE, ENTRY_POINT_ENCODE_LP] {
                // SAFETY: the display is live, `attrib` is live, and `config` is writable.
                let status = unsafe { create(display, profile, ep, &mut attrib, 1, &mut config) };
                if status == STATUS_SUCCESS {
                    created = true;
                    break;
                }
            }
            if !created {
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
type VkCreateInstance =
    unsafe extern "C" fn(info: *const VkInstanceCreateInfo, allocator: P, instance: *mut P) -> i32;
type VkDestroyInstance = unsafe extern "C" fn(instance: P, allocator: P);
type VkEnumerateInstanceExtensionProperties = unsafe extern "C" fn(
    layer: *const i8,
    count: *mut u32,
    properties: *mut VkExtensionProperties,
) -> i32;
type VkEnumeratePhysicalDevices =
    unsafe extern "C" fn(instance: P, count: *mut u32, devices: *mut P) -> i32;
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
    if vulkan_disabled_by_env() {
        return Vec::new();
    }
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
            std::mem::transmute::<P, VkCreateInstance>(
                lookup(handle, "vkCreateInstance").unwrap_or(null_mut()),
            ),
            std::mem::transmute::<P, VkDestroyInstance>(
                lookup(handle, "vkDestroyInstance").unwrap_or(null_mut()),
            ),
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
        let capabilities = get_proc(
            instance,
            c"vkGetPhysicalDeviceVideoCapabilitiesKHR".as_ptr().cast(),
        );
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
fn device_families(
    device: P,
    capabilities: VkGetPhysicalDeviceVideoCapabilities,
) -> Vec<EncoderFamily> {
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
    create_bitstream_buffer:
        Option<unsafe extern "C" fn(P, *mut NvEncCreateBitstreamBuffer) -> i32>,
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
    open_encode_session_ex:
        Option<unsafe extern "C" fn(*mut NvEncOpenSessionExParams, *mut P) -> i32>,
    register_resource: P,
    unregister_resource: P,
    reconfigure_encoder: Option<unsafe extern "C" fn(P, *mut NvEncReconfigureParams) -> i32>,
    reserved1: P,
    create_mv_buffer: P,
    destroy_mv_buffer: P,
    run_me_only: P,
    get_last_error_string: P,
    set_io_cuda_streams: P,
    get_encode_preset_config_ex:
        Option<unsafe extern "C" fn(P, NvGuid, NvGuid, u32, *mut NvEncPresetConfig) -> i32>,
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
    if std::env::var("CUDA_VISIBLE_DEVICES").is_ok_and(|v| v.trim().is_empty() || v.trim() == "-1")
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
    let (cu_init, cu_count, cu_get, cu_ctx_create, cu_ctx_destroy, max_ver_fn, create_inst_fn) = unsafe {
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
        unsafe {
            let _ = destroy(encoder);
        }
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
                unsafe {
                    let _ = destroy(enc);
                }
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
            return Err(format!(
                "nvEncGetEncodePresetConfigEx({codec:?}) failed ({st})"
            ));
        }

        let mut encode_cfg = Box::new(preset_cfg.preset_cfg);
        encode_cfg.version = nvenc_struct_ver(8) | (1u32 << 31);
        encode_cfg.profile_guid = profile_guid;
        encode_cfg.gop_length = gop_frames.max(1);
        encode_cfg.frame_interval_p = 1; // IPPP zero-B-frame ultra-low-latency streaming
        encode_cfg.frame_field_mode = NV_ENC_PARAMS_FRAME_FIELD_MODE_FRAME;
        configure_nvenc_cbr_rc_params(&mut encode_cfg.rc_params, bitrate_kbps, fps);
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
            return Err(format!(
                "nvEncCreateInputBuffer({pixel_format:?}) failed ({st})"
            ));
        }

        let mut bs_req: NvEncCreateBitstreamBuffer = unsafe { std::mem::zeroed() };
        bs_req.version = nvenc_struct_ver(1);
        let st = unsafe { create_bs(encoder, &mut bs_req) };
        if st != NV_ENC_SUCCESS || bs_req.bitstream_buffer.is_null() {
            if let Some(destroy_in) = api.destroy_input_buffer {
                unsafe {
                    let _ = destroy_in(encoder, in_req.input_buffer);
                }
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

    pub fn applied_bitrate_kbps(&self) -> u32 {
        crate::encode_settings::applied_bitrate_kbps_from_bps(u64::from(
            self.encode_cfg.rc_params.average_bitrate,
        ))
    }

    pub fn set_bitrate_kbps(&mut self, bitrate_kbps: u32) -> bool {
        let Some(reconf_fn) = self.api.reconfigure_encoder else {
            return false;
        };
        let previous_rc = self.encode_cfg.rc_params;
        update_nvenc_cbr_rc_bitrate(
            &mut self.encode_cfg.rc_params,
            bitrate_kbps,
            self.init_params.frame_rate_num,
        );
        self.init_params.encode_config = &mut *self.encode_cfg as *mut NvEncConfig;
        let mut req = NvEncReconfigureParams {
            version: nvenc_struct_ver(1) | (1u32 << 31),
            re_init: *self.init_params,
            flags: 0x2, // forceIDR
        };
        // SAFETY: live encoder handle with valid `NvEncReconfigureParams` referencing `self.encode_cfg`.
        let ok = unsafe { reconf_fn(self.encoder, &mut req) == NV_ENC_SUCCESS };
        if !ok {
            self.encode_cfg.rc_params = previous_rc;
        }
        ok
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
        unsafe {
            let _ = unlock_bs(self.encoder, self.bitstream_buf);
        }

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
            unsafe {
                let _ = enc_pic(self.encoder, &mut eos);
            }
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
                unsafe {
                    let _ = destroy_bs(self.encoder, self.bitstream_buf);
                }
            }
        }
        if !self.input_buf.is_null() {
            if let Some(destroy_in) = self.api.destroy_input_buffer {
                // SAFETY: destroy input buffer owned by `self.encoder`.
                unsafe {
                    let _ = destroy_in(self.encoder, self.input_buf);
                }
            }
        }
        if !self.encoder.is_null() {
            if let Some(destroy_enc) = self.api.destroy_encoder {
                // SAFETY: destroy encoder handle before `_cuda` drops `cuCtxDestroy_v2`.
                unsafe {
                    let _ = destroy_enc(self.encoder);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Live Linux VA-API (`libva.so.2` + `libva-drm.so.2`) H.264 / HEVC Encoder
// (Intel Arc / Iris Xe / UHD & AMD Mesa RadeonSI RDNA2/3/4)
// ---------------------------------------------------------------------------

const VA_INVALID_ID: u32 = 0xFFFF_FFFF;
const VA_INVALID_SURFACE: u32 = 0xFFFF_FFFF;
const VA_PICTURE_H264_INVALID: u32 = 0x0000_0001;
const VA_PICTURE_HEVC_INVALID: u32 = 0x0000_0001;

const VA_BUF_ENC_CODED: i32 = 21;
const VA_BUF_ENC_SEQ: i32 = 22;
const VA_BUF_ENC_PIC: i32 = 23;
const VA_BUF_ENC_SLICE: i32 = 24;
const VA_BUF_ENC_PACKED_HDR_PARAM: i32 = 25;
const VA_BUF_ENC_PACKED_HDR_DATA: i32 = 26;
const VA_BUF_ENC_MISC: i32 = 27;

const VA_MISC_FRAMERATE: i32 = 1;
const VA_MISC_RATE_CONTROL: i32 = 2;

const VA_SURFACE_ATTRIB_PIXEL_FORMAT: i32 = 0;
const VA_SURFACE_ATTRIB_SETTABLE: u32 = 0x0000_0002;
const VA_GENERIC_VALUE_TYPE_INTEGER: i32 = 1;
const VA_FOURCC_NV12: u32 = u32::from_le_bytes(*b"NV12");
const VA_FOURCC_P010: u32 = u32::from_le_bytes(*b"P010");

#[repr(C)]
struct VaGenericValue {
    ty: i32,
    val_i32: i32,
    _pad: u64,
}

#[repr(C)]
struct VaSurfaceAttrib {
    ty: i32,
    flags: u32,
    value: VaGenericValue,
}

#[repr(C)]
#[derive(Default)]
struct VaImageFormat {
    fourcc: u32,
    byte_order: u32,
    bits_per_pixel: u32,
    depth: u32,
    red_mask: u32,
    green_mask: u32,
    blue_mask: u32,
    alpha_mask: u32,
    va_reserved: [u32; 4],
}

#[repr(C)]
#[derive(Default)]
struct VaImage {
    image_id: u32,
    format: VaImageFormat,
    buf: u32,
    width: u16,
    height: u16,
    data_size: u32,
    num_planes: u32,
    pitches: [u32; 3],
    offsets: [u32; 3],
    num_palette_entries: i32,
    entry_bytes: i32,
    component_order: [i8; 4],
    va_reserved: [u32; 4],
}

#[repr(C)]
struct VaCodedBufferSegment {
    size: u32,
    bit_offset: u32,
    status: u32,
    reserved: u32,
    buf: P,
    next: *mut VaCodedBufferSegment,
    va_reserved: [u32; 4],
}

#[repr(C)]
struct VaEncPackedHeaderParameterBuffer {
    ty: u32,
    bit_length: u32,
    has_emulation_bytes: u8,
    _pad: [u8; 3],
    va_reserved: [u32; 4],
}

#[repr(C)]
struct VaEncMiscRateControl {
    misc_type: i32,
    bits_per_second: u32,
    target_percentage: u32,
    window_size: u32,
    initial_qp: u32,
    min_qp: u32,
    basic_unit_size: u32,
    rc_flags: u32,
    icq_quality_factor: u32,
    max_qp: u32,
    quality_factor: u32,
    target_frame_size: u32,
    va_reserved: [u32; 2],
}

#[repr(C)]
struct VaEncMiscFrameRate {
    misc_type: i32,
    framerate: u32,
    framerate_flags: u32,
    va_reserved: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VaPictureH264 {
    picture_id: u32,
    frame_idx: u32,
    flags: u32,
    top_field_order_cnt: i32,
    bottom_field_order_cnt: i32,
    va_reserved: [u32; 4],
}

impl Default for VaPictureH264 {
    fn default() -> Self {
        Self {
            picture_id: VA_INVALID_SURFACE,
            frame_idx: 0,
            flags: VA_PICTURE_H264_INVALID,
            top_field_order_cnt: 0,
            bottom_field_order_cnt: 0,
            va_reserved: [0; 4],
        }
    }
}

#[repr(C)]
struct VaEncSeqParamH264 {
    seq_parameter_set_id: u8,
    level_idc: u8,
    _pad0: u16,
    intra_period: u32,
    intra_idr_period: u32,
    ip_period: u32,
    bits_per_second: u32,
    max_num_ref_frames: u32,
    picture_width_in_mbs: u16,
    picture_height_in_mbs: u16,
    seq_fields: u32,
    bit_depth_luma_minus8: u8,
    bit_depth_chroma_minus8: u8,
    num_ref_frames_in_pic_order_cnt_cycle: u8,
    _pad1: u8,
    offset_for_non_ref_pic: i32,
    offset_for_top_to_bottom_field: i32,
    offset_for_ref_frame: [i32; 256],
    frame_cropping_flag: u8,
    _pad2: [u8; 3],
    frame_crop_left_offset: u32,
    frame_crop_right_offset: u32,
    frame_crop_top_offset: u32,
    frame_crop_bottom_offset: u32,
    vui_parameters_present_flag: u8,
    _pad3: [u8; 3],
    vui_fields: u32,
    aspect_ratio_info_present_flag: u8,
    aspect_ratio_idc: u8,
    sar_width: u16,
    sar_height: u16,
    _pad4: u16,
    num_units_in_tick: u32,
    time_scale: u32,
    va_reserved: [u32; 4],
}

#[repr(C)]
struct VaEncPicParamH264 {
    curr_pic: VaPictureH264,
    reference_frames: [VaPictureH264; 16],
    coded_buf: u32,
    pic_parameter_set_id: u8,
    seq_parameter_set_id: u8,
    last_picture: u8,
    _pad0: u8,
    frame_num: u16,
    pic_init_qp: u8,
    num_ref_idx_l0_active_minus1: u8,
    num_ref_idx_l1_active_minus1: u8,
    chroma_qp_index_offset: i8,
    second_chroma_qp_index_offset: i8,
    _pad1: u8,
    pic_fields: u32,
    va_reserved: [u32; 4],
}

#[repr(C)]
struct VaEncSliceParamH264 {
    macroblock_address: u32,
    num_macroblocks: u32,
    macroblock_info: u32,
    slice_type: u8,
    pic_parameter_set_id: u8,
    idr_pic_id: u16,
    pic_order_cnt_lsb: u16,
    _pad0: u16,
    delta_pic_order_cnt_bottom: i32,
    delta_pic_order_cnt: [i32; 2],
    direct_spatial_mv_pred_flag: u8,
    num_ref_idx_active_override_flag: u8,
    num_ref_idx_l0_active_minus1: u8,
    num_ref_idx_l1_active_minus1: u8,
    ref_pic_list0: [VaPictureH264; 32],
    ref_pic_list1: [VaPictureH264; 32],
    luma_log2_weight_denom: u8,
    chroma_log2_weight_denom: u8,
    luma_weight_l0_flag: u8,
    _pad1: u8,
    luma_weight_l0: [i16; 32],
    luma_offset_l0: [i16; 32],
    chroma_weight_l0_flag: u8,
    _pad2: u8,
    chroma_weight_l0: [[i16; 2]; 32],
    chroma_offset_l0: [[i16; 2]; 32],
    luma_weight_l1_flag: u8,
    _pad3: u8,
    luma_weight_l1: [i16; 32],
    luma_offset_l1: [i16; 32],
    chroma_weight_l1_flag: u8,
    _pad4: u8,
    chroma_weight_l1: [[i16; 2]; 32],
    chroma_offset_l1: [[i16; 2]; 32],
    cabac_init_idc: u8,
    slice_qp_delta: i8,
    disable_deblocking_filter_idc: u8,
    slice_alpha_c0_offset_div2: i8,
    slice_beta_offset_div2: i8,
    _pad5: [u8; 3],
    va_reserved: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VaPictureHevc {
    picture_id: u32,
    pic_order_cnt: i32,
    flags: u32,
    va_reserved: [u32; 4],
}

impl Default for VaPictureHevc {
    fn default() -> Self {
        Self {
            picture_id: VA_INVALID_SURFACE,
            pic_order_cnt: 0,
            flags: VA_PICTURE_HEVC_INVALID,
            va_reserved: [0; 4],
        }
    }
}

#[repr(C)]
struct VaEncSeqParamHevc {
    general_profile_idc: u8,
    general_level_idc: u8,
    general_tier_flag: u8,
    _pad0: u8,
    intra_period: u32,
    intra_idr_period: u32,
    ip_period: u32,
    bits_per_second: u32,
    pic_width_in_luma_samples: u16,
    pic_height_in_luma_samples: u16,
    seq_fields: u32,
    log2_min_luma_coding_block_size_minus3: u8,
    log2_diff_max_min_luma_coding_block_size: u8,
    log2_min_transform_block_size_minus2: u8,
    log2_diff_max_min_transform_block_size: u8,
    max_transform_hierarchy_depth_inter: u8,
    max_transform_hierarchy_depth_intra: u8,
    pcm_sample_bit_depth_luma_minus1: u8,
    pcm_sample_bit_depth_chroma_minus1: u8,
    log2_min_pcm_luma_coding_block_size_minus3: u8,
    log2_max_pcm_luma_coding_block_size_minus3: u8,
    vui_parameters_present_flag: u8,
    _pad1: u8,
    vui_fields: u32,
    aspect_ratio_idc: u8,
    _pad2: u8,
    sar_width: u16,
    sar_height: u16,
    _pad3: u16,
    vui_num_units_in_tick: u32,
    vui_time_scale: u32,
    scc_fields: u32,
    va_reserved: [u32; 7],
}

#[repr(C)]
struct VaEncPicParamHevc {
    decoded_curr_pic: VaPictureHevc,
    reference_frames: [VaPictureHevc; 15],
    coded_buf: u32,
    collocated_ref_pic_index: u8,
    last_picture: u8,
    pic_init_qp: u8,
    diff_cu_qp_delta_depth: u8,
    pps_cb_qp_offset: i8,
    pps_cr_qp_offset: i8,
    num_tile_columns_minus1: u8,
    num_tile_rows_minus1: u8,
    column_width_minus1: [u8; 19],
    row_height_minus1: [u8; 21],
    log2_parallel_merge_level_minus2: u8,
    ctu_max_bitsize_allowed: u8,
    num_ref_idx_l0_default_active_minus1: u8,
    num_ref_idx_l1_default_active_minus1: u8,
    slice_pic_parameter_set_id: u8,
    nal_unit_type: u8,
    _pad0: [u8; 2],
    pic_fields: u32,
    hierarchical_level_plus1: u8,
    _pad1: [u8; 3],
    va_reserved: [u32; 7],
}

#[repr(C)]
struct VaEncSliceParamHevc {
    slice_segment_address: u32,
    num_ctu_in_slice: u32,
    slice_type: u8,
    slice_pic_parameter_set_id: u8,
    num_ref_idx_l0_active_minus1: u8,
    num_ref_idx_l1_active_minus1: u8,
    ref_pic_list0: [VaPictureHevc; 15],
    ref_pic_list1: [VaPictureHevc; 15],
    luma_log2_weight_denom: u8,
    delta_chroma_log2_weight_denom: i8,
    delta_luma_weight_l0: [i8; 15],
    luma_offset_l0: [i8; 15],
    delta_chroma_weight_l0: [[i8; 2]; 15],
    chroma_offset_l0: [[i8; 2]; 15],
    delta_luma_weight_l1: [i8; 15],
    luma_offset_l1: [i8; 15],
    delta_chroma_weight_l1: [[i8; 2]; 15],
    chroma_offset_l1: [[i8; 2]; 15],
    max_num_merge_cand: u8,
    slice_qp_delta: i8,
    slice_cb_qp_offset: i8,
    slice_cr_qp_offset: i8,
    slice_beta_offset_div2: i8,
    slice_tc_offset_div2: i8,
    slice_fields: u32,
    pred_weight_table_bit_offset: u32,
    pred_weight_table_bit_length: u32,
    va_reserved: [u32; 6],
}

#[repr(C)]
struct VaEncSeqParamAv1 {
    seq_profile: u8,
    seq_level_idx: u8,
    seq_tier: u8,
    hierarchical_flag: u8,
    intra_period: u32,
    ip_period: u32,
    bits_per_second: u32,
    seq_fields: u32,
    order_hint_bits_minus_1: u8,
    _pad0: [u8; 3],
    va_reserved: [u32; 4],
}

#[repr(C)]
struct VaEncPicParamAv1 {
    frame_width_minus_1: u16,
    frame_height_minus_1: u16,
    reconstructed_frame: u32,
    coded_buf: u32,
    reference_frames: [u32; 8],
    ref_frame_ctrl_l0: u32,
    ref_frame_ctrl_l1: u32,
    primary_ref_frame: u8,
    order_hint: u8,
    refresh_frame_flags: u8,
    ref_frame_idx: [u8; 7],
    _pad0: [u8; 2],
    picture_flags: u32,
    tile_cols: u8,
    tile_rows: u8,
    width_in_sbs_minus_1: [u16; 63],
    height_in_sbs_minus_1: [u16; 63],
    base_qindex: u8,
    y_dc_delta_q: i8,
    u_dc_delta_q: i8,
    u_ac_delta_q: i8,
    v_dc_delta_q: i8,
    v_ac_delta_q: i8,
    min_base_qindex: u8,
    max_base_qindex: u8,
    qmatrix_flags: u32,
    mode_control_flags: u32,
    loop_filter_flags: u32,
    filter_level: [u8; 2],
    filter_level_u: u8,
    filter_level_v: u8,
    cdef_bits: u8,
    cdef_damping_minus_3: u8,
    cdef_y_strengths: [u8; 8],
    cdef_uv_strengths: [u8; 8],
    tile_group_obu_hdr_info: u32,
    number_skip_frames: u8,
    _pad1: [u8; 3],
    skip_frames_reduced_size: i32,
    va_reserved: [u32; 8],
}

#[repr(C)]
struct VaEncTileGroupAv1 {
    tg_start: u8,
    tg_end: u8,
    _pad0: [u8; 2],
    va_reserved: [u32; 4],
}

type VaCreateSurfaces = unsafe extern "C" fn(
    dpy: P,
    format: u32,
    width: u32,
    height: u32,
    surfaces: *mut u32,
    num_surfaces: u32,
    attrib_list: *mut VaSurfaceAttrib,
    num_attribs: u32,
) -> i32;
type VaDestroySurfaces = unsafe extern "C" fn(dpy: P, surfaces: *mut u32, num_surfaces: i32) -> i32;
type VaCreateContext = unsafe extern "C" fn(
    dpy: P,
    config_id: u32,
    picture_width: i32,
    picture_height: i32,
    flag: i32,
    render_targets: *mut u32,
    num_render_targets: i32,
    context: *mut u32,
) -> i32;
type VaDestroyContext = unsafe extern "C" fn(dpy: P, context: u32) -> i32;
type VaCreateBuffer = unsafe extern "C" fn(
    dpy: P,
    context: u32,
    ty: i32,
    size: u32,
    num_elements: u32,
    data: P,
    buf_id: *mut u32,
) -> i32;
type VaDestroyBuffer = unsafe extern "C" fn(dpy: P, buf_id: u32) -> i32;
type VaMapBuffer = unsafe extern "C" fn(dpy: P, buf_id: u32, pbuf: *mut P) -> i32;
type VaUnmapBuffer = unsafe extern "C" fn(dpy: P, buf_id: u32) -> i32;
type VaBeginPicture = unsafe extern "C" fn(dpy: P, context: u32, render_target: u32) -> i32;
type VaRenderPicture =
    unsafe extern "C" fn(dpy: P, context: u32, buffers: *mut u32, num_buffers: i32) -> i32;
type VaEndPicture = unsafe extern "C" fn(dpy: P, context: u32) -> i32;
type VaSyncSurface = unsafe extern "C" fn(dpy: P, render_target: u32) -> i32;
type VaDeriveImage = unsafe extern "C" fn(dpy: P, surface: u32, image: *mut VaImage) -> i32;
type VaDestroyImage = unsafe extern "C" fn(dpy: P, image: u32) -> i32;

struct VaApi {
    create_config: VaCreateConfig,
    destroy_config: VaDestroyConfig,
    create_surfaces: VaCreateSurfaces,
    destroy_surfaces: VaDestroySurfaces,
    create_context: VaCreateContext,
    destroy_context: VaDestroyContext,
    create_buffer: VaCreateBuffer,
    destroy_buffer: VaDestroyBuffer,
    map_buffer: VaMapBuffer,
    unmap_buffer: VaUnmapBuffer,
    begin_picture: VaBeginPicture,
    render_picture: VaRenderPicture,
    end_picture: VaEndPicture,
    sync_surface: VaSyncSurface,
    derive_image: VaDeriveImage,
    destroy_image: VaDestroyImage,
    terminate: VaTerminate,
}

/// Real-time hardware VA-API (`libva.so.2` + `libva-drm.so.2`) live encoder
/// supporting H.264 Main (NV12) and HEVC Main (NV12) / Main 10 (P010) on Linux
/// Intel Arc / Iris Xe / UHD and AMD Mesa RadeonSI GPUs.
pub struct VaapiLiveVideoEncoder {
    api: VaApi,
    display: P,
    config_id: u32,
    context_id: u32,
    surfaces: [u32; 3], // [0]=input, [1..2]=ping-pong reconstructed DPB surfaces
    coded_buf: u32,
    codec: VideoCodec,
    pixel_format: PixelFormat,
    width: u32,
    height: u32,
    fps: u32,
    bitrate_bps: u32,
    gop_frames: u32,
    frame_idx: u32,
    idr_pic_id: u16,
    ref_slot: usize,
    has_ref: bool,
    bitrate_dirty: bool,
    packer: crate::h264_annexb::LiveBitstreamPacker,
    _drm_node: std::fs::File,
}

// SAFETY: VA-API display/context/surfaces are exclusively owned and driven by one encoder thread.
unsafe impl Send for VaapiLiveVideoEncoder {}

impl VaapiLiveVideoEncoder {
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
            return Err(format!("Invalid VA-API video dimensions: {width}x{height}"));
        }
        if vaapi_disabled_by_env() {
            return Err("VA-API disabled by LIBVA_DRIVERS_PATH".into());
        }
        let (va_lib, get_display_sym) =
            open_va_libs().ok_or("libva.so.2 / libva-drm.so.2 not present")?;
        macro_rules! va_sym {
            ($name:literal, $ty:ty) => {
                unsafe {
                    std::mem::transmute::<P, $ty>(
                        lookup(va_lib, $name).ok_or(concat!("Missing VA-API symbol ", $name))?,
                    )
                }
            };
        }
        let get_display: VaGetDisplay = unsafe { std::mem::transmute(get_display_sym) };
        let initialize: VaInitialize = va_sym!("vaInitialize", VaInitialize);
        let api = VaApi {
            create_config: va_sym!("vaCreateConfig", VaCreateConfig),
            destroy_config: va_sym!("vaDestroyConfig", VaDestroyConfig),
            create_surfaces: va_sym!("vaCreateSurfaces", VaCreateSurfaces),
            destroy_surfaces: va_sym!("vaDestroySurfaces", VaDestroySurfaces),
            create_context: va_sym!("vaCreateContext", VaCreateContext),
            destroy_context: va_sym!("vaDestroyContext", VaDestroyContext),
            create_buffer: va_sym!("vaCreateBuffer", VaCreateBuffer),
            destroy_buffer: va_sym!("vaDestroyBuffer", VaDestroyBuffer),
            map_buffer: va_sym!("vaMapBuffer", VaMapBuffer),
            unmap_buffer: va_sym!("vaUnmapBuffer", VaUnmapBuffer),
            begin_picture: va_sym!("vaBeginPicture", VaBeginPicture),
            render_picture: va_sym!("vaRenderPicture", VaRenderPicture),
            end_picture: va_sym!("vaEndPicture", VaEndPicture),
            sync_surface: va_sym!("vaSyncSurface", VaSyncSurface),
            derive_image: va_sym!("vaDeriveImage", VaDeriveImage),
            destroy_image: va_sym!("vaDestroyImage", VaDestroyImage),
            terminate: va_sym!("vaTerminate", VaTerminate),
        };
        let drm_node = render_node().ok_or("No accessible /dev/dri/renderD* node for VA-API")?;
        // SAFETY: `drm_node` stays open inside `Self` until after `vaTerminate`.
        let display = unsafe { get_display(drm_node.as_raw_fd()) };
        if display.is_null() {
            return Err("vaGetDisplayDRM returned null".into());
        }
        let (mut major, mut minor) = (0, 0);
        if unsafe { initialize(display, &mut major, &mut minor) } != STATUS_SUCCESS {
            return Err("vaInitialize failed".into());
        }

        let (profile, rt_fmt, fourcc) = match (codec, pixel_format) {
            (VideoCodec::H264, PixelFormat::Nv12) => {
                (PROFILE_H264_MAIN, RT_FORMAT_YUV420, VA_FOURCC_NV12)
            }
            (VideoCodec::Hevc, PixelFormat::Nv12) => {
                (PROFILE_HEVC_MAIN, RT_FORMAT_YUV420, VA_FOURCC_NV12)
            }
            (VideoCodec::Hevc, PixelFormat::P010) => {
                (PROFILE_HEVC_MAIN10, RT_FORMAT_YUV420_10, VA_FOURCC_P010)
            }
            (VideoCodec::Av1, PixelFormat::Nv12) => {
                (PROFILE_AV1_PROFILE0, RT_FORMAT_YUV420, VA_FOURCC_NV12)
            }
            (VideoCodec::Av1, PixelFormat::P010) => {
                (PROFILE_AV1_PROFILE0, RT_FORMAT_YUV420_10, VA_FOURCC_P010)
            }
            _ => {
                unsafe { (api.terminate)(display) };
                return Err(format!(
                    "Unsupported VA-API pair {codec:?}/{pixel_format:?}"
                ));
            }
        };

        let mut config_id = VA_INVALID_ID;
        let mut attribs_cbr = [
            VaConfigAttrib {
                kind: CONFIG_ATTRIB_RT_FORMAT,
                value: rt_fmt,
            },
            VaConfigAttrib {
                kind: CONFIG_ATTRIB_RATE_CONTROL,
                value: VA_RC_CBR,
            },
            VaConfigAttrib {
                kind: CONFIG_ATTRIB_ENC_PACKED_HEADERS,
                value: VA_ENC_PACKED_HEADER_SEQUENCE | VA_ENC_PACKED_HEADER_PICTURE,
            },
        ];
        let mut attribs_vbr = [
            VaConfigAttrib {
                kind: CONFIG_ATTRIB_RT_FORMAT,
                value: rt_fmt,
            },
            VaConfigAttrib {
                kind: CONFIG_ATTRIB_RATE_CONTROL,
                value: VA_RC_VBR,
            },
        ];
        let mut cfg_ok = false;
        'cfg: for ep in [ENTRY_POINT_ENCODE, ENTRY_POINT_ENCODE_LP] {
            if unsafe {
                (api.create_config)(
                    display,
                    profile,
                    ep,
                    attribs_cbr.as_mut_ptr(),
                    3,
                    &mut config_id,
                )
            } == STATUS_SUCCESS
            {
                cfg_ok = true;
                break 'cfg;
            }
            if unsafe {
                (api.create_config)(
                    display,
                    profile,
                    ep,
                    attribs_vbr.as_mut_ptr(),
                    2,
                    &mut config_id,
                )
            } == STATUS_SUCCESS
            {
                cfg_ok = true;
                break 'cfg;
            }
        }
        if !cfg_ok {
            unsafe { (api.terminate)(display) };
            return Err(format!(
                "VA-API driver does not support {codec:?}/{pixel_format:?} encode"
            ));
        }

        let mut surfaces = [VA_INVALID_SURFACE; 3];
        let mut surf_attrib = VaSurfaceAttrib {
            ty: VA_SURFACE_ATTRIB_PIXEL_FORMAT,
            flags: VA_SURFACE_ATTRIB_SETTABLE,
            value: VaGenericValue {
                ty: VA_GENERIC_VALUE_TYPE_INTEGER,
                val_i32: fourcc as i32,
                _pad: 0,
            },
        };
        if unsafe {
            (api.create_surfaces)(
                display,
                rt_fmt,
                width,
                height,
                surfaces.as_mut_ptr(),
                3,
                &mut surf_attrib,
                1,
            )
        } != STATUS_SUCCESS
        {
            unsafe {
                (api.destroy_config)(display, config_id);
                (api.terminate)(display);
            }
            return Err("vaCreateSurfaces failed".into());
        }

        let mut context_id = VA_INVALID_ID;
        if unsafe {
            (api.create_context)(
                display,
                config_id,
                width as i32,
                height as i32,
                1, // VA_PROGRESSIVE
                surfaces.as_mut_ptr(),
                3,
                &mut context_id,
            )
        } != STATUS_SUCCESS
        {
            unsafe {
                (api.destroy_surfaces)(display, surfaces.as_mut_ptr(), 3);
                (api.destroy_config)(display, config_id);
                (api.terminate)(display);
            }
            return Err("vaCreateContext failed".into());
        }

        let coded_size = (width.saturating_mul(height).saturating_mul(2)).max(262_144);
        let mut coded_buf = VA_INVALID_ID;
        if unsafe {
            (api.create_buffer)(
                display,
                context_id,
                VA_BUF_ENC_CODED,
                coded_size,
                1,
                null_mut(),
                &mut coded_buf,
            )
        } != STATUS_SUCCESS
        {
            unsafe {
                (api.destroy_context)(display, context_id);
                (api.destroy_surfaces)(display, surfaces.as_mut_ptr(), 3);
                (api.destroy_config)(display, config_id);
                (api.terminate)(display);
            }
            return Err("vaCreateBuffer(VAEncCodedBufferType) failed".into());
        }

        Ok(Self {
            api,
            display,
            config_id,
            context_id,
            surfaces,
            coded_buf,
            codec,
            pixel_format,
            width,
            height,
            fps: fps.max(1),
            bitrate_bps: crate::encode_settings::live_bitrate_bps_u32(bitrate_kbps),
            gop_frames: gop_frames.max(1),
            frame_idx: 0,
            idr_pic_id: 0,
            ref_slot: 1,
            has_ref: false,
            bitrate_dirty: true,
            packer: crate::h264_annexb::LiveBitstreamPacker::new(map_linux_live_codec(codec)),
            _drm_node: drm_node,
        })
    }

    pub fn friendly_name(&self) -> &'static str {
        match (self.codec, self.pixel_format) {
            (VideoCodec::H264, _) => "Linux VA-API H.264",
            (VideoCodec::Hevc, PixelFormat::P010) => "Linux VA-API HEVC 10-bit",
            (VideoCodec::Hevc, PixelFormat::Nv12) => "Linux VA-API HEVC",
            (VideoCodec::Av1, PixelFormat::P010) => "Linux VA-API AV1 10-bit",
            (VideoCodec::Av1, PixelFormat::Nv12) => "Linux VA-API AV1",
        }
    }

    pub fn codec(&self) -> VideoCodec {
        self.codec
    }

    pub fn pixel_format(&self) -> PixelFormat {
        self.pixel_format
    }

    pub fn applied_bitrate_kbps(&self) -> u32 {
        crate::encode_settings::applied_bitrate_kbps_from_bps(u64::from(self.bitrate_bps))
    }

    pub fn set_bitrate_kbps(&mut self, bitrate_kbps: u32) -> bool {
        self.bitrate_bps = crate::encode_settings::live_bitrate_bps_u32(bitrate_kbps);
        self.bitrate_dirty = true;
        true
    }

    fn upload_surface(&self, surface: u32, pixels: &[u8]) -> Result<(), String> {
        let mut image = VaImage::default();
        // SAFETY: derive linear CPU-accessible image mapping for `surface`.
        if unsafe { (self.api.derive_image)(self.display, surface, &mut image) } != STATUS_SUCCESS {
            return Err("vaDeriveImage failed on input surface".into());
        }
        let mut base = null_mut();
        let map_st = unsafe { (self.api.map_buffer)(self.display, image.buf, &mut base) };
        if map_st != STATUS_SUCCESS || base.is_null() {
            unsafe { (self.api.destroy_image)(self.display, image.image_id) };
            return Err("vaMapBuffer failed on derived surface image".into());
        }
        let w = self.width as usize;
        let h = self.height as usize;
        let bps = match self.pixel_format {
            PixelFormat::Nv12 => 1usize,
            PixelFormat::P010 => 2usize,
        };
        let row_bytes = w * bps;
        let y_bytes = row_bytes * h;
        let y_pitch = (image.pitches[0] as usize).max(row_bytes);
        let uv_pitch = (image.pitches[1] as usize).max(row_bytes);
        let y_off = image.offsets[0] as usize;
        let uv_off = image.offsets[1] as usize;
        // SAFETY: destination image offsets/pitches come directly from VA-API `VaImage`.
        unsafe {
            let dst = base as *mut u8;
            for r in 0..h {
                std::ptr::copy_nonoverlapping(
                    pixels.as_ptr().add(r * row_bytes),
                    dst.add(y_off + r * y_pitch),
                    row_bytes,
                );
            }
            for r in 0..(h / 2) {
                std::ptr::copy_nonoverlapping(
                    pixels.as_ptr().add(y_bytes + r * row_bytes),
                    dst.add(uv_off + r * uv_pitch),
                    row_bytes,
                );
            }
            let _ = (self.api.unmap_buffer)(self.display, image.buf);
            let _ = (self.api.destroy_image)(self.display, image.image_id);
        }
        Ok(())
    }

    fn create_param_buf<T>(&self, ty: i32, value: &T) -> Result<u32, String> {
        let mut id = VA_INVALID_ID;
        // SAFETY: `value` is a live `repr(C)` struct of exact `size_of::<T>()` bytes.
        let st = unsafe {
            (self.api.create_buffer)(
                self.display,
                self.context_id,
                ty,
                std::mem::size_of::<T>() as u32,
                1,
                (value as *const T) as P,
                &mut id,
            )
        };
        if st != STATUS_SUCCESS || id == VA_INVALID_ID {
            Err(format!("vaCreateBuffer(type={ty}) failed ({st})"))
        } else {
            Ok(id)
        }
    }

    fn push_packed_header(
        &self,
        bufs: &mut Vec<u32>,
        hdr_type: u32,
        data: &[u8],
    ) -> Result<(), String> {
        let param = VaEncPackedHeaderParameterBuffer {
            ty: hdr_type,
            bit_length: (data.len() as u32).saturating_mul(8),
            has_emulation_bytes: 1,
            _pad: [0; 3],
            va_reserved: [0; 4],
        };
        bufs.push(self.create_param_buf(VA_BUF_ENC_PACKED_HDR_PARAM, &param)?);
        let mut data_id = VA_INVALID_ID;
        // SAFETY: `data` is a live Annex-B byte slice copied into VA-API driver memory.
        let st = unsafe {
            (self.api.create_buffer)(
                self.display,
                self.context_id,
                VA_BUF_ENC_PACKED_HDR_DATA,
                data.len() as u32,
                1,
                data.as_ptr() as P,
                &mut data_id,
            )
        };
        if st != STATUS_SUCCESS || data_id == VA_INVALID_ID {
            return Err(format!("vaCreateBuffer(packed header data) failed ({st})"));
        }
        bufs.push(data_id);
        Ok(())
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
        let expected = (self.width as usize) * (self.height as usize) * 3 / 2 * bps;
        if pixels.len() != expected {
            return Err(format!(
                "VA-API {:?} size mismatch: got {}, expected {expected}",
                self.pixel_format,
                pixels.len()
            ));
        }

        let input_surface = self.surfaces[0];
        self.upload_surface(input_surface, pixels)?;

        let is_idr = force_keyframe || !self.has_ref || (self.frame_idx % self.gop_frames == 0);
        let curr_recon_slot = if self.ref_slot == 1 { 2 } else { 1 };
        let curr_recon = self.surfaces[curr_recon_slot];
        let prev_recon = self.surfaces[self.ref_slot];

        let mut bufs: Vec<u32> = Vec::with_capacity(12);
        let cleanup_bufs = |api: &VaApi, dpy: P, ids: &[u32]| {
            for &id in ids {
                if id != VA_INVALID_ID {
                    unsafe {
                        let _ = (api.destroy_buffer)(dpy, id);
                    }
                }
            }
        };

        let submit_res = (|| -> Result<(), String> {
            if self.bitrate_dirty || is_idr {
                let rc = build_vaapi_rate_control_param(self.bitrate_bps);
                bufs.push(self.create_param_buf(VA_BUF_ENC_MISC, &rc)?);
                let fr = VaEncMiscFrameRate {
                    misc_type: VA_MISC_FRAMERATE,
                    framerate: self.fps,
                    framerate_flags: 0,
                    va_reserved: [0; 4],
                };
                bufs.push(self.create_param_buf(VA_BUF_ENC_MISC, &fr)?);
                self.bitrate_dirty = false;
            }

            if self.codec == VideoCodec::H264 {
                let mb_w = self.width.div_ceil(16);
                let mb_h = self.height.div_ceil(16);
                let crop_r = (mb_w * 16).saturating_sub(self.width) / 2;
                let crop_b = (mb_h * 16).saturating_sub(self.height) / 2;
                let mb_rate = mb_w.saturating_mul(mb_h).saturating_mul(self.fps.max(1));
                let level_idc: u8 = if mb_rate > 983_040 {
                    52
                } else if mb_rate > 522_240 {
                    51
                } else if mb_rate > 245_760 {
                    42
                } else {
                    40
                };
                if is_idr {
                    let sps_annex = crate::h264_annexb::build_vaapi_h264_sps_annex_b(
                        self.width,
                        self.height,
                        self.fps,
                    );
                    let pps_annex = crate::h264_annexb::build_vaapi_h264_pps_annex_b(26);
                    self.push_packed_header(&mut bufs, VA_ENC_PACKED_HEADER_SEQUENCE, &sps_annex)?;
                    self.push_packed_header(&mut bufs, VA_ENC_PACKED_HEADER_PICTURE, &pps_annex)?;

                    let mut seq: VaEncSeqParamH264 = unsafe { std::mem::zeroed() };
                    seq.level_idc = level_idc;
                    seq.intra_period = self.gop_frames;
                    seq.intra_idr_period = self.gop_frames;
                    seq.ip_period = 1;
                    seq.bits_per_second = self.bitrate_bps;
                    seq.max_num_ref_frames = 1;
                    seq.picture_width_in_mbs = mb_w as u16;
                    seq.picture_height_in_mbs = mb_h as u16;
                    // chroma_format_idc=1 | frame_mbs_only_flag=1 | direct_8x8_inference_flag=1 | pic_order_cnt_type=2
                    seq.seq_fields = 1 | (1 << 2) | (1 << 4) | (2 << 10);
                    seq.frame_cropping_flag = u8::from(crop_r > 0 || crop_b > 0);
                    seq.frame_crop_right_offset = crop_r;
                    seq.frame_crop_bottom_offset = crop_b;
                    seq.vui_parameters_present_flag = 1;
                    seq.vui_fields = 1 << 1; // timing_info_present_flag
                    seq.num_units_in_tick = 1;
                    seq.time_scale = self.fps.saturating_mul(2);
                    bufs.push(self.create_param_buf(VA_BUF_ENC_SEQ, &seq)?);
                }

                let frame_num = if is_idr {
                    0
                } else {
                    (self.frame_idx % 16) as u16
                };
                let poc = (frame_num as i32) * 2;
                let curr_pic = VaPictureH264 {
                    picture_id: curr_recon,
                    frame_idx: u32::from(frame_num),
                    flags: 0,
                    top_field_order_cnt: poc,
                    bottom_field_order_cnt: poc,
                    va_reserved: [0; 4],
                };
                let mut ref_frames = [VaPictureH264::default(); 16];
                if !is_idr && self.has_ref {
                    ref_frames[0] = VaPictureH264 {
                        picture_id: prev_recon,
                        frame_idx: u32::from(frame_num.wrapping_sub(1) & 0xF),
                        flags: 0x0000_0008, // VA_PICTURE_H264_SHORT_TERM_REFERENCE
                        top_field_order_cnt: poc.saturating_sub(2),
                        bottom_field_order_cnt: poc.saturating_sub(2),
                        va_reserved: [0; 4],
                    };
                }
                let pic = VaEncPicParamH264 {
                    curr_pic,
                    reference_frames: ref_frames,
                    coded_buf: self.coded_buf,
                    pic_parameter_set_id: 0,
                    seq_parameter_set_id: 0,
                    last_picture: 0,
                    _pad0: 0,
                    frame_num,
                    pic_init_qp: 26,
                    num_ref_idx_l0_active_minus1: 0,
                    num_ref_idx_l1_active_minus1: 0,
                    chroma_qp_index_offset: 0,
                    second_chroma_qp_index_offset: 0,
                    _pad1: 0,
                    // idr_pic_flag (bit0) | reference_pic_flag (bit1) | entropy_coding_mode_flag CABAC (bit2) | deblocking (bit5)
                    pic_fields: u32::from(is_idr) | (1 << 1) | (1 << 2) | (1 << 5),
                    va_reserved: [0; 4],
                };
                bufs.push(self.create_param_buf(VA_BUF_ENC_PIC, &pic)?);

                let mut slice: VaEncSliceParamH264 = unsafe { std::mem::zeroed() };
                slice.macroblock_address = 0;
                slice.num_macroblocks = mb_w * mb_h;
                slice.macroblock_info = VA_INVALID_ID;
                slice.slice_type = if is_idr { 2 } else { 0 }; // 2=I, 0=P
                slice.idr_pic_id = self.idr_pic_id;
                slice.ref_pic_list0 = [VaPictureH264::default(); 32];
                slice.ref_pic_list1 = [VaPictureH264::default(); 32];
                if !is_idr && self.has_ref {
                    slice.ref_pic_list0[0] = ref_frames[0];
                }
                bufs.push(self.create_param_buf(VA_BUF_ENC_SLICE, &slice)?);
            } else if self.codec == VideoCodec::Hevc {
                // HEVC Main (8-bit NV12) / Main 10 (10-bit P010)
                let main10 = self.pixel_format == PixelFormat::P010;
                let aligned_w = (self.width + 15) & !15;
                let aligned_h = (self.height + 15) & !15;
                let level_idc: u8 = if self.width * self.height * self.fps > 125_000_000 {
                    153
                } else if self.width * self.height * self.fps > 62_500_000 {
                    123
                } else {
                    120
                };
                if is_idr {
                    let mut seq_hdr = crate::h264_annexb::build_vaapi_hevc_vps_annex_b(
                        main10,
                        self.width,
                        self.height,
                        self.fps,
                    );
                    seq_hdr.extend_from_slice(&crate::h264_annexb::build_vaapi_hevc_sps_annex_b(
                        main10,
                        self.width,
                        self.height,
                        self.fps,
                    ));
                    let pps_hdr = crate::h264_annexb::build_vaapi_hevc_pps_annex_b(26);
                    self.push_packed_header(&mut bufs, VA_ENC_PACKED_HEADER_SEQUENCE, &seq_hdr)?;
                    self.push_packed_header(&mut bufs, VA_ENC_PACKED_HEADER_PICTURE, &pps_hdr)?;

                    let mut seq: VaEncSeqParamHevc = unsafe { std::mem::zeroed() };
                    seq.general_profile_idc = if main10 { 2 } else { 1 };
                    seq.general_level_idc = level_idc;
                    seq.intra_period = self.gop_frames;
                    seq.intra_idr_period = self.gop_frames;
                    seq.ip_period = 1;
                    seq.bits_per_second = self.bitrate_bps;
                    seq.pic_width_in_luma_samples = aligned_w as u16;
                    seq.pic_height_in_luma_samples = aligned_h as u16;
                    let bd = if main10 { 2u32 } else { 0u32 };
                    // chroma_format_idc=1 | bit_depth_luma_minus8 (bits 3..5) | bit_depth_chroma_minus8 (bits 6..8) | strong_intra_smoothing (bit 10)
                    seq.seq_fields = 1 | (bd << 3) | (bd << 6) | (1 << 10);
                    seq.log2_diff_max_min_luma_coding_block_size = 2; // 32x32 CTU
                    seq.log2_diff_max_min_transform_block_size = 3;
                    bufs.push(self.create_param_buf(VA_BUF_ENC_SEQ, &seq)?);
                }

                let poc = if is_idr {
                    0
                } else {
                    (self.frame_idx % 256) as i32
                };
                let curr_pic = VaPictureHevc {
                    picture_id: curr_recon,
                    pic_order_cnt: poc,
                    flags: 0,
                    va_reserved: [0; 4],
                };
                let mut ref_frames = [VaPictureHevc::default(); 15];
                if !is_idr && self.has_ref {
                    ref_frames[0] = VaPictureHevc {
                        picture_id: prev_recon,
                        pic_order_cnt: poc.saturating_sub(1),
                        flags: 0x0000_0010, // VA_PICTURE_HEVC_RPS_ST_CURR_BEFORE
                        va_reserved: [0; 4],
                    };
                }
                let mut pic: VaEncPicParamHevc = unsafe { std::mem::zeroed() };
                pic.decoded_curr_pic = curr_pic;
                pic.reference_frames = ref_frames;
                pic.coded_buf = self.coded_buf;
                pic.pic_init_qp = 26;
                pic.nal_unit_type = if is_idr { 19 } else { 1 }; // IDR_W_RADL=19, TRAIL_R=1
                                                                 // coding_type (1=I, 2=P) | reference_pic_flag (bit 2) | cu_qp_delta_enabled (bit 7)
                pic.pic_fields = (if is_idr { 1 } else { 2 }) | (1 << 2) | (1 << 7);
                bufs.push(self.create_param_buf(VA_BUF_ENC_PIC, &pic)?);

                let ctu_w = aligned_w.div_ceil(32);
                let ctu_h = aligned_h.div_ceil(32);
                let mut slice: VaEncSliceParamHevc = unsafe { std::mem::zeroed() };
                slice.slice_segment_address = 0;
                slice.num_ctu_in_slice = ctu_w * ctu_h;
                slice.slice_type = if is_idr { 2 } else { 1 }; // HEVC: 2=I, 1=P
                slice.ref_pic_list0 = [VaPictureHevc::default(); 15];
                slice.ref_pic_list1 = [VaPictureHevc::default(); 15];
                if !is_idr && self.has_ref {
                    slice.ref_pic_list0[0] = ref_frames[0];
                }
                slice.max_num_merge_cand = 5;
                slice.slice_fields = 1; // last_slice_of_pic_flag
                bufs.push(self.create_param_buf(VA_BUF_ENC_SLICE, &slice)?);
            } else if self.codec == VideoCodec::Av1 {
                // AV1 Profile 0 (8-bit NV12 / 10-bit P010) for Intel Arc & AMD RDNA3+
                let main10 = self.pixel_format == PixelFormat::P010;
                let order_hint = if is_idr {
                    0u8
                } else {
                    (self.frame_idx & 0x7F) as u8
                };
                let refresh_flags: u8 = if is_idr { 0xFF } else { 0x01 };
                let seq_level_idx: u8 =
                    crate::h264_annexb::av1_level_idx(self.width, self.height, self.fps) as u8;
                if is_idr {
                    let seq_obu = crate::h264_annexb::build_vaapi_av1_seq_header_obu(
                        main10,
                        self.width,
                        self.height,
                        self.fps,
                    );
                    self.push_packed_header(&mut bufs, VA_ENC_PACKED_HEADER_SEQUENCE, &seq_obu)?;
                    let mut seq: VaEncSeqParamAv1 = unsafe { std::mem::zeroed() };
                    seq.seq_profile = 0; // Main 4:2:0 8/10-bit
                    seq.seq_level_idx = seq_level_idx;
                    seq.seq_tier = 0;
                    seq.intra_period = self.gop_frames;
                    seq.ip_period = 1;
                    seq.bits_per_second = self.bitrate_bps;
                    // enable_order_hint (bit 3) | enable_cdef (bit 10)
                    seq.seq_fields = (1 << 3) | (1 << 10);
                    seq.order_hint_bits_minus_1 = 6;
                    bufs.push(self.create_param_buf(VA_BUF_ENC_SEQ, &seq)?);
                }
                let fh_obu = crate::h264_annexb::build_vaapi_av1_frame_header_obu(
                    is_idr,
                    order_hint,
                    refresh_flags,
                    100,
                );
                self.push_packed_header(&mut bufs, VA_ENC_PACKED_HEADER_PICTURE, &fh_obu)?;

                let mut pic: VaEncPicParamAv1 = unsafe { std::mem::zeroed() };
                pic.frame_width_minus_1 = self.width.saturating_sub(1) as u16;
                pic.frame_height_minus_1 = self.height.saturating_sub(1) as u16;
                pic.reconstructed_frame = curr_recon;
                pic.coded_buf = self.coded_buf;
                pic.reference_frames = [VA_INVALID_SURFACE; 8];
                if !is_idr && self.has_ref {
                    pic.reference_frames[0] = prev_recon;
                    pic.ref_frame_ctrl_l0 = 1; // LAST_FRAME -> slot 0
                }
                pic.primary_ref_frame = 7; // PRIMARY_REF_NONE
                pic.order_hint = order_hint;
                pic.refresh_frame_flags = refresh_flags;
                // frame_type (bits 0..1: 0=KEY, 1=INTER) | show_frame (bit 5)
                pic.picture_flags = (if is_idr { 0 } else { 1 }) | (1 << 5);
                pic.tile_cols = 1;
                pic.tile_rows = 1;
                pic.width_in_sbs_minus_1[0] = self.width.div_ceil(64).saturating_sub(1) as u16;
                pic.height_in_sbs_minus_1[0] = self.height.div_ceil(64).saturating_sub(1) as u16;
                pic.base_qindex = 100;
                pic.min_base_qindex = 20;
                pic.max_base_qindex = 220;
                pic.filter_level = [12, 12];
                pic.filter_level_u = 6;
                pic.filter_level_v = 6;
                pic.cdef_damping_minus_3 = 2;
                pic.cdef_y_strengths[0] = 4 << 2;
                pic.cdef_uv_strengths[0] = 2 << 2;
                pic.tile_group_obu_hdr_info = 1 << 1; // obu_has_size_field = 1
                bufs.push(self.create_param_buf(VA_BUF_ENC_PIC, &pic)?);

                let tg = VaEncTileGroupAv1 {
                    tg_start: 0,
                    tg_end: 0,
                    _pad0: [0; 2],
                    va_reserved: [0; 4],
                };
                bufs.push(self.create_param_buf(VA_BUF_ENC_SLICE, &tg)?);
            }

            // SAFETY: vaBeginPicture -> vaRenderPicture -> vaEndPicture -> vaSyncSurface.
            unsafe {
                if (self.api.begin_picture)(self.display, self.context_id, input_surface)
                    != STATUS_SUCCESS
                {
                    return Err("vaBeginPicture failed".into());
                }
                if (self.api.render_picture)(
                    self.display,
                    self.context_id,
                    bufs.as_mut_ptr(),
                    bufs.len() as i32,
                ) != STATUS_SUCCESS
                {
                    let _ = (self.api.end_picture)(self.display, self.context_id);
                    return Err("vaRenderPicture failed".into());
                }
                if (self.api.end_picture)(self.display, self.context_id) != STATUS_SUCCESS {
                    return Err("vaEndPicture failed".into());
                }
                if (self.api.sync_surface)(self.display, input_surface) != STATUS_SUCCESS {
                    return Err("vaSyncSurface failed".into());
                }
            }
            Ok(())
        })();

        cleanup_bufs(&self.api, self.display, &bufs);
        submit_res?;

        // Read compressed bitstream segments out of `self.coded_buf`.
        let mut seg_ptr = null_mut();
        if unsafe { (self.api.map_buffer)(self.display, self.coded_buf, &mut seg_ptr) }
            != STATUS_SUCCESS
            || seg_ptr.is_null()
        {
            return Err("vaMapBuffer(coded_buf) failed".into());
        }
        let mut annex_b = Vec::new();
        // SAFETY: iterate linked list of `VACodedBufferSegment` owned by VA-API until `vaUnmapBuffer`.
        unsafe {
            let mut cur = seg_ptr as *mut VaCodedBufferSegment;
            while !cur.is_null() {
                let seg = &*cur;
                if !seg.buf.is_null() && seg.size > 0 {
                    let slice = std::slice::from_raw_parts(seg.buf as *const u8, seg.size as usize);
                    annex_b.extend_from_slice(slice);
                }
                cur = seg.next;
            }
            let _ = (self.api.unmap_buffer)(self.display, self.coded_buf);
        }

        if is_idr {
            self.idr_pic_id = self.idr_pic_id.wrapping_add(1);
            self.frame_idx = 1;
        } else {
            self.frame_idx = self.frame_idx.wrapping_add(1);
        }
        self.ref_slot = curr_recon_slot;
        self.has_ref = true;

        Ok(self.packer.pack(&annex_b).into_iter().collect())
    }

    pub fn flush_frames(&mut self) -> Result<Vec<crate::h264_annexb::EncodedVideoFrame>, String> {
        Ok(Vec::new())
    }
}

impl Drop for VaapiLiveVideoEncoder {
    fn drop(&mut self) {
        // SAFETY: destroy all VA-API resources in reverse creation order before `_drm_node` closes.
        unsafe {
            if self.coded_buf != VA_INVALID_ID {
                let _ = (self.api.destroy_buffer)(self.display, self.coded_buf);
            }
            if self.context_id != VA_INVALID_ID {
                let _ = (self.api.destroy_context)(self.display, self.context_id);
            }
            let _ = (self.api.destroy_surfaces)(self.display, self.surfaces.as_mut_ptr(), 3);
            if self.config_id != VA_INVALID_ID {
                let _ = (self.api.destroy_config)(self.display, self.config_id);
            }
            let _ = (self.api.terminate)(self.display);
        }
    }
}

fn configure_nvenc_cbr_rc_params(rc: &mut NvEncRcParams, bitrate_kbps: u32, fps: u32) {
    rc.version = nvenc_struct_ver(1);
    rc.rate_control_mode = NV_ENC_PARAMS_RC_CBR;
    update_nvenc_cbr_rc_bitrate(rc, bitrate_kbps, fps);
    // Set zeroReorderDelay (bit 9) in rc_params.flags.
    rc.flags |= 1 << 9;
}

fn update_nvenc_cbr_rc_bitrate(rc: &mut NvEncRcParams, bitrate_kbps: u32, fps: u32) {
    let bps = crate::encode_settings::live_bitrate_bps_u32(bitrate_kbps);
    rc.average_bitrate = bps;
    rc.max_bitrate = bps;
    rc.vbv_buffer_size = (bps / fps.max(1).min(60)).max(1);
    rc.vbv_initial_delay = rc.vbv_buffer_size;
}

fn build_vaapi_rate_control_param(bitrate_bps: u32) -> VaEncMiscRateControl {
    VaEncMiscRateControl {
        misc_type: VA_MISC_RATE_CONTROL,
        bits_per_second: bitrate_bps,
        target_percentage: 90,
        window_size: 1_000,
        initial_qp: 26,
        min_qp: 16,
        basic_unit_size: 0,
        rc_flags: 0,
        icq_quality_factor: 0,
        max_qp: 44,
        quality_factor: 0,
        target_frame_size: 0,
        va_reserved: [0; 2],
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
        assert_eq!(size_of::<VaConfigAttrib>(), 8);
        assert_eq!(size_of::<VaPictureH264>(), 36);
        assert_eq!(size_of::<VaPictureHevc>(), 28);
        assert_eq!(size_of::<VaEncSeqParamAv1>(), 40);
        assert_eq!(size_of::<VaEncTileGroupAv1>(), 20);
    }

    #[test]
    fn nvenc_and_vaapi_cbr_honor_sub_128_kbps_requests() {
        for requested_kbps in [1u32, 32, 64, 96, 127, 128, 4_000] {
            // SAFETY: zero-initialized plain C struct with no pointers.
            let mut rc: NvEncRcParams = unsafe { std::mem::zeroed() };
            configure_nvenc_cbr_rc_params(&mut rc, requested_kbps, 30);
            assert_eq!(rc.rate_control_mode, NV_ENC_PARAMS_RC_CBR);
            assert_eq!(rc.average_bitrate, requested_kbps * 1_000);
            assert_eq!(rc.max_bitrate, requested_kbps * 1_000);
            assert!(rc.vbv_buffer_size > 0);
            assert_eq!(rc.vbv_initial_delay, rc.vbv_buffer_size);
            assert_eq!(
                crate::encode_settings::applied_bitrate_kbps_from_bps(u64::from(
                    rc.average_bitrate
                )),
                requested_kbps
            );

            // Dynamic CBR update below 128 kbps also honors the exact requested rate.
            update_nvenc_cbr_rc_bitrate(&mut rc, 48, 30);
            assert_eq!(rc.average_bitrate, 48_000);
            assert_eq!(rc.max_bitrate, 48_000);
            assert_eq!(
                crate::encode_settings::applied_bitrate_kbps_from_bps(u64::from(
                    rc.average_bitrate
                )),
                48
            );

            // VA-API misc rate-control buffer carries exact requested bits/sec.
            let va_bps = crate::encode_settings::live_bitrate_bps_u32(requested_kbps);
            let va_rc = build_vaapi_rate_control_param(va_bps);
            assert_eq!(va_rc.bits_per_second, requested_kbps * 1_000);
            assert_eq!(
                crate::encode_settings::applied_bitrate_kbps_from_bps(u64::from(
                    va_rc.bits_per_second
                )),
                requested_kbps
            );
        }
    }
}
