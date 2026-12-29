//!
//! The driver library decode path: the video decode engine the graphics
//! stack publishes, reached through the driver library's own interface
//! (`libva.so.2`) and the DRM display entry point (`libva-drm.so.2`).
//!
//! Every entry point is looked up at run time in the machine's own library,
//! so a machine without the driver library still runs the product; the
//! backend then reports why it is unavailable and the caller decodes with
//! the processor instead.
//!
//! The decoded picture is always eight bit four two zero planar, whatever
//! the surface layout the driver hands the picture back in is.
//!

use super::{DecodeBackendInfo, DecodeBackendKind, DecodeCodec, DecodedFrame, HardwareDecoder};

#[cfg(target_os = "linux")]
mod imp {
    use super::{DecodeBackendInfo, DecodeBackendKind, DecodeCodec, DecodedFrame, HardwareDecoder};
    use std::ffi::{c_char, c_void, CString};
    use std::os::fd::AsRawFd;
    use std::ptr::null_mut;

    type P = *mut c_void;

    // ------------------------------------------------------------------
    // The driver's own constants, taken from `va/va.h` and `va/va_backend.h`.
    // ------------------------------------------------------------------

    /// The status that means the driver took the request.
    const STATUS_SUCCESS: i32 = 0;
    /// `VAProfileH264Main`.
    const PROFILE_H264_MAIN: i32 = 6;
    /// `VAProfileHEVCMain`.
    const PROFILE_HEVC_MAIN: i32 = 17;
    /// `VAProfileAV1Profile0`.
    const PROFILE_AV1_PROFILE0: i32 = 32;
    /// `VAEntrypointVLD`, the video decode entry point.
    const ENTRY_POINT_VLD: i32 = 1;
    /// `VAConfigAttribRTFormat`.
    const CONFIG_ATTRIB_RT_FORMAT: i32 = 0;
    /// `VAConfigAttribMaxPictureWidth`.
    const CONFIG_ATTRIB_MAX_PICTURE_WIDTH: i32 = 18;
    /// `VAConfigAttribMaxPictureHeight`.
    const CONFIG_ATTRIB_MAX_PICTURE_HEIGHT: i32 = 19;
    /// `VA_RT_FORMAT_YUV420`, eight bits a sample, four two zero.
    const RT_FORMAT_YUV420: u32 = 0x0000_0001;
    /// `VA_FOURCC_YV12`.
    const FOURCC_YV12: u32 = 0x3231_5659;
    /// `VA_FOURCC_NV12`.
    const FOURCC_NV12: u32 = 0x3231_564E;
    /// `VA_FOURCC_I420`.
    const FOURCC_I420: u32 = 0x3032_3449;
    /// `VASliceParameterBufferType`, the buffer that describes the slices.
    const BUFFER_TYPE_SLICE_PARAMETER: i32 = 4;
    /// `VASliceDataBufferType`, the buffer that carries the coded bytes.
    const BUFFER_TYPE_SLICE_DATA: i32 = 5;
    /// The id that means "no object" (`VA_INVALID_ID`).
    const INVALID_ID: u32 = 0xFFFF_FFFF;
    /// `VA_SLICE_DATA_FLAG_ALL`, the whole slice is in the buffer.
    const SLICE_DATA_FLAG_ALL: u32 = 0x00;
    /// `VA_PROGRESSIVE`, the picture is not interlaced.
    const PROGRESSIVE: i32 = 0x1;

    // ------------------------------------------------------------------
    // The driver's own structures, mirrored exactly.
    // ------------------------------------------------------------------

    /// The eight byte `VAConfigAttrib` layout from `va/va.h`.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VaConfigAttrib {
        kind: i32,
        value: u32,
    }

    /// The `VAImageFormat` layout from `va/va.h`.
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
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

    /// The `VAImage` layout from `va/va.h`.
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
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

    /// The `VAPictureH264` layout from `va/va.h`.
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
                picture_id: INVALID_ID,
                frame_idx: 0,
                flags: 0,
                top_field_order_cnt: 0,
                bottom_field_order_cnt: 0,
                va_reserved: [0; 4],
            }
        }
    }

    /// The `VASliceParameterBufferH264` layout from `va/va.h`.
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct VaSliceParameterBufferH264 {
        slice_data_size: u32,
        slice_data_offset: u32,
        slice_data_flag: u32,
        slice_data_bit_offset: u16,
        first_mb_in_slice: u16,
        slice_type: u8,
        direct_spatial_mv_pred_flag: u8,
        num_ref_idx_l0_active_minus1: u8,
        num_ref_idx_l1_active_minus1: u8,
        cabac_init_idc: u8,
        slice_qp_delta: i8,
        disable_deblocking_filter_idc: u8,
        slice_alpha_c0_offset_div2: i8,
        slice_beta_offset_div2: i8,
        ref_pic_list0: [VaPictureH264; 32],
        ref_pic_list1: [VaPictureH264; 32],
        luma_log2_weight_denom: u8,
        chroma_log2_weight_denom: u8,
        luma_weight_l0_flag: u8,
        luma_weight_l0: [i16; 32],
        luma_offset_l0: [i16; 32],
        chroma_weight_l0_flag: u8,
        chroma_weight_l0: [[i16; 2]; 32],
        chroma_offset_l0: [[i16; 2]; 32],
        luma_weight_l1_flag: u8,
        luma_weight_l1: [i16; 32],
        luma_offset_l1: [i16; 32],
        chroma_weight_l1_flag: u8,
        chroma_weight_l1: [[i16; 2]; 32],
        chroma_offset_l1: [[i16; 2]; 32],
        va_reserved: [u32; 4],
    }

    // ------------------------------------------------------------------
    // The driver's entry points.
    // ------------------------------------------------------------------

    type VaGetDisplay = unsafe extern "C" fn(fd: i32) -> P;
    type VaInitialize = unsafe extern "C" fn(dpy: P, major: *mut i32, minor: *mut i32) -> i32;
    type VaTerminate = unsafe extern "C" fn(dpy: P) -> i32;
    type VaCreateConfig = unsafe extern "C" fn(
        dpy: P,
        profile: i32,
        entrypoint: i32,
        attribs: *mut VaConfigAttrib,
        count: i32,
        config: *mut u32,
    ) -> i32;
    type VaDestroyConfig = unsafe extern "C" fn(dpy: P, config: u32) -> i32;
    type VaGetConfigAttributes = unsafe extern "C" fn(
        dpy: P,
        profile: i32,
        entrypoint: i32,
        attribs: *mut VaConfigAttrib,
        count: i32,
    ) -> i32;
    type VaCreateContext = unsafe extern "C" fn(
        dpy: P,
        config: u32,
        width: i32,
        height: i32,
        flag: i32,
        targets: *mut u32,
        num_targets: i32,
        context: *mut u32,
    ) -> i32;
    type VaDestroyContext = unsafe extern "C" fn(dpy: P, context: u32) -> i32;
    type VaCreateBuffer = unsafe extern "C" fn(
        dpy: P,
        context: u32,
        kind: i32,
        size: u32,
        num_elements: u32,
        data: P,
        buf: *mut u32,
    ) -> i32;
    type VaDestroyBuffer = unsafe extern "C" fn(dpy: P, buf: u32) -> i32;
    type VaMapBuffer = unsafe extern "C" fn(dpy: P, buf: u32, pbuf: *mut P) -> i32;
    type VaUnmapBuffer = unsafe extern "C" fn(dpy: P, buf: u32) -> i32;
    type VaCreateSurfaces = unsafe extern "C" fn(
        dpy: P,
        format: u32,
        width: u32,
        height: u32,
        surfaces: *mut u32,
        num_surfaces: u32,
        // The attribute list. The driver owns the shape of it, so the list
        // is passed as raw memory and this backend sends none.
        attribs: *mut c_void,
        num_attribs: u32,
    ) -> i32;
    type VaDestroySurfaces = unsafe extern "C" fn(dpy: P, surfaces: *mut u32, num_surfaces: i32) -> i32;
    type VaBeginPicture = unsafe extern "C" fn(dpy: P, context: u32, target: u32) -> i32;
    type VaRenderPicture =
        unsafe extern "C" fn(dpy: P, context: u32, buffers: *mut u32, num_buffers: i32) -> i32;
    type VaEndPicture = unsafe extern "C" fn(dpy: P, context: u32) -> i32;
    type VaSyncSurface = unsafe extern "C" fn(dpy: P, target: u32) -> i32;
    type VaCreateImage =
        unsafe extern "C" fn(dpy: P, format: *mut VaImageFormat, width: i32, height: i32, image: *mut VaImage) -> i32;
    type VaDeriveImage = unsafe extern "C" fn(dpy: P, surface: u32, image: *mut VaImage) -> i32;
    type VaDestroyImage = unsafe extern "C" fn(dpy: P, image: u32) -> i32;
    type VaGetImage = unsafe extern "C" fn(
        dpy: P,
        surface: u32,
        x: i32,
        y: i32,
        width: u32,
        height: u32,
        image: u32,
    ) -> i32;
    type VaQueryImageFormats = unsafe extern "C" fn(dpy: P, formats: *mut VaImageFormat, num: *mut i32) -> i32;
    type VaQueryConfigProfiles = unsafe extern "C" fn(dpy: P, profiles: *mut i32, num: *mut i32) -> i32;

    /// The entry points this backend drives.
    #[derive(Clone, Copy)]
    struct VaApi {
        initialize: VaInitialize,
        terminate: VaTerminate,
        create_config: VaCreateConfig,
        destroy_config: VaDestroyConfig,
        get_config_attributes: VaGetConfigAttributes,
        create_context: VaCreateContext,
        destroy_context: VaDestroyContext,
        create_buffer: VaCreateBuffer,
        destroy_buffer: VaDestroyBuffer,
        map_buffer: VaMapBuffer,
        unmap_buffer: VaUnmapBuffer,
        create_surfaces: VaCreateSurfaces,
        destroy_surfaces: VaDestroySurfaces,
        begin_picture: VaBeginPicture,
        render_picture: VaRenderPicture,
        end_picture: VaEndPicture,
        sync_surface: VaSyncSurface,
        create_image: VaCreateImage,
        derive_image: VaDeriveImage,
        destroy_image: VaDestroyImage,
        get_image: VaGetImage,
        query_image_formats: VaQueryImageFormats,
    }

    #[link(name = "dl")]
    extern "C" {
        fn dlopen(n: *const c_char, f: i32) -> P;
        fn dlsym(lib: P, n: *const u8) -> P;
    }

    /// Open a shared library, or nothing when the machine does not have it.
    fn open_library(name: &str) -> Option<P> {
        let name = CString::new(name).ok()?;
        // SAFETY: the name is a NUL-terminated C string and RTLD_NOW is a
        // valid flag.
        let handle = unsafe { dlopen(name.as_ptr(), 2) };
        if handle.is_null() {
            None
        } else {
            Some(handle)
        }
    }

    /// Look a name up in an open library.
    fn lookup_symbol(handle: P, name: &str) -> Option<P> {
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

    /// Look the driver's entry points up in the library that was opened.
    fn resolve_api(lib: P) -> Result<VaApi, String> {
        macro_rules! va_sym {
            ($name:literal, $ty:ty) => {
                unsafe {
                    // SAFETY: the symbol was found in the driver library that
                    // is open, and it is called with the arguments that
                    // library documents for it.
                    std::mem::transmute::<P, $ty>(
                        lookup_symbol(lib, $name).ok_or(concat!("Missing VA-API symbol ", $name))?,
                    )
                }
            };
        }
        Ok(VaApi {
            initialize: va_sym!("vaInitialize", VaInitialize),
            terminate: va_sym!("vaTerminate", VaTerminate),
            create_config: va_sym!("vaCreateConfig", VaCreateConfig),
            destroy_config: va_sym!("vaDestroyConfig", VaDestroyConfig),
            get_config_attributes: va_sym!("vaGetConfigAttributes", VaGetConfigAttributes),
            create_context: va_sym!("vaCreateContext", VaCreateContext),
            destroy_context: va_sym!("vaDestroyContext", VaDestroyContext),
            create_buffer: va_sym!("vaCreateBuffer", VaCreateBuffer),
            destroy_buffer: va_sym!("vaDestroyBuffer", VaDestroyBuffer),
            map_buffer: va_sym!("vaMapBuffer", VaMapBuffer),
            unmap_buffer: va_sym!("vaUnmapBuffer", VaUnmapBuffer),
            create_surfaces: va_sym!("vaCreateSurfaces", VaCreateSurfaces),
            destroy_surfaces: va_sym!("vaDestroySurfaces", VaDestroySurfaces),
            begin_picture: va_sym!("vaBeginPicture", VaBeginPicture),
            render_picture: va_sym!("vaRenderPicture", VaRenderPicture),
            end_picture: va_sym!("vaEndPicture", VaEndPicture),
            sync_surface: va_sym!("vaSyncSurface", VaSyncSurface),
            create_image: va_sym!("vaCreateImage", VaCreateImage),
            derive_image: va_sym!("vaDeriveImage", VaDeriveImage),
            destroy_image: va_sym!("vaDestroyImage", VaDestroyImage),
            get_image: va_sym!("vaGetImage", VaGetImage),
            query_image_formats: va_sym!("vaQueryImageFormats", VaQueryImageFormats),
        })
    }

    /// The profile list the driver publishes, whichever name it uses.
    ///
    /// The driver library named the entry point `vaGetConfigProfiles` before
    /// it was renamed `vaQueryConfigProfiles`; both are looked up and the one
    /// the library carries is used.
    fn profile_query(lib: P) -> Option<VaQueryConfigProfiles> {
        let symbol = lookup_symbol(lib, "vaQueryConfigProfiles")
            .or_else(|| lookup_symbol(lib, "vaGetConfigProfiles"))?;
        // SAFETY: the symbol came from the driver library and both entry
        // points take the same arguments.
        Some(unsafe { std::mem::transmute::<P, VaQueryConfigProfiles>(symbol) })
    }

    /// The profiles the driver offers.
    fn query_profiles(
        display: P,
        query: Option<VaQueryConfigProfiles>,
    ) -> Option<Vec<i32>> {
        let query = query?;
        let mut count = 0i32;
        // SAFETY: the count pointer is live for the call.
        if unsafe { query(display, null_mut(), &mut count) } != STATUS_SUCCESS || count <= 0 {
            return None;
        }
        let mut profiles = vec![0i32; count as usize];
        // SAFETY: the list holds exactly the count the driver asked for.
        if unsafe { query(display, profiles.as_mut_ptr(), &mut count) } != STATUS_SUCCESS {
            return None;
        }
        profiles.truncate(count.max(0) as usize);
        Some(profiles)
    }

    /// What the driver library offers on this machine.
    pub fn vaapi_backend_info() -> DecodeBackendInfo {
        let library = match open_library("libva.so.2") {
            Some(library) => library,
            None => {
                return DecodeBackendInfo {
                    kind: DecodeBackendKind::VaApi,
                    available: false,
                    engine: String::new(),
                    codecs: Vec::new(),
                    detail: "the driver library libva.so.2 is not present on this machine".into(),
                }
            }
        };
        let display_symbol = open_library("libva-drm.so.2")
            .and_then(|drm| lookup_symbol(drm, "vaGetDisplayDRM"))
            .or_else(|| lookup_symbol(library, "vaGetDisplayDRM"));
        let Some(display_symbol) = display_symbol else {
            return DecodeBackendInfo {
                kind: DecodeBackendKind::VaApi,
                available: false,
                engine: String::new(),
                codecs: Vec::new(),
                detail: "the DRM display library libva-drm.so.2 does not offer vaGetDisplayDRM"
                    .into(),
            };
        };
        let api = match resolve_api(library) {
            Ok(api) => api,
            Err(reason) => {
                return DecodeBackendInfo {
                    kind: DecodeBackendKind::VaApi,
                    available: false,
                    engine: String::new(),
                    codecs: Vec::new(),
                    detail: reason,
                }
            }
        };
        let Some(node) = render_node() else {
            return DecodeBackendInfo {
                kind: DecodeBackendKind::VaApi,
                available: false,
                engine: String::new(),
                codecs: Vec::new(),
                detail: "this machine publishes no /dev/dri/renderD128 or renderD129 node".into(),
            };
        };
        // SAFETY: the symbol came from a library that was opened.
        let get_display: VaGetDisplay = unsafe { std::mem::transmute(display_symbol) };
        // SAFETY: the node is open for as long as the file is held.
        let display = unsafe { get_display(node.as_raw_fd()) };
        if display.is_null() {
            return DecodeBackendInfo {
                kind: DecodeBackendKind::VaApi,
                available: false,
                engine: String::new(),
                codecs: Vec::new(),
                detail: "the driver library gave no display for this render node".into(),
            };
        }
        let (mut major, mut minor) = (0, 0);
        // SAFETY: the display came from the driver library and the version
        // pointers are live for the call.
        let status = unsafe { (api.initialize)(display, &mut major, &mut minor) };
        if status != STATUS_SUCCESS {
            return DecodeBackendInfo {
                kind: DecodeBackendKind::VaApi,
                available: false,
                engine: String::new(),
                codecs: Vec::new(),
                detail: format!("the driver library did not start its driver (status {status})"),
            };
        }
        let profiles = query_profiles(display, profile_query(library));
        let mut codecs = Vec::new();
        let mut offered = Vec::new();
        for (profile, codec) in [
            (PROFILE_H264_MAIN, DecodeCodec::H264),
            (PROFILE_HEVC_MAIN, DecodeCodec::Hevc),
            (PROFILE_AV1_PROFILE0, DecodeCodec::Av1),
        ] {
            let present = match &profiles {
                Some(list) => list.contains(&profile),
                None => true,
            };
            if present {
                offered.push(codec.name().to_string());
                if codec == DecodeCodec::H264 {
                    codecs.push(codec);
                }
            }
        }
        // SAFETY: the display was initialized above and this call ends it.
        unsafe { (api.terminate)(display) };
        let mut detail = format!(
            "the driver library offers the {} profile",
            offered.join(", ")
        );
        if profiles.is_none() {
            detail.push_str("; the driver publishes no profile list, so the known profiles are assumed");
        }
        if !offered.iter().any(|name| name == "hevc") {
            detail.push_str("; no HEVC profile is offered");
        }
        detail.push_str("; this backend submits H.264 pictures only");
        DecodeBackendInfo {
            kind: DecodeBackendKind::VaApi,
            available: !codecs.is_empty(),
            engine: "VA-API".into(),
            codecs,
            detail,
        }
    }

    /// A decoder that turns compressed pictures into pictures through the
    /// driver library.
    pub struct VaApiDecoder {
        api: VaApi,
        display: P,
        config_id: u32,
        context_id: u32,
        surface_id: u32,
        readback: Option<VaImage>,
        codec: DecodeCodec,
        width: u32,
        height: u32,
        /// The render node, held open for as long as the display lives.
        _node: std::fs::File,
        sequence: Option<H264Sequence>,
    }

    // SAFETY: the display, the context and the surface are owned by this
    // decoder alone and are only driven from the thread that owns it.
    unsafe impl Send for VaApiDecoder {}

    impl VaApiDecoder {
        /// Open a decoder for `codec` at `width` by `height`.
        pub fn open(codec: DecodeCodec, width: u32, height: u32) -> Result<Self, String> {
            if codec != DecodeCodec::H264 {
                return Err(format!(
                    "the driver library path submits H.264 pictures only, not {}",
                    codec.name()
                ));
            }
            if width < 16 || height < 16 || width % 2 != 0 || height % 2 != 0 {
                return Err(format!(
                    "a picture of {width} by {height} is not a whole number of four two zero samples"
                ));
            }
            let library = open_library("libva.so.2")
                .ok_or("the driver library libva.so.2 is not present on this machine")?;
            let display_symbol = open_library("libva-drm.so.2")
                .and_then(|drm| lookup_symbol(drm, "vaGetDisplayDRM"))
                .or_else(|| lookup_symbol(library, "vaGetDisplayDRM"))
                .ok_or("the DRM display library libva-drm.so.2 does not offer vaGetDisplayDRM")?;
            let api = resolve_api(library)?;
            let node = render_node()
                .ok_or("this machine publishes no /dev/dri/renderD128 or renderD129 node")?;
            // SAFETY: the symbol came from a library that was opened.
            let get_display: VaGetDisplay = unsafe { std::mem::transmute(display_symbol) };
            // SAFETY: the node is open for as long as the file is held.
            let display = unsafe { get_display(node.as_raw_fd()) };
            if display.is_null() {
                return Err("the driver library gave no display for this render node".into());
            }
            let (mut major, mut minor) = (0, 0);
            // SAFETY: the display came from the driver library and the version
            // pointers are live for the call.
            let status = unsafe { (api.initialize)(display, &mut major, &mut minor) };
            if status != STATUS_SUCCESS {
                // SAFETY: the display was never started, so there is nothing
                // to end.
                unsafe { (api.terminate)(display) };
                return Err(format!("the driver library did not start its driver (status {status})"));
            }
            match Self::build(api, display, node, codec, width, height) {
                Ok(decoder) => Ok(decoder),
                Err(reason) => {
                    // SAFETY: the display was started above and this call ends
                    // it.
                    unsafe { (api.terminate)(display) };
                    Err(reason)
                }
            }
        }

        /// Build the decoder once the display is open.
        fn build(
            api: VaApi,
            display: P,
            node: std::fs::File,
            codec: DecodeCodec,
            width: u32,
            height: u32,
        ) -> Result<Self, String> {
            let profile = match codec {
                DecodeCodec::H264 => PROFILE_H264_MAIN,
                DecodeCodec::Hevc => PROFILE_HEVC_MAIN,
                DecodeCodec::Av1 => PROFILE_AV1_PROFILE0,
            };
            // What the driver can do with this profile.
            let mut attribs = [
                VaConfigAttrib {
                    kind: CONFIG_ATTRIB_RT_FORMAT,
                    value: 0,
                },
                VaConfigAttrib {
                    kind: CONFIG_ATTRIB_MAX_PICTURE_WIDTH,
                    value: 0,
                },
                VaConfigAttrib {
                    kind: CONFIG_ATTRIB_MAX_PICTURE_HEIGHT,
                    value: 0,
                },
            ];
            // SAFETY: the attribute list is live for the call.
            let status = unsafe {
                (api.get_config_attributes)(
                    display,
                    profile,
                    ENTRY_POINT_VLD,
                    attribs.as_mut_ptr(),
                    attribs.len() as i32,
                )
            };
            if status != STATUS_SUCCESS {
                return Err(format!(
                    "the driver does not decode the {} profile (status {status})",
                    codec.name()
                ));
            }
            if attribs[0].value & RT_FORMAT_YUV420 == 0 {
                return Err("the driver does not decode into eight bit four two zero pictures".into());
            }
            let max_width = attribs[1].value;
            let max_height = attribs[2].value;
            if max_width != 0 && width > max_width {
                return Err(format!(
                    "the driver decodes at most {max_width} pixels wide, this picture is {width} pixels wide"
                ));
            }
            if max_height != 0 && height > max_height {
                return Err(format!(
                    "the driver decodes at most {max_height} pixels high, this picture is {height} pixels high"
                ));
            }
            // The decode configuration.
            let mut config_attribs = [VaConfigAttrib {
                kind: CONFIG_ATTRIB_RT_FORMAT,
                value: RT_FORMAT_YUV420,
            }];
            let mut config_id = INVALID_ID;
            // SAFETY: the attribute list and the config id are live for the
            // call.
            let status = unsafe {
                (api.create_config)(
                    display,
                    profile,
                    ENTRY_POINT_VLD,
                    config_attribs.as_mut_ptr(),
                    config_attribs.len() as i32,
                    &mut config_id,
                )
            };
            if status != STATUS_SUCCESS || config_id == INVALID_ID {
                return Err(format!(
                    "the driver refused a {} decode configuration (status {status})",
                    codec.name()
                ));
            }
            // The surface the picture is decoded into.
            let mut surface_id = INVALID_ID;
            // SAFETY: the surface list is live for the call.
            let status = unsafe {
                (api.create_surfaces)(
                    display,
                    RT_FORMAT_YUV420,
                    width,
                    height,
                    &mut surface_id,
                    1,
                    null_mut(),
                    0,
                )
            };
            if status != STATUS_SUCCESS || surface_id == INVALID_ID {
                return Err(format!(
                    "the driver gave no decoding surface for a {width} by {height} picture (status {status})"
                ));
            }
            // The decode context, bound to that surface.
            let mut context_id = INVALID_ID;
            // SAFETY: the surface list and the context id are live for the
            // call.
            let status = unsafe {
                (api.create_context)(
                    display,
                    config_id,
                    width as i32,
                    height as i32,
                    PROGRESSIVE,
                    &mut surface_id,
                    1,
                    &mut context_id,
                )
            };
            if status != STATUS_SUCCESS || context_id == INVALID_ID {
                return Err(format!("the driver gave no decode context (status {status})"));
            }
            // The image the driver copies the finished picture into.
            let readback = readback_image(&api, display, width, height);
            Ok(Self {
                api,
                display,
                config_id,
                context_id,
                surface_id,
                readback,
                codec,
                width,
                height,
                _node: node,
                sequence: None,
            })
        }

        /// Decode one access unit into a picture.
        fn decode_picture(&mut self, data: &[u8]) -> Result<DecodedFrame, String> {
            if data.is_empty() {
                return Err("the access unit carries no bytes".into());
            }
            let (parameters, coded) = match self.codec {
                DecodeCodec::H264 => self.h264_submission(data)?,
                DecodeCodec::Hevc | DecodeCodec::Av1 => {
                    return Err(format!(
                        "the driver library path submits H.264 pictures only, not {}",
                        self.codec.name()
                    ))
                }
            };
            if parameters.is_empty() {
                return Err("the access unit carries no coded slice".into());
            }
            // The buffer that describes the slices.
            let mut parameter_bytes = Vec::with_capacity(parameters.len() * std::mem::size_of::<VaSliceParameterBufferH264>());
            for parameter in &parameters {
                let bytes = unsafe {
                    // SAFETY: the reference is live for the whole call and
                    // the slice covers exactly the structure it points at.
                    std::slice::from_raw_parts(
                        parameter as *const VaSliceParameterBufferH264 as *const u8,
                        std::mem::size_of::<VaSliceParameterBufferH264>(),
                    )
                };
                parameter_bytes.extend_from_slice(bytes);
            }
            let mut parameter_buffer = INVALID_ID;
            // SAFETY: the parameter bytes are live for the call and the
            // buffer is given the count of parameters it holds.
            let status = unsafe {
                (self.api.create_buffer)(
                    self.display,
                    self.context_id,
                    BUFFER_TYPE_SLICE_PARAMETER,
                    parameter_bytes.len() as u32,
                    parameters.len() as u32,
                    parameter_bytes.as_ptr() as P,
                    &mut parameter_buffer,
                )
            };
            if status != STATUS_SUCCESS || parameter_buffer == INVALID_ID {
                return Err(format!(
                    "the driver took no slice parameter buffer (status {status})"
                ));
            }
            // The buffer that carries the coded bytes.
            let mut data_buffer = INVALID_ID;
            // SAFETY: the buffer is created empty and filled through the
            // mapping below.
            let status = unsafe {
                (self.api.create_buffer)(
                    self.display,
                    self.context_id,
                    BUFFER_TYPE_SLICE_DATA,
                    coded.len() as u32,
                    1,
                    null_mut(),
                    &mut data_buffer,
                )
            };
            if status != STATUS_SUCCESS || data_buffer == INVALID_ID {
                // SAFETY: the parameter buffer was created above.
                unsafe { (self.api.destroy_buffer)(self.display, parameter_buffer) };
                return Err(format!("the driver took no slice data buffer (status {status})"));
            }
            let mut copied = false;
            // SAFETY: the mapped buffer holds the coded bytes.
            unsafe {
                let mut mapped: P = null_mut();
                if (self.api.map_buffer)(self.display, data_buffer, &mut mapped) == STATUS_SUCCESS
                    && !mapped.is_null()
                {
                    std::ptr::copy_nonoverlapping(coded.as_ptr(), mapped as *mut u8, coded.len());
                    copied = true;
                }
                let _ = (self.api.unmap_buffer)(self.display, data_buffer);
            }
            if !copied {
                // SAFETY: both buffers were created above.
                unsafe {
                    (self.api.destroy_buffer)(self.display, data_buffer);
                    (self.api.destroy_buffer)(self.display, parameter_buffer);
                }
                return Err("the driver gave no memory for the coded bytes".into());
            }
            // The picture itself.
            // SAFETY: the context and the surface belong to this decoder.
            let status = unsafe {
                (self.api.begin_picture)(self.display, self.context_id, self.surface_id)
            };
            if status != STATUS_SUCCESS {
                // SAFETY: both buffers were created above.
                unsafe {
                    (self.api.destroy_buffer)(self.display, data_buffer);
                    (self.api.destroy_buffer)(self.display, parameter_buffer);
                }
                return Err(format!("the driver would not begin the picture (status {status})"));
            }
            let mut buffers = [parameter_buffer, data_buffer];
            // SAFETY: both buffers are alive and hold what the driver needs.
            let status = unsafe {
                (self.api.render_picture)(
                    self.display,
                    self.context_id,
                    buffers.as_mut_ptr(),
                    buffers.len() as i32,
                )
            };
            // SAFETY: the picture was begun above and the driver ends it.
            unsafe { (self.api.end_picture)(self.display, self.context_id) };
            // SAFETY: both buffers were created above.
            unsafe {
                (self.api.destroy_buffer)(self.display, data_buffer);
                (self.api.destroy_buffer)(self.display, parameter_buffer);
            }
            if status != STATUS_SUCCESS {
                return Err(format!("the driver would not decode the picture (status {status})"));
            }
            // SAFETY: the surface belongs to this decoder.
            let status = unsafe { (self.api.sync_surface)(self.display, self.surface_id) };
            if status != STATUS_SUCCESS {
                return Err(format!("the driver did not finish the picture (status {status})"));
            }
            self.read_picture()
        }

        /// The picture the driver decoded into the surface.
        fn read_picture(&self) -> Result<DecodedFrame, String> {
            let mut image = VaImage::default();
            // SAFETY: the surface belongs to this decoder and the image is
            // live for the call.
            let status = unsafe { (self.api.derive_image)(self.display, self.surface_id, &mut image) };
            if status == STATUS_SUCCESS {
                let picture = self.copy_picture(&image);
                // SAFETY: the image was derived above.
                unsafe { (self.api.destroy_image)(self.display, image.image_id) };
                return picture;
            }
            let Some(readback) = self.readback else {
                return Err(format!(
                    "the driver gave no view of the decoded picture (status {status})"
                ));
            };
            // SAFETY: the image belongs to this decoder.
            let status = unsafe {
                (self.api.get_image)(
                    self.display,
                    self.surface_id,
                    0,
                    0,
                    self.width,
                    self.height,
                    readback.image_id,
                )
            };
            if status != STATUS_SUCCESS {
                return Err(format!(
                    "the driver gave no view of the decoded picture (status {status})"
                ));
            }
            self.copy_picture(&readback)
        }

        /// Copy the picture out of a mapped image.
        fn copy_picture(&self, image: &VaImage) -> Result<DecodedFrame, String> {
            let width = self.width as usize;
            let height = self.height as usize;
            let chroma_width = width / 2;
            let chroma_height = height / 2;
            let mut luma = vec![0u8; width * height];
            let mut blue = vec![0u8; chroma_width * chroma_height];
            let mut red = vec![0u8; chroma_width * chroma_height];
            let mut mapped: P = null_mut();
            // SAFETY: the image buffer belongs to the driver and the pointer
            // is live for the call.
            let status = unsafe { (self.api.map_buffer)(self.display, image.buf, &mut mapped) };
            if status != STATUS_SUCCESS || mapped.is_null() {
                return Err("the driver gave no memory for the decoded picture".into());
            }
            // SAFETY: the mapped buffer holds the picture the image describes,
            // and the copies stay inside the buffers they came from.
            unsafe {
                let data = mapped as *const u8;
                let luma_pitch = (image.pitches[0] as usize).max(width);
                for row in 0..height {
                    std::ptr::copy_nonoverlapping(
                        data.add(image.offsets[0] as usize + row * luma_pitch),
                        luma.as_mut_ptr().add(row * width),
                        width,
                    );
                }
                if image.format.fourcc == FOURCC_NV12 {
                    let chroma_pitch = (image.pitches[1] as usize).max(width);
                    for row in 0..chroma_height {
                        let source = data.add(image.offsets[1] as usize + row * chroma_pitch);
                        for column in 0..chroma_width {
                            *blue.as_mut_ptr().add(row * chroma_width + column) =
                                *source.add(column * 2);
                            *red.as_mut_ptr().add(row * chroma_width + column) =
                                *source.add(column * 2 + 1);
                        }
                    }
                } else {
                    let blue_pitch = (image.pitches[1] as usize).max(chroma_width);
                    let red_pitch = (image.pitches[2] as usize).max(chroma_width);
                    for row in 0..chroma_height {
                        std::ptr::copy_nonoverlapping(
                            data.add(image.offsets[1] as usize + row * blue_pitch),
                            blue.as_mut_ptr().add(row * chroma_width),
                            chroma_width,
                        );
                        std::ptr::copy_nonoverlapping(
                            data.add(image.offsets[2] as usize + row * red_pitch),
                            red.as_mut_ptr().add(row * chroma_width),
                            chroma_width,
                        );
                    }
                }
                let _ = (self.api.unmap_buffer)(self.display, image.buf);
            }
            Ok(DecodedFrame {
                width: self.width,
                height: self.height,
                y: luma,
                u: blue,
                v: red,
            })
        }

        /// The slices one H.264 access unit is submitted with.
        fn h264_submission(
            &mut self,
            data: &[u8],
        ) -> Result<(Vec<VaSliceParameterBufferH264>, Vec<u8>), String> {
            let coded = to_annex_b(data)?;
            let nalus = split_nalus(&coded);
            for (offset, length) in &nalus {
                let kind = coded[*offset] & 0x1f;
                match kind {
                    7 => {
                        let sps = parse_h264_sps(&coded[offset + 1..offset + length])?;
                        self.sequence.get_or_insert(H264Sequence::default()).sps = Some(sps);
                    }
                    8 => {
                        let pps = parse_h264_pps(&coded[offset + 1..offset + length])?;
                        self.sequence.get_or_insert(H264Sequence::default()).pps = Some(pps);
                    }
                    _ => {}
                }
            }
            let sequence = self.sequence.clone().unwrap_or_default();
            let sps = sequence
                .sps
                .ok_or("the access unit carries no sequence parameter set and none was seen before")?;
            let pps = sequence
                .pps
                .ok_or("the access unit carries no picture parameter set and none was seen before")?;
            let mut parameters = Vec::new();
            for (offset, length) in &nalus {
                let kind = coded[*offset] & 0x1f;
                if kind != 5 {
                    continue;
                }
                let slice = parse_h264_slice(&coded[offset + 1..offset + length], &sps, &pps)?;
                let mut parameter = VaSliceParameterBufferH264::default();
                parameter.slice_data_size = *length as u32;
                parameter.slice_data_offset = *offset as u32;
                parameter.slice_data_flag = SLICE_DATA_FLAG_ALL;
                parameter.slice_data_bit_offset = slice.header_bits as u16;
                parameter.first_mb_in_slice = slice.first_mb_in_slice as u16;
                parameter.slice_type = slice.slice_type as u8;
                parameter.cabac_init_idc = 0;
                parameter.slice_qp_delta = slice.slice_qp_delta as i8;
                parameter.disable_deblocking_filter_idc = slice.disable_deblocking_filter_idc as u8;
                parameter.slice_alpha_c0_offset_div2 = slice.slice_alpha_c0_offset_div2 as i8;
                parameter.slice_beta_offset_div2 = slice.slice_beta_offset_div2 as i8;
                parameters.push(parameter);
            }
            Ok((parameters, coded))
        }
    }

    impl HardwareDecoder for VaApiDecoder {
        fn codec(&self) -> DecodeCodec {
            self.codec
        }

        fn backend(&self) -> DecodeBackendKind {
            DecodeBackendKind::VaApi
        }

        fn dimensions(&self) -> (u32, u32) {
            (self.width, self.height)
        }

        fn decode(&mut self, data: &[u8], keyframe: bool) -> Result<DecodedFrame, String> {
            let _ = keyframe;
            self.decode_picture(data)
        }
    }

    impl Drop for VaApiDecoder {
        fn drop(&mut self) {
            // SAFETY: the context, the surface, the image and the display are
            // this decoder's own and are released in the order the driver
            // expects.
            unsafe {
                if self.context_id != INVALID_ID {
                    (self.api.destroy_context)(self.display, self.context_id);
                }
                if self.surface_id != INVALID_ID {
                    (self.api.destroy_surfaces)(self.display, &mut self.surface_id, 1);
                }
                if let Some(image) = self.readback {
                    (self.api.destroy_image)(self.display, image.image_id);
                }
                if self.config_id != INVALID_ID {
                    (self.api.destroy_config)(self.display, self.config_id);
                }
                (self.api.terminate)(self.display);
            }
        }
    }

    /// The image the driver copies a finished picture into.
    fn readback_image(api: &VaApi, display: P, width: u32, height: u32) -> Option<VaImage> {
        let mut count = 0i32;
        // SAFETY: the count pointer is live for the call.
        if unsafe { (api.query_image_formats)(display, null_mut(), &mut count) } != STATUS_SUCCESS
            || count <= 0
        {
            return None;
        }
        let mut formats = vec![VaImageFormat::default(); count as usize];
        // SAFETY: the list holds exactly the count the driver asked for.
        if unsafe { (api.query_image_formats)(display, formats.as_mut_ptr(), &mut count) }
            != STATUS_SUCCESS
        {
            return None;
        }
        let mut chosen = None;
        for wanted in [FOURCC_YV12, FOURCC_NV12, FOURCC_I420] {
            if let Some(format) = formats.iter().find(|format| format.fourcc == wanted) {
                chosen = Some(*format);
                break;
            }
        }
        let mut format = chosen?;
        let mut image = VaImage::default();
        // SAFETY: the format and the image are live for the call.
        if unsafe { (api.create_image)(display, &mut format, width as i32, height as i32, &mut image) }
            != STATUS_SUCCESS
        {
            return None;
        }
        Some(image)
    }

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
            let length = u32::from_be_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]) as usize;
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

    /// The parameter sets one stream carries.
    #[derive(Clone, Default)]
    struct H264Sequence {
        sps: Option<H264Sps>,
        pps: Option<H264Pps>,
    }

    /// The fields of an H.264 sequence parameter set this backend reads.
    #[derive(Clone)]
    struct H264Sps {
        separate_colour_plane_flag: bool,
        frame_mbs_only_flag: bool,
        log2_max_frame_num: u32,
        pic_order_cnt_type: u32,
        log2_max_pic_order_cnt_lsb: u32,
        delta_pic_order_always_zero_flag: bool,
    }

    /// The fields of an H.264 picture parameter set this backend reads.
    #[derive(Clone)]
    struct H264Pps {
        bottom_field_pic_order_in_frame_present_flag: bool,
        redundant_pic_cnt_present_flag: bool,
        entropy_coding_mode_flag: bool,
        deblocking_filter_control_present_flag: bool,
    }

    /// The fields of an H.264 slice header this backend reads.
    struct H264Slice {
        first_mb_in_slice: u32,
        slice_type: u32,
        slice_qp_delta: i32,
        disable_deblocking_filter_idc: u32,
        slice_alpha_c0_offset_div2: i32,
        slice_beta_offset_div2: i8,
        header_bits: usize,
    }

    /// Read an H.264 sequence parameter set.
    fn parse_h264_sps(payload: &[u8]) -> Result<H264Sps, String> {
        let rbsp = remove_emulation_prevention(payload);
        let mut reader = BitReader::new(&rbsp);
        let profile = reader.read_bits(8)?;
        reader.read_bits(8)?;
        reader.read_bits(8)?;
        reader.read_ue()?;
        let mut separate_colour_plane_flag = false;
        match profile {
            100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135 => {
                let chroma_format_idc = reader.read_ue()?;
                if chroma_format_idc == 3 {
                    separate_colour_plane_flag = reader.read_bit()? != 0;
                }
                reader.read_ue()?;
                reader.read_ue()?;
                reader.read_bit()?;
                if reader.read_bit()? != 0 {
                    let lists = if chroma_format_idc != 3 { 8 } else { 12 };
                    skip_scaling_matrices(&mut reader, lists)?;
                }
            }
            _ => {}
        }
        let log2_max_frame_num = reader.read_ue()? + 4;
        let pic_order_cnt_type = reader.read_ue()?;
        let mut log2_max_pic_order_cnt_lsb = 0u32;
        let mut delta_pic_order_always_zero_flag = false;
        match pic_order_cnt_type {
            0 => {
                log2_max_pic_order_cnt_lsb = reader.read_ue()? + 4;
            }
            1 => {
                delta_pic_order_always_zero_flag = reader.read_bit()? != 0;
                reader.read_se()?;
                reader.read_se()?;
                let cycle = reader.read_ue()?;
                for _ in 0..cycle {
                    reader.read_se()?;
                }
            }
            _ => {}
        }
        reader.read_ue()?;
        reader.read_bit()?;
        reader.read_ue()?;
        reader.read_ue()?;
        let frame_mbs_only_flag = reader.read_bit()? != 0;
        Ok(H264Sps {
            separate_colour_plane_flag,
            frame_mbs_only_flag,
            log2_max_frame_num,
            pic_order_cnt_type,
            log2_max_pic_order_cnt_lsb,
            delta_pic_order_always_zero_flag,
        })
    }

    /// Read an H.264 picture parameter set.
    fn parse_h264_pps(payload: &[u8]) -> Result<H264Pps, String> {
        let rbsp = remove_emulation_prevention(payload);
        let mut reader = BitReader::new(&rbsp);
        reader.read_ue()?;
        reader.read_ue()?;
        let entropy_coding_mode_flag = reader.read_bit()? != 0;
        let bottom_field_pic_order_in_frame_present_flag = reader.read_bit()? != 0;
        if reader.read_ue()? > 0 {
            return Err("the picture uses slice groups, which this backend does not submit".into());
        }
        reader.read_ue()?;
        reader.read_ue()?;
        reader.read_bit()?;
        reader.read_bits(2)?;
        reader.read_se()?;
        reader.read_se()?;
        reader.read_se()?;
        let deblocking_filter_control_present_flag = reader.read_bit()? != 0;
        reader.read_bit()?;
        let redundant_pic_cnt_present_flag = reader.read_bit()? != 0;
        Ok(H264Pps {
            bottom_field_pic_order_in_frame_present_flag,
            redundant_pic_cnt_present_flag,
            entropy_coding_mode_flag,
            deblocking_filter_control_present_flag,
        })
    }

    /// Read an H.264 slice header of an intra picture.
    fn parse_h264_slice(
        payload: &[u8],
        sps: &H264Sps,
        pps: &H264Pps,
    ) -> Result<H264Slice, String> {
        let rbsp = remove_emulation_prevention(payload);
        let mut reader = BitReader::new(&rbsp);
        let first_mb_in_slice = reader.read_ue()?;
        let slice_type = reader.read_ue()?;
        if !matches!(slice_type, 2 | 4 | 7) {
            return Err(
                "this backend submits intra pictures only; the access unit carries an inter coded slice"
                    .into(),
            );
        }
        reader.read_ue()?;
        if sps.separate_colour_plane_flag {
            reader.read_bits(2)?;
        }
        reader.read_bits(sps.log2_max_frame_num as usize)?;
        let mut field_pic_flag = false;
        if !sps.frame_mbs_only_flag {
            field_pic_flag = reader.read_bit()? != 0;
            if field_pic_flag {
                reader.read_bit()?;
            }
        }
        reader.read_ue()?;
        match sps.pic_order_cnt_type {
            0 => {
                reader.read_bits(sps.log2_max_pic_order_cnt_lsb as usize)?;
                if pps.bottom_field_pic_order_in_frame_present_flag && !field_pic_flag {
                    reader.read_se()?;
                }
            }
            1 => {
                if !sps.delta_pic_order_always_zero_flag {
                    reader.read_se()?;
                    if pps.bottom_field_pic_order_in_frame_present_flag && !field_pic_flag {
                        reader.read_se()?;
                    }
                }
            }
            _ => {}
        }
        if pps.redundant_pic_cnt_present_flag {
            reader.read_ue()?;
        }
        // The picture's own marking, an intra picture uses no references.
        reader.read_bit()?;
        reader.read_bit()?;
        if pps.entropy_coding_mode_flag && !matches!(slice_type, 2 | 4) {
            reader.read_ue()?;
        }
        let slice_qp_delta = reader.read_se()?;
        let mut disable_deblocking_filter_idc = 0u32;
        let mut slice_alpha_c0_offset_div2 = 0i32;
        let mut slice_beta_offset_div2 = 0i8;
        if pps.deblocking_filter_control_present_flag {
            disable_deblocking_filter_idc = reader.read_ue()?;
            if disable_deblocking_filter_idc != 1 {
                slice_alpha_c0_offset_div2 = reader.read_se()?;
                slice_beta_offset_div2 = reader.read_se()? as i8;
            }
        }
        Ok(H264Slice {
            first_mb_in_slice,
            slice_type,
            slice_qp_delta,
            disable_deblocking_filter_idc,
            slice_alpha_c0_offset_div2,
            slice_beta_offset_div2,
            header_bits: reader.position() + 8,
        })
    }

    /// Skip the scaling lists a high profile sequence parameter set carries.
    fn skip_scaling_matrices(reader: &mut BitReader<'_>, count: usize) -> Result<(), String> {
        for index in 0..count {
            if reader.read_bit()? != 0 {
                let size = if index < 6 { 16 } else { 64 };
                skip_scaling_list(reader, size)?;
            }
        }
        Ok(())
    }

    /// Skip one scaling list.
    fn skip_scaling_list(reader: &mut BitReader<'_>, size: usize) -> Result<(), String> {
        let mut last_scale = 8i32;
        let mut next_scale = 8i32;
        for _ in 0..size {
            if next_scale != 0 {
                let delta = reader.read_se()?;
                next_scale = (last_scale + delta + 256) & 255;
            }
            if next_scale != 0 {
                last_scale = next_scale;
            }
        }
        Ok(())
    }
}

#[cfg(not(target_os = "linux"))]
mod imp {
    use super::{DecodeBackendInfo, DecodeBackendKind, DecodeCodec, DecodedFrame, HardwareDecoder};

    /// What this machine offers: the driver library path is a Linux path.
    pub fn vaapi_backend_info() -> DecodeBackendInfo {
        DecodeBackendInfo {
            kind: DecodeBackendKind::VaApi,
            available: false,
            engine: String::new(),
            codecs: Vec::new(),
            detail: "the driver library path is a Linux path and this machine is not Linux".into(),
        }
    }

    /// A decoder that this machine cannot open.
    pub struct VaApiDecoder {
        codec: DecodeCodec,
        width: u32,
        height: u32,
    }

    impl VaApiDecoder {
        /// Open a decoder for `codec` at `width` by `height`.
        pub fn open(codec: DecodeCodec, width: u32, height: u32) -> Result<Self, String> {
            Err(format!(
                "the driver library path is a Linux path and this machine is not Linux, so no {} decoder of {width} by {height} pixels was opened",
                codec.name()
            ))
        }
    }

    impl HardwareDecoder for VaApiDecoder {
        fn codec(&self) -> DecodeCodec {
            self.codec
        }

        fn backend(&self) -> DecodeBackendKind {
            DecodeBackendKind::VaApi
        }

        fn dimensions(&self) -> (u32, u32) {
            (self.width, self.height)
        }

        fn decode(&mut self, data: &[u8], keyframe: bool) -> Result<DecodedFrame, String> {
            let _ = (data, keyframe);
            Err("the driver library path is a Linux path and this machine is not Linux".into())
        }
    }
}

#[cfg(target_os = "linux")]
pub use imp::{vaapi_backend_info, VaApiDecoder};

#[cfg(not(target_os = "linux"))]
pub use imp::{vaapi_backend_info, VaApiDecoder};
