//! Hardware video decoding through the Windows graphics interface.
//!
//! The Windows graphics interface can decode a compressed video stream in the
//! graphics driver's own media engine. The interface is opened at run time
//! through the operating system's dynamic loader, so a machine that does not
//! have it still runs: the backend reports why it is not there and the caller
//! falls back to the software decoder for the affected stream only.
//!
//! What the machine offers is measured, never assumed. The graphics device is
//! asked which decoder profiles it publishes, which of them write the eight
//! bit four two zero picture the caller expects, and which decoder
//! configuration the driver supports for that picture size. A decoder that
//! cannot be opened for a codec or a size says so instead of pretending.
//!
//! The decoded picture is read back from the graphics device and de-interleaved
//! into the luma plane and the two chroma planes the caller expects, with the
//! row pitch of the mapped surface honoured.

use super::{DecodeBackendInfo, DecodeBackendKind, DecodeCodec, DecodedFrame, HardwareDecoder};

/// The decoder profile the baseline and the high profile of the first codec
/// use.
#[cfg(windows)]
const PROFILE_H264: Guid = guid(0x1b81be68_a0c7_11d3_b984_00c04f2e73c5);
/// The decoder profile the first codec uses when the driver publishes the
/// fine grained one instead of the plain one.
#[cfg(windows)]
const PROFILE_H264_FINE_GRAINED: Guid = guid(0x1b81be69_a0c7_11d3_b984_00c04f2e73c5);
/// The decoder profile the main profile of the second codec uses.
#[cfg(windows)]
const PROFILE_HEVC: Guid = guid(0x5b11d51b_2f4c_4452_bcc3_09f2a1160cc0);
/// The decoder profile the main profile of the third codec uses.
#[cfg(windows)]
const PROFILE_AV1: Guid = guid(0xb8be4ccb_cf53_46ba_8d59_d6b8a6da5d2a);

/// The decode interface this machine offers, measured.
///
/// The interface is asked for every time. A machine that has it reports the
/// codecs its driver can decode into the eight bit four two zero picture the
/// caller expects; a machine that does not reports why.
pub fn d3d11_backend_info() -> DecodeBackendInfo {
    #[cfg(windows)]
    {
        match measure() {
            Ok(info) => info,
            Err(reason) => unavailable(&reason),
        }
    }
    #[cfg(not(windows))]
    {
        unavailable("the Windows graphics interface is only present on Windows")
    }
}

/// A decoder that turns access units into pictures through the Windows
/// graphics interface.
pub struct D3d11Decoder {
    /// The codec this decoder decodes.
    codec: DecodeCodec,
    /// The picture width this decoder was opened for.
    width: u32,
    /// The picture height this decoder was opened for.
    height: u32,
    /// The graphics device the decoder belongs to. It is held so the device
    /// outlives the surfaces it owns.
    #[cfg(windows)]
    _device: Com,
    /// The immediate context the surfaces are copied and mapped through.
    #[cfg(windows)]
    context: Com,
    /// The video interface the decoder was opened through. It is held so the
    /// interface outlives the decoder it created.
    #[cfg(windows)]
    _video_device: Com,
    /// The video context that runs the decode.
    #[cfg(windows)]
    video_context: Com,
    /// The decoder the graphics driver created.
    #[cfg(windows)]
    decoder: Com,
    /// The surface the decoder writes the picture into.
    #[cfg(windows)]
    output_texture: Com,
    /// The view of that surface the decoder writes through.
    #[cfg(windows)]
    output_view: Com,
    /// The surface the decoded picture is read back through.
    #[cfg(windows)]
    staging: Com,
}

impl D3d11Decoder {
    /// Open a decoder for `codec` that decodes pictures `width` by `height`
    /// pixels.
    ///
    /// The decoder is opened only when the machine's own graphics driver can
    /// do it: a codec the driver does not publish, a picture size the driver
    /// will not decode into the eight bit four two zero picture, or a decoder
    /// the driver refuses to create is reported as an error instead of a
    /// decoder that never decodes.
    pub fn open(codec: DecodeCodec, width: u32, height: u32) -> Result<Self, String> {
        #[cfg(windows)]
        {
            return open_windows(codec, width, height);
        }
        #[cfg(not(windows))]
        {
            Err(format!(
                "the Windows graphics interface is only present on Windows, so {} at {} by {} cannot be decoded here",
                codec.name(),
                width,
                height
            ))
        }
    }
}

impl HardwareDecoder for D3d11Decoder {
    fn codec(&self) -> DecodeCodec {
        self.codec
    }

    fn backend(&self) -> DecodeBackendKind {
        DecodeBackendKind::D3D11VideoAcceleration
    }

    fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Decode one access unit into a picture.
    ///
    /// The access unit is handed to the graphics driver as it is: the driver
    /// reads the coded picture out of it. The driver owns the bitstream
    /// buffer, so the access unit is copied into the buffer the driver hands
    /// out, and an access unit that does not fit in it is refused rather than
    /// truncated.
    fn decode(&mut self, data: &[u8], _keyframe: bool) -> Result<DecodedFrame, String> {
        #[cfg(windows)]
        {
            return decode_windows(self, data);
        }
        #[cfg(not(windows))]
        {
            Err(format!(
                "the Windows graphics interface is only present on Windows, so {} bytes cannot be decoded here",
                data.len()
            ))
        }
    }
}

/// The record of an interface this machine does not offer.
fn unavailable(reason: &str) -> DecodeBackendInfo {
    DecodeBackendInfo {
        kind: DecodeBackendKind::D3D11VideoAcceleration,
        available: false,
        engine: String::new(),
        codecs: Vec::new(),
        detail: reason.to_string(),
    }
}

/// A pointer to a graphics interface.
#[cfg(windows)]
type P = *mut std::ffi::c_void;

/// The result of an operation that can fail with a reason.
#[cfg(windows)]
type R<T> = Result<T, String>;

/// A globally unique identifier, laid out as the Windows interfaces expect it.
#[cfg(windows)]
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
struct Guid {
    data1: u32,
    data2: u16,
    data3: u16,
    data4: [u8; 8],
}

/// Build an identifier from its written form.
#[cfg(windows)]
const fn guid(value: u128) -> Guid {
    Guid {
        data1: (value >> 96) as u32,
        data2: (value >> 80) as u16,
        data3: (value >> 64) as u16,
        data4: (value as u64).to_be_bytes(),
    }
}

/// The identifier of the video interface of the graphics device.
#[cfg(windows)]
const IID_VIDEO_DEVICE: Guid = guid(0x10ec4d5b_975a_4689_b9e4_d0aac30fe333);
/// The identifier of the video interface of the graphics context.
#[cfg(windows)]
const IID_VIDEO_CONTEXT: Guid = guid(0x61f21c45_3c0e_4a74_9cea_67100d9ad5e4);
/// The identifier of the multithread protection interface.
#[cfg(windows)]
const IID_MULTITHREAD: Guid = guid(0x9b7e4e00_342c_4106_a19f_4f2704f689f0);

/// The picture format the decoder writes and the host reads back.
#[cfg(windows)]
const FORMAT_NV12: u32 = 103;

/// The device creation flag that asks the driver for video support.
#[cfg(windows)]
const CREATE_DEVICE_VIDEO_SUPPORT: u32 = 0x800;
/// The binding flag a surface the decoder writes to carries.
#[cfg(windows)]
const BIND_DECODER: u32 = 0x200;
/// The binding flag that leaves a surface usable as a shader input.
#[cfg(windows)]
const BIND_SHADER_RESOURCE: u32 = 0x8;
/// The usage a surface the decoder writes to carries.
#[cfg(windows)]
const USAGE_DEFAULT: u32 = 0;
/// The usage a surface the host reads back carries.
#[cfg(windows)]
const USAGE_STAGING: u32 = 3;
/// The host access flag a surface the host reads back carries.
#[cfg(windows)]
const CPU_ACCESS_READ: u32 = 0x20000;
/// The map type that reads a surface back.
#[cfg(windows)]
const MAP_READ: u32 = 1;

/// The decoder buffer that carries the coded picture.
#[cfg(windows)]
const BUFFER_BITSTREAM: u32 = 6;

/// The error the driver reports while the decoder is busy.
#[cfg(windows)]
const BUSY: i32 = 0x8000_00E7u32 as i32;
/// The error the driver reports while the graphics pipeline is still drawing.
#[cfg(windows)]
const WAS_STILL_DRAWING: i32 = 0x8000_007Eu32 as i32;

/// How many times a frame is retried while the driver reports it is busy.
#[cfg(windows)]
const BUSY_ATTEMPTS: u32 = 256;

/// The description of a two dimensional surface.
#[cfg(windows)]
#[repr(C)]
#[derive(Clone, Copy)]
struct Texture2DDesc {
    width: u32,
    height: u32,
    mip_levels: u32,
    array_size: u32,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    usage: u32,
    bind_flags: u32,
    cpu_access_flags: u32,
    misc_flags: u32,
}

/// The description of the picture a decoder writes.
#[cfg(windows)]
#[repr(C)]
struct VideoDecoderDesc {
    profile: Guid,
    sample_width: u32,
    sample_height: u32,
    output_format: u32,
}

/// The configuration of a decoder, as the driver publishes it.
#[cfg(windows)]
#[repr(C)]
#[derive(Clone, Copy)]
struct VideoDecoderConfig {
    bitstream_encryption: Guid,
    mb_control_encryption: Guid,
    residual_encryption: Guid,
    bitstream_raw: u32,
    mb_control_raster_order: u32,
    residual_host: u32,
    spatial_residual_eight_bit: u32,
    residual_eight_bit_subtraction: u32,
    spatial_host_eight_or_nine_clipping: u32,
    spatial_residual_interleaved: u32,
    intra_residual_unsigned: u32,
    residual_accelerator: u32,
    host_inverse_scan: u32,
    specific_idct: u32,
    four_grouped_coefficients: u32,
    min_render_target_buffer_count: u16,
    decoder_specific: u16,
}

/// The description of one buffer a decoder is given.
#[cfg(windows)]
#[repr(C)]
struct VideoDecoderBufferDesc {
    buffer_type: u32,
    buffer_index: u32,
    data_offset: u32,
    data_size: u32,
    first_mb_address: u32,
    num_mbs_in_buffer: u32,
    width: u32,
    height: u32,
    stride: u32,
    reserved_bits: u32,
    iv: P,
    iv_size: u32,
    partial_encryption: i32,
    encrypted_block_info: EncryptedBlockInfo,
}

/// The description of the encrypted part of one buffer.
#[cfg(windows)]
#[repr(C)]
#[derive(Clone, Copy)]
struct EncryptedBlockInfo {
    num_encrypted_bytes_at_beginning: u32,
    num_bytes_in_skip_pattern: u32,
    num_bytes_in_encrypt_pattern: u32,
}

/// The description of the view the decoder writes through.
#[cfg(windows)]
#[repr(C)]
struct VideoDecoderOutputViewDesc {
    profile: Guid,
    view_dimension: i32,
    array_slice: u32,
}

/// A surface the host has mapped for reading.
#[cfg(windows)]
#[repr(C)]
struct MappedSubresource {
    data: P,
    row_pitch: u32,
    depth_pitch: u32,
}

/// One owned reference to a graphics interface.
#[cfg(windows)]
struct Com(P);

#[cfg(windows)]
impl Drop for Com {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: this holds one owned reference to a live interface.
            unsafe { release(self.0) };
        }
    }
}

/// Release one reference to a graphics interface.
///
/// # Safety
///
/// `ptr` must be a live interface the caller owns one reference to; that
/// reference is given to the interface.
#[cfg(windows)]
unsafe fn release(ptr: P) {
    // SAFETY: the caller transfers one live reference. Slot 2 is
    // IUnknown::Release and the pointer is never used after the call.
    unsafe {
        let table = *ptr.cast::<*const P>();
        let release: unsafe extern "system" fn(P) -> u32 = std::mem::transmute(*table.add(2));
        release(ptr);
    }
}

/// Ask a live interface for another interface.
///
/// # Safety
///
/// `ptr` must be a live interface. The returned interface, when there is one,
/// carries the reference the interface itself holds.
#[cfg(windows)]
unsafe fn com_qi(ptr: P, iid: &Guid) -> Option<Com> {
    if ptr.is_null() {
        return None;
    }
    let mut out = std::ptr::null_mut();
    // SAFETY: slot 0 is IUnknown::QueryInterface on a live interface.
    let hr = unsafe {
        let table = *ptr.cast::<*const P>();
        let query: unsafe extern "system" fn(P, *const Guid, *mut P) -> i32 =
            std::mem::transmute(*table);
        query(ptr, iid, &mut out)
    };
    if hr >= 0 && !out.is_null() {
        Some(Com(out))
    } else {
        None
    }
}

/// The graphics device, its immediate context and its video interface.
#[cfg(windows)]
struct Graphics {
    /// The graphics device the surfaces belong to.
    device: Com,
    /// The immediate context the surfaces are copied and mapped through.
    context: Com,
    /// The video interface of the device.
    video_device: Com,
    /// The video context of the immediate context.
    video_context: Com,
}

/// Open the graphics device, its immediate context and its video interface.
///
/// The graphics library is opened through the operating system's own dynamic
/// loader, so a machine without it is measured as a machine without the
/// interface rather than a machine that fails to start.
#[cfg(windows)]
fn open_graphics() -> R<Graphics> {
    let library = super::open_library("d3d11.dll")
        .ok_or("the Windows graphics library is not present on this machine")?;
    let entry = super::lookup_symbol(library, "D3D11CreateDevice")
        .ok_or("the Windows graphics library does not publish the device entry point")?;
    // The driver tries the newest feature level first and falls back to the
    // older ones, which is what the entry point asks for.
    let levels = [0xb000u32, 0xa100, 0xa000];
    let mut device = std::ptr::null_mut();
    let mut context = std::ptr::null_mut();
    let mut level = 0u32;
    // SAFETY: the entry point was resolved from the graphics library and has
    // the signature the header declares for it, the out pointers are valid
    // and the level array holds exactly the number of levels passed with it.
    let hr = unsafe {
        let create: unsafe extern "system" fn(
            P,
            u32,
            isize,
            u32,
            *const u32,
            u32,
            u32,
            *mut P,
            *mut u32,
            *mut P,
        ) -> i32 = std::mem::transmute(entry);
        create(
            std::ptr::null_mut(),
            1, // D3D_DRIVER_TYPE_HARDWARE
            0, // no software rasterizer
            CREATE_DEVICE_VIDEO_SUPPORT,
            levels.as_ptr(),
            levels.len() as u32,
            7, // D3D11_SDK_VERSION
            &mut device,
            &mut level,
            &mut context,
        )
    };
    if hr < 0 || device.is_null() {
        return Err(format!(
            "the graphics device could not be created (Windows {hr:08X})"
        ));
    }
    let device = Com(device);
    if context.is_null() {
        // SAFETY: the device is live and the out pointer is valid.
        unsafe {
            let table = *device.0.cast::<*const P>();
            // slot 40: ID3D11Device::GetImmediateContext
            let get_context: unsafe extern "system" fn(P, *mut P) =
                std::mem::transmute(*table.add(40));
            get_context(device.0, &mut context);
        }
    }
    if context.is_null() {
        return Err("the graphics device gave no immediate context".to_string());
    }
    let context = Com(context);

    // The video interface is the one that owns the decoder.
    // SAFETY: the device is live.
    let video_device = unsafe { com_qi(device.0, &IID_VIDEO_DEVICE) }
        .ok_or("the graphics device does not expose its video interface")?;
    // SAFETY: the context is live.
    let video_context = unsafe { com_qi(context.0, &IID_VIDEO_CONTEXT) }
        .ok_or("the graphics context does not expose its video interface")?;

    // Multithread protection keeps the driver's decoder buffer calls from
    // deadlocking against another thread that uses the same device.
    // SAFETY: the device is live and the interface is asked for by its own
    // identifier.
    if let Some(protection) = unsafe { com_qi(device.0, &IID_MULTITHREAD) } {
        // SAFETY: slot 5 on the multithread interface is
        // SetMultithreadProtected.
        unsafe {
            let table = *protection.0.cast::<*const P>();
            let set_protection: unsafe extern "system" fn(P, i32) -> i32 =
                std::mem::transmute(*table.add(5));
            set_protection(protection.0, 1);
        }
    }

    Ok(Graphics {
        device,
        context,
        video_device,
        video_context,
    })
}

/// The decoder profiles the graphics device publishes for the eight bit four
/// two zero picture.
#[cfg(windows)]
fn offered_profiles(video_device: P) -> R<Vec<(Guid, DecodeCodec)>> {
    // SAFETY: the video device is live, so its table can be read. Slots 11,
    // 12 and 13 of ID3D11VideoDevice hold the profile count, the profile and
    // the format check with the signatures the header declares.
    let (total, profile, check_format) = unsafe {
        let table = *video_device.cast::<*const P>();
        let profile_count: unsafe extern "system" fn(P) -> u32 =
            std::mem::transmute(*table.add(11));
        let profile: unsafe extern "system" fn(P, u32, *mut Guid) -> i32 =
            std::mem::transmute(*table.add(12));
        let check_format: unsafe extern "system" fn(P, *const Guid, u32, *mut i32) -> i32 =
            std::mem::transmute(*table.add(13));
        (profile_count(video_device), profile, check_format)
    };
    let mut offered = Vec::new();
    for index in 0..total {
        let mut id = Guid {
            data1: 0,
            data2: 0,
            data3: 0,
            data4: [0; 8],
        };
        // SAFETY: the video device is live and the out pointer is valid.
        if unsafe { profile(video_device, index, &mut id) } < 0 {
            continue;
        }
        let codec = if id == PROFILE_H264 || id == PROFILE_H264_FINE_GRAINED {
            DecodeCodec::H264
        } else if id == PROFILE_HEVC {
            DecodeCodec::Hevc
        } else if id == PROFILE_AV1 {
            DecodeCodec::Av1
        } else {
            continue;
        };
        let mut supported = 0i32;
        // SAFETY: the video device is live and the out pointer is valid.
        if unsafe { check_format(video_device, &id, FORMAT_NV12, &mut supported) } < 0 {
            continue;
        }
        if supported == 0 {
            continue;
        }
        offered.push((id, codec));
    }
    Ok(offered)
}

/// The decoder profile the codec is decoded with.
#[cfg(windows)]
fn choose_profile(offered: &[(Guid, DecodeCodec)], codec: DecodeCodec) -> Option<Guid> {
    let matching: Vec<Guid> = offered
        .iter()
        .filter(|(_, offered_codec)| *offered_codec == codec)
        .map(|(id, _)| *id)
        .collect();
    match codec {
        // The plain profile is the one every driver publishes; the fine
        // grained one is only used when the plain one is missing.
        DecodeCodec::H264 => matching
            .iter()
            .find(|id| **id == PROFILE_H264)
            .copied()
            .or_else(|| matching.first().copied()),
        _ => matching.first().copied(),
    }
}

/// The decoder configuration the driver supports for the picture.
#[cfg(windows)]
fn choose_config(
    video_device: P,
    desc: &VideoDecoderDesc,
    codec: DecodeCodec,
) -> R<VideoDecoderConfig> {
    // SAFETY: the video device is live, so its table can be read. Slots 14
    // and 15 of ID3D11VideoDevice hold the configuration count and the
    // configuration with the signatures the header declares.
    let (config_count, config) = unsafe {
        let table = *video_device.cast::<*const P>();
        let config_count: unsafe extern "system" fn(P, *const VideoDecoderDesc, *mut u32) -> i32 =
            std::mem::transmute(*table.add(14));
        let config: unsafe extern "system" fn(
            P,
            *const VideoDecoderDesc,
            u32,
            *mut VideoDecoderConfig,
        ) -> i32 = std::mem::transmute(*table.add(15));
        (config_count, config)
    };

    let mut total = 0u32;
    // SAFETY: the video device is live and the out pointer is valid.
    if unsafe { config_count(video_device, desc, &mut total) } < 0 {
        return Err("the graphics device would not report its decoder configurations".to_string());
    }
    if total == 0 {
        return Err("the graphics device offers no decoder configuration for this picture".to_string());
    }
    let mut fallback: Option<VideoDecoderConfig> = None;
    for index in 0..total {
        let mut candidate = VideoDecoderConfig {
            bitstream_encryption: Guid {
                data1: 0,
                data2: 0,
                data3: 0,
                data4: [0; 8],
            },
            mb_control_encryption: Guid {
                data1: 0,
                data2: 0,
                data3: 0,
                data4: [0; 8],
            },
            residual_encryption: Guid {
                data1: 0,
                data2: 0,
                data3: 0,
                data4: [0; 8],
            },
            bitstream_raw: 0,
            mb_control_raster_order: 0,
            residual_host: 0,
            spatial_residual_eight_bit: 0,
            residual_eight_bit_subtraction: 0,
            spatial_host_eight_or_nine_clipping: 0,
            spatial_residual_interleaved: 0,
            intra_residual_unsigned: 0,
            residual_accelerator: 0,
            host_inverse_scan: 0,
            specific_idct: 0,
            four_grouped_coefficients: 0,
            min_render_target_buffer_count: 0,
            decoder_specific: 0,
        };
        // SAFETY: the video device is live and the out pointer is valid.
        if unsafe { config(video_device, desc, index, &mut candidate) } < 0 {
            continue;
        }
        // One means the picture is handed over as a raw bitstream, which is
        // how the decoder is driven here. Two is the short slice form of the
        // same, which only the first codec publishes.
        match candidate.bitstream_raw {
            1 => return Ok(candidate),
            2 if codec == DecodeCodec::H264 => return Ok(candidate),
            _ => {
                if fallback.is_none() {
                    fallback = Some(candidate);
                }
            }
        }
    }
    fallback.ok_or_else(|| {
        "the graphics device offers no usable decoder configuration for this codec".to_string()
    })
}

/// Measure the decode interface this machine offers.
#[cfg(windows)]
fn measure() -> R<DecodeBackendInfo> {
    let graphics = open_graphics()?;
    let offered = offered_profiles(graphics.video_device.0)?;
    let mut codecs = Vec::new();
    for (_, codec) in &offered {
        if !codecs.contains(codec) {
            codecs.push(*codec);
        }
    }
    let names: Vec<&str> = codecs.iter().map(|codec| codec.name()).collect();
    let detail = if names.is_empty() {
        "the graphics video interface opened, but the driver publishes no decoder profile that writes the eight bit four two zero picture".to_string()
    } else {
        format!(
            "the graphics video interface opened and the driver publishes {} for the eight bit four two zero picture",
            names.join(", ")
        )
    };
    Ok(DecodeBackendInfo {
        kind: DecodeBackendKind::D3D11VideoAcceleration,
        available: true,
        engine: "graphics driver video decoder".to_string(),
        codecs,
        detail,
    })
}

/// Open a decoder through the Windows graphics interface.
#[cfg(windows)]
fn open_windows(codec: DecodeCodec, width: u32, height: u32) -> R<D3d11Decoder> {
    if width == 0 || height == 0 {
        return Err("the picture size is empty".to_string());
    }
    if width % 2 != 0 || height % 2 != 0 {
        return Err(
            "the four two zero picture size must be even in both directions".to_string(),
        );
    }
    let graphics = open_graphics()?;
    let offered = offered_profiles(graphics.video_device.0)?;
    let profile = choose_profile(&offered, codec).ok_or_else(|| {
        format!(
            "the graphics driver publishes no {} decoder profile that writes the eight bit four two zero picture",
            codec.name()
        )
    })?;

    let desc = VideoDecoderDesc {
        profile,
        sample_width: width,
        sample_height: height,
        output_format: FORMAT_NV12,
    };
    let config = choose_config(graphics.video_device.0, &desc, codec)?;

    let video_table = unsafe { *graphics.video_device.0.cast::<*const P>() };
    let mut decoder = std::ptr::null_mut();
    // slot 3: ID3D11VideoDevice::CreateVideoDecoder
    let create_decoder: unsafe extern "system" fn(
        P,
        *const VideoDecoderDesc,
        *const VideoDecoderConfig,
        *mut P,
    ) -> i32 = unsafe { std::mem::transmute(*video_table.add(3)) };
    // SAFETY: the video device is live and the out pointer is valid.
    let hr = unsafe {
        create_decoder(
            graphics.video_device.0,
            &desc,
            &config,
            &mut decoder,
        )
    };
    if hr < 0 || decoder.is_null() {
        return Err(format!(
            "the graphics driver would not create a {} decoder for this picture (Windows {hr:08X})",
            codec.name()
        ));
    }
    let decoder = Com(decoder);

    // The surface the driver writes the picture into. The decoder binding is
    // what makes it a decoder output, and the shader resource binding leaves
    // the picture usable as an input elsewhere.
    let output_desc = Texture2DDesc {
        width,
        height,
        mip_levels: 1,
        array_size: 1,
        format: FORMAT_NV12,
        sample_count: 1,
        sample_quality: 0,
        usage: USAGE_DEFAULT,
        bind_flags: BIND_DECODER | BIND_SHADER_RESOURCE,
        cpu_access_flags: 0,
        misc_flags: 0,
    };
    let mut output_texture = std::ptr::null_mut();
    // SAFETY: the device is live and the out pointer is valid.
    let hr = unsafe {
        create_texture(
            graphics.device.0,
            &output_desc,
            &mut output_texture,
        )
    };
    if hr < 0 || output_texture.is_null() {
        return Err(format!(
            "the graphics device would not create the decoder output surface (Windows {hr:08X})"
        ));
    }
    let output_texture = Com(output_texture);

    // The view of that surface the driver writes the picture through.
    let view_desc = VideoDecoderOutputViewDesc {
        profile,
        view_dimension: 1, // D3D11_VDOV_DIMENSION_TEXTURE2D
        array_slice: 0,
    };
    let mut output_view = std::ptr::null_mut();
    // slot 7: ID3D11VideoDevice::CreateVideoDecoderOutputView
    let create_view: unsafe extern "system" fn(
        P,
        P,
        *const VideoDecoderOutputViewDesc,
        *mut P,
    ) -> i32 = unsafe { std::mem::transmute(*video_table.add(7)) };
    // SAFETY: the video device and the surface are live and the out pointer
    // is valid.
    let hr = unsafe {
        create_view(
            graphics.video_device.0,
            output_texture.0,
            &view_desc,
            &mut output_view,
        )
    };
    if hr < 0 || output_view.is_null() {
        return Err(format!(
            "the graphics device would not create the decoder output view (Windows {hr:08X})"
        ));
    }
    let output_view = Com(output_view);

    // The surface the decoded picture is read back through. A staging surface
    // with host read access is the only kind of surface the host can map.
    let staging_desc = Texture2DDesc {
        width,
        height,
        mip_levels: 1,
        array_size: 1,
        format: FORMAT_NV12,
        sample_count: 1,
        sample_quality: 0,
        usage: USAGE_STAGING,
        bind_flags: 0,
        cpu_access_flags: CPU_ACCESS_READ,
        misc_flags: 0,
    };
    let mut staging = std::ptr::null_mut();
    // SAFETY: the device is live and the out pointer is valid.
    let hr = unsafe { create_texture(graphics.device.0, &staging_desc, &mut staging) };
    if hr < 0 || staging.is_null() {
        return Err(format!(
            "the graphics device would not create the read back surface (Windows {hr:08X})"
        ));
    }
    let staging = Com(staging);

    Ok(D3d11Decoder {
        codec,
        width,
        height,
        _device: graphics.device,
        context: graphics.context,
        _video_device: graphics.video_device,
        video_context: graphics.video_context,
        decoder,
        output_texture,
        output_view,
        staging,
    })
}

/// Create a two dimensional surface on the graphics device.
#[cfg(windows)]
unsafe fn create_texture(device: P, desc: &Texture2DDesc, out: &mut P) -> i32 {
    let table = unsafe { *device.cast::<*const P>() };
    // slot 5: ID3D11Device::CreateTexture2D
    let create: unsafe extern "system" fn(P, *const Texture2DDesc, *const P, *mut P) -> i32 =
        unsafe { std::mem::transmute(*table.add(5)) };
    // SAFETY: the device is live, the description is valid and the out
    // pointer is valid.
    unsafe { create(device, desc, std::ptr::null(), out) }
}

/// Decode one access unit through the Windows graphics interface.
#[cfg(windows)]
fn decode_windows(decoder: &D3d11Decoder, data: &[u8]) -> R<DecodedFrame> {
    if data.is_empty() {
        return Err("the access unit is empty".to_string());
    }
    let table = unsafe { *decoder.video_context.0.cast::<*const P>() };
    // slot 7: ID3D11VideoContext::GetDecoderBuffer
    let get_buffer: unsafe extern "system" fn(P, P, u32, *mut u32, *mut P) -> i32 =
        unsafe { std::mem::transmute(*table.add(7)) };
    // slot 8: ID3D11VideoContext::ReleaseDecoderBuffer
    let release_buffer: unsafe extern "system" fn(P, P, u32) -> i32 =
        unsafe { std::mem::transmute(*table.add(8)) };
    // slot 9: ID3D11VideoContext::DecoderBeginFrame
    let begin_frame: unsafe extern "system" fn(P, P, P, u32, *const P) -> i32 =
        unsafe { std::mem::transmute(*table.add(9)) };
    // slot 10: ID3D11VideoContext::DecoderEndFrame
    let end_frame: unsafe extern "system" fn(P, P) -> i32 =
        unsafe { std::mem::transmute(*table.add(10)) };
    // slot 11: ID3D11VideoContext::SubmitDecoderBuffers
    let submit: unsafe extern "system" fn(P, P, u32, *const VideoDecoderBufferDesc) -> i32 =
        unsafe { std::mem::transmute(*table.add(11)) };

    // The driver reports that it is busy instead of failing, so the frame is
    // started again for a bounded number of times before the stream is given
    // up on.
    let mut attempt = 0u32;
    loop {
        // SAFETY: the decoder and the output view are live interfaces of this
        // decoder and there is no content key.
        let hr = unsafe {
            begin_frame(
                decoder.video_context.0,
                decoder.decoder.0,
                decoder.output_view.0,
                0,
                std::ptr::null(),
            )
        };
        if hr >= 0 {
            break;
        }
        if (hr == BUSY || hr == WAS_STILL_DRAWING) && attempt < BUSY_ATTEMPTS {
            attempt += 1;
            std::thread::yield_now();
            continue;
        }
        return Err(format!(
            "the graphics decoder would not start the frame (Windows {hr:08X})"
        ));
    }

    // The driver owns the bitstream buffer and hands it out for the frame.
    let mut size = 0u32;
    let mut buffer: P = std::ptr::null_mut();
    // SAFETY: the decoder is live and the out pointers are valid.
    let hr = unsafe {
        get_buffer(
            decoder.video_context.0,
            decoder.decoder.0,
            BUFFER_BITSTREAM,
            &mut size,
            &mut buffer,
        )
    };
    if hr < 0 || buffer.is_null() {
        return Err(format!(
            "the graphics decoder would not give a bitstream buffer (Windows {hr:08X})"
        ));
    }
    if data.len() > size as usize {
        // SAFETY: the buffer was taken for this decoder and this buffer type.
        unsafe { release_buffer(decoder.video_context.0, decoder.decoder.0, BUFFER_BITSTREAM) };
        return Err(format!(
            "the access unit holds {} bytes and the decoder buffer holds {size} bytes",
            data.len()
        ));
    }
    // SAFETY: the driver gave a buffer of `size` bytes, the access unit fits
    // in it and the copy stays inside the buffer.
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr(), buffer.cast::<u8>(), data.len());
    }
    // SAFETY: the buffer was taken for this decoder and this buffer type.
    let hr = unsafe { release_buffer(decoder.video_context.0, decoder.decoder.0, BUFFER_BITSTREAM) };
    if hr < 0 {
        return Err(format!(
            "the graphics decoder would not take the bitstream buffer back (Windows {hr:08X})"
        ));
    }

    let buffer_desc = VideoDecoderBufferDesc {
        buffer_type: BUFFER_BITSTREAM,
        buffer_index: 0,
        data_offset: 0,
        data_size: data.len() as u32,
        first_mb_address: 0,
        num_mbs_in_buffer: 0,
        width: 0,
        height: 0,
        stride: 0,
        reserved_bits: 0,
        iv: std::ptr::null_mut(),
        iv_size: 0,
        partial_encryption: 0,
        encrypted_block_info: EncryptedBlockInfo {
            num_encrypted_bytes_at_beginning: 0,
            num_bytes_in_skip_pattern: 0,
            num_bytes_in_encrypt_pattern: 0,
        },
    };
    // SAFETY: the decoder is live and the description is valid.
    let hr = unsafe {
        submit(
            decoder.video_context.0,
            decoder.decoder.0,
            1,
            &buffer_desc,
        )
    };
    if hr < 0 {
        return Err(format!(
            "the graphics decoder would not take the bitstream (Windows {hr:08X})"
        ));
    }
    // SAFETY: the decoder is live.
    let hr = unsafe { end_frame(decoder.video_context.0, decoder.decoder.0) };
    if hr < 0 {
        return Err(format!(
            "the graphics decoder would not finish the frame (Windows {hr:08X})"
        ));
    }

    read_back(decoder)
}

/// Copy the decoded picture out of the driver and into the host's memory.
#[cfg(windows)]
fn read_back(decoder: &D3d11Decoder) -> R<DecodedFrame> {
    let table = unsafe { *decoder.context.0.cast::<*const P>() };
    // slot 47: ID3D11DeviceContext::CopyResource
    let copy: unsafe extern "system" fn(P, P, P) = unsafe { std::mem::transmute(*table.add(47)) };
    // SAFETY: both surfaces are live on the same device.
    unsafe { copy(decoder.context.0, decoder.staging.0, decoder.output_texture.0) };

    // slot 14: ID3D11DeviceContext::Map
    let map: unsafe extern "system" fn(P, P, u32, u32, u32, *mut MappedSubresource) -> i32 =
        unsafe { std::mem::transmute(*table.add(14)) };
    // slot 15: ID3D11DeviceContext::Unmap
    let unmap: unsafe extern "system" fn(P, P, u32) = unsafe { std::mem::transmute(*table.add(15)) };
    let mut mapped = MappedSubresource {
        data: std::ptr::null_mut(),
        row_pitch: 0,
        depth_pitch: 0,
    };
    // SAFETY: the read back surface is live and the out pointer is valid.
    let hr = unsafe {
        map(
            decoder.context.0,
            decoder.staging.0,
            0,
            MAP_READ,
            0,
            &mut mapped,
        )
    };
    if hr < 0 {
        return Err(format!(
            "the decoded picture could not be mapped (Windows {hr:08X})"
        ));
    }
    let picture = read_picture(mapped.data, mapped.row_pitch, decoder.width, decoder.height);
    // SAFETY: the read back surface is mapped and the pointer is valid.
    unsafe { unmap(decoder.context.0, decoder.staging.0, 0) };
    picture
}

/// Read the luma and the interleaved chroma out of a mapped picture.
///
/// The picture format keeps its luma plane and its chroma plane in one
/// surface: the luma rows come first and the chroma rows follow them, every
/// row `row_pitch` bytes apart. The chroma row holds the two chroma samples
/// of a pixel one after the other.
#[cfg(windows)]
fn read_picture(data: P, row_pitch: u32, width: u32, height: u32) -> R<DecodedFrame> {
    if data.is_null() {
        return Err("the mapped picture is empty".to_string());
    }
    let pitch = row_pitch as usize;
    if pitch < width as usize {
        return Err("the mapped picture's row pitch is shorter than the picture".to_string());
    }
    let chroma_width = width as usize / 2;
    let chroma_height = height as usize / 2;
    let mut y = vec![0u8; width as usize * height as usize];
    let mut u = vec![0u8; chroma_width * chroma_height];
    let mut v = vec![0u8; chroma_width * chroma_height];
    // SAFETY: the surface is mapped for reading, the luma plane is the first
    // `height` rows and the chroma plane the rows that follow them, and every
    // row of the picture is `row_pitch` bytes apart.
    unsafe {
        let base = data.cast::<u8>();
        for row in 0..height as usize {
            std::ptr::copy_nonoverlapping(
                base.add(row * pitch),
                y.as_mut_ptr().add(row * width as usize),
                width as usize,
            );
        }
        let chroma = base.add(height as usize * pitch);
        for row in 0..chroma_height {
            let source = chroma.add(row * pitch);
            let u_row = u.as_mut_ptr().add(row * chroma_width);
            let v_row = v.as_mut_ptr().add(row * chroma_width);
            for column in 0..chroma_width {
                *u_row.add(column) = *source.add(column * 2);
                *v_row.add(column) = *source.add(column * 2 + 1);
            }
        }
    }
    Ok(DecodedFrame {
        width,
        height,
        y,
        u,
        v,
    })
}
