//! Windows hardware video decoding through the Direct3D 11 video decoder.
//!
//! The decoder is driven in process: `d3d11.dll` and `dxgi.dll` are opened
//! at run time and every call is made through the documented Direct3D 11
//! video decoder interface. No external program is started and no third party
//! decoder is linked into the product.
//!
//! The module answers three questions truthfully on every platform:
//!
//! * which decoder profiles the installed adapter offers,
//! * whether a picture can be decoded into an NV12 or P010 surface,
//! * and, when the operating system cannot help, why it cannot.
//!
//! On a platform without the Direct3D 11 video decoder every entry point
//! stays available and reports the decoder as unavailable instead of
//! pretending that a picture was decoded.

/// A GUID as the operating system lays it out.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Guid {
    data1: u32,
    data2: u16,
    data3: u16,
    data4: [u8; 8],
}

impl Guid {
    /// Build a GUID from the canonical `xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`
    /// form written as one number.
    pub const fn from_u128(value: u128) -> Self {
        Guid {
            data1: (value >> 96) as u32,
            data2: (value >> 80) as u16,
            data3: (value >> 64) as u16,
            data4: (value as u64).to_be_bytes(),
        }
    }
}

/// The video codecs the hardware decoder can be asked for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VideoCodec {
    /// ITU-T H.264 / ISO 14496-10.
    H264,
    /// ITU-T H.265 / ISO 23008-2.
    Hevc,
    /// Alliance for Open Media AV1.
    Av1,
}

impl VideoCodec {
    /// The name the product uses for the codec.
    pub fn label(self) -> &'static str {
        match self {
            VideoCodec::H264 => "h264",
            VideoCodec::Hevc => "hevc",
            VideoCodec::Av1 => "av1",
        }
    }
}

/// The bit depth of the decoded pictures.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BitDepth {
    /// Eight bits per sample.
    Eight,
    /// Ten bits per sample, carried in sixteen bit words.
    Ten,
}

impl BitDepth {
    /// The number of bits one sample carries.
    pub fn bits(self) -> u32 {
        match self {
            BitDepth::Eight => 8,
            BitDepth::Ten => 10,
        }
    }
}

/// The surface layout a decoded picture is written into.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PixelFormat {
    /// Eight bit 4:2:0 with an interleaved chroma plane.
    Nv12,
    /// Ten bit 4:2:0 with an interleaved chroma plane, carried in sixteen bit
    /// words.
    P010,
}

impl PixelFormat {
    /// The name the product uses for the layout.
    pub fn label(self) -> &'static str {
        match self {
            PixelFormat::Nv12 => "nv12",
            PixelFormat::P010 => "p010",
        }
    }

    /// The bit depth the layout carries.
    pub fn bit_depth(self) -> BitDepth {
        match self {
            PixelFormat::Nv12 => BitDepth::Eight,
            PixelFormat::P010 => BitDepth::Ten,
        }
    }
}

/// A decoder profile the operating system may offer for a codec.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DecoderProfile {
    /// The codec the profile decodes.
    pub codec: VideoCodec,
    /// The bit depth the profile carries.
    pub bit_depth: BitDepth,
    /// The profile identifier the operating system uses.
    pub guid: Guid,
    /// A short name for the profile.
    pub label: &'static str,
}

/// H.264 with flexible macroblock addressing turned off.
pub const H264_VLD_NOFGT: Guid = Guid::from_u128(0x1b81be68_a0c7_11d3_b984_00c04f2e73c5);
/// H.264 with flexible macroblock addressing turned on.
pub const H264_VLD_FGT: Guid = Guid::from_u128(0x1b81be69_a0c7_11d3_b984_00c04f2e73c5);
/// HEVC main profile.
pub const HEVC_VLD_MAIN: Guid = Guid::from_u128(0x5b11d51b_2f4c_4452_bcc3_09f2a1160cc0);
/// HEVC main ten profile.
pub const HEVC_VLD_MAIN10: Guid = Guid::from_u128(0x107af0e0_ef1a_4d19_aba8_67a163073d13);
/// AV1 profile zero.
pub const AV1_VLD_PROFILE0: Guid = Guid::from_u128(0xb8be4ccb_cf53_46ba_8d59_d6b8a6da5d2a);
/// AV1 profile one.
pub const AV1_VLD_PROFILE1: Guid = Guid::from_u128(0x6936ff0f_45b1_4163_9cc1_646ef6946108);
/// AV1 profile two.
pub const AV1_VLD_PROFILE2: Guid = Guid::from_u128(0x0c5f2aa1_e541_4089_bb7b_98110a19d7c8);

/// Every decoder profile the product asks the operating system about.
pub fn decoder_profiles() -> &'static [DecoderProfile] {
    &PROFILES
}

static PROFILES: [DecoderProfile; 6] = [
    DecoderProfile {
        codec: VideoCodec::H264,
        bit_depth: BitDepth::Eight,
        guid: H264_VLD_NOFGT,
        label: "h264_vld_nofgt",
    },
    DecoderProfile {
        codec: VideoCodec::H264,
        bit_depth: BitDepth::Eight,
        guid: H264_VLD_FGT,
        label: "h264_vld_fgt",
    },
    DecoderProfile {
        codec: VideoCodec::Hevc,
        bit_depth: BitDepth::Eight,
        guid: HEVC_VLD_MAIN,
        label: "hevc_vld_main",
    },
    DecoderProfile {
        codec: VideoCodec::Hevc,
        bit_depth: BitDepth::Ten,
        guid: HEVC_VLD_MAIN10,
        label: "hevc_vld_main10",
    },
    DecoderProfile {
        codec: VideoCodec::Av1,
        bit_depth: BitDepth::Eight,
        guid: AV1_VLD_PROFILE0,
        label: "av1_vld_profile0",
    },
    DecoderProfile {
        codec: VideoCodec::Av1,
        bit_depth: BitDepth::Ten,
        guid: AV1_VLD_PROFILE1,
        label: "av1_vld_profile1",
    },
];

/// The profiles that can carry a given codec and bit depth, best first.
pub fn profiles_for(codec: VideoCodec, bit_depth: BitDepth) -> Vec<&'static DecoderProfile> {
    PROFILES
        .iter()
        .filter(|profile| profile.codec == codec && profile.bit_depth == bit_depth)
        .collect()
}

/// The part of a decoded picture the container shows.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct CropRect {
    /// The first column of the picture that is shown.
    pub left: u32,
    /// The first row of the picture that is shown.
    pub top: u32,
    /// The width of the shown picture.
    pub width: u32,
    /// The height of the shown picture.
    pub height: u32,
}

/// The planes of one decoded picture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Planes {
    /// Eight bit luma and chroma planes.
    Eight {
        /// The luma plane.
        y: Vec<u8>,
        /// The blue difference chroma plane.
        u: Vec<u8>,
        /// The red difference chroma plane.
        v: Vec<u8>,
    },
    /// Ten bit luma and chroma planes, carried in sixteen bit words.
    Ten {
        /// The luma plane.
        y: Vec<u16>,
        /// The blue difference chroma plane.
        u: Vec<u16>,
        /// The red difference chroma plane.
        v: Vec<u16>,
    },
}

/// One decoded picture in the product's planar form.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanarFrame {
    /// The width of the shown picture.
    pub width: u32,
    /// The height of the shown picture.
    pub height: u32,
    /// The planes of the picture.
    pub planes: Planes,
}

impl PlanarFrame {
    /// The width of one luma row in bytes.
    pub fn luma_stride(&self) -> usize {
        match &self.planes {
            Planes::Eight { y, .. } => y.len() / self.height.max(1) as usize,
            Planes::Ten { y, .. } => y.len() / self.height.max(1) as usize,
        }
    }
}

/// One buffer of compressed data the decoder is given.
///
/// The kinds mirror the compressed buffer types the Direct3D 11 video
/// decoder defines: the picture parameters describe the picture being
/// decoded, the bitstream holds the compressed data and the slice control
/// says where each slice starts inside the bitstream.
#[derive(Clone, Copy, Debug)]
pub struct DecoderBuffer<'a> {
    /// What the buffer holds.
    pub kind: BufferKind,
    /// The bytes of the buffer.
    pub payload: &'a [u8],
}

/// The kind of a compressed buffer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BufferKind {
    /// The parameters of the picture being decoded.
    PictureParameters,
    /// The scaling matrices of the picture being decoded.
    InverseQuantizationMatrix,
    /// The compressed data of the picture being decoded.
    Bitstream,
    /// The place of every slice inside the bitstream.
    SliceControl,
}

/// What a decoder session is asked to produce.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DecodeRequest {
    /// The codec of the stream.
    pub codec: VideoCodec,
    /// The bit depth of the stream.
    pub bit_depth: BitDepth,
    /// The surface layout the picture is written into.
    pub pixel_format: PixelFormat,
    /// The coded width of the stream.
    pub coded_width: u32,
    /// The coded height of the stream.
    pub coded_height: u32,
    /// The part of the coded picture the container shows.
    pub crop: CropRect,
    /// How many pictures the session holds at once.
    ///
    /// The picture being decoded and the pictures it refers to need a place
    /// of their own, so the session keeps a pool of surfaces and the caller
    /// says which one the picture is written into.
    pub surface_count: u32,
}

impl DecodeRequest {
    /// Check the request before a device is opened for it.
    pub fn validate(&self) -> Result<(), String> {
        if self.coded_width == 0 || self.coded_height == 0 {
            return Err("hardware decoder needs a coded picture size".into());
        }
        if self.coded_width > 8192 || self.coded_height > 8192 {
            return Err("hardware decoder picture size is out of range".into());
        }
        if self.coded_width % 2 != 0 || self.coded_height % 2 != 0 {
            return Err("hardware decoder needs an even picture size".into());
        }
        if self.pixel_format.bit_depth() != self.bit_depth {
            return Err(format!(
                "{} cannot carry {} bit samples",
                self.pixel_format.label(),
                self.bit_depth.bits()
            ));
        }
        if profiles_for(self.codec, self.bit_depth).is_empty() {
            return Err(format!(
                "no {} {} bit decoder profile is known",
                self.codec.label(),
                self.bit_depth.bits()
            ));
        }
        let crop = self.crop;
        if crop.width == 0 || crop.height == 0 {
            return Err("hardware decoder needs a visible picture size".into());
        }
        if crop.left % 2 != 0 || crop.top % 2 != 0 {
            return Err("hardware decoder crop must start on an even sample".into());
        }
        if crop.width % 2 != 0 || crop.height % 2 != 0 {
            return Err("hardware decoder crop must hold whole chroma samples".into());
        }
        if crop.left + crop.width > self.coded_width || crop.top + crop.height > self.coded_height {
            return Err("hardware decoder crop leaves the coded picture".into());
        }
        if self.surface_count == 0 || self.surface_count > 32 {
            return Err("hardware decoder needs between one and thirty two surfaces".into());
        }
        Ok(())
    }
}

/// What the operating system offers for hardware video decoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Capabilities {
    /// Whether a hardware decoder could be opened.
    pub available: bool,
    /// Why the decoder is or is not available.
    pub reason: String,
    /// The name of the adapter the decoder would run on.
    pub adapter: String,
    /// The Direct3D feature level of that adapter.
    pub feature_level: u32,
    /// The decoder profiles the adapter offers.
    pub profiles: Vec<ProfileSupport>,
}

/// One decoder profile the adapter offers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ProfileSupport {
    /// The profile the adapter offers.
    pub profile: DecoderProfile,
    /// Whether pictures can be written into an NV12 surface.
    pub nv12: bool,
    /// Whether pictures can be written into a P010 surface.
    pub p010: bool,
}

impl ProfileSupport {
    /// Whether the profile can carry a codec and bit depth.
    pub fn carries(&self, codec: VideoCodec, bit_depth: BitDepth) -> bool {
        self.profile.codec == codec && self.profile.bit_depth == bit_depth
    }
}

/// Ask the operating system what hardware video decoding it offers.
///
/// The answer is cached: the adapter does not change while the product runs.
pub fn probe() -> Capabilities {
    use std::sync::OnceLock;
    static CACHED: OnceLock<Capabilities> = OnceLock::new();
    CACHED.get_or_init(platform::probe).clone()
}

/// An open hardware decoder session.
pub struct Decoder {
    inner: platform::Session,
}

impl Decoder {
    /// Open a decoder for a stream.
    pub fn open(request: &DecodeRequest) -> Result<Self, String> {
        request.validate()?;
        platform::Session::open(request).map(|inner| Decoder { inner })
    }

    /// Decode one access unit into the planar form the product uses.
    ///
    /// The buffers carry the compressed data of one picture. A picture that
    /// carries no slice is not a picture, so the caller decides which
    /// buffers make up one access unit. The surface names the place the
    /// picture is written into, and the pictures the picture refers to keep
    /// the surfaces they were written into.
    pub fn decode(
        &mut self,
        surface: u32,
        buffers: &[DecoderBuffer<'_>],
    ) -> Result<PlanarFrame, String> {
        if buffers.is_empty() {
            return Err("hardware decoder needs at least one buffer".into());
        }
        let bitstream = buffers
            .iter()
            .find(|buffer| buffer.kind == BufferKind::Bitstream)
            .ok_or("hardware decoder needs the compressed data")?;
        if bitstream.payload.is_empty() {
            return Err("hardware decoder received empty compressed data".into());
        }
        for buffer in buffers {
            if buffer.kind != BufferKind::Bitstream && buffer.payload.is_empty() {
                return Err(format!(
                    "hardware decoder received an empty {:?} buffer",
                    buffer.kind
                ));
            }
        }
        self.inner.decode(surface, buffers)
    }

    /// The request the session was opened for.
    pub fn request(&self) -> &DecodeRequest {
        self.inner.request()
    }
}

/// Turn an NV12 surface into planar luma and chroma planes.
///
/// The surface holds the coded picture with a row pitch the driver chose.
/// The crop names the part of it the container shows.
pub fn planar_from_nv12(
    surface: &[u8],
    stride: usize,
    crop: CropRect,
) -> Result<Planes, String> {
    let width = crop.width as usize;
    let height = crop.height as usize;
    if width == 0 || height == 0 {
        return Err("nv12 surface has no visible picture".into());
    }
    let luma_row = width;
    let chroma_row = width / 2;
    let chroma_rows = height / 2;
    let needed = stride
        .checked_mul(height)
        .and_then(|luma| luma.checked_add(stride.checked_mul(chroma_rows)?))
        .ok_or("nv12 surface size overflows")?;
    if surface.len() < needed {
        return Err("nv12 surface is shorter than its rows".into());
    }
    let mut y = Vec::with_capacity(luma_row * height);
    for row in 0..height {
        let start = (crop.top as usize + row) * stride + crop.left as usize;
        y.extend_from_slice(&surface[start..start + luma_row]);
    }
    let mut u = Vec::with_capacity(chroma_row * chroma_rows);
    let mut v = Vec::with_capacity(chroma_row * chroma_rows);
    let chroma_base = stride * height;
    for row in 0..chroma_rows {
        let start = chroma_base + (crop.top as usize / 2 + row) * stride + crop.left as usize;
        let line = &surface[start..start + chroma_row * 2];
        for pair in line.chunks_exact(2) {
            u.push(pair[0]);
            v.push(pair[1]);
        }
    }
    Ok(Planes::Eight { y, u, v })
}

/// Turn a P010 surface into planar luma and chroma planes.
///
/// The surface holds the coded picture with a row pitch the driver chose.
/// The crop names the part of it the container shows.
pub fn planar_from_p010(
    surface: &[u8],
    stride: usize,
    crop: CropRect,
) -> Result<Planes, String> {
    let width = crop.width as usize;
    let height = crop.height as usize;
    if width == 0 || height == 0 {
        return Err("p010 surface has no visible picture".into());
    }
    let chroma_row = width / 2;
    let chroma_rows = height / 2;
    let needed = stride
        .checked_mul(height)
        .and_then(|luma| luma.checked_add(stride.checked_mul(chroma_rows)?))
        .ok_or("p010 surface size overflows")?;
    if surface.len() < needed {
        return Err("p010 surface is shorter than its rows".into());
    }
    let mut y = Vec::with_capacity(width * height);
    for row in 0..height {
        let start = (crop.top as usize + row) * stride + crop.left as usize * 2;
        let line = &surface[start..start + width * 2];
        for word in line.chunks_exact(2) {
            y.push(u16::from_le_bytes([word[0], word[1]]));
        }
    }
    let mut u = Vec::with_capacity(chroma_row * chroma_rows);
    let mut v = Vec::with_capacity(chroma_row * chroma_rows);
    let chroma_base = stride * height;
    for row in 0..chroma_rows {
        let start = chroma_base + (crop.top as usize / 2 + row) * stride + crop.left as usize * 2;
        let line = &surface[start..start + chroma_row * 4];
        for pair in line.chunks_exact(4) {
            u.push(u16::from_le_bytes([pair[0], pair[1]]));
            v.push(u16::from_le_bytes([pair[2], pair[3]]));
        }
    }
    Ok(Planes::Ten { y, u, v })
}

/// The operating system side of the decoder.
#[cfg(target_os = "windows")]
mod platform {
    use super::*;
    use std::ffi::c_void;

    type P = *mut c_void;
    type CP = *const c_void;

    // The Direct3D 11 entry points are opened at run time so a host without
    // the graphics stack still starts and reports the decoder as missing.
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryW(name: *const u16) -> P;
        fn GetProcAddress(module: P, name: *const u8) -> P;
        fn FreeLibrary(module: P) -> i32;
    }

    struct Library {
        handle: P,
    }

    impl Library {
        fn open(name: &str) -> Option<Library> {
            let wide: Vec<u16> = name.encode_utf16().chain([0]).collect();
            // SAFETY: the name is a null terminated wide string and the
            // returned handle is owned by the library until it is freed.
            let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
            (!handle.is_null()).then_some(Library { handle })
        }

        fn address(&self, name: &str) -> Option<P> {
            let mut bytes = name.as_bytes().to_vec();
            bytes.push(0);
            // SAFETY: the name is a null terminated byte string and the
            // address is returned only when the module exports it.
            let address = unsafe { GetProcAddress(self.handle, bytes.as_ptr()) };
            (!address.is_null()).then_some(address)
        }
    }

    impl Drop for Library {
        fn drop(&mut self) {
            // SAFETY: the handle was returned by LoadLibraryW and is freed once.
            unsafe { FreeLibrary(self.handle) };
        }
    }

    type FnCreateDevice = unsafe extern "system" fn(
        P,
        u32,
        P,
        u32,
        *const u32,
        u32,
        u32,
        *mut P,
        *mut u32,
        *mut P,
    ) -> i32;

    const D3D_DRIVER_TYPE_HARDWARE: u32 = 1;
    const D3D11_SDK_VERSION: u32 = 7;
    const FEATURE_LEVELS: [u32; 4] = [0xb000, 0xa100, 0xa000, 0x9100];
    const D3D11_USAGE_DEFAULT: u32 = 0;
    const D3D11_USAGE_STAGING: u32 = 3;
    const D3D11_BIND_DECODER: u32 = 0x200;
    const D3D11_CPU_ACCESS_READ: u32 = 0x20000;
    const D3D11_MAP_READ: u32 = 1;
    const DXGI_FORMAT_NV12: u32 = 0x67;
    const DXGI_FORMAT_P010: u32 = 0x68;
    const VDOV_DIMENSION_TEXTURE2D: u32 = 1;
    const BUFFER_PICTURE_PARAMETERS: u32 = 0;
    const BUFFER_INVERSE_QUANTIZATION_MATRIX: u32 = 4;
    const BUFFER_SLICE_CONTROL: u32 = 5;
    const BUFFER_BITSTREAM: u32 = 6;
    const E_PENDING: i32 = 0x8000_0001u32 as i32;

    const IID_ID3D11_VIDEO_DEVICE: Guid =
        Guid::from_u128(0x10ec4d5b_975a_4689_b9e4_d0aac30fe333);
    const IID_ID3D11_VIDEO_CONTEXT: Guid =
        Guid::from_u128(0x61f21c45_3c0e_4a74_9cea_67100d9ad5e4);

    /// A Direct3D 11 texture description.
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct TextureDesc {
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

    /// The description of a decoder.
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct DecoderDesc {
        guid: Guid,
        sample_width: u32,
        sample_height: u32,
        output_format: u32,
    }

    /// The configuration of a decoder.
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct DecoderConfig {
        bitstream_encryption: Guid,
        mbcontrol_encryption: Guid,
        residdiff_encryption: Guid,
        bitstream_raw: u32,
        mbcontrol_raster_order: u32,
        residdiff_host: u32,
        spatial_resid8: u32,
        resid8_subtraction: u32,
        spatial_host8or9_clipping: u32,
        spatial_resid_interleaved: u32,
        intra_resid_unsigned: u32,
        residdiff_accelerator: u32,
        host_inverse_scan: u32,
        specific_idct: u32,
        grouped_coefs: u32,
        min_render_target_buffers: u16,
        decoder_specific: u16,
    }

    /// The description of the surface a decoder writes into.
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct OutputViewDesc {
        decode_profile: Guid,
        view_dimension: u32,
        array_slice: u32,
    }

    /// One compressed buffer handed to the decoder.
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct BufferDesc {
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
        encrypted_beginning: u32,
        encrypted_skip: u32,
        encrypted_pattern: u32,
    }

    /// A live Direct3D 11 object.
    struct Object(P);

    impl Drop for Object {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: the pointer is a live Direct3D 11 object and slot
                // two of its table releases one reference.
                unsafe {
                    let table = *self.0.cast::<*const P>();
                    let release: unsafe extern "system" fn(P) -> u32 =
                        std::mem::transmute(*table.add(2));
                    release(self.0);
                }
            }
        }
    }

    macro_rules! call {
        ($object:expr, $slot:expr $(, $ty:ty => $arg:expr)*) => {{
            // SAFETY: the caller names a live Direct3D 11 object and a slot
            // of its table, and the arguments match that slot's signature.
            unsafe {
                let table = *($object.0.cast::<*const P>());
                let call: unsafe extern "system" fn(P $(, $ty)*) -> i32 =
                    std::mem::transmute(*table.add($slot));
                call($object.0 $(, $arg)*)
            }
        }};
    }

    macro_rules! call_void {
        ($object:expr, $slot:expr $(, $ty:ty => $arg:expr)*) => {{
            // SAFETY: the caller names a live Direct3D 11 object and a slot
            // of its table, and the arguments match that slot's signature.
            unsafe {
                let table = *($object.0.cast::<*const P>());
                let call: unsafe extern "system" fn(P $(, $ty)*) =
                    std::mem::transmute(*table.add($slot));
                call($object.0 $(, $arg)*)
            }
        }};
    }

    /// A Direct3D 11 device with its immediate context.
    struct Device {
        device: Object,
        context: Object,
        adapter: String,
        feature_level: u32,
    }

    impl Device {
        fn open() -> Result<Device, String> {
            let d3d11 = Library::open("d3d11.dll")
                .ok_or("the Direct3D 11 library is not installed")?;
            let address = d3d11
                .address("D3D11CreateDevice")
                .ok_or("the Direct3D 11 library has no device entry point")?;
            // SAFETY: the entry point is the one the library exports.
            let create_device: FnCreateDevice = unsafe { std::mem::transmute(address) };
            let mut device = std::ptr::null_mut();
            let mut context = std::ptr::null_mut();
            let mut feature_level = 0u32;
            // SAFETY: the out parameters point to writable slots and the
            // feature level list is a live array of the given length.
            let hr = unsafe {
                create_device(
                    std::ptr::null_mut(),
                    D3D_DRIVER_TYPE_HARDWARE,
                    std::ptr::null_mut(),
                    0,
                    FEATURE_LEVELS.as_ptr(),
                    FEATURE_LEVELS.len() as u32,
                    D3D11_SDK_VERSION,
                    &mut device,
                    &mut feature_level,
                    &mut context,
                )
            };
            if hr < 0 || device.is_null() || context.is_null() {
                return Err(format!(
                    "no Direct3D 11 hardware device is available (Windows {:08x})",
                    hr as u32
                ));
            }
            let device = Object(device);
            let context = Object(context);
            let adapter = adapter_name().unwrap_or_else(|| "Direct3D 11 device".to_owned());
            Ok(Device {
                device,
                context,
                adapter,
                feature_level,
            })
        }
    }

    /// The name of the adapter the device runs on.
    fn adapter_name() -> Option<String> {
        let dxgi = Library::open("dxgi.dll")?;
        let address = dxgi.address("CreateDXGIFactory1")?;
        // SAFETY: the entry point is the one the library exports.
        let create_factory: unsafe extern "system" fn(*const Guid, *mut P) -> i32 =
            unsafe { std::mem::transmute(address) };
        let iid_factory: Guid = Guid::from_u128(0x770aae78_f26f_4dba_a829_253c83d1b387);
        let mut factory = std::ptr::null_mut();
        // SAFETY: the out parameter points to a writable slot and the class
        // identifier is a live GUID.
        let hr = unsafe { create_factory(&iid_factory, &mut factory) };
        if hr < 0 || factory.is_null() {
            return None;
        }
        let factory = Object(factory);
        // SAFETY: the factory is a live object and slot twelve lists the
        // adapters of the system.
        let adapters = unsafe {
            let table = *factory.0.cast::<*const P>();
            let enumerate: unsafe extern "system" fn(P, *mut P, *mut u32) -> i32 =
                std::mem::transmute(*table.add(12));
            let mut adapter = std::ptr::null_mut();
            let mut count = 0u32;
            if enumerate(factory.0, &mut adapter, &mut count) < 0 || adapter.is_null() {
                return None;
            }
            Object(adapter)
        };
        // SAFETY: the adapter is a live object and slot ten reads its
        // description.
        unsafe {
            let table = *adapters.0.cast::<*const P>();
            let get_desc: unsafe extern "system" fn(P, *mut AdapterDesc) -> i32 =
                std::mem::transmute(*table.add(10));
            let mut desc = AdapterDesc::default();
            if get_desc(adapters.0, &mut desc) < 0 {
                return None;
            }
            let mut wide = desc.description.to_vec();
            wide.push(0);
            let text = String::from_utf16_lossy(&wide[..wide.len() - 1]);
            let text = text.trim_end_matches('\0').to_owned();
            if text.is_empty() {
                None
            } else {
                Some(text)
            }
        }
    }

    /// The description of an adapter.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct AdapterDesc {
        description: [u16; 128],
        vendor_id: u32,
        device_id: u32,
        sub_sys_id: u32,
        revision: u32,
        dedicated_video_memory: u64,
        dedicated_system_memory: u64,
        shared_system_memory: u64,
        luid: [u8; 8],
        flags: u32,
    }

    impl Default for AdapterDesc {
        fn default() -> Self {
            AdapterDesc {
                description: [0; 128],
                vendor_id: 0,
                device_id: 0,
                sub_sys_id: 0,
                revision: 0,
                dedicated_video_memory: 0,
                dedicated_system_memory: 0,
                shared_system_memory: 0,
                luid: [0; 8],
                flags: 0,
            }
        }
    }

    /// An open decoder session.
    pub struct Session {
        request: DecodeRequest,
        device: Device,
        video_context: Object,
        decoder: Object,
        surfaces: Vec<Object>,
        views: Vec<Object>,
        staging: Object,
    }

    impl Session {
        pub fn open(request: &DecodeRequest) -> Result<Session, String> {
            let device = Device::open()?;
            let video_device = query(&device.device, &IID_ID3D11_VIDEO_DEVICE)?;
            let video_context = query(&device.context, &IID_ID3D11_VIDEO_CONTEXT)?;
            let format = match request.pixel_format {
                PixelFormat::Nv12 => DXGI_FORMAT_NV12,
                PixelFormat::P010 => DXGI_FORMAT_P010,
            };
            let mut profile = None;
            for candidate in profiles_for(request.codec, request.bit_depth) {
                let mut supported = 0i32;
                // SAFETY: the profile identifier is a live GUID and the
                // output format is one the adapter knows.
                let hr = call!(
                    video_device,
                    13,
                    *const Guid => &candidate.guid,
                    u32 => format,
                    *mut i32 => &mut supported
                );
                if hr >= 0 && supported != 0 {
                    profile = Some(*candidate);
                    break;
                }
            }
            let Some(profile) = profile else {
                return Err(format!(
                    "the adapter offers no {} {} bit decoder for {}",
                    request.codec.label(),
                    request.bit_depth.bits(),
                    request.pixel_format.label()
                ));
            };
            let desc = DecoderDesc {
                guid: profile.guid,
                sample_width: request.coded_width,
                sample_height: request.coded_height,
                output_format: format,
            };
            let config = select_config(&video_device, &desc, request.codec)?;
            let mut decoder = std::ptr::null_mut();
            // SAFETY: both descriptions are live and the out parameter points
            // to a writable slot.
            let hr = call!(
                video_device,
                3,
                *const DecoderDesc => &desc,
                *const DecoderConfig => &config,
                *mut P => &mut decoder
            );
            if hr < 0 || decoder.is_null() {
                return Err(format!(
                    "the adapter refused a {} decoder (Windows {:08x})",
                    request.codec.label(),
                    hr as u32
                ));
            }
            let decoder = Object(decoder);
            let staging = create_texture(
                &device.device,
                request.coded_width,
                request.coded_height,
                format,
                D3D11_USAGE_STAGING,
                0,
                D3D11_CPU_ACCESS_READ,
            )?;
            let mut surfaces = Vec::with_capacity(request.surface_count as usize);
            let mut views = Vec::with_capacity(request.surface_count as usize);
            for slice in 0..request.surface_count {
                let surface = create_texture(
                    &device.device,
                    request.coded_width,
                    request.coded_height,
                    format,
                    D3D11_USAGE_DEFAULT,
                    D3D11_BIND_DECODER,
                    0,
                )?;
                let view_desc = OutputViewDesc {
                    decode_profile: profile.guid,
                    view_dimension: VDOV_DIMENSION_TEXTURE2D,
                    array_slice: slice,
                };
                let mut view = std::ptr::null_mut();
                // SAFETY: the surface is a live decoder target and the out
                // parameter points to a writable slot.
                let hr = call!(
                    video_device,
                    7,
                    P => surface.0,
                    *const OutputViewDesc => &view_desc,
                    *mut P => &mut view
                );
                if hr < 0 || view.is_null() {
                    return Err(format!(
                        "the adapter refused a decoder output view (Windows {:08x})",
                        hr as u32
                    ));
                }
                surfaces.push(surface);
                views.push(Object(view));
            }
            Ok(Session {
                request: *request,
                device,
                video_context,
                decoder,
                surfaces,
                views,
                staging,
            })
        }

        pub fn request(&self) -> &DecodeRequest {
            &self.request
        }

        pub fn decode(
            &mut self,
            surface: u32,
            buffers: &[DecoderBuffer<'_>],
        ) -> Result<PlanarFrame, String> {
            let index = surface as usize;
            if index >= self.views.len() {
                return Err("the hardware decoder has no such surface".into());
            }
            self.begin_frame(index)?;
            let mut descs = Vec::with_capacity(buffers.len());
            let mut submitted = false;
            let mut failure: Option<String> = None;
            for buffer in buffers {
                let buffer_type = match buffer.kind {
                    BufferKind::PictureParameters => BUFFER_PICTURE_PARAMETERS,
                    BufferKind::InverseQuantizationMatrix => {
                        BUFFER_INVERSE_QUANTIZATION_MATRIX
                    }
                    BufferKind::Bitstream => BUFFER_BITSTREAM,
                    BufferKind::SliceControl => BUFFER_SLICE_CONTROL,
                };
                let mut size = 0u32;
                let mut data = std::ptr::null_mut();
                // SAFETY: the decoder is live and the out parameters point to
                // writable slots.
                let hr = call!(
                    self.video_context,
                    7,
                    P => self.decoder.0,
                    u32 => buffer_type,
                    *mut u32 => &mut size,
                    *mut P => &mut data
                );
                if hr < 0 || data.is_null() {
                    failure = Some(format!(
                        "the adapter refused a {:?} buffer (Windows {:08x})",
                        buffer.kind, hr as u32
                    ));
                    break;
                }
                if buffer.payload.len() > size as usize {
                    self.release_buffer(buffer_type);
                    failure = Some(format!(
                        "the adapter has no room for the {:?} buffer",
                        buffer.kind
                    ));
                    break;
                }
                // SAFETY: the driver handed out a buffer of the reported
                // size and the payload fits inside it.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        buffer.payload.as_ptr(),
                        data.cast::<u8>(),
                        buffer.payload.len(),
                    );
                }
                descs.push(BufferDesc {
                    buffer_type,
                    buffer_index: 0,
                    data_offset: 0,
                    data_size: buffer.payload.len() as u32,
                    first_mb_address: 0,
                    num_mbs_in_buffer: 0,
                    width: 0,
                    height: 0,
                    stride: 0,
                    reserved_bits: 0,
                    iv: std::ptr::null_mut(),
                    iv_size: 0,
                    partial_encryption: 0,
                    encrypted_beginning: 0,
                    encrypted_skip: 0,
                    encrypted_pattern: 0,
                });
                self.release_buffer(buffer_type);
            }
            if failure.is_none() {
                // SAFETY: the descriptions are live and the count matches the
                // slice that is passed.
                let hr = call!(
                    self.video_context,
                    11,
                    P => self.decoder.0,
                    u32 => descs.len() as u32,
                    *const BufferDesc => descs.as_ptr()
                );
                if hr < 0 {
                    failure = Some(format!(
                        "the adapter refused the compressed data (Windows {:08x})",
                        hr as u32
                    ));
                } else {
                    submitted = true;
                }
            }
            self.end_frame();
            if let Some(reason) = failure {
                return Err(reason);
            }
            if !submitted {
                return Err("the adapter decoded no picture".into());
            }
            self.read_back(index)
        }

        fn begin_frame(&mut self, surface: usize) -> Result<(), String> {
            for _ in 0..50 {
                // SAFETY: the decoder and the output view are live objects
                // and the key is absent.
                let hr = call!(
                    self.video_context,
                    9,
                    P => self.decoder.0,
                    P => self.views[surface].0,
                    u32 => 0,
                    CP => std::ptr::null()
                );
                if hr == E_PENDING {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                    continue;
                }
                if hr < 0 {
                    return Err(format!(
                        "the adapter could not start a picture (Windows {:08x})",
                        hr as u32
                    ));
                }
                return Ok(());
            }
            Err("the adapter stayed busy".into())
        }

        fn end_frame(&mut self) {
            // SAFETY: the decoder is a live object.
            let _ = call_void!(self.video_context, 10, P => self.decoder.0);
        }

        fn release_buffer(&self, buffer_type: u32) {
            // SAFETY: the decoder is a live object.
            let _ = call!(self.video_context, 8, P => self.decoder.0, u32 => buffer_type);
        }

        fn read_back(&mut self, surface: usize) -> Result<PlanarFrame, String> {
            // SAFETY: both surfaces are live and hold the same description.
            call_void!(
                self.device.context,
                47,
                P => self.staging.0,
                P => self.surfaces[surface].0
            );
            let mut mapped = std::ptr::null_mut();
            let mut pitch = 0u32;
            // SAFETY: the staging surface is live and the out parameters point
            // to writable slots.
            let hr = call!(
                self.device.context,
                14,
                P => self.staging.0,
                u32 => D3D11_MAP_READ,
                u32 => 0,
                *mut P => &mut mapped,
                *mut u32 => &mut pitch
            );
            if hr < 0 || mapped.is_null() {
                return Err(format!(
                    "the adapter would not hand back the picture (Windows {:08x})",
                    hr as u32
                ));
            }
            let stride = pitch as usize;
            let height = self.request.coded_height as usize;
            let planes = match self.request.pixel_format {
                PixelFormat::Nv12 => {
                    let bytes = stride
                        .checked_mul(height)
                        .and_then(|luma| luma.checked_add(stride.checked_mul(height / 2)?))
                        .ok_or("the picture size overflows")?;
                    // SAFETY: the driver mapped a surface of the reported
                    // size and the length is inside it.
                    let surface = unsafe {
                        std::slice::from_raw_parts(mapped.cast::<u8>(), bytes)
                    };
                    planar_from_nv12(surface, stride, self.request.crop)?
                }
                PixelFormat::P010 => {
                    let bytes = stride
                        .checked_mul(height)
                        .and_then(|luma| luma.checked_add(stride.checked_mul(height / 2)?))
                        .ok_or("the picture size overflows")?;
                    // SAFETY: the driver mapped a surface of the reported
                    // size and the length is inside it.
                    let surface = unsafe {
                        std::slice::from_raw_parts(mapped.cast::<u8>(), bytes)
                    };
                    planar_from_p010(surface, stride, self.request.crop)?
                }
            };
            // SAFETY: the staging surface is mapped and the pointer is the
            // one the driver handed out.
            unsafe {
                let table = *self.device.context.0.cast::<*const P>();
                let unmap: unsafe extern "system" fn(P, P, u32) =
                    std::mem::transmute(*table.add(15));
                unmap(self.device.context.0, self.staging.0, 0);
            }
            Ok(PlanarFrame {
                width: self.request.crop.width,
                height: self.request.crop.height,
                planes,
            })
        }
    }

    /// Choose the decoder configuration the adapter prefers.
    ///
    /// The adapter lists the ways it can decode a picture. A configuration
    /// that takes the raw bitstream keeps the parsing on the adapter, which
    /// is what makes the decode a hardware one, and one that asks for no
    /// encryption is preferred over one that asks for it.
    fn select_config(
        video_device: &Object,
        desc: &DecoderDesc,
        codec: VideoCodec,
    ) -> Result<DecoderConfig, String> {
        let mut count = 0u32;
        // SAFETY: the description is live and the out parameter points to a
        // writable slot.
        let hr = call!(
            video_device,
            14,
            *const DecoderDesc => desc,
            *mut u32 => &mut count
        );
        if hr < 0 {
            return Err("the adapter cannot describe its decoder configurations".into());
        }
        let mut best: Option<(u32, DecoderConfig)> = None;
        for index in 0..count {
            let mut config = DecoderConfig::default();
            // SAFETY: the description is live and the out parameter points to
            // a writable slot.
            let hr = call!(
                video_device,
                15,
                *const DecoderDesc => desc,
                u32 => index,
                *mut DecoderConfig => &mut config
            );
            if hr < 0 {
                continue;
            }
            let score = match config.bitstream_raw {
                1 => 1u32,
                2 if codec == VideoCodec::H264 => 2,
                _ => continue,
            };
            let score = if config.bitstream_encryption == Guid::from_u128(0) {
                score + 16
            } else {
                score
            };
            let better = best
                .as_ref()
                .map_or(true, |(top, _)| score > *top);
            if better {
                best = Some((score, config));
            }
        }
        best.map(|(_, config)| config)
            .ok_or_else(|| "the adapter offers no usable decoder configuration".to_owned())
    }

    /// Ask an object for another interface.
    fn query(object: &Object, iid: &Guid) -> Result<Object, String> {        let mut out = std::ptr::null_mut();
        // SAFETY: the object is live and the out parameter points to a
        // writable slot.
        let hr = call!(object, 0, *const Guid => iid, *mut P => &mut out);
        if hr < 0 || out.is_null() {
            return Err("the device offers no video decoder interface".into());
        }
        Ok(Object(out))
    }

    /// Create a texture.
    fn create_texture(
        device: &Object,
        width: u32,
        height: u32,
        format: u32,
        usage: u32,
        bind_flags: u32,
        cpu_access: u32,
    ) -> Result<Object, String> {
        let desc = TextureDesc {
            width,
            height,
            mip_levels: 1,
            array_size: 1,
            format,
            sample_count: 1,
            sample_quality: 0,
            usage,
            bind_flags,
            cpu_access_flags: cpu_access,
            misc_flags: 0,
        };
        let mut texture = std::ptr::null_mut();
        // SAFETY: the description is live and the out parameter points to a
        // writable slot.
        let hr = call!(
            device,
            5,
            *const TextureDesc => &desc,
            *mut P => &mut texture
        );
        if hr < 0 || texture.is_null() {
            return Err(format!(
                "the adapter refused a picture surface (Windows {:08x})",
                hr as u32
            ));
        }
        Ok(Object(texture))
    }

    /// Ask the adapter which decoder profiles it offers.
    pub fn probe() -> Capabilities {
        let device = match Device::open() {
            Ok(device) => device,
            Err(reason) => {
                return Capabilities {
                    available: false,
                    reason,
                    adapter: String::new(),
                    feature_level: 0,
                    profiles: Vec::new(),
                }
            }
        };
        let video_device = match query(&device.device, &IID_ID3D11_VIDEO_DEVICE) {
            Ok(video_device) => video_device,
            Err(reason) => {
                return Capabilities {
                    available: false,
                    reason,
                    adapter: device.adapter,
                    feature_level: device.feature_level,
                    profiles: Vec::new(),
                }
            }
        };
        // SAFETY: the video device is a live object.
        let count = unsafe {
            let table = *video_device.0.cast::<*const P>();
            let count: unsafe extern "system" fn(P) -> u32 = std::mem::transmute(*table.add(11));
            count(video_device.0)
        };
        let mut offered = Vec::new();
        for index in 0..count {
            let mut guid = Guid::from_u128(0);
            // SAFETY: the video device is live and the out parameter points
            // to a writable slot.
            let hr = call!(video_device, 12, u32 => index, *mut Guid => &mut guid);
            if hr < 0 {
                continue;
            }
            let Some(profile) = PROFILES.iter().find(|profile| profile.guid == guid) else {
                continue;
            };
            let mut nv12 = 0i32;
            let mut p010 = 0i32;
            // SAFETY: the profile identifier is live and the out parameters
            // point to writable slots.
            let hr = call!(
                video_device,
                13,
                *const Guid => &profile.guid,
                u32 => DXGI_FORMAT_NV12,
                *mut i32 => &mut nv12
            );
            if hr < 0 {
                nv12 = 0;
            }
            // SAFETY: the profile identifier is live and the out parameters
            // point to writable slots.
            let hr = call!(
                video_device,
                13,
                *const Guid => &profile.guid,
                u32 => DXGI_FORMAT_P010,
                *mut i32 => &mut p010
            );
            if hr < 0 {
                p010 = 0;
            }
            offered.push(ProfileSupport {
                profile: *profile,
                nv12: nv12 != 0,
                p010: p010 != 0,
            });
        }
        Capabilities {
            available: !offered.is_empty(),
            reason: if offered.is_empty() {
                "the adapter offers no video decoder profile".to_owned()
            } else {
                String::new()
            },
            adapter: device.adapter,
            feature_level: device.feature_level,
            profiles: offered,
        }
    }
}

/// The operating system side of the decoder on a platform without it.
#[cfg(not(target_os = "windows"))]
mod platform {
    use super::*;

    /// A decoder session that no platform can offer.
    pub struct Session {
        request: DecodeRequest,
    }

    impl Session {
        pub fn open(request: &DecodeRequest) -> Result<Session, String> {
            Err(format!(
                "hardware video decoding for {} is not available on {}",
                request.codec.label(),
                std::env::consts::OS
            ))
        }

        pub fn request(&self) -> &DecodeRequest {
            &self.request
        }

        pub fn decode(
            &mut self,
            _surface: u32,
            _buffers: &[DecoderBuffer<'_>],
        ) -> Result<PlanarFrame, String> {
            Err("hardware video decoding is not available on this platform".into())
        }
    }

    /// Report that this platform has no hardware video decoder.
    pub fn probe() -> Capabilities {
        Capabilities {
            available: false,
            reason: format!(
                "hardware video decoding is not available on {}",
                std::env::consts::OS
            ),
            adapter: String::new(),
            feature_level: 0,
            profiles: Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn crop(width: u32, height: u32) -> CropRect {
        CropRect {
            left: 0,
            top: 0,
            width,
            height,
        }
    }

    #[test]
    fn decoder_profiles_carry_the_documented_identifiers() {
        let h264 = profiles_for(VideoCodec::H264, BitDepth::Eight);
        assert_eq!(h264.len(), 2);
        assert_eq!(h264[0].guid, H264_VLD_NOFGT);
        assert_eq!(h264[1].guid, H264_VLD_FGT);
        let hevc = profiles_for(VideoCodec::Hevc, BitDepth::Ten);
        assert_eq!(hevc.len(), 1);
        assert_eq!(hevc[0].guid, HEVC_VLD_MAIN10);
        let av1 = profiles_for(VideoCodec::Av1, BitDepth::Eight);
        assert_eq!(av1.len(), 1);
        assert_eq!(av1[0].guid, AV1_VLD_PROFILE0);
        assert!(profiles_for(VideoCodec::Av1, BitDepth::Ten).len() == 1);
    }

    #[test]
    fn profile_identifiers_are_distinct() {
        let mut seen = Vec::new();
        for profile in decoder_profiles() {
            assert!(!seen.contains(&profile.guid), "duplicate profile");
            seen.push(profile.guid);
        }
        assert_eq!(seen.len(), decoder_profiles().len());
    }

    #[test]
    fn a_decode_request_is_checked_before_a_device_is_opened() {
        let good = DecodeRequest {
            codec: VideoCodec::H264,
            bit_depth: BitDepth::Eight,
            pixel_format: PixelFormat::Nv12,
            coded_width: 1920,
            coded_height: 1088,
            crop: crop(1920, 1080),
            surface_count: 4,
        };
        assert!(good.validate().is_ok());

        let odd = DecodeRequest {
            coded_width: 1919,
            ..good
        };
        assert!(odd.validate().is_err());

        let mismatched = DecodeRequest {
            pixel_format: PixelFormat::Nv12,
            bit_depth: BitDepth::Ten,
            ..good
        };
        assert!(mismatched.validate().is_err());

        let outside = DecodeRequest {
            crop: CropRect {
                left: 0,
                top: 0,
                width: 1920,
                height: 1200,
            },
            ..good
        };
        assert!(outside.validate().is_err());

        let odd_crop = DecodeRequest {
            crop: CropRect {
                left: 1,
                top: 0,
                width: 1918,
                height: 1080,
            },
            ..good
        };
        assert!(odd_crop.validate().is_err());

        let no_surface = DecodeRequest {
            surface_count: 0,
            ..good
        };
        assert!(no_surface.validate().is_err());

        let too_many_surfaces = DecodeRequest {
            surface_count: 64,
            ..good
        };
        assert!(too_many_surfaces.validate().is_err());
    }

    #[test]
    fn an_nv12_surface_becomes_planar_planes() {
        let width = 4usize;
        let height = 4usize;
        let stride = 8usize;
        let mut surface = vec![0u8; stride * height + stride * height / 2];
        for row in 0..height {
            for column in 0..width {
                surface[row * stride + column] = (row * 10 + column) as u8;
            }
        }
        for row in 0..height / 2 {
            for column in 0..width {
                surface[stride * height + row * stride + column] = (200 + column) as u8;
            }
        }
        let planes = planar_from_nv12(&surface, stride, crop(4, 4)).expect("planar");
        match planes {
            Planes::Eight { y, u, v } => {
                assert_eq!(y.len(), 16);
                assert_eq!(u.len(), 4);
                assert_eq!(v.len(), 4);
                assert_eq!(y[0], 0);
                assert_eq!(y[4], 10);
                assert_eq!(u[0], 200);
                assert_eq!(v[0], 201);
            }
            other => panic!("unexpected planes: {other:?}"),
        }
    }

    #[test]
    fn a_cropped_nv12_surface_keeps_its_stride() {
        let stride = 8usize;
        let height = 4usize;
        let mut surface = vec![0u8; stride * height + stride * height / 2];
        for row in 0..height {
            for column in 0..stride {
                surface[row * stride + column] = (row * 16 + column) as u8;
            }
        }
        let planes = planar_from_nv12(
            &surface,
            stride,
            CropRect {
                left: 2,
                top: 2,
                width: 4,
                height: 2,
            },
        )
        .expect("planar");
        match planes {
            Planes::Eight { y, u, v } => {
                assert_eq!(y.len(), 8);
                assert_eq!(u.len(), 2);
                assert_eq!(v.len(), 2);
                assert_eq!(y[0], 2 * 16 + 2);
                assert_eq!(y[4], 3 * 16 + 2);
            }
            other => panic!("unexpected planes: {other:?}"),
        }
    }

    #[test]
    fn a_p010_surface_becomes_ten_bit_planes() {
        let width = 2usize;
        let height = 2usize;
        let stride = 8usize;
        let mut surface = vec![0u8; stride * height + stride * height / 2];
        for row in 0..height {
            for column in 0..width {
                let value = (1000 + row * 10 + column) as u16;
                surface[row * stride + column * 2..row * stride + column * 2 + 2]
                    .copy_from_slice(&value.to_le_bytes());
            }
        }
        let planes = planar_from_p010(&surface, stride, crop(2, 2)).expect("planar");
        match planes {
            Planes::Ten { y, u, v } => {
                assert_eq!(y.len(), 4);
                assert_eq!(u.len(), 1);
                assert_eq!(v.len(), 1);
                assert_eq!(y[0], 1000);
                assert_eq!(y[1], 1001);
            }
            other => panic!("unexpected planes: {other:?}"),
        }
    }

    #[test]
    fn a_short_surface_is_refused() {
        assert!(planar_from_nv12(&[0u8; 3], 8, crop(4, 4)).is_err());
        assert!(planar_from_p010(&[0u8; 3], 8, crop(2, 2)).is_err());
    }

    #[test]
    fn the_platform_reports_what_it_can_decode() {
        let caps = probe();
        if cfg!(target_os = "windows") {
            // A host without a graphics stack reports the decoder as
            // missing, which is a truthful answer either way.
            assert_eq!(caps.available, !caps.profiles.is_empty());
            if !caps.available {
                assert!(!caps.reason.is_empty());
            }
        } else {
            assert!(!caps.available);
            assert!(!caps.reason.is_empty());
            assert!(caps.profiles.is_empty());
            assert!(caps.adapter.is_empty());
        }
    }
}
