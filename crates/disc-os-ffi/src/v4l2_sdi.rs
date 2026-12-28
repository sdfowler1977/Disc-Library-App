//! Pure-Rust Linux Video4Linux2 (V4L2) SDI capability probing and live capture.
//!
//! Uses standard Linux kernel `<linux/videodev2.h>` ioctl ABI directly with
//! zero external C libraries or third-party SDKs (R1). All `unsafe` FFI calls
//! stay isolated inside `disc-os-ffi` with explicit SAFETY invariants.
//!
//! Cross-platform ABI layout definitions, pixel format negotiation, capability
//! derivation, and V4L2 timecode decoding compile and run unit tests on every
//! operating system; live `/dev/video*` syscalls compile on Linux.

/// FourCC helper matching Linux `v4l2_fourcc(a, b, c, d)`.
pub const fn fourcc(code: &[u8; 4]) -> u32 {
    (code[0] as u32)
        | ((code[1] as u32) << 8)
        | ((code[2] as u32) << 16)
        | ((code[3] as u32) << 24)
}

// Standard V4L2 pixel format FourCCs for broadcast SDI and video capture.
pub const V4L2_PIX_FMT_V210: u32 = fourcc(b"v210");
pub const V4L2_PIX_FMT_Y210: u32 = fourcc(b"Y210");
pub const V4L2_PIX_FMT_Y212: u32 = fourcc(b"Y212");
pub const V4L2_PIX_FMT_R210: u32 = fourcc(b"r210");
pub const V4L2_PIX_FMT_UYVY: u32 = fourcc(b"UYVY");
pub const V4L2_PIX_FMT_YUYV: u32 = fourcc(b"YUYV");
pub const V4L2_PIX_FMT_ABGR32: u32 = fourcc(b"AR24");
pub const V4L2_PIX_FMT_XBGR32: u32 = fourcc(b"XR24");
pub const V4L2_PIX_FMT_BGRA32: u32 = fourcc(b"RA24");
pub const V4L2_PIX_FMT_BGR32: u32 = fourcc(b"BGR4");

// V4L2 capability bits (`<linux/videodev2.h>`).
pub const V4L2_CAP_VIDEO_CAPTURE: u32 = 0x0000_0001;
pub const V4L2_CAP_VIDEO_OUTPUT: u32 = 0x0000_0002;
pub const V4L2_CAP_VBI_CAPTURE: u32 = 0x0000_0010;
pub const V4L2_CAP_VBI_OUTPUT: u32 = 0x0000_0020;
pub const V4L2_CAP_SLICED_VBI_CAPTURE: u32 = 0x0000_0040;
pub const V4L2_CAP_SLICED_VBI_OUTPUT: u32 = 0x0000_0080;
pub const V4L2_CAP_VIDEO_CAPTURE_MPLANE: u32 = 0x0000_1000;
pub const V4L2_CAP_VIDEO_OUTPUT_MPLANE: u32 = 0x0000_2000;
pub const V4L2_CAP_META_CAPTURE: u32 = 0x0080_0000;
pub const V4L2_CAP_META_OUTPUT: u32 = 0x0800_0000;
pub const V4L2_CAP_READWRITE: u32 = 0x0100_0000;
pub const V4L2_CAP_STREAMING: u32 = 0x0400_0000;
pub const V4L2_CAP_DEVICE_CAPS: u32 = 0x8000_0000;

// V4L2 input capability flags.
pub const V4L2_IN_CAP_DV_TIMINGS: u32 = 0x0000_0002;
pub const V4L2_IN_CAP_STD: u32 = 0x0000_0004;

// V4L2 buffer types, memory modes, and flags.
pub const V4L2_BUF_TYPE_VIDEO_CAPTURE: u32 = 1;
pub const V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE: u32 = 9;
pub const V4L2_MEMORY_MMAP: u32 = 1;
pub const V4L2_BUF_FLAG_TIMECODE: u32 = 0x0000_0100;
pub const V4L2_BUF_FLAG_ERROR: u32 = 0x0000_0040;
pub const V4L2_TC_FLAG_DROPFRAME: u32 = 0x0001;

// V4L2 timecode types (`V4L2_TC_TYPE_*`).
pub const V4L2_TC_TYPE_24FPS: u32 = 1;
pub const V4L2_TC_TYPE_25FPS: u32 = 2;
pub const V4L2_TC_TYPE_30FPS: u32 = 3;
pub const V4L2_TC_TYPE_50FPS: u32 = 4;
pub const V4L2_TC_TYPE_60FPS: u32 = 5;

/// Wire pixel format negotiated with a V4L2 capture node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum V4l2CapturePixelFormat {
    Y212,
    V210,
    Y210,
    R210,
    Uyvy8,
    Yuyv8,
    Bgra8,
}

impl V4l2CapturePixelFormat {
    pub fn from_fourcc(fmt: u32) -> Option<Self> {
        match fmt {
            V4L2_PIX_FMT_Y212 => Some(Self::Y212),
            V4L2_PIX_FMT_V210 => Some(Self::V210),
            V4L2_PIX_FMT_Y210 => Some(Self::Y210),
            V4L2_PIX_FMT_R210 => Some(Self::R210),
            V4L2_PIX_FMT_UYVY => Some(Self::Uyvy8),
            V4L2_PIX_FMT_YUYV => Some(Self::Yuyv8),
            V4L2_PIX_FMT_ABGR32
            | V4L2_PIX_FMT_XBGR32
            | V4L2_PIX_FMT_BGRA32
            | V4L2_PIX_FMT_BGR32 => Some(Self::Bgra8),
            _ => None,
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Self::Y212 => "y212",
            Self::V210 => "v210",
            Self::Y210 => "y210",
            Self::R210 => "r210",
            Self::Uyvy8 => "uyvy8",
            Self::Yuyv8 => "yuyv8",
            Self::Bgra8 => "bgra8",
        }
    }

    pub fn is_10bit(self) -> bool {
        matches!(self, Self::Y212 | Self::V210 | Self::Y210 | Self::R210)
    }

    pub fn bit_depth(self) -> u8 {
        match self {
            Self::Y212 => 12,
            Self::V210 | Self::Y210 | Self::R210 => 10,
            Self::Uyvy8 | Self::Yuyv8 | Self::Bgra8 => 8,
        }
    }
}

/// Convert packed 8-bit 4:2:2 `YUYV` (`Y0 Cb0 Y1 Cr0`) to `UYVY` (`Cb0 Y0 Cr0 Y1`).
pub fn yuyv_to_uyvy(src: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len());
    for quad in src.chunks_exact(4) {
        out.extend_from_slice(&[quad[1], quad[0], quad[3], quad[2]]);
    }
    out
}

/// Hardware SMPTE timecode reported by V4L2 (`struct v4l2_timecode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct V4l2HardwareTimecode {
    pub hours: u8,
    pub minutes: u8,
    pub seconds: u8,
    pub frames: u8,
    pub drop_frame: bool,
    pub tc_type: u32,
    pub userbits: [u8; 4],
}

/// Exact `<linux/videodev2.h>` `struct v4l2_timecode` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RawV4l2Timecode {
    pub tc_type: u32,
    pub flags: u32,
    pub frames: u8,
    pub seconds: u8,
    pub minutes: u8,
    pub hours: u8,
    pub userbits: [u8; 4],
}

/// Decode a validated `RawV4l2Timecode` when `V4L2_BUF_FLAG_TIMECODE` is set.
pub fn parse_v4l2_timecode(buf_flags: u32, raw: &RawV4l2Timecode) -> Option<V4l2HardwareTimecode> {
    if buf_flags & V4L2_BUF_FLAG_TIMECODE == 0 {
        return None;
    }
    if raw.minutes > 59 || raw.seconds > 59 || raw.hours > 99 || raw.frames > 99 {
        return None;
    }
    Some(V4l2HardwareTimecode {
        hours: raw.hours,
        minutes: raw.minutes,
        seconds: raw.seconds,
        frames: raw.frames,
        drop_frame: (raw.flags & V4L2_TC_FLAG_DROPFRAME) != 0,
        tc_type: raw.tc_type,
        userbits: raw.userbits,
    })
}

/// Real queried V4L2 capabilities for one `/dev/video*` node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct V4l2DeviceCapabilities {
    pub node_path: String,
    pub driver: String,
    pub card: String,
    pub bus_info: String,
    pub device_caps: u32,
    pub input_caps: u32,
    pub pixel_fourccs: Vec<u32>,
    pub supported_pixel_formats: Vec<String>,
    pub supports_capture: bool,
    pub supports_10bit: bool,
    pub supports_alpha_format: bool,
    pub supports_dv_timings: bool,
    pub timecode_in: bool,
    pub timecode_out: bool,
    pub is_sdi_capable: bool,
}

/// Format a V4L2 FourCC as an ASCII label.
pub fn fourcc_label(fmt: u32) -> String {
    let bytes = fmt.to_le_bytes();
    match fmt {
        V4L2_PIX_FMT_Y212 => "y212".to_owned(),
        V4L2_PIX_FMT_V210 => "v210".to_owned(),
        V4L2_PIX_FMT_Y210 => "y210".to_owned(),
        V4L2_PIX_FMT_R210 => "r210".to_owned(),
        V4L2_PIX_FMT_UYVY => "uyvy8".to_owned(),
        V4L2_PIX_FMT_YUYV => "yuyv8".to_owned(),
        V4L2_PIX_FMT_ABGR32 | V4L2_PIX_FMT_XBGR32 | V4L2_PIX_FMT_BGRA32 | V4L2_PIX_FMT_BGR32 => {
            "bgra8".to_owned()
        }
        _ => bytes
            .iter()
            .map(|&b| {
                if b.is_ascii_graphic() {
                    b as char
                } else {
                    '?'
                }
            })
            .collect(),
    }
}

/// Derive truthful SDI capability flags from actual queried V4L2 kernel caps,
/// enumerated pixel formats, and input capability flags (never fabricated).
pub fn derive_v4l2_capabilities(
    node_path: String,
    driver: String,
    card: String,
    bus_info: String,
    device_caps: u32,
    input_caps: u32,
    pixel_fourccs: Vec<u32>,
    name_indicates_sdi: bool,
) -> V4l2DeviceCapabilities {
    let supports_capture = (device_caps
        & (V4L2_CAP_VIDEO_CAPTURE | V4L2_CAP_VIDEO_CAPTURE_MPLANE))
        != 0;
    let supports_streaming_or_rw =
        (device_caps & (V4L2_CAP_STREAMING | V4L2_CAP_READWRITE)) != 0;
    let supports_10bit = pixel_fourccs.iter().any(|&f| {
        matches!(
            f,
            V4L2_PIX_FMT_Y212 | V4L2_PIX_FMT_V210 | V4L2_PIX_FMT_Y210 | V4L2_PIX_FMT_R210
        )
    });
    let supports_alpha_format = pixel_fourccs
        .iter()
        .any(|&f| matches!(f, V4L2_PIX_FMT_ABGR32 | V4L2_PIX_FMT_BGRA32));
    let supports_dv_timings = (input_caps & V4L2_IN_CAP_DV_TIMINGS) != 0;
    let has_vbi_or_meta_in = (device_caps
        & (V4L2_CAP_VBI_CAPTURE | V4L2_CAP_SLICED_VBI_CAPTURE | V4L2_CAP_META_CAPTURE))
        != 0;
    let has_video_out =
        (device_caps & (V4L2_CAP_VIDEO_OUTPUT | V4L2_CAP_VIDEO_OUTPUT_MPLANE)) != 0;
    let has_vbi_or_meta_out = (device_caps
        & (V4L2_CAP_VBI_OUTPUT | V4L2_CAP_SLICED_VBI_OUTPUT | V4L2_CAP_META_OUTPUT))
        != 0;

    // Report timecode_in only when the driver actually exposes VBI/ANC/metadata
    // capture or DV timings input capability; report timecode_out only on
    // output-capable devices with VBI/metadata output support.
    let timecode_in = supports_capture && (has_vbi_or_meta_in || supports_dv_timings);
    let timecode_out = has_video_out && has_vbi_or_meta_out;

    let mut supported_pixel_formats = Vec::new();
    for &f in &pixel_fourccs {
        let label = fourcc_label(f);
        if !supported_pixel_formats.contains(&label) {
            supported_pixel_formats.push(label);
        }
    }

    let card_lower = card.to_ascii_lowercase();
    let driver_lower = driver.to_ascii_lowercase();
    let is_virtual = card_lower.contains("virtual")
        || card_lower.contains("loopback")
        || driver_lower.contains("v4l2loopback");

    let is_sdi_capable = supports_capture
        && supports_streaming_or_rw
        && !is_virtual
        && (name_indicates_sdi || supports_10bit || supports_dv_timings);

    V4l2DeviceCapabilities {
        node_path,
        driver,
        card,
        bus_info,
        device_caps,
        input_caps,
        pixel_fourccs,
        supported_pixel_formats,
        supports_capture: supports_capture && supports_streaming_or_rw,
        supports_10bit,
        supports_alpha_format,
        supports_dv_timings,
        timecode_in,
        timecode_out,
        is_sdi_capable,
    }
}

/// Ordered V4L2 pixel format preference list for broadcast SDI capture:
/// 12-bit `Y212` and 10-bit `v210`/`Y210`/`r210` first to preserve full
/// high-bit-depth precision end to end (R7), then 8-bit 4:2:2 `UYVY`/`YUYV`,
/// then 32-bit `BGRA`.
pub const PREFERRED_V4L2_FORMATS: [u32; 10] = [
    V4L2_PIX_FMT_Y212,
    V4L2_PIX_FMT_V210,
    V4L2_PIX_FMT_Y210,
    V4L2_PIX_FMT_R210,
    V4L2_PIX_FMT_UYVY,
    V4L2_PIX_FMT_YUYV,
    V4L2_PIX_FMT_ABGR32,
    V4L2_PIX_FMT_XBGR32,
    V4L2_PIX_FMT_BGRA32,
    V4L2_PIX_FMT_BGR32,
];

/// One frame returned by [`V4l2SdiCapture::read_frame`].
#[derive(Clone, Debug)]
pub struct V4l2CapturedFrame {
    pub pts_us: u64,
    pub sequence: u32,
    pub width: u32,
    pub height: u32,
    pub bytes_per_line: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub pixel_format: V4l2CapturePixelFormat,
    pub data: Vec<u8>,
    pub timecode: Option<V4l2HardwareTimecode>,
}

// Linux `<asm-generic/ioctl.h>` encoding (identical on x86_64 and aarch64).
pub const fn linux_ioc(dir: u32, ty: u8, nr: u8, size: usize) -> usize {
    ((dir as usize) << 30)
        | ((size & 0x3FFF) << 16)
        | ((ty as usize) << 8)
        | (nr as usize)
}
pub const IOC_WRITE: u32 = 1;
pub const IOC_READ: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RawV4l2Capability {
    pub driver: [u8; 16],
    pub card: [u8; 32],
    pub bus_info: [u8; 32],
    pub version: u32,
    pub capabilities: u32,
    pub device_caps: u32,
    pub reserved: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RawV4l2FmtDesc {
    pub index: u32,
    pub buf_type: u32,
    pub flags: u32,
    pub description: [u8; 32],
    pub pixelformat: u32,
    pub mbus_code: u32,
    pub reserved: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RawV4l2PixFormat {
    pub width: u32,
    pub height: u32,
    pub pixelformat: u32,
    pub field: u32,
    pub bytesperline: u32,
    pub sizeimage: u32,
    pub colorspace: u32,
    pub priv_: u32,
    pub flags: u32,
    pub ycbcr_enc: u32,
    pub quantization: u32,
    pub xfer_func: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RawV4l2Format {
    pub buf_type: u32,
    pub _pad: u32,
    pub fmt_raw: [u8; 200],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RawV4l2RequestBuffers {
    pub count: u32,
    pub buf_type: u32,
    pub memory: u32,
    pub capabilities: u32,
    pub flags: u8,
    pub reserved: [u8; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct RawTimeval64 {
    pub tv_sec: i64,
    pub tv_usec: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RawV4l2Buffer {
    pub index: u32,
    pub buf_type: u32,
    pub bytesused: u32,
    pub flags: u32,
    pub field: u32,
    pub _pad0: u32,
    pub timestamp: RawTimeval64,
    pub timecode: RawV4l2Timecode,
    pub sequence: u32,
    pub memory: u32,
    pub m_offset: u64,
    pub length: u32,
    pub reserved2: u32,
    pub request_fd: i32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RawV4l2Fract {
    pub numerator: u32,
    pub denominator: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RawV4l2CaptureParm {
    pub capability: u32,
    pub capturemode: u32,
    pub timeperframe: RawV4l2Fract,
    pub extendedmode: u32,
    pub readbuffers: u32,
    pub reserved: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RawV4l2StreamParm {
    pub buf_type: u32,
    pub parm_raw: [u8; 200],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RawV4l2Input {
    pub index: u32,
    pub name: [u8; 32],
    pub input_type: u32,
    pub audioset: u32,
    pub tuner: u32,
    pub std: u64,
    pub status: u32,
    pub capabilities: u32,
    pub reserved: [u32; 3],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct RawV4l2BtTimings {
    pub width: u32,
    pub height: u32,
    pub interlaced: u32,
    pub polarities: u32,
    pub pixelclock: u64,
    pub hfrontporch: u32,
    pub hsync: u32,
    pub hbackporch: u32,
    pub vfrontporch: u32,
    pub vsync: u32,
    pub vbackporch: u32,
    pub il_vfrontporch: u32,
    pub il_vsync: u32,
    pub il_vbackporch: u32,
    pub standards: u32,
    pub flags: u32,
    pub picture_aspect: RawV4l2Fract,
    pub cea861_vic: u8,
    pub hdmi_vic: u8,
    pub reserved: [u8; 46],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct RawV4l2DvTimings {
    pub timings_type: u32,
    pub bt: RawV4l2BtTimings,
    pub _union_tail: [u8; 4],
}

pub const VIDIOC_QUERYCAP: usize =
    linux_ioc(IOC_READ, b'V', 0, std::mem::size_of::<RawV4l2Capability>());
pub const VIDIOC_ENUM_FMT: usize =
    linux_ioc(IOC_READ | IOC_WRITE, b'V', 2, std::mem::size_of::<RawV4l2FmtDesc>());
pub const VIDIOC_G_FMT: usize =
    linux_ioc(IOC_READ | IOC_WRITE, b'V', 4, std::mem::size_of::<RawV4l2Format>());
pub const VIDIOC_S_FMT: usize =
    linux_ioc(IOC_READ | IOC_WRITE, b'V', 5, std::mem::size_of::<RawV4l2Format>());
pub const VIDIOC_REQBUFS: usize = linux_ioc(
    IOC_READ | IOC_WRITE,
    b'V',
    8,
    std::mem::size_of::<RawV4l2RequestBuffers>(),
);
pub const VIDIOC_QUERYBUF: usize =
    linux_ioc(IOC_READ | IOC_WRITE, b'V', 9, std::mem::size_of::<RawV4l2Buffer>());
pub const VIDIOC_QBUF: usize =
    linux_ioc(IOC_READ | IOC_WRITE, b'V', 15, std::mem::size_of::<RawV4l2Buffer>());
pub const VIDIOC_DQBUF: usize =
    linux_ioc(IOC_READ | IOC_WRITE, b'V', 17, std::mem::size_of::<RawV4l2Buffer>());
pub const VIDIOC_STREAMON: usize = linux_ioc(IOC_WRITE, b'V', 18, std::mem::size_of::<i32>());
pub const VIDIOC_STREAMOFF: usize = linux_ioc(IOC_WRITE, b'V', 19, std::mem::size_of::<i32>());
pub const VIDIOC_G_PARM: usize = linux_ioc(
    IOC_READ | IOC_WRITE,
    b'V',
    21,
    std::mem::size_of::<RawV4l2StreamParm>(),
);
pub const VIDIOC_S_PARM: usize = linux_ioc(
    IOC_READ | IOC_WRITE,
    b'V',
    22,
    std::mem::size_of::<RawV4l2StreamParm>(),
);
pub const VIDIOC_ENUMINPUT: usize =
    linux_ioc(IOC_READ | IOC_WRITE, b'V', 26, std::mem::size_of::<RawV4l2Input>());
pub const VIDIOC_G_INPUT: usize = linux_ioc(IOC_READ, b'V', 38, std::mem::size_of::<i32>());
pub const VIDIOC_G_DV_TIMINGS: usize = linux_ioc(
    IOC_READ | IOC_WRITE,
    b'V',
    88,
    std::mem::size_of::<RawV4l2DvTimings>(),
);
pub const VIDIOC_QUERY_DV_TIMINGS: usize =
    linux_ioc(IOC_READ, b'V', 99, std::mem::size_of::<RawV4l2DvTimings>());

/// Compute integer/rational frame rate from `RawV4l2BtTimings` when
/// `VIDIOC_QUERY_DV_TIMINGS` / `VIDIOC_G_DV_TIMINGS` reports a valid pixel clock.
pub fn fps_from_dv_timings(bt: &RawV4l2BtTimings) -> Option<(u32, u32)> {
    let width = bt.width;
    let height = bt.height;
    let interlaced = bt.interlaced;
    let pixelclock = bt.pixelclock;
    let hfrontporch = bt.hfrontporch;
    let hsync = bt.hsync;
    let hbackporch = bt.hbackporch;
    let vfrontporch = bt.vfrontporch;
    let vsync = bt.vsync;
    let vbackporch = bt.vbackporch;
    let il_vfrontporch = bt.il_vfrontporch;
    let il_vsync = bt.il_vsync;
    let il_vbackporch = bt.il_vbackporch;
    let h_total = u64::from(width)
        .checked_add(u64::from(hfrontporch))?
        .checked_add(u64::from(hsync))?
        .checked_add(u64::from(hbackporch))?;
    let mut v_total = u64::from(height)
        .checked_add(u64::from(vfrontporch))?
        .checked_add(u64::from(vsync))?
        .checked_add(u64::from(vbackporch))?;
    if interlaced != 0 {
        v_total = v_total
            .checked_add(u64::from(il_vfrontporch))?
            .checked_add(u64::from(il_vsync))?
            .checked_add(u64::from(il_vbackporch))?;
    }
    let pixels_per_frame = h_total.checked_mul(v_total)?;
    if pixels_per_frame == 0 || pixelclock == 0 {
        return None;
    }
    let rate = pixelclock as f64 / pixels_per_frame as f64;
    if !rate.is_finite() || rate <= 0.5 {
        return None;
    }
    // Snap standard NTSC 1000/1001 rates precisely.
    for (num, den) in [
        (24_000u32, 1_001u32),
        (30_000, 1_001),
        (60_000, 1_001),
        (24, 1),
        (25, 1),
        (30, 1),
        (50, 1),
        (60, 1),
    ] {
        let target = f64::from(num) / f64::from(den);
        if (rate - target).abs() < 0.02 {
            return Some((num, den));
        }
    }
    Some((rate.round().max(1.0) as u32, 1))
}

#[cfg(target_os = "linux")]
mod linux_impl {
    use super::*;
    use std::ffi::{c_char, c_int, c_ulong, c_void, CString};
    use std::ptr::null_mut;

    const O_RDWR: c_int = 2;
    const O_NONBLOCK: c_int = 0x800;
    const PROT_READ: c_int = 1;
    const PROT_WRITE: c_int = 2;
    const MAP_SHARED: c_int = 1;
    const MAP_FAILED: *mut c_void = !0usize as *mut c_void;
    const EINTR: i32 = 4;
    const EAGAIN: i32 = 11;

    extern "C" {
        fn open(path: *const c_char, oflag: c_int, ...) -> c_int;
        fn close(fd: c_int) -> c_int;
        fn read(fd: c_int, buf: *mut c_void, count: usize) -> isize;
        fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, length: usize) -> c_int;
    }

    fn cstr_trim(buf: &[u8]) -> String {
        let len = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        String::from_utf8_lossy(&buf[..len]).trim().to_owned()
    }

    fn xioctl<T>(fd: c_int, request: usize, arg: &mut T) -> Result<(), i32> {
        loop {
            // SAFETY: `fd` is a valid open V4L2 descriptor and `arg` points to
            // a properly sized, aligned kernel ioctl struct for `request`.
            let rc = unsafe { ioctl(fd, request as c_ulong, arg as *mut T) };
            if rc == 0 {
                return Ok(());
            }
            let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(-1);
            if err != EINTR {
                return Err(err);
            }
        }
    }

    fn read_pix_format(fmt: &RawV4l2Format) -> RawV4l2PixFormat {
        // SAFETY: `RawV4l2PixFormat` is 48 bytes <= 200 bytes in `fmt_raw` and
        // contains only plain u32 fields with no invalid bit patterns.
        unsafe { std::ptr::read_unaligned(fmt.fmt_raw.as_ptr().cast::<RawV4l2PixFormat>()) }
    }

    fn write_pix_format(fmt: &mut RawV4l2Format, pix: &RawV4l2PixFormat) {
        // SAFETY: `RawV4l2PixFormat` is 48 bytes <= 200 bytes in `fmt_raw`.
        unsafe {
            std::ptr::write_unaligned(fmt.fmt_raw.as_mut_ptr().cast::<RawV4l2PixFormat>(), *pix);
        }
    }

    fn read_capture_parm(parm: &RawV4l2StreamParm) -> RawV4l2CaptureParm {
        // SAFETY: `RawV4l2CaptureParm` is 36 bytes <= 200 bytes in `parm_raw`.
        unsafe { std::ptr::read_unaligned(parm.parm_raw.as_ptr().cast::<RawV4l2CaptureParm>()) }
    }

    fn write_capture_parm(parm: &mut RawV4l2StreamParm, cap: &RawV4l2CaptureParm) {
        // SAFETY: `RawV4l2CaptureParm` is 36 bytes <= 200 bytes in `parm_raw`.
        unsafe {
            std::ptr::write_unaligned(parm.parm_raw.as_mut_ptr().cast::<RawV4l2CaptureParm>(), *cap);
        }
    }

    /// Query real V4L2 capabilities of `/dev/video*` via kernel ioctls.
    pub fn probe_v4l2_device(
        node_path: &str,
        name_indicates_sdi: bool,
    ) -> Result<V4l2DeviceCapabilities, String> {
        let c_path = CString::new(node_path)
            .map_err(|_| format!("Invalid V4L2 device path '{node_path}'"))?;
        // SAFETY: `c_path` is a valid NUL-terminated path.
        let fd = unsafe { open(c_path.as_ptr(), O_RDWR | O_NONBLOCK) };
        if fd < 0 {
            let err = std::io::Error::last_os_error();
            return Err(format!("Cannot open V4L2 device '{node_path}': {err}"));
        }
        let result = probe_open_fd(fd, node_path, name_indicates_sdi);
        // SAFETY: `fd` was opened above and is closed exactly once.
        unsafe { close(fd) };
        result
    }

    fn probe_open_fd(
        fd: c_int,
        node_path: &str,
        name_indicates_sdi: bool,
    ) -> Result<V4l2DeviceCapabilities, String> {
        let mut cap = RawV4l2Capability {
            driver: [0; 16],
            card: [0; 32],
            bus_info: [0; 32],
            version: 0,
            capabilities: 0,
            device_caps: 0,
            reserved: [0; 3],
        };
        xioctl(fd, VIDIOC_QUERYCAP, &mut cap).map_err(|e| {
            format!("VIDIOC_QUERYCAP failed on '{node_path}': os error {e}")
        })?;
        let effective_caps = if (cap.capabilities & V4L2_CAP_DEVICE_CAPS) != 0 {
            cap.device_caps
        } else {
            cap.capabilities
        };

        let mut pixel_fourccs = Vec::new();
        for buf_type in [
            V4L2_BUF_TYPE_VIDEO_CAPTURE,
            V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE,
        ] {
            for index in 0..64u32 {
                let mut desc = RawV4l2FmtDesc {
                    index,
                    buf_type,
                    flags: 0,
                    description: [0; 32],
                    pixelformat: 0,
                    mbus_code: 0,
                    reserved: [0; 3],
                };
                if xioctl(fd, VIDIOC_ENUM_FMT, &mut desc).is_err() {
                    break;
                }
                if desc.pixelformat != 0 && !pixel_fourccs.contains(&desc.pixelformat) {
                    pixel_fourccs.push(desc.pixelformat);
                }
            }
        }

        let mut input_caps = 0u32;
        let mut active_input: i32 = 0;
        let _ = xioctl(fd, VIDIOC_G_INPUT, &mut active_input);
        let mut inp = RawV4l2Input {
            index: active_input.max(0) as u32,
            name: [0; 32],
            input_type: 0,
            audioset: 0,
            tuner: 0,
            std: 0,
            status: 0,
            capabilities: 0,
            reserved: [0; 3],
        };
        if xioctl(fd, VIDIOC_ENUMINPUT, &mut inp).is_ok() {
            input_caps = inp.capabilities;
        }

        Ok(derive_v4l2_capabilities(
            node_path.to_owned(),
            cstr_trim(&cap.driver),
            cstr_trim(&cap.card),
            cstr_trim(&cap.bus_info),
            effective_caps,
            input_caps,
            pixel_fourccs,
            name_indicates_sdi,
        ))
    }

    struct MappedBuffer {
        ptr: *mut c_void,
        len: usize,
    }

    enum CaptureIoMode {
        Mmap {
            buffers: Vec<MappedBuffer>,
            streaming: bool,
        },
        ReadWrite {
            scratch: Vec<u8>,
        },
    }

    /// Live Linux V4L2 capture stream for broadcast SDI inputs.
    pub struct V4l2SdiCapture {
        fd: c_int,
        node_path: String,
        width: u32,
        height: u32,
        bytes_per_line: u32,
        size_image: u32,
        fps: (u32, u32),
        pixel_format: V4l2CapturePixelFormat,
        io_mode: CaptureIoMode,
        sequence: u32,
    }

    // SAFETY: `V4l2SdiCapture` owns its kernel fd and mmap mappings exclusively;
    // accessing it requires `&mut self`, so moving it across threads is safe.
    unsafe impl Send for V4l2SdiCapture {}

    impl V4l2SdiCapture {
        /// Open a Linux V4L2 capture node and negotiate the highest-precision
        /// broadcast format supported (preferring 10-bit `v210`, then `UYVY`,
        /// `YUYV`, and `BGRA`).
        pub fn open(
            node_path: &str,
            requested_size: Option<(u32, u32)>,
            requested_fps: Option<(u32, u32)>,
            buffer_count: u32,
        ) -> Result<Self, String> {
            let c_path = CString::new(node_path)
                .map_err(|_| format!("Invalid V4L2 device path '{node_path}'"))?;
            // SAFETY: `c_path` is a valid NUL-terminated path.
            let fd = unsafe { open(c_path.as_ptr(), O_RDWR | O_NONBLOCK) };
            if fd < 0 {
                let err = std::io::Error::last_os_error();
                return Err(format!("Cannot open V4L2 SDI device '{node_path}': {err}"));
            }
            match Self::init_open(fd, node_path, requested_size, requested_fps, buffer_count) {
                Ok(cap) => Ok(cap),
                Err(err) => {
                    // SAFETY: `fd` was opened above and is not owned by a live struct.
                    unsafe { close(fd) };
                    Err(err)
                }
            }
        }

        fn init_open(
            fd: c_int,
            node_path: &str,
            requested_size: Option<(u32, u32)>,
            requested_fps: Option<(u32, u32)>,
            buffer_count: u32,
        ) -> Result<Self, String> {
            let caps = probe_open_fd(fd, node_path, true)?;
            if (caps.device_caps & V4L2_CAP_VIDEO_CAPTURE) == 0 {
                return Err(format!(
                    "V4L2 device '{node_path}' does not support single-planar video capture (caps 0x{:08x})",
                    caps.device_caps
                ));
            }
            let can_mmap = (caps.device_caps & V4L2_CAP_STREAMING) != 0;
            let can_rw = (caps.device_caps & V4L2_CAP_READWRITE) != 0;
            if !can_mmap && !can_rw {
                return Err(format!(
                    "V4L2 device '{node_path}' exposes neither streaming MMAP nor read/write I/O"
                ));
            }

            // Read current format first so unspecified dimensions keep hardware signal geometry.
            let mut cur_fmt = RawV4l2Format {
                buf_type: V4L2_BUF_TYPE_VIDEO_CAPTURE,
                _pad: 0,
                fmt_raw: [0; 200],
            };
            let _ = xioctl(fd, VIDIOC_G_FMT, &mut cur_fmt);
            let cur_pix = read_pix_format(&cur_fmt);

            // Negotiate preferred pixel format: prefer 10-bit v210, then UYVY/YUYV/BGRA.
            let mut negotiated: Option<(RawV4l2PixFormat, V4l2CapturePixelFormat)> = None;
            let mut candidates: Vec<u32> = Vec::new();
            for &pref in &PREFERRED_V4L2_FORMATS {
                if caps.pixel_fourccs.is_empty() || caps.pixel_fourccs.contains(&pref) {
                    candidates.push(pref);
                }
            }
            if candidates.is_empty() {
                candidates.extend_from_slice(&PREFERRED_V4L2_FORMATS);
            }
            for fourcc_code in candidates {
                let mut try_fmt = RawV4l2Format {
                    buf_type: V4L2_BUF_TYPE_VIDEO_CAPTURE,
                    _pad: 0,
                    fmt_raw: [0; 200],
                };
                let mut pix = cur_pix;
                if let Some((w, h)) = requested_size {
                    pix.width = w;
                    pix.height = h;
                } else if pix.width < 2 || pix.height < 2 {
                    pix.width = 1920;
                    pix.height = 1080;
                }
                pix.pixelformat = fourcc_code;
                pix.bytesperline = 0;
                pix.sizeimage = 0;
                write_pix_format(&mut try_fmt, &pix);
                if xioctl(fd, VIDIOC_S_FMT, &mut try_fmt).is_ok() {
                    let actual = read_pix_format(&try_fmt);
                    if let Some(parsed) = V4l2CapturePixelFormat::from_fourcc(actual.pixelformat) {
                        if actual.width >= 2 && actual.height >= 2 {
                            negotiated = Some((actual, parsed));
                            break;
                        }
                    }
                }
            }
            let (pix, pixel_format) = negotiated.ok_or_else(|| {
                format!(
                    "V4L2 device '{node_path}' could not negotiate a supported SDI pixel format (supported: {:?})",
                    caps.supported_pixel_formats
                )
            })?;

            // Configure / query actual frame rate via VIDIOC_S_PARM / VIDIOC_G_PARM / DV timings.
            let mut fps = requested_fps.unwrap_or((30, 1));
            if let Some((req_num, req_den)) = requested_fps {
                let mut parm = RawV4l2StreamParm {
                    buf_type: V4L2_BUF_TYPE_VIDEO_CAPTURE,
                    parm_raw: [0; 200],
                };
                if xioctl(fd, VIDIOC_G_PARM, &mut parm).is_ok() {
                    let mut cp = read_capture_parm(&parm);
                    cp.timeperframe = RawV4l2Fract {
                        numerator: req_den,
                        denominator: req_num,
                    };
                    write_capture_parm(&mut parm, &cp);
                    let _ = xioctl(fd, VIDIOC_S_PARM, &mut parm);
                }
            }
            let mut dv = RawV4l2DvTimings {
                timings_type: 0,
                bt: RawV4l2BtTimings {
                    width: 0,
                    height: 0,
                    interlaced: 0,
                    polarities: 0,
                    pixelclock: 0,
                    hfrontporch: 0,
                    hsync: 0,
                    hbackporch: 0,
                    vfrontporch: 0,
                    vsync: 0,
                    vbackporch: 0,
                    il_vfrontporch: 0,
                    il_vsync: 0,
                    il_vbackporch: 0,
                    standards: 0,
                    flags: 0,
                    picture_aspect: RawV4l2Fract {
                        numerator: 0,
                        denominator: 0,
                    },
                    cea861_vic: 0,
                    hdmi_vic: 0,
                    reserved: [0; 46],
                },
                _union_tail: [0; 4],
            };
            if xioctl(fd, VIDIOC_QUERY_DV_TIMINGS, &mut dv).is_ok()
                || xioctl(fd, VIDIOC_G_DV_TIMINGS, &mut dv).is_ok()
            {
                let bt = dv.bt;
                if let Some(dv_fps) = fps_from_dv_timings(&bt) {
                    fps = dv_fps;
                }
            } else {
                let mut parm = RawV4l2StreamParm {
                    buf_type: V4L2_BUF_TYPE_VIDEO_CAPTURE,
                    parm_raw: [0; 200],
                };
                if xioctl(fd, VIDIOC_G_PARM, &mut parm).is_ok() {
                    let cp = read_capture_parm(&parm);
                    if cp.timeperframe.numerator > 0 && cp.timeperframe.denominator > 0 {
                        fps = (cp.timeperframe.denominator, cp.timeperframe.numerator);
                    }
                }
            }

            let io_mode = if can_mmap {
                let mut req = RawV4l2RequestBuffers {
                    count: buffer_count.max(2),
                    buf_type: V4L2_BUF_TYPE_VIDEO_CAPTURE,
                    memory: V4L2_MEMORY_MMAP,
                    capabilities: 0,
                    flags: 0,
                    reserved: [0; 3],
                };
                xioctl(fd, VIDIOC_REQBUFS, &mut req).map_err(|e| {
                    format!("VIDIOC_REQBUFS failed on '{node_path}': os error {e}")
                })?;
                if req.count == 0 {
                    return Err(format!("V4L2 device '{node_path}' allocated zero MMAP buffers"));
                }
                let mut buffers = Vec::with_capacity(req.count as usize);
                for index in 0..req.count {
                    let mut buf = zero_v4l2_buffer(index);
                    if let Err(e) = xioctl(fd, VIDIOC_QUERYBUF, &mut buf) {
                        unmap_all(&mut buffers);
                        return Err(format!(
                            "VIDIOC_QUERYBUF({index}) failed on '{node_path}': os error {e}"
                        ));
                    }
                    // SAFETY: offset and length came directly from VIDIOC_QUERYBUF on this live fd.
                    let ptr = unsafe {
                        mmap(
                            null_mut(),
                            buf.length as usize,
                            PROT_READ | PROT_WRITE,
                            MAP_SHARED,
                            fd,
                            buf.m_offset as i64,
                        )
                    };
                    if ptr == MAP_FAILED || ptr.is_null() {
                        unmap_all(&mut buffers);
                        return Err(format!("mmap({index}) failed on V4L2 device '{node_path}'"));
                    }
                    buffers.push(MappedBuffer {
                        ptr,
                        len: buf.length as usize,
                    });
                    let mut qbuf = zero_v4l2_buffer(index);
                    if let Err(e) = xioctl(fd, VIDIOC_QBUF, &mut qbuf) {
                        unmap_all(&mut buffers);
                        return Err(format!(
                            "VIDIOC_QBUF({index}) failed on '{node_path}': os error {e}"
                        ));
                    }
                }
                let mut buf_type = V4L2_BUF_TYPE_VIDEO_CAPTURE as i32;
                if let Err(e) = xioctl(fd, VIDIOC_STREAMON, &mut buf_type) {
                    unmap_all(&mut buffers);
                    return Err(format!(
                        "VIDIOC_STREAMON failed on '{node_path}': os error {e}"
                    ));
                }
                CaptureIoMode::Mmap {
                    buffers,
                    streaming: true,
                }
            } else {
                let sz = pix.sizeimage.max(pix.width * pix.height * 4) as usize;
                CaptureIoMode::ReadWrite {
                    scratch: vec![0u8; sz],
                }
            };

            Ok(Self {
                fd,
                node_path: node_path.to_owned(),
                width: pix.width,
                height: pix.height,
                bytes_per_line: pix.bytesperline,
                size_image: pix.sizeimage,
                fps,
                pixel_format,
                io_mode,
                sequence: 0,
            })
        }

        pub fn width(&self) -> u32 {
            self.width
        }

        pub fn height(&self) -> u32 {
            self.height
        }

        pub fn fps(&self) -> (u32, u32) {
            self.fps
        }

        pub fn pixel_format(&self) -> V4l2CapturePixelFormat {
            self.pixel_format
        }

        pub fn read_frame(&mut self, timeout_ms: i32) -> Result<Option<V4l2CapturedFrame>, String> {
            let ready = crate::wayland_client::poll_fd(self.fd, timeout_ms.max(1));
            if ready < 0 {
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() == Some(EINTR) {
                    return Ok(None);
                }
                return Err(format!("V4L2 poll failed on '{}': {err}", self.node_path));
            }
            if ready == 0 {
                return Ok(None);
            }

            match &mut self.io_mode {
                CaptureIoMode::Mmap { buffers, .. } => {
                    let mut buf = zero_v4l2_buffer(0);
                    match xioctl(self.fd, VIDIOC_DQBUF, &mut buf) {
                        Ok(()) => {}
                        Err(e) if e == EAGAIN => return Ok(None),
                        Err(e) => {
                            return Err(format!(
                                "VIDIOC_DQBUF failed on '{}': os error {e}",
                                self.node_path
                            ))
                        }
                    }
                    let idx = buf.index as usize;
                    let frame_res = if idx >= buffers.len() {
                        Err(format!(
                            "V4L2 returned out-of-range buffer index {idx} on '{}'",
                            self.node_path
                        ))
                    } else if (buf.flags & V4L2_BUF_FLAG_ERROR) != 0 {
                        Err(format!(
                            "V4L2 device '{}' reported a corrupted video buffer",
                            self.node_path
                        ))
                    } else {
                        let mapped = &buffers[idx];
                        let used = (buf.bytesused as usize).min(mapped.len);
                        // SAFETY: `mapped.ptr` is a valid live mmap of `mapped.len` bytes
                        // currently dequeued exclusively to userspace.
                        let slice = unsafe {
                            std::slice::from_raw_parts(mapped.ptr.cast::<u8>(), used)
                        };
                        let pts_us = (buf.timestamp.tv_sec.max(0) as u64)
                            .saturating_mul(1_000_000)
                            .saturating_add(buf.timestamp.tv_usec.clamp(0, 999_999) as u64);
                        let tc = parse_v4l2_timecode(buf.flags, &buf.timecode);
                        let (pixel_format, data) = match self.pixel_format {
                            V4l2CapturePixelFormat::Yuyv8 => {
                                (V4l2CapturePixelFormat::Uyvy8, yuyv_to_uyvy(slice))
                            }
                            other => (other, slice.to_vec()),
                        };
                        self.sequence = buf.sequence;
                        Ok(Some(V4l2CapturedFrame {
                            pts_us,
                            sequence: buf.sequence,
                            width: self.width,
                            height: self.height,
                            bytes_per_line: self.bytes_per_line,
                            fps_num: self.fps.0,
                            fps_den: self.fps.1,
                            pixel_format,
                            data,
                            timecode: tc,
                        }))
                    };
                    // Always re-queue the buffer so the kernel ring never starves.
                    let mut requeue = zero_v4l2_buffer(buf.index);
                    let _ = xioctl(self.fd, VIDIOC_QBUF, &mut requeue);
                    frame_res
                }
                CaptureIoMode::ReadWrite { scratch } => {
                    // SAFETY: `scratch` is a valid writable buffer of `scratch.len()` bytes.
                    let n = unsafe {
                        read(
                            self.fd,
                            scratch.as_mut_ptr().cast::<c_void>(),
                            scratch.len(),
                        )
                    };
                    if n < 0 {
                        let err = std::io::Error::last_os_error();
                        if err.raw_os_error() == Some(EAGAIN) {
                            return Ok(None);
                        }
                        return Err(format!("V4L2 read failed on '{}': {err}", self.node_path));
                    }
                    let used = (n as usize).min(self.size_image.max(n as u32) as usize);
                    let (pixel_format, data) = match self.pixel_format {
                        V4l2CapturePixelFormat::Yuyv8 => {
                            (V4l2CapturePixelFormat::Uyvy8, yuyv_to_uyvy(&scratch[..used]))
                        }
                        other => (other, scratch[..used].to_vec()),
                    };
                    let pts_us = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_micros() as u64)
                        .unwrap_or(0);
                    let seq = self.sequence;
                    self.sequence = self.sequence.wrapping_add(1);
                    Ok(Some(V4l2CapturedFrame {
                        pts_us,
                        sequence: seq,
                        width: self.width,
                        height: self.height,
                        bytes_per_line: self.bytes_per_line,
                        fps_num: self.fps.0,
                        fps_den: self.fps.1,
                        pixel_format,
                        data,
                        timecode: None,
                    }))
                }
            }
        }
    }

    impl Drop for V4l2SdiCapture {
        fn drop(&mut self) {
            if let CaptureIoMode::Mmap {
                buffers,
                streaming,
            } = &mut self.io_mode
            {
                if *streaming {
                    let mut buf_type = V4L2_BUF_TYPE_VIDEO_CAPTURE as i32;
                    let _ = xioctl(self.fd, VIDIOC_STREAMOFF, &mut buf_type);
                    *streaming = false;
                }
                unmap_all(buffers);
            }
            // SAFETY: `self.fd` is owned exclusively by `self` and closed once on Drop.
            unsafe { close(self.fd) };
        }
    }

    fn zero_v4l2_buffer(index: u32) -> RawV4l2Buffer {
        RawV4l2Buffer {
            index,
            buf_type: V4L2_BUF_TYPE_VIDEO_CAPTURE,
            bytesused: 0,
            flags: 0,
            field: 0,
            _pad0: 0,
            timestamp: RawTimeval64::default(),
            timecode: RawV4l2Timecode::default(),
            sequence: 0,
            memory: V4L2_MEMORY_MMAP,
            m_offset: 0,
            length: 0,
            reserved2: 0,
            request_fd: 0,
            _pad1: 0,
        }
    }

    fn unmap_all(buffers: &mut Vec<MappedBuffer>) {
        for buf in buffers.drain(..) {
            if !buf.ptr.is_null() && buf.ptr != MAP_FAILED {
                // SAFETY: each `MappedBuffer` holds a valid mmap pointer and length.
                unsafe { munmap(buf.ptr, buf.len) };
            }
        }
    }
}

#[cfg(target_os = "linux")]
pub use linux_impl::{probe_v4l2_device, V4l2SdiCapture};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v4l2_abi_struct_sizes_match_linux_64bit_kernel_headers() {
        assert_eq!(std::mem::size_of::<RawV4l2Capability>(), 104);
        assert_eq!(std::mem::size_of::<RawV4l2FmtDesc>(), 64);
        assert_eq!(std::mem::size_of::<RawV4l2PixFormat>(), 48);
        assert_eq!(std::mem::size_of::<RawV4l2Format>(), 208);
        assert_eq!(std::mem::size_of::<RawV4l2RequestBuffers>(), 20);
        assert_eq!(std::mem::size_of::<RawV4l2Timecode>(), 16);
        assert_eq!(std::mem::size_of::<RawV4l2Buffer>(), 88);
        assert_eq!(std::mem::size_of::<RawV4l2StreamParm>(), 204);
        assert_eq!(std::mem::size_of::<RawV4l2Input>(), 80);
        assert_eq!(std::mem::size_of::<RawV4l2DvTimings>(), 132);
    }

    #[test]
    fn v4l2_capability_derivation_never_fabricates_unsupported_flags() {
        // Plain USB webcam: capture + streaming + YUYV only -> NOT SDI, NO 10-bit, NO timecode.
        let webcam = derive_v4l2_capabilities(
            "/dev/video0".into(),
            "uvcvideo".into(),
            "USB Camera".into(),
            "usb-0000:00:14.0-1".into(),
            V4L2_CAP_VIDEO_CAPTURE | V4L2_CAP_STREAMING,
            0,
            vec![V4L2_PIX_FMT_YUYV],
            false,
        );
        assert!(!webcam.is_sdi_capable);
        assert!(!webcam.supports_10bit);
        assert!(!webcam.timecode_in);
        assert!(!webcam.timecode_out);

        // Real capture-only 10-bit SDI input with DV timings and v210:
        // timecode_in is true, timecode_out is honestly FALSE (capture-only!).
        let sdi_in = derive_v4l2_capabilities(
            "/dev/video2".into(),
            "sdi_pci".into(),
            "Broadcast 12G-SDI Input 1".into(),
            "PCI:0000:04:00.0".into(),
            V4L2_CAP_VIDEO_CAPTURE | V4L2_CAP_STREAMING | V4L2_CAP_VBI_CAPTURE,
            V4L2_IN_CAP_DV_TIMINGS,
            vec![V4L2_PIX_FMT_V210, V4L2_PIX_FMT_UYVY],
            true,
        );
        assert!(sdi_in.is_sdi_capable);
        assert!(sdi_in.supports_10bit);
        assert!(sdi_in.timecode_in);
        assert!(!sdi_in.timecode_out);
        assert!(!sdi_in.supports_alpha_format);
        assert_eq!(sdi_in.supported_pixel_formats, vec!["v210", "uyvy8"]);

        // SDI device exposing only UYVY without VBI/DV timings reports timecode_in = false!
        let sdi_basic = derive_v4l2_capabilities(
            "/dev/video3".into(),
            "sdi_usb".into(),
            "SDI Capture Dongle".into(),
            "usb-0000:00:14.0-2".into(),
            V4L2_CAP_VIDEO_CAPTURE | V4L2_CAP_STREAMING,
            0,
            vec![V4L2_PIX_FMT_UYVY],
            true,
        );
        assert!(sdi_basic.is_sdi_capable);
        assert!(!sdi_basic.supports_10bit);
        assert!(!sdi_basic.timecode_in);
        assert!(!sdi_basic.timecode_out);
    }

    #[test]
    fn v4l2_timecode_and_yuyv_conversion_work_accurately() {
        let raw = RawV4l2Timecode {
            tc_type: V4L2_TC_TYPE_30FPS,
            flags: V4L2_TC_FLAG_DROPFRAME,
            frames: 14,
            seconds: 52,
            minutes: 11,
            hours: 3,
            userbits: [1, 2, 3, 4],
        };
        assert!(parse_v4l2_timecode(0, &raw).is_none());
        let parsed = parse_v4l2_timecode(V4L2_BUF_FLAG_TIMECODE, &raw).unwrap();
        assert_eq!((parsed.hours, parsed.minutes, parsed.seconds, parsed.frames), (3, 11, 52, 14));
        assert!(parsed.drop_frame);

        let yuyv = [16u8, 128, 235, 140];
        assert_eq!(yuyv_to_uyvy(&yuyv), vec![128, 16, 140, 235]);
    }

    #[test]
    fn dv_timings_pixelclock_resolves_standard_broadcast_rates() {
        let bt = RawV4l2BtTimings {
            width: 1920,
            height: 1080,
            interlaced: 0,
            polarities: 0,
            pixelclock: 148_351_648, // 1080p59.94: 2200 * 1125 * 60000 / 1001
            hfrontporch: 88,
            hsync: 44,
            hbackporch: 148,
            vfrontporch: 4,
            vsync: 5,
            vbackporch: 36,
            il_vfrontporch: 0,
            il_vsync: 0,
            il_vbackporch: 0,
            standards: 0,
            flags: 0,
            picture_aspect: RawV4l2Fract {
                numerator: 16,
                denominator: 9,
            },
            cea861_vic: 0,
            hdmi_vic: 0,
            reserved: [0; 46],
        };
        assert_eq!(fps_from_dv_timings(&bt), Some((60_000, 1_001)));
    }
}
