//! The hardware video decoder of the operating system, and the choice the
//! product makes between it and the product's own decoder.
//!
//! The checks run on every platform. A host without the decoder reports it
//! as missing, and no check claims a hardware decode that did not happen.

use disc_library::media_pipeline::hw_decode::{self, DecoderChoice};
use disc_os_ffi::d3d11va::{
    self, BitDepth, BufferKind, CropRect, DecodeRequest, DecoderBuffer, PixelFormat, Planes,
    VideoCodec,
};

fn request(codec: VideoCodec, bit_depth: BitDepth) -> DecodeRequest {
    DecodeRequest {
        codec,
        bit_depth,
        pixel_format: match bit_depth {
            BitDepth::Eight => PixelFormat::Nv12,
            BitDepth::Ten => PixelFormat::P010,
        },
        coded_width: 1920,
        coded_height: 1088,
        crop: CropRect {
            left: 0,
            top: 0,
            width: 1920,
            height: 1080,
        },
        surface_count: 4,
    }
}

#[test]
fn every_codec_maps_to_the_profile_the_operating_system_knows() {
    let h264 = d3d11va::profiles_for(VideoCodec::H264, BitDepth::Eight);
    assert!(!h264.is_empty());
    for profile in h264 {
        assert_eq!(profile.codec, VideoCodec::H264);
        assert_eq!(profile.bit_depth, BitDepth::Eight);
    }
    let hevc = d3d11va::profiles_for(VideoCodec::Hevc, BitDepth::Ten);
    assert!(!hevc.is_empty());
    for profile in hevc {
        assert_eq!(profile.codec, VideoCodec::Hevc);
        assert_eq!(profile.bit_depth, BitDepth::Ten);
    }
    let av1 = d3d11va::profiles_for(VideoCodec::Av1, BitDepth::Eight);
    assert!(!av1.is_empty());
    for profile in av1 {
        assert_eq!(profile.codec, VideoCodec::Av1);
    }
    // The identifiers are the ones the operating system hands out, so the
    // same profile is never offered twice under different names.
    let mut seen = Vec::new();
    for profile in d3d11va::decoder_profiles() {
        assert!(!seen.contains(&profile.guid), "duplicate profile");
        seen.push(profile.guid);
    }
}

#[test]
fn the_capability_report_says_what_the_host_can_do() {
    let caps = d3d11va::probe();
    if caps.available {
        assert!(!caps.profiles.is_empty());
        assert!(!caps.adapter.is_empty());
    } else {
        // A host without the decoder says why, and offers no profile.
        assert!(!caps.reason.is_empty());
        assert!(caps.profiles.is_empty());
    }
}

#[test]
fn the_decoder_choice_follows_what_the_host_offers() {
    let caps = d3d11va::probe();
    let plan = hw_decode::plan(VideoCodec::H264, BitDepth::Eight);
    assert!(!plan.reason.is_empty());
    if caps.available
        && caps
            .profiles
            .iter()
            .any(|profile| profile.carries(VideoCodec::H264, BitDepth::Eight))
    {
        assert_eq!(plan.choice, DecoderChoice::Hardware);
    } else {
        assert_eq!(plan.choice, DecoderChoice::Software);
    }
    // Every codec answers with a decision and a reason.
    for codec in [VideoCodec::H264, VideoCodec::Hevc, VideoCodec::Av1] {
        let plan = hw_decode::plan(codec, BitDepth::Eight);
        assert!(!plan.reason.is_empty());
    }
}

#[test]
fn a_request_is_checked_before_a_device_is_opened() {
    assert!(request(VideoCodec::H264, BitDepth::Eight).validate().is_ok());

    let odd = DecodeRequest {
        coded_width: 1919,
        ..request(VideoCodec::H264, BitDepth::Eight)
    };
    assert!(odd.validate().is_err());

    let mixed = DecodeRequest {
        bit_depth: BitDepth::Ten,
        pixel_format: PixelFormat::Nv12,
        ..request(VideoCodec::H264, BitDepth::Eight)
    };
    assert!(mixed.validate().is_err());

    let outside = DecodeRequest {
        crop: CropRect {
            left: 2,
            top: 0,
            width: 1920,
            height: 1080,
        },
        ..request(VideoCodec::H264, BitDepth::Eight)
    };
    assert!(outside.validate().is_err());
}

#[test]
fn a_session_cannot_be_opened_without_a_platform_that_has_one() {
    // The host decides whether a session can be opened. The check never
    // claims a session on a host that cannot open one.
    let caps = d3d11va::probe();
    let opened = d3d11va::Decoder::open(&request(VideoCodec::H264, BitDepth::Eight));
    if caps.available {
        // The adapter may still refuse the stream, and the reason is
        // reported when it does.
        if let Err(reason) = &opened {
            assert!(!reason.is_empty());
        }
    } else {
        match opened {
            Ok(_) => panic!("a host without the decoder opens no session"),
            Err(reason) => assert!(!reason.is_empty()),
        }
    }
}

#[test]
fn a_surface_becomes_the_planes_the_product_uses() {
    let width = 8usize;
    let height = 4usize;
    let stride = 16usize;
    let mut surface = vec![0u8; stride * height + stride * height / 2];
    for row in 0..height {
        for column in 0..width {
            surface[row * stride + column] = (row * 20 + column) as u8;
        }
    }
    for row in 0..height / 2 {
        for column in 0..width {
            surface[stride * height + row * stride + column] = (90 + column) as u8;
        }
    }
    let planes = d3d11va::planar_from_nv12(
        &surface,
        stride,
        CropRect {
            left: 0,
            top: 0,
            width: width as u32,
            height: height as u32,
        },
    )
    .expect("planar planes");
    match planes {
        Planes::Eight { y, u, v } => {
            assert_eq!(y.len(), width * height);
            assert_eq!(u.len(), width * height / 4);
            assert_eq!(v.len(), width * height / 4);
            assert_eq!(y[width], 20);
            assert_eq!(u[0], 90);
            assert_eq!(v[0], 91);
        }
        other => panic!("unexpected planes: {other:?}"),
    }
}

#[test]
fn a_cropped_surface_keeps_the_row_pitch_the_driver_chose() {
    let stride = 16usize;
    let height = 4usize;
    let mut surface = vec![0u8; stride * height + stride * height / 2];
    for row in 0..height {
        for column in 0..stride {
            surface[row * stride + column] = (row * 30 + column) as u8;
        }
    }
    let planes = d3d11va::planar_from_nv12(
        &surface,
        stride,
        CropRect {
            left: 4,
            top: 2,
            width: 8,
            height: 2,
        },
    )
    .expect("planar planes");
    match planes {
        Planes::Eight { y, u, v } => {
            assert_eq!(y.len(), 16);
            assert_eq!(u.len(), 4);
            assert_eq!(v.len(), 4);
            // The first visible row starts two rows into the surface and
            // four columns into the row.
            assert_eq!(y[0], 2 * 30 + 4);
            assert_eq!(y[8], 3 * 30 + 4);
        }
        other => panic!("unexpected planes: {other:?}"),
    }
}

#[test]
fn a_surface_that_is_too_short_is_refused() {
    assert!(d3d11va::planar_from_nv12(
        &[0u8; 4],
        16,
        CropRect {
            left: 0,
            top: 0,
            width: 8,
            height: 4
        }
    )
    .is_err());
}

#[test]
fn the_decoder_needs_the_compressed_data_of_a_picture() {
    let caps = d3d11va::probe();
    if !caps.available {
        return;
    }
    let Ok(mut decoder) = d3d11va::Decoder::open(&request(VideoCodec::H264, BitDepth::Eight)) else {
        return;
    };
    assert!(decoder.decode(0, &[]).is_err());
    assert!(decoder
        .decode(0, &[DecoderBuffer {
            kind: BufferKind::PictureParameters,
            payload: &[0u8; 8],
        }])
        .is_err());
    assert!(decoder
        .decode(0, &[DecoderBuffer {
            kind: BufferKind::Bitstream,
            payload: &[],
        }])
        .is_err());
}
