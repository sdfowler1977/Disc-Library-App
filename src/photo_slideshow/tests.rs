use super::*;

fn settings() -> Options {
    let fields: Map<_, _> = slideshow_settings()
        .into_iter()
        .map(|d| {
            (
                d.key.strip_prefix("slideshow.").unwrap().to_string(),
                d.default.to_json(),
            )
        })
        .collect();
    serde_json::from_value(Value::Object(fields)).unwrap()
}

#[test]
fn clock_rounds_the_sequence_and_fades_end_at_silence() {
    let mut opt = settings();
    opt.fps = 30000;
    opt.denominator = 1001;
    opt.duration_ms = 100;
    let slides: Vec<_> = (0..1001)
        .map(|_| Slide {
            path: "photo.png".into(),
            duration_ms: None,
        })
        .collect();
    assert_eq!(*opt.timeline(&slides).unwrap().last().unwrap(), 3000);
    assert_eq!(opt.ticks(3000, 48000), 4804800);
    assert_eq!(fade_gain(0, 48000, 100, 200), 0.);
    assert_eq!(fade_gain(2400, 48000, 100, 200), 0.5);
    assert_eq!(fade_gain(47999, 48000, 100, 200), 0.);
    assert_eq!(fade_gain(47999, 48000, 0, 0), 1.);
}

#[test]
fn baseline_jpeg_decodes_partial_blocks_and_rejects_truncation() {
    use crate::capture_select::{encode_jpeg, GrabbedFrame};
    let bytes = encode_jpeg(&GrabbedFrame {
        width: 17,
        height: 11,
        bgra: [20, 80, 200, 255].repeat(17 * 11),
    }, &|| Ok(())).unwrap();
    let p = jpeg::decode(&bytes).unwrap();
    assert_eq!((p.width(), p.height()), (17, 11));
    for rgb in p.to_rgba8().chunks_exact(4) {
        for (v, target) in rgb.iter().zip([200u8, 80, 20]) {
            assert!(v.abs_diff(target) <= 4, "{rgb:?}");
        }
    }
    for n in 0..bytes.len() {
        assert!(jpeg::decode(&bytes[..n]).is_err());
    }
    let mut oversized = bytes;
    let header = oversized.windows(2).position(|v| v == [255, 192]).unwrap();
    oversized[header + 5..header + 9].fill(255);
    assert!(jpeg::decode(&oversized)
        .unwrap_err()
        .contains("Truncated JPEG scan"));
}

#[test]
fn camera_jpeg_honors_subsampling_restart_and_orientation() {
    use crate::capture_select::{encode_jpeg, GrabbedFrame};
    let mut bytes = encode_jpeg(&GrabbedFrame {
        width: 17,
        height: 11,
        bgra: [128, 128, 128, 255].repeat(17 * 11),
    }, &|| Ok(())).unwrap();
    let header = bytes.windows(2).position(|v| v == [255, 192]).unwrap();
    bytes[header + 11] = 0x22; // 4:2:0
    let scan = bytes.windows(2).position(|v| v == [255, 218]).unwrap();
    bytes.truncate(scan + 14);
    bytes.splice(scan..scan, [255, 221, 0, 4, 0, 1]);
    // Four neutral luma blocks (001010 each), two chroma blocks (0000
    // each), restart, then the incomplete right edge of the photograph.
    bytes.extend([0x28, 0xa2, 0x8a, 0, 255, 208, 0x28, 0xa2, 0x8a, 0, 255, 217]);
    let exif =
        b"\xff\xe1\x00\x22Exif\0\0II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0\0\0\0\0";
    bytes.splice(2..2, exif.iter().copied());
    let photo = jpeg::decode(&bytes).unwrap();
    assert_eq!((photo.width(), photo.height()), (11, 17));
    assert!(photo
        .to_rgba8()
        .chunks_exact(4)
        .all(|p| p == [128, 128, 128, 255]));
    let restart = bytes.windows(2).position(|v| v == [255, 208]).unwrap();
    bytes[restart + 1] = 209;
    assert!(jpeg::decode(&bytes).unwrap_err().contains("restart"));
}

#[test]
fn motion_fill_fit_and_transition_are_deterministic_across_workers() {
    let dir = media_pipeline::scratch_dir("photo", "motion");
    let path = dir.join("tall.ppm");
    let mut bytes = b"P6\n2 8\n255\n".to_vec();
    for i in 0..8 {
        bytes.extend([100 + i * 18, 120, 90].repeat(2));
    }
    fs::write(&path, bytes).unwrap();
    let second = dir.join("wide.ppm");
    fs::write(
        &second,
        [b"P6\n8 1\n255\n".as_slice(), &[10, 80, 230].repeat(8)].concat(),
    )
    .unwrap();
    let slides = photos(None, Some(json!([path, second]))).unwrap();
    let mut opt = settings();
    opt.motion = "manual".into();
    opt.pan_y = 100;
    opt.transition_ms = 67;
    let frames = |opt: &Options, workers| {
        let mut result = vec![];
        render::sequence(&slides, &[0, 6, 9], opt, 32, 16, workers, |_, p, _| {
            result.push(p);
            Ok(())
        })
        .unwrap();
        result
    };
    let movie = frames(&opt, 4);
    assert_eq!(movie, frames(&opt, 1));
    assert_ne!(movie[0], movie[3]);
    assert!(movie.iter().all(|p| p.samples().iter().all(|&n| n > 0)));
    let b = |i: usize| movie[i].pixel(16, 8).unwrap()[2];
    assert!(b(3) < b(4) && b(4) < b(5) && b(5) < b(6));
    opt.fit = "fit".into();
    opt.motion = "still".into();
    assert_eq!(frames(&opt, 2)[0].pixel(0, 0), Some([0, 0, 0, 65535]));
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn low_source_bits_survive_scaling_and_ten_bit_conversion() {
    let mut data = b"P6\n2 1\n65535\n".to_vec();
    for n in [0x8000u16, 0x80fe] {
        data.extend(n.to_be_bytes().repeat(3));
    }
    let source = crate::output_projector::still_picture(Path::new("levels.ppm"), &data).unwrap();
    assert_eq!(source.samples()[4], 0x80fe);
    let (y, _, _) = render::planes_422(&source, 1);
    assert!(y[1] > y[0] + 1, "{y:?}");
}
