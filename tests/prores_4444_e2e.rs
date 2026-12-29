//! SMPTE RDD 36 ProRes 4444 (`ap4h`) and ProRes 4444 XQ (`ap4x`) end to end:
//! the native 4:4:4 and 4:4:4:4 codec, the mezzanine wrapper every product
//! surface reaches, the settings registry entries, and the shipped burn-in
//! operation writing a `.mov` whose coded frames are decoded back and checked
//! against the picture they came from.
//!
//! Every leg runs the shipped binary or the shipped library over real pixels
//! written into an isolated temporary folder. No program outside the package
//! is started.

use disc_library::{
    media_pipeline::prores::{
        decode_prores_frame, decoded_to_rgba16, first_slice_header_size,
        ProResProfile as UnifiedProfile,
    },
    mezzanine_codecs::{decode_prores_frame_within_budget, encode_prores_rgba16, ProResProfile},
    settings_registry,
};
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

/// The width of the fixture picture.
const WIDTH: usize = 320;

/// The height of the fixture picture.
const HEIGHT: usize = 180;

/// Unique per-test temporary directory cleaned up automatically on drop.
struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(name: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "disc-library-prores4444-{name}-{}-{seq}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&root).unwrap();
        Self(root)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn scratch(name: &str) -> ScratchDir {
    ScratchDir::new(name)
}

fn process(dir: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command
        .env("DISC_LIBRARY_DATA", dir)
        .env("XDG_DATA_HOME", dir);
    command
}

fn cli(dir: &Path, args: &[&str]) -> Value {
    let output = process(dir).args(args).output().unwrap();
    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|error| panic!("{args:?} gave no JSON receipt: {error}"))
}

fn operation(dir: &Path, request: Value) -> Value {
    cli(dir, &["--timecode-slate", &request.to_string()])
}

/// Writes the fixture picture: a colour ramp that keeps chroma detail at
/// every pixel, so a codec that subsampled chroma would visibly blur it.
fn write_fixture(dir: &Path, name: &str) -> PathBuf {
    let path = dir.join(name);
    let mut bytes = format!("P6\n{WIDTH} {HEIGHT}\n255\n").into_bytes();
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            bytes.push((x * 255 / WIDTH) as u8);
            bytes.push((y * 255 / HEIGHT) as u8);
            bytes.push((((x + y) * 255) / (WIDTH + HEIGHT)) as u8);
        }
    }
    fs::write(&path, bytes).unwrap();
    path
}

/// The chroma format code the frame header carries: `2` is 4:2:2, `3` is
/// 4:4:4.
fn frame_chroma_format(frame: &[u8]) -> u8 {
    (frame[20] >> 6) & 0x03
}

/// The alpha channel type the frame header carries: `0` is none, `1` is
/// lossless 8-bit, `2` is lossless 16-bit.
fn frame_alpha_type(frame: &[u8]) -> u8 {
    frame[25] & 0x0F
}

/// True when the frame header carries a coded alpha plane.
fn frame_has_alpha(frame: &[u8]) -> bool {
    matches!(frame_alpha_type(frame), 1 | 2)
}

/// The first coded ProRes frame in a container, ready for the decoder.
fn first_coded_frame(container: &[u8]) -> &[u8] {
    // A coded frame is a four-byte big-endian size followed by the `icpf`
    // atom name, so the size field starts the frame.
    let at = container
        .windows(8)
        .position(|window| window[4..8] == *b"icpf")
        .unwrap_or_else(|| panic!("the container must hold a coded ProRes frame"));
    &container[at..]
}

/// The peak signal-to-noise ratio of the colour channels of two RGBA16
/// pictures, in decibels.
fn rgb_psnr(reference: &[u16], decoded: &[u16]) -> f64 {
    assert_eq!(reference.len(), decoded.len());
    let mut sum = 0f64;
    let mut count = 0f64;
    for (a, b) in reference.chunks_exact(4).zip(decoded.chunks_exact(4)) {
        for channel in 0..3 {
            let error = f64::from(a[channel]) - f64::from(b[channel]);
            sum += error * error;
            count += 1.0;
        }
    }
    if sum == 0.0 {
        return f64::INFINITY;
    }
    let mse = sum / count;
    10.0 * (65535.0 * 65535.0 / mse).log10()
}

/// The largest colour-channel difference between two RGBA16 pictures.
fn rgb_max_error(reference: &[u16], decoded: &[u16]) -> i32 {
    let mut worst = 0i32;
    for (a, b) in reference.chunks_exact(4).zip(decoded.chunks_exact(4)) {
        for channel in 0..3 {
            worst = worst.max((i32::from(a[channel]) - i32::from(b[channel])).abs());
        }
    }
    worst
}

/// The largest alpha difference between two RGBA16 pictures.
fn alpha_max_error(reference: &[u16], decoded: &[u16]) -> i32 {
    let mut worst = 0i32;
    for (a, b) in reference.chunks_exact(4).zip(decoded.chunks_exact(4)) {
        worst = worst.max((i32::from(a[3]) - i32::from(b[3])).abs());
    }
    worst
}

/// Builds a deterministic RGBA16 picture with smooth colour ramps and a
/// matching alpha ramp.
fn rgba_picture(width: usize, height: usize) -> Vec<u16> {
    let mut rgba = vec![0u16; width * height * 4];
    for y in 0..height {
        for x in 0..width {
            let at = (y * width + x) * 4;
            rgba[at] = (x as u32 * 60_000 / width as u32) as u16;
            rgba[at + 1] = (y as u32 * 60_000 / height as u32) as u16;
            rgba[at + 2] = ((x + y) as u32 * 60_000 / (width + height) as u32) as u16;
            rgba[at + 3] = (x as u32 * 65_535 / width as u32) as u16;
        }
    }
    rgba
}

#[test]
fn prores_4444_codes_full_width_chroma_and_a_coded_alpha_plane() {
    let (width, height) = (96usize, 64usize);
    let rgba = rgba_picture(width, height);

    let frame = encode_prores_rgba16(&rgba, width, height, true, ProResProfile::Yuv4444, 1, 1, 1)
        .expect("ProRes 4444 encode");

    assert_eq!(
        frame_chroma_format(&frame),
        3,
        "a ProRes 4444 frame header must carry the 4:4:4 chroma format code"
    );
    assert_eq!(
        frame_alpha_type(&frame),
        2,
        "a ProRes 4444:4 frame header must signal 16-bit lossless alpha (alpha_channel_type = 2)"
    );
    assert_eq!(
        first_slice_header_size(&frame),
        Some(8),
        "a ProRes 4444:4 slice header with alpha must be 8 bytes per SMPTE RDD 36"
    );

    let decoded = decode_prores_frame_within_budget(&frame, 64 << 20).expect("ProRes 4444 decode");
    assert!(
        decoded.has_alpha,
        "the decoded frame must report its alpha plane"
    );
    assert_eq!(decoded.width as usize, width);
    assert_eq!(decoded.height as usize, height);
    assert_eq!(decoded.rgba16.len(), width * height * 4);

    let rgb_error = rgb_max_error(&rgba, &decoded.rgba16);
    assert!(
        rgb_error <= 1024,
        "the 4:4:4:4 round trip must hold every colour sample within 1024 of 65535 (got {rgb_error})"
    );
    let alpha_error = alpha_max_error(&rgba, &decoded.rgba16);
    assert_eq!(
        alpha_error, 0,
        "the 4:4:4:4 round trip must preserve 16-bit alpha losslessly (got max error {alpha_error})"
    );
    let fidelity = rgb_psnr(&rgba, &decoded.rgba16);
    assert!(
        fidelity > 50.0,
        "the 4:4:4:4 round trip must stay above 50 dB (got {fidelity} dB)"
    );
}

#[test]
fn prores_4444_keeps_the_chroma_detail_that_422_averages_away() {
    // Columns alternate between strong red and strong blue. A 4:2:2 profile
    // averages each column pair into one chroma sample, so its decode holds
    // no saturated red and no saturated blue. A 4:4:4 profile codes the
    // chroma of every column, so its decode must.
    let (width, height) = (64usize, 16usize);
    let mut rgba = vec![0u16; width * height * 4];
    for y in 0..height {
        for x in 0..width {
            let at = (y * width + x) * 4;
            let red = x % 2 == 0;
            rgba[at] = if red { 60_000 } else { 2_000 };
            rgba[at + 1] = 2_000;
            rgba[at + 2] = if red { 2_000 } else { 60_000 };
            rgba[at + 3] = 65_535;
        }
    }

    let saturated = |samples: &[u16]| {
        let mut red = 0usize;
        let mut blue = 0usize;
        for pixel in samples.chunks_exact(4) {
            if i32::from(pixel[0]) - i32::from(pixel[2]) > 20_000 {
                red += 1;
            }
            if i32::from(pixel[2]) - i32::from(pixel[0]) > 20_000 {
                blue += 1;
            }
        }
        (red, blue)
    };

    let four44 = encode_prores_rgba16(&rgba, width, height, false, ProResProfile::Yuv4444, 1, 1, 1)
        .expect("ProRes 4444 encode");
    assert_eq!(
        first_slice_header_size(&four44),
        Some(6),
        "a ProRes 4444 frame without alpha must use a 6-byte slice header per SMPTE RDD 36"
    );
    let decoded44 = decode_prores_frame_within_budget(&four44, 64 << 20).expect("4444 decode");
    let (red44, blue44) = saturated(&decoded44.rgba16);
    assert_eq!(
        (red44, blue44),
        (width * height / 2, width * height / 2),
        "the 4:4:4 decode must hold every saturated red and blue column (got {red44} red, {blue44} blue)"
    );

    let four22 = encode_prores_rgba16(&rgba, width, height, false, ProResProfile::Hq, 1, 1, 1)
        .expect("ProRes 422 HQ encode");
    let decoded22 = decode_prores_frame_within_budget(&four22, 64 << 20).expect("422 decode");
    let (red22, blue22) = saturated(&decoded22.rgba16);
    assert!(
        red22 + blue22 < width * height / 8,
        "the 4:2:2 decode must average the chroma of each column pair away (got {red22} red, {blue22} blue)"
    );
}

#[test]
fn prores_4444_xq_codes_finer_than_4444_and_round_trips_the_same_picture() {
    let (width, height) = (96usize, 64usize);
    let rgba = rgba_picture(width, height);

    let plain = encode_prores_rgba16(&rgba, width, height, true, ProResProfile::Yuv4444, 1, 1, 1)
        .expect("ProRes 4444 encode");
    let xq = encode_prores_rgba16(
        &rgba,
        width,
        height,
        true,
        ProResProfile::Yuv4444Xq,
        1,
        1,
        1,
    )
    .expect("ProRes 4444 XQ encode");

    assert_eq!(frame_chroma_format(&xq), 3);
    assert_eq!(frame_alpha_type(&xq), 2);
    assert_eq!(first_slice_header_size(&xq), Some(8));
    assert!(
        xq.len() >= plain.len(),
        "the finer 4444 XQ quantization scale must not code a smaller frame than 4444 ({} vs {})",
        xq.len(),
        plain.len()
    );

    let decoded = decode_prores_frame_within_budget(&xq, 64 << 20).expect("ProRes 4444 XQ decode");
    assert!(decoded.has_alpha);
    assert_eq!(
        alpha_max_error(&rgba, &decoded.rgba16),
        0,
        "ProRes 4444 XQ must preserve 16-bit alpha losslessly"
    );
    let decoded_plain =
        decode_prores_frame_within_budget(&plain, 64 << 20).expect("ProRes 4444 decode");
    assert_eq!(
        alpha_max_error(&rgba, &decoded_plain.rgba16),
        0,
        "ProRes 4444 must preserve 16-bit alpha losslessly"
    );
    let xq_fidelity = rgb_psnr(&rgba, &decoded.rgba16);
    let plain_fidelity = rgb_psnr(&rgba, &decoded_plain.rgba16);
    assert!(
        xq_fidelity >= plain_fidelity,
        "the 4444 XQ profile must not decode less faithfully than 4444 ({xq_fidelity} dB vs {plain_fidelity} dB)"
    );
    assert!(
        xq_fidelity > 50.0,
        "the 4444 XQ round trip must stay above 50 dB (got {xq_fidelity} dB)"
    );
}

#[test]
fn the_422_profiles_keep_their_4_2_2_bitstream_and_carry_no_alpha() {
    let (width, height) = (96usize, 64usize);
    let rgba = rgba_picture(width, height);

    for (profile, fourcc) in [
        (ProResProfile::Proxy, b"apco"),
        (ProResProfile::Lt, b"apcs"),
        (ProResProfile::Standard, b"apcn"),
        (ProResProfile::Hq, b"apch"),
    ] {
        let frame = encode_prores_rgba16(&rgba, width, height, false, profile, 1, 1, 1)
            .unwrap_or_else(|error| panic!("{fourcc:?}: {error}"));
        assert_eq!(
            frame_chroma_format(&frame),
            2,
            "{fourcc:?} must keep the 4:2:2 chroma format code"
        );
        assert!(
            !frame_has_alpha(&frame),
            "{fourcc:?} must not flag a coded alpha plane"
        );
        let decoded = decode_prores_frame_within_budget(&frame, 64 << 20)
            .unwrap_or_else(|error| panic!("{fourcc:?}: {error}"));
        assert!(
            !decoded.has_alpha,
            "{fourcc:?} must decode without an alpha plane"
        );
        assert_eq!(decoded.width as usize, width);
        assert_eq!(decoded.height as usize, height);
        let fidelity = rgb_psnr(&rgba, &decoded.rgba16);
        assert!(
            fidelity > 40.0,
            "{fourcc:?} must still decode its own picture (got {fidelity} dB)"
        );
    }
}

#[test]
fn the_4444_profiles_are_offered_by_the_settings_registry() {
    let descriptors = settings_registry::built_in_descriptors();
    let encoder = descriptors
        .iter()
        .find(|descriptor| descriptor.key == "output.video_encoder")
        .expect("the registry must publish the output video encoder setting");
    let settings_registry::Rule::Choice(choices) = encoder.rule else {
        panic!("the output video encoder setting must accept a fixed choice list");
    };
    for choice in ["prores_4444", "prores_4444_xq"] {
        assert!(
            choices.contains(&choice),
            "the output video encoder setting must accept {choice} (got {choices:?})"
        );
    }

    for choice in ["prores_4444", "prores_4444_xq"] {
        assert!(
            settings_registry::TIMECODE_SLATE_CODECS.contains(&choice),
            "the burn-in codec list must accept {choice}"
        );
    }
}

#[test]
fn the_capture_codec_table_accepts_the_4444_profiles() {
    use disc_os_ffi::encode_settings::EncodeVideoCodec;

    for (name, fourcc) in [
        ("prores_4444", u32::from_le_bytes(*b"ap4h")),
        ("prores_4444_xq", u32::from_le_bytes(*b"ap4x")),
    ] {
        let codec = EncodeVideoCodec::parse(name)
            .unwrap_or_else(|| panic!("the capture codec table must accept {name}"));
        assert_eq!(
            codec.fourcc(),
            fourcc,
            "{name} must carry its QuickTime FourCC"
        );
    }
    assert!(EncodeVideoCodec::ALL
        .iter()
        .any(|codec| *codec == EncodeVideoCodec::ProRes4444));
    assert!(EncodeVideoCodec::ALL
        .iter()
        .any(|codec| *codec == EncodeVideoCodec::ProRes4444Xq));
}

#[test]
fn the_burn_in_operation_writes_a_4444_mov_that_decodes_back_against_the_source() {
    let dir = scratch("prores-4444-burn");
    let slide = write_fixture(dir.path(), "slide.ppm");

    // A real ProRes 422 HQ source video made by the shipped slideshow
    // operation, so the burn-in reads the same picture the product wrote.
    let source = dir.path().join("source.mov");
    cli(
        dir.path(),
        &[
            "--photo-slideshow",
            &json!({
                "images": [slide.to_string_lossy()],
                "output": source.to_string_lossy(),
                "width": WIDTH,
                "height": HEIGHT,
                "fps": 25,
                "denominator": 1,
                "duration_ms": 400,
                "transition": "cut",
                "transition_ms": 0,
                "motion": "still",
                "codec": "prores",
                "container": "mov",
            })
            .to_string(),
        ],
    );
    let source_bytes = fs::read(&source).unwrap();
    assert!(
        source_bytes.windows(4).any(|window| window == b"apch"),
        "the source video must be a ProRes 422 HQ movie"
    );
    let source_frame = first_coded_frame(&source_bytes);
    assert_eq!(
        frame_chroma_format(source_frame),
        2,
        "the source frame must be 4:2:2"
    );
    let source_picture =
        decoded_to_rgba16(&decode_prores_frame(source_frame).expect("source decode"))
            .expect("source picture");

    for (codec, fourcc) in [("prores_4444", b"ap4h"), ("prores_4444_xq", b"ap4x")] {
        let output = dir.path().join(format!("{codec}.mov"));
        let receipt = operation(
            dir.path(),
            json!({
                "action": "burn",
                "burn_in": true,
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "codec": codec,
                "timecode_position": "top_left",
                "safe_areas": false,
            }),
        );
        assert_eq!(receipt["codec"], codec, "the receipt must name the codec");
        assert!(
            output.is_file(),
            "{codec}: the operation must write its .mov output"
        );

        let bytes = fs::read(&output).unwrap();
        assert!(
            bytes.windows(4).any(|window| window == fourcc),
            "{codec}: the .mov must declare the {fourcc:?} video sample entry"
        );

        let frame = first_coded_frame(&bytes);
        assert_eq!(
            frame_chroma_format(frame),
            3,
            "{codec}: the coded frame must carry the 4:4:4 chroma format code"
        );

        let picture = decoded_to_rgba16(&decode_prores_frame(frame).expect("burned decode"))
            .expect("burned picture");
        assert_eq!(picture.len(), source_picture.len());

        // The clock is drawn in the top-left corner, so the bottom-right
        // quadrant carries the source picture unchanged.
        let mut worst = 0i32;
        let mut compared = 0usize;
        for y in HEIGHT / 2..HEIGHT {
            for x in WIDTH / 2..WIDTH {
                let at = (y * WIDTH + x) * 4;
                for channel in 0..3 {
                    let difference = (i32::from(source_picture[at + channel])
                        - i32::from(picture[at + channel]))
                    .abs();
                    worst = worst.max(difference);
                }
                compared += 1;
            }
        }
        assert!(
            compared > 0,
            "{codec}: the comparison must cover real pixels"
        );
        assert!(
            worst <= 1024,
            "{codec}: the decoded .mov must hold the source picture (got {worst} of 65535)"
        );
    }
}

#[test]
fn prores_4444_and_4444_xq_preserve_full_16_bit_alpha_precision_without_10_bit_truncation() {
    // Include adjacent 16-bit alpha values (differing by 1 LSB) and every
    // SMPTE RDD 36 Table 14 differential boundary (-65, -64, -1, 0, +1, +64, +65).
    // Any encoder that narrows alpha to 10 bits or applies lossy DCT fails immediately.
    let (width, height) = (80usize, 34usize);
    let critical_levels: [u16; 16] = [
        0, 1, 2, 3, 63, 64, 65, 66, 32_767, 32_768, 32_769, 65_470, 65_471, 65_472, 65_534, 65_535,
    ];
    let mut rgba = vec![0u16; width * height * 4];
    for y in 0..height {
        for x in 0..width {
            let at = (y * width + x) * 4;
            rgba[at] = ((x * 700) & 0xFFFF) as u16;
            rgba[at + 1] = ((y * 1500) & 0xFFFF) as u16;
            rgba[at + 2] = (((x + y) * 500) & 0xFFFF) as u16;
            rgba[at + 3] = if y == 0 {
                critical_levels[x % critical_levels.len()]
            } else if y == 1 {
                // Single-LSB monotonic ramp: 0, 1, 2, ..., 79.
                x as u16
            } else if y < 16 {
                // Constant runs testing RLE.
                if x < 40 {
                    65_535
                } else {
                    0
                }
            } else {
                ((x as u32 * 733 + y as u32 * 1997) & 0xFFFF) as u16
            };
        }
    }

    for profile in [ProResProfile::Yuv4444, ProResProfile::Yuv4444Xq] {
        let frame = encode_prores_rgba16(&rgba, width, height, true, profile, 1, 1, 1)
            .unwrap_or_else(|e| panic!("{profile:?} encode failed: {e}"));
        assert_eq!(frame[11], 1, "{profile:?}: bitstream_version must be 1");
        assert_eq!(
            frame_chroma_format(&frame),
            3,
            "{profile:?}: chroma_format must be 3"
        );
        assert_eq!(
            frame_alpha_type(&frame),
            2,
            "{profile:?}: alpha_channel_type must be 2"
        );
        assert_eq!(
            first_slice_header_size(&frame),
            Some(8),
            "{profile:?}: slice header with alpha must be 8 bytes"
        );

        let decoded = decode_prores_frame_within_budget(&frame, 64 << 20)
            .unwrap_or_else(|e| panic!("{profile:?} decode failed: {e}"));
        assert!(decoded.has_alpha);
        assert_eq!(
            alpha_max_error(&rgba, &decoded.rgba16),
            0,
            "{profile:?}: every 16-bit alpha sample must survive bit-for-bit"
        );
    }
}

#[test]
fn the_unified_profile_table_names_the_4444_four_character_codes() {
    assert_eq!(UnifiedProfile::ProRes4444.fourcc(), *b"ap4h");
    assert_eq!(UnifiedProfile::ProRes4444Xq.fourcc(), *b"ap4x");
    assert_eq!(UnifiedProfile::ProRes4444.key(), "prores_4444");
    assert_eq!(UnifiedProfile::ProRes4444Xq.key(), "prores_4444_xq");
    assert!(UnifiedProfile::ProRes4444.is_444());
    assert!(UnifiedProfile::ProRes4444Xq.is_444());
    assert!(!UnifiedProfile::Hq.is_444());
    assert_eq!(
        UnifiedProfile::parse("ap4h"),
        Some(UnifiedProfile::ProRes4444)
    );
    assert_eq!(
        UnifiedProfile::parse("ap4x"),
        Some(UnifiedProfile::ProRes4444Xq)
    );
}
