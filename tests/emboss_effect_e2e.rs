//! The emboss and relief effect, end to end.
//!
//! The test builds real material, casts the relief over it through the
//! command line, and reads the result back. Nothing here is stubbed: the
//! pictures are written and decoded by the product's own engine, and the
//! relief is held against a number computed here from the published
//! geometry of the screen rather than read back from the engine.

use disc_library::media_pipeline::{h264, mkv, mp4};
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

/// Run an operation and read its receipt.
fn run(work: &Path, operation: &str, request: Value) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .current_dir(work)
        .env("DISC_LIBRARY_DATA", work)
        .arg(format!("--{}", operation.replace('_', "-")))
        .arg(request.to_string())
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{operation} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap_or_else(|error| {
        panic!(
            "{operation} answered with unreadable JSON: {error}: {}",
            String::from_utf8_lossy(&output.stdout)
        )
    })
}

/// Run the emboss operation and read its receipt.
fn call(work: &Path, request: Value) -> Value {
    run(work, "emboss_effect", request)
}

/// Run the operation and read the refusal it answers with.
fn refuse(work: &Path, request: Value) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .current_dir(work)
        .env("DISC_LIBRARY_DATA", work)
        .arg("--emboss-effect")
        .arg(request.to_string())
        .output()
        .unwrap();
    assert!(
        !output.status.success(),
        "emboss_effect answered with success where a refusal was due: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8_lossy(&output.stderr).to_string()
}

/// A working folder that belongs to this test alone.
fn work_dir(tag: &str) -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let work = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("bloat/tmp")
        .join(format!("emboss-effect-{tag}-{}-{stamp}", std::process::id()));
    fs::create_dir_all(&work).unwrap();
    work
}

/// Write a picture as a binary PPM.
fn write_ppm(path: &Path, width: usize, height: usize, pixels: &[[u8; 3]]) {
    let mut bytes = format!("P6\n{width} {height}\n255\n").into_bytes();
    for pixel in pixels {
        bytes.extend_from_slice(pixel);
    }
    fs::write(path, bytes).unwrap();
}

/// Read a picture back from a binary PPM.
fn read_ppm(path: &Path) -> (usize, usize, Vec<[u8; 3]>) {
    let bytes = fs::read(path).unwrap();
    let mut at = 0usize;
    let mut fields = Vec::new();
    while fields.len() < 4 {
        while at < bytes.len() && bytes[at].is_ascii_whitespace() {
            at += 1;
        }
        if bytes[at] == b'#' {
            while at < bytes.len() && bytes[at] != b'\n' {
                at += 1;
            }
            continue;
        }
        let start = at;
        while at < bytes.len() && !bytes[at].is_ascii_whitespace() {
            at += 1;
        }
        fields.push(String::from_utf8_lossy(&bytes[start..at]).to_string());
    }
    assert_eq!(fields[0], "P6", "the picture is a binary PPM");
    let width: usize = fields[1].parse().unwrap();
    let height: usize = fields[2].parse().unwrap();
    assert_eq!(fields[3], "255", "the picture carries eight bit samples");
    // The samples begin after the one line that ends the header.
    while at < bytes.len() && bytes[at].is_ascii_whitespace() {
        at += 1;
    }
    let mut pixels = Vec::with_capacity(width * height);
    for index in 0..width * height {
        pixels.push([
            bytes[at + index * 3],
            bytes[at + index * 3 + 1],
            bytes[at + index * 3 + 2],
        ]);
    }
    (width, height, pixels)
}

/// The controls one request names.
struct Relief {
    angle: f64,
    strength: f64,
    depth: f64,
    contrast: f64,
    blend: f64,
    grayscale: bool,
}

impl Default for Relief {
    fn default() -> Self {
        Relief {
            angle: 135.0,
            strength: 50.0,
            depth: 50.0,
            contrast: 50.0,
            blend: 100.0,
            grayscale: false,
        }
    }
}

/// The relief the published geometry lays down over one picture.
///
/// The picture is read as a surface whose height is its luma. The light
/// stands at the angle the request names, measured clockwise from the top
/// of the picture, and the tone of the relief follows the slope of the
/// surface along that light.
fn reference_relief(
    pixels: &[[u8; 3]],
    width: usize,
    height: usize,
    relief: &Relief,
) -> Vec<[u8; 3]> {
    let count = width * height;
    let mut luma = vec![0f64; count];
    let mut chroma_u = vec![0f64; count];
    let mut chroma_v = vec![0f64; count];
    for index in 0..count {
        let red = f64::from(pixels[index][0]);
        let green = f64::from(pixels[index][1]);
        let blue = f64::from(pixels[index][2]);
        let y = 0.299 * red + 0.587 * green + 0.114 * blue;
        luma[index] = y.round().clamp(0.0, 255.0);
        chroma_u[index] = (blue - y) / 1.772;
        chroma_v[index] = (red - y) / 1.402;
    }
    let (sine, cosine) = relief.angle.to_radians().sin_cos();
    let depth_gain = relief.depth / 100.0;
    let strength_gain = relief.strength / 100.0;
    let contrast_gain = 1.0 + relief.contrast / 100.0;
    let blend_gain = relief.blend / 100.0;
    let standing = |sample: f64| -> f64 {
        let tone = ((sample - 127.5) / 255.0 + 0.5).clamp(0.0, 1.0);
        0.5 + (tone - 0.5) * depth_gain
    };
    let mut out = vec![[0u8; 3]; count];
    for line in 0..height {
        let up = line.saturating_sub(1);
        let down = (line + 1).min(height - 1);
        for column in 0..width {
            let left = column.saturating_sub(1);
            let right = (column + 1).min(width - 1);
            let above_left = standing(luma[up * width + left]);
            let above_here = standing(luma[up * width + column]);
            let above_right = standing(luma[up * width + right]);
            let here_left = standing(luma[line * width + left]);
            let here_right = standing(luma[line * width + right]);
            let below_left = standing(luma[down * width + left]);
            let below_here = standing(luma[down * width + column]);
            let below_right = standing(luma[down * width + right]);
            let slope_x = (above_right + 2.0 * here_right + below_right
                - above_left
                - 2.0 * here_left
                - below_left)
                / 4.0;
            let slope_y = (below_left + 2.0 * below_here + below_right
                - above_left
                - 2.0 * above_here
                - above_right)
                / 4.0;
            let slope = -slope_x * sine + slope_y * cosine;
            let mut shade = 0.5 + strength_gain * slope;
            shade = 0.5 + (shade - 0.5) * contrast_gain;
            let shade = shade.clamp(0.0, 1.0);
            let tone = 127.5 + 255.0 * (shade - 0.5);
            let source = luma[line * width + column];
            let shaded = (source + (tone - source) * blend_gain)
                .round()
                .clamp(0.0, 255.0);
            out[line * width + column] = if relief.grayscale {
                [shaded as u8, shaded as u8, shaded as u8]
            } else {
                let index = line * width + column;
                [
                    (shaded + 1.402 * chroma_v[index]).round().clamp(0.0, 255.0) as u8,
                    (shaded - 0.344_136 * chroma_u[index] - 0.714_136 * chroma_v[index])
                        .round()
                        .clamp(0.0, 255.0) as u8,
                    (shaded + 1.772 * chroma_u[index]).round().clamp(0.0, 255.0) as u8,
                ]
            };
        }
    }
    out
}

/// A picture with a bump raised in the middle of it.
fn bump_picture(width: usize, height: usize) -> Vec<[u8; 3]> {
    let mut pixels = Vec::with_capacity(width * height);
    for line in 0..height {
        for column in 0..width {
            let across = (column as f64 - (width as f64 - 1.0) / 2.0).abs();
            let down = (line as f64 - (height as f64 - 1.0) / 2.0).abs();
            let height = 90.0 * (-(across * across + down * down) / 18.0).exp();
            let tone = (60.0 + height).round().clamp(0.0, 255.0) as u8;
            pixels.push([tone, tone, tone]);
        }
    }
    pixels
}

/// A picture that carries colour.
fn colour_picture(width: usize, height: usize) -> Vec<[u8; 3]> {
    let mut pixels = Vec::with_capacity(width * height);
    for line in 0..height {
        for column in 0..width {
            let across = (column as f64 - (width as f64 - 1.0) / 2.0).abs();
            let down = (line as f64 - (height as f64 - 1.0) / 2.0).abs();
            let height = 90.0 * (-(across * across + down * down) / 18.0).exp();
            let red = (40.0 + height).round().clamp(0.0, 255.0) as u8;
            let green = (90.0 + height * 0.6).round().clamp(0.0, 255.0) as u8;
            let blue = (150.0 + height * 0.2).round().clamp(0.0, 255.0) as u8;
            pixels.push([red, green, blue]);
        }
    }
    pixels
}

#[test]
fn a_real_picture_is_raised_by_the_relief_and_the_bytes_match_the_published_geometry() {
    let work = work_dir("picture");
    let width = 24;
    let height = 18;
    let source = work.join("bump.ppm");
    let pixels = bump_picture(width, height);
    write_ppm(&source, width, height, &pixels);
    let before = fs::read(&source).unwrap();

    let relief = Relief {
        angle: 45.0,
        strength: 70.0,
        depth: 80.0,
        contrast: 30.0,
        blend: 100.0,
        grayscale: false,
    };
    let output = work.join("raised.ppm");
    let receipt = call(
        &work,
        json!({
            "source": source,
            "output": output,
            "angle": relief.angle,
            "strength": relief.strength,
            "depth": relief.depth,
            "contrast": relief.contrast,
            "blend": relief.blend,
        }),
    );

    // The receipt tells the truth about the work it did.
    assert_eq!(receipt["operation"], "emboss_effect");
    assert_eq!(receipt["format"], "picture");
    assert_eq!(receipt["width"], width);
    assert_eq!(receipt["height"], height);
    assert_eq!(receipt["frames"], 1);
    assert_eq!(receipt["cast_frames"], 1);
    assert_eq!(receipt["spared_frames"], 0);
    assert_eq!(receipt["settings"]["angle"], 45.0);
    assert_eq!(receipt["settings"]["strength"], 70.0);
    assert_eq!(receipt["settings"]["depth"], 80.0);
    assert_eq!(receipt["settings"]["contrast"], 30.0);
    assert_eq!(receipt["settings"]["blend"], 100.0);
    assert_eq!(receipt["settings"]["grayscale"], false);

    // The source file is never touched.
    assert_eq!(fs::read(&source).unwrap(), before, "the source was written over");

    // The written picture holds the relief the published geometry lays down,
    // and the size of the picture is the size of the source.
    let (read_width, read_height, written) = read_ppm(&output);
    assert_eq!((read_width, read_height), (width, height));
    let expected = reference_relief(&pixels, width, height, &relief);
    for index in 0..written.len() {
        assert_eq!(
            written[index], expected[index],
            "the pixel at {index} does not hold the published relief"
        );
    }

    // The relief changed the picture.
    assert_ne!(written, pixels, "the relief did not change the picture");
}

#[test]
fn sixteen_bit_stills_keep_low_bits_through_png_and_relief() {
    let work = work_dir("deep-still");
    let source = work.join("input.ppm");
    let png = work.join("pass.png");
    let output = work.join("relief.ppm");
    let header = b"P6\n16 16\n65535\n";
    let mut pixels = header.to_vec();
    for i in 0..256u16 {
        // Every sample has the same high byte. Only the low bits form a slope.
        let level = 30_000 + (i % 16).pow(2) / 2;
        pixels.extend_from_slice(&level.to_be_bytes().repeat(3));
    }
    fs::write(&source, &pixels).unwrap();
    call(&work, json!({"source":source, "output":png, "blend":0}));
    assert_eq!(fs::read(&png).unwrap()[24], 16);
    let pass = work.join("pass.ppm");
    call(&work, json!({"source":png, "output":pass, "blend":0}));
    assert_eq!(fs::read(pass).unwrap(), pixels);
    let receipt = call(
        &work,
        json!({"source":png, "output":output, "angle":270,
        "depth":100, "strength":100, "contrast":0, "grayscale":true}),
    );
    assert_eq!(receipt["bit_depth"], 16);
    let bytes = fs::read(output).unwrap();
    let values = bytes.strip_prefix(header).unwrap();
    assert_eq!(values.len(), 256 * 6);
    for x in 1..15 {
        let level = u16::from_be_bytes(values[x * 6..x * 6 + 2].try_into().unwrap());
        assert!(level.abs_diff(32768 + 2 * x as u16) <= 1, "{x}: {level}");
    }
}

#[test]
fn sixteen_bit_movie_preserves_alpha_and_spares_exact_samples() {
    let work = work_dir("deep-movie");
    let source = work.join("input.mov");
    let output = work.join("relief.mov");
    let mut writer = mp4::Mp4Writer::create(&source, 16, 16, 25, &Default::default(), &[]).unwrap();
    writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
    writer.set_video_sample_depth(64);
    writer.set_color_info(9, 16, 9, true);
    let mut raw = Vec::new();
    for i in 0..256u16 {
        raw.extend_from_slice(&(12000 + i).to_be_bytes());
        raw.extend_from_slice(&(30000 + (i % 16).pow(2) / 2).to_be_bytes().repeat(3));
    }
    writer.write_video_sample(&raw, true).unwrap();
    writer.write_video_sample(&raw, true).unwrap();
    writer.finish().unwrap();
    let receipt = call(
        &work,
        json!({"source":source, "output":output, "angle":270,
        "time_range_start":0.0, "time_range_end":0.02, "strength":100, "depth":100, "contrast":0}),
    );
    assert_eq!(receipt["bit_depth"], 16);
    assert_eq!(receipt["cast_frames"], 1);
    assert_eq!(receipt["spared_frames"], 1);
    let tracks = mp4::read_tracks(&output).unwrap();
    let video = tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(video.codec, "b64a");
    assert_eq!(video.color_nclx, Some((9, 16, 9, true)));
    let mut file = fs::File::open(output).unwrap();
    assert_eq!(mp4::read_sample(&mut file, video, 1).unwrap(), raw);
    let cast = mp4::read_sample(&mut file, video, 0).unwrap();
    assert_eq!(cast.len(), raw.len());
    for (i, pixel) in cast.chunks_exact(8).enumerate() {
        assert_eq!(&pixel[..2], &raw[i * 8..i * 8 + 2]);
        let x = i % 16;
        if (1..15).contains(&x) {
            let level = u16::from_be_bytes([pixel[2], pixel[3]]);
            assert!(level.abs_diff(32768 + 2 * x as u16) <= 1, "{x}: {level}");
        }
    }
}

#[test]
fn planar_movie_keeps_coded_chroma_and_studio_range() {
    let work = work_dir("planar");
    let source = work.join("source.mov");
    let output = work.join("emboss.mov");
    let mut writer = mp4::Mp4Writer::create(&source, 16, 16, 25, &Default::default(), &[]).unwrap();
    writer.set_video_codec(*b"Y416", [0; 4], Vec::new());
    writer.set_color_info(9, 18, 9, false);
    let mut raw = Vec::new();
    for i in 0..256u16 {
        raw.extend_from_slice(&(25000 + (i % 16).pow(2) / 2).to_le_bytes());
    }
    // Excursions that cannot survive a round trip through clamped RGB.
    for i in 0..256u16 {
        raw.extend_from_slice(&(60000 + i).to_le_bytes());
    }
    for i in 0..256u16 {
        raw.extend_from_slice(&(1000 + i).to_le_bytes());
    }
    writer.write_video_sample(&raw, true).unwrap();
    writer.write_video_sample(&raw, true).unwrap();
    writer.finish().unwrap();
    let receipt = call(
        &work,
        json!({"source":source, "output":output, "angle":270,
        "depth":100, "strength":100, "contrast":0, "keyframes":[
            {"time":0,"grayscale":false}, {"time":0.04,"grayscale":true}
        ]}),
    );
    assert_eq!(receipt["bit_depth"], 16);
    let tracks = mp4::read_tracks(&output).unwrap();
    let video = tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(video.codec, "Y416");
    assert_eq!(video.color_nclx, Some((9, 18, 9, false)));
    let mut file = fs::File::open(output).unwrap();
    let cast = mp4::read_sample(&mut file, video, 0).unwrap();
    assert_eq!(&cast[512..], &raw[512..]);
    for x in 1..15 {
        let level = u16::from_le_bytes([cast[x * 2], cast[x * 2 + 1]]);
        assert_eq!(level, 32128 + 2 * x as u16);
    }
    let gray = mp4::read_sample(&mut file, video, 1).unwrap();
    assert_eq!(&gray[..512], &cast[..512]);
    assert_eq!(&gray[512..], &32768u16.to_le_bytes().repeat(512));
}

#[test]
fn ten_bit_av1_uses_the_precision_movie_writer() {
    use disc_library::media_pipeline::av1_cpu::Av1SoftwareEncoder;
    let work = work_dir("ten-bit");
    let source = work.join("source.mp4");
    let output = work.join("emboss.mp4");
    let mut encoder = Av1SoftwareEncoder::new(64, 64, 10, 16, 1, 1).unwrap();
    let mut writer = mp4::Mp4Writer::create(&source, 64, 64, 25, &Default::default(), &[]).unwrap();
    writer.set_video_codec(*b"av01", *b"av1C", encoder.av1c_record().to_vec());
    let y: Vec<_> = (0..4096).map(|i| 101u16 + (i % 64) * 7).collect();
    let uv = vec![513; 1024];
    let (packet, key) = encoder.encode_yuv420p_u16(&y, &uv, &uv, true).unwrap();
    writer.write_video_sample(&packet, key).unwrap();
    writer.finish().unwrap();
    let receipt = call(&work, json!({"source":source, "output":output, "angle":90}));
    assert_eq!(receipt["bit_depth"], 10);
    let tracks = mp4::read_tracks(&output).unwrap();
    let video = tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(video.codec, "hvc1");
    let config = disc_library::hevc_av1::parse_hvcc(&video.avcc_record).unwrap();
    assert_eq!(config.bit_depth_luma, 10);
    assert_eq!(config.bit_depth_chroma, 10);
    assert_eq!(video.sizes.len(), 1);
}

#[test]
fn the_light_stands_where_the_request_names_it() {
    let work = work_dir("light");
    let width = 21;
    let height = 21;
    let source = work.join("bump.ppm");
    let pixels = bump_picture(width, height);
    write_ppm(&source, width, height, &pixels);

    // The bump is raised in the middle of the picture. The face that stands
    // against the light is lit and the face that turns away from it is left
    // dark.
    let read_face = |angle: f64| -> (u8, u8) {
        let output = work.join(format!("light-{angle:.0}.ppm"));
        call(
            &work,
            json!({
                "source": source,
                "output": output,
                "angle": angle,
                "strength": 100.0,
                "depth": 100.0,
                "contrast": 0.0,
                "blend": 100.0,
            }),
        );
        let (_, _, written) = read_ppm(&output);
        let middle = width / 2;
        // The face above the peak and the face below it.
        (written[(middle - 3) * width + middle][0], written[(middle + 3) * width + middle][0])
    };

    let (from_above, from_below) = read_face(0.0);
    assert!(
        from_above > from_below,
        "the light from above did not light the top of the bump: {from_above} then {from_below}"
    );
    let (above_light, below_light) = read_face(180.0);
    assert!(
        below_light > above_light,
        "the light from below did not light the bottom of the bump: {above_light} then {below_light}"
    );
}

#[test]
fn a_blend_of_zero_hands_the_source_back_and_a_grey_relief_leaves_the_colour_off() {
    let work = work_dir("blend");
    let width = 16;
    let height = 12;
    let source = work.join("colour.ppm");
    let pixels = colour_picture(width, height);
    write_ppm(&source, width, height, &pixels);

    // A blend of zero hands the picture back as it was.
    let plain = work.join("plain.ppm");
    call(
        &work,
        json!({"source": source, "output": plain, "blend": 0.0}),
    );
    let (_, _, written) = read_ppm(&plain);
    for index in 0..written.len() {
        assert_eq!(written[index], pixels[index], "the pixel at {index} was moved");
    }

    // A grey relief takes the colour off and leaves the shape of the
    // picture alone.
    let grey = work.join("grey.ppm");
    let relief = Relief {
        grayscale: true,
        ..Relief::default()
    };
    call(
        &work,
        json!({
            "source": source,
            "output": grey,
            "angle": relief.angle,
            "strength": relief.strength,
            "depth": relief.depth,
            "contrast": relief.contrast,
            "blend": relief.blend,
            "grayscale": true,
        }),
    );
    let (_, _, written) = read_ppm(&grey);
    for index in 0..written.len() {
        assert_eq!(
            written[index][0], written[index][1],
            "the pixel at {index} kept a colour"
        );
        assert_eq!(
            written[index][1], written[index][2],
            "the pixel at {index} kept a colour"
        );
    }
    let expected = reference_relief(&pixels, width, height, &relief);
    for index in 0..written.len() {
        assert_eq!(
            written[index], expected[index],
            "the pixel at {index} does not hold the published relief"
        );
    }

    // A relief that keeps the colour leaves the hue of the picture alone.
    let colour = work.join("colour-out.ppm");
    call(
        &work,
        json!({"source": source, "output": colour, "angle": 45.0}),
    );
    let (_, _, written) = read_ppm(&colour);
    for index in 0..written.len() {
        let source_red = i16::from(pixels[index][0]);
        let source_blue = i16::from(pixels[index][2]);
        let written_red = i16::from(written[index][0]);
        let written_blue = i16::from(written[index][2]);
        assert!(
            (source_red - source_blue).abs() - (written_red - written_blue).abs() <= 2,
            "the colour of the picture at {index} was turned over"
        );
    }
}

#[test]
fn the_operation_refuses_a_request_it_cannot_honour_and_writes_nothing() {
    let work = work_dir("refuse");
    let width = 12;
    let height = 9;
    let source = work.join("bump.ppm");
    let pixels = bump_picture(width, height);
    write_ppm(&source, width, height, &pixels);
    let before = fs::read(&source).unwrap();

    // An angle below the floor is refused.
    let output = work.join("raised.ppm");
    let error = refuse(
        &work,
        json!({"source": source, "output": output, "angle": -1.0}),
    );
    assert!(error.contains("angle"), "the refusal named {error}");
    assert!(!output.exists(), "the refusal wrote the output anyway");

    // A control the operation does not know is refused.
    let error = refuse(
        &work,
        json!({"source": source, "output": output, "tilt": 12.0}),
    );
    assert!(error.contains("tilt"), "the refusal named {error}");
    assert!(!output.exists(), "the refusal wrote the output anyway");

    // A source that is not there is refused.
    let error = refuse(
        &work,
        json!({"source": work.join("missing.ppm"), "output": output}),
    );
    assert!(error.contains("missing.ppm"), "the refusal named {error}");
    assert!(!output.exists(), "the refusal wrote the output anyway");

    // A file that is already there is never written over.
    let existing = work.join("taken.ppm");
    fs::write(&existing, b"held").unwrap();
    let error = refuse(
        &work,
        json!({"source": source, "output": existing}),
    );
    assert!(!error.is_empty(), "the refusal said nothing");
    assert_eq!(
        fs::read(&existing).unwrap(),
        b"held",
        "the file that was already there was written over"
    );

    // The source is untouched by every refusal.
    assert_eq!(fs::read(&source).unwrap(), before, "the source was written over");
}

#[test]
fn a_real_movie_keeps_its_sound_its_timing_and_its_resolution() {
    let work = work_dir("movie");
    let source = movie(&work);
    let before = mp4::read_tracks(&source).expect("source tracks");
    let source_video = before.iter().find(|track| track.is_video()).expect("video");
    let source_pictures = source_video.sizes.len();
    let source_rate = (source_video.timescale, source_video.sample_delta);
    let source_sound = before.iter().filter(|track| track.is_audio()).count();
    let source_chapters = mp4::read_chapters(&source).expect("source chapters");
    assert_eq!(source_sound, 1, "the movie holds one sound track");
    assert_eq!(source_chapters.len(), 2, "the movie holds two markers");

    let output = work.join("raised.mp4");
    let receipt = call(
        &work,
        json!({
            "source": source,
            "output": output,
            "angle": 45.0,
            "strength": 80.0,
            "depth": 60.0,
            "contrast": 20.0,
            "blend": 100.0,
        }),
    );

    // The picture keeps the shape and the rate of the source.
    let tracks = mp4::read_tracks(&output).expect("result tracks");
    let video = tracks.iter().find(|track| track.is_video()).expect("video");
    assert_eq!(
        (video.width, video.height),
        (source_video.width, source_video.height),
        "the picture changed shape"
    );
    let (source_width, source_height) = (
        source_video.width as usize,
        source_video.height as usize,
    );
    assert_eq!((video.timescale, video.sample_delta), source_rate);
    assert_eq!(video.sizes.len(), source_pictures);
    assert_eq!(receipt["width"], source_video.width);
    assert_eq!(receipt["height"], source_video.height);
    assert_eq!(receipt["format"], "video");

    // The sound and the markers travel with the movie.
    assert_eq!(
        tracks.iter().filter(|track| track.is_audio()).count(),
        source_sound
    );
    let chapters = mp4::read_chapters(&output).expect("result chapters");
    assert_eq!(chapters.len(), source_chapters.len());
    for (read, written) in chapters.iter().zip(source_chapters.iter()) {
        assert_eq!(read.start_ms, written.start_ms);
        assert_eq!(read.label, written.label);
    }

    // The receipt counts the pictures the relief was cast over.
    assert_eq!(receipt["frames"], source_pictures);
    assert_eq!(receipt["cast_frames"], source_pictures);
    assert_eq!(receipt["spared_frames"], 0);

    // The picture came back with a relief cast over it.
    let (width, height, luma) = first_picture(&output);
    assert_eq!((width, height), (source_width, source_height));
    assert!(
        luma.iter().any(|sample| *sample > 16),
        "the written picture holds nothing but black"
    );
}

#[test]
fn eight_bit_movie_writes_matroska_with_relief_sound_and_chapters() {
    let work = work_dir("matroska");
    let source = movie(&work);
    let destination = work.join("exports");
    fs::create_dir(&destination).unwrap();
    let unsupported = destination.join("manual-output.avi");
    let error = refuse(&work, json!({"source":source,"output":unsupported}));
    assert!(error.contains("video output"), "{error}");
    assert_eq!(fs::read_dir(&destination).unwrap().count(), 0);

    let output = destination.join("manual-output.mkv");
    let receipt = call(&work, json!({"source":source,"output":output,"angle":90.0}));
    assert_eq!(receipt["output"], json!(output));
    assert_eq!(receipt["bit_depth"], 8);
    assert_eq!(fs::read_dir(&destination).unwrap().count(), 1);
    assert!(fs::read(&output).unwrap().starts_with(b"\x1a\x45\xdf\xa3"));
    assert_eq!(receipt["container"], "mkv");

    let media = mkv::read_mkv_media(&output).expect("Matroska movie");
    let video = media.tracks.iter().find(|t| t.track_type == 1).unwrap();
    let audio = media.tracks.iter().find(|t| t.track_type == 2).unwrap();
    let blocks: Vec<_> = media
        .blocks
        .iter()
        .filter(|b| b.track_number == video.track_number)
        .collect();
    let tracks = mp4::read_tracks(&source).unwrap();
    let original = tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(blocks.len(), original.sizes.len());
    assert_eq!(receipt["cast_frames"], blocks.len());
    for (index, block) in blocks.iter().enumerate() {
        let ticks = index as u64 * u64::from(original.sample_delta);
        assert_eq!(block.pts_ms, ticks * 1000 / u64::from(original.timescale));
    }
    let mut decoder = h264::BaselineH264Decoder::from_avcc(&video.codec_private).unwrap();
    let picture = decoder.decode_avcc_sample(&blocks[0].data).unwrap();
    assert_eq!((picture.width, picture.height), (320, 240));
    assert!(picture.y != first_picture(&source).2, "missing relief");
    let sound = tracks.iter().find(|t| t.is_audio()).unwrap();
    let samples = media
        .blocks
        .iter()
        .filter(|b| b.track_number == audio.track_number);
    let mut file = fs::File::open(&source).unwrap();
    assert!(!sound.sizes.is_empty());
    assert_eq!(samples.clone().count(), sound.sizes.len());
    for (index, block) in samples.enumerate() {
        assert_eq!(
            block.data,
            mp4::read_sample(&mut file, sound, index).unwrap()
        );
    }
    let chapters = mp4::read_chapters(&source).unwrap();
    assert_eq!(media.chapters.len(), chapters.len());
    for (written, original) in media.chapters.iter().zip(chapters) {
        assert_eq!(written.start_ms, original.start_ms);
        assert_eq!(written.label, original.label);
    }
}

#[test]
fn a_time_range_spares_the_pictures_outside_it_and_keyframes_move_the_light() {
    let work = work_dir("range");
    let source = movie(&work);
    let output = work.join("raised.mp4");
    let receipt = call(
        &work,
        json!({
            "source": source,
            "output": output,
            "angle": 0.0,
            "time_range_start": 0.0,
            "time_range_end": 0.2,
        }),
    );
    assert_eq!(receipt["time_range"]["start"], 0.0);
    assert_eq!(receipt["time_range"]["end"], 0.2);
    let frames = receipt["frames"].as_u64().expect("the frame count is a number");
    let cast = receipt["cast_frames"].as_u64().expect("the cast count is a number");
    let spared = receipt["spared_frames"].as_u64().expect("the spared count is a number");
    assert_eq!(cast + spared, frames, "the receipt does not account for every picture");
    assert!(cast > 0, "no picture was relieved");
    assert!(spared > 0, "no picture was spared");
    assert!(cast < frames, "the range spared nothing");

    // The keyframes are named and they carry the light with them.
    let keyed = work.join("keyed.mp4");
    let receipt = call(
        &work,
        json!({
            "source": source,
            "output": keyed,
            "angle": 0.0,
            "keyframes": [
                {"time": 0.0, "angle": 0.0},
                {"time": 10.0, "angle": 180.0}
            ],
        }),
    );
    assert_eq!(receipt["keyframes"], 2);
    assert_eq!(receipt["cast_frames"], receipt["frames"]);
}

#[test]
fn the_settings_registry_carries_the_operations_own_defaults() {
    let work = work_dir("registry");
    let width = 12;
    let height = 9;
    let source = work.join("bump.ppm");
    write_ppm(&source, width, height, &bump_picture(width, height));

    // The registry knows the operation and ships it with empty defaults, so
    // an untouched install answers with the engine's own settings.
    let untouched = settings_get(&work, "emboss_effect");
    assert_eq!(untouched["value"], json!("{}"));
    assert_eq!(untouched["origin"], "built-in default");

    // Saved defaults reach the operation.
    settings_set(
        &work,
        "emboss_effect",
        "{\"angle\":200.0,\"strength\":80.0,\"blend\":90.0}",
    );
    let saved = settings_get(&work, "emboss_effect");
    assert_eq!(saved["origin"], "user override");
    let output = work.join("saved.ppm");
    let receipt = call(&work, json!({"source": source, "output": output}));
    assert_eq!(receipt["settings"]["angle"], 200.0);
    assert_eq!(receipt["settings"]["strength"], 80.0);
    assert_eq!(receipt["settings"]["blend"], 90.0);

    // A field the request names itself outranks the saved default.
    let output = work.join("explicit.ppm");
    let receipt = call(
        &work,
        json!({"source": source, "output": output, "angle": 15.0}),
    );
    assert_eq!(receipt["settings"]["angle"], 15.0);
    assert_eq!(receipt["settings"]["strength"], 80.0);

    // A saved default that names a file is refused, so a saved default
    // never points the operation at a file of its own.
    let refused = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &work)
        .arg("--settings-set")
        .arg("emboss_effect={\"source\":\"/tmp/a.ppm\"}")
        .output()
        .unwrap();
    assert!(
        !refused.status.success(),
        "a saved default that named a file was taken"
    );
    let error = String::from_utf8_lossy(&refused.stderr).to_string();
    assert!(error.contains("source"), "the refusal named {error}");
}

/// Read one setting out of the registry.
fn settings_get(work: &Path, key: &str) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", work)
        .arg("--settings-get")
        .arg(key)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "the registry reads {key}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

/// Save one setting in the registry.
fn settings_set(work: &Path, key: &str, value: &str) {
    let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", work)
        .arg("--settings-set")
        .arg(format!("{key}={value}"))
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "the registry saves {key}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn the_operation_answers_over_the_rpc_surface() {
    let work = work_dir("rpc");
    let width = 14;
    let height = 10;
    let source = work.join("bump.ppm");
    write_ppm(&source, width, height, &bump_picture(width, height));
    let server = Mcp::start();

    // The operation is in the tool catalog with the schema it reads.
    let listed = server.post(&json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}));
    let tools = listed["result"]["tools"]
        .as_array()
        .expect("the tool list is an array");
    let tool = tools
        .iter()
        .find(|tool| tool["name"] == "emboss_effect")
        .expect("the operation is in the catalog");
    let schema = &tool["inputSchema"];
    let properties = &schema["properties"];
    assert_eq!(properties["source"]["type"], "string");
    assert_eq!(properties["output"]["type"], "string");
    assert_eq!(properties["angle"]["minimum"], 0.0);
    for key in ["angle", "strength", "depth", "contrast", "blend"] {
        assert!(
            properties[key].get("maximum").is_none(),
            "the emboss control {key} carries no artificial cap: {}",
            properties[key]
        );
    }
    assert_eq!(properties["grayscale"]["type"], "boolean");
    assert!(
        properties["workers"].get("maximum").is_none(),
        "the worker count carries no artificial cap"
    );
    assert_eq!(properties["bitrate_kbps"]["minimum"], 1);
    assert_eq!(properties["time_range_start"]["type"], "number");
    assert_eq!(properties["time_range_end"]["type"], "number");
    assert_eq!(properties["keyframes"]["type"], "array", "the keyframes are named");

    // The operation answers over the wire.
    let output = work.join("raised.ppm");
    let answered = server.post(&json!({
        "jsonrpc":"2.0",
        "id":2,
        "method":"tools/call",
        "params":{"name":"emboss_effect","arguments":{
            "source": source,
            "output": output,
            "angle": 30.0,
            "strength": 60.0,
            "depth": 70.0,
            "contrast": 20.0,
            "blend": 90.0,
            "grayscale": false,
            "workers": 2
        }}
    }));
    let text = answered["result"]["content"][0]["text"]
        .as_str()
        .expect("the answer carries text");
    let receipt: Value = serde_json::from_str(text).expect("the receipt is JSON");
    assert_eq!(receipt["operation"], "emboss_effect");
    assert_eq!(receipt["width"], width);
    assert_eq!(receipt["height"], height);
    assert_eq!(receipt["settings"]["angle"], 30.0);
    assert!(output.exists(), "the operation wrote no picture");

    // A relief control above its old ceiling is honoured over the wire,
    // because the served contract carries no ceiling.
    let uncapped = work.join("uncapped.ppm");
    let answered = server.post(&json!({
        "jsonrpc":"2.0",
        "id":3,
        "method":"tools/call",
        "params":{"name":"emboss_effect","arguments":{
            "source": source,
            "output": uncapped,
            "angle": 900.0
        }}
    }));
    assert_eq!(
        answered["result"]["isError"], false,
        "the operation refused a control it no longer caps: {answered}"
    );
    let receipt: Value = serde_json::from_str(
        answered["result"]["content"][0]["text"]
            .as_str()
            .expect("the answer carries text"),
    )
    .expect("the receipt is JSON");
    assert_eq!(receipt["settings"]["angle"], 900.0);
    assert!(uncapped.exists(), "the uncapped request wrote no picture");

    // A request the operation cannot honour is refused over the wire, and
    // nothing is written.
    let refused = work.join("refused.ppm");
    let answered = server.post(&json!({
        "jsonrpc":"2.0",
        "id":"below-floor",
        "method":"tools/call",
        "params":{"name":"emboss_effect","arguments":{
            "source": source,
            "output": refused,
            "angle": -1.0
        }}
    }));
    assert_eq!(
        answered["result"]["isError"], true,
        "the operation answered with success where a refusal was due"
    );
    assert!(!refused.exists(), "the refusal wrote the output anyway");

    let clip = movie(&work);
    let unsupported = work.join("relief.webm");
    let rejected = server.post(&json!({
        "jsonrpc":"2.0","id":"unsupported","method":"tools/call",
        "params":{"name":"emboss_effect","arguments":{"source":clip,"output":unsupported}}
    }));
    assert_eq!(rejected["result"]["isError"], true, "{rejected}");
    assert!(!unsupported.exists());
    let matroska = work.join("relief.MkV");
    let exported = server.post(&json!({
        "jsonrpc":"2.0","id":"retry","method":"tools/call",
        "params":{"name":"emboss_effect","arguments":{"source":clip,"output":matroska}}
    }));
    assert_eq!(exported["result"]["isError"], false, "{exported}");
    assert_eq!(exported["result"]["structuredContent"]["container"], "mkv");
    assert_eq!(mkv::read_mkv_media(&matroska).unwrap().chapters.len(), 2);

    let ready = server.post(&json!({"jsonrpc":"2.0","id":4,"method":"tools/list"}));
    let tools = ready["result"]["tools"].as_array().unwrap();
    for name in ["emboss_effect", "halftone_print"] {
        assert!(tools.iter().any(|tool| tool["name"] == name));
    }
    let screened = work.join("screened.ppm");
    let other = server.post(&json!({
        "jsonrpc":"2.0","id":5,"method":"tools/call",
        "params":{"name":"halftone_print","arguments":{"source":source,"output":screened}}
    }));
    assert_eq!(other["result"]["isError"], false, "{other}");
    assert_eq!(read_ppm(&screened).2.len(), width * height);
}

/// The served MCP surface, so the operation can be proved over the wire.
struct Mcp {
    port: u16,
    key: String,
    data: PathBuf,
    child: Child,
}

impl Mcp {
    /// Start the server on a free loopback port.
    ///
    /// The MCP door is a saved setting, so the settings file is written with
    /// the switch on, and the bearer key appears once the server has
    /// configured itself.
    fn start() -> Mcp {
        let data = work_dir("mcp");
        // The settings file is line based and the tenth line is the MCP
        // switch.
        fs::write(
            data.join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
        )
        .expect("the settings file is written");
        let listener = TcpListener::bind("127.0.0.1:0").expect("a free port is found");
        let port = listener.local_addr().expect("the port is reported").port();
        drop(listener);
        let mut child = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .current_dir(&data)
            .arg("--serve")
            .arg(port.to_string())
            .env("DISC_LIBRARY_DATA", &data)
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("the server starts");
        let mut stdout = BufReader::new(child.stdout.take().expect("the server prints its address"));
        let mut line = String::new();
        stdout.read_line(&mut line).expect("the address line arrives");
        assert!(
            line.contains(&format!("127.0.0.1:{port}")),
            "the server serves on its own port: {line}"
        );
        let mut key = String::new();
        for _ in 0..200 {
            if let Ok(text) = fs::read_to_string(data.join("server.key")) {
                key = text.trim().to_string();
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(!key.is_empty(), "the bearer key is written once the server is ready");
        Mcp {
            port,
            key,
            data,
            child,
        }
    }

    /// One JSON-RPC request, answered with its parsed body.
    fn post(&self, body: &Value) -> Value {
        let mut stream =
            TcpStream::connect(("127.0.0.1", self.port)).expect("the server is reachable");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("the read timeout is set");
        let payload = body.to_string();
        let head = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            self.key,
            payload.len()
        );
        stream.write_all(head.as_bytes()).expect("the request is sent");
        stream.write_all(payload.as_bytes()).expect("the request body is sent");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("the response arrives");
        let split = raw
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("the response is a whole HTTP message");
        serde_json::from_slice(&raw[split + 4..]).unwrap_or_else(|error| {
            panic!(
                "the response parses: {error}: {}",
                String::from_utf8_lossy(&raw[split + 4..])
            )
        })
    }
}

impl Drop for Mcp {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = fs::remove_dir_all(&self.data);
    }
}

/// A sound track the mixer can lay under a picture.
fn wave(path: &Path) {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36u32 + 8192 * 4).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&48_000u32.to_le_bytes());
    bytes.extend_from_slice(&192_000u32.to_le_bytes());
    bytes.extend_from_slice(&4u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&(8192u32 * 4).to_le_bytes());
    for index in 0..8192usize {
        let sample = (((index % 97) as i16) - 48) * 400;
        bytes.extend_from_slice(&sample.to_le_bytes());
        bytes.extend_from_slice(&(-sample).to_le_bytes());
    }
    fs::write(path, bytes).unwrap();
}

/// A real movie: a picture, a sound track and chapter markers.
fn movie(work: &Path) -> PathBuf {
    let picture = work.join("picture.m2v");
    fs::write(
        &picture,
        disc_library::media_pipeline::mpeg2::generate_mpeg2_clip(
            &disc_library::media_pipeline::mpeg2::Mpeg2ClipSpec {
                width: 320,
                height: 240,
                aspect: disc_library::media_pipeline::mpeg2::VideoAspect::Ratio4x3,
                frame_count: 12,
                telecined: false,
                letterboxed: false,
                luma_level: 100,
            },
        ),
    )
    .unwrap();
    let sound = work.join("sound.wav");
    wave(&sound);
    let mixed = work.join("mixed.mp4");
    run(
        work,
        "studio_audio_mixer",
        json!({"source":picture,"output":mixed,"media":true,
        "tracks":[{"source":picture},{"source":sound}]}),
    );
    let marked = work.join("marked.mp4");
    run(
        work,
        "interchange_atoms",
        json!({"source":mixed,"output":marked,
        "chapters":[{"start_ms":0,"label":"Opening"},{"start_ms":400,"label":"Middle"}]}),
    );
    marked
}

/// The first picture of a movie, as it comes back out of the decoder.
fn first_picture(path: &Path) -> (usize, usize, Vec<u8>) {
    let tracks = mp4::read_tracks(path).expect("read_tracks");
    let video = tracks.iter().find(|track| track.is_video()).expect("video");
    let mut decoder = h264::BaselineH264Decoder::from_avcc(&video.avcc_record).expect("decoder");
    let mut file = fs::File::open(path).unwrap();
    let sample = mp4::read_sample(&mut file, video, 0).expect("sample");
    let picture = decoder.decode_avcc_sample(&sample).expect("decode");
    (picture.width, picture.height, picture.y)
}
