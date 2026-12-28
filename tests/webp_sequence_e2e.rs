//! End-to-end WebP image-sequence export on real media.
//!
//! The fixture is a real uncompressed RGBA movie written by the product's own
//! encoder; the exports are driven through the command line and the served
//! RPC surface and read back with the product's own WebP decoder, so the
//! pictures are proved to survive the trip rather than merely reported.

#![allow(dead_code)]

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde_json::{json, Value};

use disc_library::media_pipeline::mp4::{Mp4Brand, Mp4Writer};
use disc_library::media_pipeline::mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
use disc_library::media_pipeline::types::MediaTags;
use disc_library::preview_stills::decode_webp_bytes;
use disc_library::time_remap::{Colour, Picture};

const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;
const FRAMES: usize = 3;
const FPS: u32 = 24;

/// The colour every fixture pixel carries.
const RED: u16 = 0xE0_00;
const GREEN: u16 = 0x40_00;
const BLUE: u16 = 0x80_00;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh folder inside the lane's bloat tree, removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("webp-sequence-scratch")
            .join(format!("{label}-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("the scratch folder is created");
        Scratch(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn data(&self) -> PathBuf {
        let data = self.0.join("data");
        fs::create_dir_all(&data).expect("the data folder is created");
        data
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// ---------------------------------------------------------------------------
// Fixtures: a real movie written by the product's own encoder.
// ---------------------------------------------------------------------------

/// The alpha value of one fixture pixel.
fn fixture_alpha(frame: usize, x: u32) -> u16 {
    match frame {
        // A fully opaque picture.
        0 => 65_535,
        // A half transparent picture.
        1 => 32_768,
        // A picture that fades across its width, so no two columns agree.
        _ => (((x + 1) * 65_535) / (WIDTH + 1)) as u16,
    }
}

/// A fixture picture with its alpha plane.
fn fixture_picture(frame: usize) -> Picture {
    let pixels = (0..(WIDTH as usize * HEIGHT as usize))
        .map(|_| Colour::new(RED, GREEN, BLUE))
        .collect();
    let alpha = (0..(WIDTH as usize * HEIGHT as usize))
        .map(|index| {
            let x = (index % WIDTH as usize) as u32;
            fixture_alpha(frame, x)
        })
        .collect();
    Picture::with_alpha(WIDTH, HEIGHT, pixels, Some(alpha)).expect("the fixture picture is built")
}

/// The fixture pictures, one per frame.
fn fixture_pictures() -> Vec<Picture> {
    (0..FRAMES).map(fixture_picture).collect()
}

/// Write a real uncompressed RGBA movie that carries an alpha channel.
///
/// The uncompressed format keeps every sample exactly, so a test that
/// measures the written picture measures the export and nothing else.
fn write_uncompressed_rgba(path: &Path, pictures: &[Picture]) {
    let mut writer = Mp4Writer::create(
        path,
        pictures[0].width(),
        pictures[0].height(),
        FPS,
        &MediaTags::default(),
        &[],
    )
    .expect("the uncompressed writer starts");
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
    for picture in pictures {
        let mut sample = Vec::with_capacity(picture.pixels().len() * 8);
        for (index, colour) in picture.pixels().iter().enumerate() {
            let alpha = picture
                .alpha()
                .and_then(|plane| plane.get(index))
                .copied()
                .unwrap_or(65_535);
            sample.extend_from_slice(&alpha.to_be_bytes());
            sample.extend_from_slice(&colour.r.to_be_bytes());
            sample.extend_from_slice(&colour.g.to_be_bytes());
            sample.extend_from_slice(&colour.b.to_be_bytes());
        }
        writer
            .write_video_sample(&sample, true)
            .expect("the uncompressed frame is written");
    }
    writer.finish().expect("the uncompressed movie is closed");
}

/// The colour sample as the exporter writes it.
fn eight_bit(colour: u16) -> u8 {
    ((u32::from(colour) * 255 + 32768) / 65535) as u8
}

/// Read one written picture back with the product's own decoder.
fn read_webp(path: &Path) -> disc_library::preview_media_io::FrameData {
    let bytes = fs::read(path).expect("the written picture is there");
    decode_webp_bytes(&bytes, 0).expect("the written picture decodes")
}

// ---------------------------------------------------------------------------
// Command line and served RPC helpers.
// ---------------------------------------------------------------------------

fn command(data: &Path, args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.args(args).env("DISC_LIBRARY_DATA", data);
    command.env("XDG_DATA_HOME", data.join("xdg-data"));
    command.env("XDG_CONFIG_HOME", data.join("xdg-config"));
    command.env("XDG_CACHE_HOME", data.join("xdg-cache"));
    command.env_remove("DISC_LIBRARY_WEBP_SEQUENCE");
    command.env_remove("DISC_LIBRARY_WEBP_SEQUENCE_MODE");
    command.env_remove("DISC_LIBRARY_WEBP_SEQUENCE_QUALITY");
    command.env_remove("DISC_LIBRARY_WEBP_SEQUENCE_ALPHA");
    command
}

fn combined(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn cli_ok(data: &Path, args: &[&str]) -> Value {
    let output = command(data, args)
        .output()
        .expect("the product binary runs");
    assert!(
        output.status.success(),
        "the command {args:?} succeeds: {}",
        combined(&output)
    );
    let text = String::from_utf8(output.stdout).expect("the answer is UTF-8");
    serde_json::from_str(text.trim())
        .unwrap_or_else(|e| panic!("the command {args:?} answers with JSON: {e}: {text}"))
}

fn cli_fails(data: &Path, args: &[&str]) -> String {
    let output = command(data, args)
        .output()
        .expect("the product binary runs");
    assert!(
        !output.status.success(),
        "the command {args:?} must fail: {}",
        combined(&output)
    );
    combined(&output)
}

/// Run the operation through the command line.
fn export(data: &Path, request: Value) -> Value {
    let payload = request.to_string();
    cli_ok(data, &["--webp-sequence", &payload])
}

// ---------------------------------------------------------------------------
// The operation itself.
// ---------------------------------------------------------------------------

#[test]
fn the_command_line_writes_a_lossless_webp_sequence() {
    let scratch = Scratch::new("lossless");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    let output = root.join("sequence");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "mode": "lossless",
            "alpha": "keep",
        }),
    );
    assert_eq!(answer["mode"], json!("lossless"));
    assert_eq!(answer["alpha"], json!("keep"));
    assert_eq!(answer["source_has_alpha"], json!(true));
    assert_eq!(answer["alpha_written"], json!(true));
    assert_eq!(answer["frames"], json!(FRAMES));
    assert_eq!(answer["width"], json!(WIDTH as usize));
    assert_eq!(answer["height"], json!(HEIGHT as usize));
    assert_eq!(answer["written_width"], json!(WIDTH as usize));
    assert_eq!(answer["written_height"], json!(HEIGHT as usize));
    assert_eq!(answer["fps"], json!(FPS));
    assert_eq!(answer["fps_denominator"], json!(1));

    // The pictures are named and numbered the way the caller asked for.
    let names = answer["files"]
        .as_array()
        .expect("the answer names the written files")
        .iter()
        .map(|file| {
            Path::new(file.as_str().expect("a file name"))
                .file_name()
                .expect("a file name")
                .to_string_lossy()
                .to_string()
        })
        .collect::<Vec<String>>();
    assert_eq!(
        names,
        vec!["frame0001.webp", "frame0002.webp", "frame0003.webp"]
    );

    // Every picture carries the pixels of its own frame.
    for (frame, name) in names.iter().enumerate() {
        let picture = read_webp(&output.join(name));
        assert_eq!(picture.width, WIDTH, "the picture {name} keeps its width");
        assert_eq!(
            picture.height, HEIGHT,
            "the picture {name} keeps its height"
        );
        assert!(
            picture.has_alpha,
            "the picture {name} carries its alpha plane"
        );
        for pixel in 0..(WIDTH as usize * HEIGHT as usize) {
            let x = (pixel % WIDTH as usize) as u32;
            let expected_alpha = fixture_alpha(frame, x);
            let actual_alpha = picture.rgba16[pixel * 4 + 3];
            assert_eq!(
                actual_alpha,
                u16::from(expected_alpha >> 8) * 257,
                "the picture {name} pixel {pixel} keeps its alpha"
            );
            assert_eq!(
                picture.rgb[pixel * 3],
                eight_bit(RED),
                "the picture {name} pixel {pixel} keeps its red"
            );
            assert_eq!(
                picture.rgb[pixel * 3 + 1],
                eight_bit(GREEN),
                "the picture {name} pixel {pixel} keeps its green"
            );
            assert_eq!(
                picture.rgb[pixel * 3 + 2],
                eight_bit(BLUE),
                "the picture {name} pixel {pixel} keeps its blue"
            );
        }
    }
}

#[test]
fn lossless_discard_is_opaque_in_the_payload_and_the_report() {
    let scratch = Scratch::new("opaque");
    let source = scratch.path().join("source.mov");
    let output = scratch.path().join("opaque");
    let data = scratch.data();
    write_uncompressed_rgba(&source, &fixture_pictures());
    cli_ok(&data, &["--settings-set", "webp_sequence.alpha=discard"]);
    let answer = export(
        &data,
        json!({
            "source":source, "output":output, "frame_start":1, "frame_count":1
        }),
    );
    assert_eq!(answer["source_has_alpha"], true);
    assert_eq!(answer["alpha_written"], false);
    let path = output.join("frame0001.webp");
    let mut file = fs::read(&path).unwrap();
    assert_eq!(&file[12..16], b"VP8L");
    assert_eq!(file[24] & 0x10, 0, "VP8L alpha flag");
    assert!(!read_webp(&path).has_alpha);
    // Force the decoder to expose the actual samples even if the encoder
    // only changed the hint and left transparent pixels in the stream.
    file[24] |= 0x10;
    let decoded = decode_webp_bytes(&file, 0).unwrap();
    for rgba in decoded.rgba16.chunks_exact(4) {
        assert_eq!(rgba[3], u16::MAX);
        assert_eq!(rgba[1], u16::from(eight_bit(GREEN)) * 257);
    }
}

#[test]
fn lossy_alpha_keeps_each_sample_across_odd_rows_and_columns() {
    let scratch = Scratch::new("odd");
    let source = scratch.path().join("odd.mov");
    let output = scratch.path().join("out");
    let (w, h) = (17, 19);
    let pixels = vec![Colour::new(RED, GREEN, BLUE); w * h];
    let alpha: Vec<u16> = (0..w * h).map(|i| (i % 256) as u16 * 257).collect();
    let picture = Picture::with_alpha(w as u32, h as u32, pixels, Some(alpha.clone())).unwrap();
    write_uncompressed_rgba(&source, &[picture]);
    let answer = export(
        &scratch.data(),
        json!({
            "source":source, "output":output, "mode":"lossy", "alpha":"keep"
        }),
    );
    assert_eq!(answer["alpha_written"], true);
    let frame = read_webp(&output.join("frame0001.webp"));
    assert!(frame.has_alpha);
    assert_eq!((frame.width, frame.height), (18, 20));
    for y in 0..20 {
        for x in 0..18 {
            let expected = alpha[y.min(h - 1) * w + x.min(w - 1)];
            assert_eq!(
                frame.rgba16[4 * (y * 18 + x) + 3],
                expected,
                "pixel {x}, {y}"
            );
        }
    }
}

#[test]
fn boundary_numbering_and_parallel_resampling_keep_order_and_bytes() {
    let scratch = Scratch::new("numbers");
    let data = scratch.data();
    let source = scratch.path().join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let mut reference = Vec::new();
    for mode in ["standard", "performance", "yolo"] {
        let output = scratch.path().join(mode);
        let request = json!({
            "source":source, "output":output, "frame_rate":"48", "start_number":u32::MAX
        });
        let answer = cli_ok(
            &data,
            &[
                "--memory-budget-mode",
                mode,
                "--webp-sequence",
                &request.to_string(),
            ],
        );
        assert_eq!(answer["frames"], 6);
        assert_eq!(fs::read_dir(&output).unwrap().count(), 6);
        let cores = std::thread::available_parallelism().unwrap().get();
        let threads = answer["encode_threads"].as_u64().unwrap() as usize;
        assert!(
            (cores.min(2)..=cores.min(6)).contains(&threads),
            "{mode}: {threads} threads"
        );
        if mode == "yolo" {
            assert_eq!(threads, cores.min(6));
        }
        let mut total = 0;
        for i in 0..6 {
            let number = u64::from(u32::MAX) + i as u64;
            let path = output.join(format!("frame{number}.webp"));
            assert_eq!(answer["files"][i], json!(path));
            let frame = read_webp(&path);
            assert_eq!(frame.rgba16[3], (fixture_alpha(i / 2, 0) >> 8) * 257);
            let bytes = fs::read(&path).unwrap();
            total += bytes.len();
            if mode == "standard" {
                reference.push(bytes);
            } else {
                assert_eq!(bytes, reference[i]);
            }
        }
        assert_eq!(answer["bytes_written"], total);
    }
}

#[test]
fn invalid_names_and_numeric_overflow_never_reach_the_filesystem() {
    let scratch = Scratch::new("confined");
    let data = scratch.data();
    let source = scratch.path().join("source.mov");
    let output = scratch.path().join("sequence");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let outside = scratch.path().join("outside");
    fs::create_dir(&outside).unwrap();
    for mut request in [
        json!({"prefix":"../outside/escaped-"}),
        json!({"prefix":r"..\outside\escaped-"}),
        json!({"prefix":outside.join("absolute-")}),
        json!({"prefix":"C:drive-"}),
        json!({"prefix":"frame:stream"}),
        json!({"digits":u32::MAX}),
        json!({"digits":0}),
        json!({"start_number":u64::from(u32::MAX)+1}),
        json!({"frame_count":-1}),
        json!({"frame_rate":"1e-40"}),
    ] {
        request["source"] = json!(source);
        request["output"] = json!(output);
        cli_fails(&data, &["--webp-sequence", &request.to_string()]);
        assert!(!output.exists(), "{request}");
        assert_eq!(fs::read_dir(&outside).unwrap().count(), 0);
    }
    cli_fails(
        &data,
        &["--settings-set", "webp_sequence.prefix=../outside/"],
    );
    cli_fails(
        &data,
        &[
            "--settings-set",
            r#"webp_sequence={"prefix":"../outside/"}"#,
        ],
    );
    let valid = export(
        &data,
        json!({"source":source, "output":output, "prefix":"clip-"}),
    );
    assert_eq!(valid["frames"], FRAMES);
}

#[test]
fn replacing_an_existing_file_does_not_follow_a_link() {
    let scratch = Scratch::new("links");
    let source = scratch.path().join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = scratch.path().join("out");
    fs::create_dir(&output).unwrap();
    let sibling = scratch.path().join("unrelated.webp");
    fs::write(&sibling, b"unrelated").unwrap();
    let destination = output.join("frame0001.webp");
    fs::hard_link(&sibling, &destination).unwrap();
    export(
        &scratch.data(),
        json!({"source":source, "output":output, "frame_count":1}),
    );
    assert_eq!(fs::read(sibling).unwrap(), b"unrelated");
    assert_eq!(read_webp(&destination).width, WIDTH);
}

#[test]
fn raw_timed_hevc_uses_its_signalled_geometry_and_rate() {
    use disc_library::media_pipeline::hevc::HevcPrecisionIntraEncoder;
    use disc_library::time_remap::{ChromaSubsampling, ColorMetadata, YuvPicture};
    let scratch = Scratch::new("elementary");
    let source = scratch.path().join("source.hevc");
    let output = scratch.path().join("out");
    let color = ColorMetadata::bt709();
    let encoder =
        HevcPrecisionIntraEncoder::new(32, 16, (30000, 1001), 8, ChromaSubsampling::Yuv420, color)
            .unwrap();
    let picture =
        YuvPicture::from_yuv420p8(32, 16, color, &[96; 512], &[128; 128], &[128; 128]).unwrap();
    let slice = encoder.encode_idr_nal(&picture).unwrap();
    let mut stream = Vec::new();
    for nal in [
        encoder.vps_nal(),
        encoder.sps_nal(),
        encoder.pps_nal(),
        &slice,
    ] {
        stream.extend_from_slice(&[0, 0, 0, 1]);
        stream.extend_from_slice(nal);
    }
    fs::write(&source, stream).unwrap();
    let answer = export(&scratch.data(), json!({"source":source,"output":output}));
    assert_eq!(answer["frames"], 1);
    assert_eq!(answer["fps"], 30000);
    assert_eq!(answer["fps_denominator"], 1001);
    let frame = read_webp(&output.join("frame0001.webp"));
    assert_eq!((frame.width, frame.height), (32, 16));
    assert!(!frame.has_alpha);
}

#[test]
fn streaming_hevc_admits_packet_and_picture_storage_before_encoding() {
    use disc_library::media_pipeline::hevc::HevcPrecisionIntraEncoder;
    use disc_library::time_remap::{ChromaSubsampling, ColorMetadata, YuvPicture};
    let scratch = Scratch::new("packet-budget");
    let data = scratch.data();
    let source = scratch.path().join("source.mp4");
    let output = scratch.path().join("sequence");
    let color = ColorMetadata::bt709();
    let encoder =
        HevcPrecisionIntraEncoder::new(128, 64, (FPS, 1), 8, ChromaSubsampling::Yuv420, color)
            .unwrap();
    let mut movie = Mp4Writer::create(&source, 128, 64, FPS, &MediaTags::default(), &[]).unwrap();
    movie.set_video_codec(*b"hvc1", *b"hvcC", encoder.hvcc());
    for level in [32, 96, 192] {
        let picture =
            YuvPicture::from_yuv420p8(128, 64, color, &[level; 8192], &[128; 2048], &[128; 2048])
                .unwrap();
        movie
            .write_video_sample(&encoder.encode_idr_hvcc(&picture).unwrap(), true)
            .unwrap();
    }
    movie.finish().unwrap();
    let request = json!({"source":source, "output":output});
    // Room for the reader and indexes, but not the decoder's live group.
    cli_ok(
        &data,
        &["--settings-set", "memory_budget.ceiling_bytes=360448"],
    );
    let error = cli_fails(&data, &["--webp-sequence", &request.to_string()]);
    assert!(
        error.contains("source packets") && error.contains("budget"),
        "{error}"
    );
    assert!(!output.exists());
    cli_ok(
        &data,
        &["--settings-set", "memory_budget.ceiling_bytes=4194304"],
    );
    let result = export(&data, request);
    assert_eq!(result["frames"], 3);
    let levels = [1, 2, 3].map(|n| read_webp(&output.join(format!("frame{n:04}.webp"))).rgb[0]);
    assert!(levels[0] < levels[1] && levels[1] < levels[2], "{levels:?}");
}

#[test]
fn memory_admission_precedes_output_and_yolo_lifts_the_ceiling() {
    let scratch = Scratch::new("budget");
    let data = scratch.data();
    let source = scratch.path().join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = scratch.path().join("sequence");
    cli_ok(
        &data,
        &["--settings-set", "memory_budget.ceiling_bytes=1048576"],
    );
    let huge = json!({"source":source, "output":output, "frame_rate":u32::MAX.to_string()});
    let err = cli_fails(&data, &["--webp-sequence", &huge.to_string()]);
    assert!(err.contains("file list") && err.contains("budget"), "{err}");
    assert!(!output.exists());

    // Leave room for the stream and file list, but not one encoder.
    cli_ok(
        &data,
        &["--settings-set", "memory_budget.ceiling_bytes=262144"],
    );
    let request = json!({"source":source, "output":output}).to_string();
    let err = cli_fails(&data, &["--webp-sequence", &request]);
    assert!(err.contains("encoding") && err.contains("budget"), "{err}");
    assert!(!output.exists());

    // Headroom for one slot must still allow the entire sequence.
    cli_ok(
        &data,
        &["--settings-set", "memory_budget.ceiling_bytes=1572864"],
    );
    let limited = scratch.path().join("limited");
    let answer = export(&data, json!({"source":source, "output":limited}));
    assert_eq!(answer["frames"], FRAMES);
    assert_eq!(answer["encode_threads"], 1);
    assert_eq!(
        read_webp(&limited.join("frame0002.webp")).rgba16[3],
        128 * 257
    );

    let legacy = scratch.path().join("legacy.m2v");
    fs::write(
        &legacy,
        generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 160,
            height: 112,
            aspect: VideoAspect::Ratio4x3,
            frame_count: 12,
            telecined: false,
            letterboxed: false,
            luma_level: 96,
        }),
    )
    .unwrap();
    let request = json!({"source":legacy, "output":output, "frame_count":2}).to_string();
    let err = cli_fails(&data, &["--webp-sequence", &request]);
    assert!(err.contains("source") && err.contains("budget"), "{err}");
    assert!(!output.exists());
    let answer = cli_ok(&data, &["--yolo", "--webp-sequence", &request]);
    assert_eq!(answer["frames"], 2);
    assert_eq!(answer["source_has_alpha"], false);
    assert_eq!(answer["alpha_written"], false);
    assert!(!read_webp(&output.join("frame0002.webp")).has_alpha);
}

#[test]
fn the_lossy_encoding_writes_the_named_range_and_numbering() {
    let scratch = Scratch::new("lossy");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    let output = root.join("sequence");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "mode": "lossy",
            "quality": 70,
            "alpha": "discard",
            "frame_start": 1,
            "frame_count": 1,
            "prefix": "plate",
            "start_number": 7,
            "digits": 3,
        }),
    );
    assert_eq!(answer["mode"], json!("lossy"));
    assert_eq!(answer["quality"], json!(70));
    assert_eq!(answer["alpha"], json!("discard"));
    assert_eq!(answer["alpha_written"], json!(false));
    assert_eq!(answer["frames"], json!(1));
    assert_eq!(answer["width"], json!(WIDTH as usize));
    assert_eq!(answer["height"], json!(HEIGHT as usize));

    // The range starts at the second frame and the name carries its number.
    let names = answer["files"]
        .as_array()
        .expect("the answer names the written files")
        .iter()
        .map(|file| {
            Path::new(file.as_str().expect("a file name"))
                .file_name()
                .expect("a file name")
                .to_string_lossy()
                .to_string()
        })
        .collect::<Vec<String>>();
    assert_eq!(names, vec!["plate007.webp"]);

    // The lossy picture carries the colour of its frame and no alpha plane.
    let picture = read_webp(&output.join("plate007.webp"));
    assert_eq!(picture.width, WIDTH);
    assert_eq!(picture.height, HEIGHT);
    assert!(
        !picture.has_alpha,
        "the lossy picture drops the alpha plane"
    );
    for pixel in 0..(WIDTH as usize * HEIGHT as usize) {
        let expected = eight_bit(RED) as i32;
        let actual = picture.rgb[pixel * 3] as i32;
        assert!(
            (actual - expected).abs() <= 24,
            "the lossy pixel {pixel} keeps its red: {actual} against {expected}"
        );
    }
}

#[test]
fn the_sequence_runs_at_the_rate_the_caller_names() {
    let scratch = Scratch::new("rate");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    let output = root.join("sequence");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "frame_rate": "12",
        }),
    );
    assert_eq!(answer["fps"], json!(12));
    assert_eq!(answer["fps_denominator"], json!(1));
    // Three pictures of a 24 frame a second source hold two pictures of a
    // 12 frame a second sequence.
    assert_eq!(answer["frames"], json!(2));
    let written = fs::read_dir(&output)
        .expect("the output folder is there")
        .count();
    assert_eq!(written, 2, "the sequence holds two pictures");
}

#[test]
fn a_saved_setting_names_the_encoding() {
    let scratch = Scratch::new("settings");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    let answer = cli_ok(&data, &["--settings-set", "webp_sequence.mode=lossy"]);
    assert_eq!(answer["key"], json!("webp_sequence.mode"));
    assert_eq!(answer["value"], json!("lossy"));

    let output = root.join("sequence");
    let result = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    assert_eq!(
        result["mode"],
        json!("lossy"),
        "the saved setting names the encoding"
    );
    assert_eq!(
        result["alpha"],
        json!("keep"),
        "the saved alpha choice is the default"
    );
}

#[test]
fn saved_sequence_fields_and_explicit_overrides_reach_the_exporter() {
    let scratch = Scratch::new("saved-sequence");
    let source = scratch.path().join("source.mov");
    let output = scratch.path().join("sequence");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let data = scratch.data();
    let defaults = json!({
        "prefix":"take-", "start_number":7, "digits":2, "frame_start":1,
        "frame_count":1, "frame_rate":"48", "mode":"lossy", "quality":63,
        "alpha":"discard"
    });
    cli_ok(
        &data,
        &["--settings-set", &format!("webp_sequence={defaults}")],
    );
    let result = export(
        &data,
        json!({"source":source, "output":output, "alpha":"keep"}),
    );
    assert_eq!(result["frames"], 2);
    assert_eq!(result["fps"], 48);
    assert_eq!(result["mode"], "lossy");
    assert_eq!(result["quality"], 63);
    assert_eq!(result["alpha_written"], true);
    for name in ["take-07.webp", "take-08.webp"] {
        let frame = read_webp(&output.join(name));
        assert!(frame.has_alpha);
        assert_eq!(frame.rgba16[3], 128 * 257);
    }
}

#[test]
fn a_bad_request_is_refused_without_writing_a_file() {
    let scratch = Scratch::new("refused");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("sequence");

    let error = cli_fails(
        &data,
        &[
            "--webp-sequence",
            &json!({
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "mode": "not_a_mode",
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("not_a_mode"),
        "the refusal names the bad mode: {error}"
    );
    assert!(!output.exists(), "the refused export wrote no file");
}

#[test]
fn a_frame_range_that_lies_past_the_source_is_refused() {
    let scratch = Scratch::new("range");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("sequence");

    let error = cli_fails(
        &data,
        &[
            "--webp-sequence",
            &json!({
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "frame_start": 99,
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("past the end"),
        "the refusal names the range: {error}"
    );
    assert!(!output.exists(), "the refused export wrote no file");
}

// ---------------------------------------------------------------------------
// The served surface.
// ---------------------------------------------------------------------------

fn free_port() -> u16 {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("a loopback port is free");
    let port = listener.local_addr().expect("the port is reported").port();
    drop(listener);
    port
}

/// The settings file the served product reads; line index 9 opens the door.
fn seed_settings(data: &Path) {
    let settings =
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
    fs::write(data.join("settings"), settings).expect("the settings file is written");
}

struct Server {
    port: u16,
    key: String,
    child: Child,
}

impl Server {
    fn start(data: &Path) -> Self {
        let port = free_port();
        seed_settings(data);
        let mut child = command(data, &["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the server starts");
        let mut stdout =
            BufReader::new(child.stdout.take().expect("the server prints its address"));
        let mut line = String::new();
        stdout
            .read_line(&mut line)
            .expect("the address line arrives");
        let address = line.trim().to_string();
        if !address.starts_with("http://127.0.0.1:") {
            let mut err = String::new();
            if let Some(mut stderr) = child.stderr.take() {
                let _ = stderr.read_to_string(&mut err);
            }
            panic!("the server did not serve on loopback: {address:?} {err}");
        }
        let key = fs::read_to_string(data.join("server.key"))
            .expect("the bearer key exists once the server starts");
        Server {
            port,
            key: key.trim().to_string(),
            child,
        }
    }

    fn post(&self, body: &Value) -> (u16, Value) {
        let payload = body.to_string();
        let mut stream =
            TcpStream::connect(("127.0.0.1", self.port)).expect("the server is reachable");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("the read timeout is set");
        let head = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            self.key,
            payload.len()
        );
        stream
            .write_all(head.as_bytes())
            .expect("the request head is sent");
        stream
            .write_all(payload.as_bytes())
            .expect("the request body is sent");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("the response arrives");
        let split = raw
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("the response is a complete HTTP message");
        let status = String::from_utf8_lossy(&raw[..split])
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|code| code.parse().ok())
            .unwrap_or(0);
        let body = &raw[split + 4..];
        let value = if body.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(body).unwrap_or_else(|e| {
                panic!(
                    "the response parses: {e}: {}",
                    String::from_utf8_lossy(body)
                )
            })
        };
        (status, value)
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let (status, value) = self.post(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params,
        }));
        assert_eq!(status, 200, "the {method} request is answered");
        value
            .get("result")
            .unwrap_or_else(|| panic!("the {method} request returns a result: {value}"))
            .clone()
    }

    fn tools_list(&self) -> Value {
        self.rpc("tools/list", json!({}))
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        self.rpc(
            "tools/call",
            json!({ "name": name, "arguments": arguments }),
        )
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn the_served_surface_writes_the_sequence() {
    let scratch = Scratch::new("served");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("sequence");

    let server = Server::start(&data);

    // The operation is published with its fields.
    let tools = server.tools_list();
    let tool = tools["tools"]
        .as_array()
        .expect("the tool list is an array")
        .iter()
        .find(|tool| tool["name"] == json!("webp_sequence"))
        .cloned()
        .expect("the operation is published");
    let properties = &tool["inputSchema"]["properties"];
    for field in [
        "source",
        "output",
        "mode",
        "quality",
        "alpha",
        "frame_start",
        "frame_count",
        "frame_rate",
        "prefix",
        "start_number",
        "digits",
    ] {
        assert!(
            properties.get(field).is_some(),
            "the {field} field is published"
        );
    }
    assert_eq!(properties["mode"]["enum"], json!(["lossless", "lossy"]));
    assert_eq!(properties["alpha"]["enum"], json!(["keep", "discard"]));
    assert_eq!(properties["start_number"]["maximum"], u32::MAX);
    assert_eq!(properties["digits"]["minimum"], 1);
    let failure = server.call(
        "webp_sequence",
        json!({
            "source":source, "output":output, "prefix":"../escaped-"
        }),
    );
    assert_eq!(failure["isError"], true, "{failure}");
    assert!(!output.exists());
    assert!(!root.join("escaped-0001.webp").exists());
    assert_eq!(
        server.tools_list()["tools"].as_array().unwrap().len(),
        tools["tools"].as_array().unwrap().len()
    );
    let capabilities = server.call("get_capabilities", json!({}));
    assert_eq!(capabilities["isError"], false, "{capabilities}");
    let live: Value =
        serde_json::from_str(capabilities["content"][0]["text"].as_str().unwrap()).unwrap();
    assert!(live["tools"]
        .as_array()
        .unwrap()
        .contains(&json!("webp_sequence")));

    let answer = server.call(
        "webp_sequence",
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "mode": "lossless",
            "alpha": "keep",
            "prefix": "served",
            "digits": 2,
        }),
    );
    assert_eq!(answer["isError"], false, "{answer}");
    let text = answer["content"]
        .as_array()
        .expect("the answer carries content")
        .iter()
        .filter_map(|part| part["text"].as_str())
        .collect::<String>();
    let result: Value = serde_json::from_str(&text).unwrap_or_else(|e| {
        panic!("the answer is JSON: {e}: {text}");
    });
    assert_eq!(result["alpha_written"], json!(true));
    assert_eq!(result["frames"], json!(FRAMES));

    // The pictures are on the disk, named the way the caller asked for.
    let mut names = fs::read_dir(&output)
        .expect("the output folder is there")
        .map(|entry| {
            entry
                .expect("an entry")
                .file_name()
                .to_string_lossy()
                .to_string()
        })
        .collect::<Vec<String>>();
    names.sort();
    assert_eq!(
        names,
        vec!["served01.webp", "served02.webp", "served03.webp"]
    );
    let picture = read_webp(&output.join("served01.webp"));
    assert_eq!(picture.width, WIDTH);
    assert_eq!(picture.height, HEIGHT);
    assert!(
        picture.has_alpha,
        "the served picture carries its alpha plane"
    );
}
