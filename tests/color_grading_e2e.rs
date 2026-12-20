//! End-to-end coverage of the colour grading of a picture.
//!
//! Every source in this test is a real MP4 that the owned encoder wrote, the
//! program is driven through the command line and through the served tools,
//! and every expectation is read out of the file the program wrote. The
//! colour is measured on flat patches, so what the test sees is the grade and
//! not the noise of the encoder.

use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use disc_library::color_scopes::{
    CubeLut, CurvePoint, Frame, HslRange, Key, KeyCorrection, Keyer, LutInterpolation,
    PrimaryCorrection, ToneCurve, ToneMaps,
};
use disc_library::settings_registry::GRADE_SETTINGS;

use media_pipeline::color::{rgb24_to_yuv420p, yuv420p_to_rgb24};
use media_pipeline::compute::ComputeTopology;
use media_pipeline::h264::{BaselineH264Decoder, H264EncoderConfig, RealH264Encoder};
use media_pipeline::mp4;
use media_pipeline::mp4::{AudioTrackSpec, ColourSignalling, Mp4Writer};
use media_pipeline::types::{MediaTags, MemoryPolicy};

// ---------------------------------------------------------------------------
// The product modules, compiled into this test binary.
// ---------------------------------------------------------------------------

pub mod media_pipeline {
    #[path = "../../src/media_pipeline/types.rs"]
    pub mod types;
    #[path = "../../src/media_pipeline/compute.rs"]
    pub mod compute;
    #[path = "../../src/media_pipeline/h264_cabac.rs"]
    pub mod h264_cabac;
    #[path = "../../src/media_pipeline/h264_deblock.rs"]
    pub mod h264_deblock;
    #[path = "../../src/media_pipeline/h264.rs"]
    pub mod h264;
    #[path = "../../src/media_pipeline/metadata.rs"]
    pub mod metadata;
    #[path = "../../src/media_pipeline/mp4.rs"]
    pub mod mp4;
    #[path = "../../src/media_pipeline/color.rs"]
    pub mod color;
}

#[path = "../src/overrides.rs"]
pub mod overrides;

#[path = "../src/design_widgets.rs"]
pub mod design_widgets;

// ---------------------------------------------------------------------------
// The picture the test measures
// ---------------------------------------------------------------------------

/// The width of the picture the test builds.
const WIDTH: usize = 64;
/// The height of the picture the test builds.
const HEIGHT: usize = 64;
/// The width of one patch of the picture.
const PATCH: usize = 16;
/// The number of patches along one edge of the picture.
const GRID: usize = 4;
/// The number of pictures the source holds.
const FRAMES: usize = 4;

/// A frame of sound that carries no sound at all.
const SILENT_FRAME: [u8; 6] = [0x21, 0x10, 0x04, 0x60, 0x8c, 0x1c];

/// The colours of the sixteen patches of the picture.
fn patch_colours() -> [(u8, u8, u8); 16] {
    [
        (205, 0, 0),
        (0, 205, 0),
        (0, 0, 205),
        (205, 205, 0),
        (0, 205, 205),
        (205, 0, 205),
        (40, 40, 40),
        (215, 215, 215),
        (90, 90, 90),
        (128, 128, 128),
        (255, 255, 255),
        (0, 0, 0),
        (160, 80, 40),
        (40, 80, 160),
        (80, 160, 40),
        (160, 40, 160),
    ]
}

/// The place in the picture the colour of a patch is read from.
fn patch_centre(index: usize) -> (usize, usize) {
    let column = (index % GRID) * PATCH + PATCH / 2;
    let row = (index / GRID) * PATCH + PATCH / 2;
    (column, row)
}

/// The picture the patches are laid out on.
fn build_picture(colours: &[(u8, u8, u8)]) -> Vec<u8> {
    let mut picture = vec![0u8; WIDTH * HEIGHT * 3];
    for (index, colour) in colours.iter().enumerate() {
        let (column, row) = patch_centre(index);
        for line in row - PATCH / 2..row + PATCH / 2 {
            for place in column - PATCH / 2..column + PATCH / 2 {
                let at = (line * WIDTH + place) * 3;
                picture[at] = colour.0;
                picture[at + 1] = colour.1;
                picture[at + 2] = colour.2;
            }
        }
    }
    picture
}

/// The colour of a patch of a picture.
fn patch_colour(picture: &[u8], index: usize) -> (u8, u8, u8) {
    let (column, row) = patch_centre(index);
    let at = (row * WIDTH + column) * 3;
    (picture[at], picture[at + 1], picture[at + 2])
}

/// The code value a light of so many candelas carries in the quantiser curve.
fn quantiser_code(nits: f64) -> u8 {
    const M1: f64 = 0.159_301_757_812_5;
    const M2: f64 = 78.843_75;
    const C1: f64 = 0.835_937_5;
    const C2: f64 = 18.851_562_5;
    const C3: f64 = 18.687_5;
    let light = (nits / 10_000.0).clamp(0.0, 1.0);
    let value = ((C1 + C2 * light.powf(M1)) / (1.0 + C3 * light.powf(M1))).powf(M2);
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// The code value a scene light of so much carries in the logarithmic curve.
fn logarithmic_code(scene: f64) -> u8 {
    const A: f64 = 0.178_832_77;
    const B: f64 = 0.284_668_92;
    const C: f64 = 0.559_910_73;
    let scene = scene.clamp(0.0, 1.0);
    let value = if scene <= 1.0 / 12.0 {
        (3.0 * scene).sqrt()
    } else {
        A * (12.0 * scene - B).ln() + C
    };
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

// ---------------------------------------------------------------------------
// The scratch the test writes into
// ---------------------------------------------------------------------------

/// A directory the test writes into.
///
/// The directory holds the settings of the program, so the program reads and
/// writes its own state inside it and nowhere else.
struct Scratch(PathBuf);

impl Scratch {
    /// A fresh directory with the served tools turned on.
    fn new(name: &str) -> Scratch {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("bloat/scratch/color-grading-e2e");
        fs::create_dir_all(&root).expect("the scratch directory is made");
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|moment| moment.as_nanos())
            .unwrap_or(0);
        let path = root.join(format!("{name}-{}-{stamp}", std::process::id()));
        fs::create_dir_all(&path).expect("the scratch directory is made");
        let mut rows = [""; 11];
        rows[4] = "false";
        rows[9] = "true";
        fs::write(path.join("settings"), rows.join("\n")).expect("the settings are written");
        Scratch(path)
    }

    /// A path inside the directory.
    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// ---------------------------------------------------------------------------
// The sources the test grades
// ---------------------------------------------------------------------------

/// Writes a source the test grades.
///
/// The source holds a picture of flat patches and two sound tracks, one of
/// them in English, so the picture and the sound of the graded file can both
/// be read back.
fn write_source(path: &Path, colours: &[(u8, u8, u8)], colour: ColourSignalling) {
    let picture = build_picture(colours);
    let (luma, blue, red) =
        rgb24_to_yuv420p(&picture, WIDTH, HEIGHT).expect("the picture fits the colour space");
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    // The stream is written in the baseline profile, the profile the owned
    // decoder of the program reads.
    let mut config = H264EncoderConfig::new(WIDTH, HEIGHT, 24, 20_000);
    config.use_cabac = false;
    let mut encoder = RealH264Encoder::with_config(config);
    let mut writer = Mp4Writer::create(
        path,
        WIDTH as u32,
        HEIGHT as u32,
        24,
        &MediaTags::default(),
        &[],
    )
    .expect("the writer opens the file");
    writer.set_video_config(encoder.avcc_record());
    writer.set_video_colour(colour);
    for index in 0..FRAMES {
        let moment = (index as u64 * 1_000_000) / 24;
        let (compressed, _) =
            encoder.encode_yuv420p(&topology, &luma, &blue, &red, moment, index == 0);
        writer
            .write_video_sample(&compressed.avcc_sample, compressed.keyframe)
            .expect("the picture is written");
    }
    let english = writer.add_audio(AudioTrackSpec::aac("English", *b"eng", 48_000, 2, [0x11, 0x90]));
    let other = writer.add_audio(AudioTrackSpec::aac("French", *b"fra", 48_000, 2, [0x11, 0x90]));
    for track in [english, other] {
        writer.set_audio_frame_samples(track, 1024);
        for _ in 0..8 {
            writer
                .write_audio_sample(track, &SILENT_FRAME)
                .expect("the sound is written");
        }
    }
    writer.finish().expect("the file is finished");
}

/// A source in the ordinary range.
fn write_standard_source(path: &Path) {
    write_source(path, &patch_colours(), ColourSignalling::high_definition());
}

/// A source in the perceptual quantiser range, in the wide gamut.
fn write_quantiser_source(path: &Path) {
    let greys = [0.0, 50.0, 200.0, 800.0];
    let mut colours = [(0u8, 0u8, 0u8); 16];
    for (index, nits) in greys.iter().enumerate() {
        let code = quantiser_code(*nits);
        colours[index] = (code, code, code);
    }
    // The three primaries of the wide gamut, at a light of a hundred candelas.
    colours[4] = (
        quantiser_code(70.8),
        quantiser_code(29.2),
        quantiser_code(0.0),
    );
    colours[5] = (
        quantiser_code(0.0),
        quantiser_code(71.5),
        quantiser_code(0.0),
    );
    colours[6] = (
        quantiser_code(0.0),
        quantiser_code(0.0),
        quantiser_code(7.2),
    );
    // The white of the wide gamut, at four hundred candelas.
    colours[7] = (
        quantiser_code(400.0),
        quantiser_code(400.0),
        quantiser_code(400.0),
    );
    write_source(
        path,
        &colours,
        ColourSignalling {
            primaries: 9,
            transfer: 16,
            matrix: 9,
            full_range: false,
        },
    );
}

/// A source in the hybrid logarithmic range, in the wide gamut.
fn write_logarithmic_source(path: &Path) {
    let scenes = [0.0, 0.25, 0.5, 1.0];
    let mut colours = [(0u8, 0u8, 0u8); 16];
    for (index, scene) in scenes.iter().enumerate() {
        let code = logarithmic_code(*scene);
        colours[index] = (code, code, code);
    }
    write_source(
        path,
        &colours,
        ColourSignalling {
            primaries: 9,
            transfer: 18,
            matrix: 9,
            full_range: false,
        },
    );
}

// ---------------------------------------------------------------------------
// Reading the pictures back
// ---------------------------------------------------------------------------

/// The colour of the picture a file holds.
fn read_picture(path: &Path) -> Vec<u8> {
    let tracks = mp4::read_tracks(path).expect("the tracks of the file are read");
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .expect("the file carries a picture");
    let mut decoder =
        BaselineH264Decoder::from_avcc(&video.avcc_record).expect("the decoder is built");
    let mut file = fs::File::open(path).expect("the file opens");
    let sample = mp4::read_sample(&mut file, video, 0).expect("the first picture is read");
    let frame = decoder
        .decode_avcc_sample(&sample)
        .expect("the picture is decoded");
    yuv420p_to_rgb24(&frame.y, &frame.u, &frame.v, frame.width, frame.height)
        .expect("the picture is in colour")
}

/// The colour of the picture the grade is expected to make.
fn expected(
    picture: &[u8],
    primary: &PrimaryCorrection,
    curves: &ToneMaps,
    keys: &Keyer,
    table: Option<(&CubeLut, f64, LutInterpolation)>,
) -> Vec<u8> {
    let count = WIDTH * HEIGHT;
    let mut red = Vec::with_capacity(count);
    let mut green = Vec::with_capacity(count);
    let mut blue = Vec::with_capacity(count);
    for index in 0..count {
        red.push(picture[index * 3]);
        green.push(picture[index * 3 + 1]);
        blue.push(picture[index * 3 + 2]);
    }
    let frame =
        Frame::from_eight_bit(WIDTH, HEIGHT, &red, &green, &blue).expect("the picture is a frame");
    let corrected = primary.apply(&frame, 0).expect("the correction runs");
    let toned = curves.apply(&corrected, 0).expect("the curves run");
    let keyed = keys.apply(&toned, 0).expect("the keys run");
    let mapped = match table {
        Some((lut, intensity, mode)) => lut
            .apply_with(&keyed, 0, intensity, mode)
            .expect("the table runs"),
        None => keyed,
    };
    let (red, green, blue) = mapped.to_eight_bit();
    let mut out = Vec::with_capacity(count * 3);
    for index in 0..count {
        out.push(red[index]);
        out.push(green[index]);
        out.push(blue[index]);
    }
    out
}

/// The biggest difference between the colour of two pictures, over the
/// patches the test measures.
fn difference(left: &[u8], right: &[u8]) -> i32 {
    let mut worst = 0;
    for index in 0..16 {
        let (column, row) = patch_centre(index);
        let at = (row * WIDTH + column) * 3;
        for channel in 0..3 {
            let gap = (i32::from(left[at + channel]) - i32::from(right[at + channel])).abs();
            worst = worst.max(gap);
        }
    }
    worst
}

/// The tone curves of a grade that lifts the middle of the picture.
fn lifting_curves() -> ToneMaps {
    let mut curves = ToneMaps::neutral();
    curves.luma = ToneCurve::through(vec![
        CurvePoint {
            position: 0.0,
            value: 0.0,
        },
        CurvePoint {
            position: 0.5,
            value: 0.7,
        },
        CurvePoint {
            position: 1.0,
            value: 1.0,
        },
    ])
    .expect("the curve holds its points");
    curves
}

/// A key that holds the reds of the picture.
fn red_key() -> Keyer {
    Keyer {
        keys: vec![Key {
            range: HslRange {
                hue_low: 340.0,
                hue_high: 20.0,
                hue_softness: 10.0,
                saturation_low: 0.0,
                saturation_high: 1.0,
                saturation_softness: 0.05,
                luminance_low: 0.0,
                luminance_high: 1.0,
                luminance_softness: 0.05,
            },
            correction: KeyCorrection {
                hue_turn: 120.0,
                saturation: 1.0,
                luminance: 1.0,
            },
        }],
    }
}

// ---------------------------------------------------------------------------
// Running the program
// ---------------------------------------------------------------------------

/// Runs the program with the given arguments.
fn run(scratch: &Scratch, args: &[&str]) -> (bool, String, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &scratch.0)
        .args(args)
        .output()
        .expect("the program runs");
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stdout).to_string(),
        String::from_utf8_lossy(&output.stderr).to_string(),
    )
}

/// The program that serves the tools.
struct Server(Child);

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// The served tools of one program.
struct Rpc {
    _server: Server,
    address: String,
    key: String,
}

impl Rpc {
    /// Starts a program that serves the tools and waits for it to answer.
    fn start(scratch: &Scratch) -> Rpc {
        let port = TcpListener::bind("127.0.0.1:0")
            .expect("a port is free")
            .local_addr()
            .expect("the port is known")
            .port();
        let mut server = Server(
            Command::new(env!("CARGO_BIN_EXE_disc-library"))
                .env("DISC_LIBRARY_DATA", &scratch.0)
                .args(["--serve", &port.to_string()])
                .stdout(Stdio::piped())
                .spawn()
                .expect("the program starts"),
        );
        let mut endpoint = String::new();
        BufReader::new(server.0.stdout.take().expect("the answer is read"))
            .read_line(&mut endpoint)
            .expect("the endpoint is read");
        let address = format!("127.0.0.1:{port}");
        assert_eq!(
            endpoint.trim(),
            format!("http://{address}/mcp"),
            "the program announced its endpoint"
        );
        let key = fs::read_to_string(scratch.path("harness-v2.key")).expect("the key is written");
        Rpc {
            _server: server,
            address,
            key,
        }
    }

    /// Calls one method of the served tools.
    fn call(&self, method: &str, params: Value) -> Value {
        let body = json!({"jsonrpc":"2.0","id":1,"method":method,"params":params}).to_string();
        let mut stream = TcpStream::connect(&self.address).expect("the program answers");
        stream
            .set_read_timeout(Some(Duration::from_secs(60)))
            .expect("the answer is read in time");
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{body}",
            self.address,
            self.key.trim(),
            body.len()
        )
        .expect("the request is written");
        let mut response = String::new();
        stream
            .read_to_string(&mut response)
            .expect("the answer is read");
        let envelope: Value = serde_json::from_str(
            response
                .split_once("\r\n\r\n")
                .expect("the answer has a body")
                .1,
        )
        .expect("the answer is a document");
        assert!(
            envelope.get("error").is_none(),
            "the program answered with an error: {envelope}"
        );
        envelope["result"].clone()
    }

    /// Calls one tool of the served tools.
    fn tool(&self, name: &str, input: Value) -> Value {
        let result = self.call(
            "tools/call",
            json!({"name":name,"arguments":{"input":input.to_string()}}),
        );
        assert_eq!(result["isError"], false, "{result}");
        result["structuredContent"].clone()
    }

    /// The names of the tools the program serves.
    fn listed(&self) -> Vec<String> {
        let result = self.call("tools/list", json!({}));
        result["tools"]
            .as_array()
            .expect("the tools are a list")
            .iter()
            .filter_map(|tool| tool["name"].as_str().map(str::to_owned))
            .collect()
    }
}

// ---------------------------------------------------------------------------
// The tests
// ---------------------------------------------------------------------------

#[test]
fn the_command_line_grades_a_picture_and_writes_it_back() {
    let scratch = Scratch::new("command-line");
    let source = scratch.path("source.mp4");
    write_standard_source(&source);
    let graded = scratch.path("graded.mp4");
    let (ok, answer, complaint) = run(
        &scratch,
        &[
            "--color-grade",
            source.to_str().expect("the path is text"),
            graded.to_str().expect("the path is text"),
            "--exposure",
            "1.0",
        ],
    );
    assert!(ok, "the grading failed: {answer} {complaint}");
    assert!(
        graded.exists(),
        "the graded picture was not written: {answer}"
    );
    let answer: Value = serde_json::from_str(&answer).expect("the answer is a document");
    assert_eq!(answer["action"], "apply");
    assert_eq!(answer["output"], graded.to_str().expect("the path is text"));
    // The picture is brighter than the source, and the black patch stays black.
    let before = read_picture(&source);
    let after = read_picture(&graded);
    let grey = 9;
    assert!(
        patch_colour(&after, grey).0 > patch_colour(&before, grey).0 + 40,
        "the grey patch did not brighten: {:?} -> {:?}",
        patch_colour(&before, grey),
        patch_colour(&after, grey)
    );
    assert_eq!(patch_colour(&after, 11), (0, 0, 0));
}

#[test]
fn the_exposure_the_grade_names_is_the_exposure_that_is_applied() {
    let scratch = Scratch::new("exposure");
    let source = scratch.path("source.mp4");
    write_standard_source(&source);
    let plain = scratch.path("plain.mp4");
    let lifted = scratch.path("lifted.mp4");
    for (path, exposure) in [(&plain, "0.0"), (&lifted, "1.0")] {
        let (ok, answer, complaint) = run(
            &scratch,
            &[
                "--color-grade",
                source.to_str().expect("the path is text"),
                path.to_str().expect("the path is text"),
                "--exposure",
                exposure,
            ],
        );
        assert!(ok, "the grading failed: {answer} {complaint}");
    }
    let before = read_picture(&plain);
    let after = read_picture(&lifted);
    let primary = PrimaryCorrection {
        exposure: 1.0,
        ..PrimaryCorrection::neutral()
    };
    let wanted = expected(
        &before,
        &primary,
        &ToneMaps::neutral(),
        &Keyer::new(Vec::new()),
        None,
    );
    let gap = difference(&after, &wanted);
    assert!(gap <= 6, "the exposure is off by {gap}: {after:?}");
}

#[test]
fn the_saturation_can_be_taken_out_of_the_picture() {
    let scratch = Scratch::new("saturation");
    let source = scratch.path("source.mp4");
    write_standard_source(&source);
    let grey = scratch.path("grey.mp4");
    let (ok, answer, complaint) = run(
        &scratch,
        &[
            "--color-grade",
            source.to_str().expect("the path is text"),
            grey.to_str().expect("the path is text"),
            "--saturation",
            "0",
        ],
    );
    assert!(ok, "the grading failed: {answer} {complaint}");
    let picture = read_picture(&grey);
    for index in 0..16 {
        let (red, green, blue) = patch_colour(&picture, index);
        let spread = i32::from(red).max(i32::from(green)).max(i32::from(blue))
            - i32::from(red).min(i32::from(green)).min(i32::from(blue));
        assert!(spread <= 4, "the patch {index} still holds colour: {red} {green} {blue}");
    }
}

#[test]
fn the_contrast_can_be_raised() {
    let scratch = Scratch::new("contrast");
    let source = scratch.path("source.mp4");
    write_standard_source(&source);
    let plain = scratch.path("plain.mp4");
    let hard = scratch.path("hard.mp4");
    for (path, contrast) in [(&plain, "1.0"), (&hard, "2.0")] {
        let (ok, answer, complaint) = run(
            &scratch,
            &[
                "--color-grade",
                source.to_str().expect("the path is text"),
                path.to_str().expect("the path is text"),
                "--contrast",
                contrast,
            ],
        );
        assert!(ok, "the grading failed: {answer} {complaint}");
    }
    let before = read_picture(&plain);
    let after = read_picture(&hard);
    let dark = 6;
    let light = 7;
    let spread_before = i32::from(patch_colour(&before, light).0) - i32::from(patch_colour(&before, dark).0);
    let spread_after = i32::from(patch_colour(&after, light).0) - i32::from(patch_colour(&after, dark).0);
    assert!(
        spread_after > spread_before + 40,
        "the contrast did not rise: {spread_before} -> {spread_after}"
    );
    // The picture lands where the correction says it should.
    let primary = PrimaryCorrection {
        contrast: 2.0,
        ..PrimaryCorrection::neutral()
    };
    let wanted = expected(
        &before,
        &primary,
        &ToneMaps::neutral(),
        &Keyer::new(Vec::new()),
        None,
    );
    let gap = difference(&after, &wanted);
    assert!(gap <= 6, "the contrast is off by {gap}");
}

#[test]
fn a_tone_curve_lifts_the_middle_of_the_picture() {
    let scratch = Scratch::new("curve");
    let source = scratch.path("source.mp4");
    write_standard_source(&source);
    let plain = scratch.path("plain.mp4");
    let lifted = scratch.path("lifted.mp4");
    let curve = "[[0.0,0.0],[0.5,0.7],[1.0,1.0]]";
    for (path, flags) in [
        (&plain, vec![]),
        (&lifted, vec!["--curve-luma", curve]),
    ] {
        let (ok, answer, complaint) = run(
            &scratch,
            &[
                "--color-grade",
                source.to_str().expect("the path is text"),
                path.to_str().expect("the path is text"),
            ]
            .iter()
            .copied()
            .chain(flags.iter().copied())
            .collect::<Vec<&str>>()
            .as_slice(),
        );
        assert!(ok, "the grading failed: {answer} {complaint}");
    }
    let before = read_picture(&plain);
    let after = read_picture(&lifted);
    let middle = 9;
    assert!(
        patch_colour(&after, middle).0 > patch_colour(&before, middle).0 + 20,
        "the middle of the picture did not lift"
    );
    // The curve takes any number of control points, and the picture lands
    // where the curve says it should.
    let wanted = expected(
        &before,
        &PrimaryCorrection::neutral(),
        &lifting_curves(),
        &Keyer::new(Vec::new()),
        None,
    );
    let gap = difference(&after, &wanted);
    assert!(gap <= 6, "the curve is off by {gap}");
}

#[test]
fn a_cube_table_at_half_strength_halves_the_way_to_the_table() {
    let scratch = Scratch::new("table");
    let source = scratch.path("source.mp4");
    write_standard_source(&source);
    let table = scratch.path("table.cube");
    let size = 9;
    let mut text = format!("TITLE half\nLUT_3D_SIZE {size}\n");
    for blue in 0..size {
        for green in 0..size {
            for red in 0..size {
                let step = |place: usize| 1.0 - place as f64 / (size - 1) as f64;
                text.push_str(&format!(
                    "{} {} {}\n",
                    step(red),
                    step(green),
                    step(blue)
                ));
            }
        }
    }
    fs::write(&table, text).expect("the table is written");
    let plain = scratch.path("plain.mp4");
    let half = scratch.path("half.mp4");
    let whole = scratch.path("whole.mp4");
    for (path, intensity) in [(&plain, None), (&half, Some("0.5")), (&whole, Some("1.0"))] {
        let mut flags = vec!["--color-grade"];
        flags.push(source.to_str().expect("the path is text"));
        flags.push(path.to_str().expect("the path is text"));
        if let Some(intensity) = intensity {
            flags.push("--lut-path");
            flags.push(table.to_str().expect("the path is text"));
            flags.push("--lut-intensity");
            flags.push(intensity);
        }
        let (ok, answer, complaint) = run(&scratch, &flags);
        assert!(ok, "the grading failed: {answer} {complaint}");
    }
    let before = read_picture(&plain);
    let halfway = read_picture(&half);
    let through = read_picture(&whole);
    let lut = CubeLut::read(&table).expect("the table is read");
    // The picture at half strength sits halfway between the picture without
    // the table and the picture through it.
    for index in 0..16 {
        let (column, row) = patch_centre(index);
        let at = (row * WIDTH + column) * 3;
        for channel in 0..3 {
            let start = i32::from(before[at + channel]);
            let middle = i32::from(halfway[at + channel]);
            let end = i32::from(through[at + channel]);
            let middle_way = (start + end) / 2;
            assert!(
                (middle - middle_way).abs() <= 8,
                "the patch {index} is not halfway: {start} {middle} {end}"
            );
        }
    }
    // The picture through the table lands where the table says it should.
    let wanted = expected(
        &before,
        &PrimaryCorrection::neutral(),
        &ToneMaps::neutral(),
        &Keyer::new(Vec::new()),
        Some((&lut, 0.5, LutInterpolation::Trilinear)),
    );
    let gap = difference(&halfway, &wanted);
    assert!(gap <= 8, "the table at half strength is off by {gap}");
}

#[test]
fn a_table_that_inverts_the_picture_inverts_it() {
    let scratch = Scratch::new("inverted");
    let source = scratch.path("source.mp4");
    write_standard_source(&source);
    let table = scratch.path("invert.cube");
    let size = 9;
    let mut text = format!("TITLE invert\nLUT_3D_SIZE {size}\n");
    for blue in 0..size {
        for green in 0..size {
            for red in 0..size {
                let step = |place: usize| 1.0 - place as f64 / (size - 1) as f64;
                text.push_str(&format!(
                    "{} {} {}\n",
                    step(red),
                    step(green),
                    step(blue)
                ));
            }
        }
    }
    fs::write(&table, text).expect("the table is written");
    let graded = scratch.path("inverted.mp4");
    let (ok, answer, complaint) = run(
        &scratch,
        &[
            "--color-grade",
            source.to_str().expect("the path is text"),
            graded.to_str().expect("the path is text"),
            "--lut-path",
            table.to_str().expect("the path is text"),
        ],
    );
    assert!(ok, "the grading failed: {answer} {complaint}");
    let before = read_picture(&source);
    let after = read_picture(&graded);
    // The black patch comes out white and the white patch comes out black.
    assert!(
        patch_colour(&after, 11).0 > 200,
        "the black patch did not invert: {:?}",
        patch_colour(&after, 11)
    );
    assert!(
        patch_colour(&after, 10).0 < 60,
        "the white patch did not invert: {:?}",
        patch_colour(&after, 10)
    );
    // The picture lands where the table says it should.
    let lut = CubeLut::read(&table).expect("the table is read");
    let wanted = expected(
        &before,
        &PrimaryCorrection::neutral(),
        &ToneMaps::neutral(),
        &Keyer::new(Vec::new()),
        Some((&lut, 1.0, LutInterpolation::Trilinear)),
    );
    let gap = difference(&after, &wanted);
    assert!(gap <= 8, "the inverted picture is off by {gap}");
}

#[test]
fn a_secondary_key_corrects_the_colours_it_holds() {
    let scratch = Scratch::new("secondary");
    let source = scratch.path("source.mp4");
    write_standard_source(&source);
    let graded = scratch.path("keyed.mp4");
    let keys = json!([{
        "hue_low": 340.0,
        "hue_high": 20.0,
        "hue_softness": 10.0,
        "saturation_low": 0.0,
        "saturation_high": 1.0,
        "saturation_softness": 0.05,
        "luminance_low": 0.0,
        "luminance_high": 1.0,
        "luminance_softness": 0.05,
        "hue_turn": 120.0,
        "saturation": 1.0,
        "luminance": 1.0,
    }])
    .to_string();
    let (ok, answer, complaint) = run(
        &scratch,
        &[
            "--color-grade",
            source.to_str().expect("the path is text"),
            graded.to_str().expect("the path is text"),
            "--hsl-keys",
            &keys,
        ],
    );
    assert!(ok, "the grading failed: {answer} {complaint}");
    let before = read_picture(&source);
    let after = read_picture(&graded);
    // The red patch turns green, and the blue patch is left alone.
    let red_before = patch_colour(&before, 0);
    let red_after = patch_colour(&after, 0);
    assert!(
        red_after.1 > red_after.0 + 40,
        "the red patch did not turn: {red_before:?} -> {red_after:?}"
    );
    let blue_before = patch_colour(&before, 2);
    let blue_after = patch_colour(&after, 2);
    assert!(
        (i32::from(blue_after.2) - i32::from(blue_before.2)).abs() <= 8,
        "the blue patch was touched: {blue_before:?} -> {blue_after:?}"
    );
    // The picture lands where the key says it should.
    let wanted = expected(
        &before,
        &PrimaryCorrection::neutral(),
        &ToneMaps::neutral(),
        &red_key(),
        None,
    );
    let gap = difference(&after, &wanted);
    assert!(gap <= 8, "the keyed picture is off by {gap}");
}

#[test]
fn a_high_dynamic_range_picture_is_brought_down_to_the_ordinary_range() {
    let scratch = Scratch::new("hdr");
    let source = scratch.path("source.mp4");
    write_quantiser_source(&source);
    let graded = scratch.path("graded.mp4");
    let untouched = scratch.path("untouched.mp4");
    for (path, mode) in [(&graded, "auto"), (&untouched, "off")] {
        let (ok, answer, complaint) = run(
            &scratch,
            &[
                "--color-grade",
                source.to_str().expect("the path is text"),
                path.to_str().expect("the path is text"),
                "--hdr",
                mode,
            ],
        );
        assert!(ok, "the grading failed: {answer} {complaint}");
    }
    // The picture that was brought down carries the ordinary range.
    let tracks = mp4::read_tracks(&graded).expect("the tracks are read");
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .expect("the file carries a picture");
    let colour = video.colour.expect("the picture declares its colour");
    assert_eq!(colour.primaries, 1, "the wide gamut is still declared");
    assert_eq!(colour.transfer, 1, "the quantiser curve is still declared");
    // The picture that was left alone keeps the range it came in.
    let tracks = mp4::read_tracks(&untouched).expect("the tracks are read");
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .expect("the file carries a picture");
    let colour = video.colour.expect("the picture declares its colour");
    assert_eq!(colour.primaries, 9);
    assert_eq!(colour.transfer, 16);
    // The highlight was brought down instead of being cut off.
    let brought = read_picture(&graded);
    let brightest = 3;
    assert!(
        patch_colour(&brought, brightest).0 <= 250,
        "the highlight was cut off: {:?}",
        patch_colour(&brought, brightest)
    );
    // The picture keeps its order: the brighter a patch of the source was,
    // the brighter the tone mapping leaves it.
    for index in 1..4 {
        assert!(
            patch_colour(&brought, index).0 > patch_colour(&brought, index - 1).0,
            "the patches of the picture lost their order at {index}"
        );
    }
    // The picture that was brought down is not the picture that was left
    // alone.
    let left = read_picture(&untouched);
    assert!(
        difference(&brought, &left) > 20,
        "the picture was not brought down"
    );
    // The white of the picture stays white: the colour of the wide gamut
    // was brought into the ordinary gamut without a tint.
    for index in 1..4 {
        let (red, green, blue) = patch_colour(&brought, index);
        let spread = i32::from(red).max(i32::from(green)).max(i32::from(blue))
            - i32::from(red).min(i32::from(green)).min(i32::from(blue));
        assert!(spread <= 6, "the grey patch {index} took a colour: {red} {green} {blue}");
    }
}

#[test]
fn every_tone_mapping_operator_gives_its_own_picture() {
    let scratch = Scratch::new("operators");
    let source = scratch.path("source.mp4");
    write_quantiser_source(&source);
    let mut pictures = Vec::new();
    for operator in ["reinhard", "aces", "hable", "mobius"] {
        let graded = scratch.path(&format!("{operator}.mp4"));
        let (ok, answer, complaint) = run(
            &scratch,
            &[
                "--color-grade",
                source.to_str().expect("the path is text"),
                graded.to_str().expect("the path is text"),
                "--hdr",
                "auto",
                "--hdr-operator",
                operator,
            ],
        );
        assert!(ok, "the grading failed: {answer} {complaint}");
        pictures.push((operator.to_string(), read_picture(&graded)));
    }
    for (index, (name, picture)) in pictures.iter().enumerate() {
        for (other, other_picture) in pictures.iter().skip(index + 1) {
            assert!(
                difference(picture, other_picture) > 4,
                "the operators {name} and {other} gave the same picture"
            );
        }
    }
}

#[test]
fn a_logarithmic_picture_is_brought_down_as_well() {
    let scratch = Scratch::new("hlg");
    let source = scratch.path("source.mp4");
    write_logarithmic_source(&source);
    let graded = scratch.path("graded.mp4");
    let (ok, answer, complaint) = run(
        &scratch,
        &[
            "--color-grade",
            source.to_str().expect("the path is text"),
            graded.to_str().expect("the path is text"),
            "--hdr",
            "auto",
        ],
    );
    assert!(ok, "the grading failed: {answer} {complaint}");
    let tracks = mp4::read_tracks(&graded).expect("the tracks are read");
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .expect("the file carries a picture");
    let colour = video.colour.expect("the picture declares its colour");
    assert_eq!(colour.primaries, 1);
    assert_eq!(colour.transfer, 1);
    let picture = read_picture(&graded);
    for index in 0..4 {
        let (red, green, blue) = patch_colour(&picture, index);
        let spread = i32::from(red).max(i32::from(green)).max(i32::from(blue))
            - i32::from(red).min(i32::from(green)).min(i32::from(blue));
        assert!(spread <= 6, "the grey patch {index} took a colour: {red} {green} {blue}");
    }
}

#[test]
fn the_graded_picture_is_an_mp4_that_carries_every_sound_track() {
    let scratch = Scratch::new("container");
    let source = scratch.path("source.mp4");
    write_standard_source(&source);
    let graded = scratch.path("graded.mp4");
    let (ok, answer, complaint) = run(
        &scratch,
        &[
            "--color-grade",
            source.to_str().expect("the path is text"),
            graded.to_str().expect("the path is text"),
        ],
    );
    assert!(ok, "the grading failed: {answer} {complaint}");
    let bytes = fs::read(&graded).expect("the file is read");
    assert!(
        bytes.windows(4).any(|window| window == b"ftyp"),
        "the graded picture is not an MP4"
    );
    assert!(
        !bytes.windows(4).any(|window| window == b"matroska"),
        "the graded picture is not an MP4"
    );
    let tracks = mp4::read_tracks(&graded).expect("the tracks are read");
    let sounds: Vec<_> = tracks.iter().filter(|track| !track.is_video()).collect();
    assert_eq!(sounds.len(), 2, "the sound tracks were not carried over");
    assert_eq!(sounds[0].language, *b"eng", "the English sound is not the first");
    assert_eq!(sounds[0].name, "English");
    assert_eq!(sounds[1].language, *b"fra");
    assert_eq!(sounds[1].name, "French");
}

#[test]
fn the_grade_the_settings_hold_is_the_grade_that_is_used() {
    let scratch = Scratch::new("settings");
    let source = scratch.path("source.mp4");
    write_standard_source(&source);
    let (ok, answer, complaint) = run(
        &scratch,
        &["--settings-set", "grade.exposure=1.0"],
    );
    assert!(ok, "the setting was not held: {answer} {complaint}");
    let (ok, answer, complaint) = run(&scratch, &["--settings-get", "grade.exposure"]);
    assert!(ok, "the setting was not read: {answer} {complaint}");
    let held: Value = serde_json::from_str(&answer).expect("the answer is a document");
    assert_eq!(held["value"], json!(1.0));

    let from_settings = scratch.path("from-settings.mp4");
    let (ok, answer, complaint) = run(
        &scratch,
        &[
            "--color-grade",
            source.to_str().expect("the path is text"),
            from_settings.to_str().expect("the path is text"),
        ],
    );
    assert!(ok, "the grading failed: {answer} {complaint}");
    let plain = scratch.path("plain.mp4");
    let (ok, answer, complaint) = run(
        &scratch,
        &[
            "--color-grade",
            source.to_str().expect("the path is text"),
            plain.to_str().expect("the path is text"),
            "--exposure",
            "0.0",
        ],
    );
    assert!(ok, "the grading failed: {answer} {complaint}");
    let held_picture = read_picture(&from_settings);
    let plain_picture = read_picture(&plain);
    assert!(
        difference(&held_picture, &plain_picture) > 40,
        "the grade the settings hold was not used"
    );
    // The setting is held in the file the program keeps.
    assert!(
        scratch.path("studio.json").exists(),
        "the setting was not kept"
    );
}

#[test]
fn the_grade_is_written_out_as_a_table_and_read_back() {
    let scratch = Scratch::new("round-trip");
    let source = scratch.path("source.mp4");
    write_standard_source(&source);
    let table = scratch.path("grade.cube");
    let (ok, answer, complaint) = run(
        &scratch,
        &[
            "--color-grade-export-lut",
            table.to_str().expect("the path is text"),
            "--exposure",
            "1.0",
        ],
    );
    assert!(ok, "the table was not written: {answer} {complaint}");
    let text = fs::read_to_string(&table).expect("the table is read");
    assert!(
        text.contains("LUT_3D_SIZE"),
        "the table does not name its size: {text}"
    );
    // The table is as big along each side as it was asked to be.
    let sized = scratch.path("sized.cube");
    let (ok, answer, complaint) = run(
        &scratch,
        &[
            "--color-grade-export-lut",
            sized.to_str().expect("the path is text"),
            "--size",
            "9",
        ],
    );
    assert!(ok, "the sized table was not written: {answer} {complaint}");
    let text = fs::read_to_string(&sized).expect("the table is read");
    assert!(text.contains("LUT_3D_SIZE 9"), "{text}");
    let lines = text.lines().filter(|line| !line.trim().is_empty()).count();
    assert!(lines > 10, "the table holds no samples");
    let table = CubeLut::read(&table).expect("the table is read back");

    // The table that was written out, read back and used, gives the picture
    // the grade gave.
    let through_table = scratch.path("through-table.mp4");
    let (ok, answer, complaint) = run(
        &scratch,
        &[
            "--color-grade",
            source.to_str().expect("the path is text"),
            through_table.to_str().expect("the path is text"),
            "--lut-path",
            scratch.path("grade.cube").to_str().expect("the path is text"),
        ],
    );
    assert!(ok, "the grading failed: {answer} {complaint}");
    let graded = scratch.path("graded.mp4");
    let (ok, answer, complaint) = run(
        &scratch,
        &[
            "--color-grade",
            source.to_str().expect("the path is text"),
            graded.to_str().expect("the path is text"),
            "--exposure",
            "1.0",
        ],
    );
    assert!(ok, "the grading failed: {answer} {complaint}");
    let through = read_picture(&through_table);
    let direct = read_picture(&graded);
    let gap = difference(&through, &direct);
    assert!(gap <= 6, "the table and the grade differ by {gap}");
    // The table is the grade: it lifts the picture the way the grade does.
    let plain = scratch.path("plain.mp4");
    let (ok, answer, complaint) = run(
        &scratch,
        &[
            "--color-grade",
            source.to_str().expect("the path is text"),
            plain.to_str().expect("the path is text"),
        ],
    );
    assert!(ok, "the grading failed: {answer} {complaint}");
    let before = read_picture(&plain);
    assert!(
        difference(&through, &before) > 40,
        "the table did not lift the picture"
    );
    let _ = table;
}

#[test]
fn the_served_tools_grade_a_picture() {
    let scratch = Scratch::new("serve");
    let source = scratch.path("source.mp4");
    write_standard_source(&source);
    let rpc = Rpc::start(&scratch);
    let listed = rpc.listed();
    for name in [
        "color_grade.describe",
        "color_grade.apply",
        "color_grade.export_lut",
        "hdr_tone_map.apply",
    ] {
        assert!(
            listed.iter().any(|tool| tool == name),
            "the program does not serve {name}: {listed:?}"
        );
    }

    let described = rpc.tool("color_grade.describe", json!({}));
    let parameters = described["parameters"]
        .as_array()
        .expect("the description holds the parameters");
    assert!(
        parameters.iter().any(|entry| entry == "exposure"),
        "the description does not hold the exposure: {described}"
    );
    assert!(
        parameters.iter().any(|entry| entry == "lut_interpolation"),
        "the description does not hold the table: {described}"
    );
    assert_eq!(described["operators"], json!(["reinhard", "aces", "hable", "bt2390", "mobius"]));
    assert_eq!(described["interpolations"], json!(["tetrahedral", "trilinear"]));

    let graded = scratch.path("served.mp4");
    let answer = rpc.tool(
        "color_grade.apply",
        json!({
            "source": source.to_str().expect("the path is text"),
            "output": graded.to_str().expect("the path is text"),
            "exposure": 1.0,
        }),
    );
    assert_eq!(answer["action"], "apply");
    assert!(
        graded.exists(),
        "the served tool did not write the picture: {answer}"
    );
    let plain = scratch.path("plain.mp4");
    let (ok, answer, complaint) = run(
        &scratch,
        &[
            "--color-grade",
            source.to_str().expect("the path is text"),
            plain.to_str().expect("the path is text"),
        ],
    );
    assert!(ok, "the grading failed: {answer} {complaint}");
    assert!(
        difference(&read_picture(&graded), &read_picture(&plain)) > 40,
        "the served tool did not lift the picture"
    );

    let table = scratch.path("served.cube");
    let answer = rpc.tool(
        "color_grade.export_lut",
        json!({
            "output": table.to_str().expect("the path is text"),
            "exposure": 1.0,
        }),
    );
    assert_eq!(answer["action"], "export_lut");
    assert!(
        table.exists(),
        "the served tool did not write the table: {answer}"
    );
    // The served tool writes the table as big as it was asked to be.
    let sized = scratch.path("sized.cube");
    let answer = rpc.tool(
        "color_grade.export_lut",
        json!({
            "output": sized.to_str().expect("the path is text"),
            "size": 9,
        }),
    );
    assert_eq!(answer["size"], json!(9));
    let text = fs::read_to_string(&sized).expect("the table is read");
    assert!(text.contains("LUT_3D_SIZE 9"), "{text}");
}

#[test]
fn the_served_tools_bring_a_high_dynamic_range_picture_down() {
    let scratch = Scratch::new("serve-hdr");
    let source = scratch.path("source.mp4");
    write_quantiser_source(&source);
    let rpc = Rpc::start(&scratch);
    let answer = rpc.tool(
        "hdr_tone_map.apply",
        json!({
            "source": source.to_str().expect("the path is text"),
            "output": scratch.path("mapped.mp4").to_str().expect("the path is text"),
            "mode": "auto",
        }),
    );
    assert!(
        answer.get("output").is_some(),
        "the served tool did not answer: {answer}"
    );
    let mapped = scratch.path("mapped.mp4");
    assert!(mapped.exists(), "the picture was not written: {answer}");
    let tracks = mp4::read_tracks(&mapped).expect("the tracks are read");
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .expect("the file carries a picture");
    let colour = video.colour.expect("the picture declares its colour");
    assert_eq!(colour.primaries, 1);
    assert_eq!(colour.transfer, 1);
}

#[test]
fn the_help_of_the_program_names_the_grading() {
    let scratch = Scratch::new("help");
    let (ok, answer, complaint) = run(&scratch, &["--help"]);
    assert!(ok, "the help failed: {answer} {complaint}");
    for name in [
        "--color-grade",
        "--color-grade-export-lut",
        "--exposure",
        "--contrast",
        "--saturation",
        "--curve-luma",
        "--hsl-keys",
        "--lut-path",
        "--lut-intensity",
        "--lut-interpolation",
        "--hdr",
        "--hdr-operator",
    ] {
        assert!(answer.contains(name), "the help does not name {name}: {answer}");
    }
}

#[test]
fn the_panel_of_the_program_covers_every_parameter_of_the_grade() {
    let source = include_str!("../design/widgets/widget.disc-library.color-grade.dzv3");
    let declaration = design_widgets::parse(
        source,
        &design_widgets::WIDGET,
        design_widgets::WIDGET_CATALOG,
        "widget",
    )
    .expect("the declaration of the panel is read");
    let group = declaration
        .slot_children("content")
        .first()
        .copied()
        .expect("the panel holds a group");
    let index = declaration
        .nodes
        .iter()
        .position(|node| node.id == group.id)
        .expect("the group is a node");
    let mut controls = Vec::new();
    for child in declaration.children(index) {
        let Some(field) = child.text("field") else {
            continue;
        };
        controls.push((field.to_owned(), child.widget_class.clone()));
    }
    for (key, field, _label, kind, _unit, _default, _rule) in GRADE_SETTINGS {
        let Some((_, control)) = controls.iter().find(|(name, _)| name == field) else {
            panic!("the panel is missing the control {field} of {key}");
        };
        let wanted = match kind {
            disc_library::settings_registry::ValueType::Bool => vec!["switch"],
            disc_library::settings_registry::ValueType::Text => vec!["text_field", "option_list"],
            _ => vec!["stepper"],
        };
        assert!(
            wanted.contains(&control.as_str()),
            "the control of {key} is not one of {wanted:?}: {control}"
        );
    }
    // The actions of the panel are the operations of the program.
    let commands: Vec<&str> = declaration
        .slot_children("actions")
        .iter()
        .filter_map(|node| node.properties.get("command").and_then(|value| value.as_str()))
        .collect();
    for wanted in [
        "color_grade_apply",
        "color_grade_export_lut",
        "color_grade_add_control_point",
        "color_grade_remove_control_point",
        "color_grade_add_key",
    ] {
        assert!(
            commands.contains(&wanted),
            "the panel does not offer {wanted}: {commands:?}"
        );
    }
}

#[test]
fn the_program_routes_the_actions_of_the_panel_to_the_grading() {
    let panel = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("src/ui_grading_tab.rs"),
    )
    .expect("the panel of the program is read");
    let dialogs = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("src/dialogs.rs"),
    )
    .expect("the dialogs of the program are read");
    // The panel runs the grading through the engine of the program.
    assert!(
        panel.contains("dazzle_color_grade_widgets::apply"),
        "the panel does not run the grading"
    );
    assert!(
        panel.contains("dazzle_color_grade_widgets::export_lut"),
        "the panel does not write the table"
    );
    // The panel offers the actions of the grading.
    for action in [
        "\"grading_page\"",
        "\"grade:apply\"",
        "\"grade:export\"",
        "\"grade:add_point\"",
        "\"grade:remove_point\"",
        "\"grade:add_key\"",
    ] {
        assert!(
            panel.contains(action),
            "the panel does not offer {action}"
        );
    }
    // The dialogs route the actions of the panel to the panel.
    assert!(
        dialogs.contains("grading_action"),
        "the dialogs do not reach the panel"
    );
    assert!(
        dialogs.contains("grading_input"),
        "the keyboard of the panel is not routed"
    );
}
