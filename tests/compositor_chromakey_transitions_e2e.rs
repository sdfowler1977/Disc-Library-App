//! The compositor end-to-end test.
//!
//! The test drives the built program through the command line and through
//! the `--serve` surface over real MP4 files: it writes the sources with the
//! encoder of the program, asks the program to key, composite and change
//! the pictures, reads the finished files back with the decoder of the
//! program and measures the pixels that came out.
//!
//! Every file the test writes lives under the `bloat` folder of the
//! repository, so nothing is left in the working tree.

mod media_pipeline {
    #[path = "../../src/media_pipeline/aac.rs"]
    pub mod aac;
    #[path = "../../src/media_pipeline/aac_lc.rs"]
    mod aac_lc;
    #[path = "../../src/media_pipeline/color.rs"]
    pub mod color;
    #[path = "../../src/media_pipeline/compute.rs"]
    pub mod compute;
    #[path = "../../src/media_pipeline/h264.rs"]
    pub mod h264;
    #[path = "../../src/media_pipeline/h264_cabac.rs"]
    mod h264_cabac;
    #[path = "../../src/media_pipeline/h264_deblock.rs"]
    mod h264_deblock;
    #[path = "../../src/media_pipeline/metadata.rs"]
    pub mod metadata;
    #[path = "../../src/media_pipeline/mp4.rs"]
    pub mod mp4;
    #[path = "../../src/media_pipeline/types.rs"]
    pub mod types;
}

// The encoder of the program reads the settings of the machine it runs on.
#[path = "../src/overrides.rs"]
mod overrides;

use media_pipeline::aac::AacEncoder;
use media_pipeline::color;
use media_pipeline::compute::ComputeTopology;
use media_pipeline::h264::{BaselineH264Decoder, RealH264Encoder};
use media_pipeline::mp4::{self, AudioTrackSpec, Mp4Writer};
use media_pipeline::types::{MediaTags, MemoryPolicy};
use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// The width and height of every picture the test writes.
const SIDE: u32 = 64;

/// The green of the screen the subject stands in front of.
const GREEN: [u8; 3] = [0, 255, 0];
/// The colour of the subject itself.
const RED: [u8; 3] = [200, 40, 40];
/// The colour of the background the subject is laid over.
const BLUE: [u8; 3] = [30, 60, 200];
/// The colour of the picture in front.
const FIRST: [u8; 3] = [200, 40, 40];
/// The colour of the picture behind.
const SECOND: [u8; 3] = [40, 40, 200];

/// A fresh folder for a test, emptied before the test uses it.
fn scratch(label: &str) -> PathBuf {
    let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("bloat")
        .join("scratch")
        .join("compositor-e2e")
        .join(format!("{label}-{}-{seq}", std::process::id()));
    let _ = fs::remove_dir_all(&path);
    fs::create_dir_all(&path).expect("the scratch folder is created");
    path
}

/// Write a clip with the encoder of the program.
///
/// Every picture is painted by the paint function, so the test knows the
/// colour every pixel of the source holds. Every sound track the test names
/// is written as real sound, so the finished file carries it.
fn write_clip(
    path: &Path,
    frames: u32,
    paint: impl Fn(u32, u32, u32) -> [u8; 3],
    audio: &[(&str, u32)],
) {
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut encoder = RealH264Encoder::new(SIDE as usize, SIDE as usize, 10, 4_000);
    let mut writer =
        Mp4Writer::create(path, SIDE, SIDE, 10, &MediaTags::default(), &[]).expect("the file");
    writer.set_video_config(encoder.avcc_record());
    for index in 0..frames {
        let mut rgb = Vec::with_capacity((SIDE * SIDE * 3) as usize);
        for y in 0..SIDE {
            for x in 0..SIDE {
                rgb.extend_from_slice(&paint(index, x, y));
            }
        }
        let (y, u, v) =
            color::rgb24_to_yuv420p(&rgb, SIDE as usize, SIDE as usize).expect("the colour");
        let pts_us = u64::from(index) * 100_000;
        let keyframe = index % 15 == 0;
        let (frame, _receipt) = encoder.encode_yuv420p(&topology, &y, &u, &v, pts_us, keyframe);
        writer
            .write_video_sample(&frame.avcc_sample, frame.keyframe)
            .expect("the picture");
    }
    for (language, frequency) in audio {
        let encoder = AacEncoder::new(48_000, 1, 96);
        let spec = AudioTrackSpec::aac(
            format!("Sound {language}"),
            [
                language.as_bytes()[0],
                language.as_bytes()[1],
                language.as_bytes()[2],
            ],
            48_000,
            1,
            encoder.audio_specific_config(),
        );
        let track = writer.add_audio(spec);
        let mut pcm = Vec::new();
        for step in 0..4_800i32 {
            let value = (step as f32 * 0.01 * *frequency as f32).sin() * 8_000.0;
            pcm.push(value as i16);
        }        for frame in encoder.encode_pcm(&pcm, 0) {
            writer.set_audio_frame_samples(track, frame.samples_per_channel);
            writer.write_audio_sample(track, &frame.data).expect("the sound");
        }
    }
    writer.finish().expect("the file is finished");
}

/// A picture read back from a file.
#[derive(Clone)]
struct Picture {
    width: u32,
    pixels: Vec<u8>,
}

impl Picture {
    /// The colour of one pixel.
    fn at(&self, x: u32, y: u32) -> [u8; 3] {
        let at = ((y as usize * self.width as usize) + x as usize) * 4;
        [
            self.pixels[at],
            self.pixels[at + 1],
            self.pixels[at + 2],
        ]
    }
}

/// Read a file back: the pictures it holds and the tracks it carries.
fn decode(path: &Path) -> (Vec<Picture>, Vec<mp4::Mp4Track>) {
    let tracks = mp4::read_tracks(path).expect("the file holds tracks");
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .expect("the file holds a picture track");
    let mut decoder =
        BaselineH264Decoder::from_avcc(&video.avcc_record).expect("the decoder starts");
    let mut file = fs::File::open(path).expect("the file opens");
    let mut pictures = Vec::new();
    for index in 0..video.sizes.len() {
        let sample = mp4::read_sample(&mut file, video, index).expect("the sample");
        let frame = decoder.decode_avcc_sample(&sample).expect("the picture");
        let colour = color::yuv420p_to_rgb24(&frame.y, &frame.u, &frame.v, frame.width, frame.height)
            .expect("the colour");
        let mut pixels = Vec::with_capacity(colour.len() / 3 * 4);
        for pixel in colour.chunks_exact(3) {
            pixels.extend_from_slice(&[pixel[0], pixel[1], pixel[2], 255]);
        }
        pictures.push(Picture {
            width: frame.width as u32,
            pixels,
        });
    }
    (pictures, tracks)
}

/// Run one operation through the command line of the built program.
fn run_cli(flag: &str, request: &Value) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .arg(flag)
        .arg(request.to_string())
        .output()
        .expect("the program runs");
    assert!(
        output.status.success(),
        "the {flag} call succeeds: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap_or_else(|e| {
        panic!(
            "the answer of {flag} is JSON: {e}: {}",
            String::from_utf8_lossy(&output.stdout)
        )
    })
}

/// Assert that a colour lies close to the colour that was asked for.
fn assert_close(actual: [u8; 3], expected: [u8; 3], tolerance: i32, what: &str) {
    for channel in 0..3 {
        let difference = i32::from(actual[channel]) - i32::from(expected[channel]);
        assert!(
            difference.abs() <= tolerance,
            "{what}: the colour is {actual:?}, close to {expected:?}"
        );
    }
}

/// A subject standing in front of a green screen.
fn paint_subject(_index: u32, x: u32, y: u32) -> [u8; 3] {
    if (20..44).contains(&x) && (20..44).contains(&y) {
        RED
    } else {
        GREEN
    }
}

/// The subject over a background of the given colour.
fn paint_over(colour: [u8; 3]) -> impl Fn(u32, u32, u32) -> [u8; 3] {
    move |_index, _x, _y| colour
}

/// A white square on black, used as a shape.
fn paint_shape(_index: u32, x: u32, y: u32) -> [u8; 3] {
    if (16..48).contains(&x) && (16..48).contains(&y) {
        [255, 255, 255]
    } else {
        [0, 0, 0]
    }
}

/// A gradient that runs along the width, in the given colour.
fn paint_gradient(colour: [u8; 3]) -> impl Fn(u32, u32, u32) -> [u8; 3] {
    move |_index, x, _y| {
        let share = x * 255 / (SIDE - 1);
        [
            (u32::from(colour[0]) * share / 255) as u8,
            (u32::from(colour[1]) * share / 255) as u8,
            (u32::from(colour[2]) * share / 255) as u8,
        ]
    }
}

/// The top half of the picture in one colour, the bottom half in another.
fn paint_halves(top: [u8; 3], bottom: [u8; 3]) -> impl Fn(u32, u32, u32) -> [u8; 3] {
    move |_index, _x, y| if y < SIDE / 2 { top } else { bottom }
}

/// The source clips every test draws on.
struct Sources {
    folder: PathBuf,
    subject: String,
    background: String,
    shape: String,
    first: String,
    second: String,
}
/// Write the source clips of a test.
fn sources(label: &str) -> Sources {
    let folder = scratch(label);
    let subject = folder.join("subject.mp4");
    write_clip(&subject, 6, paint_subject, &[]);
    let background = folder.join("background.mp4");
    write_clip(&background, 6, paint_over(BLUE), &[]);
    let shape = folder.join("shape.mp4");
    write_clip(&shape, 6, paint_shape, &[]);
    let first = folder.join("first.mp4");
    write_clip(&first, 12, paint_over(FIRST), &[]);
    let second = folder.join("second.mp4");
    write_clip(&second, 12, paint_over(SECOND), &[]);
    Sources {
        folder,
        subject: subject.to_string_lossy().into_owned(),
        background: background.to_string_lossy().into_owned(),
        shape: shape.to_string_lossy().into_owned(),
        first: first.to_string_lossy().into_owned(),
        second: second.to_string_lossy().into_owned(),
    }
}

/// A composite that lays one layer over a background.
fn composite_request(sources: &Sources, output: &Path, key: Value) -> Value {
    json!({
        "output": output.to_string_lossy(),
        "width": SIDE,
        "height": SIDE,
        "fps": 10,
        "background": sources.background,
        "layers": [{
            "id": "subject",
            "source": sources.subject,
            "key": key,
        }],
    })
}

/// The key of a green screen with the settings the test names.
fn green_key(similarity: f32, smoothness: f32) -> Value {
    json!({"type": "chroma", "color": "green", "similarity": similarity, "smoothness": smoothness})
}

/// The colour a solid picture of the given colour comes back as.
///
/// The program writes a picture with its encoder and reads it back with its
/// decoder, and the trip is not the identity: the difference planes are
/// quantised and the colour moves with them. So the test asks the program
/// itself what a colour comes back as, and an expectation names the colour
/// the program holds rather than the colour that was asked for.
fn round_trip(folder: &Path, colour: [u8; 3]) -> [u8; 3] {
    let path = folder.join(format!(
        "round-trip-{}-{}-{}.mp4",
        colour[0], colour[1], colour[2]
    ));
    write_clip(&path, 3, paint_over(colour), &[]);
    let (pictures, _tracks) = decode(&path);
    pictures[0].at(32, 32)
}

/// The colour the test measures in the finished file for a canvas that
/// holds a source of the given colour.
///
/// The compositor reads the source from a file, so the canvas holds the
/// colour that comes back from that file, and the finished file is measured
/// the same way.
fn measured_source(folder: &Path, colour: [u8; 3]) -> [u8; 3] {
    round_trip(folder, round_trip(folder, colour))
}

/// The colour the test measures in the finished file for a canvas that
/// holds the given colour.
fn measured_canvas(folder: &Path, colour: [u8; 3]) -> [u8; 3] {
    round_trip(folder, colour)
}

/// The colour the test measures in the finished file for a canvas that
/// holds one pixel of a clip.
///
/// A pixel at the edge of a shape carries a little of the colour around it,
/// because the difference planes are shared by four pixels, so the pixel of
/// the clip itself is what the expectation is worked out from.
fn measured_pixel(folder: &Path, clip: &Path, x: u32, y: u32) -> [u8; 3] {
    let (pictures, _tracks) = decode(clip);
    round_trip(folder, pictures[0].at(x, y))
}

/// The colour two colours give when they are mixed the way the mode says.
///
/// The way of mixing is the one the program uses, so that the expectation
/// names the colour the formula gives and not the one the source asked for.
fn blend(mode: &str, below: [u8; 3], above: [u8; 3]) -> [u8; 3] {
    let mut mixed = [0u8; 3];
    for channel in 0..3 {
        let under = f32::from(below[channel]) / 255.0;
        let over = f32::from(above[channel]) / 255.0;
        let value = match mode {
            "multiply" => under * over,
            "screen" => 1.0 - (1.0 - under) * (1.0 - over),
            "overlay" => {
                if under <= 0.5 {
                    2.0 * under * over
                } else {
                    1.0 - 2.0 * (1.0 - under) * (1.0 - over)
                }
            }
            "add" => (under + over).min(1.0),
            _ => over,
        };
        mixed[channel] = (value * 255.0).round().clamp(0.0, 255.0) as u8;
    }
    mixed
}

#[test]
fn the_compositor_writes_the_colour_the_encoder_gave_it() {
    // The compositor draws a canvas of red, green, blue and alpha for every
    // pixel, and the encoder takes three bytes for every pixel. The colour
    // that comes out of the finished file is the colour that goes in, so a
    // solid picture keeps its colour.
    let sources = sources("colour-held");
    let folder = Path::new(&sources.folder);
    let output = folder.join("plain.mp4");
    let request = json!({
        "output": output.to_string_lossy(),
        "width": SIDE,
        "height": SIDE,
        "fps": 10,
        "background": sources.background,
        "layers": [{"id": "subject", "source": sources.subject}],
    });
    run_cli("--composite", &request);
    let (pictures, _tracks) = decode(&output);
    // The layer holds the whole picture, so the corner is the green screen
    // and the middle is the subject.
    assert_close(
        pictures[0].at(2, 2),
        round_trip(folder, round_trip(folder, GREEN)),
        8,
        "the green screen comes out of the file as it went in",
    );
    assert_close(
        pictures[0].at(32, 32),
        round_trip(folder, round_trip(folder, RED)),
        8,
        "the subject comes out of the file as it went in",
    );
}

#[test]
fn the_chroma_key_replaces_the_green_screen_and_keeps_the_subject() {
    let sources = sources("chroma-key");
    let folder = Path::new(&sources.folder);
    let output = folder.join("keyed.mp4");
    let report = run_cli(
        "--composite",
        &composite_request(&sources, &output, green_key(0.5, 0.1)),
    );
    assert_eq!(report["frames"], 6, "every picture of the source is written");
    let (pictures, _tracks) = decode(&output);
    assert_eq!(pictures.len(), 6);
    let first = &pictures[0];
    assert_close(
        first.at(2, 2),
        measured_source(folder, BLUE),
        8,
        "the green screen is replaced by the background",
    );
    assert_close(
        first.at(32, 32),
        measured_source(folder, RED),
        8,
        "the subject keeps its own colour",
    );
}

#[test]
fn the_chroma_key_reaches_the_pictures_of_a_background_clip() {
    // The same key, asked for on its own, writes the picture of the subject
    // with the screen taken out and the background of the clip behind it.
    let sources = sources("chroma-key-alone");
    let folder = Path::new(&sources.folder);
    let output = folder.join("keyed-alone.mp4");
    let report = run_cli(
        "--chroma-key",
        &json!({
            "source": sources.subject,
            "output": output.to_string_lossy(),
            "width": SIDE,
            "height": SIDE,
            "fps": 10,
            "background": sources.background,
            "background_color": BLUE,
            "key.color": "green",
            "key.similarity": 0.5,
            "key.smoothness": 0.1,
        }),
    );
    assert_eq!(report["frames"], 6);
    let (pictures, _tracks) = decode(&output);
    assert_close(
        pictures[0].at(2, 2),
        measured_source(folder, BLUE),
        8,
        "the screen is taken out and the background shows through",
    );
    assert_close(
        pictures[0].at(32, 32),
        measured_source(folder, RED),
        8,
        "the subject stays",
    );
}

#[test]
fn the_dazzle_panel_draws_the_picture_it_is_given() {
    // The GUI panel holds the plan and dispatches the commands its
    // declaration names. The program answers that panel with a real file,
    // not with a description of one.
    let sources = sources("panel");
    let folder = Path::new(&sources.folder);
    let output = folder.join("panel.mp4");
    let request = json!({
        "output": output.to_string_lossy(),
        "width": SIDE,
        "height": SIDE,
        "fps": 10,
        "background": sources.background,
        "layers": [{"id": "subject", "source": sources.subject}],
        "commands": [
            {"command": "select_key_mode", "arguments": {"mode": "chroma"}},
            {"command": "set_key_colour", "arguments": {"colour": "green"}},
            {"command": "set_field", "arguments": {"field": "key_similarity", "value": 0.5}},
            {"command": "select_layout", "arguments": {"layout": "custom"}},
            {"command": "render"},
        ],
    });
    let answer = run_cli("--compositor-widgets", &request);
    assert_eq!(answer["widget"], "widget.disc-library.compositor");
    assert_eq!(answer["report"]["frames"], 6);
    let commands = answer["commands"].as_array().expect("the commands");
    assert!(
        commands
            .iter()
            .any(|entry| entry["command"] == "render" && entry["node"].as_str().is_some()),
        "the panel names the commands it declares",
    );
    let (pictures, _tracks) = decode(&output);
    assert_close(
        pictures[0].at(2, 2),
        measured_source(folder, BLUE),
        8,
        "the screen is taken out and the background shows through",
    );
    assert_close(
        pictures[0].at(32, 32),
        measured_source(folder, RED),
        8,
        "the subject stays",
    );
}

#[test]
fn the_despill_takes_the_green_out_of_the_edge() {
    let sources = sources("despill");
    let folder = Path::new(&sources.folder);
    let fringe = folder.join("fringe.mp4");
    // A colour that sits in the band of the key, so it is partly taken out
    // and partly kept, the way the edge of a subject sits.
    write_clip(&fringe, 6, paint_over([100, 240, 100]), &[]);
    let plain = folder.join("plain.mp4");
    let spilled = folder.join("spilled.mp4");
    let request = |output: &Path, spill: f32| {
        json!({
            "output": output.to_string_lossy(),
            "width": SIDE,
            "height": SIDE,
            "fps": 10,
            "background": sources.background,
            "layers": [{
                "id": "fringe",
                "source": fringe.to_string_lossy(),
                "key": {"type": "chroma", "color": "green", "similarity": 0.3, "smoothness": 0.25},
            }],
            "key.spill": spill,
        })
    };
    run_cli("--composite", &request(&plain, 0.0));
    run_cli("--composite", &request(&spilled, 1.0));
    let (without, _tracks) = decode(&plain);
    let (with, _tracks) = decode(&spilled);
    let plain_green = i32::from(without[0].at(32, 32)[1]);
    let spilled_green = i32::from(with[0].at(32, 32)[1]);
    assert!(
        spilled_green < plain_green - 10,
        "the spill takes the green out: {spilled_green} against {plain_green}"
    );
}

#[test]
fn the_feather_softens_the_edge_of_the_matte() {
    let sources = sources("feather");
    let output = Path::new(&sources.folder).join("feathered.mp4");
    let mut request = composite_request(&sources, &output, green_key(0.3, 0.1));
    request["layers"][0]["key"]["feather"] = json!(4.0);
    run_cli("--composite", &request);
    let (pictures, _tracks) = decode(&output);
    let edge = pictures[0].at(20, 32)[0];
    let subject = pictures[0].at(32, 32)[0];
    let background = pictures[0].at(2, 2)[0];
    assert!(
        edge < subject - 10 && edge > background + 10,
        "the edge of the matte is soft: {edge} between {background} and {subject}"
    );
}

#[test]
fn the_choke_pulls_the_matte_in_from_its_edge() {
    let sources = sources("choke");
    let folder = Path::new(&sources.folder);
    let plain = folder.join("plain.mp4");
    let choked = folder.join("choked.mp4");
    let request = |output: &Path, choke: f32| {
        let mut request = composite_request(&sources, output, green_key(0.3, 0.1));
        request["layers"][0]["key"]["choke"] = json!(choke);
        request
    };
    run_cli("--composite", &request(&plain, 0.0));
    run_cli("--composite", &request(&choked, 4.0));
    let (without, _tracks) = decode(&plain);
    let (with, _tracks) = decode(&choked);
    assert_close(
        without[0].at(21, 32),
        measured_pixel(folder, Path::new(&sources.subject), 21, 32),
        8,
        "the subject reaches its own edge",
    );
    assert!(
        i32::from(with[0].at(21, 32)[0]) < i32::from(without[0].at(21, 32)[0]) - 10,
        "the choke pulls the matte in: {:?} against {:?}",
        with[0].at(21, 32),
        without[0].at(21, 32)
    );
}

#[test]
fn the_blue_key_and_an_arbitrary_key_work() {
    let sources = sources("other-keys");
    let folder = Path::new(&sources.folder);
    // A subject in front of a blue screen.
    let blue_screen = folder.join("blue-screen.mp4");
    write_clip(
        &blue_screen,
        6,
        |_index, x, y| {
            if (20..44).contains(&x) && (20..44).contains(&y) {
                RED
            } else {
                [0, 0, 255]
            }
        },
        &[],
    );
    let output = folder.join("blue-keyed.mp4");
    let request = json!({
        "output": output.to_string_lossy(),
        "width": SIDE,
        "height": SIDE,
        "fps": 10,
        "background": sources.background,
        "layers": [{
            "id": "subject",
            "source": blue_screen.to_string_lossy(),
            "key": {"type": "chroma", "color": "blue", "similarity": 0.3, "smoothness": 0.1},
        }],
    });
    run_cli("--composite", &request);
    let (pictures, _tracks) = decode(&output);
    assert_close(
        pictures[0].at(2, 2),
        measured_source(folder, BLUE),
        8,
        "the blue screen is replaced by the background",
    );
    assert_close(
        pictures[0].at(32, 32),
        measured_pixel(folder, &blue_screen, 32, 32),
        8,
        "the subject stays",
    );

    // A key of any colour, named by its own numbers.
    let magenta_screen = folder.join("magenta-screen.mp4");
    write_clip(
        &magenta_screen,
        6,
        |_index, x, y| {
            if (20..44).contains(&x) && (20..44).contains(&y) {
                [40, 200, 40]
            } else {
                [255, 0, 255]
            }
        },
        &[],
    );
    let output = folder.join("magenta-keyed.mp4");
    // The key names the colour of the screen as the picture holds it, the
    // way a colour picked off the screen is named.
    let (screen_pictures, _screen_tracks) = decode(&magenta_screen);
    let screen = screen_pictures[0].at(2, 2);
    let request = json!({
        "output": output.to_string_lossy(),
        "width": SIDE,
        "height": SIDE,
        "fps": 10,
        "background": sources.background,
        "layers": [{
            "id": "subject",
            "source": magenta_screen.to_string_lossy(),
            "key": {"type": "chroma", "color": screen, "similarity": 0.3, "smoothness": 0.1},
        }],
    });
    run_cli("--composite", &request);
    let (pictures, _tracks) = decode(&output);
    assert_close(
        pictures[0].at(2, 2),
        measured_source(folder, BLUE),
        8,
        "the screen of any colour is replaced by the background",
    );
    assert_close(
        pictures[0].at(32, 32),
        measured_source(folder, [40, 200, 40]),
        8,
        "the subject of any colour stays",
    );
}

#[test]
fn the_luma_key_picks_the_dark_range_and_the_inverted_matte_picks_the_rest() {
    let sources = sources("luma");
    let folder = Path::new(&sources.folder);
    let half = folder.join("half.mp4");
    write_clip(&half, 6, paint_halves([240, 240, 240], [20, 20, 20]), &[]);
    let keyed = folder.join("luma-keyed.mp4");
    let request = json!({
        "output": keyed.to_string_lossy(),
        "width": SIDE,
        "height": SIDE,
        "fps": 10,
        "background": sources.background,
        "layers": [{
            "id": "picture",
            "source": half.to_string_lossy(),
            "key": {"type": "luma", "range": "dark", "threshold": 0.3, "softness": 0.1},
        }],
    });
    run_cli("--composite", &request);
    let (pictures, _tracks) = decode(&keyed);
    assert_close(
        pictures[0].at(32, 48),
        measured_source(folder, BLUE),
        8,
        "the dark part of the picture is taken out",
    );
    assert_close(
        pictures[0].at(32, 16),
        measured_source(folder, [240, 240, 240]),
        8,
        "the bright part of the picture is kept",
    );

    // The same key, turned the other way round.
    let inverted = folder.join("luma-inverted.mp4");
    let request = json!({
        "output": inverted.to_string_lossy(),
        "width": SIDE,
        "height": SIDE,
        "fps": 10,
        "background": sources.background,
        "layers": [{
            "id": "picture",
            "source": half.to_string_lossy(),
            "key": {"type": "luma", "range": "dark", "threshold": 0.3, "softness": 0.1, "inverted": true},
        }],
    });
    run_cli("--composite", &request);
    let (pictures, _tracks) = decode(&inverted);
    assert_close(
        pictures[0].at(32, 48),
        measured_source(folder, [20, 20, 20]),
        8,
        "the dark part is kept when the key is turned round",
    );
    assert_close(
        pictures[0].at(32, 16),
        measured_source(folder, BLUE),
        8,
        "the bright part is taken out when the key is turned round",
    );
}

#[test]
fn the_track_matte_shows_the_layer_through_the_shape_and_the_inverted_one_shows_the_rest() {
    let sources = sources("track-matte");
    let folder = Path::new(&sources.folder);
    let yellow = folder.join("yellow.mp4");
    write_clip(&yellow, 6, paint_over([230, 220, 40]), &[]);
    let masked = folder.join("masked.mp4");
    let request = json!({
        "output": masked.to_string_lossy(),
        "width": SIDE,
        "height": SIDE,
        "fps": 10,
        "background": sources.background,
        "layers": [
            {"id": "shape", "source": sources.shape},
            {"id": "colour", "source": yellow.to_string_lossy(), "matte": {"layer": "shape"}},
        ],
    });
    run_cli("--composite", &request);
    let (pictures, _tracks) = decode(&masked);
    assert_close(
        pictures[0].at(32, 32),
        measured_source(folder, [230, 220, 40]),
        8,
        "the layer shows through the shape",
    );
    assert_close(
        pictures[0].at(2, 2),
        measured_source(folder, [0, 0, 0]),
        8,
        "the layer is hidden outside the shape",
    );

    // The same matte, turned the other way round.
    let inverted = folder.join("inverted.mp4");
    let request = json!({
        "output": inverted.to_string_lossy(),
        "width": SIDE,
        "height": SIDE,
        "fps": 10,
        "background": sources.background,
        "layers": [
            {"id": "shape", "source": sources.shape},
            {"id": "colour", "source": yellow.to_string_lossy(), "matte": {"layer": "shape", "inverted": true}},
        ],
    });
    run_cli("--composite", &request);
    let (pictures, _tracks) = decode(&inverted);
    assert_close(
        pictures[0].at(2, 2),
        measured_source(folder, [230, 220, 40]),
        8,
        "the layer shows through the turned round matte",
    );
    assert_close(
        pictures[0].at(32, 32),
        measured_source(folder, [255, 255, 255]),
        8,
        "the layer is hidden inside the turned round matte",
    );
}

#[test]
fn the_premultiplied_matte_gives_the_right_edge_and_the_straight_one_the_wrong_one() {
    let sources = sources("premultiplied");
    let folder = Path::new(&sources.folder);
    let straight = folder.join("straight.mp4");
    let premultiplied = folder.join("premultiplied.mp4");
    let request = |output: &Path, premultiplied: bool| {
        let mut request = composite_request(&sources, output, green_key(0.3, 0.1));
        request["layers"][0]["key"]["feather"] = json!(3.0);
        request["layers"][0]["matte"] = json!({"premultiplied": premultiplied});
        request
    };
    run_cli("--composite", &request(&straight, false));
    run_cli("--composite", &request(&premultiplied, true));
    let (plain, _tracks) = decode(&straight);
    let (premultiplied, _tracks) = decode(&premultiplied);
    let plain_red = i32::from(plain[0].at(20, 32)[0]);
    let premultiplied_red = i32::from(premultiplied[0].at(20, 32)[0]);
    assert!(
        premultiplied_red > plain_red + 10,
        "the premultiplied edge keeps its colour: {premultiplied_red} against {plain_red}"
    );
}

#[test]
fn the_blend_modes_add_their_own_values() {
    let sources = sources("blend");
    let folder = Path::new(&sources.folder);
    let grey = folder.join("grey.mp4");
    write_clip(&grey, 6, paint_over([100, 100, 100]), &[]);
    let colour = folder.join("colour.mp4");
    write_clip(&colour, 6, paint_over([200, 50, 25]), &[]);
    // The four ways of mixing, each one worked out from the colours the
    // two sources come back as.
    let below = round_trip(folder, [100, 100, 100]);
    let above = round_trip(folder, [200, 50, 25]);
    let expected = ["multiply", "screen", "overlay", "add"];
    for mode in expected {
        let output = folder.join(format!("{mode}.mp4"));
        let request = json!({
            "output": output.to_string_lossy(),
            "width": SIDE,
            "height": SIDE,
            "fps": 10,
            "background": grey.to_string_lossy(),
            "layers": [{
                "id": "colour",
                "source": colour.to_string_lossy(),
                "blend": mode,
            }],
        });
        run_cli("--composite", &request);
        let (pictures, _tracks) = decode(&output);
        assert_close(
            pictures[0].at(32, 32),
            measured_canvas(folder, blend(mode, below, above)),
            8,
            &format!("the {mode} mode gives the value the formula gives"),
        );
    }
}

#[test]
fn the_picture_in_picture_layer_sits_where_it_is_asked_to() {
    let sources = sources("pip");
    let folder = Path::new(&sources.folder);
    let output = folder.join("pip.mp4");
    let request = json!({
        "output": output.to_string_lossy(),
        "width": SIDE,
        "height": SIDE,
        "fps": 10,
        "background": sources.background,
        "layers": [{
            "id": "picture",
            "source": sources.subject,
            "position": [16, 16],
            "scale": [0.5, 0.5],
            "key": green_key(0.3, 0.1),
        }],
    });
    run_cli("--composite", &request);
    let (pictures, _tracks) = decode(&output);
    assert_close(
        pictures[0].at(32, 32),
        measured_source(folder, RED),
        8,
        "the layer sits in the middle of the picture",
    );
    assert_close(
        pictures[0].at(2, 2),
        measured_source(folder, BLUE),
        8,
        "the background shows around the layer",
    );
    assert_close(
        pictures[0].at(56, 56),
        measured_source(folder, BLUE),
        8,
        "the layer holds the size it was asked for",
    );
}

#[test]
fn the_layer_carries_a_border_and_a_shadow() {
    let sources = sources("border-shadow");
    let folder = Path::new(&sources.folder);
    let output = folder.join("bordered.mp4");
    let request = json!({
        "output": output.to_string_lossy(),
        "width": SIDE,
        "height": SIDE,
        "fps": 10,
        "background": sources.background,
        "layers": [{
            "id": "picture",
            "source": sources.subject,
            "position": [16, 16],
            "scale": [0.5, 0.5],
            "key": green_key(0.5, 0.1),
            "border": {"width": 2, "color": [255, 255, 0]},
            "shadow": {
                "offset_x": 6,
                "offset_y": 6,
                "blur": 1,
                "opacity": 0.8,
                "color": [0, 0, 0],
            },
        }],
    });
    run_cli("--composite", &request);
    let (pictures, _tracks) = decode(&output);
    // The subject is half the size of the canvas and stands in its middle,
    // so the ring of pixels just outside it carries the border.
    assert_close(
        pictures[0].at(24, 32),
        measured_canvas(folder, [255, 255, 0]),
        8,
        "the border is drawn around the subject",
    );
    // The shadow falls on the background below and to the right of the
    // subject, and it takes the colour of the background down with it.
    let background = round_trip(folder, BLUE);
    let shadowed = background.map(|channel| (f32::from(channel) * 0.2).round() as u8);
    assert_close(
        pictures[0].at(40, 40),
        measured_canvas(folder, shadowed),
        8,
        "the shadow falls on the background",
    );
}

#[test]
fn the_split_screen_layout_gives_each_source_its_own_region() {
    let sources = sources("split");
    let folder = Path::new(&sources.folder);
    let output = folder.join("split.mp4");
    let request = json!({
        "output": output.to_string_lossy(),
        "width": SIDE,
        "height": SIDE,
        "fps": 10,
        "layout": "side_by_side",
        "background_color": [0, 0, 0],
        "layers": [
            {"id": "left", "source": sources.first},
            {"id": "right", "source": sources.second},
        ],
    });
    run_cli("--composite", &request);
    let (pictures, _tracks) = decode(&output);
    assert_close(
        pictures[0].at(10, 32),
        measured_source(folder, FIRST),
        8,
        "the first source holds the left half",
    );
    assert_close(
        pictures[0].at(54, 32),
        measured_source(folder, SECOND),
        8,
        "the second source holds the right half",
    );

    let output = folder.join("stacked.mp4");
    let request = json!({
        "output": output.to_string_lossy(),
        "width": SIDE,
        "height": SIDE,
        "fps": 10,
        "layout": "top_bottom",
        "background_color": [0, 0, 0],
        "layers": [
            {"id": "top", "source": sources.first},
            {"id": "bottom", "source": sources.second},
        ],
    });
    run_cli("--composite", &request);
    let (pictures, _tracks) = decode(&output);
    assert_close(
        pictures[0].at(32, 10),
        measured_source(folder, FIRST),
        8,
        "the first source holds the top half",
    );
    assert_close(
        pictures[0].at(32, 54),
        measured_source(folder, SECOND),
        8,
        "the second source holds the bottom half",
    );

    let output = folder.join("grid.mp4");
    let request = json!({
        "output": output.to_string_lossy(),
        "width": SIDE,
        "height": SIDE,
        "fps": 10,
        "layout": "grid_2x2",
        "background_color": [0, 0, 0],
        "layers": [
            {"id": "one", "source": sources.first},
            {"id": "two", "source": sources.second},
            {"id": "three", "source": sources.subject},
            {"id": "four", "source": sources.shape},
        ],
    });
    run_cli("--composite", &request);
    let (pictures, _tracks) = decode(&output);
    assert_close(
        pictures[0].at(16, 16),
        measured_source(folder, FIRST),
        8,
        "the first source holds the top left quarter",
    );
    assert_close(
        pictures[0].at(48, 16),
        measured_source(folder, SECOND),
        8,
        "the second source holds the top right quarter",
    );
    assert_close(
        pictures[0].at(16, 48),
        measured_source(folder, RED),
        8,
        "the third source holds the bottom left quarter",
    );
}

#[test]
fn more_layers_than_any_fixed_number_composite() {
    let sources = sources("many-layers");
    let folder = Path::new(&sources.folder);
    let white = folder.join("white.mp4");
    write_clip(&white, 6, paint_over([255, 255, 255]), &[]);
    let output = folder.join("many.mp4");
    let count = 12;
    let mut layers = Vec::new();
    let mut places = Vec::new();
    for index in 0..count {
        let x = (index % 4) as u32 * 14;
        let y = (index / 4) as u32 * 18;
        places.push((x + 4, y + 4));
        layers.push(json!({
            "id": format!("layer{index}"),
            "source": white.to_string_lossy(),
            "position": [x, y],
            "scale": [0.15, 0.15],
        }));
    }
    let request = json!({
        "output": output.to_string_lossy(),
        "width": SIDE,
        "height": SIDE,
        "fps": 10,
        "background_color": [0, 0, 0],
        "layers": layers,
    });
    run_cli("--composite", &request);
    let (pictures, _tracks) = decode(&output);
    let white = measured_source(folder, [255, 255, 255]);
    for (x, y) in places {
        assert_close(
            pictures[0].at(x, y),
            white,
            8,
            &format!("the layer at {x},{y} is in the picture"),
        );
    }
}

/// The change of picture between two clips, and where its middle falls.
///
/// The clips hold twelve pictures each and the change lasts nine of them, so
/// the middle of the change falls exactly on the frame the test looks at.
fn change_request(first: &str, second: &str, output: &Path, kind: &str) -> Value {
    json!({
        "first": first,
        "second": second,
        "output": output.to_string_lossy(),
        "width": SIDE,
        "height": SIDE,
        "fps": 10,
        "transition.kind": kind,
        "transition.duration_ms": 900,
        "transition.direction": "right",
    })
}

/// The middle of the change, and the pictures that came out.
fn middle_of_change(output: &Path) -> Vec<Picture> {
    let (pictures, _tracks) = decode(output);
    // Twelve pictures on each side, nine of them taken by the change: the
    // middle of the change is the fifth picture of it.
    let start = 12 - 9;
    pictures[start..start + 9].to_vec()
}

#[test]
fn the_cross_dissolve_mixes_the_two_pictures_into_each_other() {
    let sources = sources("dissolve");
    let folder = Path::new(&sources.folder);
    let output = folder.join("dissolve.mp4");
    run_cli("--transition", &change_request(&sources.first, &sources.second, &output, "cross_dissolve"));
    let change = middle_of_change(&output);
    assert_eq!(change.len(), 9);
    let middle = &change[4];
    // The two pictures are read from their own files, so the mix is worked
    // out from the colours they come back as.
    let folder = Path::new(&sources.folder);
    let first = round_trip(folder, FIRST);
    let second = round_trip(folder, SECOND);
    let mut mixed = [0u8; 3];
    for channel in 0..3 {
        mixed[channel] = ((u16::from(first[channel]) + u16::from(second[channel])) / 2) as u8;
    }
    assert_close(
        middle.at(32, 32),
        measured_canvas(folder, mixed),
        8,
        "the middle of the dissolve is the mix of the two pictures",
    );
}

#[test]
fn the_dip_to_black_and_the_dip_to_white_reach_their_colour_at_the_middle() {
    let sources = sources("dip");
    let folder = Path::new(&sources.folder);
    let black = folder.join("dip-black.mp4");
    run_cli("--transition", &change_request(&sources.first, &sources.second, &black, "dip_to_black"));
    let change = middle_of_change(&black);
    assert_close(
        change[4].at(32, 32),
        measured_canvas(folder, [0, 0, 0]),
        8,
        "the middle of the dip to black is black",
    );
    let white = folder.join("dip-white.mp4");
    run_cli("--transition", &change_request(&sources.first, &sources.second, &white, "dip_to_white"));
    let change = middle_of_change(&white);
    assert_close(
        change[4].at(32, 32),
        measured_canvas(folder, [255, 255, 255]),
        8,
        "the middle of the dip to white is white",
    );
}

#[test]
fn the_wipe_splits_the_picture_at_the_middle() {
    let sources = sources("wipe");
    let folder = Path::new(&sources.folder);
    let output = folder.join("wipe.mp4");
    run_cli(
        "--transition",
        &change_request(
            &sources.first,
            &sources.second,
            &output,
            "wipe",
        ),
    );
    let change = middle_of_change(&output);
    let middle = &change[4];
    // The new picture stands in the half the edge has reached, and the old
    // picture still holds the rest. The edge stands at the middle of the
    // canvas, so the last pixel of the new half and the first of the old
    // one show the two pictures.
    assert_close(
        middle.at(8, 32),
        measured_source(folder, SECOND),
        8,
        "the new picture holds the half the edge has reached",
    );
    assert_close(
        middle.at(31, 32),
        measured_source(folder, SECOND),
        8,
        "the new picture holds the half the edge has reached",
    );
    assert_close(
        middle.at(32, 32),
        measured_source(folder, FIRST),
        8,
        "the old picture holds the rest",
    );
    assert_close(
        middle.at(48, 32),
        measured_source(folder, FIRST),
        8,
        "the old picture holds the rest",
    );
}

#[test]
fn the_slide_brings_the_new_picture_in_over_the_old_one() {
    let sources = sources("slide");
    let folder = Path::new(&sources.folder);
    let first = folder.join("first-gradient.mp4");
    let second = folder.join("second-gradient.mp4");
    write_clip(&first, 12, paint_gradient([255, 0, 0]), &[]);
    write_clip(&second, 12, paint_gradient([0, 0, 255]), &[]);
    let output = folder.join("slide.mp4");
    run_cli(
        "--transition",
        &change_request(
            &first.to_string_lossy(),
            &second.to_string_lossy(),
            &output,
            "slide",
        ),
    );
    let change = middle_of_change(&output);
    let middle = &change[4];
    // The new picture slides in over the old one, so it shows the part of
    // its own gradient that the slide has carried into the canvas.
    assert_close(
        middle.at(8, 32),
        measured_pixel(folder, &second, 40, 32),
        8,
        "the new picture slides in over the old one",
    );
    // The old picture stays where it was.
    assert_close(
        middle.at(48, 32),
        measured_pixel(folder, &first, 48, 32),
        8,
        "the old picture stays where it was",
    );
}

#[test]
fn the_push_carries_the_old_picture_out() {
    let sources = sources("push");
    let folder = Path::new(&sources.folder);
    let first = folder.join("first-gradient.mp4");
    let second = folder.join("second-gradient.mp4");
    write_clip(&first, 12, paint_gradient([255, 0, 0]), &[]);
    write_clip(&second, 12, paint_gradient([0, 0, 255]), &[]);
    let output = folder.join("push.mp4");
    run_cli(
        "--transition",
        &change_request(
            &first.to_string_lossy(),
            &second.to_string_lossy(),
            &output,
            "push",
        ),
    );
    let change = middle_of_change(&output);
    let middle = &change[4];
    // The new picture comes in at the side the travel starts from.
    assert_close(
        middle.at(8, 32),
        measured_pixel(folder, &second, 40, 32),
        8,
        "the new picture comes in at the side the travel starts from",
    );
    // The old picture is carried out, so it shows the part of its own
    // gradient that the push has taken with it.
    assert_close(
        middle.at(48, 32),
        measured_pixel(folder, &first, 16, 32),
        8,
        "the old picture is carried out",
    );
}

#[test]
fn the_iris_opens_a_circle_over_the_picture() {
    let sources = sources("iris");
    let folder = Path::new(&sources.folder);
    let output = folder.join("iris.mp4");
    run_cli("--transition", &change_request(&sources.first, &sources.second, &output, "iris"));
    let change = middle_of_change(&output);
    let middle = &change[4];
    let folder = Path::new(&sources.folder);
    assert_close(
        middle.at(32, 32),
        measured_source(folder, SECOND),
        8,
        "the circle holds the new picture in the middle",
    );
    assert_close(
        middle.at(2, 2),
        measured_source(folder, FIRST),
        8,
        "the old picture holds the corner",
    );
}

#[test]
fn the_duration_and_the_easing_change_the_progress_of_the_change() {
    let sources = sources("progress");
    let folder = Path::new(&sources.folder);
    let short = folder.join("short.mp4");
    let mut request = change_request(&sources.first, &sources.second, &short, "cross_dissolve");
    request["transition.duration_ms"] = json!(300);
    run_cli("--transition", &request);
    let (short_pictures, _tracks) = decode(&short);
    let long = folder.join("long.mp4");
    let mut request = change_request(&sources.first, &sources.second, &long, "cross_dissolve");
    request["transition.duration_ms"] = json!(1_800);
    run_cli("--transition", &request);
    let (long_pictures, _tracks) = decode(&long);
    assert!(
        long_pictures.len() < short_pictures.len(),
        "a longer change takes more of the two clips: {} against {}",
        long_pictures.len(),
        short_pictures.len()
    );

    // The same change, read early and read late.
    let eased = folder.join("eased.mp4");
    let mut request = change_request(&sources.first, &sources.second, &eased, "cross_dissolve");
    request["transition.duration_ms"] = json!(900);
    request["transition.easing"] = json!("quadratic_in");
    run_cli("--transition", &request);
    let (eased_pictures, _tracks) = decode(&eased);
    let (plain_pictures, _tracks) = decode(&short);
    // The first picture of the change is further from the old picture when
    // the change eases in.
    let eased_first = &eased_pictures[12 - 3];
    let plain_first = &plain_pictures[12 - 3];
    assert!(
        i32::from(eased_first.at(32, 32)[0]) < i32::from(plain_first.at(32, 32)[0]),
        "the eased change stays with the old picture longer: {:?} against {:?}",
        eased_first.at(32, 32),
        plain_first.at(32, 32)
    );
}

#[test]
fn the_finished_file_is_an_mp4_that_carries_every_sound_track_english_first() {
    let sources = sources("audio");
    let folder = Path::new(&sources.folder);
    let spoken = folder.join("spoken.mp4");
    write_clip(&spoken, 6, paint_subject, &[("eng", 440), ("fra", 660)]);
    let output = folder.join("spoken-out.mp4");
    let request = json!({
        "output": output.to_string_lossy(),
        "width": SIDE,
        "height": SIDE,
        "fps": 10,
        "background": sources.background,
        "layers": [{
            "id": "subject",
            "source": spoken.to_string_lossy(),
            "key": green_key(0.3, 0.1),
        }],
    });
    run_cli("--composite", &request);
    // The container is an MP4.
    let head = fs::read(&output).expect("the file is read");
    assert!(
        head.windows(4).any(|window| window == b"ftyp"),
        "the finished file is an MP4"
    );
    let (_pictures, tracks) = decode(&output);
    let sounds: Vec<_> = tracks.iter().filter(|track| !track.is_video()).collect();
    assert_eq!(sounds.len(), 2, "every sound track of the source is carried");
    assert_eq!(
        sounds[0].language,
        [b'e', b'n', b'g'],
        "the English track stands first"
    );
    assert_eq!(
        sounds[1].language,
        [b'f', b'r', b'a'],
        "the second track keeps its language"
    );
    assert!(
        sounds[0].name.contains("eng") && sounds[1].name.contains("fra"),
        "every track keeps its name: {:?} and {:?}",
        sounds[0].name,
        sounds[1].name
    );
}

/// One free loopback port, taken and released for the server to bind.
fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a free port is found");
    listener.local_addr().expect("the port is reported").port()
}

/// The server of the `--serve` mode, with the key it asks for.
struct Server {
    port: u16,
    key: String,
    child: Child,
}

impl Server {
    /// Start the server on a folder of its own.
    fn start(label: &str) -> Server {
        let data = scratch(label);
        // The settings the server reads at the start: the tenth line is the
        // switch that turns the server on.
        let settings = "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
        fs::write(data.join("settings"), settings).expect("the settings are written");
        let port = free_port();
        let mut child = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .arg("--serve")
            .arg(port.to_string())
            .env("DISC_LIBRARY_DATA", &data)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the server starts");
        let mut stdout = BufReader::new(child.stdout.take().expect("the address line"));
        let mut line = String::new();
        stdout.read_line(&mut line).expect("the address line arrives");
        let address = line.trim().to_string();
        assert!(
            address.starts_with("http://127.0.0.1:"),
            "the server serves on loopback: {address:?}"
        );
        let key = fs::read_to_string(data.join("harness-v2.key")).expect("the bearer key");
        let key = key.trim().to_string();
        assert_eq!(key.len(), 64, "the bearer key is 64 hex characters");
        Server { port, key, child }
    }

    /// One request to the server, answered with its body.
    fn post(&self, body: &Value) -> Value {
        let payload = body.to_string();
        let mut stream =
            TcpStream::connect(("127.0.0.1", self.port)).expect("the server is reachable");
        stream
            .set_read_timeout(Some(Duration::from_secs(30)))
            .expect("the read timeout is set");
        let head = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            self.key,
            payload.len()
        );
        stream.write_all(head.as_bytes()).expect("the request is sent");
        stream.write_all(payload.as_bytes()).expect("the body is sent");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("the answer arrives");
        let split = raw
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("the answer is a whole message");
        serde_json::from_slice(&raw[split + 4..]).expect("the answer is JSON")
    }

    /// The names of the tools the server offers.
    fn tools(&self) -> Vec<String> {
        let answer = self.post(&json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}));
        answer["result"]["tools"]
            .as_array()
            .expect("the tools are listed")
            .iter()
            .map(|tool| tool["name"].as_str().unwrap_or_default().to_string())
            .collect()
    }

    /// One call of one tool, answered with its result.
    fn call(&self, name: &str, arguments: Value) -> Value {
        let answer = self.post(&json!({
            "jsonrpc":"2.0","id":2,"method":"tools/call",
            "params":{"name":name,"arguments":arguments},
        }));
        let result = answer
            .get("result")
            .unwrap_or_else(|| panic!("the {name} call answers: {answer}"));
        assert!(
            !result["isError"].as_bool().unwrap_or(false),
            "the {name} call succeeds: {result}"
        );
        result.clone()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn the_server_offers_the_compositor_tools_and_answers_the_same_picture() {
    let sources = sources("rpc");
    let server = Server::start("rpc-server");
    let tools = server.tools();
    for name in [
        "chroma_key",
        "composite",
        "transition",
        "compositor_describe",
        "chroma_key.apply",
        "matte.composite",
        "compositor.render",
        "transition.render",
    ] {
        assert!(tools.iter().any(|tool| tool == name), "the {name} tool is offered");
    }

    let folder = Path::new(&sources.folder);
    let through_rpc = folder.join("rpc.mp4");
    let request = composite_request(&sources, &through_rpc, green_key(0.5, 0.1));
    let result = server.call("compositor.render", json!({"input": request}));
    assert_eq!(result["structuredContent"]["frames"], 6);
    let (pictures, _tracks) = decode(&through_rpc);
    assert_close(
        pictures[0].at(2, 2),
        measured_source(folder, BLUE),
        8,
        "the server replaces the green screen as well",
    );
    assert_close(
        pictures[0].at(32, 32),
        measured_source(folder, RED),
        8,
        "the subject stays",
    );

    // The plain name answers the same way.
    let through_plain = folder.join("rpc-plain.mp4");
    let request = composite_request(&sources, &through_plain, green_key(0.5, 0.1));
    let result = server.call("composite", json!({"input": request}));
    assert_eq!(result["structuredContent"]["frames"], 6);
    let (pictures, _tracks) = decode(&through_plain);
    assert_close(
        pictures[0].at(2, 2),
        measured_source(folder, BLUE),
        8,
        "the plain name works as well",
    );
}

#[test]
fn the_render_queue_draws_a_compositor_plan() {
    let sources = sources("queue");
    let folder = Path::new(&sources.folder);
    let server = Server::start("queue-server");
    let output = folder.join("queued.mp4");
    let plan = json!({
        "width": SIDE,
        "height": SIDE,
        "fps": 10,
        "background": sources.background,
        "layers": [{
            "id": "subject",
            "source": sources.subject,
            "key": green_key(0.5, 0.1),
        }],
    });
    server.call(
        "render_queue",
        json!({
            "action": "render",
            "source": sources.subject,
            "output": output.to_string_lossy(),
            "plan": plan.to_string(),
        }),
    );
    assert!(output.exists(), "the queue wrote the file");
    let (pictures, _tracks) = decode(&output);
    assert!(!pictures.is_empty(), "the queue wrote pictures");
    assert_close(
        pictures[0].at(2, 2),
        measured_source(folder, BLUE),
        8,
        "the queue draws the plan it was given",
    );
    assert_close(
        pictures[0].at(32, 32),
        measured_source(folder, RED),
        8,
        "the subject stays",
    );
}

#[test]
fn the_settings_of_the_compositor_persist() {
    let sources = sources("settings");
    let folder = Path::new(&sources.folder);
    let data = scratch("settings-data");
    fs::write(
        data.join("studio.json"),
        json!({"overrides": {"compositor.blend_mode": "multiply"}}).to_string(),
    )
    .expect("the settings are written");
    let grey = folder.join("grey.mp4");
    write_clip(&grey, 6, paint_over([100, 100, 100]), &[]);
    let colour = folder.join("colour.mp4");
    write_clip(&colour, 6, paint_over([200, 50, 25]), &[]);
    let request = json!({
        "output": folder.join("saved.mp4").to_string_lossy(),
        "width": SIDE,
        "height": SIDE,
        "fps": 10,
        "background": grey.to_string_lossy(),
        "layers": [{"id": "colour", "source": colour.to_string_lossy()}],
    });
    let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .arg("--composite")
        .arg(request.to_string())
        .env("DISC_LIBRARY_DATA", &data)
        .output()
        .expect("the program runs");
    assert!(
        output.status.success(),
        "the call succeeds: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let (pictures, _tracks) = decode(&folder.join("saved.mp4"));
    // The saved blend mode multiplies the two colours together.
    let below = round_trip(folder, [100, 100, 100]);
    let above = round_trip(folder, [200, 50, 25]);
    assert_close(
        pictures[0].at(32, 32),
        measured_canvas(folder, blend("multiply", below, above)),
        8,
        "the saved blend mode is used",
    );
}

fn run_cli_expect_err(flag: &str, request: &Value) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .arg(flag)
        .arg(request.to_string())
        .output()
        .expect("the program runs");
    assert!(
        !output.status.success(),
        "expected {flag} to fail for {request}, but succeeded with: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn external_tools_available() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
        && Command::new("ffprobe")
            .arg("-version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
}

fn ffprobe_json(path: &Path) -> Value {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            path.to_str().unwrap(),
        ])
        .output()
        .expect("ffprobe runs");
    assert!(
        output.status.success(),
        "ffprobe failed on {}: {}",
        path.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("ffprobe JSON")
}

fn ffmpeg_decode_clean(path: &Path) {
    let output = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-xerror",
            "-i",
            path.to_str().unwrap(),
            "-f",
            "null",
            "-",
        ])
        .output()
        .expect("ffmpeg decode check runs");
    assert!(
        output.status.success() && output.stderr.is_empty(),
        "ffmpeg failed decoding {}: {}",
        path.display(),
        String::from_utf8_lossy(&output.stderr)
    );
}

fn assert_no_temp_leftovers(dir: &Path) {
    for entry in fs::read_dir(dir).expect("read dir") {
        let name = entry.expect("dir entry").file_name();
        let name = name.to_string_lossy();
        assert!(
            !name.contains(".compositor-tmp-"),
            "leftover temp file in {}: {name}",
            dir.display()
        );
    }
}

#[test]
fn ordinary_h264_pframe_non_faststart_audio_mp4_decodes_cleanly_with_zero_lavc_leak() {
    if !external_tools_available() {
        return;
    }
    let folder = scratch("h264-pframe-lavc");
    let subject_baseline = folder.join("subject_baseline.mp4");
    let subject_main = folder.join("subject_main.mp4");
    let bg_mp4 = folder.join("bg_audio.mp4");

    // Non-faststart H.264 MP4s with P-frames (both baseline and Main CABAC!) + AAC audio
    // carrying external encoder signatures ("Lavc...") inside AAC fill elements.
    for (path, profile_args) in [
        (
            &subject_baseline,
            vec!["-profile:v", "baseline", "-g", "10"],
        ),
        (
            &subject_main,
            vec!["-profile:v", "main", "-bf", "0", "-g", "10"],
        ),
    ] {
        let status = Command::new("ffmpeg")
            .args([
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=0x00ff00:s=64x64:r=10:d=0.6,drawbox=x=20:y=20:w=24:h=24:color=0xc82828:t=fill",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=48000:duration=0.6",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
            ])
            .args(&profile_args)
            .args(["-c:a", "aac", "-b:a", "96k", path.to_str().unwrap()])
            .status()
            .expect("ffmpeg generates subject MP4");
        assert!(status.success(), "ffmpeg failed generating {}", path.display());
    }
    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x1e3cc8:s=64x64:r=10:d=0.6",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=880:sample_rate=48000:duration=0.6",
            "-c:v",
            "libx264",
            "-profile:v",
            "baseline",
            "-pix_fmt",
            "yuv420p",
            "-g",
            "10",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
            bg_mp4.to_str().unwrap(),
        ])
        .status()
        .expect("ffmpeg generates bg MP4");
    assert!(status.success());

    // Confirm input is genuinely non-faststart (mdat before moov) and carries Lavc audio signature.
    let raw_in = fs::read(&subject_baseline).unwrap();
    let mdat_pos = raw_in.windows(4).position(|w| w == b"mdat").unwrap();
    let moov_pos = raw_in.windows(4).position(|w| w == b"moov").unwrap();
    assert!(mdat_pos < moov_pos, "fixture must be non-faststart");
    assert!(
        raw_in.windows(4).any(|w| w == b"Lavc"),
        "fixture audio must contain Lavc signature to verify scrubbing"
    );

    // 1. Chroma-key composite with Baseline P-frame non-faststart MP4 + audio
    let out_baseline = folder.join("out_baseline.mp4");
    let report = run_cli(
        "--composite",
        &json!({
            "output": out_baseline.to_string_lossy(),
            "width": 64,
            "height": 64,
            "fps": 10,
            "background": bg_mp4.to_string_lossy(),
            "layers": [{
                "id": "subject",
                "source": subject_baseline.to_string_lossy(),
                "key": green_key(0.5, 0.1),
            }],
        }),
    );
    assert_eq!(report["frames"], 6);
    assert_eq!(report["audio"].as_array().unwrap().len(), 1);
    let out_bytes = fs::read(&out_baseline).unwrap();
    assert!(
        !out_bytes.windows(4).any(|w| w == b"Lavc"),
        "output MP4 must never leak Lavc from copied audio"
    );
    media_pipeline::metadata::verify_clean_metadata(&out_bytes).expect("clean metadata");
    ffmpeg_decode_clean(&out_baseline);
    let probe = ffprobe_json(&out_baseline);
    let streams = probe["streams"].as_array().unwrap();
    assert!(streams.iter().any(|s| s["codec_name"] == "h264"));
    assert!(streams.iter().any(|s| s["codec_name"] == "aac"));

    let (pics, _) = decode(&out_baseline);
    assert!(pics[0].at(2, 2)[2] > 150 && pics[0].at(2, 2)[1] < 100);
    assert!(pics[0].at(32, 32)[0] > 150 && pics[0].at(32, 32)[2] < 100);

    // 2. Chroma-key composite with Main-profile CABAC P-frame MP4 + audio
    let out_main = folder.join("out_main.mp4");
    let report_main = run_cli(
        "--composite",
        &json!({
            "output": out_main.to_string_lossy(),
            "width": 64,
            "height": 64,
            "fps": 10,
            "background": bg_mp4.to_string_lossy(),
            "layers": [{
                "id": "subject",
                "source": subject_main.to_string_lossy(),
                "key": green_key(0.5, 0.1),
            }],
        }),
    );
    assert_eq!(report_main["frames"], 6);
    let out_main_bytes = fs::read(&out_main).unwrap();
    assert!(!out_main_bytes.windows(4).any(|w| w == b"Lavc"));
    media_pipeline::metadata::verify_clean_metadata(&out_main_bytes).expect("clean metadata");
    ffmpeg_decode_clean(&out_main);

    // 3. Transition between two audio-bearing ffmpeg MP4s with zero Lavc leak
    let out_trans = folder.join("out_transition.mp4");
    let report_trans = run_cli(
        "--transition",
        &json!({
            "first": subject_baseline.to_string_lossy(),
            "second": bg_mp4.to_string_lossy(),
            "output": out_trans.to_string_lossy(),
            "width": 64,
            "height": 64,
            "fps": 10,
            "kind": "wipe",
            "direction": "right",
            "duration_ms": 300,
        }),
    );
    assert!(report_trans["frames"].as_u64().unwrap() >= 6);
    let out_trans_bytes = fs::read(&out_trans).unwrap();
    assert!(!out_trans_bytes.windows(4).any(|w| w == b"Lavc"));
    media_pipeline::metadata::verify_clean_metadata(&out_trans_bytes).expect("clean metadata");
    ffmpeg_decode_clean(&out_trans);
    assert_no_temp_leftovers(&folder);
}

#[test]
fn vob_mpeg2_and_still_images_composite_as_layers_and_decode_externally() {
    if !external_tools_available() {
        return;
    }
    let folder = scratch("vob-and-stills");
    let vob_path = folder.join("clip.vob");
    let png_overlay = folder.join("overlay.png");
    let bmp_bg = folder.join("bg.bmp");
    let ppm_bg = folder.join("bg.ppm");

    // 1. Real MPEG-2 Program Stream VOB with AC-3 audio
    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x1e3cc8:s=352x288:r=25:d=0.24",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=0.24",
            "-c:v",
            "mpeg2video",
            "-q:v",
            "3",
            "-c:a",
            "ac3",
            "-b:a",
            "192k",
            "-f",
            "vob",
            vob_path.to_str().unwrap(),
        ])
        .status()
        .expect("ffmpeg generates VOB");
    assert!(status.success(), "ffmpeg failed generating VOB");

    // 2. Real compressed RGBA PNG with transparent outer area and opaque yellow center square
    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x00000000:s=64x64:d=0.1,format=rgba,drawbox=x=20:y=20:w=24:h=24:color=0xffff00ff:t=fill:replace=1",
            "-frames:v",
            "1",
            png_overlay.to_str().unwrap(),
        ])
        .status()
        .expect("ffmpeg generates RGBA PNG");
    assert!(status.success(), "ffmpeg failed generating PNG");

    // 3. Real 24-bit BMP and P6 PPM still images
    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x2850c8:s=64x64:d=0.1",
            "-frames:v",
            "1",
            bmp_bg.to_str().unwrap(),
        ])
        .status()
        .expect("ffmpeg generates BMP");
    assert!(status.success());

    let mut ppm_bytes = b"P6\n64 64\n255\n".to_vec();
    for _ in 0..64 * 64 {
        ppm_bytes.extend_from_slice(&[30, 60, 200]);
    }
    fs::write(&ppm_bg, ppm_bytes).unwrap();

    // Composite transparent PNG over VOB/MPEG-2 video!
    let vob_out = folder.join("vob_with_png.mp4");
    let report = run_cli(
        "--composite",
        &json!({
            "output": vob_out.to_string_lossy(),
            "width": 64,
            "height": 64,
            "fps": 25,
            "background": vob_path.to_string_lossy(),
            "layers": [{
                "id": "badge",
                "source": png_overlay.to_string_lossy(),
            }],
        }),
    );
    let frames = report["frames"].as_u64().unwrap();
    assert!(frames >= 4, "VOB frame count must be preserved (got {frames})");
    assert_eq!(report["audio"].as_array().unwrap().len(), 1);
    let out_bytes = fs::read(&vob_out).unwrap();
    media_pipeline::metadata::verify_clean_metadata(&out_bytes).expect("clean metadata");
    ffmpeg_decode_clean(&vob_out);
    let (pics, _) = decode(&vob_out);
    // Corner is transparent in PNG -> blue VOB shows through; center is yellow PNG overlay!
    assert!(pics[0].at(4, 4)[2] > 150 && pics[0].at(4, 4)[0] < 80);
    assert!(pics[0].at(32, 32)[0] > 190 && pics[0].at(32, 32)[1] > 190 && pics[0].at(32, 32)[2] < 80);

    // Chroma-key video over still BMP background, and still PNG over still PPM background
    let subject = folder.join("subject.mp4");
    write_clip(&subject, 4, paint_subject, &[]);
    let bmp_out = folder.join("key_over_bmp.mp4");
    let bmp_rep = run_cli(
        "--chroma-key",
        &json!({
            "source": subject.to_string_lossy(),
            "background": bmp_bg.to_string_lossy(),
            "output": bmp_out.to_string_lossy(),
            "width": 64,
            "height": 64,
            "fps": 10,
            "key.color": "green",
            "key.similarity": 0.5,
            "key.smoothness": 0.1,
        }),
    );
    assert_eq!(bmp_rep["frames"], 4, "video layer frame count survives still BMP background");
    ffmpeg_decode_clean(&bmp_out);
    let (bmp_pics, _) = decode(&bmp_out);
    assert!(bmp_pics[0].at(2, 2)[2] > 150 && bmp_pics[0].at(2, 2)[1] < 110);
    assert!(bmp_pics[0].at(32, 32)[0] > 150 && bmp_pics[0].at(32, 32)[2] < 100);

    let stills_out = folder.join("png_over_ppm.mp4");
    let stills_rep = run_cli(
        "--composite",
        &json!({
            "output": stills_out.to_string_lossy(),
            "width": 64,
            "height": 64,
            "fps": 10,
            "background": ppm_bg.to_string_lossy(),
            "layers": [{"id": "overlay", "source": png_overlay.to_string_lossy()}],
        }),
    );
    assert_eq!(stills_rep["frames"], 1);
    ffmpeg_decode_clean(&stills_out);
}

#[test]
fn output_containers_write_genuine_mp4_mkv_mov_and_reject_unsupported_extensions() {
    let sources = sources("containers");
    let folder = Path::new(&sources.folder);
    let spoken = folder.join("spoken.mp4");
    write_clip(&spoken, 6, paint_subject, &[("eng", 440)]);

    let mp4_out = folder.join("out.mp4");
    let mov_out = folder.join("out.mov");
    let mkv_out = folder.join("out.mkv");

    for out in [&mp4_out, &mov_out, &mkv_out] {
        let report = run_cli(
            "--composite",
            &json!({
                "output": out.to_string_lossy(),
                "width": SIDE,
                "height": SIDE,
                "fps": 10,
                "background": sources.background,
                "layers": [{
                    "id": "subject",
                    "source": spoken.to_string_lossy(),
                    "key": green_key(0.5, 0.1),
                }],
            }),
        );
        assert_eq!(report["frames"], 6);
        assert_eq!(report["audio"].as_array().unwrap().len(), 1);
    }

    let mp4_bytes = fs::read(&mp4_out).unwrap();
    let mov_bytes = fs::read(&mov_out).unwrap();
    let mkv_bytes = fs::read(&mkv_out).unwrap();

    // Anti-spoofing byte header checks: genuinely distinct container formats!
    assert_eq!(&mp4_bytes[4..12], b"ftypisom", "MP4 must carry ISO MP4 ftyp");
    assert_eq!(&mov_bytes[4..12], b"ftypqt  ", "MOV must carry QuickTime qt ftyp, never MP4 isom");
    assert_eq!(&mkv_bytes[0..4], &[0x1A, 0x45, 0xDF, 0xA3], "MKV must carry EBML header, never MP4");
    assert!(mkv_bytes[..64].windows(8).any(|w| w == b"matroska"));

    for bytes in [&mp4_bytes, &mov_bytes, &mkv_bytes] {
        media_pipeline::metadata::verify_clean_metadata(bytes).expect("clean playback-only metadata");
    }

    if external_tools_available() {
        for (path, expected_format_substr, expected_brand) in [
            (&mp4_out, "mp4", Some("isom")),
            (&mov_out, "mov", Some("qt  ")),
            (&mkv_out, "matroska", None),
        ] {
            ffmpeg_decode_clean(path);
            let probe = ffprobe_json(path);
            let format_name = probe["format"]["format_name"].as_str().unwrap();
            assert!(
                format_name.contains(expected_format_substr),
                "{}: unexpected format_name {format_name}",
                path.display()
            );
            if let Some(brand) = expected_brand {
                assert_eq!(
                    probe["format"]["tags"]["major_brand"].as_str(),
                    Some(brand),
                    "{}: unexpected major_brand",
                    path.display()
                );
            }
            let streams = probe["streams"].as_array().unwrap();
            assert!(streams.iter().any(|s| s["codec_name"] == "h264"));
            assert!(streams.iter().any(|s| s["codec_name"] == "aac"));
        }
    }

    // Unsupported extensions and missing extensions must fail cleanly without creating any file!
    for bad_name in ["out.avi", "out.webm", "out.flv", "out.txt", "no_extension"] {
        let bad_path = folder.join(bad_name);
        let err = run_cli_expect_err(
            "--composite",
            &json!({
                "output": bad_path.to_string_lossy(),
                "width": SIDE,
                "height": SIDE,
                "fps": 10,
                "layers": [{"id": "subject", "source": sources.subject}],
            }),
        );
        assert!(
            err.to_lowercase().contains("unsupported") || err.to_lowercase().contains("extension"),
            "clear extension error for {bad_name}: {err}"
        );
        assert!(!bad_path.exists(), "must not create unsupported file {bad_name}");
    }
    assert_no_temp_leftovers(folder);
}

#[test]
fn unknown_fields_and_failed_renders_are_rejected_atomically_without_partial_files() {
    let sources = sources("strict-atomic");
    let folder = Path::new(&sources.folder);

    // 1. Unknown top-level and nested JSON fields rejected across all compositor operations
    let unknown_cases = [
        (
            "--composite",
            json!({
                "output": folder.join("bad1.mp4").to_string_lossy(),
                "width": SIDE, "height": SIDE, "fps": 10,
                "layers": [{"id": "s", "source": sources.subject}],
                "bogus_top_field": true,
            }),
            folder.join("bad1.mp4"),
        ),
        (
            "--composite",
            json!({
                "output": folder.join("bad2.mp4").to_string_lossy(),
                "width": SIDE, "height": SIDE, "fps": 10,
                "layers": [{"id": "s", "source": sources.subject, "unknown_layer_key": 1}],
            }),
            folder.join("bad2.mp4"),
        ),
        (
            "--composite",
            json!({
                "output": folder.join("bad3.mp4").to_string_lossy(),
                "width": SIDE, "height": SIDE, "fps": 10,
                "layers": [{
                    "id": "s",
                    "source": sources.subject,
                    "key": {"type": "chroma", "color": "green", "unknown_key_opt": 0.5},
                }],
            }),
            folder.join("bad3.mp4"),
        ),
        (
            "--chroma-key",
            json!({
                "source": sources.subject,
                "output": folder.join("bad4.mp4").to_string_lossy(),
                "chroma_threshold": 0.5,
            }),
            folder.join("bad4.mp4"),
        ),
        (
            "--transition",
            json!({
                "first": sources.first,
                "second": sources.second,
                "output": folder.join("bad5.mp4").to_string_lossy(),
                "unknown_transition_field": 123,
            }),
            folder.join("bad5.mp4"),
        ),
        (
            "--compositor-describe",
            json!({"unexpected": 1}),
            folder.join("never.mp4"),
        ),
        (
            "--compositor-widgets",
            json!({
                "output": folder.join("bad6.mp4").to_string_lossy(),
                "layers": [{"id": "s", "source": sources.subject}],
                "commands": [{"command": "select_key_mode", "arguments": {"mode": "chroma", "extra": 1}}],
            }),
            folder.join("bad6.mp4"),
        ),
    ];
    for (flag, req, out_path) in unknown_cases {
        let err = run_cli_expect_err(flag, &req);
        assert!(
            err.to_lowercase().contains("unknown"),
            "{flag} must name unknown field: {err}"
        );
        assert!(!out_path.exists(), "must not leave file {}", out_path.display());
    }

    // 2. Atomic safety: corrupt input or mid-pipeline failure must never publish or overwrite target
    let existing = folder.join("protected.mp4");
    let sentinel = b"EXISTING-VALID-SENTINEL".to_vec();
    fs::write(&existing, &sentinel).unwrap();
    let corrupt_src = folder.join("corrupt.mp4");
    fs::write(&corrupt_src, b"not a valid media file").unwrap();

    let err = run_cli_expect_err(
        "--composite",
        &json!({
            "output": existing.to_string_lossy(),
            "width": SIDE,
            "height": SIDE,
            "fps": 10,
            "layers": [
                {"id": "ok", "source": sources.subject},
                {"id": "bad", "source": corrupt_src.to_string_lossy()},
            ],
        }),
    );
    assert!(!err.is_empty());
    assert_eq!(
        fs::read(&existing).unwrap(),
        sentinel,
        "failed render must never corrupt or replace existing target"
    );

    // 3. Verify --serve JSON-RPC also rejects unknown fields and unsupported containers cleanly
    let server = Server::start("strict-rpc");
    for (tool, args) in [
        (
            "compositor.render",
            json!({"input": {
                "output": folder.join("rpc_bad.avi").to_string_lossy(),
                "width": SIDE, "height": SIDE, "fps": 10,
                "layers": [{"id": "s", "source": sources.subject}],
            }}),
        ),
        (
            "chroma_key.apply",
            json!({"input": {
                "source": sources.subject,
                "output": folder.join("rpc_bad2.mp4").to_string_lossy(),
                "unknown_rpc_key": 42,
            }}),
        ),
    ] {
        let reply = server.post(&json!({
            "jsonrpc": "2.0", "id": 9, "method": "tools/call",
            "params": {"name": tool, "arguments": args},
        }));
        assert_eq!(
            reply["result"]["isError"],
            json!(true),
            "{tool} must return isError:true: {reply}"
        );
    }
    assert!(!folder.join("rpc_bad.avi").exists());
    assert!(!folder.join("rpc_bad2.mp4").exists());
    assert_no_temp_leftovers(folder);
}
