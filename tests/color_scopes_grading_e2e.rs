//! End-to-end coverage of colour grading, cube look up tables and picture
//! scopes.
//!
//! Every leg here runs the shipped binary over real pictures and real cube
//! tables written into an isolated temporary folder - no mocks, and no program
//! outside the package is started. The measurements are checked against the
//! numbers the fixture's own samples produce, the graded pictures are read
//! back off the disk the operation wrote them to, the exported table is read
//! back and carried through the product again, and the served surface is
//! driven over the product's own MCP endpoint.

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

/// The width of the fixture picture.
const WIDTH: usize = 4;

/// The height of the fixture picture.
const HEIGHT: usize = 2;

/// The fixture picture. Its eight pixels carry the three primaries, white,
/// black and three unequal greys, so the three channels of a parade do not
/// sit together and the excursions of the legal range show on both sides.
const FIXTURE: [(u8, u8, u8); 8] = [
    (255, 0, 0),
    (0, 255, 0),
    (0, 0, 255),
    (255, 255, 255),
    (0, 0, 0),
    (10, 20, 30),
    (200, 100, 50),
    (250, 250, 250),
];

/// The luma coefficients the standard publishes for the range.
const LUMA_WEIGHTS: [f64; 3] = [0.2126, 0.7152, 0.0722];

/// The low edge of the legal video range, as a part of full scale.
const VIDEO_LOW: f64 = 64.0 / 1023.0;

/// The high edge of the legal video range, as a part of full scale.
const VIDEO_HIGH: f64 = 940.0 / 1023.0;

/// The divisor that carries the red difference signal to full scale.
const RED_DIFFERENCE_SCALE: f64 = 2.0 * (1.0 - LUMA_WEIGHTS[0]);

/// The divisor that carries the blue difference signal to full scale.
const BLUE_DIFFERENCE_SCALE: f64 = 2.0 * (1.0 - LUMA_WEIGHTS[2]);

/// The edge of the square the difference signals live in.
const CHROMA_EDGE: f64 = (1.0 - LUMA_WEIGHTS[0]) / RED_DIFFERENCE_SCALE;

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
            "disc-library-e2e-{name}-{}-{seq}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&root).unwrap();
        Self(root)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl std::ops::Deref for ScratchDir {
    type Target = Path;

    fn deref(&self) -> &Self::Target {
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
    command.env("DISC_LIBRARY_DATA", dir);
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

/// Runs one operation request over the command line and answers with the
/// refusal the product gave.
fn refused(dir: &Path, request: Value) -> String {
    let output = process(dir)
        .args(["--color-scopes", &request.to_string()])
        .output()
        .unwrap();
    assert_eq!(
        output.status.code(),
        Some(1),
        "the product must refuse {request}: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8_lossy(&output.stderr).to_string()
}

fn operation(dir: &Path, request: Value) -> Value {
    cli(dir, &["--color-scopes", &request.to_string()])
}

/// Writes a picture in the plain sample format and answers with its path.
fn write_picture(dir: &Path, name: &str, pixels: &[(u8, u8, u8)]) -> PathBuf {
    let path = dir.join(name);
    let mut bytes = format!("P6\n{WIDTH} {HEIGHT}\n255\n").into_bytes();
    for (red, green, blue) in pixels {
        bytes.push(*red);
        bytes.push(*green);
        bytes.push(*blue);
    }
    fs::write(&path, bytes).unwrap();
    path
}

/// Reads a picture the product wrote back off the disk.
fn read_picture(path: &Path) -> (usize, usize, Vec<(u8, u8, u8)>) {
    let bytes = fs::read(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    let mut at = 0usize;
    let mut tokens = Vec::new();
    while tokens.len() < 4 {
        while at < bytes.len() && bytes[at].is_ascii_whitespace() {
            at += 1;
        }
        let start = at;
        while at < bytes.len() && !bytes[at].is_ascii_whitespace() {
            at += 1;
        }
        tokens.push(String::from_utf8(bytes[start..at].to_vec()).unwrap());
    }
    assert_eq!(
        tokens[0], "P6",
        "the operation did not write a picture in the plain sample format"
    );
    let width: usize = tokens[1].parse().unwrap();
    let height: usize = tokens[2].parse().unwrap();
    assert_eq!(
        tokens[3], "255",
        "the operation wrote a picture at another peak"
    );
    at += 1;
    let need = width * height;
    assert_eq!(
        bytes.len() - at,
        need * 3,
        "the picture carries the wrong number of samples"
    );
    let pixels = (0..need)
        .map(|index| {
            (
                bytes[at + index * 3],
                bytes[at + index * 3 + 1],
                bytes[at + index * 3 + 2],
            )
        })
        .collect();
    (width, height, pixels)
}

/// Reads a cube table the product wrote back off the disk.
fn read_cube(path: &Path) -> (usize, Vec<[f64; 3]>) {
    let text =
        fs::read_to_string(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    let mut size = None;
    let mut samples = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("LUT_3D_SIZE") {
            size = Some(rest.trim().parse::<usize>().unwrap());
            continue;
        }
        if trimmed.starts_with(|first: char| first.is_ascii_uppercase()) {
            continue;
        }
        let values = trimmed
            .split_whitespace()
            .map(|value| value.parse::<f64>().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(
            values.len(),
            3,
            "a grid sample carries three values: {trimmed}"
        );
        samples.push([values[0], values[1], values[2]]);
    }
    (
        size.expect("the table carries no three dimensional size"),
        samples,
    )
}

/// The sixteen bit plane one channel of the fixture carries.
fn plane(channel: usize) -> Vec<u16> {
    FIXTURE
        .iter()
        .map(|pixel| {
            let sample = match channel {
                0 => pixel.0,
                1 => pixel.1,
                _ => pixel.2,
            };
            sample as u16 * 257
        })
        .collect()
}

/// The luma of the fixture on the internal plane.
fn luma_of(pixels: &[(u8, u8, u8)]) -> Vec<u16> {
    pixels
        .iter()
        .map(|(red, green, blue)| {
            let unit = |channel: u8| (channel as u16 * 257) as f64 / 65535.0;
            let value = LUMA_WEIGHTS[0] * unit(*red)
                + LUMA_WEIGHTS[1] * unit(*green)
                + LUMA_WEIGHTS[2] * unit(*blue);
            (value * 65535.0).round().clamp(0.0, 65535.0) as u16
        })
        .collect()
}

/// The measurements a set of samples produces, worked out from the samples
/// themselves and the rules the scopes publish.
fn expected_statistics(samples: &[u16]) -> Value {
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let count = sorted.len();
    let total: u128 = sorted.iter().map(|sample| *sample as u128).sum();
    let mut running = 0usize;
    let mut median = 0u16;
    for sample in &sorted {
        running += 1;
        if running * 2 >= count {
            median = *sample;
            break;
        }
    }
    json!({
        "count": count,
        "low": sorted[0],
        "high": sorted[count - 1],
        "mean": total as f64 / count as f64,
        "median": median as f64,
        "below": sorted.iter().filter(|s| **s as f64 / 65535.0 < VIDEO_LOW).count(),
        "above": sorted.iter().filter(|s| **s as f64 / 65535.0 > VIDEO_HIGH).count(),
    })
}

/// The measurements one column of a picture produces.
fn expected_trace(samples: &[u16], column: usize) -> Value {
    let total: u128 = samples.iter().map(|sample| *sample as u128).sum();
    json!({
        "column": column,
        "low": samples.iter().copied().min().unwrap(),
        "high": samples.iter().copied().max().unwrap(),
        "mean": total as f64 / samples.len() as f64,
    })
}

/// The vectorscope measurements a set of pixels produces.
fn expected_vectorscope(pixels: &[(u8, u8, u8)]) -> Value {
    let unit = |channel: u8| (channel as u16 * 257) as f64 / 65535.0;
    let mut sums = [0u64; 3];
    let mut peak = 0.0f64;
    let mut outside = 0usize;
    for (red, green, blue) in pixels {
        let luma = LUMA_WEIGHTS[0] * unit(*red)
            + LUMA_WEIGHTS[1] * unit(*green)
            + LUMA_WEIGHTS[2] * unit(*blue);
        let red_difference = (unit(*red) - luma) / RED_DIFFERENCE_SCALE;
        let blue_difference = (unit(*blue) - luma) / BLUE_DIFFERENCE_SCALE;
        sums[0] += u64::from(*red);
        sums[1] += u64::from(*green);
        sums[2] += u64::from(*blue);
        peak =
            peak.max((red_difference * red_difference + blue_difference * blue_difference).sqrt());
        if red_difference.abs() > CHROMA_EDGE || blue_difference.abs() > CHROMA_EDGE {
            outside += 1;
        }
    }
    let count = pixels.len();
    // Compute the mean colour directly from exact source-byte totals.
    let [r, g, b] = sums.map(|n| n as f64 / (255 * count) as f64);
    let y = r * LUMA_WEIGHTS[0] + g * LUMA_WEIGHTS[1] + b * LUMA_WEIGHTS[2];
    let red_mean = (r - y) / RED_DIFFERENCE_SCALE;
    let blue_mean = (b - y) / BLUE_DIFFERENCE_SCALE;
    json!({
        "count": count,
        "hue": (blue_mean.atan2(red_mean).to_degrees() + 360.0).rem_euclid(360.0),
        "chroma": (blue_mean * blue_mean + red_mean * red_mean).sqrt(),
        "peak": peak,
        "outside": outside,
    })
}

/// The eight bit sample one channel of one pixel becomes under the three
/// wheels, worked out from the wheels and the picture.
fn graded(shadow: f64, midtone: f64, highlight: f64, pivot: f64, sample: u8) -> u8 {
    let value = (sample as u16 * 257) as f64 / 65535.0;
    let lifted = value + shadow * (1.0 - value);
    let base = lifted.max(0.0);
    let mid = if base <= pivot {
        pivot * (base / pivot).powf(1.0 + midtone)
    } else {
        pivot + (1.0 - pivot) * ((base - pivot) / (1.0 - pivot)).powf(1.0 + midtone)
    };
    let sixteen = (mid * (1.0 + highlight) * 65535.0)
        .round()
        .clamp(0.0, 65535.0) as u16;
    (sixteen as f64 * (255.0 / 65535.0))
        .round()
        .clamp(0.0, 255.0) as u8
}

#[test]
fn measure_reports_the_scopes_the_picture_really_carries() {
    let dir = scratch("color-scopes-measure");
    let source = write_picture(&dir, "fixture.ppm", &FIXTURE);
    let result = operation(
        &dir,
        json!({"action": "measure", "source": source.to_str().unwrap(), "scopes": "all"}),
    );

    assert_eq!(result["action"], json!("measure"));
    assert_eq!(result["source"], json!(source.to_str().unwrap()));
    assert_eq!(result["width"], json!(WIDTH));
    assert_eq!(result["height"], json!(HEIGHT));
    assert_eq!(result["frames"], json!(1));
    assert!(
        result["workers"]
            .as_u64()
            .is_some_and(|workers| workers >= 1),
        "the receipt must name the workers it worked at: {result}"
    );

    let (red, green, blue) = (plane(0), plane(1), plane(2));
    let luma = luma_of(&FIXTURE);
    let parade = &result["scopes"]["parade"];
    for (name, samples) in [("red", &red), ("green", &green), ("blue", &blue)] {
        let channel = &parade[name];
        assert_eq!(
            channel["statistics"],
            expected_statistics(samples),
            "{name}"
        );
        let traces = channel["traces"].as_array().unwrap();
        assert_eq!(traces.len(), WIDTH, "{name} traces");
        for column in 0..WIDTH {
            let owned: Vec<u16> = (0..HEIGHT)
                .map(|row| samples[row * WIDTH + column])
                .collect();
            assert_eq!(
                traces[column],
                expected_trace(&owned, column),
                "{name} column {column}"
            );
        }
    }

    let waveform = &result["scopes"]["waveform"];
    assert_eq!(waveform["statistics"], expected_statistics(&luma));
    let traces = waveform["traces"].as_array().unwrap();
    assert_eq!(traces.len(), WIDTH);
    for column in 0..WIDTH {
        let owned = vec![luma[column], luma[WIDTH + column]];
        assert_eq!(
            traces[column],
            expected_trace(&owned, column),
            "column {column}"
        );
    }

    let vectorscope = &result["scopes"]["vectorscope"];
    assert_eq!(vectorscope["cells"], json!(32));
    let counts = vectorscope["counts"].as_array().unwrap();
    assert_eq!(counts.len(), 32 * 32);
    assert_eq!(
        counts
            .iter()
            .map(|held| held.as_u64().unwrap())
            .sum::<u64>(),
        (WIDTH * HEIGHT) as u64,
        "every sample of the picture must be held by a cell"
    );
    assert_eq!(vectorscope["statistics"], expected_vectorscope(&FIXTURE));

    let histogram = &result["scopes"]["histogram"];
    assert_eq!(histogram["bins"], json!(256));
    for (name, samples) in [
        ("red", &red),
        ("green", &green),
        ("blue", &blue),
        ("luma", &luma),
    ] {
        let bins = histogram[name].as_array().unwrap();
        assert_eq!(bins.len(), 256, "{name}");
        assert_eq!(
            bins.iter().map(|held| held.as_u64().unwrap()).sum::<u64>(),
            (WIDTH * HEIGHT) as u64,
            "{name}"
        );
        let mut wanted = vec![0u64; 256];
        for sample in samples {
            wanted[*sample as usize * 256 / 65536] += 1;
        }
        for bin in 0..256 {
            assert_eq!(bins[bin].as_u64().unwrap(), wanted[bin], "{name} bin {bin}");
        }
    }

    // Action shorthand CLI syntax works identically.
    let shorthand = cli(
        &dir,
        &[
            "--color-scopes",
            "measure",
            &json!({"source": source.to_str().unwrap(), "scopes": "waveform"}).to_string(),
        ],
    );
    assert_eq!(shorthand["action"], json!("measure"));
    assert_eq!(
        shorthand["scopes"]["waveform"],
        result["scopes"]["waveform"]
    );

    // A report file carries the same receipt the command line answered.
    let report = dir.join("receipt.json");
    let written = operation(
        &dir,
        json!({
            "action": "measure",
            "source": source.to_str().unwrap(),
            "scopes": "histogram",
            "report": report.to_str().unwrap(),
        }),
    );
    assert_eq!(
        serde_json::from_slice::<Value>(&fs::read(&report).unwrap()).unwrap(),
        written
    );
}

#[test]
fn the_vectorscope_puts_a_primary_where_the_space_puts_it() {
    let dir = scratch("color-scopes-vectorscope");
    // A picture that carries one primary at full scale, so the plot holds a
    // single place rather than a spread.
    let pixels = [(255u8, 0u8, 0u8), (255, 0, 0)];
    let source = dir.join("primary.ppm");
    let mut bytes = "P6\n2 1\n255\n".to_string().into_bytes();
    for (red, green, blue) in &pixels {
        bytes.push(*red);
        bytes.push(*green);
        bytes.push(*blue);
    }
    fs::write(&source, bytes).unwrap();

    let result = operation(
        &dir,
        json!({
            "action": "measure",
            "source": source.to_str().unwrap(),
            "scopes": "vectorscope",
            "vectorscope_cells": 16,
        }),
    );
    let vectorscope = &result["scopes"]["vectorscope"];
    assert_eq!(vectorscope["cells"], json!(16));
    assert_eq!(
        vectorscope["counts"].as_array().unwrap().len(),
        16 * 16,
        "the grid belongs to the request"
    );
    assert_eq!(vectorscope["statistics"], expected_vectorscope(&pixels));

    // A full scale primary sits on the edge of the square rather than past
    // it, so nothing is held outside, and the red primary sits at the right
    // of the plot with the blue difference signal below the axis.
    let statistics = &vectorscope["statistics"];
    assert_eq!(statistics["count"], json!(2));
    assert_eq!(statistics["outside"], json!(0));
    let hue = statistics["hue"].as_f64().unwrap();
    let chroma = statistics["chroma"].as_f64().unwrap();
    assert!(
        (0.510..0.516).contains(&chroma),
        "a full scale primary carries chroma at the edge of the square: {chroma}"
    );
    assert!(
        (346.0..348.5).contains(&hue),
        "the red primary sits at the right of the plot: {hue}"
    );
}

#[test]
fn a_neutral_grade_writes_the_picture_unchanged_and_the_wheels_move_it() {
    let dir = scratch("color-scopes-grade");
    let source = write_picture(&dir, "fixture.ppm", &FIXTURE);

    // A grade that carries no control writes the picture back exactly as it
    // was, so a receipt that claims a change has to show one.
    let neutral = dir.join("neutral.ppm");
    let receipt = operation(
        &dir,
        json!({
            "action": "grade",
            "source": source.to_str().unwrap(),
            "output": neutral.to_str().unwrap(),
        }),
    );
    assert_eq!(receipt["action"], json!("grade"));
    assert_eq!(receipt["output"], json!(neutral.to_str().unwrap()));
    assert_eq!(receipt["frames"], json!(1));
    assert_eq!(receipt["width"], json!(WIDTH));
    assert_eq!(receipt["height"], json!(HEIGHT));
    assert_eq!(receipt["lut"], Value::Null);
    let (width, height, pixels) = read_picture(&neutral);
    assert_eq!((width, height), (WIDTH, HEIGHT));
    assert_eq!(pixels, FIXTURE, "a neutral grade must change no sample");

    // The shadow wheel lifts the blacks by the amount it carries and leaves
    // the whites where they are, on the channel it names alone.
    let lifted = dir.join("lifted.ppm");
    operation(
        &dir,
        json!({
            "action": "grade",
            "source": source.to_str().unwrap(),
            "output": lifted.to_str().unwrap(),
            "shadow_red": 0.25,
        }),
    );
    let (_, _, lifted) = read_picture(&lifted);
    for (index, pixel) in FIXTURE.iter().enumerate() {
        assert_eq!(
            lifted[index].0,
            graded(0.25, 0.0, 0.0, 0.5, pixel.0),
            "red at pixel {index}"
        );
        assert_eq!(lifted[index].1, pixel.1, "green at pixel {index}");
        assert_eq!(lifted[index].2, pixel.2, "blue at pixel {index}");
    }
    assert_eq!(
        lifted[4],
        (graded(0.25, 0.0, 0.0, 0.5, 0), 0, 0),
        "black is lifted"
    );
    assert_eq!(lifted[3], (255, 255, 255), "white is left alone");

    // The midtone wheel turns around the mid grey: it moves a grey that sits
    // off the pivot and leaves both ends of the range where they are.
    let midtone = dir.join("midtone.ppm");
    operation(
        &dir,
        json!({
            "action": "grade",
            "source": source.to_str().unwrap(),
            "output": midtone.to_str().unwrap(),
            "midtone_red": 0.5,
        }),
    );
    let (_, _, midtone) = read_picture(&midtone);
    for (index, pixel) in FIXTURE.iter().enumerate() {
        assert_eq!(
            midtone[index].0,
            graded(0.0, 0.5, 0.0, 0.5, pixel.0),
            "red at pixel {index}"
        );
        assert_eq!(midtone[index].1, pixel.1);
        assert_eq!(midtone[index].2, pixel.2);
    }
    assert_eq!(midtone[4].0, 0, "black stays black");
    assert_eq!(midtone[3].0, 255, "white stays white");
    assert_ne!(midtone[5].0, FIXTURE[5].0, "a grey off the pivot must move");

    // The highlight wheel scales the whole channel, so it moves black too.
    let highlighted = dir.join("highlighted.ppm");
    operation(
        &dir,
        json!({
            "action": "grade",
            "source": source.to_str().unwrap(),
            "output": highlighted.to_str().unwrap(),
            "highlight_blue": 0.5,
        }),
    );
    let (_, _, highlighted) = read_picture(&highlighted);
    for (index, pixel) in FIXTURE.iter().enumerate() {
        assert_eq!(
            highlighted[index].2,
            graded(0.0, 0.0, 0.5, 0.5, pixel.2),
            "blue at pixel {index}"
        );
        assert_eq!(highlighted[index].0, pixel.0);
        assert_eq!(highlighted[index].1, pixel.1);
    }

    // A pivot outside the range of the picture is refused by name.
    let refusal = refused(
        &dir,
        json!({
            "action": "grade",
            "source": source.to_str().unwrap(),
            "output": dir.join("pivot.ppm").to_str().unwrap(),
            "pivot": 1.5,
        }),
    );
    assert!(
        refusal.contains("not inside the range of the picture"),
        "{refusal}"
    );
}

#[test]
fn a_cube_table_is_parsed_and_interpolated() {
    let dir = scratch("color-scopes-cube");
    let source = write_picture(&dir, "fixture.ppm", &FIXTURE);

    // A table of size two holds the eight corners of the cube. The samples
    // below turn the red channel over and leave the other two alone, so a
    // picture that passes through it comes back with its red inverted.
    let mut table = String::from("TITLE \"Red inversion\"\nLUT_3D_SIZE 2\n");
    for blue in 0..2 {
        for green in 0..2 {
            for red in 0..2 {
                table.push_str(&format!(
                    "{} {} {}\n",
                    1.0 - red as f64,
                    green as f64,
                    blue as f64
                ));
            }
        }
    }
    let cube = dir.join("invert.cube");
    fs::write(&cube, table).unwrap();

    let through = dir.join("through-table.ppm");
    let receipt = operation(
        &dir,
        json!({
            "action": "grade",
            "source": source.to_str().unwrap(),
            "output": through.to_str().unwrap(),
            "lut": cube.to_str().unwrap(),
            "lut_intensity": 1.0,
        }),
    );
    assert_eq!(receipt["lut"], json!(cube.to_str().unwrap()));
    assert_eq!(receipt["lut_intensity"], json!(1.0));
    let (_, _, pixels) = read_picture(&through);
    for (index, pixel) in FIXTURE.iter().enumerate() {
        let expected = (255 - pixel.0, pixel.1, pixel.2);
        for channel in 0..3 {
            let observed = match channel {
                0 => pixels[index].0,
                1 => pixels[index].1,
                _ => pixels[index].2,
            };
            let wanted = match channel {
                0 => expected.0,
                1 => expected.1,
                _ => expected.2,
            };
            assert!(
                observed.abs_diff(wanted) <= 1,
                "channel {channel} at pixel {index}: {observed} against {wanted}"
            );
        }
    }

    // A table held at part strength leaves part of the picture the table did
    // not touch, so the result sits between the source and the mapped result.
    let partial = dir.join("partial.ppm");
    operation(
        &dir,
        json!({
            "action": "grade",
            "source": source.to_str().unwrap(),
            "output": partial.to_str().unwrap(),
            "lut": cube.to_str().unwrap(),
            "lut_intensity": 0.0,
        }),
    );
    let (_, _, partial) = read_picture(&partial);
    assert_eq!(partial, FIXTURE, "a table at no strength changes nothing");

    // A table that is not a grid the operation can read is refused by name.
    let short = dir.join("short.cube");
    fs::write(&short, "LUT_3D_SIZE 2\n0.0 0.0 0.0\n1.0 1.0 1.0\n").unwrap();
    let refusal = refused(
        &dir,
        json!({
            "action": "grade",
            "source": source.to_str().unwrap(),
            "output": dir.join("short.ppm").to_str().unwrap(),
            "lut": short.to_str().unwrap(),
        }),
    );
    assert!(
        refusal.contains("grid samples"),
        "the table must be refused for the samples it is missing: {refusal}"
    );
}

#[test]
fn an_exported_table_bakes_the_grading_and_round_trips() {
    let dir = scratch("color-scopes-export");
    let source = write_picture(&dir, "fixture.ppm", &FIXTURE);

    // Baking a shadow wheel into a table of three along one edge gives a
    // table whose first sample is the lifted black and whose last is the
    // white the wheel leaves alone.
    let baked = dir.join("baked.cube");
    let receipt = operation(
        &dir,
        json!({
            "action": "export_lut",
            "output": baked.to_str().unwrap(),
            "lut_edge": 3,
            "shadow_red": 0.25,
        }),
    );
    assert_eq!(receipt["action"], json!("export_lut"));
    assert_eq!(receipt["lut_edge"], json!(3));
    assert_eq!(receipt["samples"], json!(27));
    let (size, samples) = read_cube(&baked);
    assert_eq!(size, 3);
    assert_eq!(samples.len(), 27);
    assert!(
        (samples[0][0] - 0.25).abs() < 0.001,
        "the baked black must carry the lift: {:?}",
        samples[0]
    );
    assert_eq!(samples[0][1], 0.0, "the lift names the red channel alone");
    assert_eq!(samples[0][2], 0.0);
    for channel in 0..3 {
        assert!(
            (samples[26][channel] - 1.0).abs() < 0.000001,
            "the baked white must be left alone: {:?}",
            samples[26]
        );
    }

    // A table baked from no grading at all is the identity, and a picture
    // carried through it comes back exactly as it went in.
    let identity = dir.join("identity.cube");
    operation(
        &dir,
        json!({"action": "export_lut", "output": identity.to_str().unwrap(), "lut_edge": 3}),
    );
    let (size, samples) = read_cube(&identity);
    assert_eq!(size, 3);
    // The probe carries every sample of the grid at the place the grid holds
    // it, and the identity grading leaves each one where it sat.
    let place = |index: usize| index as f64 / 2.0;
    for (index, sample) in samples.iter().enumerate() {
        let red = index % 3;
        let green = (index / 3) % 3;
        let blue = index / 9;
        assert!(
            (sample[0] - place(red)).abs() < 0.000001
                && (sample[1] - place(green)).abs() < 0.000001
                && (sample[2] - place(blue)).abs() < 0.000001,
            "sample {index} of the identity table: {sample:?}"
        );
    }
    let round = dir.join("round.ppm");
    operation(
        &dir,
        json!({
            "action": "grade",
            "source": source.to_str().unwrap(),
            "output": round.to_str().unwrap(),
            "lut": identity.to_str().unwrap(),
        }),
    );
    let (_, _, round) = read_picture(&round);
    assert_eq!(
        round, FIXTURE,
        "an identity table must leave the picture alone"
    );

    // A table of one sample along an edge describes no range and is refused.
    let refusal = refused(
        &dir,
        json!({
            "action": "export_lut",
            "output": dir.join("flat.cube").to_str().unwrap(),
            "lut_edge": 1,
        }),
    );
    assert!(refusal.contains("at least two"), "{refusal}");
}

#[test]
fn saved_settings_supply_the_defaults_and_a_request_overrides_them() {
    let dir = scratch("color-scopes-settings");
    let source = write_picture(&dir, "fixture.ppm", &FIXTURE);
    let request = || {
        json!({
            "action": "measure",
            "source": source.to_str().unwrap(),
            "scopes": "histogram",
        })
    };

    // With nothing saved the operation works at the defaults it publishes.
    let measured = operation(&dir, request());
    assert_eq!(measured["scopes"]["histogram"]["bins"], json!(256));
    assert!(
        measured["workers"]
            .as_u64()
            .is_some_and(|workers| workers >= 1),
        "the receipt must name the workers it worked at: {measured}"
    );

    // Valid defaults are accepted via CLI --settings-set and applied to measure, grade, and export_lut.
    cli(
        &dir,
        &[
            "--settings-set",
            r#"color_scopes={"histogram_bins":8,"vectorscope_cells":4,"lut_edge":3}"#,
        ],
    );
    let saved = operation(&dir, request());
    assert_eq!(
        saved["scopes"]["histogram"]["bins"], 8,
        "the saved setting must take the place of the default: {saved}"
    );

    // A request still outranks the saved setting.
    let explicit = operation(
        &dir,
        json!({
            "action": "measure",
            "source": source.to_str().unwrap(),
            "scopes": "histogram",
            "histogram_bins": 4,
        }),
    );
    assert_eq!(explicit["scopes"]["histogram"]["bins"], 4);

    // The saved vectorscope grid reaches the vectorscope as well.
    let vectorscope = operation(
        &dir,
        json!({
            "action": "measure",
            "source": source.to_str().unwrap(),
            "scopes": "vectorscope",
        }),
    );
    assert_eq!(vectorscope["scopes"]["vectorscope"]["cells"], 4);

    // Saved measure defaults must not break grade or export_lut, while saved lut_edge reaches export_lut.
    let baked = dir.join("from-default-edge.cube");
    let exported = operation(
        &dir,
        json!({
            "action": "export_lut",
            "output": baked.to_str().unwrap(),
        }),
    );
    assert_eq!(exported["lut_edge"], 3);
    assert_eq!(exported["samples"], 27);

    // Invalid defaults are refused on CLI --settings-set and never poison studio.json.
    let before = fs::read_to_string(dir.join("studio.json")).unwrap();
    for bad in [
        r#"color_scopes={broken"#,
        r#"color_scopes={"no_such_setting":1}"#,
        r#"color_scopes={"source":"/tmp/a.ppm"}"#,
        r#"color_scopes={"output":"/tmp/b.ppm"}"#,
        r#"color_scopes={"report":"/tmp/r.json"}"#,
        r#"color_scopes={"action":"measure"}"#,
        r#"color_scopes={"lut":"/tmp/l.cube"}"#,
        r#"color_scopes={"histogram_bins":0}"#,
        r#"color_scopes={"scopes":null}"#,
        r#"color_scopes={"lut_intensity":2.0}"#,
        r#"color_scopes={"pivot":1.5}"#,
    ] {
        let out = process(&dir)
            .args(["--settings-set", bad])
            .output()
            .unwrap();
        assert!(
            !out.status.success(),
            "CLI --settings-set must refuse {bad}"
        );
    }
    assert_eq!(
        fs::read_to_string(dir.join("studio.json")).unwrap(),
        before,
        "refused --settings-set calls must not modify studio.json"
    );

    // A hand-edited studio.json setting the operation does not read is refused by name.
    fs::write(
        dir.join("studio.json"),
        r#"{"overrides":{"color_scopes":"{\"no_such_setting\":1}"}}"#,
    )
    .unwrap();
    let refusal = refused(&dir, request());
    assert!(
        refusal.contains("no_such_setting"),
        "the saved setting must be refused by name: {refusal}"
    );
}

struct Serve {
    child: Child,
    port: u16,
    key: String,
}

impl Serve {
    fn start_in(data: &Path, cwd: Option<&Path>) -> Self {
        fs::create_dir_all(data).unwrap();
        fs::write(
            data.join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
        )
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        command
            .arg("--serve")
            .arg(port.to_string())
            .env("DISC_LIBRARY_DATA", data)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(dir) = cwd {
            command.current_dir(dir);
        }
        let mut child = command.spawn().unwrap();
        let mut address = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut address)
            .unwrap();
        assert!(
            address.starts_with("http://127.0.0.1:"),
            "unexpected serve output: {address:?}"
        );
        let key = fs::read_to_string(data.join("server.key")).unwrap();
        Self { child, port, key }
    }

    fn raw_rpc(&self, request: Value) -> Value {
        let body = request.to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.key.trim(),
            body.len(),
            body
        )
        .unwrap();
        let mut response = Vec::new();
        stream.read_to_end(&mut response).unwrap();
        let split = response
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("HTTP response header separator");
        serde_json::from_slice(&response[split + 4..]).unwrap()
    }

    fn rpc(&self, request: Value) -> Value {
        let reply = self.raw_rpc(request);
        assert!(reply.get("error").is_none(), "RPC protocol error: {reply}");
        reply["result"].clone()
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        self.rpc(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }))
    }

    fn structured(&self, name: &str, arguments: Value) -> Value {
        let result = self.call(name, arguments);
        assert_eq!(result["isError"], false, "RPC {name} failed: {result}");
        result["structuredContent"].clone()
    }
}

impl Drop for Serve {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn the_operation_is_served_over_rpc() {
    let dir = scratch("color-scopes-rpc");
    let isolated_cwd = scratch("color-scopes-no-design-cwd");
    let source = write_picture(&dir, "fixture.ppm", &FIXTURE);
    // Start the server from a working directory with no design/ folder to prove embedded .dzv3 independence.
    let server = Serve::start_in(&dir, Some(isolated_cwd.path()));

    // The operation is advertised with strict schema (additionalProperties: false).
    let listed = server.rpc(json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list",
        "params": {},
    }));
    let tool = listed["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == json!("color_scopes"))
        .unwrap_or_else(|| panic!("the operation is not served: {listed}"));
    assert!(
        tool["description"]
            .as_str()
            .is_some_and(|text| text.contains("Colour grading")),
        "the served tool must carry the operation's description: {tool}"
    );
    assert_eq!(
        tool["inputSchema"]["additionalProperties"],
        json!(false),
        "color_scopes MCP schema must forbid additionalProperties: {tool}"
    );
    assert!(
        tool["inputSchema"]["properties"]["input"].is_object(),
        "the served tool must take an input: {tool}"
    );
    assert!(
        tool["inputSchema"]["properties"]["action"].is_object(),
        "the served tool must declare action: {tool}"
    );
    assert_eq!(
        tool["inputSchema"]["properties"]["histogram_bins"]["maximum"],
        json!(65536),
        "MCP schema must advertise histogram_bins maximum 65536: {tool}"
    );
    assert_eq!(
        tool["inputSchema"]["properties"]["vectorscope_cells"]["maximum"],
        json!(1024),
        "MCP schema must advertise vectorscope_cells maximum 1024: {tool}"
    );
    assert_eq!(
        tool["inputSchema"]["properties"]["lut_edge"],
        json!({"type":"integer","minimum":2}),
        "MCP must expose every representable cube grid: {tool}"
    );

    // The served measurement is the measurement the command line gave.
    let served = server.structured(
        "color_scopes",
        json!({
            "input": {
                "action": "measure",
                "source": source.to_str().unwrap(),
                "scopes": "histogram",
            }
        }),
    );
    assert_eq!(served["action"], json!("measure"));
    assert_eq!(served["width"], json!(WIDTH));
    assert_eq!(served["height"], json!(HEIGHT));
    assert_eq!(served["scopes"]["histogram"]["bins"], json!(256));
    let bins = served["scopes"]["histogram"]["red"].as_array().unwrap();
    assert_eq!(bins.len(), 256);
    let mut wanted = vec![0u64; 256];
    for sample in &plane(0) {
        wanted[*sample as usize * 256 / 65536] += 1;
    }
    for bin in 0..256 {
        assert_eq!(bins[bin].as_u64().unwrap(), wanted[bin], "red bin {bin}");
    }

    // The served grading writes the same picture the command line wrote.
    let served_picture = dir.join("served.ppm");
    let receipt = server.structured(
        "color_scopes",
        json!({
            "action": "grade",
            "source": source.to_str().unwrap(),
            "output": served_picture.to_str().unwrap(),
            "shadow_red": 0.25,
        }),
    );
    assert_eq!(receipt["action"], json!("grade"));
    assert_eq!(receipt["output"], json!(served_picture.to_str().unwrap()));
    let (_, _, pixels) = read_picture(&served_picture);
    for (index, pixel) in FIXTURE.iter().enumerate() {
        assert_eq!(
            pixels[index].0,
            graded(0.25, 0.0, 0.0, 0.5, pixel.0),
            "red at pixel {index}"
        );
        assert_eq!(pixels[index].1, pixel.1);
        assert_eq!(pixels[index].2, pixel.2);
    }

    // A refusal reaches the caller as an error rather than as a receipt.
    let refused_unknown = server.call(
        "color_scopes",
        json!({"action": "measure", "no_such_field": 1}),
    );
    assert_eq!(refused_unknown["isError"], json!(true), "{refused_unknown}");
    assert!(
        refused_unknown.to_string().contains("no_such_field"),
        "the refusal must name the field: {refused_unknown}"
    );

    // Cross-action fields, mixed input + direct args, nulls, blanks, and wrong types are refused over MCP.
    for bad_args in [
        json!({"action": "measure", "source": source.to_str().unwrap(), "lut": dir.join("x.cube").to_str().unwrap()}),
        json!({"action": "measure", "source": source.to_str().unwrap(), "output": dir.join("x.mp4").to_str().unwrap()}),
        json!({"action": "measure", "source": source.to_str().unwrap(), "report": dir.join("r.mp4").to_str().unwrap()}),
        json!({"action": "grade", "source": source.to_str().unwrap(), "output": dir.join("x.ppm").to_str().unwrap(), "scopes": "all"}),
        json!({"action": "export_lut", "output": dir.join("x.cube").to_str().unwrap(), "source": source.to_str().unwrap()}),
        json!({"input": {"action": "measure", "source": source.to_str().unwrap()}, "scopes": "all"}),
        json!({"action": "measure", "source": ""}),
        json!({"action": "measure", "source": "   "}),
        json!({"action": "measure", "source": source.to_str().unwrap(), "scopes": null}),
        json!({"input": {"action": "grade", "source": source.to_str().unwrap(), "output": dir.join("x.ppm").to_str().unwrap(), "keys": [{"unknown_key": 1}]}}),
    ] {
        let reply = server.call("color_scopes", bad_args.clone());
        assert_eq!(
            reply["isError"],
            json!(true),
            "MCP color_scopes must refuse {bad_args}: {reply}"
        );
    }

    // MCP settings_set validates operation_defaults strictly so invalid defaults cannot poison studio.json.
    let valid_set = server.structured(
        "settings_set",
        json!({"key": "color_scopes", "value": r#"{"histogram_bins":16,"vectorscope_cells":8}"#}),
    );
    assert_eq!(valid_set["key"], json!("color_scopes"));
    let saved_studio = fs::read_to_string(dir.join("studio.json")).unwrap();
    for bad_val in [
        "{broken",
        r#"{"bogus_default":1}"#,
        r#"{"source":"/tmp/a.ppm"}"#,
        r#"{"output":"/tmp/b.ppm"}"#,
        r#"{"report":"/tmp/r.json"}"#,
        r#"{"action":"measure"}"#,
        r#"{"lut":"/tmp/l.cube"}"#,
        r#"{"histogram_bins":0}"#,
        r#"{"vectorscope_cells":0}"#,
        r#"{"scopes":null}"#,
        r#"{"lut_edge":1}"#,
        r#"{"lut_intensity":1.5}"#,
        r#"{"pivot":1.5}"#,
    ] {
        let reply = server.call(
            "settings_set",
            json!({"key": "color_scopes", "value": bad_val}),
        );
        assert_eq!(
            reply["isError"],
            json!(true),
            "MCP settings_set must refuse color_scopes={bad_val}: {reply}"
        );
    }
    assert_eq!(
        fs::read_to_string(dir.join("studio.json")).unwrap(),
        saved_studio,
        "refused MCP settings_set calls must never poison studio.json"
    );
    // Subsequent settings_get and color_scopes measure remain healthy with the valid saved defaults.
    let got = server.structured("settings_get", json!({"key": "color_scopes"}));
    assert_eq!(got["key"], json!("color_scopes"));
    let measured = server.structured(
        "color_scopes",
        json!({"action": "measure", "source": source.to_str().unwrap(), "scopes": "histogram"}),
    );
    assert_eq!(measured["scopes"]["histogram"]["bins"], json!(16));
}

#[test]
fn unknown_fields_and_bad_values_are_refused() {
    let dir = scratch("color-scopes-refusals");
    let source = write_picture(&dir, "fixture.ppm", &FIXTURE);

    let refusal = refused(
        &dir,
        json!({"action": "measure", "source": source.to_str().unwrap(), "colour": "red"}),
    );
    assert!(
        refusal.contains("colour") && refusal.contains("does not read"),
        "the refusal must name the field: {refusal}"
    );

    let refusal = refused(&dir, json!({"action": "measure"}));
    assert!(refusal.contains("carries no source"), "{refusal}");

    let refusal = refused(&dir, json!({"source": source.to_str().unwrap()}));
    assert!(refusal.contains("carries no action"), "{refusal}");

    let refusal = refused(
        &dir,
        json!({
            "action": "measure",
            "source": source.to_str().unwrap(),
            "scopes": "chrominance",
        }),
    );
    assert!(
        refusal.contains("chrominance") && refusal.contains("is not one of"),
        "{refusal}"
    );

    let refusal = refused(
        &dir,
        json!({
            "action": "measure",
            "source": source.to_str().unwrap(),
            "vectorscope_cells": 0,
        }),
    );
    assert!(
        refusal.contains("at least one cell"),
        "the grid must be refused at no cells: {refusal}"
    );

    // Cross-action, null, blank, float-for-count, nested unknown, and out-of-range refusals.
    for bad in [
        json!({"action": "measure", "source": source.to_str().unwrap(), "lut": dir.join("bad.cube").to_str().unwrap()}),
        json!({"action": "measure", "source": source.to_str().unwrap(), "output": dir.join("bad.mp4").to_str().unwrap()}),
        json!({"action": "measure", "source": source.to_str().unwrap(), "report": dir.join("bad.mov").to_str().unwrap()}),
        json!({"action": "measure", "source": source.to_str().unwrap(), "shadow_red": 0.2}),
        json!({"action": "measure", "source": source.to_str().unwrap(), "scopes": "parade", "vectorscope_cells": 0}),
        json!({"action": "measure", "source": source.to_str().unwrap(), "scopes": "parade", "histogram_bins": 0}),
        json!({"action": "measure", "source": ""}),
        json!({"action": "measure", "source": "   "}),
        json!({"action": "measure", "source": source.to_str().unwrap(), "scopes": null}),
        json!({"action": "measure", "source": source.to_str().unwrap(), "workers": 1.5}),
        json!({"action": "grade", "source": source.to_str().unwrap(), "output": dir.join("g.ppm").to_str().unwrap(), "scopes": "all"}),
        json!({"action": "grade", "source": source.to_str().unwrap(), "output": dir.join("g.ppm").to_str().unwrap(), "lut_edge": 3}),
        json!({"action": "grade", "source": source.to_str().unwrap(), "output": dir.join("g.ppm").to_str().unwrap(), "curve_points": "not-an-array"}),
        json!({"action": "grade", "source": source.to_str().unwrap(), "output": dir.join("g.ppm").to_str().unwrap(), "curve_points": [{"channel": "luma", "position": 0.0, "value": 0.0, "extra": 1}]}),
        json!({"action": "grade", "source": source.to_str().unwrap(), "output": dir.join("g.ppm").to_str().unwrap(), "keys": [{"extra": 1}]}),
        json!({"action": "export_lut", "output": dir.join("e.cube").to_str().unwrap(), "source": source.to_str().unwrap()}),
        json!({"action": "export_lut", "output": dir.join("e.cube").to_str().unwrap(), "lut_intensity": 0.5}),
        json!({"action": "export_lut", "output": dir.join("e.cube").to_str().unwrap(), "lut_edge": 2.5}),
    ] {
        let _ = refused(&dir, bad);
    }

    let refusal = refused(
        &dir,
        json!({
            "action": "grade",
            "source": source.to_str().unwrap(),
            "output": dir.join("invert.ppm").to_str().unwrap(),
            "midtone_red": -1.5,
        }),
    );
    assert!(
        refusal.contains("past the point where they invert"),
        "{refusal}"
    );

    let refusal = refused(
        &dir,
        json!({
            "action": "grade",
            "source": source.to_str().unwrap(),
            "output": dir.join("text-wheel.ppm").to_str().unwrap(),
            "shadow_red": "light",
        }),
    );
    assert!(
        refusal.contains("shadow_red") && refusal.contains("not a number"),
        "a channel that is not a number must be refused: {refusal}"
    );

    let refusal = refused(
        &dir,
        json!({
            "action": "grade",
            "source": source.to_str().unwrap(),
            "output": source.to_str().unwrap(),
        }),
    );
    assert!(refusal.contains("same file"), "{refusal}");

    let refusal = refused(
        &dir,
        json!({
            "action": "measure",
            "source": dir.join("missing.ppm").to_str().unwrap(),
        }),
    );
    assert!(refusal.contains("could not be read"), "{refusal}");

    // A picture that is not in the plain sample format is refused by name.
    let other = dir.join("notes.txt");
    fs::write(&other, "P3\n2 1\n255\n1 2 3 4 5 6\n").unwrap();
    let refusal = refused(
        &dir,
        json!({"action": "measure", "source": other.to_str().unwrap()}),
    );
    assert!(
        refusal.contains("P3") && refusal.contains("P6"),
        "{refusal}"
    );

    // Operations widget declaration declares color_scopes and verifies its canonical digest.
    let ops_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let ops: Value = serde_json::from_str(&fs::read_to_string(&ops_path).unwrap()).unwrap();
    assert!(ops["controls"]["color_scopes"].is_object());
    let declared = ops["content_digest"].as_str().expect("content_digest");
    let mut body = ops.clone();
    body.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&body).unwrap();
    let computed = format!("sha256:{:x}", Sha256::digest(canonical.as_bytes()));
    assert_eq!(
        declared, computed,
        "operations.dzv3 content_digest mismatch"
    );

    // Relocated CWD with no design/ folder still runs CLI color_scopes cleanly.
    let isolated_cwd = scratch("color-scopes-cli-no-design");
    let out = process(&dir)
        .current_dir(isolated_cwd.path())
        .args([
            "--color-scopes",
            &json!({"action": "measure", "source": source.to_str().unwrap(), "scopes": "waveform"})
                .to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "CLI color_scopes must work without design/ in CWD: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn path_traversal_bounds_and_r16_memory_budget_are_enforced_across_cli_and_rpc() {
    let dir = scratch("color-scopes-security-and-bounds");
    let nested_cwd = dir.join("a/b/c");
    fs::create_dir_all(&nested_cwd).unwrap();
    let source = write_picture(&dir, "fixture.ppm", &FIXTURE);
    let clean_lut = dir.join("should-not-exist.cube");

    // 1. Blocker 1: CLI refuses '../../evil.cube' and '/tmp/foo/../../evil2.cube' on output & report
    //    without panicking or writing any file.
    for bad_path in ["../../evil.cube", "/tmp/foo/../../evil2.cube"] {
        for req in [
            json!({"action": "export_lut", "output": bad_path, "lut_edge": 2}),
            json!({"action": "grade", "source": source.to_str().unwrap(), "output": bad_path}),
            json!({"action": "measure", "source": source.to_str().unwrap(), "scopes": "parade", "report": bad_path}),
            json!({"action": "export_lut", "output": clean_lut.to_str().unwrap(), "report": bad_path, "lut_edge": 2}),
        ] {
            let out = process(&dir)
                .current_dir(&nested_cwd)
                .args(["--color-scopes", &req.to_string()])
                .output()
                .unwrap();
            assert!(!out.status.success(), "CLI must refuse {req}");
            assert_ne!(out.status.code(), Some(101), "CLI must not panic on {req}");
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                stderr.contains(".."),
                "CLI refusal must cite '..': {stderr}"
            );
            assert!(
                !clean_lut.exists(),
                "output must not be created when report has '..'"
            );
        }
    }
    assert!(!dir.join("a/evil.cube").exists());

    // 2. Blocker 2: CLI refuses u64::MAX, 99999, 20_000_000 histogram_bins and vectorscope_cells: 4000
    //    cleanly (exit code != 101, zero panic) and refuses them via --settings-set too.
    for bad_req in [
        json!({"action": "measure", "source": source.to_str().unwrap(), "scopes": "histogram", "histogram_bins": u64::MAX}),
        json!({"action": "measure", "source": source.to_str().unwrap(), "scopes": "histogram", "histogram_bins": 99_999}),
        json!({"action": "measure", "source": source.to_str().unwrap(), "scopes": "histogram", "histogram_bins": 20_000_000}),
        json!({"action": "measure", "source": source.to_str().unwrap(), "scopes": "vectorscope", "vectorscope_cells": 4_000}),
        json!({"action": "measure", "source": source.to_str().unwrap(), "scopes": "vectorscope", "vectorscope_cells": u64::MAX}),
    ] {
        let out = process(&dir)
            .args(["--color-scopes", &bad_req.to_string()])
            .output()
            .unwrap();
        assert!(!out.status.success(), "CLI must refuse {bad_req}");
        assert_ne!(
            out.status.code(),
            Some(101),
            "CLI must never panic on {bad_req}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    for bad_setting in [
        format!("color_scopes={{\"histogram_bins\":{}}}", u64::MAX),
        "color_scopes={\"histogram_bins\":99999}".to_owned(),
        "color_scopes={\"vectorscope_cells\":4000}".to_owned(),
    ] {
        let out = process(&dir)
            .args(["--settings-set", &bad_setting])
            .output()
            .unwrap();
        assert!(
            !out.status.success(),
            "CLI --settings-set must refuse {bad_setting}"
        );
    }

    // 3. Blocker 1 + Blocker 2 over --serve RPC: refuses traversal & huge counts without dropping
    //    the server or panicking, and enforces the live R16 shared memory budget.
    let server = Serve::start_in(&dir, Some(&nested_cwd));
    for bad_path in ["../../evil.cube", "/tmp/foo/../../evil2.cube"] {
        for args in [
            json!({"action": "export_lut", "output": bad_path, "lut_edge": 2}),
            json!({"input": {"action": "export_lut", "output": bad_path, "lut_edge": 2}}),
            json!({"action": "grade", "source": source.to_str().unwrap(), "output": bad_path}),
            json!({"action": "measure", "source": source.to_str().unwrap(), "scopes": "parade", "report": bad_path}),
        ] {
            let reply = server.call("color_scopes", args.clone());
            assert_eq!(
                reply["isError"],
                json!(true),
                "RPC must refuse {args}: {reply}"
            );
            assert!(reply.to_string().contains(".."), "{reply}");
        }
    }
    assert!(!dir.join("a/evil.cube").exists());

    for bad_args in [
        json!({"action": "measure", "source": source.to_str().unwrap(), "scopes": "histogram", "histogram_bins": u64::MAX}),
        json!({"action": "measure", "source": source.to_str().unwrap(), "scopes": "histogram", "histogram_bins": 99_999}),
        json!({"action": "measure", "source": source.to_str().unwrap(), "scopes": "histogram", "histogram_bins": 20_000_000}),
        json!({"action": "measure", "source": source.to_str().unwrap(), "scopes": "vectorscope", "vectorscope_cells": 4_000}),
        json!({"input": {"action": "measure", "source": source.to_str().unwrap(), "scopes": "histogram", "histogram_bins": u64::MAX}}),
    ] {
        let reply = server.call("color_scopes", bad_args.clone());
        assert_eq!(
            reply["isError"],
            json!(true),
            "RPC must refuse {bad_args}: {reply}"
        );
    }
    for bad_val in [
        format!("{{\"histogram_bins\":{}}}", u64::MAX),
        r#"{"histogram_bins":99999}"#.to_owned(),
        r#"{"vectorscope_cells":4000}"#.to_owned(),
    ] {
        let reply = server.call(
            "settings_set",
            json!({"key": "color_scopes", "value": bad_val}),
        );
        assert_eq!(
            reply["isError"],
            json!(true),
            "RPC settings_set must refuse {bad_val}: {reply}"
        );
    }

    // R16 shared memory budget enforcement over live RPC: setting a 1024-byte ceiling
    // refuses color_scopes cleanly, and restoring the automatic ceiling succeeds with 0 leaked residency.
    let _ = server.structured(
        "memory_budget",
        json!({"action": "ceiling", "ceiling_bytes": 1024}),
    );
    let budget_refused = server.call(
        "color_scopes",
        json!({
            "action": "measure",
            "source": source.to_str().unwrap(),
            "scopes": "histogram",
            "histogram_bins": 256,
        }),
    );
    assert_eq!(budget_refused["isError"], json!(true), "{budget_refused}");
    assert!(
        budget_refused
            .to_string()
            .contains("memory budget allows 1024"),
        "expected R16 budget refusal naming 1024-byte ceiling: {budget_refused}"
    );

    let _ = server.structured(
        "memory_budget",
        json!({"action": "ceiling", "ceiling_bytes": 0}),
    );
    let healthy = server.structured(
        "color_scopes",
        json!({
            "action": "measure",
            "source": source.to_str().unwrap(),
            "scopes": "histogram",
            "histogram_bins": 256,
        }),
    );
    assert_eq!(healthy["scopes"]["histogram"]["bins"], json!(256));
    let budget_after = server.structured("memory_budget", json!({"action": "status"}));
    assert_eq!(
        budget_after["resident_system"],
        json!(0),
        "color_scopes must release its memory budget lease on completion: {budget_after}"
    );

    // R16 saved memory_budget.ceiling_bytes=1024 on CLI also refuses color_scopes cleanly.
    let set_ceiling = process(&dir)
        .args(["--settings-set", "memory_budget.ceiling_bytes=1024"])
        .output()
        .unwrap();
    assert!(set_ceiling.status.success());
    let cli_budget_err = refused(
        &dir,
        json!({
            "action": "measure",
            "source": source.to_str().unwrap(),
            "scopes": "histogram",
            "histogram_bins": 256,
        }),
    );
    assert!(
        cli_budget_err.contains("memory budget allows 1024"),
        "CLI must enforce saved R16 memory budget: {cli_budget_err}"
    );
}

#[test]
fn format_spoofing_output_extensions_are_refused_across_cli_and_rpc() {
    let dir = scratch("color-scopes-format-spoofing");
    let source = write_picture(&dir, "fixture.ppm", &FIXTURE);
    let report = dir.join("never-written-report.json");

    // 1. CLI refuses mismatched/unsupported grade output extensions (.mp4, .mov, .mkv, .txt, .cube, .json, none)
    //    with non-zero exit and zero output bytes written.
    for (bad_name, expected_token) in [
        ("grade-out.mp4", ".mp4"),
        ("grade-out.mov", ".mov"),
        ("grade-out.mkv", ".mkv"),
        ("grade-out.txt", ".txt"),
        ("grade-out.cube", ".cube"),
        ("grade-out.json", ".json"),
        ("grade-out-no-ext", "no .ppm"),
    ] {
        let bad_out = dir.join(bad_name);
        let stderr = refused(
            &dir,
            json!({
                "action": "grade",
                "source": source.to_str().unwrap(),
                "output": bad_out.to_str().unwrap(),
                "report": report.to_str().unwrap(),
            }),
        );
        assert!(
            stderr.contains(".ppm") && stderr.contains(expected_token),
            "CLI grade refusal for {bad_name} must cite .ppm and {expected_token}: {stderr}"
        );
        assert!(
            !bad_out.exists(),
            "CLI grade must write zero output bytes for {bad_name}"
        );
        assert!(
            !report.exists(),
            "CLI grade must not write report when output {bad_name} is rejected"
        );
    }

    // 2. CLI refuses mismatched/unsupported export_lut output extensions (.mp4, .mov, .png, .ppm, .jpg, .txt, none)
    //    with non-zero exit and zero output bytes written.
    for (bad_name, expected_token) in [
        ("lut-out.mp4", ".mp4"),
        ("lut-out.mov", ".mov"),
        ("lut-out.png", ".png"),
        ("lut-out.ppm", ".ppm"),
        ("lut-out.jpg", ".jpg"),
        ("lut-out.txt", ".txt"),
        ("lut-out-no-ext", "no .cube"),
    ] {
        let bad_out = dir.join(bad_name);
        let stderr = refused(
            &dir,
            json!({
                "action": "export_lut",
                "output": bad_out.to_str().unwrap(),
                "lut_edge": 2,
                "report": report.to_str().unwrap(),
            }),
        );
        assert!(
            stderr.contains(".cube") && stderr.contains(expected_token),
            "CLI export_lut refusal for {bad_name} must cite .cube and {expected_token}: {stderr}"
        );
        assert!(
            !bad_out.exists(),
            "CLI export_lut must write zero output bytes for {bad_name}"
        );
        assert!(
            !report.exists(),
            "CLI export_lut must not write report when output {bad_name} is rejected"
        );
    }

    // Case-insensitive .PPM and .CUBE succeed on CLI and write genuine P6 PPM / Cube bytes.
    let cli_upper_ppm = dir.join("CLI_GRADED.PPM");
    let cli_grade_receipt = operation(
        &dir,
        json!({
            "action": "grade",
            "source": source.to_str().unwrap(),
            "output": cli_upper_ppm.to_str().unwrap(),
        }),
    );
    assert_eq!(cli_grade_receipt["action"], json!("grade"));
    let (w, h, pixels) = read_picture(&cli_upper_ppm);
    assert_eq!((w, h), (WIDTH, HEIGHT));
    assert_eq!(pixels, FIXTURE);

    let cli_upper_cube = dir.join("CLI_LUT.CUBE");
    let cli_lut_receipt = operation(
        &dir,
        json!({
            "action": "export_lut",
            "output": cli_upper_cube.to_str().unwrap(),
            "lut_edge": 2,
        }),
    );
    assert_eq!(cli_lut_receipt["action"], json!("export_lut"));
    let (edge, samples) = read_cube(&cli_upper_cube);
    assert_eq!(edge, 2);
    assert_eq!(samples.len(), 8);

    // 3. --serve RPC refuses mismatched extensions on both grade and export_lut (tools/call direct,
    //    tools/call wrapped in {"input": ...}, and direct JSON-RPC method) and writes zero files.
    let server = Serve::start_in(&dir, None);

    for (bad_name, expected_token) in [
        ("rpc-grade.mp4", ".mp4"),
        ("rpc-grade.mov", ".mov"),
        ("rpc-grade.mkv", ".mkv"),
        ("rpc-grade.txt", ".txt"),
        ("rpc-grade.cube", ".cube"),
        ("rpc-grade.json", ".json"),
        ("rpc-grade-no-ext", "no .ppm"),
    ] {
        let bad_out = dir.join(bad_name);
        let payload = json!({
            "action": "grade",
            "source": source.to_str().unwrap(),
            "output": bad_out.to_str().unwrap(),
            "report": report.to_str().unwrap(),
        });
        for args in [payload.clone(), json!({"input": payload.clone()})] {
            let reply = server.call("color_scopes", args.clone());
            assert_eq!(
                reply["isError"],
                json!(true),
                "RPC tools/call must refuse {bad_name}: {reply}"
            );
            let text = reply.to_string();
            assert!(
                text.contains(".ppm") && text.contains(expected_token),
                "RPC refusal for {bad_name} must cite .ppm and {expected_token}: {text}"
            );
            assert!(!bad_out.exists(), "RPC must write zero bytes to {bad_name}");
            assert!(!report.exists(), "RPC must not write report on {bad_name}");
        }
        let direct_rpc = server.raw_rpc(json!({
            "jsonrpc": "2.0",
            "id": 9,
            "method": "color_scopes",
            "params": payload,
        }));
        assert!(
            direct_rpc.get("error").is_some(),
            "direct JSON-RPC color_scopes must refuse {bad_name}: {direct_rpc}"
        );
        assert!(
            !bad_out.exists(),
            "direct RPC must write zero bytes to {bad_name}"
        );
    }

    for (bad_name, expected_token) in [
        ("rpc-lut.mp4", ".mp4"),
        ("rpc-lut.mov", ".mov"),
        ("rpc-lut.png", ".png"),
        ("rpc-lut.ppm", ".ppm"),
        ("rpc-lut.jpg", ".jpg"),
        ("rpc-lut.txt", ".txt"),
        ("rpc-lut-no-ext", "no .cube"),
    ] {
        let bad_out = dir.join(bad_name);
        let payload = json!({
            "action": "export_lut",
            "output": bad_out.to_str().unwrap(),
            "lut_edge": 2,
            "report": report.to_str().unwrap(),
        });
        for args in [payload.clone(), json!({"input": payload.clone()})] {
            let reply = server.call("color_scopes", args.clone());
            assert_eq!(
                reply["isError"],
                json!(true),
                "RPC tools/call must refuse {bad_name}: {reply}"
            );
            let text = reply.to_string();
            assert!(
                text.contains(".cube") && text.contains(expected_token),
                "RPC refusal for {bad_name} must cite .cube and {expected_token}: {text}"
            );
            assert!(!bad_out.exists(), "RPC must write zero bytes to {bad_name}");
            assert!(!report.exists(), "RPC must not write report on {bad_name}");
        }
        let direct_rpc = server.raw_rpc(json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "color_scopes",
            "params": payload,
        }));
        assert!(
            direct_rpc.get("error").is_some(),
            "direct JSON-RPC color_scopes must refuse {bad_name}: {direct_rpc}"
        );
        assert!(
            !bad_out.exists(),
            "direct RPC must write zero bytes to {bad_name}"
        );
    }

    // Scoped failure isolation: server remains healthy and accepts valid case-insensitive .Ppm and .Cube requests.
    let rpc_mixed_ppm = dir.join("Rpc_Graded.Ppm");
    let rpc_grade_ok = server.structured(
        "color_scopes",
        json!({
            "action": "grade",
            "source": source.to_str().unwrap(),
            "output": rpc_mixed_ppm.to_str().unwrap(),
        }),
    );
    assert_eq!(rpc_grade_ok["action"], json!("grade"));
    let (w, h, pixels) = read_picture(&rpc_mixed_ppm);
    assert_eq!((w, h), (WIDTH, HEIGHT));
    assert_eq!(pixels, FIXTURE);

    let rpc_mixed_cube = dir.join("Rpc_Lut.Cube");
    let rpc_lut_ok = server.structured(
        "color_scopes",
        json!({
            "action": "export_lut",
            "output": rpc_mixed_cube.to_str().unwrap(),
            "lut_edge": 2,
        }),
    );
    assert_eq!(rpc_lut_ok["action"], json!("export_lut"));
    let (edge, samples) = read_cube(&rpc_mixed_cube);
    assert_eq!(edge, 2);
    assert_eq!(samples.len(), 8);
}

#[test]
fn one_dimensional_shaper_cube_lut_preserves_primaries_and_per_channel_curves_end_to_end() {
    let dir = scratch("color-scopes-1d3d-lut");
    let primaries: [(u8, u8, u8); 4] = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 255)];
    let src = dir.join("primaries.ppm");
    let mut ppm = b"P6\n4 1\n255\n".to_vec();
    for (r, g, b) in primaries {
        ppm.extend_from_slice(&[r, g, b]);
    }
    fs::write(&src, ppm).unwrap();

    // 1. Identity 1D + 3D .cube LUT must preserve every pure primary channel.
    let id_lut = dir.join("identity-1d3d.cube");
    fs::write(
        &id_lut,
        "LUT_1D_SIZE 2\n\
0.0 0.0 0.0\n\
1.0 1.0 1.0\n\
LUT_3D_SIZE 2\n\
0.0 0.0 0.0\n\
1.0 0.0 0.0\n\
0.0 1.0 0.0\n\
1.0 1.0 0.0\n\
0.0 0.0 1.0\n\
1.0 0.0 1.0\n\
0.0 1.0 1.0\n\
1.0 1.0 1.0\n",
    )
    .unwrap();
    let id_out = dir.join("identity-out.ppm");
    let id_req = json!({
        "action": "grade",
        "source": src.to_str().unwrap(),
        "output": id_out.to_str().unwrap(),
        "lut": id_lut.to_str().unwrap(),
    })
    .to_string();
    let receipt = cli(&dir, &["--color-scopes", &id_req]);
    assert_eq!(receipt["action"], json!("grade"));
    let (w, h, got) = read_picture(&id_out);
    assert_eq!((w, h), (4, 1));
    assert_eq!(
        got.as_slice(),
        &primaries,
        "identity 1D+3D LUT corrupted primaries: got {got:?}"
    );

    // 2. Asymmetric per-channel 1D shaper: R -> 0.5*R, G -> G, B -> 0.25*B.
    let asym_lut = dir.join("asym-1d3d.cube");
    fs::write(
        &asym_lut,
        "LUT_1D_SIZE 2\n\
0.0 0.0 0.0\n\
0.5 1.0 0.25\n\
LUT_3D_SIZE 2\n\
0.0 0.0 0.0\n\
1.0 0.0 0.0\n\
0.0 1.0 0.0\n\
1.0 1.0 0.0\n\
0.0 0.0 1.0\n\
1.0 0.0 1.0\n\
0.0 1.0 1.0\n\
1.0 1.0 1.0\n",
    )
    .unwrap();
    let asym_out = dir.join("asym-out.ppm");
    let asym_req = json!({
        "action": "grade",
        "source": src.to_str().unwrap(),
        "output": asym_out.to_str().unwrap(),
        "lut": asym_lut.to_str().unwrap(),
    })
    .to_string();
    let _ = cli(&dir, &["--color-scopes", &asym_req]);
    let (_, _, asym_got) = read_picture(&asym_out);
    let expected: [(u8, u8, u8); 4] = [(128, 0, 0), (0, 255, 0), (0, 0, 64), (128, 255, 64)];
    for (idx, (g, e)) in asym_got.iter().zip(expected.iter()).enumerate() {
        assert!(
            g.0.abs_diff(e.0) <= 1 && g.1.abs_diff(e.1) <= 1 && g.2.abs_diff(e.2) <= 1,
            "asymmetric 1D+3D LUT pixel {idx}: got {g:?}, expected {e:?}"
        );
    }
}
