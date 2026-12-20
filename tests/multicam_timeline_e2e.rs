//! The end-to-end test of the editing engines.
//!
//! Every file the test reads was written by the engine under test: the
//! pictures are made with the product's own encoder, the sound is written as
//! uncompressed samples, and the results are read back with the product's
//! own reader. The commands are the product's own commands, and the answers
//! are the answers the product gives.

use serde_json::{json, Value};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

#[path = "../src/overrides.rs"]
mod overrides;

#[path = "../src/media_pipeline/types.rs"]
mod types;
#[path = "../src/media_pipeline/compute.rs"]
mod compute;
#[path = "../src/media_pipeline/h264_cabac.rs"]
mod h264_cabac;
#[path = "../src/media_pipeline/h264_deblock.rs"]
mod h264_deblock;
#[path = "../src/media_pipeline/h264.rs"]
mod h264;
#[path = "../src/media_pipeline/metadata.rs"]
mod metadata;
#[path = "../src/media_pipeline/mp4.rs"]
mod mp4;

/// The media pipeline under the name the modules of the product use.
mod media_pipeline {
    pub(crate) use crate::compute;
    pub(crate) use crate::h264;
    pub(crate) use crate::metadata;
    pub(crate) use crate::mp4;
    pub(crate) use crate::types;
}

/// The rate the sound of the test media runs at.
const RATE: u32 = 48_000;
/// The rate the pictures of the test media run at.
const FPS: u32 = 25;
/// The size of the pictures of the test media.
const WIDTH: u32 = 96;
/// The size of the pictures of the test media.
const HEIGHT: u32 = 64;

// ---------------------------------------------------------------------------
// The folder the test works in
// ---------------------------------------------------------------------------

/// A folder of its own for the files a test writes.
///
/// The folder is taken away when the test is done with it, so a run leaves
/// nothing behind.
struct Scratch(PathBuf);

impl std::ops::Deref for Scratch {
    type Target = Path;

    fn deref(&self) -> &Path {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The folder the test writes its media into.
///
/// The media of the test sits under `bloat`, where the media of the product
/// sits as well, so a run leaves nothing in the tree of the source.
fn scratch() -> Scratch {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("bloat")
        .join(format!(
            "multicam-e2e-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::SeqCst)
        ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the folder of the test is made");
    Scratch(dir)
}

// ---------------------------------------------------------------------------
// The media the test writes
// ---------------------------------------------------------------------------

/// The sound of an angle: the same noise in every angle, so the angles can
/// be lined up by it.
fn noise(count: usize, seed: u64) -> Vec<i16> {
    let mut state = seed | 1;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let value = (state >> 16) as i32 - 32_768;
        out.push((value / 4) as i16);
    }
    out
}

/// The pictures of an angle.
///
/// The brightness of a picture grows with the frame, so the mean of a
/// picture says which frame it is, and the ramp that moves across the
/// picture gives every frame a shape of its own, so a picture that is mixed
/// out of two frames differs from a frame that is taken whole.
fn pictures(width: u32, height: u32, frames: u32, base: u8) -> Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    let mut out = Vec::with_capacity(frames as usize);
    for frame in 0..frames {
        let mut y = vec![0u8; (width * height) as usize];
        let mut u = vec![128u8; (width * height / 4) as usize];
        let mut v = vec![128u8; (width * height / 4) as usize];
        let lift = ((frame % 8) * 8) as u8;
        for row in 0..height {
            for column in 0..width {
                let ramp = ((column + row + frame) % 16) as u8;
                y[(row * width + column) as usize] = base.saturating_add(lift).saturating_add(ramp);
            }
        }
        out.push((y, u, v));
    }
    out
}

/// Write a real MP4 file with the product's own encoder.
///
/// The sound is written as uncompressed samples, so the file holds samples
/// that can be measured and not a picture of sound.
fn write_clip(
    path: &Path,
    frames: &[(Vec<u8>, Vec<u8>, Vec<u8>)],
    sound: Option<&[i16]>,
    base: u8,
) {
    let width = WIDTH;
    let height = HEIGHT;
    let mut encoder = h264::RealH264Encoder::new(width as usize, height as usize, FPS, 600_000);
    let mut writer = mp4::Mp4Writer::create(
        path,
        width,
        height,
        FPS,
        &types::MediaTags::default(),
        &[],
    )
    .expect("the file is made");
    writer.set_video_config(encoder.avcc_record());
    let topology = compute::ComputeTopology::discover(types::MemoryPolicy::Standard, false);
    let step = 1_000_000 / u64::from(FPS);
    for (index, (y, u, v)) in frames.iter().enumerate() {
        let (sample, _receipt) = encoder.encode_yuv420p(
            &topology,
            y,
            u,
            v,
            index as u64 * step,
            index == 0,
        );
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .expect("the frame is written");
    }
    if let Some(sound) = sound {
        let track = writer.add_audio(mp4::AudioTrackSpec::pcm("Program", *b"eng", RATE, 1));
        writer.set_audio_frame_samples(track, sound.len() as u32);
        let mut bytes = Vec::with_capacity(sound.len() * 2);
        for value in sound {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        writer
            .write_audio_sample(track, &bytes)
            .expect("the sound is written");
    }
    writer.finish().expect("the file is closed");
    let _ = base;
}

// ---------------------------------------------------------------------------
// Reading the media back
// ---------------------------------------------------------------------------

/// The pictures of a file, read back with the product's own reader.
fn decode(path: &Path) -> Vec<Vec<u8>> {
    let tracks = mp4::read_tracks(path).expect("the file holds its tracks");
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .expect("the file holds a track of pictures");
    let mut decoder =
        h264::BaselineH264Decoder::from_avcc(&video.avcc_record).expect("the decoder starts");
    let mut file = std::fs::File::open(path).expect("the file opens");
    let mut out = Vec::with_capacity(video.sizes.len());
    for index in 0..video.sizes.len() {
        let sample = mp4::read_sample(&mut file, video, index).expect("the sample is read");
        let frame = decoder
            .decode_avcc_sample(&sample)
            .expect("the picture is decoded");
        out.push(frame.y);
    }
    out
}

/// The mean brightness of a picture.
fn mean(plane: &[u8]) -> f64 {
    if plane.is_empty() {
        return 0.0;
    }
    plane.iter().map(|value| f64::from(*value)).sum::<f64>() / plane.len() as f64
}

/// How far two pictures lie from each other, on average.
fn difference(first: &[u8], second: &[u8]) -> f64 {
    let count = first.len().min(second.len()).max(1);
    let sum: f64 = first
        .iter()
        .zip(second.iter())
        .map(|(a, b)| f64::from(a.abs_diff(*b)))
        .sum();
    sum / count as f64
}

// ---------------------------------------------------------------------------
// Running the product
// ---------------------------------------------------------------------------

/// Run one of the product's own commands.
fn run(data: &Path, args: &[&str]) -> (String, String, bool) {
    let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .args(args)
        .env("DISC_LIBRARY_DATA", data)
        .output()
        .expect("the product runs");
    (
        String::from_utf8_lossy(&output.stdout).trim().to_string(),
        String::from_utf8_lossy(&output.stderr).trim().to_string(),
        output.status.success(),
    )
}

/// Run one of the product's own commands and read the answer it gives.
fn run_json(data: &Path, args: &[&str]) -> Value {
    let (out, err, ok) = run(data, args);
    assert!(ok, "the command failed: {err}");
    serde_json::from_str(&out).unwrap_or_else(|e| panic!("the answer is not json: {e}\n{out}"))
}

/// Run one of the product's own commands and read the answer it gives, with
/// the input given as an object.
fn run_operation(data: &Path, operation: &str, input: Value) -> Value {
    let flag = format!("--{}", operation.replace('_', "-"));
    let body = input.to_string();
    run_json(data, &[flag.as_str(), body.as_str()])
}

/// Run one of the product's own commands that is expected to fail, and hand
/// back what it said.
fn run_failing(data: &Path, args: &[&str]) -> String {
    let (out, err, ok) = run(data, args);
    assert!(!ok, "the command was expected to fail: {out}");
    if err.is_empty() {
        out
    } else {
        err
    }
}

// ---------------------------------------------------------------------------
// The angles
// ---------------------------------------------------------------------------

/// One angle of the test: a file of pictures and a file of sound.
struct Angle {
    path: PathBuf,
    sound: Vec<i16>,
}

impl Angle {
    /// The name of the angle in the input of the engine.
    fn entry(&self, name: &str) -> Value {
        json!({"name": name, "path": self.path.to_string_lossy()})
    }
}

/// Write an angle whose recording starts late.
///
/// The angle holds what the master held `late_ms` later, so it runs behind
/// the master by that much.
fn behind_angle(dir: &Path, name: &str, base: u8, late_ms: u64, frames: u32) -> Angle {
    let sound = noise(RATE as usize, 7);
    let delay = (RATE as usize * late_ms as usize) / 1_000;
    let late = sound[delay..].to_vec();
    let path = dir.join(format!("{name}.mp4"));
    write_clip(
        &path,
        &pictures(WIDTH, HEIGHT, frames, base),
        Some(&late),
        base,
    );
    Angle { path, sound }
}

/// Write an angle whose sound runs as it is.
fn angle(dir: &Path, name: &str, base: u8, frames: u32) -> Angle {
    let sound = noise(RATE as usize, 7);
    let path = dir.join(format!("{name}.mp4"));
    write_clip(
        &path,
        &pictures(WIDTH, HEIGHT, frames, base),
        Some(&sound),
        base,
    );
    Angle { path, sound }
}

// ---------------------------------------------------------------------------
// The tests
// ---------------------------------------------------------------------------

#[test]
fn the_sound_lines_the_angles_up() {
    let dir = scratch();
    let data = dir.join("data");
    let first = behind_angle(&dir, "angle-a", 40, 0, FPS);
    let second = behind_angle(&dir, "angle-b", 200, 120, FPS);

    let answer = run_operation(
        &data,
        "multicam_sync",
        json!({
            "angles": [first.entry("first"), second.entry("second")],
            "method": "audio",
            "max_lag_ms": 400,
        }),
    );

    assert_eq!(answer["method"], "audio", "the sound lined the angles up");
    let angles = answer["angles"].as_array().expect("the angles are listed");
    assert_eq!(angles.len(), 2);
    assert_eq!(angles[0]["offset_ms"], 0.0, "the first angle is the master");
    let offset = angles[1]["offset_ms"]
        .as_f64()
        .expect("the second angle carries an offset");
    assert!(
        (offset - 120.0).abs() <= 20.0,
        "the second angle runs 120 ms behind the master, and the engine says {offset}"
    );
    let confidence = angles[1]["confidence"]
        .as_f64()
        .expect("the second angle carries a confidence");
    assert!(
        confidence > 0.5,
        "the sound of the angles is the same sound, and the confidence is {confidence}"
    );
}

#[test]
fn the_clocks_line_the_angles_up() {
    let dir = scratch();
    let data = dir.join("data");
    let first = angle(&dir, "angle-a", 40, FPS);
    let second = angle(&dir, "angle-b", 200, FPS);

    let answer = run_operation(
        &data,
        "multicam_sync",
        json!({
            "angles": [
                {"name": "first", "path": first.path.to_string_lossy(), "timecode": "01:00:00:00", "fps": FPS},
                {"name": "second", "path": second.path.to_string_lossy(), "timecode": "01:00:02:00", "fps": FPS},
            ],
            "method": "timecode",
        }),
    );

    assert_eq!(answer["method"], "timecode");
    let angles = answer["angles"].as_array().expect("the angles are listed");
    let frames = angles[1]["offset_frames"]
        .as_i64()
        .expect("the second angle carries an offset in frames");
    assert_eq!(frames, 50, "two seconds at twenty-five frames a second");
    let millis = angles[1]["offset_ms"]
        .as_f64()
        .expect("the second angle carries an offset in milliseconds");
    assert!((millis - 2000.0).abs() < 1.0, "the offset is two seconds: {millis}");
}

#[test]
fn the_program_takes_the_pictures_of_the_angle_it_names() {
    let dir = scratch();
    let data = dir.join("data");
    let first = angle(&dir, "angle-a", 40, FPS);
    let second = angle(&dir, "angle-b", 200, FPS);
    let output = dir.join("program.mp4");

    let answer = run_operation(
        &data,
        "multicam_render",
        json!({
            "angles": [
                {"name": "first", "path": first.path.to_string_lossy(), "timecode": "01:00:00:00", "fps": FPS},
                {"name": "second", "path": second.path.to_string_lossy(), "timecode": "01:00:00:00", "fps": FPS},
            ],
            "cuts": [
                {"angle": 0, "start_ms": 0, "end_ms": 400},
                {"angle": 1, "start_ms": 400, "end_ms": 800},
            ],
            "output": output.to_string_lossy(),
        }),
    );

    assert_eq!(answer["frames"], 20, "four hundred milliseconds a side");
    assert!(output.exists(), "the program was written");
    let pictures = decode(&output);
    assert_eq!(pictures.len(), 20, "the program holds twenty pictures");
    let first_mean = mean(&pictures[0]);
    let second_mean = mean(&pictures[12]);
    assert!(
        first_mean < 120.0 && second_mean > 150.0,
        "the program shows the first angle and then the second: {first_mean} and {second_mean}"
    );
}

#[test]
fn a_sequence_holds_another_sequence() {
    let dir = scratch();
    let data = dir.join("data");
    let source = angle(&dir, "angle-a", 40, FPS);
    let inner = dir.join("inner.mp4");
    let outer = dir.join("outer.mp4");

    let inner_answer = run_operation(
        &data,
        "sequence_nest",
        json!({
            "sequences": [
                {"id": "inner", "clips": [{"name": "clip", "media": source.path.to_string_lossy()}]},
            ],
            "sequence": "inner",
            "output": inner.to_string_lossy(),
        }),
    );
    let outer_answer = run_operation(
        &data,
        "sequence_nest",
        json!({
            "sequences": [
                {"id": "inner", "clips": [{"name": "clip", "media": source.path.to_string_lossy()}]},
                {"id": "outer", "clips": [{"name": "nested", "sequence": "inner"}]},
            ],
            "sequence": "outer",
            "output": outer.to_string_lossy(),
        }),
    );

    assert_eq!(
        inner_answer["frames"], outer_answer["frames"],
        "the outer sequence holds the inner one, and both hold the same pictures"
    );
    assert!(inner_answer["frames"].as_u64().unwrap_or(0) > 0);
    let inner_pictures = decode(&inner);
    let outer_pictures = decode(&outer);
    assert_eq!(inner_pictures.len(), outer_pictures.len());
    assert!(
        difference(&inner_pictures[0], &outer_pictures[0]) < 4.0,
        "the outer sequence shows the pictures of the inner one"
    );
}

#[test]
fn a_sequence_that_holds_itself_is_refused() {
    let dir = scratch();
    let data = dir.join("data");
    let body = json!({
        "sequences": [
            {"id": "loop", "clips": [{"name": "nested", "sequence": "loop"}]},
        ],
        "sequence": "loop",
        "output": dir.join("loop.mp4").to_string_lossy(),
    })
    .to_string();
    let said = run_failing(
        &data,
        &["--sequence-nest", body.as_str()],
    );
    assert!(
        said.contains("holds itself"),
        "the engine names the cycle: {said}"
    );
}

#[test]
fn the_speed_ramp_holds_the_curve() {
    let dir = scratch();
    let data = dir.join("data");
    let source = angle(&dir, "angle-a", 40, FPS);
    let output = dir.join("fast.mp4");

    // The clip is stretched to twice its own length, so it takes twice the
    // time it was given and holds the whole of itself.
    let answer = run_operation(
        &data,
        "retime_apply",
        json!({
            "source": source.path.to_string_lossy(),
            "output": output.to_string_lossy(),
            "speed": 2.0,
            "mode": "nearest",
        }),
    );

    assert_eq!(answer["source_frames"], 25, "the clip holds a second of pictures");
    assert_eq!(
        answer["expected_duration_ms"], 2000,
        "a speed of two holds the clip twice as long"
    );
    assert_eq!(answer["frames"], 50, "two seconds hold fifty pictures");
    let millis = answer["duration_ms"]
        .as_u64()
        .expect("the answer carries a length");
    assert!((1950..=2050).contains(&millis), "the program runs two seconds: {millis}");
    assert!(output.exists(), "the retimed file was written");
    let pictures = decode(&output);
    assert_eq!(pictures.len(), 50, "the file holds the pictures that were asked for");
}

#[test]
fn the_three_ways_of_retiming_are_three() {
    let dir = scratch();
    let data = dir.join("data");
    let source = angle(&dir, "angle-a", 40, FPS);

    let mut rendered = Vec::new();
    for mode in ["nearest", "blend", "optical_flow"] {
        let output = dir.join(format!("{mode}.mp4"));
        run_operation(
            &data,
            "retime_apply",
            json!({
                "source": source.path.to_string_lossy(),
                "output": output.to_string_lossy(),
                "speed": 1.5,
                "mode": mode,
            }),
        );
        rendered.push((mode, decode(&output)));
    }

    let nearest = &rendered[0].1;
    let blend = &rendered[1].1;
    let flow = &rendered[2].1;
    assert_eq!(nearest.len(), blend.len(), "the three ways hold the same frames");
    assert_eq!(nearest.len(), flow.len());
    assert!(nearest.len() > 8, "the clip holds enough frames to tell them apart");

    // The nearest frame is the frame of the source itself, so it lies closer
    // to that frame than the frame that is mixed out of two frames does.
    let source_pictures = decode(&source.path);
    let mut nearest_is_the_source = 0;
    let mut nearest_differs = 0;
    for index in 1..nearest.len() {
        let frame = ((index as f64 / 1.5).round() as usize).min(source_pictures.len() - 1);
        let to_nearest = difference(&nearest[index], &source_pictures[frame]);
        let to_blend = difference(&blend[index], &source_pictures[frame]);
        if to_blend > to_nearest {
            nearest_is_the_source += 1;
        }
        if difference(&nearest[index], &blend[index]) > 1.0 {
            nearest_differs += 1;
        }
    }
    assert!(
        nearest_is_the_source * 2 > nearest.len(),
        "the nearest frame is the frame of the source: {nearest_is_the_source} of {}",
        nearest.len()
    );
    assert!(
        nearest_differs * 2 > nearest.len(),
        "the nearest frame and the mixed frame are two different pictures: {nearest_differs} of {}",
        nearest.len()
    );
    let mut flow_apart = 0;
    for index in 0..nearest.len() {
        if difference(&flow[index], &blend[index]) > 1.0 {
            flow_apart += 1;
        }
    }
    assert!(
        flow_apart * 2 > nearest.len(),
        "the flow and the mix are two different pictures: {flow_apart} of {}",
        nearest.len()
    );
}

#[test]
fn the_markers_survive_a_save_and_a_load() {
    let dir = scratch();
    let data = dir.join("data");
    let file = dir.join("timeline.json");

    run_operation(
        &data,
        "markers_add",
        json!({"marks": file.to_string_lossy(), "name": "opening", "time_ms": 1000, "comment": "the show"}),
    );
    run_operation(
        &data,
        "markers_add",
        json!({"marks": file.to_string_lossy(), "name": "middle", "time_ms": 2000}),
    );
    let listed = run_operation(
        &data,
        "markers_list",
        json!({"marks": file.to_string_lossy()}),
    );
    assert_eq!(listed["count"], 2, "both marks are in the file");
    let items = listed["items"].as_array().expect("the marks are listed");
    assert_eq!(items[0]["name"], "opening");
    assert_eq!(items[0]["time_ms"], 1000);
    assert_eq!(items[0]["comment"], "the show");
    assert_eq!(items[0]["color"], "#ffcc00", "the mark carries the default colour");

    run_operation(
        &data,
        "markers_move",
        json!({"marks": file.to_string_lossy(), "name": "opening", "time_ms": 1500}),
    );
    run_operation(
        &data,
        "markers_rename",
        json!({"marks": file.to_string_lossy(), "name": "opening", "to": "start"}),
    );
    let moved = run_operation(
        &data,
        "markers_list",
        json!({"marks": file.to_string_lossy()}),
    );
    let items = moved["items"].as_array().expect("the marks are listed");
    assert_eq!(items[0]["name"], "start", "the mark was renamed");
    assert_eq!(items[0]["time_ms"], 1500, "the mark was moved");
    assert!(items[0]["timecode"].is_string(), "the mark carries a timecode");

    run_operation(
        &data,
        "markers_remove",
        json!({"marks": file.to_string_lossy(), "name": "middle"}),
    );
    let left = run_operation(
        &data,
        "markers_list",
        json!({"marks": file.to_string_lossy()}),
    );
    assert_eq!(left["count"], 1, "the mark was removed");

    let said = run_failing(
        &data,
        &[
            "--markers-remove",
            &json!({"marks": file.to_string_lossy(), "name": "middle"}).to_string(),
        ],
    );
    assert!(
        said.contains("holds no mark called middle"),
        "the engine names the mark it cannot find: {said}"
    );
}

#[test]
fn the_markers_become_the_chapters_of_the_file() {
    let dir = scratch();
    let data = dir.join("data");
    let source = angle(&dir, "angle-a", 40, FPS);
    let file = dir.join("timeline.json");
    let output = dir.join("chapters.mp4");

    run_operation(
        &data,
        "markers_add",
        json!({"marks": file.to_string_lossy(), "name": "opening", "time_ms": 0}),
    );
    run_operation(
        &data,
        "markers_add",
        json!({"marks": file.to_string_lossy(), "name": "middle", "time_ms": 500}),
    );

    let written = run_operation(
        &data,
        "chapters_from_markers",
        json!({
            "marks": file.to_string_lossy(),
            "source": source.path.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    assert_eq!(written["chapters"], 2, "both marks became chapters");
    assert!(output.exists(), "the file with the chapters was written");

    let read = run_operation(
        &data,
        "chapters_read",
        json!({"source": output.to_string_lossy()}),
    );
    assert_eq!(read["chapters"], 2, "the chapters are read back out of the file");
    let items = read["items"].as_array().expect("the chapters are listed");
    assert_eq!(items[0]["title"], "opening");
    assert_eq!(items[1]["title"], "middle");
    assert_eq!(items[1]["start_ms"], 500);
}

#[test]
fn the_proxy_carries_the_edit() {
    let dir = scratch();
    let data = dir.join("data");
    let source = angle(&dir, "angle-a", 40, FPS);

    let proxy = run_operation(
        &data,
        "proxy_generate",
        json!({"source": source.path.to_string_lossy(), "resolution": "half"}),
    );
    assert_eq!(proxy["width"], WIDTH / 2, "the proxy is half as wide");
    assert_eq!(proxy["height"], HEIGHT / 2);
    let proxy_path = PathBuf::from(proxy["output"].as_str().expect("the proxy has a name"));
    assert!(proxy_path.exists(), "the proxy was written");

    let output = dir.join("program.mp4");
    let answer = run_operation(
        &data,
        "multicam_render",
        json!({
            "angles": [{"name": "first", "path": source.path.to_string_lossy(), "timecode": "01:00:00:00", "fps": FPS}],
            "cuts": [{"angle": 0, "start_ms": 0, "end_ms": 400}],
            "output": output.to_string_lossy(),
            "use_proxies": true,
        }),
    );
    assert_eq!(
        answer["width"], WIDTH / 2,
        "the program was made on the proxy, and the proxy is half as wide"
    );
    assert_eq!(answer["height"], HEIGHT / 2);
}

#[test]
fn the_saved_settings_choose_the_way_the_angles_are_lined_up() {
    let dir = scratch();
    let data = dir.join("data");
    let first = angle(&dir, "angle-a", 40, FPS);
    let second = angle(&dir, "angle-b", 200, FPS);
    let angles = json!([
        {"name": "first", "path": first.path.to_string_lossy(), "timecode": "01:00:00:00", "fps": FPS},
        {"name": "second", "path": second.path.to_string_lossy(), "timecode": "01:00:03:00", "fps": FPS},
    ]);

    // Without a setting the clocks are used, because every angle carries one.
    let plain = run_operation(
        &data,
        "multicam_sync",
        json!({"angles": angles.clone(), "method": "auto"}),
    );
    assert_eq!(plain["method"], "timecode");

    // The saved setting asks for the sound instead.
    let set = run_json(
        &data,
        &["--settings-set", "multicam.sync_method=audio"],
    );
    assert_eq!(set["key"], "multicam.sync_method");
    assert_eq!(set["value"], "audio");

    let saved = run_operation(
        &data,
        "multicam_sync",
        json!({"angles": angles, "method": "auto"}),
    );
    assert_eq!(
        saved["method"], "audio",
        "the setting that was saved chose the sound"
    );
}

#[test]
fn the_server_answers_the_editing_methods() {
    let dir = scratch();
    let data = dir.join("data");
    std::fs::create_dir_all(&data).expect("the folder of the data is made");
    // The server only serves when the connections have the server turned on,
    // and that is a row of the settings of the program.
    std::fs::write(
        data.join("settings"),
        "Movies\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n\n",
    )
    .expect("the settings are written");
    let first = angle(&dir, "angle-a", 40, FPS);
    let second = behind_angle(&dir, "angle-b", 200, 120, FPS);

    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("a port is free");
    let port = listener.local_addr().expect("the port is known").port();
    drop(listener);
    let mut server = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .args(["--serve", &port.to_string()])
        .env("DISC_LIBRARY_DATA", &data)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("the server starts");
    let ready = (0..200)
        .any(|_| {
            std::thread::sleep(std::time::Duration::from_millis(50));
            std::net::TcpStream::connect(("127.0.0.1", port)).is_ok()
        });
    assert!(ready, "the server listens on its port");
    // The server only answers a caller that carries the key it keeps.
    let key = std::fs::read_to_string(data.join("harness-v2.key"))
        .expect("the server keeps its key")
        .trim()
        .to_string();
    assert_eq!(key.len(), 64, "the key is a key");

    let listed = post(
        port,
        &key,
        &json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).to_string(),
    );
    let tools = listed["result"]["tools"]
        .as_array()
        .expect("the tools are listed");
    let names: Vec<&str> = tools
        .iter()
        .filter_map(|tool| tool["name"].as_str())
        .collect();
    for wanted in [
        "multicam.sync",
        "multicam.render",
        "sequence.nest",
        "retime.apply",
        "markers.add",
        "markers.list",
        "markers.move",
        "markers.rename",
        "markers.remove",
        "chapters.from_markers",
        "chapters.read",
        "proxy.generate",
    ] {
        assert!(
            names.contains(&wanted),
            "the server offers {wanted}: {names:?}"
        );
    }

    let synced = post(
        port,
        &key,
        &json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "multicam.sync",
                "arguments": {
                    "angles": [first.entry("first"), second.entry("second")],
                    "method": "audio",
                    "max_lag_ms": 400,
                },
            },
        })
        .to_string(),
    );
    let result = &synced["result"];
    assert_eq!(
        result["isError"], false,
        "the call went through: {}",
        result["content"][0]["text"]
    );
    let answer = &result["structuredContent"];
    assert_eq!(answer["method"], "audio");
    let angles = answer["angles"].as_array().expect("the angles are listed");
    let offset = angles[1]["offset_ms"].as_f64().expect("the offset is there");
    assert!(
        (offset - 120.0).abs() <= 20.0,
        "the server measured the same offset the command measured: {offset}"
    );
    let _ = server.kill();
    let _ = server.wait();
}

/// Ask the server a question and read the answer.
fn post(port: u16, key: &str, body: &str) -> Value {
    let mut stream =
        std::net::TcpStream::connect(("127.0.0.1", port)).expect("the server answers");
    let request = format!(
        "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(request.as_bytes()).expect("the question is sent");
    let mut answer = String::new();
    stream
        .read_to_string(&mut answer)
        .expect("the answer is read");
    let body = answer
        .split_once("\r\n\r\n")
        .map(|(_, body)| body)
        .unwrap_or_default();
    serde_json::from_str(body).unwrap_or_else(|e| panic!("the answer is not json: {e}\n{answer}"))
}
