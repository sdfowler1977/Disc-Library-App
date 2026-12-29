//! Animated GIF export, end to end over the shipped binary, the settings
//! registry and the served MCP surface.
//!
//! Every leg here runs the shipped binary over real material written into an
//! isolated temporary folder - no mocks, and no program outside the package is
//! started. The material is a real H.264 MP4 produced by the shipped
//! photo slideshow operation and a real directory of still pictures. The GIF
//! each export writes is read back off the disk by a parser this test carries
//! of its own, which decodes the LZW of every frame and checks the geometry,
//! the frame count, the delays, the loop count and the pixels; the shipped
//! decoder is then asked to read the same bytes and must agree.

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

/// The width of every fixture picture.
const WIDTH: usize = 320;

/// The height of every fixture picture.
const HEIGHT: usize = 180;

/// The four colours the fixture pictures are painted in, so a decoded frame
/// can be tied back to the picture the export was built from.
const SLIDES: [[u8; 3]; 4] = [[220, 40, 40], [40, 200, 60], [50, 80, 220], [235, 235, 235]];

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

impl std::ops::DerefMut for ScratchDir {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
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
        .env("XDG_DATA_HOME", dir)
        .env("CUDA_VISIBLE_DEVICES", "");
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

/// Runs one animated GIF request over the command line and answers with the
/// refusal the product gave.
fn refused(dir: &Path, request: Value) -> String {
    let output = process(dir)
        .args(["--animated-gif", &request.to_string()])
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
    cli(dir, &["--animated-gif", &request.to_string()])
}

/// Writes one solid fixture picture and answers with its path.
fn write_slide(dir: &Path, name: &str, colour: [u8; 3]) -> PathBuf {
    let path = dir.join(name);
    let mut bytes = format!("P6\n{WIDTH} {HEIGHT}\n255\n").into_bytes();
    for _ in 0..WIDTH * HEIGHT {
        bytes.extend_from_slice(&colour);
    }
    fs::write(&path, bytes).unwrap();
    path
}

/// Writes the four fixture pictures into a directory and answers with it.
fn write_sequence(dir: &Path, name: &str) -> PathBuf {
    let folder = dir.join(name);
    fs::create_dir_all(&folder).unwrap();
    for (index, colour) in SLIDES.iter().enumerate() {
        write_slide(&folder, &format!("slide{index}.ppm"), *colour);
    }
    folder
}

/// Builds a real H.264 MP4 out of the four fixture pictures with the shipped
/// photo slideshow operation and answers with its path.
fn write_video(dir: &Path, name: &str) -> PathBuf {
    let slides: Vec<Value> = (0..SLIDES.len())
        .map(|index| {
            Value::String(
                write_slide(dir, &format!("{name}-slide{index}.ppm"), SLIDES[index])
                    .to_string_lossy()
                    .into_owned(),
            )
        })
        .collect();
    let output = dir.join(format!("{name}.mp4"));
    let made = cli(
        dir,
        &[
            "--photo-slideshow",
            &json!({
                "images": slides,
                "output": output.to_string_lossy(),
                "width": WIDTH,
                "height": HEIGHT,
                "fps": 25,
                "denominator": 1,
                "duration_ms": 800,
                "transition": "cut",
                "transition_ms": 0,
                "motion": "still",
                "codec": "h264",
                "container": "mp4",
                "fade_in_ms": 0,
                "fade_out_ms": 0
            })
            .to_string(),
        ],
    );
    assert!(
        made["frames"].as_u64().unwrap_or(0) >= 4,
        "the fixture movie must carry several pictures: {made}"
    );
    assert!(output.is_file());
    output
}

// ---------------------------------------------------------------------------
// A GIF reader this test carries of its own
// ---------------------------------------------------------------------------

/// One picture of an animated GIF, already expanded to the logical screen.
struct GifFrame {
    delay_cs: u16,
    width: u16,
    height: u16,
    rgb: Vec<u8>,
}

/// A whole animated GIF, parsed independently of the encoder that wrote it.
struct Gif {
    width: u16,
    height: u16,
    table_entries: usize,
    loop_count: Option<u16>,
    frames: Vec<GifFrame>,
    /// Extension blocks that carry no timing and no loop count, which is where
    /// an encoder string, a comment or geodata would sit.
    annotations: Vec<String>,
}

/// Reads a GIF89a file, decoding the LZW of every frame.
fn read_gif(bytes: &[u8]) -> Gif {
    assert!(
        bytes.len() > 13 && &bytes[0..6] == b"GIF89a",
        "an animated GIF export opens with the GIF89a signature"
    );
    let width = u16::from_le_bytes([bytes[6], bytes[7]]);
    let height = u16::from_le_bytes([bytes[8], bytes[9]]);
    let packed = bytes[10];
    assert_ne!(
        packed & 0x80,
        0,
        "the logical screen carries a colour table"
    );
    let table_entries = 1usize << ((packed & 0x07) + 1);
    let mut table = Vec::new();
    let mut position = 13usize;
    for _ in 0..table_entries {
        table.push([bytes[position], bytes[position + 1], bytes[position + 2]]);
        position += 3;
    }
    let mut gif = Gif {
        width,
        height,
        table_entries,
        loop_count: None,
        frames: Vec::new(),
        annotations: Vec::new(),
    };
    let mut delay_cs = 0u16;
    while position < bytes.len() {
        match bytes[position] {
            0x3B => break,
            0x21 => {
                position += 1;
                let label = bytes[position];
                position += 1;
                let mut blocks = Vec::new();
                loop {
                    let length = usize::from(bytes[position]);
                    position += 1;
                    if length == 0 {
                        break;
                    }
                    blocks.extend_from_slice(&bytes[position..position + length]);
                    position += length;
                }
                match label {
                    0xF9 => {
                        assert_eq!(blocks.len(), 4, "a graphic control block is four bytes");
                        // The block holds the packed flags, the little endian
                        // delay and the transparent index.
                        delay_cs = u16::from_le_bytes([blocks[1], blocks[2]]);
                    }
                    0xFF => {
                        let name =
                            String::from_utf8_lossy(&blocks[..blocks.len().min(11)]).into_owned();
                        if name.starts_with("NETSCAPE2.0") {
                            // The block holds the 11 byte name, the sub block
                            // id and the little endian loop count.
                            gif.loop_count = Some(u16::from_le_bytes([blocks[12], blocks[13]]));
                        } else {
                            gif.annotations.push(name);
                        }
                    }
                    0x01 => gif.annotations.push("text".to_owned()),
                    0xFE => gif.annotations.push("comment".to_owned()),
                    other => gif.annotations.push(format!("extension {other:#04x}")),
                }
            }
            0x2C => {
                position += 1;
                let left = u16::from_le_bytes([bytes[position], bytes[position + 1]]);
                let top = u16::from_le_bytes([bytes[position + 2], bytes[position + 3]]);
                let frame_width = u16::from_le_bytes([bytes[position + 4], bytes[position + 5]]);
                let frame_height = u16::from_le_bytes([bytes[position + 6], bytes[position + 7]]);
                let frame_packed = bytes[position + 8];
                position += 9;
                assert_eq!(
                    frame_packed & 0x80,
                    0,
                    "the frames carry no local colour table"
                );
                assert_eq!(frame_packed & 0x40, 0, "the frames are not interlaced");
                assert_eq!((left, top), (0, 0), "every frame covers the whole screen");
                let minimum_code_size = bytes[position];
                position += 1;
                let mut compressed = Vec::new();
                loop {
                    let length = usize::from(bytes[position]);
                    position += 1;
                    if length == 0 {
                        break;
                    }
                    compressed.extend_from_slice(&bytes[position..position + length]);
                    position += length;
                }
                let indices = lzw_decode(
                    minimum_code_size,
                    &compressed,
                    usize::from(frame_width) * usize::from(frame_height),
                );
                let mut rgb = vec![0u8; (width as usize) * (height as usize) * 3];
                for row in 0..frame_height {
                    for column in 0..frame_width {
                        let entry = table[usize::from(
                            indices
                                [usize::from(row) * usize::from(frame_width) + usize::from(column)],
                        )];
                        let target = ((u32::from(top) + u32::from(row)) * u32::from(width)
                            + u32::from(left)
                            + u32::from(column)) as usize
                            * 3;
                        rgb[target] = entry[0];
                        rgb[target + 1] = entry[1];
                        rgb[target + 2] = entry[2];
                    }
                }
                gif.frames.push(GifFrame {
                    delay_cs,
                    width: frame_width,
                    height: frame_height,
                    rgb,
                });
                delay_cs = 0;
            }
            other => panic!("unexpected GIF block {other:#04x} at {position}"),
        }
    }
    assert_eq!(
        bytes[bytes.len() - 1],
        0x3B,
        "the file closes with the trailer"
    );
    gif
}

/// Decodes GIF-variant LZW, the way the format publishes it.
fn lzw_decode(minimum_code_size: u8, data: &[u8], expected: usize) -> Vec<u8> {
    assert!(
        (2..=8).contains(&minimum_code_size),
        "the minimum code size is {minimum_code_size}"
    );
    let clear = 1usize << minimum_code_size;
    let end = clear + 1;
    let mut table: Vec<Vec<u8>> = Vec::with_capacity(4096);
    for index in 0..clear {
        table.push(vec![index as u8]);
    }
    table.push(Vec::new());
    table.push(Vec::new());
    let mut code_size = usize::from(minimum_code_size) + 1;
    let mut bit = 0usize;
    let mut out = Vec::with_capacity(expected);
    let mut previous: Option<usize> = None;
    while bit + code_size <= data.len() * 8 && out.len() < expected {
        let mut code = 0usize;
        for offset in 0..code_size {
            let place = bit + offset;
            let bit_value = (data[place / 8] >> (place % 8)) & 1;
            code |= usize::from(bit_value) << offset;
        }
        bit += code_size;
        if code == end {
            break;
        }
        if code == clear {
            table.clear();
            for index in 0..clear {
                table.push(vec![index as u8]);
            }
            table.push(Vec::new());
            table.push(Vec::new());
            code_size = usize::from(minimum_code_size) + 1;
            previous = None;
            continue;
        }
        let entry = if code < table.len() {
            table[code].clone()
        } else if code == table.len() {
            let held = previous.expect("a repeated code follows a previous one");
            let mut extended = table[held].clone();
            extended.push(extended[0]);
            extended
        } else {
            panic!("LZW code {code} is outside the table");
        };
        out.extend_from_slice(&entry);
        if let Some(held) = previous {
            if table.len() < 4096 {
                let mut next = table[held].clone();
                next.push(entry[0]);
                table.push(next);
                if table.len() == (1usize << code_size) && code_size < 12 {
                    code_size += 1;
                }
            }
        }
        previous = Some(code);
    }
    assert_eq!(
        out.len(),
        expected,
        "the frame decodes to its whole picture"
    );
    out
}

/// The mean colour of one decoded frame.
fn mean_colour(frame: &GifFrame) -> [u32; 3] {
    let mut red = 0u64;
    let mut green = 0u64;
    let mut blue = 0u64;
    for chunk in frame.rgb.chunks_exact(3) {
        red += u64::from(chunk[0]);
        green += u64::from(chunk[1]);
        blue += u64::from(chunk[2]);
    }
    let count = (frame.rgb.len() / 3) as u64;
    [
        (red / count) as u32,
        (green / count) as u32,
        (blue / count) as u32,
    ]
}

/// The greatest spread any one channel of one frame carries around its mean.
fn spread(frame: &GifFrame) -> u32 {
    let mean = mean_colour(frame);
    let mut worst = 0u32;
    for chunk in frame.rgb.chunks_exact(3) {
        for channel in 0..3 {
            worst = worst
                .max(u32::from(chunk[channel]))
                .saturating_sub(mean[channel]);
            worst = worst.max(mean[channel].saturating_sub(u32::from(chunk[channel])));
        }
    }
    worst
}

/// The index of the slide colour nearest to one mean colour.
fn nearest_slide(colour: [u32; 3]) -> usize {
    SLIDES
        .iter()
        .enumerate()
        .min_by_key(|(_, slide)| {
            let red = i64::from(colour[0]) - i64::from(slide[0]);
            let green = i64::from(colour[1]) - i64::from(slide[1]);
            let blue = i64::from(colour[2]) - i64::from(slide[2]);
            (red * red + green * green + blue * blue) as u64
        })
        .map(|(index, _)| index)
        .unwrap()
}

/// The number of distinct pictures an animation carries: every mean counts
/// once, and a mean within six of an already counted mean in every channel
/// repeats a picture that is already counted.
fn distinct_means(means: &[[u32; 3]]) -> usize {
    let mut held: Vec<[u32; 3]> = Vec::new();
    for candidate in means {
        let repeats = held.iter().any(|value| {
            candidate[0].abs_diff(value[0]) <= 6
                && candidate[1].abs_diff(value[1]) <= 6
                && candidate[2].abs_diff(value[2]) <= 6
        });
        if !repeats {
            held.push(*candidate);
        }
    }
    held.len()
}

// ---------------------------------------------------------------------------
// The served surface
// ---------------------------------------------------------------------------

struct Serve {
    child: Child,
    port: u16,
    key: String,
}

impl Serve {
    fn start_in(data: &Path) -> Self {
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
            .env("XDG_DATA_HOME", data)
            .env("CUDA_VISIBLE_DEVICES", "")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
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

    fn rpc(&self, request: Value) -> Value {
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
        let reply: Value = serde_json::from_slice(&response[split + 4..]).unwrap();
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

// ---------------------------------------------------------------------------
// The legs
// ---------------------------------------------------------------------------

#[test]
fn the_probe_reports_the_source_and_the_plan_without_writing() {
    let dir = scratch("animated-gif-probe");
    let folder = write_sequence(dir.path(), "slides");
    let output = dir.join("planned.gif");

    let receipt = operation(
        dir.path(),
        json!({
            "action": "probe",
            "source": folder.to_string_lossy(),
            "output": output.to_string_lossy(),
            "frame_rate": 5,
            "width": 64,
            "height": 36,
        }),
    );

    assert_eq!(receipt["action"], "probe");
    assert_eq!(receipt["source_kind"], "image sequence");
    assert_eq!(receipt["source_frames"], 4);
    assert_eq!(receipt["source_width"], WIDTH as u64);
    assert_eq!(receipt["source_height"], HEIGHT as u64);
    assert_eq!(receipt["frames"], 4);
    assert_eq!(receipt["width"], 64);
    assert_eq!(receipt["height"], 36);
    assert_eq!(receipt["delay_centiseconds"], 20);
    assert_eq!(receipt["palette"], "adaptive");
    assert_eq!(receipt["dither"], "floyd_steinberg");
    assert_eq!(receipt["loop_count"], 0);
    assert!(
        receipt["estimated_bytes"].as_u64().unwrap() > 0,
        "the probe must size the file it plans to write: {receipt}"
    );
    assert!(
        !output.exists(),
        "a probe must not leave the planned file behind"
    );
}

#[test]
fn a_real_sequence_exports_to_an_animated_gif_that_decodes_back() {
    let dir = scratch("animated-gif-sequence");
    let folder = write_sequence(dir.path(), "slides");
    let output = dir.join("animated.gif");

    let receipt = operation(
        dir.path(),
        json!({
            "action": "export",
            "source": folder.to_string_lossy(),
            "output": output.to_string_lossy(),
            "frame_rate": 5,
            "width": 64,
            "height": 36,
            "palette_colors": 256,
            "dither": "none",
            "loop_count": 3,
        }),
    );

    assert_eq!(receipt["action"], "export");
    assert_eq!(receipt["frames"], 4);
    assert_eq!(receipt["width"], 64);
    assert_eq!(receipt["height"], 36);
    assert_eq!(receipt["delay_centiseconds"], 20);
    assert_eq!(receipt["loop_count"], 3);
    assert_eq!(receipt["palette"], "adaptive");
    assert_eq!(receipt["dither"], "none");
    assert!(
        receipt["bytes"].as_u64().unwrap() > 0,
        "the export must report the size it wrote: {receipt}"
    );
    assert!(
        receipt["workers"].as_u64().unwrap() >= 1,
        "the encode must run on more than no threads at all: {receipt}"
    );

    let bytes = fs::read(&output).expect("the export wrote its file");
    assert_eq!(bytes.len(), receipt["bytes"].as_u64().unwrap() as usize);
    let gif = read_gif(&bytes);
    assert_eq!((gif.width, gif.height), (64, 36));
    assert_eq!(gif.table_entries, 256);
    assert_eq!(
        gif.loop_count,
        Some(3),
        "the loop extension carries the count"
    );
    assert_eq!(
        gif.frames.len(),
        4,
        "every picture the range carries is a frame"
    );
    assert!(
        gif.annotations.is_empty(),
        "a GIF carries only what plays it, so no encoder string or comment may sit in it: {:?}",
        gif.annotations
    );
    for frame in &gif.frames {
        assert_eq!((frame.width, frame.height), (64, 36));
        assert_eq!(
            frame.delay_cs, 20,
            "the rate the job asked for is the delay written"
        );
        assert!(
            spread(frame) <= 4,
            "a solid fixture picture must survive the export: spread {}",
            spread(frame)
        );
    }

    // The four frames are the four pictures, in order, at their own colours.
    let order: Vec<usize> = gif
        .frames
        .iter()
        .map(|frame| nearest_slide(mean_colour(frame)))
        .collect();
    assert_eq!(
        order,
        vec![0, 1, 2, 3],
        "the animation advances through the pictures"
    );
    for (index, frame) in gif.frames.iter().enumerate() {
        let mean = mean_colour(frame);
        let slide = SLIDES[index];
        for channel in 0..3 {
            assert!(
                mean[channel].abs_diff(u32::from(slide[channel])) <= 2,
                "frame {index} channel {channel} is {} against the picture's {}",
                mean[channel],
                slide[channel]
            );
        }
    }

    // The shipped decoder must read the same bytes the shipped encoder wrote.
    let first = disc_library::preview_stills::decode_gif_bytes(
        &bytes,
        &disc_library::preview_media_io::FrameSelector {
            frame: Some(0),
            ..Default::default()
        },
        0,
    )
    .expect("the shipped decoder reads the exported file");
    assert_eq!((first.width, first.height), (64, 36));
    assert_eq!(first.media.frame_count, 4);
    assert_eq!(first.media.container, "gif");
    assert_eq!(first.media.frame_index, 0);
    let last = disc_library::preview_stills::decode_gif_bytes(
        &bytes,
        &disc_library::preview_media_io::FrameSelector {
            frame: Some(3),
            ..Default::default()
        },
        0,
    )
    .expect("the shipped decoder reads the last exported frame");
    assert_eq!(last.media.frame_count, 4);
    assert_eq!(last.media.frame_index, 3);
    for index in (0..first.rgb.len()).step_by(3) {
        assert_eq!(
            &first.rgb[index..index + 3],
            &gif.frames[0].rgb[index..index + 3],
            "the shipped decoder and this test's reader agree on the first picture"
        );
    }
}

#[test]
fn a_real_video_exports_to_an_animated_gif() {
    let dir = scratch("animated-gif-video");
    let video = write_video(dir.path(), "reel");
    let output = dir.join("animated.gif");

    let probe = operation(
        dir.path(),
        json!({
            "action": "probe",
            "source": video.to_string_lossy(),
            "output": output.to_string_lossy(),
            "frame_rate": 5,
            "width": 80,
            "height": 45,
        }),
    );
    assert_eq!(probe["source_kind"], "video");
    let source_frames = probe["source_frames"].as_u64().unwrap();
    assert!(
        source_frames >= 4,
        "the fixture movie must carry several pictures"
    );
    let planned = probe["frames"].as_u64().unwrap();
    assert!(
        planned >= 2,
        "a real movie must plan more than one picture: {probe}"
    );

    let receipt = operation(
        dir.path(),
        json!({
            "action": "export",
            "source": video.to_string_lossy(),
            "output": output.to_string_lossy(),
            "frame_rate": 5,
            "width": 80,
            "height": 45,
            "fit": "fit",
            "palette": "web",
            "palette_colors": 256,
            "dither": "floyd_steinberg",
            "loop_count": 0,
        }),
    );

    assert_eq!(receipt["frames"], planned, "the probe and the export agree");
    assert_eq!(receipt["width"], 80);
    assert_eq!(receipt["height"], 45);
    assert_eq!(receipt["palette"], "web");
    assert_eq!(receipt["loop_count"], 0);

    let bytes = fs::read(&output).expect("the export wrote its file");
    let gif = read_gif(&bytes);
    assert_eq!((gif.width, gif.height), (80, 45));
    assert_eq!(gif.frames.len(), planned as usize);
    assert_eq!(gif.loop_count, Some(0), "zero loops forever");
    for frame in &gif.frames {
        assert_eq!(frame.delay_cs, 20);
        assert!(
            spread(frame) < 200,
            "a real movie frame carries real picture content: spread {}",
            spread(frame)
        );
    }
    let means: Vec<[u32; 3]> = gif.frames.iter().map(mean_colour).collect();
    assert!(
        distinct_means(&means) >= 2,
        "the exported animation must actually advance: {means:?}"
    );
    assert_eq!(
        nearest_slide(means[0]),
        0,
        "the first picture of the movie is the first fixture: {:?}",
        means[0]
    );
}

#[test]
fn the_frame_rate_size_palette_loop_and_dither_are_all_configurable() {
    let dir = scratch("animated-gif-knobs");
    let folder = write_sequence(dir.path(), "slides");

    // The rate decides the delay and the number of pictures the range carries.
    let slow = dir.join("slow.gif");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "export",
            "source": folder.to_string_lossy(),
            "output": slow.to_string_lossy(),
            "frame_rate": 2,
            "width": 32,
            "height": 18,
            "dither": "none",
        }),
    );
    assert_eq!(receipt["delay_centiseconds"], 50);
    let slow_gif = read_gif(&fs::read(&slow).unwrap());
    assert_eq!(
        slow_gif.frames.len(),
        receipt["frames"].as_u64().unwrap() as usize
    );
    assert!(
        slow_gif.frames.iter().all(|frame| frame.delay_cs == 50),
        "every picture carries the rate the job asked for"
    );

    // The size decides the geometry, and a width alone keeps the proportions.
    let narrow = dir.join("narrow.gif");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "export",
            "source": folder.to_string_lossy(),
            "output": narrow.to_string_lossy(),
            "frame_rate": 5,
            "width": 160,
            "dither": "none",
        }),
    );
    assert_eq!(receipt["width"], 160);
    assert_eq!(
        receipt["height"], 90,
        "the height follows the source proportion"
    );
    let narrow_gif = read_gif(&fs::read(&narrow).unwrap());
    assert_eq!((narrow_gif.width, narrow_gif.height), (160, 90));

    // The loop count is written into the NETSCAPE extension.
    for count in [1u64, 7, 65535] {
        let output = dir.join(format!("loop{count}.gif"));
        let receipt = operation(
            dir.path(),
            json!({
                "action": "export",
                "source": folder.to_string_lossy(),
                "output": output.to_string_lossy(),
                "frame_rate": 5,
                "width": 16,
                "height": 9,
                "loop_count": count,
                "dither": "none",
            }),
        );
        assert_eq!(receipt["loop_count"], count);
        assert_eq!(
            read_gif(&fs::read(&output).unwrap()).loop_count,
            Some(count as u16)
        );
    }

    // The palette decides the colour table, and the fixed palette carries the
    // colours the job names.
    let fixed = dir.join("fixed.gif");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "export",
            "source": folder.to_string_lossy(),
            "output": fixed.to_string_lossy(),
            "frame_rate": 5,
            "width": 16,
            "height": 9,
            "palette": "fixed",
            "palette_colors": 4,
            "palette_hex": "#FF0000,#00FF00,#0000FF,#FFFFFF",
            "dither": "none",
        }),
    );
    assert_eq!(receipt["palette"], "fixed");
    assert_eq!(receipt["palette_colors"], 4);
    let fixed_gif = read_gif(&fs::read(&fixed).unwrap());
    assert_eq!(fixed_gif.table_entries, 4);
    assert_eq!(fixed_gif.frames.len(), 4);

    let grayscale = dir.join("grayscale.gif");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "export",
            "source": folder.to_string_lossy(),
            "output": grayscale.to_string_lossy(),
            "frame_rate": 5,
            "width": 16,
            "height": 9,
            "palette": "grayscale",
            "palette_colors": 16,
            "dither": "none",
        }),
    );
    assert_eq!(receipt["palette"], "grayscale");
    let grayscale_gif = read_gif(&fs::read(&grayscale).unwrap());
    assert_eq!(grayscale_gif.table_entries, 16);
    for frame in &grayscale_gif.frames {
        for chunk in frame.rgb.chunks_exact(3) {
            assert_eq!(
                chunk[0],
                chunk[1],
                "a greyscale table cannot carry a colour: {:?}",
                &chunk[0..3]
            );
            assert_eq!(chunk[1], chunk[2]);
        }
    }

    // The dither decides how the error is carried, and every strategy writes.
    for dither in ["none", "bayer", "floyd_steinberg", "atkinson"] {
        let output = dir.join(format!("dither-{dither}.gif"));
        let receipt = operation(
            dir.path(),
            json!({
                "action": "export",
                "source": folder.to_string_lossy(),
                "output": output.to_string_lossy(),
                "frame_rate": 5,
                "width": 32,
                "height": 18,
                "dither": dither,
                "dither_matrix": 8,
                "dither_amount": 100,
            }),
        );
        assert_eq!(receipt["dither"], dither);
        let gif = read_gif(&fs::read(&output).unwrap());
        assert_eq!(
            gif.frames.len(),
            4,
            "the {dither} export carries every picture"
        );
        assert!(
            gif.frames
                .iter()
                .all(|frame| frame.rgb.len() == 32 * 18 * 3),
            "the {dither} export decodes to whole pictures"
        );
    }

    // The framing decides how the source is mapped onto the box.
    let filled = dir.join("filled.gif");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "export",
            "source": folder.to_string_lossy(),
            "output": filled.to_string_lossy(),
            "frame_rate": 5,
            "width": 64,
            "height": 64,
            "fit": "fill",
            "dither": "none",
        }),
    );
    assert_eq!(receipt["fit"], "fill");
    let filled_gif = read_gif(&fs::read(&filled).unwrap());
    assert_eq!((filled_gif.width, filled_gif.height), (64, 64));
    for frame in &filled_gif.frames {
        assert!(
            spread(frame) <= 4,
            "a cropped solid picture is still solid: spread {}",
            spread(frame)
        );
    }

    let letterboxed = dir.join("letterboxed.gif");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "export",
            "source": folder.to_string_lossy(),
            "output": letterboxed.to_string_lossy(),
            "frame_rate": 5,
            "width": 64,
            "height": 64,
            "fit": "fit",
            "dither": "none",
        }),
    );
    assert_eq!(receipt["fit"], "fit");
    let letterboxed_gif = read_gif(&fs::read(&letterboxed).unwrap());
    assert_eq!((letterboxed_gif.width, letterboxed_gif.height), (64, 64));
    // A 320 by 180 picture letterboxed into a square carries black bands.
    let top_row_black = letterboxed_gif.frames[0].rgb[..64 * 3]
        .chunks_exact(3)
        .all(|chunk| chunk[0] == 0 && chunk[1] == 0 && chunk[2] == 0);
    assert!(top_row_black, "the letterbox bands are black");
}

#[test]
fn the_range_selects_the_part_of_the_source_the_job_asks_for() {
    let dir = scratch("animated-gif-range");
    let video = write_video(dir.path(), "reel");
    let full = dir.join("full.gif");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "export",
            "source": video.to_string_lossy(),
            "output": full.to_string_lossy(),
            "frame_rate": 5,
            "width": 40,
            "height": 23,
            "dither": "none",
        }),
    );
    let whole = receipt["frames"].as_u64().unwrap();

    let tail = dir.join("tail.gif");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "export",
            "source": video.to_string_lossy(),
            "output": tail.to_string_lossy(),
            "start_ms": 400,
            "end_ms": 600,
            "frame_rate": 5,
            "width": 40,
            "height": 23,
            "dither": "none",
        }),
    );
    let narrowed = receipt["frames"].as_u64().unwrap();
    assert!(
        narrowed < whole && narrowed >= 1,
        "a 200 ms range must carry fewer pictures than the whole movie: {narrowed} of {whole}"
    );
    assert_eq!(
        read_gif(&fs::read(&tail).unwrap()).frames.len(),
        narrowed as usize
    );

    let empty = dir.join("empty.gif");
    let refusal = refused(
        dir.path(),
        json!({
            "action": "export",
            "source": video.to_string_lossy(),
            "output": empty.to_string_lossy(),
            "start_ms": 900,
            "end_ms": 400,
        }),
    );
    assert!(
        refusal.contains("empty"),
        "a reversed range must be refused truthfully: {refusal}"
    );
    assert!(!empty.exists(), "a refused job leaves no file behind");
}

#[test]
fn the_operation_refuses_what_it_cannot_honour() {
    let dir = scratch("animated-gif-refusals");
    let folder = write_sequence(dir.path(), "slides");
    let source = folder.to_string_lossy().into_owned();

    let missing = refused(dir.path(), json!({"action": "export", "source": source}));
    assert!(
        missing.contains("output"),
        "an export without a destination is refused: {missing}"
    );

    let unknown = refused(
        dir.path(),
        json!({"action": "export", "source": source, "output": "out.gif", "colour_space": "srgb"}),
    );
    assert!(
        unknown.contains("colour_space"),
        "an unreadable field is refused by name: {unknown}"
    );

    let bad_rate = refused(
        dir.path(),
        json!({
            "action": "export",
            "source": source,
            "output": "out.gif",
            "frame_rate": 0
        }),
    );
    assert!(
        bad_rate.contains("frame rate"),
        "a zero rate is refused: {bad_rate}"
    );

    let bad_palette = refused(
        dir.path(),
        json!({
            "action": "export",
            "source": source,
            "output": "out.gif",
            "palette": "cmyk"
        }),
    );
    assert!(
        bad_palette.contains("palette"),
        "an unknown palette is refused: {bad_palette}"
    );

    let bad_matrix = refused(
        dir.path(),
        json!({
            "action": "export",
            "source": source,
            "output": "out.gif",
            "dither_matrix": 7
        }),
    );
    assert!(
        bad_matrix.contains("dither matrix"),
        "a Bayer matrix that is not a power of two is refused: {bad_matrix}"
    );

    let bad_loops = refused(
        dir.path(),
        json!({
            "action": "export",
            "source": source,
            "output": "out.gif",
            "loop_count": 70000
        }),
    );
    assert!(
        bad_loops.contains("loop count"),
        "a loop count a GIF cannot carry is refused: {bad_loops}"
    );

    let empty_hex = refused(
        dir.path(),
        json!({
            "action": "export",
            "source": source,
            "output": "out.gif",
            "palette": "fixed",
            "palette_hex": ""
        }),
    );
    assert!(
        empty_hex.contains("palette_hex"),
        "a fixed palette with no colours is refused: {empty_hex}"
    );

    // The destination is never overwritten and the paths stay inside the job.
    let output = dir.join("kept.gif");
    operation(
        dir.path(),
        json!({
            "action": "export",
            "source": source,
            "output": output.to_string_lossy(),
            "frame_rate": 5,
            "width": 16,
            "height": 9,
            "dither": "none",
        }),
    );
    let before = fs::read(&output).unwrap();
    let overwrite = refused(
        dir.path(),
        json!({
            "action": "export",
            "source": source,
            "output": output.to_string_lossy(),
            "frame_rate": 5,
            "width": 16,
            "height": 9,
            "dither": "none",
        }),
    );
    assert!(
        overwrite.contains("already exists"),
        "an existing destination is refused: {overwrite}"
    );
    assert_eq!(
        fs::read(&output).unwrap(),
        before,
        "the first file is untouched"
    );

    let escaping = refused(
        dir.path(),
        json!({
            "action": "export",
            "source": source,
            "output": "../escaped.gif",
        }),
    );
    assert!(
        escaping.contains("traversal"),
        "a destination outside the job is refused: {escaping}"
    );

    let same = refused(
        dir.path(),
        json!({
            "action": "export",
            "source": source,
            "output": source,
        }),
    );
    assert!(
        same.contains("same file"),
        "a source that is its own output is refused: {same}"
    );
}

#[test]
fn the_settings_registry_carries_the_knobs() {
    let dir = scratch("animated-gif-settings");
    let described = cli(dir.path(), &["--settings-describe"]);
    let keys = described
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|entry| entry["key"].as_str())
        .collect::<Vec<_>>();
    for knob in [
        "animated_gif",
        "animated_gif.frame_rate",
        "animated_gif.start_ms",
        "animated_gif.end_ms",
        "animated_gif.width",
        "animated_gif.height",
        "animated_gif.fit",
        "animated_gif.palette",
        "animated_gif.palette_colors",
        "animated_gif.palette_hex",
        "animated_gif.palette_samples",
        "animated_gif.dither",
        "animated_gif.dither_matrix",
        "animated_gif.dither_amount",
        "animated_gif.loop_count",
        "animated_gif.pixel_budget",
        "animated_gif.workers",
        "animated_gif.yolo",
    ] {
        assert!(keys.contains(&knob), "the registry must carry {knob}");
    }
    for entry in described.as_array().unwrap() {
        if entry["key"].as_str() == Some("animated_gif.frame_rate") {
            assert_eq!(entry["type"], "number");
            assert_eq!(entry["unit"], "frames per second");
        }
        if entry["key"].as_str() == Some("animated_gif.palette") {
            assert_eq!(
                entry["unit"], "choice",
                "the palette knob is described: {entry}"
            );
        }
    }

    // A knob the user sets in the registry reaches the job that runs next.
    let saved = cli(dir.path(), &["--settings-set", "animated_gif.frame_rate=8"]);
    assert_eq!(saved["key"], "animated_gif.frame_rate");
    assert_eq!(saved["value"].as_f64(), Some(8.0));
    let folder = write_sequence(dir.path(), "slides");
    let output = dir.join("saved.gif");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "export",
            "source": folder.to_string_lossy(),
            "output": output.to_string_lossy(),
            "width": 32,
            "height": 18,
            "dither": "none",
        }),
    );
    assert_eq!(
        receipt["delay_centiseconds"], 13,
        "the job must take the rate the registry carries"
    );

    // The saved defaults of the operation read their own fields.
    let defaults = cli(
        dir.path(),
        &["--settings-set", r#"animated_gif={"dither_amount":50}"#],
    );
    assert_eq!(defaults["key"], "animated_gif");

    // The paths and the action belong to each job, so a saved default may not
    // carry them.
    let rejected = process(dir.path())
        .args(["--settings-set", r#"animated_gif={"output":"x.gif"}"#])
        .output()
        .unwrap();
    assert_eq!(rejected.status.code(), Some(1));
    let refusal = String::from_utf8_lossy(&rejected.stderr).to_string();
    assert!(
        refusal.contains("output"),
        "the refusal names the field: {refusal}"
    );
}

#[test]
fn the_operation_is_served_over_rpc() {
    let dir = scratch("animated-gif-rpc");
    let folder = write_sequence(dir.path(), "slides");
    let serve = Serve::start_in(dir.path());

    let tools = serve.rpc(json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list",
        "params": {}
    }));
    let tool = tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == "animated_gif")
        .expect("the served surface must carry the animated GIF tool")
        .clone();
    assert_eq!(tool["inputSchema"]["additionalProperties"], false);
    let action = tool["inputSchema"]["properties"]["action"]["enum"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|value| value.as_str())
        .collect::<Vec<_>>();
    assert_eq!(action, ["export", "probe"]);
    let props = &tool["inputSchema"]["properties"];
    assert_eq!(props["frame_rate"]["type"], "number");
    assert_eq!(props["width"]["type"], "integer");
    assert_eq!(props["width"]["minimum"], 0);
    assert_eq!(props["yolo"]["type"], "boolean");
    assert_eq!(
        props["palette"]["enum"],
        json!(["adaptive", "web", "grayscale", "fixed"])
    );
    assert_eq!(
        props["dither"]["enum"],
        json!(["none", "bayer", "floyd_steinberg", "atkinson"])
    );
    assert_eq!(props["fit"]["enum"], json!(["stretch", "fit", "fill"]));

    // Strict validation refuses what the schema cannot carry before any media
    // is touched.
    for bad in [
        json!({"action": "export", "source": folder.to_string_lossy(), "output": dir.join("bad.gif").to_string_lossy(), "palette": "cmyk"}),
        json!({"action": "export", "source": folder.to_string_lossy(), "output": dir.join("bad.gif").to_string_lossy(), "dither": "floyd"}),
        json!({"action": "export", "source": folder.to_string_lossy(), "output": dir.join("bad.gif").to_string_lossy(), "colour_space": "srgb"}),
        json!({"action": "export", "source": folder.to_string_lossy(), "output": dir.join("bad.gif").to_string_lossy(), "frame_rate": "twelve"}),
    ] {
        let rejected = serve.call("animated_gif", bad.clone());
        assert_eq!(
            rejected["isError"], true,
            "the strict schema must refuse {bad}: {rejected}"
        );
    }

    let output = dir.join("served.gif");
    let receipt = serve.structured(
        "animated_gif",
        json!({
            "action": "export",
            "source": folder.to_string_lossy(),
            "output": output.to_string_lossy(),
            "frame_rate": 5,
            "width": 32,
            "height": 18,
            "dither": "none",
            "loop_count": 2,
        }),
    );
    assert_eq!(receipt["action"], "export");
    assert_eq!(receipt["frames"], 4);
    assert_eq!(receipt["loop_count"], 2);
    assert!(output.is_file(), "the served job wrote its file");
    assert_eq!(read_gif(&fs::read(&output).unwrap()).loop_count, Some(2));

    let probe = serve.structured(
        "animated_gif",
        json!({
            "action": "probe",
            "source": folder.to_string_lossy(),
            "output": dir.join("served-probe.gif").to_string_lossy(),
        }),
    );
    assert_eq!(probe["action"], "probe");
    assert_eq!(probe["source_kind"], "image sequence");
}

#[test]
fn the_operations_widget_declares_the_operation() {
    let source = include_str!("../design/widgets/widget.disc-library.operations.dzv3");
    let widget: Value = serde_json::from_str(source).expect("the operations widget parses");
    let control = widget["controls"]["animated_gif"]
        .as_object()
        .expect("the operations widget must declare the animated GIF operation");
    assert_eq!(control["label"], "Animated GIF");
    let actions: Vec<&str> = control["actions"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|value| value.as_str())
        .collect();
    assert_eq!(actions, ["export", "probe"]);
    let fields: Vec<&str> = control["fields"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|value| value.as_str())
        .collect();
    for field in [
        "source:path",
        "output:path",
        "start_ms:uint",
        "end_ms:uint",
        "frame_rate:float",
        "width:uint",
        "height:uint",
        "fit:choice:stretch|fit|fill",
        "palette:choice:adaptive|web|grayscale|fixed",
        "palette_colors:uint",
        "palette_hex:text",
        "palette_samples:uint",
        "dither:choice:none|bayer|floyd_steinberg|atkinson",
        "dither_matrix:uint",
        "dither_amount:float",
        "loop_count:uint",
        "pixel_budget:uint",
        "workers:uint",
        "yolo:bool",
    ] {
        assert!(
            fields.contains(&field),
            "the panel must draw {field}: {fields:?}"
        );
    }

    // The declaration carries its own digest, and the digest still holds.
    let digest = widget["content_digest"]
        .as_str()
        .expect("the digest")
        .to_owned();
    let mut canonical = widget.as_object().unwrap().clone();
    canonical.remove("content_digest");
    let recomputed = format!(
        "sha256:{:x}",
        Sha256::digest(serde_json::to_string(&canonical).unwrap().as_bytes())
    );
    assert_eq!(digest, recomputed, "the widget digest must still verify");
}

#[test]
fn dimensions_above_gif_16bit_limit_are_refused_on_real_video() {
    let dir = scratch("animated-gif-dim-limit");
    let video = write_video(dir.path(), "reel");

    // Explicit width > 65535 must be refused on both export and probe with no file written.
    let too_wide = dir.join("too-wide.gif");
    let refusal = refused(
        dir.path(),
        json!({
            "action": "export",
            "source": video.to_string_lossy(),
            "output": too_wide.to_string_lossy(),
            "width": 65536,
            "height": 1,
        }),
    );
    assert!(
        refusal.contains("65535"),
        "width 65536 must be refused naming the 65535 GIF89a limit: {refusal}"
    );
    assert!(
        !too_wide.exists(),
        "a refused oversized export must not create a file"
    );

    let probe_refusal = refused(
        dir.path(),
        json!({
            "action": "probe",
            "source": video.to_string_lossy(),
            "output": too_wide.to_string_lossy(),
            "width": 65536,
            "height": 1,
        }),
    );
    assert!(
        probe_refusal.contains("65535"),
        "probe must also refuse width 65536: {probe_refusal}"
    );

    // Explicit height > 65535 must be refused.
    let too_tall = dir.join("too-tall.gif");
    let height_refusal = refused(
        dir.path(),
        json!({
            "action": "export",
            "source": video.to_string_lossy(),
            "output": too_tall.to_string_lossy(),
            "width": 1,
            "height": 65536,
        }),
    );
    assert!(
        height_refusal.contains("65535"),
        "height 65536 must be refused naming the 65535 GIF89a limit: {height_refusal}"
    );
    assert!(!too_tall.exists());

    // Auto-resolved aspect-ratio dimension exceeding 65535 must also be refused.
    let portrait = dir.join("portrait.ppm");
    let mut ppm = b"P6\n10 20\n255\n".to_vec();
    for _ in 0..200 {
        ppm.extend_from_slice(&[180, 90, 45]);
    }
    fs::write(&portrait, ppm).unwrap();
    let auto_tall = dir.join("auto-tall.gif");
    let auto_refusal = refused(
        dir.path(),
        json!({
            "action": "export",
            "source": portrait.to_string_lossy(),
            "output": auto_tall.to_string_lossy(),
            "width": 65535,
            "height": 0,
        }),
    );
    assert!(
        auto_refusal.contains("65535"),
        "auto-resolved height 131070 must be refused: {auto_refusal}"
    );
    assert!(!auto_tall.exists());

    // Exact GIF89a boundary 65535x1 succeeds and round-trips faithfully without truncation.
    let max_wide = dir.join("max-wide.gif");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "export",
            "source": portrait.to_string_lossy(),
            "output": max_wide.to_string_lossy(),
            "width": 65535,
            "height": 1,
            "palette": "grayscale",
            "palette_colors": 4,
            "dither": "none",
        }),
    );
    assert_eq!(receipt["width"], 65535);
    assert_eq!(receipt["height"], 1);
    let gif = read_gif(&fs::read(&max_wide).unwrap());
    assert_eq!((gif.width, gif.height), (65535, 1));
    assert_eq!(gif.frames.len(), 1);
    assert_eq!((gif.frames[0].width, gif.frames[0].height), (65535, 1));
}

#[test]
fn high_frame_rates_play_back_faithfully_without_64x_truncation() {
    let dir = scratch("animated-gif-timing");
    let video = write_video(dir.path(), "reel");

    // 10,000 fps and 100.1 fps exceed GIF89a's 1-centisecond (100 fps) format limit and must be refused.
    for rate in [10_000.0, 100.1] {
        let bad_out = dir.join(format!("bad-{rate}.gif"));
        let err = refused(
            dir.path(),
            json!({
                "action": "export",
                "source": video.to_string_lossy(),
                "output": bad_out.to_string_lossy(),
                "frame_rate": rate,
                "width": 32,
                "height": 18,
            }),
        );
        assert!(
            err.contains("100"),
            "rate {rate} fps must be refused naming the 100 fps GIF89a limit: {err}"
        );
        assert!(!bad_out.exists());

        let probe_err = refused(
            dir.path(),
            json!({
                "action": "probe",
                "source": video.to_string_lossy(),
                "output": bad_out.to_string_lossy(),
                "frame_rate": rate,
            }),
        );
        assert!(
            probe_err.contains("100"),
            "probe must also refuse {rate} fps: {probe_err}"
        );
    }

    // 60 fps on the real H.264 MP4 uses telescoping cumulative centisecond delays (1 & 2 cs)
    // so playback rate is faithful (~60 fps) instead of collapsing to 50 fps (constant 2 cs).
    let sixty = dir.join("sixty.gif");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "export",
            "source": video.to_string_lossy(),
            "output": sixty.to_string_lossy(),
            "frame_rate": 60,
            "width": 32,
            "height": 18,
            "palette": "web",
            "dither": "none",
        }),
    );
    let gif = read_gif(&fs::read(&sixty).unwrap());
    let expected_frames = receipt["frames"].as_u64().unwrap() as usize;
    assert_eq!(gif.frames.len(), expected_frames);
    let sum_cs: u64 = gif.frames.iter().map(|f| u64::from(f.delay_cs)).sum();
    assert_eq!(
        sum_cs,
        receipt["total_delay_centiseconds"].as_u64().unwrap(),
        "encoded centisecond delays must match total_delay_centiseconds"
    );
    assert_eq!(
        sum_cs * 10,
        receipt["duration_ms"].as_u64().unwrap(),
        "duration_ms must equal the actual encoded GIF playback duration"
    );
    let actual_fps = (gif.frames.len() as f64) * 100.0 / (sum_cs as f64);
    assert!(
        (actual_fps - 60.0).abs() < 0.25,
        "60 fps GIF must play back at ~60 fps, got {actual_fps:.3} fps"
    );
    assert!(
        gif.frames.iter().any(|f| f.delay_cs == 1) && gif.frames.iter().any(|f| f.delay_cs == 2),
        "60 fps timing must alternate 1 cs and 2 cs delays"
    );

    // Build a real 1 fps, 4-frame H.264 MP4 (timestamps 0, 1000, 2000, 3000 ms).
    // Exporting at 100 fps requires 301 frames, strictly exceeding 4 * 64 = 256.
    let slides: Vec<Value> = (0..SLIDES.len())
        .map(|index| {
            Value::String(
                write_slide(
                    dir.path(),
                    &format!("slow1fps-slide{index}.ppm"),
                    SLIDES[index],
                )
                .to_string_lossy()
                .into_owned(),
            )
        })
        .collect();
    let one_fps_video = dir.join("one-fps.mp4");
    let made = cli(
        dir.path(),
        &[
            "--photo-slideshow",
            &json!({
                "images": slides,
                "output": one_fps_video.to_string_lossy(),
                "width": WIDTH,
                "height": HEIGHT,
                "fps": 1,
                "denominator": 1,
                "duration_ms": 1000,
                "transition": "cut",
                "transition_ms": 0,
                "motion": "still",
                "codec": "h264",
                "container": "mp4",
                "fade_in_ms": 0,
                "fade_out_ms": 0
            })
            .to_string(),
        ],
    );
    assert_eq!(made["frames"].as_u64(), Some(4));

    let hundred = dir.join("hundred.gif");
    let probe_100 = operation(
        dir.path(),
        json!({
            "action": "probe",
            "source": one_fps_video.to_string_lossy(),
            "output": hundred.to_string_lossy(),
            "frame_rate": 100,
            "width": 16,
            "height": 9,
        }),
    );
    assert_eq!(
        probe_100["frames"].as_u64(),
        Some(301),
        "100 fps over 3000 ms must plan 301 frames without 64x truncation (4*64=256): {probe_100}"
    );
    let export_100 = operation(
        dir.path(),
        json!({
            "action": "export",
            "source": one_fps_video.to_string_lossy(),
            "output": hundred.to_string_lossy(),
            "frame_rate": 100,
            "width": 16,
            "height": 9,
            "palette": "web",
            "dither": "none",
        }),
    );
    assert_eq!(export_100["frames"].as_u64(), Some(301));
    assert_eq!(export_100["duration_ms"].as_u64(), Some(3010));
    let gif_100 = read_gif(&fs::read(&hundred).unwrap());
    assert_eq!(gif_100.frames.len(), 301);
    assert!(gif_100.frames.iter().all(|f| f.delay_cs == 1));
    assert_eq!(
        nearest_slide(mean_colour(gif_100.frames.last().unwrap())),
        3,
        "the 301st frame must reach the final slide instead of truncating at frame 256"
    );
}

#[test]
fn per_operation_yolo_and_memory_budget_policy_are_enforced_end_to_end() {
    let dir = scratch("animated-gif-yolo-budget");
    let video = write_video(dir.path(), "reel");
    let host_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    // Run 80 frames in Standard mode (yolo: false) vs per-operation YOLO (yolo: true)
    // on the same Standard-mode process.
    let std_out = dir.join("std.gif");
    let std_receipt = operation(
        dir.path(),
        json!({
            "action": "export",
            "source": video.to_string_lossy(),
            "output": std_out.to_string_lossy(),
            "frame_rate": 25,
            "width": 64,
            "height": 36,
            "palette": "web",
            "dither": "none",
            "yolo": false,
        }),
    );
    assert_eq!(std_receipt["yolo"], false);
    assert_eq!(std_receipt["frames"], 80);

    let yolo_out = dir.join("yolo.gif");
    let yolo_receipt = operation(
        dir.path(),
        json!({
            "action": "export",
            "source": video.to_string_lossy(),
            "output": yolo_out.to_string_lossy(),
            "frame_rate": 25,
            "width": 64,
            "height": 36,
            "palette": "web",
            "dither": "none",
            "yolo": true,
        }),
    );
    assert_eq!(yolo_receipt["yolo"], true);
    assert_eq!(yolo_receipt["frames"], 80);
    if host_cores >= 4 {
        let std_workers = std_receipt["workers"].as_u64().unwrap() as usize;
        let yolo_workers = yolo_receipt["workers"].as_u64().unwrap() as usize;
        assert!(
            yolo_workers > std_workers,
            "per-operation yolo:true must lift Standard half-core worker cap: yolo={yolo_workers} std={std_workers} cores={host_cores}"
        );
        assert_eq!(
            yolo_workers,
            host_cores.min(80),
            "per-operation yolo:true must schedule across all available cores"
        );
    }
    assert_eq!(
        fs::read(&std_out).unwrap(),
        fs::read(&yolo_out).unwrap(),
        "Standard and YOLO exports must produce deterministic identical GIF bytes"
    );

    // Configure a tight Standard-mode memory ceiling (64 KiB) that cannot hold
    // the video working set, then verify Standard refuses truthfully while
    // per-operation yolo:true lifts the software budget ceiling and succeeds.
    cli(
        dir.path(),
        &["--settings-set", "memory_budget.ceiling_bytes=65536"],
    );
    let tight_std = dir.join("tight-std.gif");
    let budget_refusal = refused(
        dir.path(),
        json!({
            "action": "export",
            "source": video.to_string_lossy(),
            "output": tight_std.to_string_lossy(),
            "frame_rate": 5,
            "width": 80,
            "height": 45,
            "palette": "web",
            "dither": "none",
            "yolo": false,
        }),
    );
    assert!(
        budget_refusal.contains("memory budget") || budget_refusal.contains("pixel budget"),
        "Standard mode must refuse when the active memory budget is exceeded: {budget_refusal}"
    );
    assert!(
        !tight_std.exists(),
        "refused budget export must leave no output file"
    );

    let tight_yolo = dir.join("tight-yolo.gif");
    let tight_yolo_receipt = operation(
        dir.path(),
        json!({
            "action": "export",
            "source": video.to_string_lossy(),
            "output": tight_yolo.to_string_lossy(),
            "frame_rate": 5,
            "width": 80,
            "height": 45,
            "palette": "web",
            "dither": "none",
            "yolo": true,
        }),
    );
    assert_eq!(tight_yolo_receipt["yolo"], true);
    let gif = read_gif(&fs::read(&tight_yolo).unwrap());
    assert_eq!((gif.width, gif.height), (80, 45));
    assert!(gif.frames.len() >= 2);
}

#[test]
fn runtime_configurable_pixel_budget_and_palette_samples_with_yolo_lift() {
    let dir = scratch("animated-gif-ceilings");
    let folder = write_sequence(dir.path(), "slides");

    // Explicit pixel_budget below 64*36=2304 refuses in Standard mode.
    let capped = dir.join("capped.gif");
    let err = refused(
        dir.path(),
        json!({
            "action": "export",
            "source": folder.to_string_lossy(),
            "output": capped.to_string_lossy(),
            "frame_rate": 5,
            "width": 64,
            "height": 36,
            "pixel_budget": 1000,
            "dither": "none",
        }),
    );
    assert!(
        err.contains("pixel budget"),
        "explicit pixel_budget must be enforced in Standard mode: {err}"
    );
    assert!(!capped.exists());

    // Raising pixel_budget allows the same export.
    let raised = dir.join("raised.gif");
    let raised_receipt = operation(
        dir.path(),
        json!({
            "action": "export",
            "source": folder.to_string_lossy(),
            "output": raised.to_string_lossy(),
            "frame_rate": 5,
            "width": 64,
            "height": 36,
            "pixel_budget": 4096,
            "dither": "none",
        }),
    );
    assert_eq!(raised_receipt["pixel_budget"], 4096);
    assert_eq!(read_gif(&fs::read(&raised).unwrap()).frames.len(), 4);

    // YOLO lifts the software pixel_budget cap even when pixel_budget is 1000.
    let lifted = dir.join("lifted.gif");
    let lifted_receipt = operation(
        dir.path(),
        json!({
            "action": "export",
            "source": folder.to_string_lossy(),
            "output": lifted.to_string_lossy(),
            "frame_rate": 5,
            "width": 64,
            "height": 36,
            "pixel_budget": 1000,
            "yolo": true,
            "dither": "none",
        }),
    );
    assert_eq!(lifted_receipt["yolo"], true);
    assert!(lifted_receipt["pixel_budget"].is_null());
    assert_eq!(read_gif(&fs::read(&lifted).unwrap()).frames.len(), 4);

    // palette_samples is runtime-configurable both below and above the old 65,536 limit.
    let small_samples = dir.join("samples-512.gif");
    let small_receipt = operation(
        dir.path(),
        json!({
            "action": "export",
            "source": folder.to_string_lossy(),
            "output": small_samples.to_string_lossy(),
            "frame_rate": 5,
            "width": 32,
            "height": 18,
            "palette": "adaptive",
            "palette_samples": 512,
            "dither": "none",
        }),
    );
    assert_eq!(small_receipt["palette_samples"], 512);

    let large_samples = dir.join("samples-100000.gif");
    let large_receipt = operation(
        dir.path(),
        json!({
            "action": "export",
            "source": folder.to_string_lossy(),
            "output": large_samples.to_string_lossy(),
            "frame_rate": 5,
            "width": 32,
            "height": 18,
            "palette": "adaptive",
            "palette_samples": 100_000,
            "dither": "none",
        }),
    );
    assert_eq!(
        large_receipt["palette_samples"], 100_000,
        "palette_samples must exceed the old hardcoded 65,536 cap when configured"
    );

    // Auto palette_samples with YOLO samples all unique source pixels (4 * 320 * 180 = 230,400).
    let yolo_samples = dir.join("samples-yolo.gif");
    let yolo_samples_receipt = operation(
        dir.path(),
        json!({
            "action": "export",
            "source": folder.to_string_lossy(),
            "output": yolo_samples.to_string_lossy(),
            "frame_rate": 5,
            "width": 32,
            "height": 18,
            "palette": "adaptive",
            "palette_samples": 0,
            "yolo": true,
            "dither": "none",
        }),
    );
    assert_eq!(
        yolo_samples_receipt["palette_samples"],
        (WIDTH * HEIGHT * SLIDES.len()) as u64,
        "YOLO must lift the automatic adaptive palette sample cap"
    );

    // Settings registry propagates pixel_budget and palette_samples into subsequent CLI runs.
    cli(
        dir.path(),
        &["--settings-set", "animated_gif.palette_samples=2048"],
    );
    cli(
        dir.path(),
        &["--settings-set", "animated_gif.pixel_budget=8192"],
    );
    let from_settings = dir.join("from-settings.gif");
    let from_settings_receipt = operation(
        dir.path(),
        json!({
            "action": "export",
            "source": folder.to_string_lossy(),
            "output": from_settings.to_string_lossy(),
            "frame_rate": 5,
            "width": 32,
            "height": 18,
            "palette": "adaptive",
            "dither": "none",
        }),
    );
    assert_eq!(from_settings_receipt["palette_samples"], 2048);
    assert_eq!(from_settings_receipt["pixel_budget"], 8192);
}
